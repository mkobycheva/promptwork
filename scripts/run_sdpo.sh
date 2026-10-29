#!/usr/bin/env bash
# Manual only: cached local models; no training, generation or downloads.
# Resume with the same directory argument; completed matching runs are skipped.
set -euo pipefail
PYTHON="${PYTHON:-.venv/bin/python}"
DEVICE="${DEVICE:-}"  # Empty: backend chooses MPS if available, otherwise CPU.
N="${N:-100}"
SMOKE="${SMOKE:-0}"
SECOND_MODEL="${SECOND_MODEL:-0}"
SECOND_MODEL_REPO="${SECOND_MODEL_REPO:-}"
SECOND_MODEL_REVISION="${SECOND_MODEL_REVISION:-}" # Full pinned SHA, required if enabled.
WILDCHAT_INPUT="${WILDCHAT_INPUT:-data/wildchat/wildchat_english_7d6490e4_s0-7_f0.05.jsonl}"
WILDFEEDBACK_INPUT="${WILDFEEDBACK_INPUT:-data/wildfeedback/wildfeedback_English_33d02fbd_f0.05.jsonl}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ "$PYTHON" != /* ]]; then PYTHON="$ROOT/$PYTHON"; fi
RUN_DIR="${1:-results/sdpo/$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$RUN_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
extra=(--batch-size 4)
if [[ "$SMOKE" == 1 ]]; then N=10; extra+=(--preflight); fi
if [[ -n "$DEVICE" ]]; then extra+=(--device "$DEVICE"); fi
for source in "$WILDCHAT_INPUT" "$WILDFEEDBACK_INPUT"; do
    [[ -f "$source" ]] || { echo 'Missing prepared input JSONL; no download will be attempted.' >&2; exit 1; }
done
# Resolve ALL requested models before scoring. A missing optional snapshot stops
# here rather than silently downloading, switching a model or skipping it.
"$PYTHON" - "$RUN_DIR/model_snapshots.json" "$SECOND_MODEL" "$SECOND_MODEL_REPO" "$SECOND_MODEL_REVISION" <<'PY'
import json,re,sys
from pathlib import Path
from huggingface_hub import snapshot_download
models={'main':('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775')}
if sys.argv[2] == '1':
    if not sys.argv[3] or not re.fullmatch(r'[0-9a-f]{40}',sys.argv[4]):
        raise SystemExit('SECOND_MODEL=1 requires SECOND_MODEL_REPO and a full SECOND_MODEL_REVISION SHA.')
    models['second']=(sys.argv[3],sys.argv[4])
result={}
for role,(repo,revision) in models.items():
    try:
        path=snapshot_download(repo_id=repo,revision=revision,local_files_only=True,
            allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken'])
    except Exception as error:
        raise SystemExit(f'Cached {role} snapshot unavailable ({type(error).__name__}); no download attempted.')
    result[role]={'repo':repo,'revision':revision,'path':path}
target=Path(sys.argv[1])
if target.exists() and json.loads(target.read_text()) != result:
    raise SystemExit('Model selection changed; use a new run directory.')
target.write_text(json.dumps(result,indent=2)+'\n')
PY

job_pid=''
interrupted() {
    trap - INT TERM
    if [[ -n "$job_pid" ]]; then kill -TERM "$job_pid" 2>/dev/null || true; fi
    echo 'Stopped; partial outputs preserved. Use a new run directory to retry incomplete runs.' >&2
    "$PYTHON" scripts/summarize_sdpo.py "$RUN_DIR" || true
    exit 130
}
trap interrupted INT TERM
roles=(main)
if [[ "$SECOND_MODEL" == 1 ]]; then roles+=(second); fi
for role in "${roles[@]}"; do
    model_path="$("$PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]["path"])' "$RUN_DIR/model_snapshots.json" "$role")"
    for source in wildchat wildfeedback; do
        if [[ "$source" == wildchat ]]; then input="$WILDCHAT_INPUT"; else input="$WILDFEEDBACK_INPUT"; fi
        name="${role}_${source}"
        output="$RUN_DIR/$name"
        if [[ -e "$output" ]]; then
            "$PYTHON" - "$output" "$input" "$model_path" "$N" "$SMOKE" "$DEVICE" <<'PY'
import hashlib,json,sys
from pathlib import Path
path=Path(sys.argv[1])/'run_manifest.json'
try:
    m=json.loads(path.read_text())
    digest=hashlib.sha256()
    with open(sys.argv[2],'rb') as src:
        for block in iter(lambda:src.read(1024*1024),b''):digest.update(block)
    expected={'status':'completed','input_sha256':digest.hexdigest(),
              'model_path':str(Path(sys.argv[3]).resolve()),'seed':42,'k_messages':5,
              'tau':.1,'null_control':True,'max_prompt_tokens':2048,
              'max_response_tokens':512,'append_eos':True,'batch_size':4}
    valid=all(m.get(k)==v for k,v in expected.items())
    valid=valid and m.get('csv_schema',{}).get('version')==2
    valid=valid and m['selection']['n_per_language']==int(sys.argv[4]) and m['selection']['languages']=='English'
    valid=valid and (not sys.argv[6] or m.get('device')==sys.argv[6])
    valid=valid and (sys.argv[5]!='1' or m.get('preflight',{}).get('passed',False))
    for filename,want in m.get('output_sha256',{}).items():
        valid=valid and hashlib.sha256((Path(sys.argv[1])/filename).read_bytes()).hexdigest()==want
    valid=valid and (Path(sys.argv[1])/'hindsight_interactions.csv').is_file()
except Exception:
    valid=False
if not valid:raise SystemExit('Existing run is incomplete or settings/checksums changed; use a new run directory.')
PY
            echo "SKIP $name: completed matching output exists."
            continue
        fi
        echo "START $name: N=$N; log prefix $RUN_DIR/$name"
        "$PYTHON" -m promptwork.hindsight --input "$input" --languages English \
            --n-per-language "$N" --seed 42 --model "$model_path" --run-dir "$output" \
            --k-messages 5 --tau 0.1 --max-prompt-tokens 2048 \
            --max-response-tokens 512 --append-eos --null-control "${extra[@]}" \
            > "$RUN_DIR/$name.stdout.log" 2> "$RUN_DIR/$name.stderr.log" &
        job_pid=$!
        if wait "$job_pid"; then status=0; else status=$?; fi
        job_pid=''
        if [[ "$status" == 0 && "$SMOKE" == 1 ]]; then
            if ! "$PYTHON" - "$output/run_manifest.json" <<'PY_CHECK'
import json,math,sys
try:
    outcome=json.load(open(sys.argv[1])).get('preflight') or {}
    difference=outcome.get('max_abs_difference')
    valid=outcome.get('passed') is True and isinstance(difference,(int,float)) and math.isfinite(difference)
except Exception:
    valid=False
raise SystemExit(0 if valid else 1)
PY_CHECK
            then
                status=1
                echo 'SMOKE preflight was not confirmed as passed.' >> "$RUN_DIR/$name.stderr.log"
            fi
        fi
        echo "END $name: exit=$status"
        "$PYTHON" scripts/summarize_sdpo.py "$RUN_DIR"
        if [[ "$status" != 0 ]]; then exit "$status"; fi
    done
done
"$PYTHON" scripts/summarize_sdpo.py "$RUN_DIR"
echo "Finished: $RUN_DIR/SUMMARY.md"
