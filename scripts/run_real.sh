#!/usr/bin/env bash
# Run manually from a normal terminal (MPS is unavailable in the Codex sandbox).
# Resume: bash scripts/run_real.sh results/real_runs/<previous timestamp>
set -euo pipefail

PYTHON="${PYTHON:-.venv/bin/python}"   # Neural dependencies are in .venv, not .baseline/venv.
DEVICE="${DEVICE:-mps}"              # mps on this Mac; override with cpu or cuda.
ONLY="${ONLY:-all}"                  # all or one of the four run names below.
DOWNLOAD_MODELS="${DOWNLOAD_MODELS:-0}" # 1 = online once; default = cached snapshots only.
WILDCHAT_INPUT="${WILDCHAT_INPUT:-data/wildchat/wildchat_english_7d6490e4_s0-7_f0.05.jsonl}"
WILDFEEDBACK_INPUT="${WILDFEEDBACK_INPUT:-data/wildfeedback/wildfeedback_English_33d02fbd_f0.05.jsonl}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ "$PYTHON" != /* ]]; then PYTHON="$ROOT/$PYTHON"; fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: bash scripts/run_real.sh [RESULT_DIRECTORY]'
    echo 'Environment: PYTHON=.venv/bin/python DEVICE=mps DOWNLOAD_MODELS=0'
    echo 'ONLY=all|wildchat_gaussian|wildfeedback_gaussian|wildchat_combined|wildfeedback_combined'
    echo 'Completed runs are skipped; incomplete outputs are preserved, not overwritten.'
    exit 0
fi
case "$ONLY" in
    all|wildchat_gaussian|wildfeedback_gaussian|wildchat_combined|wildfeedback_combined) ;;
    *) echo 'Invalid ONLY run name; see --help.' >&2; exit 2 ;;
esac
RUN_DIR="${1:-results/real_runs/$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$RUN_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

for input in "$WILDCHAT_INPUT" "$WILDFEEDBACK_INPUT"; do
    [[ -f "$input" ]] || { echo "Missing prepared JSONL: $input" >&2; exit 1; }
done
"$PYTHON" - "$DEVICE" <<'PY'
import sys, torch
import sentence_transformers
assert sys.argv[1] in ('cpu', 'cuda', 'mps'), 'DEVICE must be cpu, cuda or mps'
if sys.argv[1] == 'mps' and not torch.backends.mps.is_available():
    raise SystemExit('MPS unavailable here; use a normal Mac terminal, or set DEVICE=cpu.')
if sys.argv[1] == 'cuda' and not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable; choose another DEVICE.')
print(f'Interpreter: {sys.executable}; device: {sys.argv[1]}')
PY

if [[ "$DOWNLOAD_MODELS" == 1 ]]; then
    # Pinned model snapshots, no datasets. Upper bounds from the pinned repo trees.
    echo 'Model download upper bounds: embedding 1,207,470,234 B; observer 999,586,347 B (2.207 GB total before cache).'
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$PYTHON" examples/prepare_combined_models.py \
        --config configs/combined_pilot.json > "$RUN_DIR/model_prepare.stdout.log" 2> "$RUN_DIR/model_prepare.stderr.log"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# The model preflight never makes a network request. Persist paths for this run.
"$PYTHON" - "$RUN_DIR/model_snapshots.json" <<'PY'
import json,sys
from pathlib import Path
from huggingface_hub import snapshot_download
config=json.loads(Path('configs/combined_pilot.json').read_text())
paths={}
for role in ('embed','observer'):
    paths[role]=snapshot_download(config[f'{role}_model'], revision=config[f'{role}_revision'],
        local_files_only=True, allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken'])
record={'paths':paths,'models':{r:{'repo':config[f'{r}_model'],'revision':config[f'{r}_revision']} for r in paths}}
target=Path(sys.argv[1])
if target.exists() and json.loads(target.read_text()) != record:
    raise SystemExit('Model snapshots changed; use a new run directory.')
target.write_text(json.dumps(record,indent=2)+'\n')
PY
EMBED_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["paths"]["embed"])' "$RUN_DIR/model_snapshots.json")"

job_pid=''
interrupted() {
    trap - INT TERM
    if [[ -n "$job_pid" ]]; then kill -TERM "$job_pid" 2>/dev/null || true; fi
    echo 'Stopped. Partial outputs retained; no automatic restart.' >&2
    "$PYTHON" scripts/summarize_real.py "$RUN_DIR" || true
    exit 130
}
trap interrupted INT TERM
failures=0
run_one() {
    local name="$1" source="$2"; shift 2
    if [[ "$ONLY" != all && "$ONLY" != "$name" ]]; then return; fi
    local output="$RUN_DIR/$name" status
    if [[ -e "$output" ]]; then
        if "$PYTHON" scripts/summarize_real.py check "$RUN_DIR" "$name"; then
            echo "SKIP $name: completed output exists."
        else
            echo "SKIP $name: incomplete/unverified output exists; preserve it and use a new run directory to retry." >&2
            failures=$((failures + 1))
        fi
        return
    fi
    echo "START $name ($DEVICE); logs: $RUN_DIR/$name.{stdout,stderr}.log"
    "$PYTHON" scripts/summarize_real.py record "$RUN_DIR" "$name" start "$DEVICE" "$source" "$@"
    "$@" > "$RUN_DIR/$name.stdout.log" 2> "$RUN_DIR/$name.stderr.log" &
    job_pid=$!
    if wait "$job_pid"; then status=0; else status=$?; fi
    job_pid=''
    "$PYTHON" scripts/summarize_real.py record "$RUN_DIR" "$name" finish "$status"
    echo "END $name: exit=$status"
    if [[ "$status" != 0 ]]; then failures=$((failures + 1)); fi
    "$PYTHON" scripts/summarize_real.py "$RUN_DIR"
}

# The Gaussian CLI lacks --device; use its existing injectable embedder factory.
GAUSSIAN='import sys; from functools import partial; from promptwork import SentenceTransformerEmbedder; from promptwork.loaders.__main__ import gaussian_main; device=sys.argv.pop(1); gaussian_main(embedder_class=partial(SentenceTransformerEmbedder, device=device))'
run_one wildchat_gaussian "$WILDCHAT_INPUT" "$PYTHON" -c "$GAUSSIAN" "$DEVICE" \
    --input "$WILDCHAT_INPUT" --languages English --n-per-language 100 --seed 42 \
    --model "$EMBED_PATH" --no-text --run-dir "$RUN_DIR/wildchat_gaussian"
run_one wildfeedback_gaussian "$WILDFEEDBACK_INPUT" "$PYTHON" -c "$GAUSSIAN" "$DEVICE" \
    --input "$WILDFEEDBACK_INPUT" --languages English --n-per-language 100 --seed 42 \
    --model "$EMBED_PATH" --no-text --run-dir "$RUN_DIR/wildfeedback_gaussian"

# Define first-200 windows before the existing combined candidate eligibility filter.
# Prefix files contain public-dataset text and must stay local (results/ is ignored).
for source in wildchat wildfeedback; do
    if [[ "$ONLY" != all && "$ONLY" != "${source}_combined" ]]; then continue; fi
    if [[ "$source" == wildchat ]]; then input="$WILDCHAT_INPUT"; else input="$WILDFEEDBACK_INPUT"; fi
    prefix="$RUN_DIR/${source}_first200.jsonl"
    "$PYTHON" - "$input" "$prefix" <<'PY'
import itertools,sys
from pathlib import Path
with open(sys.argv[1],encoding='utf-8') as src:
    text=''.join(itertools.islice(src,200))
target=Path(sys.argv[2])
if target.exists() and target.read_text(encoding='utf-8') != text:
    raise SystemExit('Input prefix changed; use a new run directory.')
if not target.exists(): target.write_text(text,encoding='utf-8')
PY
    run_one "${source}_combined" "$prefix" "$PYTHON" demo-andrii/combined.py \
        --jsonl "$prefix" --language English --limit 200 --seed 42 --select top --screen-top 20 \
        --real --device "$DEVICE" --no-text --run-dir "$RUN_DIR/${source}_combined"
done
"$PYTHON" scripts/summarize_real.py "$RUN_DIR"
echo "Finished: $RUN_DIR/SUMMARY.md ($failures failed/incomplete runs)"
[[ "$failures" == 0 ]]
