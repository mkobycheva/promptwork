#!/usr/bin/env bash
# Full run on a GPU node: start both models, simulate the dialogues, export RDF, stop the models.
# Usage (interactive GPU node):  bash cluster/run.sh
#        (batch job):            sbatch cluster/job.sbatch   (calls this script)
# Any extra arguments are passed to simulate.py, e.g.:  bash cluster/run.sh --n 20 --families date,hotel
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.env
source "$VENV_DIR/bin/activate"
mkdir -p logs "$OUT_DIR"

trap 'bash cluster/serve.sh stop' EXIT      # always stop the servers, also on errors / scancel
bash cluster/serve.sh

python3 synthetic/simulate.py \
    --base data/wildfeedback_selected.jsonl \
    --backend openai \
    --base-url "http://127.0.0.1:$USER_PORT/v1" --user-model "$USER_MODEL" \
    --assistant-base-url "http://127.0.0.1:$ASSISTANT_PORT/v1" --assistant-model "$ASSISTANT_MODEL" \
    --assistant-max-tokens "$ASSISTANT_MAX_TOKENS" \
    --n "$N_DIALOGUES" --variants "$VARIANTS" --workers "$WORKERS" \
    --user-turns "$USER_TURNS" --families "$FAMILIES" --languages "$LANGUAGES" \
    --seed "$SEED" --out-dir "$OUT_DIR" "$@" | tee "logs/simulate_$(date +%Y%m%d_%H%M%S).log"

# knowledge graph of the newest result
latest=$(ls -t "$OUT_DIR"/simulated_*.jsonl | head -n 1)
python3 synthetic/to_rdf.py "$latest" --query | tail -n 40
echo
echo "results: $latest (+ _review.md, .ttl). Copy them back and open synthetic/viewer.html."
