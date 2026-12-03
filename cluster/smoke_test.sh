#!/usr/bin/env bash
# 10-second check that the scripts work on this machine (no GPU, no model: the "fake" backend).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 synthetic/simulate.py --base data/wildfeedback_selected.jsonl --n 6 --variants 2 --workers 3 \
    --backend fake --seed 1 --out-dir /tmp/promptwork_smoke | tail -n 4
python3 synthetic/generate.py --base data/wildfeedback_selected.jsonl --n 3 --backend fake \
    --out-dir /tmp/promptwork_smoke | tail -n 2
python3 synthetic/to_rdf.py /tmp/promptwork_smoke/simulated_*.jsonl --out /tmp/promptwork_smoke/all.ttl | tail -n 2
echo "smoke test OK"
