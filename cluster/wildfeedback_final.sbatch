#!/usr/bin/env bash
# WildFeedback final run (docs/FINAL_RUN.md) on JUPITER: Qwen2.5-14B, axes information-gain, forward, hindsight.
# Submit from the repository root:  sbatch cluster/wildfeedback_final.sbatch
#SBATCH --job-name=wf-qwen14b-final
#SBATCH --account=e-dev-2026d09-075
#SBATCH --partition=booster
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
#SBATCH --output=logs/wf_final_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs results

# Python env with CUDA PyTorch for ARM (the one built for the synthetic runs) and the model cache in scratch
VENV="${VENV:-$HOME/promptwork/.venv}"
source "$VENV/bin/activate"
export HF_HOME="${HF_HOME:-/e/scratch/e-dev-2026d09-075/kravchuk1/hf_cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1      # compute nodes have no internet: models must be downloaded first
export CUDA_VISIBLE_DEVICES=0                        # one GH200 (96 GB) is enough for the 14B model

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__)"

OUT=results/wildfeedback-qwen14b-final
[ -e "$OUT" ] && OUT="${OUT}-${SLURM_JOB_ID:-$(date +%s)}"   # never overwrite an earlier run
echo "run dir: $OUT"
python -m promptwork score --axes information-gain,forward,hindsight \
  --config configs/wildfeedback_final.json \
  --run-dir "$OUT"
echo "done: $OUT"
