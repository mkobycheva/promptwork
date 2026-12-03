#!/usr/bin/env bash
#SBATCH --job-name=promptwork-synth
#SBATCH --gres=gpu:2                # 2 x 80 GB (A100/H100). For 4 x 40-48 GB use gpu:4 and edit config.env
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm_%j.out
# Fill these in for your cluster (ask the admins / see `sinfo`):
##SBATCH --partition=gpu
##SBATCH --account=your_project
##SBATCH --constraint=a100_80gb

# Submit from the project folder:  sbatch cluster/job.sbatch
# Watch:                            tail -f logs/slurm_<jobid>.out
# If your cluster uses modules, load them here, for example:
#   module load cuda/12.1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv
bash cluster/run.sh
