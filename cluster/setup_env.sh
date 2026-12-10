#!/usr/bin/env bash
# One-time setup: Python environment with vLLM (run on a node with internet, e.g. the login node).
# Usage: bash cluster/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.env

# If your cluster uses modules, load Python/CUDA first, for example:
#   module load python/3.11 cuda/12.1
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 9), "need Python 3.9+"'

if [ ! -d "$VENV_DIR" ]; then
  "$PY" -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
pip install --upgrade pip
# Pinned: vLLM 0.11 breaks with transformers 5.x (Qwen2Tokenizer ... all_special_tokens_extended).
# On ARM GPUs (e.g. GH200) install CUDA torch first, with Python 3.12:
#   pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
pip install "vllm==0.11.0" "transformers>=4.56,<5" rdflib

python - <<'EOF'
import vllm, rdflib, torch, transformers
print("vllm", vllm.__version__, "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| transformers", transformers.__version__, "| rdflib", rdflib.__version__)
assert torch.version.cuda, "torch has no CUDA (CPU-only build) - see the ARM note above"
EOF

# Optional: download the weights now (login node), so the GPU job does not spend time on it.
if [ "${1:-}" = "--download" ]; then
  python - <<EOF
from huggingface_hub import snapshot_download
for m in ["$USER_MODEL", "$ASSISTANT_MODEL"]:
    print("downloading", m); snapshot_download(m)
EOF
fi
echo "done. Next: sbatch cluster/job.sbatch  (or: bash cluster/run.sh on an interactive GPU node)"
