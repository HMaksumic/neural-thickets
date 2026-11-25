#!/usr/bin/env bash
# One-time setup on the GPU pod. Run from the repo root on the pod:  bash pod/setup.sh [steps...]
# Default steps = pilot grid. Pass the full grid later: bash pod/setup.sh 512 1000 2000 4000 8000 16000 32000 143000
set -euo pipefail
cd "$(dirname "$0")/.."
STEPS=("${@:-16000 143000}"); STEPS=(${STEPS[@]})
MODEL=EleutherAI/pythia-410m-deduped

command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux rsync; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# HF cache on the big disk if there is one (pod storage is wiped on termination anyway)
if [ -d /workspace ] && [ -w /workspace ]; then export HF_HOME=/workspace/hf; else export HF_HOME=$HOME/hf; fi
grep -q "HF_HOME=" ~/.bashrc 2>/dev/null || echo "export HF_HOME=$HF_HOME" >> ~/.bashrc
mkdir -p "$HF_HOME"; df -h "$HF_HOME" | tail -1

python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python - <<'PY'
import torch, transformers, datasets
assert torch.cuda.is_available(), "CUDA not available: check the torch wheel vs the pod's driver"
print("torch", torch.__version__, "cuda", torch.version.cuda, "| gpu", torch.cuda.get_device_name(0),
      "| transformers", transformers.__version__, "| datasets", datasets.__version__)
PY
python pod/prefetch.py --model "$MODEL" --steps "${STEPS[@]}"
python -m pytest tests/test_metrics.py tests/test_calibrate.py tests/test_perturb_multi.py tests/test_perturb.py -q -p no:cacheprovider
echo "SETUP OK"
