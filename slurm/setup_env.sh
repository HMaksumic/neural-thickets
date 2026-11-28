#!/usr/bin/env bash
# Run once on the Engaging LOGIN node (has internet), from the repo dir:  bash slurm/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
mkdir -p "$HF_HOME"
if [ ! -x "$THICKETS_ENV/bin/python" ]; then
  conda create -y -q -p "$THICKETS_ENV" python=3.11 pip
fi
export PATH="$THICKETS_ENV/bin:$PATH"
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, '| datasets', datasets.__version__)"
python scripts/prefetch.py --model EleutherAI/pythia-410m-deduped --steps 16000 143000
# jobs run with HF offline flags: verify everything loads from cache alone
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python - <<'PY'
from transformers import AutoConfig, AutoTokenizer
from src.data import TASKS, load_splits
for t in TASKS: print("offline", t, {k: len(v) for k, v in load_splits(t).items()})
for s in (16000, 143000):
    AutoConfig.from_pretrained("EleutherAI/pythia-410m-deduped", revision=f"step{s}")
    AutoTokenizer.from_pretrained("EleutherAI/pythia-410m-deduped", revision=f"step{s}")
print("offline cache OK")
PY
python -m pytest tests/test_metrics.py tests/test_calibrate.py tests/test_perturb_multi.py -q -p no:cacheprovider
echo "SETUP OK"
