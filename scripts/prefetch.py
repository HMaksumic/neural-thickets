"""Download datasets (pinned revisions) and checkpoints (safetensors only) into the HF cache."""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root
from huggingface_hub import snapshot_download
from src.data import TASKS, load_splits

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--steps", type=int, nargs="+", required=True)
args = ap.parse_args()
for t in TASKS:
    sp = load_splits(t); print(f"{t}: A={len(sp['A'])} B={len(sp['B'])}", flush=True)
for s in args.steps:
    t0 = time.time()
    snapshot_download(args.model, revision=f"step{s}", allow_patterns=["*.json", "model.safetensors"])
    print(f"step{s} downloaded in {time.time() - t0:.0f}s", flush=True)
