"""Base-accuracy check across checkpoints (no perturbations).

    python base_check.py --model EleutherAI/pythia-410m-deduped \
        --steps 1000 4000 16000 32000 64000 143000 --device mps

Writes (never overwrites) to results/base_check/<stamp>/:
  runs.csv      rows in the results schema (seed=-1, sigma=0, sigma_mode="none")
  preds/*.npz   per-item predictions + per-choice scores (both score types), gold, uids
  config.json
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import DATASET_SPECS, N_SPLIT_A, SAMPLE_SEED, TASKS, load_splits
from src.score import PRIMARY_SCORE, encode, evaluate, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m-deduped")
    ap.add_argument("--steps", type=int, nargs="+", default=[1000, 4000, 16000, 32000, 64000, 143000])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-batch-tokens", type=int, default=8192)
    ap.add_argument("--out", default="results/base_check")
    args = ap.parse_args()

    out = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / "preds").mkdir(parents=True, exist_ok=False)
    cfg = dict(vars(args), primary_score=PRIMARY_SCORE, sample_seed=SAMPLE_SEED, n_split_a=N_SPLIT_A,
               datasets=DATASET_SPECS, dtype="float32", torch=torch.__version__)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    splits = {t: load_splits(t) for t in TASKS}
    encs, tok = None, None
    for step in args.steps:
        t0 = time.perf_counter()
        model, tok_s = load_model(args.model, f"step{step}", device=args.device)
        t_load = time.perf_counter() - t0
        if encs is None:                     # tokenizer is shared across checkpoints: encode once
            tok = tok_s
            encs = {t: encode(tok, splits[t]["A"] + splits[t]["B"]) for t in TASKS}
        rows = []
        for t in TASKS:
            n_a = len(splits[t]["A"])
            r = evaluate(model, encs[t], max_batch_tokens=args.max_batch_tokens)
            uids = np.array([e.uid for e in splits[t]["A"] + splits[t]["B"]])
            np.savez_compressed(out / "preds" / f"{args.model.split('/')[-1]}_step{step}_{t}_base.npz",
                                gold=encs[t].gold, uids=uids, n_a=n_a,
                                **{f"pred_{st}": p for st, p in r["pred"].items()},
                                **{f"scores_{st}": s for st, s in r["scores"].items()})
            ts = datetime.now().isoformat(timespec="seconds")
            for st, pred in r["pred"].items():
                c = pred == encs[t].gold
                for split, sl in (("A", slice(0, n_a)), ("B", slice(n_a, None))):
                    rows.append(dict(model=args.model, step=step, task=t, sigma_mode="none", sigma=0.0,
                                     seed=-1, split=split, acc=float(c[sl].mean()), n=int(c[sl].size),
                                     score_type=st, timestamp=ts))
            acc = {(x["score_type"], x["split"]): 100 * x["acc"] for x in rows if x["task"] == t}
            print(f"step{step:>6} {t:9s} char A/B {acc['char', 'A']:.1f}/{acc['char', 'B']:.1f}  "
                  f"sum A/B {acc['sum', 'A']:.1f}/{acc['sum', 'B']:.1f}  ({r['seconds']:.1f}s)", flush=True)
        df = pd.DataFrame(rows)
        f = out / "runs.csv"
        df.to_csv(f, mode="a", header=not f.exists(), index=False)   # append after every checkpoint
        print(f"step{step} load {t_load:.1f}s", flush=True)
        del model
        if args.device == "mps":
            torch.mps.empty_cache()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
