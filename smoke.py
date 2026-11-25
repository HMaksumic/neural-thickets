"""End-to-end smoke test: base accuracy + a few perturbed seeds at one sigma, with timing.

    python smoke.py --model EleutherAI/pythia-70m-deduped --step 143000 --sigma 0.002 --n-seeds 5

Writes rows in the results schema to results/smoke/runs_<timestamp>.csv (never overwrites).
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

from src.data import CHANCE, DATASET_SPECS, SAMPLE_SEED, TASKS, load_splits
from src.perturb import Perturber
from src.score import PRIMARY_SCORE, encode, evaluate, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-70m-deduped")
    ap.add_argument("--step", type=int, default=143000)
    ap.add_argument("--sigma", type=float, default=0.002)
    ap.add_argument("--sigma-mode", default="absolute", choices=["absolute", "relative"])
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-batch-tokens", type=int, default=16384)
    ap.add_argument("--out", default="results/smoke")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = out / f"runs_{stamp}.csv"

    t0 = time.perf_counter()
    model, tok = load_model(args.model, f"step{args.step}", device=args.device)
    t_load = time.perf_counter() - t0

    # Encode A+B together per task; split accuracies by index afterwards.
    encs, n_a = {}, {}
    for t in TASKS:
        sp = load_splits(t)
        encs[t] = encode(tok, sp["A"] + sp["B"]); n_a[t] = len(sp["A"])

    t0 = time.perf_counter()
    pert = Perturber(model)
    t_pristine = time.perf_counter() - t0

    rows, timing = [], {"load_s": t_load, "pristine_copy_s": t_pristine, "apply_s": [], "eval_s": {t: [] for t in TASKS}}

    def record(seed, sigma, res, enc, task):
        for st, pred in res["pred"].items():
            correct = pred == enc.gold
            for split, sl in (("A", slice(0, n_a[task])), ("B", slice(n_a[task], None))):
                rows.append(dict(model=args.model, step=args.step, task=task, sigma_mode=args.sigma_mode,
                                 sigma=sigma, seed=seed, split=split, acc=float(correct[sl].mean()),
                                 n=int(correct[sl].size), score_type=st,
                                 timestamp=datetime.now().isoformat(timespec="seconds")))

    def run_all(seed, sigma):
        for t in TASKS:
            res = evaluate(model, encs[t], max_batch_tokens=args.max_batch_tokens)
            timing["eval_s"][t].append(res["seconds"])
            record(seed, sigma, res, encs[t], t)

    run_all(-1, 0.0)                                       # base
    for seed in range(args.n_seeds):
        t0 = time.perf_counter(); pert.apply(seed, args.sigma, args.sigma_mode)
        timing["apply_s"].append(time.perf_counter() - t0)
        run_all(seed, args.sigma)
        pert.restore()

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    cfg = dict(vars(args), primary_score=PRIMARY_SCORE, sample_seed=SAMPLE_SEED, datasets=DATASET_SPECS, perturbed="all parameters",
               n_perturbed_params=pert.n_perturbed, torch=torch.__version__, threads=torch.get_num_threads(),
               mean_relative_noise=pert.mean_relative_noise(args.sigma, args.sigma_mode))
    (out / f"config_{stamp}.json").write_text(json.dumps(cfg, indent=2, default=str))

    # ------------------------------------------------------------------ report
    pd.set_option("display.width", 200)
    print(f"\nwrote {csv_path}")
    print(f"perturbed params: {pert.n_perturbed:,}   mean relative noise (sigma/RMS): {cfg['mean_relative_noise']:.4f}")
    base = df[df.seed == -1].pivot_table(index="task", columns=["score_type", "split"], values="acc")
    print(f"\nBASE accuracy (n_A={n_a[TASKS[0]]}, n_B={len(encs[TASKS[0]].gold) - n_a[TASKS[0]]}):\n", (base * 100).round(1))
    print("chance:", {t: CHANCE[t] * 100 for t in TASKS})
    p = df[df.seed >= 0].copy()
    b = df[df.seed == -1].set_index(["task", "split", "score_type"]).acc
    p["delta_pts"] = 100 * (p.acc - b.loc[list(zip(p.task, p.split, p.score_type))].values)
    print(f"\nPERTURBED (sigma_{args.sigma_mode}={args.sigma}): acc - base, points, per seed")
    print(p.pivot_table(index=["task", "score_type", "split"], columns="seed", values="delta_pts").round(1))
    print("\nTIMING")
    print(f"  load model {t_load:.1f}s, pristine copy {t_pristine:.2f}s, apply perturbation "
          f"{np.mean(timing['apply_s']):.2f}s/seed")
    for t in TASKS:
        e = encs[t]
        print(f"  {t:9s} eval (400 items, {len(e.seqs)} seqs, {sum(map(len, e.seqs)):,} tokens): "
              f"{np.mean(timing['eval_s'][t]):.2f}s mean, {np.std(timing['eval_s'][t]):.2f}s sd over {len(timing['eval_s'][t])} evals")
    per_seed = np.mean(timing["apply_s"]) + sum(np.mean(v) for v in timing["eval_s"].values())
    print(f"  => one seed, all 3 tasks, A+B: {per_seed:.1f}s")


if __name__ == "__main__":
    main()
