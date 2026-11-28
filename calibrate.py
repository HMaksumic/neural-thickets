"""sigma calibration at the final checkpoint, split A ONLY (pre-registered rule in CLAUDE.md §3).

    python calibrate.py --device mps

Absolute mode, 20 calibration seeds (10000-10019, disjoint from sweep seeds), sigma grid defined
by mean relative noise r in {0.5, 1, 2, 3.5, 5}%: sigma_abs = r / (sum_t n_t/RMS_t / sum_t n_t).
Writes results/calibration/<stamp>/{runs.csv, summary.json, hist.png, config.json}.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import CHANCE, DATASET_SPECS, SAMPLE_SEED, TASKS
from src.metrics import binomial_se
from src.perturb import PERTURB_SETS, CheckpointWeights, generate_noise, param_specs, perturbed_params, set_weights
from src.runner import SHARED_CONTEXT_TASKS, append_rows, encode_tasks, eval_tasks, result_rows, strict_fp32, sync
from src.score import PRIMARY_SCORE, load_model

SIGMA_ABS_CAP = 0.005      # paper's density sigma; upper limit for the pre-registered extension
MAX_EXTRA = 2


def rule_stats(df: pd.DataFrame, base: dict) -> pd.DataFrame:
    """Per sigma: per-task median gain (pts) on A, avg over tasks, eligibility (pre-registered rule)."""
    out = []
    for sigma, g in df.groupby("sigma"):
        rec = {"sigma_abs": sigma}
        meds, floor_ok = [], True
        for t in TASKS:
            gains = 100 * (g[g.task == t].acc.to_numpy() - base[t])
            med = float(np.median(gains)); meds.append(med)
            floor = 100 * (CHANCE[t] + binomial_se(CHANCE[t], 200))
            rec[f"med_{t}"] = med
            rec[f"n_ge_base_{t}"] = int((gains >= -1e-6).sum())
            rec[f"n_gt_base_{t}"] = int((gains > 1e-6).sum())
            rec[f"n_seeds_{t}"] = int(gains.size)
            floor_ok &= 100 * base[t] + med > floor + 1e-9
        rec["avg_med"] = float(np.mean(meds))
        rec["no_task_at_chance"] = bool(floor_ok)
        rec["eligible"] = bool(-5 - 1e-9 <= rec["avg_med"] <= -1 + 1e-9 and floor_ok)
        out.append(rec)
    return pd.DataFrame(out).sort_values("sigma_abs").reset_index(drop=True)


def next_extra_sigma(stats: pd.DataFrame) -> float | None:
    """Pre-registered fallback when nothing is eligible."""
    s = stats.sort_values("sigma_abs")
    if (s.avg_med > -1).all():
        nxt = 2 * s.sigma_abs.max()
        return nxt if nxt <= SIGMA_ABS_CAP + 1e-12 else None
    for (_, lo), (_, hi) in zip(s.iterrows(), s.iloc[1:].iterrows()):
        if lo.avg_med > -1 and hi.avg_med < -5:
            return math.sqrt(lo.sigma_abs * hi.sigma_abs)
    return None


def choose(stats: pd.DataFrame):
    el = stats[stats.eligible]
    if el.empty:
        return None
    return float(el.loc[(el.avg_med + 3).abs().idxmin(), "sigma_abs"])


def plot_hist(df, base, stats, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2, GRID, BLUE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    sigmas = sorted(df.sigma.unique())
    fig, axes = plt.subplots(len(sigmas), len(TASKS), figsize=(3.4 * len(TASKS), 1.9 * len(sigmas)),
                             sharex=True, squeeze=False, facecolor=SURF)
    allg = 100 * (df.acc - df.task.map(base))
    lo, hi = math.floor(allg.min()) - 1, math.ceil(max(allg.max(), 0)) + 1
    bins = np.arange(lo - 0.25, hi + 0.5, 1.0)
    for i, s in enumerate(sigmas):
        r = stats.set_index("sigma_abs").loc[s]
        for j, t in enumerate(TASKS):
            ax = axes[i, j]; ax.set_facecolor(SURF)
            g = 100 * (df[(df.sigma == s) & (df.task == t)].acc - base[t])
            ax.hist(g, bins=bins, color=BLUE, edgecolor=SURF, linewidth=1.5)
            ax.axvline(0, color=INK2, linewidth=1)
            ax.axvline(r[f"med_{t}"], color=INK, linewidth=1.5, linestyle=(0, (3, 2)))
            ax.text(0.02, 0.95, f"median {r[f'med_{t}']:+.2f}  >base {r[f'n_gt_base_{t}']}/{r[f'n_seeds_{t}']}",
                    transform=ax.transAxes, fontsize=8, color=INK2, va="top", zorder=5,
                    bbox=dict(facecolor=SURF, edgecolor="none", pad=1.5, alpha=0.9))
            ax.set_ylim(0, ax.get_ylim()[1] * 1.25)            # headroom for the label
            ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
            ax.tick_params(colors=INK2, labelsize=8)
            if i == 0: ax.set_title(t, fontsize=10, color=INK)
            if j == 0: ax.set_ylabel(f"σ_abs={s:.2e}\nr={100*r['r']:.2g}%", fontsize=8, color=INK)
            if i == len(sigmas) - 1: ax.set_xlabel("acc_A − base_A (points)", fontsize=8, color=INK2)
    fig.suptitle("σ calibration, step143000, split A, char-normalized: seeds per 1-pt bin "
                 "(solid = base, dashed = median)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m-deduped")
    ap.add_argument("--step", type=int, default=143000)
    ap.add_argument("--rel-grid", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.035, 0.05])
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-batch-tokens", type=int, default=8192)
    ap.add_argument("--shared-batch-tokens", type=int, default=2048)
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--exact-out", action="store_true",
                    help="write to --out as-is (no timestamp subdir); if it already has summary.json, reuse it and exit")
    ap.add_argument("--perturb", default="matrices", choices=PERTURB_SETS)
    ap.add_argument("--max-extra", type=int, default=MAX_EXTRA, help="max pre-registered extension values")
    ap.add_argument("--dtype", default="float32", choices=["float32"])
    ap.add_argument("--pristine-device", default=None, help="default: cpu on mps (memory-tight), else --device")
    args = ap.parse_args()

    out = Path(args.out) if args.exact_out else Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.exact_out and (out / "summary.json").exists():
        s = json.loads((out / "summary.json").read_text())
        print(f"calibration already done in {out}: CHOSEN sigma_abs = {s['chosen_sigma_abs']}  sigma_rel = {s['chosen_sigma_rel']}")
        return
    if args.exact_out and out.exists():          # incomplete previous attempt: start clean, keep the old one
        out.rename(out.with_name(out.name + "_incomplete_" + datetime.now().strftime("%Y%m%d-%H%M%S")))
    out.mkdir(parents=True, exist_ok=False)
    strict_fp32()
    pdev = args.pristine_device or ("cpu" if args.device == "mps" else args.device)
    csv = out / "runs.csv"
    model, tok = load_model(args.model, f"step{args.step}", device=args.device)
    specs = param_specs(model, PERTURB_SETS[args.perturb][0]); params = perturbed_params(model, specs)
    ckpt = CheckpointWeights(model, specs, device=pdev)
    factor = ckpt.mean_relative_noise("absolute", 1.0)          # sum n_t/RMS_t / sum n_t
    grid = [r / factor for r in args.rel_grid]
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    cfg = dict(vars(args), primary_score=PRIMARY_SCORE, split="A only", sigma_mode="absolute",
               rel_noise_factor=factor, sigma_abs_grid=grid, seeds=seeds, perturbed=PERTURB_SETS[args.perturb][1], tf32=False,
               n_perturbed=sum(ckpt.numel), shared_context_tasks=SHARED_CONTEXT_TASKS,
               sample_seed=SAMPLE_SEED, datasets=DATASET_SPECS, torch=torch.__version__, dtype=str(model.dtype))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"rel-noise factor {factor:.3f}; sigma_abs grid {[f'{s:.3e}' for s in grid]}", flush=True)

    encs = encode_tasks(tok, splits=("A",))
    res = eval_tasks(model, encs, args.max_batch_tokens, shared_batch_tokens=args.shared_batch_tokens)
    append_rows(csv, result_rows(args.model, args.step, "none", 0.0, -1, res, encs))
    base = {t: res[t]["acc"][PRIMARY_SCORE] for t in TASKS}
    print("base A (char):", {t: round(100 * v, 1) for t, v in base.items()}, flush=True)

    def run(sigmas):
        for seed in seeds:
            t0 = time.perf_counter()
            noise = generate_noise(seed, specs, device=pdev)
            tn = time.perf_counter() - t0
            rows = []
            for s in sigmas:
                set_weights(params, ckpt, noise, ckpt.scales("absolute", s))
                rows += result_rows(args.model, args.step, "absolute", s, seed, eval_tasks(model, encs, args.max_batch_tokens, shared_batch_tokens=args.shared_batch_tokens), encs)
            set_weights(params, ckpt)
            sync(args.device)
            append_rows(csv, rows)
            print(f"seed {seed}: noise {tn:.1f}s, {len(sigmas)} sigmas in {time.perf_counter() - t0:.1f}s", flush=True)

    run(grid)
    extra = []
    while True:
        df = pd.read_csv(csv); df = df[(df.seed >= 0) & (df.score_type == PRIMARY_SCORE) & (df.split == "A")]
        stats = rule_stats(df, base); stats["r"] = stats.sigma_abs * factor
        chosen = choose(stats)
        if chosen is not None or len(extra) >= args.max_extra:
            break
        nxt = next_extra_sigma(stats)
        if nxt is None:
            break
        print(f"no eligible sigma; pre-registered extension -> {nxt:.3e}", flush=True)
        extra.append(nxt); run([nxt])

    summary = {"base_A": base, "rel_noise_factor": factor, "extra_sigmas": extra, "max_extra": args.max_extra,
               "chosen_sigma_abs": chosen,
               "chosen_sigma_rel": None if chosen is None else ckpt.sigma_rel_matching(chosen),
               "table": stats.to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_hist(df, base, stats, out / "hist.png")
    pd.set_option("display.width", 250)
    print(stats.round(3).to_string(index=False))
    print(f"\nCHOSEN sigma_abs = {chosen}  sigma_rel = {summary['chosen_sigma_rel']}\nwrote {out}")


if __name__ == "__main__":
    main()
