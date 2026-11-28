"""Pilot analysis: density (>=, strict, ties), held-out survival + lift, A/B gain correlation,
spectral discordance, mini-RandOpt, noise floors, timing. CPU only.

    python analyze_pilot.py results/engaging/pilot_410m results/engaging/pilot_410m_r2 --out results/engaging/analysis

Definitions follow CLAUDE.md §3. Accuracies in %, gains in points. Primary score = char.
Mini-RandOpt reference ("random-K"): majority vote of K seeds drawn at random, ignoring split A,
averaged over 2000 draws. Same voting, no selection, so the gap to top-K isolates the value of
selecting on A.
Prediction flip rate vs base (flip_*_EXPL) is EXPLORATORY, not pre-registered.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import metrics as M
from src.data import CHANCE, N_SPLIT_A, TASKS, load_splits

KS = (1, 5, 10)
MARGINS = (0, 1, 2)


def fisher_ci(r, n, z=1.96):
    if not np.isfinite(r) or n < 4:
        return (np.nan, np.nan)
    f = np.arctanh(np.clip(r, -0.999999, 0.999999)); se = 1 / np.sqrt(n - 3)
    return float(np.tanh(f - z * se)), float(np.tanh(f + z * se))


def load_run(d: Path):
    df = pd.read_csv(d / "runs.csv")
    cfg = json.loads((d / "config.json").read_text())
    preds = {int(re.search(r"seed_(\d+)", f.name).group(1)): np.load(f) for f in sorted((d / "preds").glob("seed_*.npz"))}
    base = np.load(d / "preds" / "base.npz")
    log = (d / "sweep.log").read_text() if (d / "sweep.log").exists() else ""
    return df, cfg, preds, base, log


def per_condition(df, preds, base_npz, gold, score):
    rows, gains = [], {}
    b = df[df.seed == -1]
    p = df[df.seed >= 0]
    for (step, mode), g in p[p.score_type == score].groupby(["step", "sigma_mode"]):
        for t in TASKS:
            bA = b[(b.step == step) & (b.task == t) & (b.split == "A") & (b.score_type == score)].acc.item()
            bB = b[(b.step == step) & (b.task == t) & (b.split == "B") & (b.score_type == score)].acc.item()
            gt = g[g.task == t].pivot_table(index="seed", columns="split", values="acc").sort_index()
            aA, aB = gt["A"].to_numpy(), gt["B"].to_numpy(); seeds = gt.index.to_numpy()
            gains[(step, mode, t)] = (100 * (aA - bA), 100 * (aB - bB), seeds)
            r = dict(step=step, mode=mode, task=t, n_seeds=len(aA), base_A=100 * bA, base_B=100 * bB,
                     chance=100 * CHANCE[t], se_A=100 * M.binomial_se(bA, 200), se_B=100 * M.binomial_se(bB, 600),
                     med_gain_A=float(np.median(100 * (aA - bA))), med_gain_B=float(np.median(100 * (aB - bB))))
            for m in MARGINS:
                d = M.density(aA, bA, m)
                r[f"delta{m}"] = d["delta"]; r[f"delta{m}_strict"] = d["delta_strict"]
                s = M.survival(aA, bA, aB, bB, m); ss = M.survival(aA, bA, aB, bB, m, strict=True)
                r[f"surv{m}_n"] = s["n_selected"]; r[f"surv{m}"] = s["survival"]; r[f"surv{m}_marg"] = s["marginal_B"]; r[f"surv{m}_lift"] = s["lift"]
                r[f"surv{m}s_n"] = ss["n_selected"]; r[f"surv{m}s"] = ss["survival"]; r[f"surv{m}s_marg"] = ss["marginal_B"]; r[f"surv{m}s_lift"] = ss["lift"]
            r["tie_rate"] = M.density(aA, bA, 0)["tie_rate"]
            r["corr_AB"] = M.gain_correlation(aA, aB)
            r["corr_lo"], r["corr_hi"] = fisher_ci(r["corr_AB"], len(aA))
            # mini-RandOpt on B
            sl = slice(N_SPLIT_A, None)
            pB = np.stack([preds[s][f"{step}/{mode}/{t}/pred_{score}"][sl] for s in seeds]).astype(int)
            sB = np.stack([preds[s][f"{step}/{mode}/{t}/scores_{score}"][sl] for s in seeds])
            gB = gold[t][sl]
            base_correct = base_npz[f"{step}/none/{t}/pred_{score}"][sl] == gB
            rng = np.random.default_rng(0)
            for k in KS:
                if k > len(seeds):
                    r[f"randopt_K{k}"] = r[f"randopt_K{k}_se"] = r[f"randomK{k}"] = np.nan; continue
                idx = M.top_k(aA, k)
                vote = M.majority_vote(pB[idx], sB[idx]) == gB
                dlt = vote.astype(float) - base_correct
                r[f"randopt_K{k}"] = 100 * (vote.mean() - base_correct.mean())
                r[f"randopt_K{k}_se"] = 100 * dlt.std(ddof=1) / np.sqrt(len(dlt))
                rk = [ (M.majority_vote(pB[j], sB[j]) == gB).mean() for j in (rng.choice(len(seeds), k, replace=False) for _ in range(2000)) ]
                r[f"randomK{k}"] = 100 * (np.mean(rk) - base_correct.mean())
            # EXPLORATORY (not pre-registered): prediction flip rate vs base, all 800 items
            bp_all = base_npz[f"{step}/none/{t}/pred_{score}"]
            flips = [100 * M.flip_rate(preds[s][f"{step}/{mode}/{t}/pred_{score}"], bp_all) for s in seeds]
            r["flip_mean_EXPL"] = float(np.mean(flips)); r["flip_median_EXPL"] = float(np.median(flips))
            fl = M.resplit_floor(base_npz[f"{step}/none/{t}/pred_{score}"] == gold[t], n_a=N_SPLIT_A, n_resplits=2000)
            r["resplit_sd_A"] = fl["sd_A_pts"]; r["resplit_sd_B"] = fl["sd_B_pts"]
            rows.append(r)
    return pd.DataFrame(rows), gains


def discordance(df, score, n_boot=2000):
    p = df[(df.seed >= 0) & (df.score_type == score) & (df.split == "A")]
    out = []
    for (step, mode), g in p.groupby(["step", "sigma_mode"]):
        X = g.pivot_table(index="seed", columns="task", values="acc")[list(TASKS)].to_numpy()
        rng = np.random.default_rng(0)
        boots = [M.spectral_discordance(X[rng.integers(0, len(X), len(X))]) for _ in range(n_boot)]
        C = np.corrcoef(M.percentile_ranks(X).T)
        out.append(dict(step=step, mode=mode, D=M.spectral_discordance(X), D_lo=np.nanpercentile(boots, 2.5),
                        D_hi=np.nanpercentile(boots, 97.5), r_arc_piqa=C[0, 1], r_arc_sciq=C[0, 2], r_piqa_sciq=C[1, 2]))
    return pd.DataFrame(out)


def timing(log):
    secs = [float(x) for x in re.findall(r"seed \d+ done in ([\d.]+)s", log)]
    noise = [float(x) for x in re.findall(r"\(noise ([\d.]+)s\)", log)]
    base = [float(x) for x in re.findall(r"base step\d+ \(([\d.]+)s\)", log)]
    load = re.findall(r"loaded \d+ checkpoints \+ encoded tasks in (\d+)s", log)
    return dict(n=len(secs), sec_per_seed_mean=float(np.mean(secs)) if secs else np.nan,
                sec_per_seed_median=float(np.median(secs)) if secs else np.nan,
                noise_mean=float(np.mean(noise)) if noise else np.nan,
                base_eval_mean=float(np.mean(base)) if base else np.nan, load_s=float(load[0]) if load else np.nan)


def plot(gains, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURF, INK, INK2, GRID, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
    conds = sorted({(s, m) for s, m, _ in gains})
    fig, axes = plt.subplots(len(conds), 2 * len(TASKS), figsize=(4.0 * len(TASKS) * 2 / 1.6, 2.3 * len(conds)),
                             squeeze=False, facecolor=SURF)
    for i, (s, m) in enumerate(conds):
        for j, t in enumerate(TASKS):
            gA, gB, _ = gains[(s, m, t)]
            ax = axes[i, 2 * j]; ax.set_facecolor(SURF)
            lo, hi = np.floor(min(gA.min(), 0)) - 1, np.ceil(max(gA.max(), 0)) + 1
            ax.hist(gA, bins=np.arange(lo - 0.25, hi + 0.5, 1.0), color=BLUE, edgecolor=SURF, linewidth=1.2)
            ax.axvline(0, color=INK2, linewidth=1)
            ax.set_title(f"{t} | step{s} {m[:3]} | A gain", fontsize=8, color=INK)
            ax2 = axes[i, 2 * j + 1]; ax2.set_facecolor(SURF)
            ax2.scatter(gA, gB, s=14, color=ORANGE, edgecolor=SURF, linewidth=0.8, zorder=3)
            ax2.axhline(0, color=INK2, linewidth=0.8); ax2.axvline(0, color=INK2, linewidth=0.8)
            r = M.gain_correlation(gA, gB)
            ax2.set_title(f"A vs B gain, r={r:+.2f}", fontsize=8, color=INK)
            for a in (ax, ax2):
                a.grid(color=GRID, linewidth=0.5); a.set_axisbelow(True); a.tick_params(labelsize=7, colors=INK2)
                for sp in ("top", "right"): a.spines[sp].set_visible(False)
                for sp in ("left", "bottom"): a.spines[sp].set_color(GRID)
    fig.suptitle(title, fontsize=10, color=INK); fig.tight_layout(); fig.savefig(path, dpi=110, facecolor=SURF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/engaging/analysis")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    gold = {t: np.array([e.gold for e in load_splits(t)["A"] + load_splits(t)["B"]]) for t in TASKS}
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    report = {}
    for rd in map(Path, args.runs):
        df, cfg, preds, base, log = load_run(rd)
        name = rd.name
        res = {}
        for score in ("char", "sum"):
            tab, gains = per_condition(df, preds, base, gold, score)
            disc = discordance(df, score)
            tab.to_csv(out / f"{name}_{score}_conditions.csv", index=False)
            disc.to_csv(out / f"{name}_{score}_discordance.csv", index=False)
            res[score] = (tab, disc)
            if score == "char":
                plot(gains, f"{name}: σ_abs={cfg['sigma_abs']:.3g}, σ_rel={cfg['sigma_rel']:.3g}, {len(preds)} seeds, char-normalized",
                     out / f"{name}_hist_scatter.png")
        tm = timing(log)
        report[name] = dict(config={k: cfg[k] for k in ("sigma_abs", "sigma_rel", "steps", "modes", "dtype", "gpu")},
                            n_seeds=len(preds), timing=tm)
        print(f"\n######## {name}  ({len(preds)} seeds; sigma_abs={cfg['sigma_abs']}, sigma_rel={cfg['sigma_rel']}; gpu={cfg.get('gpu')})")
        print("timing:", tm)
        for score in ("char", "sum"):
            tab, disc = res[score]
            print(f"\n--- {score} {'(PRIMARY)' if score == 'char' else '(robustness)'}")
            cols = ["step", "mode", "task", "base_A", "base_B", "med_gain_A", "delta0", "delta0_strict", "tie_rate",
                    "delta1", "delta2", "surv0_n", "surv0", "surv0_marg", "surv0_lift", "surv0s_n", "surv0s", "surv0s_lift",
                    "corr_AB", "corr_lo", "corr_hi", "randopt_K1", "randopt_K5", "randopt_K10", "randopt_K10_se",
                    "randomK5", "randomK10", "flip_mean_EXPL", "se_A", "resplit_sd_A", "se_B"]
            print(tab[cols].round(3).to_string(index=False))
            print(disc.round(3).to_string(index=False))
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
