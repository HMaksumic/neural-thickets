"""Builds analysis.ipynb (CPU-only; reads CSVs; technical docs only, no write-up prose).

    python scripts/build_notebook.py [--sweep sweep_410m]
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", default="sweep_410m")
ap.add_argument("--out", default="analysis.ipynb")
args = ap.parse_args()

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Neural thickets over Pythia pretraining: analysis

CPU-only. Reads the CSVs under `results/engaging/` and makes every figure. No GPU and no model downloads needed.

**Run on Colab:** upload the repo's `results/engaging/` folder (or clone the repo), then set `DATA` in the next cell. Requires numpy, pandas and matplotlib only.

**Inputs**
- `analysis/<run>_{char,sum}_conditions.csv`: one row per (step, σ mode, task), produced by `analyze_pilot.py` from `runs.csv` + `preds/*.npz`.
- `analysis/<run>_{char,sum}_discordance.csv`: spectral discordance per (step, mode).
- `<run>/runs.csv`: one row per evaluation (`model, step, task, sigma_mode, sigma, seed, split, acc, n, score_type, timestamp`). Base model rows have `seed = -1`.

**Runs**
- `SWEEP`: final sweep. pythia-410m-deduped, 8 checkpoints, both σ modes, N = 100 seeds, fp32, matrices-only perturbation, σ from the pre-registered calibration.
- `pilot_1b`: pythia-1b-deduped, steps 16000/143000, N = 50, fp32, matrices-only, r = 16%. Scale check.
- `pilot_410m`: earlier pilot, all parameters, fp16, r = 5%. Only used to document why matrices-only was adopted.

**Columns used** (accuracies in %, gains in points; split A = 200 items for selection, split B = 600 held out)
- `delta{m}_strict`: P[acc_A > base_A + m] over seeds. `tie_rate`: P[acc_A = base_A].
- `surv0_lift`: P[gain_B ≥ 0 | gain_A ≥ 0] − P[gain_B ≥ 0]. `surv0_n`: number of seeds with gain_A ≥ 0.
- `corr_AB` (`corr_lo`, `corr_hi`): Pearson correlation of A and B gains across seeds, with a Fisher 95% CI.
- `randopt_K{k}`: majority vote of the top-k seeds by A, accuracy on B minus base B. `randomK{k}`: same vote with k random seeds (no selection), averaged over 2000 draws.
- `flip_mean_EXPL`: mean over seeds of the % of items whose predicted choice differs from base. **EXPLORATORY, not pre-registered.**

The primary score is char-normalized (`SCORE = "char"`). Set `SCORE = "sum"` for the robustness check.
""")

code(f"""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

DATA = Path("results/engaging")        # folder containing analysis/ and the run folders
SWEEP = "{args.sweep}"
SCORE = "char"                         # primary; "sum" = robustness check
TASKS = ["arc_easy", "piqa", "sciq"]
MODES = ["absolute", "relative"]
CHANCE = {{"arc_easy": 25.0, "piqa": 50.0, "sciq": 25.0}}

# style: categorical slots 1-3 for tasks, text in ink colors, recessive grid
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {{"arc_easy": "#2a78d6", "piqa": "#eb6834", "sciq": "#1baf7a"}}
plt.rcParams.update({{"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 5,
    "axes.titlesize": 10, "axes.titlecolor": INK, "legend.frameon": False, "font.size": 9}})

def table(run, score=SCORE, kind="conditions"):
    return pd.read_csv(DATA / "analysis" / f"{{run}}_{{score}}_{{kind}}.csv")

def config(run):
    return json.loads((DATA / run / "config.json").read_text())

sw = table(SWEEP)
STEPS = sorted(sw.step.unique())
cfg = config(SWEEP)
print(f"{{SWEEP}}: steps {{STEPS}}, sigma_abs={{cfg['sigma_abs']:.4g}}, sigma_rel={{cfg['sigma_rel']:.4g}}, "
      f"seeds={{int(sw.n_seeds.iloc[0])}}, dtype={{cfg['dtype']}}, perturbed: {{cfg['perturbed']}}")

def by_step(ax, df, col, task, mode, **kw):
    d = df[(df.task == task) & (df["mode"] == mode)].sort_values("step")
    ax.plot(d.step, d[col], marker="o", color=COL[task], label=task, **kw)
    return d

def finish(axes, ylabel, zero=True):
    for ax in np.ravel(axes):
        ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(STEPS); ax.set_xticklabels([f"{{s//1000}}k" if s >= 1000 else str(s) for s in STEPS], rotation=45)
        if zero: ax.axhline(0, color=INK2, linewidth=1, zorder=1)
        ax.set_xlabel("training step")
    np.ravel(axes)[0].set_ylabel(ylabel)
    np.ravel(axes)[0].legend(loc="best")
""")

md("## Base accuracy per checkpoint (split A / split B, %)")
code("""
b = sw.pivot_table(index="step", columns="task", values=["base_A", "base_B"]).round(1)
b
""")

md("## δ(m), strict (> base + m), and tie rate vs step, split A")
code("""
rows = [("delta0_strict", "δ(0) strict"), ("delta1_strict", "δ(+1) strict"), ("delta2_strict", "δ(+2) strict"), ("tie_rate", "tie rate (acc_A = base_A)")]
fig, axes = plt.subplots(len(rows), 2, figsize=(10, 2.6 * len(rows)), sharey="row", sharex=True)
for i, (col, lab) in enumerate(rows):
    for j, mode in enumerate(MODES):
        for t in TASKS: by_step(axes[i, j], sw, col, t, mode)
        axes[i, j].set_title(f"{lab} | {mode} σ"); axes[i, j].set_ylim(-0.03, 1.03)
    axes[i, 0].set_ylabel("fraction of seeds")
finish(axes, "fraction of seeds", zero=False)
fig.tight_layout()
""")

md("## Held-out survival lift vs step (m = 0)\nLabels show the number of seeds with gain_A ≥ 0 (the survival denominator). A missing point means no seed qualified.")
code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for j, mode in enumerate(MODES):
    for t in TASKS:
        d = by_step(axes[j], sw, "surv0_lift", t, mode)
        for _, r in d.iterrows():
            axes[j].annotate(str(int(r.surv0_n)), (r.step, r.surv0_lift), textcoords="offset points", xytext=(3, 3), fontsize=7, color=INK2)
    axes[j].set_title(f"survival lift | {mode} σ")
finish(axes, "P(B≥0 | A≥0) − P(B≥0)")
fig.tight_layout()
""")

md("## A/B gain correlation vs step (95% Fisher CI)")
code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for j, mode in enumerate(MODES):
    for t in TASKS:
        d = by_step(axes[j], sw, "corr_AB", t, mode)
        axes[j].fill_between(d.step, d.corr_lo, d.corr_hi, color=COL[t], alpha=0.12, linewidth=0)
    axes[j].set_title(f"corr(gain_A, gain_B) | {mode} σ")
finish(axes, "Pearson r")
fig.tight_layout()
""")

md("## Mini-RandOpt vs base on split B, vs step\nSolid: top-K seeds by A, majority vote (±1 SE for K=10). Dashed: K random seeds, same vote, no selection.")
code("""
KCOL = {1: "#6250d6", 5: "#e87ba4", 10: "#008300"}
fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
for i, mode in enumerate(MODES):
    for j, t in enumerate(TASKS):
        ax = axes[i, j]
        d = sw[(sw.task == t) & (sw["mode"] == mode)].sort_values("step")
        for k in (1, 5, 10):
            ax.plot(d.step, d[f"randopt_K{k}"], marker="o", color=KCOL[k], label=f"top-{k}")
        ax.fill_between(d.step, d.randopt_K10 - d.randopt_K10_se, d.randopt_K10 + d.randopt_K10_se, color=KCOL[10], alpha=0.12, linewidth=0)
        ax.plot(d.step, d.randomK10, linestyle=(0, (3, 2)), color=INK2, label="random-10")
        ax.set_title(f"{t} | {mode} σ")
finish(axes, "acc_B − base_B (points)")
for ax in axes[:, 0]: ax.set_ylabel("acc_B − base_B (pts)")
fig.tight_layout()
""")

md("## Prediction flip rate vs step (EXPLORATORY, not pre-registered)\nMean over seeds of the % of all 800 items whose predicted choice differs from the base model's.")
code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for j, mode in enumerate(MODES):
    for t in TASKS: by_step(axes[j], sw, "flip_mean_EXPL", t, mode)
    axes[j].set_title(f"flip rate (EXPLORATORY) | {mode} σ")
finish(axes, "% items flipped vs base", zero=False)
fig.tight_layout()
sw.pivot_table(index="step", columns=["mode", "task"], values="flip_mean_EXPL").round(1)
""")

md("## Spectral discordance per checkpoint (split A, 3 tasks; bootstrap 95% CI over seeds)")
code("""
table(SWEEP, kind="discordance").round(3)
""")

md("## Histograms of (acc_A − base_A) per checkpoint\nOne row per checkpoint and one column per task. Filled bars = absolute σ, outline = relative σ. Bins are 1 point wide.")
code("""
runs = pd.read_csv(DATA / SWEEP / "runs.csv")
runs = runs[(runs.score_type == SCORE) & (runs.split == "A")]
base = runs[runs.seed == -1].set_index(["step", "task"]).acc
pert = runs[runs.seed >= 0].copy()
pert["gain"] = 100 * (pert.acc - base.loc[list(zip(pert.step, pert.task))].values)
lo, hi = np.floor(pert.gain.min()) - 1, np.ceil(max(pert.gain.max(), 0)) + 1
bins = np.arange(lo - 0.25, hi + 0.5, 1.0)
fig, axes = plt.subplots(len(STEPS), 3, figsize=(11, 1.6 * len(STEPS)), sharex=True)
for i, s in enumerate(STEPS):
    for j, t in enumerate(TASKS):
        ax = axes[i, j]
        g = pert[(pert.step == s) & (pert.task == t)]
        ax.hist(g[g.sigma_mode == "absolute"].gain, bins=bins, color=COL[t], alpha=0.85, edgecolor=SURF, linewidth=1, label="absolute")
        ax.hist(g[g.sigma_mode == "relative"].gain, bins=bins, histtype="step", color=INK, linewidth=1.2, label="relative")
        ax.axvline(0, color=INK2, linewidth=1)
        if i == 0: ax.set_title(t)
        if j == 0: ax.set_ylabel(f"step {s}", rotation=0, ha="right", va="center")
axes[0, 0].legend(fontsize=7)
for ax in axes[-1]: ax.set_xlabel("acc_A − base_A (points)")
fig.tight_layout()
""")

md("## Scale check: 1b pilot vs 410m sweep at steps 16000 and 143000\nThe σ values differ (each model has its own pre-registered calibration) and N differs (1b: 50, 410m: 100). Read this panel as a qualitative comparison only.")
code("""
pb = table("pilot_1b")
cols = ["med_gain_A", "med_gain_B", "surv0_lift", "corr_AB", "randopt_K10", "flip_mean_EXPL"]
sel = lambda df, name: df[df.step.isin([16000, 143000])].assign(model=name)
comp = pd.concat([sel(sw, "410m"), sel(pb, "1b")])
c410, c1b = config(SWEEP), config("pilot_1b")
print(f"410m: sigma_abs={c410['sigma_abs']:.4g} sigma_rel={c410['sigma_rel']:.4g} | 1b: sigma_abs={c1b['sigma_abs']:.4g} sigma_rel={c1b['sigma_rel']:.4g}")
fig, axes = plt.subplots(1, len(cols), figsize=(16, 3.4))
for ax, col in zip(axes, cols):
    for m, mk in (("410m", "o"), ("1b", "s")):
        for t in TASKS:
            d = comp[(comp.model == m) & (comp.task == t) & (comp["mode"] == "absolute")].sort_values("step")
            ax.plot(d.step.astype(str), d[col], marker=mk, color=COL[t], linestyle="-" if m == "410m" else ":",
                    label=f"{t} ({m})")
    ax.set_title(col + ("  (EXPL.)" if "EXPL" in col else "")); ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xlabel("step (absolute σ)")
axes[0].legend(fontsize=7, ncol=1)
fig.tight_layout()
comp.pivot_table(index=["model", "mode", "step"], columns="task", values=["med_gain_B", "surv0_lift", "corr_AB", "flip_mean_EXPL"]).round(2)
""")

md("## Why matrices-only: 410m all-parameters pilot vs matrices-only sweep\nMedian gain on B and flip rate at steps 16000/143000 under both σ modes. Left of the dotted line: all-parameters pilot (fp16, σ_abs = 1.2056e-3 / σ_rel = 0.05, N = 50). Right: matrices-only sweep (fp32, σ_abs = 1.2050e-3 / σ_rel = 0.05, N = 100). Reason recorded for the switch (CLAUDE.md §3): with all parameters, relative σ gave LayerNorm gains and biases about 40–140× the noise they got under absolute σ. The two runs differ in perturbed set, precision and N.")
code("""
ap = table("pilot_410m")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, col, lab in ((axes[0], "med_gain_B", "median gain on B (points)"), (axes[1], "flip_mean_EXPL", "flip rate % (EXPLORATORY)")):
    xs = []
    for name, df in (("all-params pilot", ap), ("matrices-only sweep", sw)):
        for s in (16000, 143000):
            for mode in MODES:
                xs.append(f"{name}\\n{s // 1000}k {mode[:3]}")
                for k, t in enumerate(TASKS):
                    v = df[(df.step == s) & (df["mode"] == mode) & (df.task == t)][col]
                    ax.scatter(len(xs) - 1 + (k - 1) * 0.15, v, color=COL[t], s=30, label=t if len(xs) == 1 else None, zorder=3)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels(xs, fontsize=7, rotation=45, ha="right")
    ax.axvline(3.5, color=INK2, linewidth=1, linestyle=(0, (2, 2))); ax.axhline(0, color=INK2, linewidth=1)
    ax.set_title(lab)
axes[0].legend(fontsize=7)
fig.tight_layout()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
    c["id"] = f"c{len(json.dumps(c)) % 10**8:08d}"[:12] + f"{nb['cells'].index(c):02d}"
Path(args.out).write_text(json.dumps(nb, indent=1))
print(f"wrote {args.out} ({len(cells)} cells, sweep={args.sweep})")
