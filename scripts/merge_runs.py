"""Merge sweep parts run as separate jobs on disjoint seed ranges into one results dir.

    python scripts/merge_runs.py --parts results/engaging/sweep_410m_s0 results/engaging/sweep_410m_s50 \
        --out results/engaging/sweep_410m --expect-seeds 100

Checks (fails loudly): identical run configs (except seed range), disjoint seed sets, every seed
complete, base rows AND base predictions/scores identical across parts (determinism across jobs/nodes),
expected total row count. Writes merged runs.csv, preds/ (base.npz + seed_*.npz copied), config.json,
sweep.log (concatenated), checks.json (per part).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sweep import RUN_KEYS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--parts", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--expect-seeds", type=int, required=True)
args = ap.parse_args()
parts = [Path(p) for p in args.parts]
out = Path(args.out)
if out.exists():
    sys.exit(f"{out} exists; refusing to overwrite")

cfgs = [json.loads((p / "config.json").read_text()) for p in parts]
for k in RUN_KEYS:
    vals = {json.dumps(c.get(k), sort_keys=True) for c in cfgs}
    assert len(vals) == 1, f"config key {k} differs across parts: {vals}"
dfs = [pd.read_csv(p / "runs.csv") for p in parts]
n_steps, n_modes, n_tasks = len(cfgs[0]["steps"]), len(cfgs[0]["modes"]), len(cfgs[0]["tasks"])
per_seed = n_steps * n_modes * n_tasks * 2 * 2
n_base = n_steps * n_tasks * 2 * 2

key = ["step", "task", "split", "score_type"]
bases = [d[d.seed == -1].sort_values(key).reset_index(drop=True) for d in dfs]
for b in bases:
    assert len(b) == n_base, f"base rows {len(b)} != {n_base}"
for b in bases[1:]:
    assert (b[key].values == bases[0][key].values).all() and np.array_equal(b.acc.values, bases[0].acc.values), \
        "base accuracies differ across parts"
bnpz = [dict(np.load(p / "preds" / "base.npz")) for p in parts]
for z in bnpz[1:]:
    assert z.keys() == bnpz[0].keys() and all(np.array_equal(z[k], bnpz[0][k]) for k in z), "base preds differ across parts"

seed_sets = []
for p, d in zip(parts, dfs):
    c = d[d.seed >= 0].groupby("seed").size()
    assert (c == per_seed).all(), f"{p}: incomplete seeds {c[c != per_seed].to_dict()}"
    npz = {int(f.stem.split("_")[1]) for f in (p / "preds").glob("seed_*.npz")}
    assert npz == set(c.index), f"{p}: npz files do not match CSV seeds"
    seed_sets.append(set(c.index))
allseeds = set().union(*seed_sets)
assert sum(map(len, seed_sets)) == len(allseeds), "seed ranges overlap"
assert len(allseeds) == args.expect_seeds, f"{len(allseeds)} seeds, expected {args.expect_seeds}"

merged = pd.concat([bases[0]] + [d[d.seed >= 0] for d in dfs], ignore_index=True)
assert len(merged) == n_base + args.expect_seeds * per_seed
(out / "preds").mkdir(parents=True)
merged.to_csv(out / "runs.csv", index=False)
shutil.copy2(parts[0] / "preds" / "base.npz", out / "preds" / "base.npz")
for p in parts:
    for f in (p / "preds").glob("seed_*.npz"):
        shutil.copy2(f, out / "preds" / f.name)
cfg = dict(cfgs[0]); cfg["parts"] = [str(p) for p in parts]; cfg["n_seeds_total"] = len(allseeds)
(out / "config.json").write_text(json.dumps(cfg, indent=2))
(out / "sweep.log").write_text("".join((p / "sweep.log").read_text() for p in parts))
(out / "checks.json").write_text(json.dumps({str(p): json.loads((p / "checks.json").read_text()) for p in parts}, indent=2))
print(f"merged {len(parts)} parts -> {out}: {len(merged)} rows ({n_base} base + {len(allseeds)} seeds x {per_seed}); "
      f"seeds {min(allseeds)}..{max(allseeds)}; base rows and base predictions identical across parts")
