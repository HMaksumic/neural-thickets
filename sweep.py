"""Perturbation sweep: seeds outer, checkpoints inner, resumable per seed.

    python sweep.py --model EleutherAI/pythia-410m-deduped --steps 16000 143000 \
        --modes absolute relative --sigma-abs <S_ABS> --sigma-rel <S_REL> \
        --seed-start 0 --n-seeds 50 --device cuda --dtype float16 --out results/pilot_410m

Per seed: noise is generated ONCE (CPU, fp32, per-(seed, param_idx) generators), moved to the
device, then applied to every checkpoint's pristine weights (all loaded once at startup):
  absolute: p = pristine_ckpt + sigma_abs * eps
  relative: p = pristine_ckpt + sigma_rel * RMS_ckpt(t) * eps
and all tasks are evaluated on A+B.

Output dir (refuses to mix runs: config must match on resume):
  config.json          run configuration (+ library versions, GPU name)
  runs.csv             results schema; base rows seed=-1; appended + fsynced after every seed
  preds/base.npz       base predictions/scores per checkpoint
  preds/seed_XXXXX.npz per-example predictions (int8) and per-choice scores (fp32), both score types,
                       keys '<step>/<mode>/<task>/{pred,scores}_{char,sum}'
  checks.json          startup self-checks
  sweep.log            progress + timing
A seed counts as done only when all its rows are in runs.csv; on restart those seeds are skipped
(an orphaned npz from a crashed seed is simply rewritten).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import DATASET_SPECS, SAMPLE_SEED, TASKS
from src.perturb import PERTURB_SETS, SIGMA_MODES, generate_noise
from src.runner import (SHARED_CONTEXT_TASKS, append_rows, encode_tasks, eval_tasks, load_bank,
                        pred_arrays, result_rows, save_npz_atomic, strict_fp32, sync)
from src.score import PRIMARY_SCORE, evaluate

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
# config keys that must match to resume into an existing output dir
RUN_KEYS = ("model", "steps", "tasks", "modes", "sigma_abs", "sigma_rel", "dtype", "primary_score",
            "sample_seed", "shared_context_tasks", "perturbed",
            "max_batch_tokens", "shared_batch_tokens")   # batch composition affects fp numerics


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m-deduped")
    ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--modes", nargs="+", default=list(SIGMA_MODES), choices=SIGMA_MODES)
    ap.add_argument("--sigma-abs", type=float, required=True)
    ap.add_argument("--sigma-rel", type=float, required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=DTYPES)
    ap.add_argument("--perturb", default="matrices", choices=PERTURB_SETS)
    ap.add_argument("--max-batch-tokens", type=int, default=32768)
    ap.add_argument("--shared-batch-tokens", type=int, default=8192)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-checks", action="store_true")
    return ap.parse_args()


def main():
    args = parse()
    out = Path(args.out); (out / "preds").mkdir(parents=True, exist_ok=True)
    logf = open(out / "sweep.log", "a")

    def log(msg):
        line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    sigma = {"absolute": args.sigma_abs, "relative": args.sigma_rel}
    cfg = dict(model=args.model, steps=args.steps, tasks=args.tasks, modes=args.modes,
               sigma_abs=args.sigma_abs, sigma_rel=args.sigma_rel, dtype=args.dtype,
               primary_score=PRIMARY_SCORE, sample_seed=SAMPLE_SEED,
               shared_context_tasks=[t for t in SHARED_CONTEXT_TASKS if t in args.tasks],
               perturbed=PERTURB_SETS[args.perturb][1], tf32=False, noise="CPU fp32 torch.Generator(seed*100003+param_idx)",
               datasets=DATASET_SPECS, device=args.device, max_batch_tokens=args.max_batch_tokens,
               shared_batch_tokens=args.shared_batch_tokens,
               torch=torch.__version__, python=platform.python_version(),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    import transformers, datasets
    cfg.update(transformers=transformers.__version__, datasets=datasets.__version__)
    cfg_path = out / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), cfg[k]) for k in RUN_KEYS if old.get(k) != cfg[k]}
        if diff:
            sys.exit(f"refusing to resume into {out}: config differs {diff}")
        log(f"resuming into {out}")
    else:
        cfg_path.write_text(json.dumps(cfg, indent=2))
    log(f"config: {json.dumps({k: cfg[k] for k in RUN_KEYS})}")

    # ---------------------------------------------------------------- load
    t0 = time.perf_counter()
    strict_fp32()
    model, tok, specs, params, bank = load_bank(args.model, args.steps, args.device, DTYPES[args.dtype],
                                                include=PERTURB_SETS[args.perturb][0], log=log)
    encs = encode_tasks(tok, tasks=args.tasks)
    shared = cfg["shared_context_tasks"]
    log(f"loaded {len(bank)} checkpoints + encoded tasks in {time.perf_counter() - t0:.0f}s; "
        f"{sum(bank[args.steps[0]].numel):,} perturbed params/ckpt ({len(specs)} tensors, perturb={args.perturb})")
    for st in args.steps:
        log(f"  step{st}: weighted mean relative noise abs={bank[st].mean_relative_noise('absolute', args.sigma_abs):.4f} "
            f"rel={bank[st].mean_relative_noise('relative', args.sigma_rel):.4f}")

    def evaluate_all():
        return eval_tasks(model, encs, args.max_batch_tokens, shared_tasks=shared,
                          shared_batch_tokens=args.shared_batch_tokens)

    csv = out / "runs.csv"
    done = pd.read_csv(csv) if csv.exists() else pd.DataFrame(columns=["seed", "step"])

    # ---------------------------------------------------------------- base rows
    base_npz = out / "preds" / "base.npz"
    have_base = set(done[done.seed == -1].step.unique()) if len(done) else set()
    base_arrays = dict(np.load(base_npz)) if base_npz.exists() else {}
    for st in args.steps:
        if st in have_base:
            continue
        bank.set(st)
        t1 = time.perf_counter(); res = evaluate_all(); sync(args.device)
        append_rows(csv, result_rows(args.model, st, "none", 0.0, -1, res, encs))
        base_arrays.update(pred_arrays(f"{st}/none", res))
        save_npz_atomic(base_npz, base_arrays)
        log(f"base step{st} ({time.perf_counter() - t1:.1f}s): " + "  ".join(
            f"{t} {100 * res[t]['acc'][PRIMARY_SCORE]:.1f}" for t in args.tasks))
    if not args.skip_checks and not (out / "checks.json").exists():
        self_checks(model, params, bank, specs, encs, args, shared, log, out / "checks.json")

    # ---------------------------------------------------------------- seeds
    per_seed_rows = len(args.steps) * len(args.modes) * len(args.tasks) * 2 * 2   # x splits x score types
    counts = done[done.seed >= 0].groupby("seed").size() if len(done) else pd.Series(dtype=int)
    complete = set(counts[counts == per_seed_rows].index)
    todo = [s for s in range(args.seed_start, args.seed_start + args.n_seeds) if s not in complete]
    partial = set(counts.index) - complete
    if partial:
        log(f"WARNING: seeds with partial rows in runs.csv (should not happen): {sorted(partial)}; recomputing them")
    log(f"{len(complete)} seeds complete, {len(todo)} to run")
    times = []
    for k, seed in enumerate(todo):
        ts = time.perf_counter()
        noise = generate_noise(seed, specs, device=args.device); sync(args.device)
        t_noise = time.perf_counter() - ts
        rows, arrays = [], {}
        for st in args.steps:
            for mode in args.modes:
                bank.set(st, noise, bank[st].scales(mode, sigma[mode]))
                res = evaluate_all()
                rows += result_rows(args.model, st, mode, sigma[mode], seed, res, encs)
                arrays.update(pred_arrays(f"{st}/{mode}", res))
        sync(args.device)
        del noise
        save_npz_atomic(out / "preds" / f"seed_{seed:05d}.npz", arrays)
        append_rows(csv, rows)                                   # seed is "done" only after this
        times.append(time.perf_counter() - ts)
        eta = np.mean(times[-10:]) * (len(todo) - k - 1)
        prim = [r for r in rows if r["score_type"] == PRIMARY_SCORE and r["split"] == "A"]
        log(f"seed {seed} done in {times[-1]:.1f}s (noise {t_noise:.1f}s) | ETA {eta / 60:.1f} min | A acc: " +
            " ".join(f"{r['step']}/{r['sigma_mode'][:3]}/{r['task'][:4]}={100 * r['acc']:.1f}" for r in prim))
    bank.set(args.steps[-1])
    log(f"finished: {len(todo)} seeds, mean {np.mean(times) if times else 0:.1f}s/seed")


def self_checks(model, params, bank, specs, encs, args, shared, log, path) -> dict:
    """Cheap startup checks in the run's own dtype/device: sigma=0 reproduces base exactly, a seed
    re-run is identical, shared-context scoring agrees with uncached on SciQ/ARC subsets."""
    st = args.steps[-1]; out = {"step": st}
    sub = encs
    # every checkpoint, after bank.set(step), must equal a fresh load of that checkpoint (all params)
    from src.score import load_model
    out["bank_matches_fresh_load"] = {}
    for s in args.steps:
        fresh = dict(load_model(args.model, f"step{s}", device="cpu", dtype=torch.float32)[0].named_parameters())
        bank.set(s)
        bad = [n for n, p in model.named_parameters() if not torch.equal(p.detach().cpu(), fresh[n].to(p.dtype))]
        out["bank_matches_fresh_load"][str(s)] = not bad
        del fresh
        if bad:
            path.write_text(json.dumps(out, indent=2))
            sys.exit(f"self-check FAILED: step{s} parameters differ from a fresh load: {bad[:5]}")
    bank.set(st)
    base = eval_tasks(model, sub, args.max_batch_tokens, shared_tasks=shared, shared_batch_tokens=args.shared_batch_tokens)
    noise = generate_noise(123456, specs, device=args.device)
    bank.set(st, noise, bank[st].scales("absolute", 0.0))
    zero = eval_tasks(model, sub, args.max_batch_tokens, shared_tasks=shared, shared_batch_tokens=args.shared_batch_tokens)
    out["sigma0_identical"] = all(np.array_equal(base[t]["scores"][k], zero[t]["scores"][k]) for t in base for k in base[t]["scores"])
    runs = []
    for _ in range(2):
        bank.set(st, noise, bank[st].scales("absolute", args.sigma_abs))
        runs.append(eval_tasks(model, sub, args.max_batch_tokens, shared_tasks=shared, shared_batch_tokens=args.shared_batch_tokens))
    out["seed_rerun_identical"] = all(np.array_equal(runs[0][t]["scores"][k], runs[1][t]["scores"][k]) for t in base for k in base[t]["scores"])
    bank.set(st)
    for t in shared:
        enc = encs[t][0]
        u = evaluate(model, enc, max_batch_tokens=args.max_batch_tokens, shared_context=False)
        finite = np.isfinite(u["scores"]["sum"])
        out[f"shared_vs_uncached_{t}"] = {
            k: {"max_abs_diff": float(np.abs(u["scores"][k] - base[t]["scores"][k])[finite].max()),
                "pred_agree": float((u["pred"][k] == base[t]["pred"][k]).mean()),
                "acc_uncached": float(u["acc"][k]), "acc_shared": float(base[t]["acc"][k])} for k in u["scores"]}
    log(f"self-checks: {json.dumps(out)}")
    for t in shared:
        for k, v in out[f"shared_vs_uncached_{t}"].items():
            if v["pred_agree"] < 0.99 or abs(v["acc_shared"] - v["acc_uncached"]) > 0.01:
                log(f"WARNING: shared-context vs uncached disagree on {t}/{k} in {args.dtype}: {v}")
    path.write_text(json.dumps(out, indent=2))
    if not (out["sigma0_identical"] and out["seed_rerun_identical"]):
        sys.exit("self-check FAILED (sigma=0 or seed re-run not identical); see checks.json")
    return out


if __name__ == "__main__":
    main()
