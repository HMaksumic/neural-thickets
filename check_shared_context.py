"""Acceptance test: shared-context (KV-cached) scoring vs uncached, base model, every checkpoint.

    python check_shared_context.py --model EleutherAI/pythia-410m-deduped --steps 1000 4000 ... --device mps

Pre-declared pass criteria per (checkpoint, task, score type), all 800 items (A+B):
  max |score_shared - score_uncached| < 0.05 (nats for sum; nats/char for char)
  prediction agreement >= 99.5%, and |acc_shared - acc_uncached| <= 0.5 pts
"""
import argparse, json, time
import numpy as np
import torch
from src.data import load_splits
from src.score import encode, evaluate, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="EleutherAI/pythia-410m-deduped")
ap.add_argument("--steps", type=int, nargs="+", default=[1000, 4000, 16000, 32000, 64000, 143000])
ap.add_argument("--device", default="cpu")
ap.add_argument("--max-batch-tokens", type=int, default=8192)
ap.add_argument("--shared-batch-tokens", type=int, default=2048)
ap.add_argument("--tasks", nargs="+", default=["arc_easy", "sciq"])   # tasks that use the shared path
ap.add_argument("--out", default=None)
args = ap.parse_args()

encs, rows, ok_all = None, [], True
for step in args.steps:
    model, tok = load_model(args.model, f"step{step}", device=args.device)
    if encs is None:
        encs = {t: encode(tok, load_splits(t)["A"] + load_splits(t)["B"]) for t in args.tasks}
    for t in args.tasks:
        u = evaluate(model, encs[t], max_batch_tokens=args.max_batch_tokens)
        s = evaluate(model, encs[t], max_batch_tokens=args.shared_batch_tokens, shared_context=True)
        if args.device == "mps": torch.mps.empty_cache()
        for st in ("char", "sum"):
            d = float(np.abs(u["scores"][st] - s["scores"][st])[np.isfinite(u["scores"][st])].max())
            agree = float((u["pred"][st] == s["pred"][st]).mean())
            dacc = 100 * (s["acc"][st] - u["acc"][st])
            ok = d < 0.05 and agree >= 0.995 and abs(dacc) <= 0.5
            ok_all &= ok
            rows.append(dict(step=step, task=t, score_type=st, max_abs_diff=d, pred_agree=agree,
                             acc_uncached=100 * u["acc"][st], acc_shared=100 * s["acc"][st],
                             t_uncached=u["seconds"], t_shared=s["seconds"], ok=ok))
            r = rows[-1]
            print(f"step{step:>6} {t:9s} {st:4s} max|d|={d:.1e} agree={100*agree:.2f}% acc {r['acc_uncached']:.2f}->{r['acc_shared']:.2f}  "
                  f"time {u['seconds']:.1f}s -> {s['seconds']:.1f}s  {'PASS' if ok else 'FAIL'}", flush=True)
    del model
print("ALL PASS" if ok_all else "SOME FAILED")
if args.out:
    with open(args.out, "w") as f: json.dump(rows, f, indent=1)
