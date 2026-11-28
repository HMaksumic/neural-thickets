"""Shared helpers for calibrate.py and sweep.py: encoding, multi-task evaluation, result rows,
loading a bank of checkpoints into one model skeleton."""
from __future__ import annotations

import hashlib
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import TASKS, load_splits
from .perturb import CheckpointWeights, include_all, param_specs, perturbed_params, set_weights
from .score import encode, evaluate, load_model

# Tasks scored with the shared-context (KV-cached) path. Chosen from the 410m acceptance timings
# (results/checks/shared_context_410m_mps_fp32.json); scores agree with the uncached path within
# fp32 tolerance there.
SHARED_CONTEXT_TASKS = ("arc_easy", "sciq")

CSV_COLUMNS = ["model", "step", "task", "sigma_mode", "sigma", "seed", "split", "acc", "n", "score_type", "timestamp"]


def encode_tasks(tok, tasks=TASKS, splits=("A", "B")):
    """{task: (EncodedTask over the concatenated splits, {split: slice})}"""
    out = {}
    for t in tasks:
        sp = load_splits(t)
        exs, slices, start = [], {}, 0
        for s in splits:
            exs += sp[s]; slices[s] = slice(start, start + len(sp[s])); start += len(sp[s])
        out[t] = (encode(tok, exs), slices)
    return out


def eval_tasks(model, encs, max_batch_tokens: int, shared_tasks=SHARED_CONTEXT_TASKS,
               shared_batch_tokens: int | None = None) -> dict:
    """Shared-context tasks use their own (smaller) budget: their KV cache is repeated per choice and
    copied on append, so peak memory per budget token is ~2C x higher than the uncached path."""
    dev = next(model.parameters()).device
    out = {}
    for t, (enc, _) in encs.items():
        sh = t in shared_tasks
        out[t] = evaluate(model, enc, shared_context=sh,
                          max_batch_tokens=(shared_batch_tokens or max_batch_tokens) if sh else max_batch_tokens)
        if dev.type == "mps":
            torch.mps.empty_cache()       # MPS caching allocator otherwise grows per distinct shape
    return out


def result_rows(model_name, step, sigma_mode, sigma, seed, results, encs) -> list[dict]:
    ts = datetime.now().isoformat(timespec="seconds")
    rows = []
    for t, r in results.items():
        enc, slices = encs[t]
        for st, pred in r["pred"].items():
            correct = pred == enc.gold
            for split, sl in slices.items():
                rows.append(dict(model=model_name, step=step, task=t, sigma_mode=sigma_mode, sigma=sigma, seed=seed,
                                 split=split, acc=float(correct[sl].mean()), n=int(correct[sl].size),
                                 score_type=st, timestamp=ts))
    return rows


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append and fsync, so a crash never leaves a half-written seed that looks complete."""
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    new = not path.exists()
    with open(path, "a") as f:
        df.to_csv(f, header=new, index=False)
        f.flush(); os.fsync(f.fileno())


def pred_arrays(prefix: str, results: dict) -> dict:
    """Flatten per-task predictions/scores into npz-ready arrays under '<prefix>/<task>/<key>'."""
    out = {}
    for t, r in results.items():
        for st in r["pred"]:
            out[f"{prefix}/{t}/pred_{st}"] = r["pred"][st].astype(np.int8)
            out[f"{prefix}/{t}/scores_{st}"] = r["scores"][st].astype(np.float32)
    return out


def save_npz_atomic(path: Path, arrays: dict) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def tokenizer_fingerprint(tok) -> str:
    v = sorted(tok.get_vocab().items())
    return hashlib.sha256(repr(v).encode()).hexdigest()[:16]


def strict_fp32() -> None:
    """fp32 means fp32: no TF32 in CUDA matmuls/convs."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


class CheckpointBank(dict):
    """{step: CheckpointWeights of the PERTURBED tensors} plus each checkpoint's FROZEN (non-perturbed)
    tensors. Always switch checkpoints with `set`: it writes the frozen tensors too. (With a
    matrices-only perturbation set, writing only the perturbed tensors would leave LayerNorm/bias of
    whichever checkpoint was loaded first; that bug invalidated job 30851232.)"""

    def __init__(self, params, frozen_params):
        super().__init__()
        self.params, self.frozen_params, self.frozen = params, frozen_params, {}

    def set(self, step, noise=None, scales=None) -> None:
        set_weights(self.frozen_params, self.frozen[step])
        set_weights(self.params, self[step], noise, scales)


def load_bank(model_name: str, steps: list[int], device, dtype, include=include_all, log=print):
    """Load every checkpoint once. Returns (skeleton model on device, tokenizer, perturbed specs,
    perturbed params, CheckpointBank). Pristine weights (perturbed AND frozen) stored on `device` in `dtype`."""
    skeleton, tok, specs, frozen_specs, fp, bufs, store = None, None, None, None, None, None, {}
    for step in steps:
        t0 = time.perf_counter()
        m, tk = load_model(model_name, f"step{step}", device="cpu", dtype=torch.float32)
        f = tokenizer_fingerprint(tk)
        if specs is None:
            specs, tok, fp = param_specs(m, include), tk, f
            frozen_specs = param_specs(m, lambda n, p: not include(n, p))
            bufs = {n: b.clone() for n, b in m.named_buffers()}
        assert f == fp, f"tokenizer differs at step{step}"
        assert [(s.name, s.shape) for s in param_specs(m, include)] == [(s.name, s.shape) for s in specs], f"param layout differs at step{step}"
        for n, b in m.named_buffers():
            assert torch.equal(b, bufs[n]), f"buffer {n} differs at step{step}"
        store[step] = (CheckpointWeights(m, specs, device=device, dtype=dtype),
                       CheckpointWeights(m, frozen_specs, device=device, dtype=dtype))
        if skeleton is None:
            skeleton = m.to(device=device, dtype=dtype).eval()
        else:
            del m
        log(f"loaded step{step} in {time.perf_counter() - t0:.1f}s")
    bank = CheckpointBank(perturbed_params(skeleton, specs), perturbed_params(skeleton, frozen_specs))
    for step, (pert, froz) in store.items():
        bank[step] = pert; bank.frozen[step] = froz
    return skeleton, tok, specs, bank.params, bank


def sync(device) -> None:
    d = torch.device(device)
    if d.type == "cuda":
        torch.cuda.synchronize()
    elif d.type == "mps":
        torch.mps.synchronize()
