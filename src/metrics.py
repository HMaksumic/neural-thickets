"""Metrics over a population of perturbation seeds.

Conventions: accuracies are fractions in [0, 1]; margins `m` are in accuracy
POINTS (m=1 means +1 point). Gains are computed in points and compared with a
small tolerance, since accuracies are k/n floats and exact ties matter (delta
uses >=, so ties at the base inflate delta(0)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6   # tolerance in accuracy points


def gains_pts(acc, base: float) -> np.ndarray:
    return 100.0 * (np.asarray(acc, dtype=float) - base)


# ---------------------------------------------------------------- density
def density(acc_A, base_A: float, m: float = 0.0) -> dict:
    """delta(m) = P[acc >= base + m], strict variant P[acc > base + m], and tie rate P[acc == base]."""
    g = gains_pts(acc_A, base_A)
    return {"n_seeds": g.size,
            "delta": float(np.mean(g >= m - EPS)),
            "delta_strict": float(np.mean(g > m + EPS)),
            "tie_rate": float(np.mean(np.abs(g) <= EPS))}


def density_relative(acc_A, base_A: float, ratio: float) -> float:
    """Paper-style threshold: P[acc >= ratio * base] (e.g. ratio=1.03 for 103% of base)."""
    return float(np.mean(100.0 * np.asarray(acc_A) >= 100.0 * ratio * base_A - EPS))


# ---------------------------------------------------------------- held-out evidence
def survival(acc_A, base_A: float, acc_B, base_B: float, m: float = 0.0, strict: bool = False) -> dict:
    """Among seeds whose split-A gain clears m, the fraction whose split-B gain also clears m.

    `marginal_B` is the unconditional rate on B; if selection on A carries no
    information, survival ~= marginal_B (so report `lift` = survival - marginal_B).
    strict=True uses > m instead of >= m on both splits.
    """
    gA, gB = gains_pts(acc_A, base_A), gains_pts(acc_B, base_B)
    clears = (lambda g: g > m + EPS) if strict else (lambda g: g >= m - EPS)
    sel = clears(gA)
    marginal = float(np.mean(clears(gB)))
    surv = float(np.mean(clears(gB[sel]))) if sel.any() else float("nan")
    return {"n_selected": int(sel.sum()), "survival": surv, "marginal_B": marginal, "lift": surv - marginal}


def gain_correlation(acc_A, acc_B) -> float:
    """Pearson corr across seeds of (acc_A - base_A) and (acc_B - base_B). Base offsets cancel,
    so this equals corr(acc_A, acc_B). NaN if either is constant."""
    a, b = np.asarray(acc_A, float), np.asarray(acc_B, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- diversity
def percentile_ranks(scores) -> np.ndarray:
    """[N seeds, M tasks] -> percentile rank of each seed within its column (ties averaged)."""
    return pd.DataFrame(np.asarray(scores, float)).rank(axis=0, method="average", pct=True).to_numpy()


def spectral_discordance(scores) -> float:
    """D = 1 - mean off-diagonal Pearson correlation of the percentile-rank columns.
    0 = identical rankings (generalists), ~1 = independent, up to M/(M-1) at maximal anti-correlation."""
    P = percentile_ranks(scores)
    M = P.shape[1]
    assert M >= 2
    C = np.corrcoef(P.T)
    off = C[~np.eye(M, dtype=bool)]
    return float(1.0 - off.mean())


# ---------------------------------------------------------------- mini-RandOpt
def top_k(acc_A, k: int) -> np.ndarray:
    """Indices of the k seeds with highest split-A accuracy; ties go to the lower index (deterministic)."""
    return np.argsort(-np.asarray(acc_A, float), kind="stable")[:k]


def majority_vote(preds, scores) -> np.ndarray:
    """preds [K, n] chosen indices; scores [K, n, C] per-choice scores of the same score type.

    Returns [n] voted choice. Ties in vote count are broken by the choice's
    summed score across the K voters (then by lowest index).
    """
    preds, scores = np.asarray(preds), np.asarray(scores, float)
    K, n, C = scores.shape
    counts = np.zeros((n, C), dtype=int)
    for k in range(K):
        counts[np.arange(n), preds[k]] += 1
    tied = counts == counts.max(axis=1, keepdims=True)
    tiebreak = np.where(tied, scores.sum(axis=0), -np.inf)
    # if every tied candidate had a -inf summed score (impossible for real choices), fall back to vote order
    tiebreak = np.where(tied & np.isneginf(tiebreak).all(1, keepdims=True), 0.0, tiebreak)
    return tiebreak.argmax(axis=1)


def randopt_eval(acc_A, preds_B, scores_B, gold_B, k: int) -> dict:
    """Select top-k seeds on A, majority-vote their predictions on B, return B accuracy."""
    idx = top_k(acc_A, k)
    voted = majority_vote(np.asarray(preds_B)[idx], np.asarray(scores_B)[idx])
    return {"k": k, "seeds": idx.tolist(), "acc_B": float(np.mean(voted == np.asarray(gold_B)))}


# ---------------------------------------------------------------- EXPLORATORY (not pre-registered)
def flip_rate(pred, base_pred) -> float:
    """EXPLORATORY (added 2026-11-28, not pre-registered): fraction of items whose predicted choice
    differs from the base model's prediction, regardless of correctness. Measures how much a
    perturbation changes behaviour; also used for the fp16/fp32 precision floor."""
    pred, base_pred = np.asarray(pred), np.asarray(base_pred)
    assert pred.shape == base_pred.shape
    return float(np.mean(pred != base_pred))


# ---------------------------------------------------------------- noise floors
def binomial_se(p: float, n: int) -> float:
    return float(np.sqrt(p * (1 - p) / n))


def resplit_floor(correct, n_a: int = 200, n_resplits: int = 2000, seed: int = 0) -> dict:
    """Empirical floor: spread of base accuracy over random n_a / (rest) resplits of the sample.
    `correct` is the base model's per-item 0/1 correctness over all items (A+B)."""
    c = np.asarray(correct, float)
    rng = np.random.default_rng(seed)
    a, b = np.empty(n_resplits), np.empty(n_resplits)
    for r in range(n_resplits):
        perm = rng.permutation(c.size)
        a[r], b[r] = c[perm[:n_a]].mean(), c[perm[n_a:]].mean()
    return {"sd_A_pts": 100 * a.std(), "sd_B_pts": 100 * b.std(), "sd_A_minus_B_pts": 100 * (a - b).std()}
