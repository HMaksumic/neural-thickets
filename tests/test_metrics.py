"""Unit tests for src/metrics.py on synthetic data."""
import numpy as np
import pytest

from src import metrics as M


# ---------------------------------------------------------------- density
def test_density_ties_and_strict():
    base = 0.5
    acc = np.array([0.5, 0.5, 0.505, 0.51, 0.49, 0.4]) # gains: 0, 0, +0.5, +1, -1, -10 pts
    d0 = M.density(acc, base, m=0)
    assert d0["delta"] == pytest.approx(4 / 6)
    assert d0["delta_strict"] == pytest.approx(2 / 6)
    assert d0["tie_rate"] == pytest.approx(2 / 6)
    d1 = M.density(acc, base, m=1)
    assert d1["delta"] == pytest.approx(1 / 6)          # +1 pt counts for >=
    assert d1["delta_strict"] == 0.0


def test_density_float_tolerance():
    # k/200 floats: 0.375 - 0.37 is not exactly 0.005 in floating point
    assert M.density([0.375], 0.37, m=0.5)["delta"] == 1.0
    assert M.density([0.37 + 1e-12], 0.37)["tie_rate"] == 1.0


def test_density_relative():
    assert M.density_relative([0.5, 0.515, 0.52], 0.5, 1.03) == pytest.approx(2 / 3)


# ---------------------------------------------------------------- held-out
def test_survival_perfectly_transferable():
    rng = np.random.default_rng(0)
    g = rng.normal(0, 0.03, 500)
    s = M.survival(0.5 + g, 0.5, 0.6 + g, 0.6, m=0)
    assert s["survival"] == 1.0 and s["n_selected"] == int((g >= 0).sum())
    assert M.gain_correlation(0.5 + g, 0.6 + g) == pytest.approx(1.0)


def test_survival_independent_matches_marginal():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.5, 0.03, 20000), rng.normal(0.5, 0.03, 20000)
    s = M.survival(a, 0.5, b, 0.5, m=0)
    assert abs(s["lift"]) < 0.02
    assert abs(M.gain_correlation(a, b)) < 0.03


def test_survival_strict_and_empty():
    s = M.survival([0.5, 0.51], 0.5, [0.5, 0.52], 0.5, m=0, strict=True)
    assert s["n_selected"] == 1 and s["survival"] == 1.0 and s["marginal_B"] == 0.5
    e = M.survival([0.4], 0.5, [0.6], 0.5, m=0)
    assert e["n_selected"] == 0 and np.isnan(e["survival"])


def test_gain_correlation_constant_is_nan():
    assert np.isnan(M.gain_correlation([0.5, 0.5], [0.4, 0.6]))


# ---------------------------------------------------------------- discordance
def test_discordance_identical_columns_zero():
    x = np.random.default_rng(2).normal(size=200)
    assert M.spectral_discordance(np.c_[x, 2 * x + 1, x ** 3]) == pytest.approx(0.0, abs=1e-12)


def test_discordance_independent_about_one():
    X = np.random.default_rng(3).normal(size=(5000, 3))
    assert M.spectral_discordance(X) == pytest.approx(1.0, abs=0.05)


def test_discordance_upper_bound_two_tasks():
    x = np.arange(100.0)
    assert M.spectral_discordance(np.c_[x, -x]) == pytest.approx(2.0)   # M/(M-1) for M=2


def test_percentile_ranks_ties():
    P = M.percentile_ranks([[1.0], [1.0], [3.0]])
    assert P[:, 0].tolist() == pytest.approx([0.5, 0.5, 1.0])


# ---------------------------------------------------------------- voting
def test_top_k_deterministic_ties():
    assert M.top_k([0.5, 0.7, 0.7, 0.6], 2).tolist() == [1, 2]
    assert M.top_k([0.5, 0.7, 0.7, 0.6], 3).tolist() == [1, 2, 3]


def test_majority_vote_clear_majority():
    preds = np.array([[0, 1], [0, 2], [1, 2]])          # K=3 voters, n=2 items
    scores = np.zeros((3, 2, 3))
    assert M.majority_vote(preds, scores).tolist() == [0, 2]


def test_majority_vote_tie_broken_by_summed_score():
    preds = np.array([[0], [1]])                        # 1-1 tie between choices 0 and 1
    scores = np.array([[[-1.0, -1.5, -0.1]], [[-2.0, -1.0, -0.1]]])
    # summed: choice0 = -3.0, choice1 = -2.5, choice2 = -0.2 (not tied -> ignored)
    assert M.majority_vote(preds, scores).tolist() == [1]


def test_majority_vote_ignores_missing_choices():
    preds = np.array([[0], [1]])
    scores = np.array([[[-1.0, -2.0, -np.inf]], [[-1.0, -2.0, -np.inf]]])
    assert M.majority_vote(preds, scores).tolist() == [0]


def test_majority_vote_k1_is_identity():
    rng = np.random.default_rng(4)
    s = rng.normal(size=(1, 50, 4))
    p = s.argmax(-1)
    assert np.array_equal(M.majority_vote(p, s), p[0])


def test_randopt_eval():
    gold = np.array([0, 1, 2, 3])
    preds = np.array([gold, gold, [1, 1, 1, 1], [3, 3, 3, 3]])
    scores = np.zeros((4, 4, 4))
    accA = [0.9, 0.8, 0.1, 0.2]                         # seeds 0,1 best on A
    r = M.randopt_eval(accA, preds, scores, gold, k=2)
    assert r["seeds"] == [0, 1] and r["acc_B"] == 1.0
    r3 = M.randopt_eval(accA, preds, scores, gold, k=3)   # 0,1,3: gold has 2 votes everywhere
    assert r3["acc_B"] == 1.0


# ---------------------------------------------------------------- floors
def test_binomial_se():
    assert M.binomial_se(0.5, 200) == pytest.approx(0.03536, abs=1e-4)


def test_resplit_floor_matches_hypergeometric():
    c = np.r_[np.ones(400), np.zeros(400)]              # p = 0.5, N = 800
    f = M.resplit_floor(c, n_a=200, n_resplits=4000, seed=0)
    # SD of a 200-subset mean without replacement: sqrt(p(1-p)/n * (N-n)/(N-1))
    expected = 100 * np.sqrt(0.25 / 200 * 600 / 799)
    assert f["sd_A_pts"] == pytest.approx(expected, rel=0.05)


def test_flip_rate():
    assert M.flip_rate([0, 1, 2, 3], [0, 1, 2, 3]) == 0.0
    assert M.flip_rate([0, 1, 2, 3], [0, 2, 2, 0]) == 0.5
