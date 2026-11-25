"""Unit tests for src/perturb.py (pythia-70m-deduped, final checkpoint, CPU, small task subsets)."""
import numpy as np
import pytest
import torch

from src.data import TASKS, load_splits
from src.perturb import Perturber, make_noise
from src.score import encode, evaluate, load_model

MODEL, REV = "EleutherAI/pythia-70m-deduped", "step143000"
N_SUB = 40           # examples per task for tests
SIGMA = 0.002


@pytest.fixture(scope="module")
def setup():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, tok = load_model(MODEL, REV)
    encs = {t: encode(tok, load_splits(t)["A"][:N_SUB]) for t in TASKS}
    return model, Perturber(model), encs


def _eval_all(model, encs):
    return {t: evaluate(model, e) for t, e in encs.items()}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.int32 if t.element_size() == 4 else torch.int16)


# ---------------------------------------------------------------- pure noise tests
def test_noise_deterministic():
    a, b = make_noise(5, 3, (64, 32)), make_noise(5, 3, (64, 32))
    assert torch.equal(a, b)
    assert not torch.equal(a, make_noise(6, 3, (64, 32)))


def test_same_shaped_tensors_get_different_noise(setup):
    model, pert, _ = setup
    by_shape = {}
    for idx, name, p in pert.params:
        by_shape.setdefault(tuple(p.shape), []).append((idx, name, p))
    groups = [g for g in by_shape.values() if len(g) > 1]
    assert groups, "expected repeated shapes across transformer layers"
    pert.apply(seed=11, sigma=SIGMA)
    try:
        n_checked = 0
        for g in groups:
            deltas = [(n, p.detach().float() - pert.pristine[n]) for _, n, p in g]
            for (n1, d1), (n2, d2) in zip(deltas, deltas[1:]):
                assert not torch.allclose(d1, d2), f"{n1} and {n2} got identical noise"
                # and uncorrelated: |r| within 5 standard errors (SE ~ 1/sqrt(n)) of 0
                c = torch.corrcoef(torch.stack([d1.flatten(), d2.flatten()]))[0, 1].abs().item()
                assert c < 5 / d1.numel() ** 0.5, (n1, n2, c)
                n_checked += 1
        assert n_checked >= 10
    finally:
        pert.restore()


# ---------------------------------------------------------------- model-level tests
def test_restore_is_bit_identical(setup):
    model, pert, _ = setup
    before = {n: _bits(p).clone() for n, p in model.named_parameters()}
    for seed in (0, 1, 2):
        for mode in ("absolute", "relative"):
            pert.apply(seed=seed, sigma=SIGMA, mode=mode)
            assert any(not torch.equal(before[n], _bits(p)) for n, p in model.named_parameters())
            pert.restore()
            for n, p in model.named_parameters():
                assert torch.equal(before[n], _bits(p)), f"{n} not bit-identical after restore"


def test_sigma_zero_reproduces_base_exactly(setup):
    model, pert, encs = setup
    base = _eval_all(model, encs)
    for mode in ("absolute", "relative"):
        pert.apply(seed=3, sigma=0.0, mode=mode)
        zero = _eval_all(model, encs)
        pert.restore()
        for t in TASKS:
            assert zero[t]["acc"] == base[t]["acc"], (mode, t)
            for st in base[t]["scores"]:
                np.testing.assert_array_equal(zero[t]["scores"][st], base[t]["scores"][st])


def test_same_seed_identical_twice_and_perturbation_is_not_a_noop(setup):
    model, pert, encs = setup
    base = _eval_all(model, encs)
    runs = []
    for _ in range(2):
        pert.apply(seed=7, sigma=SIGMA, mode="absolute")
        runs.append(_eval_all(model, encs))
        pert.restore()
    for t in TASKS:
        assert runs[0][t]["acc"] == runs[1][t]["acc"]
        for st in base[t]["scores"]:
            np.testing.assert_array_equal(runs[0][t]["scores"][st], runs[1][t]["scores"][st])
            assert not np.array_equal(runs[0][t]["scores"][st], base[t]["scores"][st])
    # restore -> base again
    after = _eval_all(model, encs)
    for t in TASKS:
        np.testing.assert_array_equal(after[t]["scores"]["sum"], base[t]["scores"]["sum"])


def test_relative_scale_uses_tensor_rms(setup):
    _, pert, _ = setup
    _, name, _ = pert.params[5]
    assert pert.scale(name, "relative", 0.1) == pytest.approx(0.1 * pert.rms[name])
    assert pert.scale(name, "absolute", 0.1) == 0.1
    assert pert.mean_relative_noise(0.1, "relative") == pytest.approx(0.1)
