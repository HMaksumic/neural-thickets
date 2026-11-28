"""Regression test for the checkpoint bank (bug in job 30851232: with matrices-only perturbation,
switching checkpoints left LayerNorm/bias of the first-loaded checkpoint in place)."""
import pytest
import torch

from src.perturb import PERTURB_SETS, generate_noise
from src.runner import load_bank
from src.score import load_model

MODEL, STEPS = "EleutherAI/pythia-70m-deduped", [1000, 143000]


@pytest.fixture(scope="module")
def setup():
    model, tok, specs, params, bank = load_bank(MODEL, STEPS, "cpu", torch.float32,
                                                include=PERTURB_SETS["matrices"][0], log=lambda *_: None)
    fresh = {s: dict(load_model(MODEL, f"step{s}")[0].named_parameters()) for s in STEPS}
    return model, specs, bank, fresh


@pytest.mark.parametrize("order", [[143000, 1000, 143000], [1000, 143000, 1000]])
def test_switching_restores_every_parameter(setup, order):
    model, _, bank, fresh = setup
    for s in order:
        bank.set(s)
        for n, p in model.named_parameters():
            assert torch.equal(p, fresh[s][n]), f"{n} wrong after switching to step{s}"


def test_perturbed_switch_keeps_frozen_exact(setup):
    model, specs, bank, fresh = setup
    noise = generate_noise(3, specs)
    pert_names = {s.name for s in specs}
    for s in (143000, 1000):
        bank.set(s, noise, bank[s].scales("relative", 0.05))
        for n, p in model.named_parameters():
            if n in pert_names:
                assert not torch.equal(p, fresh[s][n])
            else:
                assert torch.equal(p, fresh[s][n]), f"frozen {n} wrong at step{s}"
