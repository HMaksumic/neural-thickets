"""Matrices-only perturbation set (decided 2026-11-28): pythia-70m-deduped names, CPU."""
import pytest
import torch

from src.perturb import (PERTURB_SETS, CheckpointWeights, generate_noise, include_matrices, param_specs,
                         perturbed_params, set_weights)
from src.score import load_model


@pytest.fixture(scope="module")
def model():
    return load_model("EleutherAI/pythia-70m-deduped", "step143000")[0]


def _bits(t):
    return t.detach().contiguous().view(torch.int32)


def test_matrices_only_selection(model):
    specs = param_specs(model, include_matrices)
    names = [s.name for s in specs]
    assert len(specs) == 26                                   # embed_in + 6 layers x 4 + embed_out
    assert "gpt_neox.embed_in.weight" in names
    assert any(n in names for n in ("lm_head.weight", "embed_out.weight"))
    assert not any("norm" in n for n in names)
    assert not any(n.endswith(".bias") for n in names)
    every = dict(model.named_parameters())
    missing = [n for n, p in every.items() if p.ndim >= 2 and n not in names]
    assert not missing


def test_only_matrices_change_and_noise_matches_all_set(model):
    specs_m = param_specs(model, include_matrices)
    specs_a = param_specs(model, PERTURB_SETS["all"][0])
    params = perturbed_params(model, specs_m)
    before = {n: _bits(p).clone() for n, p in model.named_parameters()}
    ck = CheckpointWeights(model, specs_m)
    noise_m = generate_noise(7, specs_m)
    noise_a = {s.name: t for s, t in zip(specs_a, generate_noise(7, specs_a))}
    for s, t in zip(specs_m, noise_m):                        # same global param index -> same noise
        assert torch.equal(t, noise_a[s.name])
    for mode, sig in (("absolute", 1e-3), ("relative", 0.05)):
        set_weights(params, ck, noise_m, ck.scales(mode, sig))
        changed = {n for n, p in model.named_parameters() if not torch.equal(before[n], _bits(p))}
        assert changed == {s.name for s in specs_m}, mode    # LayerNorm and biases untouched
    set_weights(params, ck)
    assert all(torch.equal(before[n], _bits(p)) for n, p in model.named_parameters())
