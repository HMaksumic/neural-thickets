"""Tests for the multi-checkpoint building blocks in src/perturb.py (tiny synthetic model, fast)."""
import copy

import pytest
import torch

from src.perturb import (CheckpointWeights, generate_noise, make_noise, param_specs,
                         perturbed_params, set_weights)


def _model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.LayerNorm(32), torch.nn.Linear(32, 32),
                               torch.nn.Linear(32, 32), torch.nn.Linear(32, 4))


def _bits(t):
    return t.detach().contiguous().view(torch.int32 if t.element_size() == 4 else torch.int16)


def test_threaded_noise_equals_serial():
    m = _model(); specs = param_specs(m)
    a = generate_noise(3, specs, n_threads=8)
    b = [make_noise(3, s.idx, s.shape) for s in specs]
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_same_noise_direction_across_checkpoints_and_relative_uses_each_rms():
    m1 = _model(0)
    m2 = copy.deepcopy(m1)
    with torch.no_grad():                       # "later checkpoint": different weights and norms
        for i, p in enumerate(m2.parameters()):
            p.mul_(0.5 + 0.3 * i).add_(0.01)
    specs = param_specs(m1)
    c1, c2 = CheckpointWeights(m1, specs), CheckpointWeights(m2, specs)
    params = perturbed_params(m1, specs)          # one model skeleton reused for both checkpoints
    noise = generate_noise(5, specs)
    for mode, sigma in (("absolute", 1e-2), ("relative", 5e-2)):
        dirs, scs = [], []
        for c in (c1, c2):
            sc = c.scales(mode, sigma)
            set_weights(params, c, noise, sc)
            dirs.append([(p.detach() - b) / s if s > 0 else None for p, b, s in zip(params, c.tensors, sc)])
            scs.append(sc)
            if mode == "relative":
                assert sc == pytest.approx([sigma * r for r in c.rms])
        n_cmp = 0
        for k in range(len(params)):
            if scs[0][k] > 0 and scs[1][k] > 0:        # RMS-0 tensors get no relative noise
                torch.testing.assert_close(dirs[0][k], dirs[1][k], rtol=0, atol=1e-3)  # same eps
                torch.testing.assert_close(dirs[0][k], noise[k], rtol=0, atol=1e-3)
                n_cmp += 1
        assert n_cmp >= len(params) - 1
    assert c1.rms != c2.rms


def test_fp16_pristine_restore_and_sigma0_bit_identical():
    m = _model().half()
    specs = param_specs(m); params = perturbed_params(m, specs)
    before = [_bits(p).clone() for p in params]
    c = CheckpointWeights(m, specs)
    noise = generate_noise(1, specs)
    set_weights(params, c, noise, c.scales("absolute", 1e-2))
    assert any(not torch.equal(b, _bits(p)) for b, p in zip(before, params))
    set_weights(params, c)
    assert all(torch.equal(b, _bits(p)) for b, p in zip(before, params))
    set_weights(params, c, noise, c.scales("absolute", 0.0))
    assert all(torch.equal(b, p.detach()) for b, p in zip(c.tensors, params))     # value-identical (+0/-0 aside)


def test_sigma_rel_matching():
    m = _model(); c = CheckpointWeights(m, param_specs(m))
    s_rel = c.sigma_rel_matching(1e-3)
    assert c.mean_relative_noise("relative", s_rel) == pytest.approx(c.mean_relative_noise("absolute", 1e-3))
    assert c.mean_relative_noise("relative", s_rel) == pytest.approx(s_rel)
