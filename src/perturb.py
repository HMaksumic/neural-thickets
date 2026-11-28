"""Deterministic Gaussian weight perturbations with restore-from-pristine-copy.

  theta' = theta + scale_t * eps_t(seed),   eps_t ~ N(0, I)
  absolute: scale_t = sigma
  relative: scale_t = sigma * RMS(theta_t)   (RMS of the pristine tensor at that checkpoint)

Noise for tensor t under `seed` comes from its own torch.Generator seeded with
`seed * 100003 + t`, where t is the tensor's index in `model.named_parameters()`.
That order (and every shape) is identical across a model's checkpoints, so the
same seed gives the same noise direction at every checkpoint (common random numbers).
Noise is drawn in fp32 on CPU (CPU and CUDA generators give different streams,
so CPU keeps it device-independent), then moved to the device. Weights are set as
`p.copy_(pristine.float() + scale * eps)`: fp32 add, cast on copy.

Unlike the released RandOpt code we (a) never reset a shared RNG per tensor
(same-shaped tensors would get identical noise) and (b) never subtract noise
in low precision to restore; we copy back from the pristine weights.

Building blocks (used by calibrate.py / sweep.py):
  param_specs(model)            -> which tensors are perturbed, with their global index
  generate_noise(seed, specs)   -> list of fp32 noise tensors (deterministic, threaded)
  CheckpointWeights(model, ...) -> pristine copy of one checkpoint + per-tensor RMS
  set_weights(params, ckpt, noise, scales)
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import torch

SEED_STRIDE = 100003
SIGMA_MODES = ("absolute", "relative")


def noise_seed(seed: int, param_idx: int) -> int:
    assert seed >= 0 and 0 <= param_idx < SEED_STRIDE
    return seed * SEED_STRIDE + param_idx


def make_noise(seed: int, param_idx: int, shape, device: str = "cpu") -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(noise_seed(seed, param_idx))
    return torch.randn(shape, generator=g, dtype=torch.float32, device=device)


def include_all(name: str, p: torch.nn.Parameter) -> bool:
    return True


def include_matrices(name: str, p: torch.nn.Parameter) -> bool:
    """Weight matrices only: every >=2-D parameter (attention/MLP weights, embed_in, embed_out/lm_head).
    Excludes LayerNorm gains and ALL biases (1-D). Deviation from the paper (which perturbs everything),
    decided 2026-11-28: in relative mode, LayerNorm gains/biases (RMS up to ~3.5/7.8) received 40-140x
    the noise they get in absolute mode and dominated the damage. See CLAUDE.md §3."""
    if p.ndim < 2:
        return False
    assert "norm" not in name.lower(), f"unexpected >=2-D norm parameter {name}"
    return True


# name -> (filter, description recorded in configs)
PERTURB_SETS = {
    "matrices": (include_matrices, "weight matrices only (ndim>=2: attn/MLP weights + embed_in + embed_out); no LayerNorm, no biases"),
    "all": (include_all, "all parameters"),
}


@dataclass(frozen=True)
class ParamSpec:
    idx: int          # position in the full model.named_parameters() list (noise seed component)
    name: str
    shape: tuple


def param_specs(model: torch.nn.Module, include: Callable = include_all) -> list[ParamSpec]:
    return [ParamSpec(i, n, tuple(p.shape)) for i, (n, p) in enumerate(model.named_parameters()) if include(n, p)]


def perturbed_params(model: torch.nn.Module, specs: list[ParamSpec]) -> list[torch.nn.Parameter]:
    by_name = dict(model.named_parameters())
    return [by_name[s.name] for s in specs]


def generate_noise(seed: int, specs: list[ParamSpec], device="cpu", n_threads: int | None = None) -> list[torch.Tensor]:
    """fp32 noise for every spec. Each tensor has its own generator, so threading doesn't change values."""
    if n_threads is None:   # respect the CPU allocation (SLURM cgroup), not the whole node
        n_threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        n_threads = max(1, min(16, n_threads))
    with ThreadPoolExecutor(n_threads) as ex:
        out = list(ex.map(lambda s: make_noise(seed, s.idx, s.shape), specs))
    return out if str(device) == "cpu" else [t.to(device, non_blocking=True) for t in out]


class CheckpointWeights:
    """Pristine copy of one checkpoint's perturbed tensors (stored in `dtype` on `device`) + fp32 RMS."""

    def __init__(self, model: torch.nn.Module, specs: list[ParamSpec], device=None, dtype=None):
        params = perturbed_params(model, specs)
        self.specs = specs
        self.tensors = [p.detach().to(device or p.device, dtype or p.dtype, copy=True) for p in params]
        self.rms = [t.float().pow(2).mean().sqrt().item() for t in self.tensors]
        self.numel = [t.numel() for t in self.tensors]

    def scales(self, mode: str, sigma: float) -> list[float]:
        if mode == "absolute":
            return [sigma] * len(self.tensors)
        if mode == "relative":
            return [sigma * r for r in self.rms]
        raise ValueError(f"unknown sigma mode {mode!r}")

    def mean_relative_noise(self, mode: str, sigma: float) -> float:
        """Parameter-count-weighted mean of scale_t / RMS_t (= sigma for relative mode)."""
        live = [(n, s, r) for n, s, r in zip(self.numel, self.scales(mode, sigma), self.rms) if r > 0]
        return sum(n * s / r for n, s, r in live) / sum(n for n, _, _ in live)   # RMS-0 tensors excluded

    def sigma_rel_matching(self, sigma_abs: float) -> float:
        """sigma_rel such that relative mode has the same weighted mean relative noise as sigma_abs here."""
        return self.mean_relative_noise("absolute", sigma_abs)


@torch.no_grad()
def set_weights(params: list[torch.nn.Parameter], ckpt: CheckpointWeights,
                noise: list[torch.Tensor] | None = None, scales: list[float] | None = None) -> None:
    """p <- pristine (+ scale * noise). Always from the pristine copy; never accumulates."""
    for k, p in enumerate(params):
        base = ckpt.tensors[k]
        if noise is None:
            p.copy_(base)
        else:
            p.copy_(base.float() + scales[k] * noise[k].to(base.device))


class Perturber:
    """Single-checkpoint convenience wrapper: apply(seed, sigma, mode) / restore()."""

    def __init__(self, model: torch.nn.Module, include: Callable = include_all,
                 pristine_device: str | None = None):
        self.model = model
        self.specs = param_specs(model, include)
        self.params = [(s.idx, s.name, p) for s, p in zip(self.specs, perturbed_params(model, self.specs))]
        self.ckpt = CheckpointWeights(model, self.specs, device=pristine_device, dtype=torch.float32)
        self.pristine = {s.name: t for s, t in zip(self.specs, self.ckpt.tensors)}
        self.rms = {s.name: r for s, r in zip(self.specs, self.ckpt.rms)}
        self.n_perturbed = sum(self.ckpt.numel)

    def scale(self, name: str, mode: str, sigma: float) -> float:
        if mode == "absolute":
            return sigma
        if mode == "relative":
            return sigma * self.rms[name]
        raise ValueError(f"unknown sigma mode {mode!r}")

    def apply(self, seed: int, sigma: float, mode: str = "absolute") -> None:
        noise = generate_noise(seed, self.specs)
        set_weights([p for _, _, p in self.params], self.ckpt, noise, self.ckpt.scales(mode, sigma))

    def restore(self) -> None:
        set_weights([p for _, _, p in self.params], self.ckpt)

    def mean_relative_noise(self, sigma: float, mode: str) -> float:
        return self.ckpt.mean_relative_noise(mode, sigma)
