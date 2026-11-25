"""Deterministic Gaussian weight perturbations with restore-from-pristine-copy.

  theta' = theta + scale_t * eps_t(seed),   eps_t ~ N(0, I)
  absolute: scale_t = sigma
  relative: scale_t = sigma * RMS(theta_t)   (RMS of the pristine tensor at this checkpoint)

Noise for tensor t under `seed` comes from its own torch.Generator seeded with
`seed * 100003 + t`, where t is the tensor's index in `model.named_parameters()`.
That order (and every shape) is identical across a model's checkpoints, so the
same seed gives the same noise direction at every checkpoint (common random numbers).
Noise is drawn in fp32 on CPU (CPU and CUDA generators give different streams,
so CPU keeps it device-independent), added to the fp32 pristine value, then cast.

Unlike the released RandOpt code we (a) never reset a shared RNG per tensor
(same-shaped tensors would get identical noise) and (b) never subtract noise
in low precision to restore; we copy back from the pristine weights.
"""
from __future__ import annotations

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


class Perturber:
    """Holds a pristine fp32 copy of the selected parameters; applies/restores perturbations in place."""

    def __init__(self, model: torch.nn.Module, include: Callable = include_all,
                 pristine_device: str | None = None, noise_device: str = "cpu"):
        self.model = model
        self.noise_device = noise_device
        # (param_idx, name, param) for perturbed tensors; idx is position in the full named_parameters() list
        self.params = [(i, n, p) for i, (n, p) in enumerate(model.named_parameters()) if include(n, p)]
        self.pristine = {n: p.detach().to(pristine_device or p.device, torch.float32, copy=True)
                         for _, n, p in self.params}
        self.rms = {n: w.pow(2).mean().sqrt().item() for n, w in self.pristine.items()}
        self.n_perturbed = sum(p.numel() for _, _, p in self.params)

    def scale(self, name: str, mode: str, sigma: float) -> float:
        if mode == "absolute":
            return sigma
        if mode == "relative":
            return sigma * self.rms[name]
        raise ValueError(f"unknown sigma mode {mode!r}")

    @torch.no_grad()
    def apply(self, seed: int, sigma: float, mode: str = "absolute") -> None:
        """Set weights to pristine + scale * noise(seed). Always starts from the pristine copy."""
        for idx, name, p in self.params:
            base = self.pristine[name]
            eps = make_noise(seed, idx, p.shape, self.noise_device).to(base.device)
            p.copy_(base + self.scale(name, mode, sigma) * eps)   # fp32 add, cast on copy

    @torch.no_grad()
    def restore(self) -> None:
        for _, name, p in self.params:
            p.copy_(self.pristine[name])

    def mean_relative_noise(self, sigma: float, mode: str) -> float:
        """Parameter-count-weighted mean of scale_t / RMS(theta_t): used to match sigma_rel to sigma_abs."""
        tot = 0.0
        for _, n, p in self.params:
            r = self.rms[n]
            if r > 0:
                tot += p.numel() * self.scale(n, mode, sigma) / r
        return tot / self.n_perturbed
