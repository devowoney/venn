"""Selection-mask encoder (v0, D-015 as revised 2026-08-26).

Soft-binary masks `sigmoid(logit/temp)` over the full (V,H,W) volume. `temp` is annealed toward
hard-binary by the training loop. `binary="ste"` (QG, user 2026-12-04) makes the masks truly binary:
the forward pass uses sigmoid > 0.5, the gradient is the soft sigmoid's (straight-through). The
per-layer domain is a deferred upgrade path.

Kernel semantics (D-013): each mask is a spatial sensor footprint at some scale/resolution;
masks may overlap and need NOT be orthogonal. The COLLECTION of channels is the encoding.

Init matters (D-016): a near-flat init (all masks ~0.5 everywhere) makes every channel read the
same spatial mean -> the channel correlation matrix is rank-1 and the whitening is degenerate from
step 0. `init="multiscale"` instead gives each channel a smooth random footprint at its own length
scale (ladder from a few cells to basin-scale), which is both the D-004 "random masks" start and
the D-013 multi-scale-sensor prior.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _blur2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of [N,1,H,W] with reflect padding. sigma in cells."""
    if sigma <= 0:
        return x
    radius = max(1, int(3 * sigma))
    t = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, k.view(1, 1, -1, 1))


def multiscale_logits(K: int, V: int, H: int, W: int, init_std: float,
                      sigma_min: float, sigma_max: float,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """Random smooth mask logits [K,V,H,W]; channel k gets its own length scale sigma_k.

    Scales run geometrically from `sigma_min` (small energetic patch) to `sigma_max` (basin-scale
    footprint), so the K channels start out looking at genuinely different regions AND scales.
    Each channel is standardized to `init_std`, so `sigmoid(logit/temp0)` spans a real 0..1 range
    instead of hugging 0.5.
    """
    noise = torch.randn(K * V, 1, H, W, generator=generator)
    sig = torch.logspace(math.log10(sigma_min), math.log10(sigma_max), K)
    out = torch.empty_like(noise)
    for k in range(K):
        sl = slice(k * V, (k + 1) * V)
        b = _blur2d(noise[sl], float(sig[k]))
        out[sl] = (b - b.mean()) / (b.std() + 1e-8)
    return (init_std * out).view(K, V, H, W)


class SelectionEncoder(nn.Module):
    """field[T,V,H,W] -> S[T,K] scalar channels via K soft-binary selection masks."""

    def __init__(self, K: int, V: int, H: int, W: int, temp: float = 1.0, norm: str = "none",
                 init: str = "multiscale", init_std: float = 1.5,
                 sigma_min: float = 1.0, sigma_max: float = 16.0, signed: bool = False,
                 binary: str = "soft", footprint: str = "free", size_fracs: tuple[float, float] = (0.30, 0.002),
                 generator: torch.Generator | None = None):
        super().__init__()
        self.temp = temp
        self.signed = signed
        # "free": every cell has its own logit (D-015). "region" (QG, 2026-12-07): each eye is ONE disc through all
        # layers, described by a centre and a radius only. On QG a free mask (~50 000 cells) fitted to ~500 days of a
        # slow field memorizes where the training eddies happened to sit, and its reading goes flat on truth (F-64..F-71);
        # fixed compact regions keep their signal there. Three numbers per eye cannot sculpt the training covariance.
        if footprint not in ("free", "region"):
            raise ValueError(f"unknown footprint: {footprint}")
        self.footprint = footprint
        if footprint == "region":
            # radii on the size ladder (eye 0 largest, as tgt_cnt in train.py): a disc of radius r covers pi r^2 of
            # each layer's H*W cells. Centres start spread over the basin; both are learned.
            frac = torch.logspace(math.log10(size_fracs[0]), math.log10(size_fracs[1]), K)
            self.log_r = nn.Parameter((frac * H * W / math.pi).sqrt().log())
            self.centre_raw = nn.Parameter(torch.logit(0.1 + 0.8 * torch.rand(K, 2, generator=generator)))
            self.register_buffer("yy", torch.arange(H, dtype=torch.float32).view(1, H, 1))
            self.register_buffer("xx", torch.arange(W, dtype=torch.float32).view(1, 1, W))
            self.V = V
            if binary not in ("soft", "ste"):
                raise ValueError("footprint=region supports binary soft | ste")
            self.binary = binary
            self.norm = norm
            return
        # "soft": the sigmoid itself is the mask (D-015). "ste": the eye IS a set of cells (0/1); the
        # sigmoid only carries the gradient, so cells near the 0.5 edge can still switch in or out.
        # "ternary" (user test 2026-12-04): each cell counts +1, 0 or -1 (tanh rounded at +-0.5, straight-through), so
        # an eye can read a DIFFERENCE between regions; breaks the non-negative rule of D-005 on purpose, a test only.
        if binary not in ("soft", "ste", "ternary"):
            raise ValueError(f"unknown binary mode: {binary}")
        self.binary = binary
        # normalization of s_i: "none" (whitening owns the scale -- default, D-015 rev),
        # "sqrt" (divide by sqrt soft-count), "softcount" (divide by soft-count -- scale-invariant,
        # makes unit-variance whitening UNREACHABLE; kept only for ablation).
        self.norm = norm
        # mask logits over the full (V,H,W) volume, one set per channel -> [K,V,H,W]
        if init == "multiscale":
            w = multiscale_logits(K, V, H, W, init_std, sigma_min, sigma_max, generator)
        elif init == "random":                                # white-noise logits (no structure)
            w = init_std * torch.randn(K, V, H, W, generator=generator)
        elif init == "flat":                                  # legacy near-0.5 init (degenerate)
            w = 0.01 * torch.randn(K, V, H, W, generator=generator)
        else:
            raise ValueError(f"unknown init: {init}")
        self.logits = nn.Parameter(w)

    def masks(self) -> torch.Tensor:
        """Selection masks [K,V,H,W]: soft-binary in [0,1], or signed in [-1,1] if `signed`.

        `signed=True` is a DIAGNOSTIC ABLATION only (D-005 rejects free continuous kernels): it
        tests whether the residual channel correlation is imposed by non-negativity, since a
        non-negative sensor can never cancel a shared positive large-scale mode.
        """
        if self.footprint == "region":
            # the disc's edge is a 1-cell sigmoid ramp: in "ste" the eye is exactly the cells inside the disc, and the
            # ramp only carries the gradient that moves the centre and the radius
            H, W = self.yy.shape[1], self.xx.shape[2]
            c = torch.sigmoid(self.centre_raw)                                      # [K,2] in 0..1
            cy, cx = (c[:, 0] * (H - 1)).view(-1, 1, 1), (c[:, 1] * (W - 1)).view(-1, 1, 1)
            d = ((self.yy - cy) ** 2 + (self.xx - cx) ** 2 + 1e-6).sqrt()           # [K,H,W] distance to centre
            soft = torch.sigmoid((self.log_r.exp().view(-1, 1, 1) - d) / self.temp)
            if self.binary == "ste":
                soft = (soft > 0.5).to(soft.dtype) + soft - soft.detach()
            return soft.unsqueeze(1).expand(-1, self.V, -1, -1)                    # same disc in every layer (B2c)
        if self.binary == "ternary":
            soft = torch.tanh(self.logits / self.temp)
            hard = torch.sign(soft) * (soft.abs() > 0.5).to(soft.dtype)
            return hard + soft - soft.detach()               # value = -1/0/+1, gradient = tanh's
        if self.signed:
            return torch.tanh(self.logits / self.temp)
        soft = torch.sigmoid(self.logits / self.temp)
        if self.binary == "ste":
            hard = (soft > 0.5).to(soft.dtype)
            return hard + soft - soft.detach()               # value = hard 0/1, gradient = soft
        return soft

    def uncovered(self) -> torch.Tensor:
        """How unobserved each cell is [H,W] (0 = inside at least one eye), for the space-coverage term (QG 2026-12-07:
        eyes should find ANY readable signal, also a quiet level, not only the variable west).

        region: distance from the cell to the nearest disc edge, as a fraction of the basin side. A geometric measure,
        so an empty corner pulls its nearest disc from any distance (the binary edge's gradient vanishes 2 cells away).
        free: 1 - the number of masks over the cell, floored at 0, summed over layers' mean.
        """
        if self.footprint == "region":
            H, W = self.yy.shape[1], self.xx.shape[2]
            c = torch.sigmoid(self.centre_raw)
            cy, cx = (c[:, 0] * (H - 1)).view(-1, 1, 1), (c[:, 1] * (W - 1)).view(-1, 1, 1)
            d = ((self.yy - cy) ** 2 + (self.xx - cx) ** 2 + 1e-6).sqrt()
            gap = (d - self.log_r.exp().view(-1, 1, 1)).min(dim=0).values      # [H,W] distance outside nearest disc
            return torch.relu(gap) / max(H, W)
        return torch.relu(1.0 - self.masks().abs().sum(dim=0)).mean(dim=0)

    def soft_count(self) -> torch.Tensor:
        """Effective number of selected cells per channel [K]."""
        return self.masks().abs().sum(dim=(1, 2, 3))

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        """field [T,V,H,W] -> S [T,K]. s_i = <mask_i, field> (optionally count-normalized)."""
        m = self.masks()                                     # [K,V,H,W]
        num = torch.einsum("tvhw,kvhw->tk", field, m)        # [T,K] masked sum
        if self.norm == "softcount":
            return num / m.sum(dim=(1, 2, 3)).clamp_min(1e-6)
        if self.norm == "sqrt":
            return num / m.sum(dim=(1, 2, 3)).clamp_min(1e-6).sqrt()
        return num                                           # "none": whitening sets the scale
