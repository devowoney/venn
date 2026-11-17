"""Distribution forecaster -- module 2's SECOND attention model: the history gives p(z(t+a)) directly (D-057, design
record `memory/conditional_forecast_design.md` §19). Independent of the deterministic forecaster: it reads no zhat.

Each live channel ASKS the history for its own future distribution. What it asks with is what the observer knows about
it: its dynamic FAMILY and its KERNEL (the footprint the eye reads it through), plus its own recent values.

    h_t           = causal-attention(z_0 ... z_t)                         joint-history trunk (module 1's token)
    q_i(t)        = family_i + kernel_i + own_i(t)                        one query per channel and launch
    q_i(t)       <- cross-attention(q_i(t), h_<=t), then attention across channels at t
    head(q_i(t))  -> (mu, w, eps, delta) for every lead

Marginal = SINH-ARCSINH (Jones & Pewsey 2009). With y = (z - mu) / w the normal score is eta = sinh(delta asinh(y) - eps),
so one shape family holds every family's idea with the Gaussian as its special case (eps = 0, delta = 1):
  stationary / noise   Gaussian, only the width is learned (narrow if the data allow it, not by decree)
  cyclic               eps free: skewed, the sign read from the phase the query sees
  chaotic              eps and delta free: delta > 1 lightens the tails -> flatter middle
It has full support, so the log score exists everywhere and is the loss (F-56: the honest target for p(zhat)).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.history_forecaster import CausalBlock, rotary

FAMILIES = ("stationary", "cyclic", "chaotic", "noise")
EPS_MAX, DELTA_MIN, DELTA_MAX = 3.0, 0.5, 4.0
OWN = 16                                            # own recent values each query carries


# --- sinh-arcsinh marginal -------------------------------------------------------------------------------------------
def sas_score(z, mu, w, eps, delta):
    """Normal score eta of z and log density log f(z), elementwise."""
    y = (z - mu) / w
    u = (delta * torch.asinh(y) - eps).clamp(-40.0, 40.0)
    eta = torch.sinh(u)
    log_cosh = u.abs() + torch.log1p(torch.exp(-2 * u.abs())) - math.log(2.0)
    logf = (torch.log(delta) + log_cosh - 0.5 * torch.log1p(y ** 2) - 0.5 * eta ** 2
            - 0.5 * math.log(2 * math.pi) - torch.log(w))
    return eta, logf


def sas_quantile(eta, mu, w, eps, delta):
    """z at normal score eta (the inverse of sas_score): draws from N(0, R) map to members."""
    return mu + w * torch.sinh((torch.asinh(eta) + eps) / delta)


class KernelEmbed(nn.Module):
    """Footprint [k, V, H, W] -> one vector per channel. Flattened, not pooled: WHERE the eye looks is part of it."""

    def __init__(self, V: int, H: int, W: int, d: int):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(V, 16, 5, 2, 2), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.GELU())
        self.out = nn.Linear(32 * (H // 8) * (W // 8), d)

    def forward(self, masks):
        return self.out(self.cnn(masks).flatten(1))


class QueryBlock(nn.Module):
    """Channel queries read the trunk (causally, by lag) and then each other (same launch)."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.drop = heads, dropout
        self.nq, self.nk, self.nc, self.nm = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.po = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.cqkv, self.cpo = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def _split(self, x):
        n, L, d = x.shape
        return x.view(n, L, self.h, d // self.h).transpose(1, 2)

    def forward(self, x, mem, pos):
        """x [B,T,K,d] queries, mem [B,T,d] trunk output."""
        B, T, K, d = x.shape
        dp = self.drop if self.training else 0.0
        # 1. cross-attention: channel i at launch t reads the history up to t (rotary -> attention depends on the lag)
        xq = x.permute(0, 2, 1, 3).reshape(B * K, T, d)
        q = rotary(self._split(self.q(self.nq(xq))), pos)
        k, v = self.kv(self.nk(mem)).chunk(2, dim=-1)
        k = rotary(self._split(k), pos).repeat_interleave(K, dim=0)
        v = self._split(v).repeat_interleave(K, dim=0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        xq = xq + F.dropout(self.po(a.transpose(1, 2).reshape(B * K, T, d)), self.drop, self.training)
        # 2. across channels at the same launch: neighbouring footprints / coupled modes share what they read
        xc = xq.view(B, K, T, d).permute(0, 2, 1, 3).reshape(B * T, K, d)
        q, k, v = (self._split(t) for t in self.cqkv(self.nc(xc)).chunk(3, dim=-1))
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=dp)
        xc = xc + F.dropout(self.cpo(a.transpose(1, 2).reshape(B * T, K, d)), self.drop, self.training)
        xc = xc + F.dropout(self.mlp(self.nm(xc)), self.drop, self.training)
        return xc.view(B, T, K, d)


class DistForecaster(nn.Module):
    """History z [B,T,K] -> sinh-arcsinh parameters of z(t+a), each [B,T,A,K]: (mu, w, eps, delta)."""

    def __init__(self, K: int, families, masks: torch.Tensor, leads: int = 64, d: int = 64, layers: int = 3,
                 query_layers: int = 2, heads: int = 4, dropout: float = 0.4):
        super().__init__()
        self.K, self.A = K, leads
        fam = torch.as_tensor([FAMILIES.index(f) for f in families])
        self.register_buffer("fam", fam)
        # which shape parameters each channel may move (D-057): skew for cyclic + chaotic, tail weight for chaotic
        self.register_buffer("eps_free", ((fam == 1) | (fam == 2)).float())
        self.register_buffer("delta_free", (fam == 2).float())
        peak = masks.abs().flatten(1).amax(1).clamp_min(1e-8)
        self.register_buffer("masks", masks / peak[:, None, None, None])
        # trunk = module 1's reader of the joint history, own weights
        self.inp = nn.Linear(2 * K, d)
        self.blocks = nn.ModuleList(CausalBlock(d, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        # what each channel asks with
        self.fam_emb = nn.Embedding(len(FAMILIES), d)
        self.ker_emb = KernelEmbed(*masks.shape[1:], d)
        self.own = nn.Linear(OWN + 1, d)
        self.qblocks = nn.ModuleList(QueryBlock(d, heads, dropout) for _ in range(query_layers))
        self.qnorm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 4 * leads)
        nn.init.zeros_(self.head.weight)                    # start = persistence, Gaussian, width softplus(0) = 0.69
        nn.init.zeros_(self.head.bias)

    def own_values(self, z):
        """[B,T,K,OWN+1]: z_i(t) and its last OWN values relative to it (the channel's own delay embedding)."""
        pad = torch.cat([z[:, :1].expand(-1, OWN, -1), z], dim=1)              # replicate the first value backwards
        past = pad.unfold(1, OWN + 1, 1)[..., :-1]                              # [B,T,K,OWN] values t-OWN .. t-1
        return torch.cat([z[..., None], past - z[..., None]], dim=-1)

    def encode(self, z):
        """[B,T,K,d]: what each channel read from the history at each launch (also the Kalman forecaster's reader)."""
        B, T, K = z.shape
        dz = torch.cat([torch.zeros_like(z[:, :1]), z[:, 1:] - z[:, :-1]], dim=1)
        pos = torch.arange(T, device=z.device)
        h = self.inp(torch.cat([z, dz], dim=-1))
        for blk in self.blocks:
            h = blk(h, pos)
        mem = self.norm(h)
        ident = self.fam_emb(self.fam) + self.ker_emb(self.masks)              # [K,d] who the channel is
        x = ident[None, None] + self.own(self.own_values(z))                   # [B,T,K,d]
        for blk in self.qblocks:
            x = blk(x, mem, pos)
        return self.qnorm(x)

    def forward(self, z):
        B, T, K = z.shape
        p = self.head(self.encode(z)).view(B, T, K, self.A, 4).permute(0, 1, 3, 2, 4)   # [B,T,A,K,4]
        mu = z[:, :, None, :] + p[..., 0]                                      # residual on persistence
        w = F.softplus(p[..., 1]) + 1e-3
        eps = EPS_MAX * torch.tanh(p[..., 2] / EPS_MAX) * self.eps_free
        # delta = 1 at zero output; bounded in [DELTA_MIN, DELTA_MAX]
        c = math.log((1 - DELTA_MIN) / (DELTA_MAX - 1))
        delta = DELTA_MIN + (DELTA_MAX - DELTA_MIN) * torch.sigmoid(p[..., 3] + c)
        delta = 1.0 + (delta - 1.0) * self.delta_free
        return mu, w, eps, delta
