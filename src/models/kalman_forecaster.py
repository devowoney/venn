"""Potential-well Kalman forecaster (D-058, design record `memory/conditional_forecast_design.md` §20).

Each live channel is a damped particle in a quadratic potential well around its own slow tendency m(t) (user's idea):
  - the further y is from m, the higher the potential, and the more likely the next move goes back toward m;
  - when dy/dt is small far from m, the stored potential turns back into motion: a turning point is coming.

    dy = v dt
    dv = -k (y - m) dt - gamma v dt + sigma dW          restoring force + friction + random kicks
    dm = sqrt(q) dW_m                                   the tendency drifts slowly
    z_t = y_t + eps,  eps ~ N(0, r)                     what we read = the particle + everything the well does not explain

One point's y and dz/dt would read local noise as dynamics, so the state (y, v, m) is estimated by a causal KALMAN FILTER
over the launch's last W steps -- not data assimilation: only the channel's own past enters, nothing upstream is
corrected. The forecast is the exact propagation of the filtered state through the same physics: Gaussian, but its
centre swings back from crests like the truth and its width depends on where the particle is and how sure the filter is.

The physics (k, gamma, sigma, r, q) per channel and launch is read from the history by the D-057 channel-query reader
(family + kernel + own past). `static` = one constant physics per channel (no reader): the control for what reading adds.

`friction: gauss` (D-059): in the FORECAST only, the friction depends on the distance from the tendency,
    dv = -k (y - m) dt - gamma exp(lambda (y - m)^2) v dt + sigma dW,
with lambda a 6th physics output (lambda = 0 is D-058). lambda > 0 keeps the momentum through the middle and brakes at
the crests -- the overdamped hedge of F-58 (the chaotic median a delayed, shrunk copy of the present) can then relax
where the particle is near m. The filter stays the exact linear one (its estimate is already on time, F-58 addendum);
the forecast steps EKF-style: mean by the exact step at the current friction, covariance by the step of the Jacobian.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.models.dist_forecaster import DistForecaster

# bounds of each physical parameter (canonical z, dt = 1 step) and the value a fresh model starts from
#   k      well curvature = omega^2: periods 2 pi / sqrt(k) from ~6 to ~2000 steps
#   gamma  friction per step: from nearly free oscillation to strongly overdamped
#   sigma  std of the velocity kick per step
#   r      variance of what the well does not explain (z units^2)
#   q      variance of the tendency's drift per step (slow)
PHYS = dict(k=(1e-6, 1.0, 1e-2), gamma=(1e-3, 3.0, 5e-2), sigma=(1e-4, 2.0, 2e-2), r=(1e-6, 2.0, 1e-2),
            q=(1e-9, 1e-2, 1e-5))
NAMES = tuple(PHYS)
GAMMA_EFF = (1e-4, 30.0)        # the position-dependent friction is kept in this range (beyond it: no gradient in x)


def bounded(raw: torch.Tensor, lo: float, hi: float, init: float) -> torch.Tensor:
    """Log-uniform squashing into [lo, hi]; raw = 0 gives `init`."""
    a, b = math.log(lo), math.log(hi)
    c = math.log((math.log(init) - a) / (b - math.log(init)))       # logit of init's position in [a, b]
    return torch.exp(a + (b - a) * torch.sigmoid(raw + c))


def well_matrices(k, gamma, sigma, q):
    """Drift F [...,3,3] of the state (y, v, m) and the noise intensity G [...,3,3] of the well physics."""
    F = torch.zeros(*k.shape, 3, 3, dtype=k.dtype, device=k.device)
    F[..., 0, 1] = 1.0
    F[..., 1, 0], F[..., 1, 1], F[..., 1, 2] = -k, -gamma, k
    G = torch.zeros_like(F)
    G[..., 1, 1], G[..., 2, 2] = sigma ** 2, q
    return F, G


def transition(F, G):
    """Exact one-step transition Phi and process covariance Q of ds = F s dt + noise(G) (Van Loan)."""
    M = torch.zeros(*F.shape[:-2], 6, 6, dtype=F.dtype, device=F.device)
    M[..., :3, :3], M[..., :3, 3:], M[..., 3:, 3:] = -F, G, F.transpose(-1, -2)
    E = torch.linalg.matrix_exp(M)
    Phi = E[..., 3:, 3:].transpose(-1, -2)
    Q = Phi @ E[..., :3, 3:]
    return Phi, 0.5 * (Q + Q.transpose(-1, -2))


def discretize(k, gamma, sigma, q):
    """Exact one-step transition Phi [...,3,3] and process covariance Q [...,3,3] of the (linear) well physics."""
    return transition(*well_matrices(k, gamma, sigma, q))


def kalman_forecast(win: torch.Tensor, phys: dict, leads: int, keep_state: bool = False):
    """Filter each window and propagate. win [N, W] observed values (oldest first), phys {name: [N]} ->
    mean [N, A], var [N, A] of z(t+a) (r included); optionally the filtered state (y, v, m) and its covariance."""
    win = win.double()
    p = {n: v.double() for n, v in phys.items()}
    Phi, Q = discretize(p["k"], p["gamma"], p["sigma"], p["q"])
    r = p["r"]
    N, W = win.shape
    # diffuse start: level and tendency at the first value, velocity unknown
    x = torch.stack([win[:, 0], torch.zeros_like(win[:, 0]), win[:, 0]], -1)[..., None]   # [N,3,1]
    P = torch.diag_embed(torch.tensor([1.0, 0.1, 1.0], dtype=win.dtype, device=win.device)).expand(N, 3, 3)
    PhiT = Phi.transpose(-1, -2)
    for j in range(W):
        if j > 0:                                                  # predict one step through the physics
            x = Phi @ x
            P = Phi @ P @ PhiT + Q
        # update with the observed value: the gain decides how much of the surprise is dynamics vs noise
        S = P[:, 0, 0] + r
        g = P[:, :, 0] / S[:, None]                                # [N,3]
        x = x + g[..., None] * (win[:, j] - x[:, 0, 0])[:, None, None]
        P = P - g[:, :, None] * P[:, None, 0, :]
        P = 0.5 * (P + P.transpose(-1, -2))
    xf, Pf = x, P
    lam = p.get("lam")
    means, vars_ = [], []
    for _ in range(leads):                                         # propagation, no new data
        if lam is None:                                            # D-058: exact, the physics is linear
            x = Phi @ x
            P = Phi @ P @ PhiT + Q
        else:                                                      # D-059: friction set by where the particle is now
            dev = x[:, 0, 0] - x[:, 2, 0]                          # distance from the tendency
            g_raw = p["gamma"] * torch.exp((lam * dev ** 2).clamp(max=20.0))
            g_eff = g_raw.clamp(*GAMMA_EFF)
            Fa, G = well_matrices(p["k"], g_eff, p["sigma"], p["q"])
            # Jacobian of the drift: moving y (or m) also changes the friction on v
            s = 2 * lam * dev * g_eff * x[:, 1, 0] * ((g_raw > GAMMA_EFF[0]) & (g_raw < GAMMA_EFF[1]))
            dJ = torch.zeros_like(Fa)
            dJ[:, 1, 0], dJ[:, 1, 2] = -s, s
            PhiJ, QJ = transition(Fa + dJ, G)
            x = torch.linalg.matrix_exp(Fa) @ x                    # mean: exact step at the current friction
            P = PhiJ @ P @ PhiJ.transpose(-1, -2) + QJ
            P = 0.5 * (P + P.transpose(-1, -2))
        means.append(x[:, 0, 0])
        vars_.append(P[:, 0, 0] + r)
    out = (torch.stack(means, 1), torch.stack(vars_, 1))
    if keep_state:
        out = out + (xf[..., 0], Pf)
    return out


class KalmanForecaster(nn.Module):
    """History z [B,T,K] -> physics [B,T,K,5] per launch; `forecast` turns physics + windows into Gaussian forecasts."""

    def __init__(self, K: int, families, masks: torch.Tensor, leads: int = 64, window: int = 512, physics: str = "reader",
                 d: int = 64, layers: int = 3, query_layers: int = 2, heads: int = 4, dropout: float = 0.1,
                 friction: str = "linear", lambda_max: float = 0.5):
        super().__init__()
        self.K, self.A, self.W, self.kind = K, leads, window, physics
        self.friction, self.lambda_max = friction, lambda_max
        n = len(NAMES) + (friction == "gauss")                     # + lambda of the position-dependent friction
        if physics == "reader":
            # the D-057 channel-query reader; its own distribution head is not used here
            self.reader = DistForecaster(K, families, masks, leads=1, d=d, layers=layers, query_layers=query_layers,
                                         heads=heads, dropout=dropout)
            self.phys_head = nn.Linear(d, n)
            nn.init.zeros_(self.phys_head.weight)                  # start at the PHYS init physics, lambda = 0
            nn.init.zeros_(self.phys_head.bias)
        self.base = nn.Parameter(torch.zeros(K, n))                # per-channel physics (the whole model if static)

    def physics(self, z: torch.Tensor) -> torch.Tensor:
        """Raw physics [B,T,K,5] at every launch (causal: launch t reads the history up to t)."""
        B, T, K = z.shape
        raw = self.base.expand(B, T, K, -1)
        if self.kind == "reader":
            raw = raw + self.phys_head(self.reader.encode(z))
        return raw

    def named(self, raw: torch.Tensor) -> dict:
        out = {n: bounded(raw[..., i], *PHYS[n]) for i, n in enumerate(NAMES)}
        if self.friction == "gauss":                               # lambda in (-lambda_max, lambda_max), 0 at raw = 0
            out["lam"] = self.lambda_max * torch.tanh(raw[..., len(NAMES)] / self.lambda_max)
        return out

    def forecast(self, z: torch.Tensor, raw: torch.Tensor, t: torch.Tensor, keep_state: bool = False):
        """Launches t [n] (each >= W - 1) of one history z [T,K] with raw physics [T,K,5] -> mean, var [n, A, K]."""
        n, K = len(t), self.K
        idx = t[:, None] + torch.arange(-self.W + 1, 1, device=z.device)[None]       # [n,W]
        win = z[idx].permute(0, 2, 1).reshape(n * K, self.W)                          # [n*K,W]
        phys = {k: v.reshape(n * K) for k, v in self.named(raw[t]).items()}
        out = kalman_forecast(win, phys, self.A, keep_state)
        mean, var = (o.view(n, K, self.A).permute(0, 2, 1).float() for o in out[:2])
        if keep_state:
            return mean, var, out[2].view(n, K, 3).float(), out[3].view(n, K, 3, 3).float()
        return mean, var
