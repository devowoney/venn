"""VENN v0 training: learn selection masks with slowness + whitening (SOP 02, D-015).

Online pair-minibatch SGD. All hyperparameters come from ./config/config.yaml (Hydra, D-014).
Artifacts + TensorBoard logs are written under ./.tmps/runs/<timestamp>/ (Hydra run dir).

Run:  conda run -n oceanai python -m src.train.train
      conda run -n oceanai python -m src.train.train train.max_steps=400 train.lambda_white=5
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

# make `src` importable even though Hydra changes the working directory to the run dir
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

import hydra                                              # noqa: E402
from omegaconf import DictConfig, OmegaConf               # noqa: E402
from torch.utils.tensorboard import SummaryWriter         # noqa: E402

from src.data.synthetic import GenConfig, generate_field, normalize_input  # noqa: E402
from src.data.qg import load_qg_field                       # noqa: E402
from src.models.encoder import SelectionEncoder            # noqa: E402
from src.train.spectral import (FAMILY_ROLE, band_plan, flat_ratio, level_term,  # noqa: E402
                               memory_term, rung_roles, soft_family_terms, spectral_terms,
                               structure_share, structure_term, family_q, soft_q, flat_vote)
from src.train.predictability import PRED_FAMILIES, make_rff, pred_family_terms  # noqa: E402


def _anneal(step: int, total: int, t0: float, t1: float) -> float:
    """Geometric temperature schedule t0 -> t1 over `total` steps."""
    frac = min(1.0, step / max(1, total - 1))
    return float(t0 * (t1 / t0) ** frac)


def _grad_norm(term: torch.Tensor, enc: SelectionEncoder) -> float:
    """How hard a loss term pulls on the eyes: |d term / d parameters| over ALL mask parameters (the per-cell logits,
    or the region centres and radii). Same number as the logits' gradient norm for free masks; 0 if unrelated."""
    gs = [g for g in torch.autograd.grad(term, list(enc.parameters()), retain_graph=True, allow_unused=True)
          if g is not None]
    return float(torch.sqrt(sum((g ** 2).sum() for g in gs))) if gs else 0.0


@hydra.main(version_base=None, config_path="../../config", config_name="config")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed)
    device = cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu"

    # --- data -----------------------------------------------------------------------------------
    # `data.source` (D-060): synthetic = the hidden-truth generator (default, unchanged); qg = the published QG
    # double gyre (src/data/qg.py). QG has no hidden-mode answer key, so every truth-based diagnostic below is
    # skipped for it (empty arrays in artifacts.npz) -- the QG truth is the held-out time slice, not modes.
    source = str(cfg.data.get("source", "synthetic"))
    if source == "qg":
        field_np, truth = load_qg_field(cfg.data.get("qg_path")), None
    else:
        gen_cfg = GenConfig(**{k: v for k, v in OmegaConf.to_container(cfg.data, resolve=True).items()
                               if k not in ("source", "qg_path")})
        field_np, truth = generate_field(gen_cfg, seed=cfg.seed)
    T = field_np.shape[0]
    # time split (SOP 02, D-030): the observer learns only from the PAST [0, t_fit). null = full record.
    # The final S is still encoded over all of T, so module 2 can be scored on days never seen here.
    t_fit = int(cfg.train.t_train) if cfg.train.get("t_train") else T
    # what the eye sees (SOP 02, input_norm experiment 2026-10-01): default = the generator's field as is
    field_np = normalize_input(field_np, cfg.train.get("input_norm", "none"), t_fit)
    field = torch.from_numpy(field_np).to(device)          # [T,V,H,W]
    T, V, H, W = field.shape
    field_fit = field[:t_fit]                              # [t_fit,V,H,W] the only data that trains
    # --- model / optim ----------------------------------------------------------------------
    K = int(cfg.model.K)
    if truth is not None:
        fams = [m["family"] for m in truth["modes"]]
        truth_amp = np.stack([m["amp"] for m in truth["modes"]])     # [n_modes,T] hidden answer key
        truth_phi = np.stack([m["phi"] for m in truth["modes"]])     # [n_modes,H,W]
        truth_scale = np.array([m["scale"] for m in truth["modes"]])
    else:                                                            # QG: no hidden modes (see above)
        fams, truth_amp, truth_phi, truth_scale = [], np.zeros((0, T)), np.zeros((0, H, W)), np.zeros(0)
    enc = SelectionEncoder(K=K, V=V, H=H, W=W, temp=cfg.model.temp0, norm=cfg.model.norm,
                           init=cfg.model.init, init_std=cfg.model.init_std,
                           sigma_min=cfg.model.sigma_min, sigma_max=cfg.model.sigma_max,
                           signed=bool(cfg.model.signed), binary=str(cfg.model.get("binary", "soft")),
                           footprint=str(cfg.model.get("footprint", "free")),
                           size_fracs=(float(cfg.model.size_max_frac), float(cfg.model.size_min_frac)),
                           generator=torch.Generator().manual_seed(cfg.seed)).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=cfg.train.lr)
    eye = torch.eye(K, device=device)
    B = int(cfg.train.batch)
    steps = int(cfg.train.max_steps)
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)  # index sampling RNG
    # observer-stability record (feature flag, default off): the masks every `snap_every` steps, so
    # a probe can ask whether the eye STOPS moving over training time (North Star 2026-09-30).
    snap_every = int(cfg.train.get("snap_every") or 0)
    snaps, snap_steps = [], []
    # train-until-stable (user 2026-12-04, QG one-batch): every `stop_every` steps compare the 0/1 masks with the
    # last check; stop once every eye has flipped at most `stop_change` of its cells for `stop_patience` checks in a
    # row. `max_steps` becomes a cap. null = off (fixed number of steps, as before).
    stop_change = cfg.train.get("stop_change")
    stop_every, stop_patience = int(cfg.train.get("stop_every", 250)), int(cfg.train.get("stop_patience", 8))
    prev_hard, n_stable, stopped = None, 0, False

    with torch.no_grad():                                  # untrained reference (D-013 baseline)
        masks_init = enc.masks().cpu().numpy()
        # reference energy density: the mean per-cell temporal variance of the field. A channel
        # whose var/count^2 falls below this is reading quieter-than-average cells (D-019).
        e_ref = field_fit.var(dim=0).mean().clamp_min(1e-12)
        # D-037: under `signal_moment: second` the LEVEL counts as signal, so the reference is the mean per-cell
        # second moment E[x^2] = var + mean^2 (same units as the channel's (mean^2 + var)/count^2 below)
        moment2 = str(cfg.train.get("signal_moment", "variance")) == "second"
        if moment2:
            e_ref = (field_fit ** 2).mean(dim=0).mean().clamp_min(1e-12)
        cell_mean = field_fit.reshape(t_fit, -1).mean(dim=0, keepdim=True)  # [1,N] for L_recon
        x_ref = ((field_fit.reshape(t_fit, -1) - cell_mean) ** 2).mean()    # field energy scale
        # geometric footprint ladder: channel 0 gets the largest target, channel K-1 the smallest
        # (matches the multiscale init's sigma ladder, reversed so index order reads big -> small)
        n_cells = float(V * H * W)
        tgt_cnt = torch.logspace(np.log10(cfg.model.size_max_frac),
                                 np.log10(cfg.model.size_min_frac), K,
                                 device=device) * n_cells                    # [K] target cell counts
        log_tol = float(np.log(cfg.train.size_tol))

        # --- spectral band ladder (D-024): assign each channel a TIMESCALE, not just a footprint --
        sp = cfg.train.spectral
        use_spec = bool(sp.enable)
        if use_spec:
            roles = rung_roles(K, list(sp.pop_target))
            band_w = band_plan(K, int(sp.win_len), roles, float(sp.slow_period_min),
                               float(sp.fast_period_max), float(sp.cyclic_period_max),
                               device=device)                                     # [K,n_bins]
            is_cyc = torch.tensor([r == "cyclic" for r in roles], device=device)
            is_slow = torch.tensor([r == "slow" for r in roles], device=device)
            is_fast = torch.tensor([r == "fast" for r in roles], device=device)
            # D-025: under `slow_objective: level` the stationary rungs are asked to be CONSTANT, so
            # they must be exempted from every term that presumes a channel fluctuates -- the
            # anti-death hinge (demands unit std), the energy floor (demands temporal variance in
            # the selected cells), and both spectral hinges (scored on a spectrum whose DC bin we
            # deliberately zero). `w_dyn` is 1 for the fluctuating rungs and 0 for the flat ones.
            flat_rungs = str(sp.slow_objective) == "level"
            w_dyn = (~is_slow).float() if flat_rungs else torch.ones(K, device=device)
            # DE-ALIGN the two ladders for the flat rungs. `rung_roles` puts the slow rungs at
            # channel 0..n-1, which the D-020 size ladder pins to the LARGEST footprints (28-32% of
            # the domain). Measured consequence (run 20260901_080506): the flat rungs are genuinely
            # flat (amp_ratio 0.023/0.049) but spatially diffuse -- they read a domain-wide static
            # average, aligning with the constant mode's own pattern at only |corr| 0.28. A static
            # structure has a SIZE of its own, unrelated to its timescale, so give those rungs their
            # own footprint target instead of the biggest rung on the ladder.
            if flat_rungs and float(sp.slow_size_frac) > 0:
                tgt_cnt = torch.where(is_slow, float(sp.slow_size_frac) * n_cells, tgt_cnt)
            print(f"[train] band ladder roles: {roles} | slow_objective={sp.slow_objective}")
        else:
            roles, band_w, is_cyc, is_slow, is_fast = [], None, None, None, None
            flat_rungs, w_dyn = False, torch.ones(K, device=device)
        # --- SOFT family assignment (SOP 02 `role_mode: soft`, 2026-10-29): no role is assigned; every step
        # each channel's family q_i is INFERRED from its own signal and weights that family's penalties.
        # The fixed `roles` above are then unused by the loss (kept only so the fixed-mode code stays intact).
        soft = use_spec and str(sp.get("role_mode", "fixed")) == "soft"
        use_pred = False                                   # D-035 measure; only read in soft mode
        if soft:
            band3 = band_plan(3, int(sp.win_len), list(FAMILY_ROLE), float(sp.slow_period_min),
                              float(sp.fast_period_max), float(sp.cyclic_period_max),
                              device=device)       # one band row per FAMILY: slow / whole cyclic range / fast
            if bool(sp.soft.get("pop_integer", True)):
                # WHOLE channels (2026-10-29): 1/3/6 rounded to counts exactly as the ladder does (K=16 -> 2/5/9).
                # A fractional target (1.6 stationary) was met by one committed channel + one parked at the cut.
                n_fam = rung_roles(K, list(sp.pop_target))
                pop = torch.tensor([n_fam.count(f) for f in FAMILY_ROLE], dtype=torch.float32, device=device) / K
            else:
                pop = torch.tensor(list(sp.pop_target), dtype=torch.float32, device=device)
                pop = pop / pop.sum()              # target population as fractions (1/3/6 -> .1/.3/.6)
            flat_rungs, w_dyn = False, torch.ones(K, device=device)   # exemptions follow q from step 1 on
            q_snaps = []
            # D-035: the predictability measure splits the MOVING channels into cyclic / chaotic / NOISE. Noise has no
            # share in the population target (it is what the deeper eyes should later decompose, W1).
            use_pred = str(sp.get("family_measure", "spectral")) == "predictability"
            fam_names = PRED_FAMILIES if use_pred else FAMILY_ROLE
            if use_pred:
                pop = torch.cat([pop, torch.zeros(1, device=device)])
                rff = make_rff(int(sp.pred.m_short), int(sp.pred.n_rff), int(cfg.seed), device=device)
            print(f"[train] SOFT family assignment | measure={sp.get('family_measure', 'spectral')} "
                  f"pop target {pop.tolist()} | soft={dict(sp.soft)}")

    writer = SummaryWriter(log_dir="tb")                   # under the Hydra run dir (.tmps/runs/..)
    print(f"[train] device={device} K={K} B={B} steps={steps} "
          f"lambda_white={cfg.train.lambda_white} | families={fams}")

    for step in range(steps):
        enc.temp = _anneal(step, steps, cfg.model.temp0, cfg.model.temp1)

        # pair starts. `train.slow_lag` (D-060 B2a): the slowness pair is (t, t+lag). 1 = the original consecutive
        # pair. On QG at 4 h a lag-1 pair changes by < 1e-4 of the channel's variance everywhere, so the term could
        # not tell eyes apart; 12 steps = 2 days restores a contrast (jet vs quiet cells ~4x).
        lag = int(cfg.train.get("slow_lag", 1))
        mode = str(cfg.train.get("batch_mode", "random"))
        if mode == "trajectory":
            # ONE WHOLE TRAJECTORY per step (user rule, 2026-12-04): every training snapshot from a start t0 to the end
            # of training, in time order, nothing sampled or mixed. Robustness comes only from varying the START:
            # t0 is drawn per step in [0, traj_t0_max) snapshots, so a trajectory is never shorter than
            # t_fit - traj_t0_max. All terms (decorrelation, coverage, energy, size) are computed over that trajectory,
            # slowness over all its (t, t+lag) pairs.
            t0_max = int(cfg.train.get("traj_t0_max", 0))
            t0 = int(torch.randint(0, max(t0_max, 1), (1,), generator=g))
            idx = torch.arange(t0, t_fit - lag)
        elif mode == "stream":
            # STREAMING in time order (user's design D-011, restored for QG 2026-12-04): the batch is ONE stretch of
            # time -- B snapshots `stream_stride` apart (6 = one per day -> 128 days) -- and the stretch moves forward
            # by `stream_advance` snapshots per step, wrapping to the start of training for the next pass. Random
            # batches (the D-015 default) let every step see moments from the whole record at once; F-61/F-62
            # measured that the eyes then share the training record out in TIME (one episode each).
            stride, adv = int(cfg.train.get("stream_stride", 6)), int(cfg.train.get("stream_advance", 1))
            span = (B - 1) * stride + lag                         # last pair partner must stay inside training
            n_start = t_fit - span                                # number of distinct window starts
            start = (step * adv) % n_start
            idx = start + stride * torch.arange(B)
        else:
            idx = torch.randint(0, t_fit - lag, (B,), generator=g)
        xb = field_fit[idx]                                # [B,V,H,W]
        xb1 = field_fit[idx + lag]                         # [B,V,H,W]
        s_t = enc(xb)                                       # [B,K]
        s_tp1 = enc(xb1)                                    # [B,K]

        # batch covariance of centered s_t (raw) -- used by all modes
        mu = s_t.mean(dim=0, keepdim=True)                 # [1,K]
        sc = s_t - mu                                      # [B,K]
        nb = s_t.shape[0]                                  # actual batch length (a whole trajectory varies per step)
        cov = (sc.T @ sc) / (nb - 1)                       # [K,K]
        cond = 1.0

        # DIFFERENTIABLE per-channel normalization. The scale factors must NOT be detached: a
        # detached std is a constant to autograd, so scaling every mask down shrinks the loss --
        # exactly how the first `corr` attempt drove var 1e6 -> 1e-40 (D-017).
        v = torch.diagonal(cov).clamp_min(1e-8)            # [K] channel variance (differentiable)
        inv = v.rsqrt()                                    # [K]
        corr = cov * inv[:, None] * inv[None, :]           # [K,K] unit diagonal, scale-invariant
        off = corr - torch.diag(torch.diagonal(corr))
        l_white = (off ** 2).sum() / (K * (K - 1))         # mean squared off-diagonal correlation

        if cfg.train.whitening == "corr":
            # Slowness as a RAYLEIGH QUOTIENT var(ds_i)/var(s_i) plus a decorrelation penalty on
            # the correlation matrix -- i.e. SFA's objective and constraint, both written so they
            # are invariant to mask scale in VALUE AND GRADIENT. Nothing can be won by shrinking
            # or by duplicating a channel, so the K channels must spread out (D-013/D-017).
            d = s_tp1 - s_t
            gap = (d - d.mean(dim=0, keepdim=True)) * inv  # scale-free per-channel gap
            l_slow = (gap ** 2).mean(dim=0).mean()         # = mean_i var(ds_i)/var(s_i)
            loss = cfg.train.lambda_slow * l_slow + cfg.train.lambda_white * l_white
        elif cfg.train.whitening == "hard":
            # ABLATION (fails -- kept for the record, D-017): detached ZCA of the correlation
            # matrix. Scale-free, but because `inv_sqrt` carries no gradient, redundancy is free:
            # duplicate channels leave near-zero eigenvalues that the eps floor never re-inflates,
            # so the whitened gap goes to ~0 with every channel carrying the SAME signal.
            with torch.no_grad():
                evals, evecs = torch.linalg.eigh(corr)     # corr = U diag(evals) U^T
                inv_sqrt = evecs @ torch.diag(
                    evals.clamp_min(cfg.train.white_eps).rsqrt()) @ evecs.T   # R^{-1/2} [K,K]
                cond = float(evals.max() / evals.clamp_min(cfg.train.white_eps).min())
            gap = ((s_tp1 - mu.detach()) - sc) * inv @ inv_sqrt   # whitened signal gap
            l_slow = (gap ** 2).sum(dim=1).mean()
            loss = l_slow
        else:                                              # "soft" ABLATION (collapses, D-015)
            gap = s_tp1 - s_t                              # slowness on RAW s (not scale-free)
            l_slow = (gap ** 2).sum(dim=1).mean()
            loss = l_slow + cfg.train.lambda_white * ((cov - eye) ** 2).sum()

        # anti-death hinge: nothing above forbids a mask going to literally 0 (a dead channel has
        # no signal to be slow or correlated). Require each channel's count-normalized signal to
        # keep unit std -- a VICReg-style one-sided hinge, inactive for any live channel.
        sd_n = (sc / enc.soft_count().clamp_min(1e-6).sqrt()).std(dim=0)      # [K]
        if moment2:   # D-037: a level-dominated channel is alive too -> RMS of the UNCENTERED signal
            sd_n = (s_t / enc.soft_count().clamp_min(1e-6).sqrt()).pow(2).mean(dim=0).sqrt()
        # weighted so a FLAT rung is not required to fluctuate (D-025); w_dyn is all-ones otherwise
        l_var = ((torch.relu(1.0 - sd_n) ** 2) * w_dyn).sum() / w_dyn.sum().clamp_min(1e-6)
        loss = loss + cfg.train.lambda_var * l_var

        # --- energy floor (D-019): keep each kernel ON SIGNAL -----------------------------------
        # e_i = var(s_i)/count_i^2 is the mean pairwise covariance of the selected cells: free of
        # mask SIZE, so it cannot be gamed by growing or shrinking the footprint. Without this the
        # scale-free L_slow walks every kernel into the dead corners of the domain (finding F-6).
        cnt = enc.soft_count().clamp_min(1e-6)                                # [K]
        e_ch = torch.diagonal(cov) / cnt ** 2                                 # [K] energy density
        if moment2:   # D-037: the coherent LEVEL of the selected cells counts as energy (static structure too)
            e_ch = (mu[0] ** 2 + torch.diagonal(cov)) / cnt ** 2
        l_energy = (((torch.relu(1.0 - e_ch / e_ref) ** 2) * w_dyn).sum()
                    / w_dyn.sum().clamp_min(1e-6))       # flat rungs exempt (D-025)
        if str(cfg.train.get("energy_mode", "floor")) == "reward":
            # QG (user 2026-12-04): no shape term; each eye should FOLLOW the high-variance region. The floor above
            # goes silent once met (F-62), so here the energy density is rewarded without a ceiling: -log(e/e_ref)
            # keeps pulling every eye toward cells that vary strongly and together. Bounded for binary masks
            # (a single cell's variance is the most a set can reach).
            l_energy = -((torch.log((e_ch / e_ref).clamp_min(1e-12)) * w_dyn).sum() / w_dyn.sum().clamp_min(1e-6))
        if cfg.train.lambda_energy:
            loss = loss + cfg.train.lambda_energy * l_energy
        if step == 0 and moment2:   # D-037: how strong the second-moment terms are at init, against L_white (D-019)
            g_w = _grad_norm(l_white, enc)
            for nm, term, lam in [("energy", l_energy, cfg.train.lambda_energy), ("var", l_var, cfg.train.lambda_var)]:
                g_t = _grad_norm(term, enc)
                print(f"[train] second-moment {nm}: |g_white|={g_w:.2e} |g_{nm}|={g_t:.2e} (x lambda {lam}) "
                      f"e/e_ref [{float((e_ch / e_ref).min()):.2f},{float((e_ch / e_ref).max()):.2f}]")

        # --- scale ladder (D-020): keep a DIVERSITY OF MASK TYPES ------------------------------
        # Left free, every mask shrinks to a tiny patch (init ~4095 cells -> median ~28), because
        # decorrelation prefers disjoint footprints AND e_i = var/count^2 is maximized by a tiny
        # coherent patch. So the "multi-scale sensor" picture (D-013) decays into 16 small patches.
        # Assign channel i a target footprint on a geometric ladder (small energetic patch ->
        # basin-scale) and penalize only OUTSIDE a tolerance factor, so it guides without pinning.
        l_size = (torch.relu((cnt / tgt_cnt).log().abs() - log_tol) ** 2).mean()
        if cfg.train.lambda_size:
            loss = loss + cfg.train.lambda_size * l_size

        # --- coverage / reconstruction (D-019): do the K channels SPAN the field? ---------------
        # Best linear decode of this batch's field from [1, s], solved in closed form and left
        # differentiable, so l_recon is exactly the unexplained variance fraction (1 - R^2). Also
        # penalizes redundancy: a duplicate channel buys no reduction, so its gradient points at
        # whatever residual is still unexplained.
        if cfg.train.lambda_recon:
            X = xb.reshape(nb, -1) - cell_mean                                 # [B,N]
            # decode from STANDARDIZED channels: with raw s (variance ~1e6) the normal-equation
            # matrix has entries ~1e9, `recon_ridge` is negligible against it, and with channels
            # still correlated at ~0.99 the solve is near-singular -> garbage gradients that swamp
            # every other term at any lambda. Standardizing puts G on a unit scale (D-019).
            S1 = torch.cat([torch.ones(nb, 1, device=device), sc * inv], dim=1)  # [B,K+1]
            G = S1.T @ S1 + cfg.train.recon_ridge * nb * torch.eye(K + 1, device=device)
            Wd = torch.linalg.solve(G, S1.T @ X)                              # [K+1,N]
            l_recon = ((X - S1 @ Wd) ** 2).mean() / x_ref
            loss = loss + cfg.train.lambda_recon * l_recon
        else:
            l_recon = torch.zeros((), device=device)

        # --- space coverage (QG, user 2026-12-07): leave no part of the basin unobserved --------------------------
        # The energy floor and decorrelation keep eyes on strong, distinct signal, so quiet places (a constant level,
        # a slow trend) end up seen by no eye. The principle is "find a readable signal whatever it is": this term costs
        # every cell that no eye observes, so eyes that cannot win on the jet move to the quiet interior. 0 = off.
        l_cover = enc.uncovered().mean()
        if cfg.train.get("lambda_cover", 0.0):
            loss = loss + cfg.train.lambda_cover * l_cover

        # --- spectral band ladder (D-024) --------------------------------------------------------
        # Needs CONTIGUOUS time, which the pair minibatch above cannot give: a lag-1 pair says
        # nothing about a period-300 cycle. Encoding the whole series is ~free here (one einsum over
        # T=2000 x 8192 cells), so we do that and slice `n_win` random windows out of it -- the
        # sampling noise that keeps the updates stochastic (D-011) comes from the window starts.
        if use_spec:
            S_all = enc(field_fit)                                            # [t_fit,K]
            L = int(sp.win_len)
            w0 = torch.randint(0, t_fit - L + 1, (int(sp.n_win),), generator=g)   # window starts
            S_win = torch.stack([S_all[s0:s0 + L] for s0 in w0.tolist()])     # [n_win,L,K]
        if use_spec and soft:
            # SOFT families: each channel's penalties are weighted by its inferred q_i. Same hinges and lambdas as
            # the ladder (see soft_family_terms).
            # COMMITMENT knob 1: anneal the family temperature, so q sharpens as the eye settles
            tau_end = sp.soft.get("tau_end")
            tau_now = _anneal(step, steps, float(sp.soft.tau), float(tau_end)) if tau_end else float(sp.soft.tau)
            if use_pred:
                q_stat, pen_flat = flat_vote(S_all, sp, tau_now)
                l_family, l_pop, l_ent, q, sdiag = pred_family_terms(S_all, q_stat, pen_flat, sp, pop, rff, tau_now)
                sdiag["r"] = flat_ratio(S_all).detach()
            else:
                l_family, l_pop, l_ent, q, sdiag = soft_family_terms(S_all, S_win, band3, sp, pop, tau=tau_now)
            if step == 0 and use_pred:
                # D-019 gradient match of each predictability hinge against L_white: suggested lambda = current * ratio
                g_w = torch.autograd.grad(l_white, enc.logits, retain_graph=True)[0].norm()
                for nm, term in sdiag["terms"].items():       # each hinge as if EVERY channel were in its family
                    g_j = torch.autograd.grad(term.mean(), enc.logits, retain_graph=True, allow_unused=True)[0]
                    g_j = g_j.norm() if g_j is not None else torch.zeros((), device=device)
                    print(f"[train] pred grad match at init: |g_white|={g_w:.2e} |g_{nm}|={g_j:.2e} "
                          f"-> lambda_{nm} x{float(g_w / g_j.clamp_min(1e-20)):.3g} of the configured weight")
            if step == 0:
                # gradient match (the D-019 convention): report |g_pop|, |g_ent| vs |g_white| at init
                g_w = torch.autograd.grad(l_white, enc.logits, retain_graph=True)[0].norm()
                g_p = torch.autograd.grad(l_pop, enc.logits, retain_graph=True)[0].norm()
                g_e = torch.autograd.grad(l_ent, enc.logits, retain_graph=True)[0].norm()
                print(f"[train] grad match at init: |g_white|={g_w:.2e} |g_pop|={g_p:.2e} |g_ent|={g_e:.2e} "
                      f"-> lambda_pop ~ {float(g_w / g_p.clamp_min(1e-20)):.3g} (config {sp.soft.lambda_pop}), "
                      f"lambda_ent ~ {float(g_w / g_e.clamp_min(1e-20)):.3g} (config {sp.soft.get('lambda_ent', 0.0)})")
            loss = loss + l_family
            # POPULATION pull toward 1/3/6 (default lambda_pop 5). WHY it stays: with lambda_pop = 0 the per-channel
            # inference alone collapsed into duplicated cyclic channels (F-29, D-034). At 0 the term is skipped but
            # l_pop is still logged (console `pop=`, TB loss/pop), so the free population can be watched.
            if float(sp.soft.lambda_pop):
                loss = loss + float(sp.soft.lambda_pop) * l_pop
            # COMMITMENT knob 2: per-channel decisiveness, so the population is carried by committed channels
            if float(sp.soft.get("lambda_ent", 0.0)):
                loss = loss + float(sp.soft.lambda_ent) * l_ent
            # the "must fluctuate" exemptions of the NEXT step follow this step's stationary membership
            w_dyn = (1.0 - q[:, 0]).detach()
            l_band = l_line = l_mem = l_level = l_struct = torch.zeros((), device=device)
            sp_diag, rho_lag, r_flat, struct_sh = None, None, sdiag["r"], None
        elif use_spec:
            # WHICH SHAPE TERM decides cyclic-vs-chaotic (D-027). `structure` speaks the readout's
            # own language (trend+osc vs residual, cut at 0.5) and is the default; `line` is the
            # D-024 original, kept as an ablation -- its cap sat at a linefrac of 0.75 and was
            # measured SILENT on all nine fast rungs, which is why they drifted to the boundary.
            use_struct = str(sp.shape_objective) == "structure"
            # `struct_rungs: fast` (DEFAULT) applies L_struct to the FAST rungs only and leaves the
            # cyclic rungs on L_line. Measured (seed 0): with L_struct on the cyclic rungs too, all
            # five of them collapsed onto the period-60 cycle (baseline: 286/143/61/61/61), because
            # `trend+osc` credits ANY clean peak and period 60 is the cleanest line in the field.
            # The cap on the fast side has no such pull -- "be broadband" favours no mode.
            struct_fast_only = use_struct and str(sp.struct_rungs) == "fast"
            line_w = None
            if use_struct:
                # L_line stays on the cyclic rungs only when L_struct owns the fast ones; with
                # `struct_rungs: all` it is off everywhere (the first D-027 variant)
                line_w = (is_cyc.float() * w_dyn) if struct_fast_only else torch.zeros(K, device=device)
            l_band, l_line, sp_diag = spectral_terms(
                S_win, band_w, is_cyc, float(sp.band_target), float(sp.line_target),
                float(sp.line_cap), chan_w=w_dyn, line_w=line_w)
            loss = loss + sp.lambda_band * l_band
            if use_struct:
                cyc_for_struct = torch.zeros_like(is_cyc) if struct_fast_only else is_cyc
                l_struct, struct_sh = structure_term(S_all, cyc_for_struct, is_fast,
                                                     float(sp.struct_target), float(sp.struct_cap))
                loss = loss + sp.lambda_struct * l_struct
                if struct_fast_only:
                    loss = loss + sp.lambda_line * l_line
            else:
                l_struct, struct_sh = torch.zeros((), device=device), None
                loss = loss + sp.lambda_line * l_line
            if flat_rungs:
                # STATIONARY = CONSTANT (D-025): the slow rungs are driven by flatness, measured on
                # the full series, since "constant" is a claim about all of T.
                # `flat_measure: log` (2026-10-29) asks for flatness in log(amp_ratio) units; the ratio hinge
                # faded near the cut and left every slow rung at r 0.95-0.97 (target 0.98)
                measure = str(sp.get("flat_measure", "ratio"))
                l_level, r_flat = level_term(S_all, is_slow, float(sp.flat_target), measure,
                                             float(sp.get("flat_amp_target", 0.02)))
                l_mem, rho_lag = torch.zeros((), device=device), None
                lam_lvl = float(sp.lambda_level_log) if measure == "log" else float(sp.lambda_level)
                if step == 0 and measure == "log":
                    g_w = torch.autograd.grad(l_white, enc.logits, retain_graph=True)[0].norm()
                    g_l = torch.autograd.grad(l_level, enc.logits, retain_graph=True)[0].norm()
                    print(f"[train] grad match at init: |g_white|={g_w:.2e} |g_level_log|={g_l:.2e} -> "
                          f"lambda_level_log ~ {float(g_w / g_l.clamp_min(1e-20)):.3g} (config {lam_lvl})")
                loss = loss + lam_lvl * l_level
            else:
                # `slow_objective: memory` -- the earlier reading of stationary as a slow DRIFT.
                # Kept as an ablation; the user's definition is `level` (see D-025).
                l_mem, rho_lag = memory_term(S_win, is_slow, int(sp.mem_lag), float(sp.mem_target))
                l_level, r_flat = torch.zeros((), device=device), None
                loss = loss + sp.lambda_mem * l_mem
        else:
            l_band = l_line = l_mem = l_level = l_struct = torch.zeros((), device=device)
            sp_diag, rho_lag, r_flat, struct_sh = None, None, None, None

        # --- gradient report (D-019 convention, D-060 B2d): how hard each term pulls on the masks at init -------
        # Each term's gradient norm w.r.t. the mask logits, UNWEIGHTED, next to the decorrelation term's (the
        # reference scale). On a new field the old weights may let one term dominate or vanish; comparing these
        # ratios with the accepted run's ratios gives weights that keep each term's relative pull unchanged.
        # `grad_report_only` stops here, before any update: a measurement, not training.
        if step == 0 and cfg.train.get("grad_report", False):
            terms = {"slow": l_slow, "white": l_white, "var": l_var, "energy": l_energy,
                     "size": l_size, "recon": l_recon, "cover": l_cover}
            rep = {}
            for nm, term in terms.items():
                rep[nm] = _grad_norm(term, enc)
            lam = {"slow": cfg.train.lambda_slow, "white": cfg.train.lambda_white, "var": cfg.train.lambda_var,
                   "energy": cfg.train.lambda_energy, "size": cfg.train.lambda_size, "recon": cfg.train.lambda_recon,
                   "cover": cfg.train.get("lambda_cover", 0.0)}
            print("[grad_report] term | |g| unweighted | lambda | lambda*|g| / |g_white|")
            for nm in terms:
                print(f"[grad_report] {nm:6s} | {rep[nm]:.3e} | {float(lam[nm]):g} | "
                      f"{float(lam[nm]) * rep[nm] / max(rep['white'], 1e-30):.3f}")
            print(f"[grad_report] e/e_ref at init [{float((e_ch / e_ref).min()):.3f}, {float((e_ch / e_ref).max()):.3f}]"
                  f" | mask cells [{float(cnt.min()):.0f}, {float(cnt.max()):.0f}]")
            with open("grad_report.json", "w") as f:
                json.dump(dict(grad=rep, lam={k: float(v) for k, v in lam.items()},
                               e_over_eref=(e_ch / e_ref).tolist(), cells=cnt.tolist()), f, indent=2)
            if cfg.train.get("grad_report_only", False):
                print(f"[grad_report] measurement only: stopped before the first update. run dir: {os.getcwd()}")
                return

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(enc.parameters(), float(cfg.train.grad_clip))
        opt.step()

        if stop_change is not None and (step + 1) % stop_every == 0:
            with torch.no_grad():
                hard = enc.masks().round()                                         # [K,V,H,W] each cell's 0/1 (or -1/0/+1)
                if prev_hard is not None:
                    flip = (hard != prev_hard).sum(dim=(1, 2, 3)) / (hard != 0).sum(dim=(1, 2, 3)).clamp_min(1)
                    writer.add_scalar("stable/max_flip", flip.max().item(), step)
                    n_stable = n_stable + 1 if flip.max().item() <= float(stop_change) else 0
                    if (step + 1) % (stop_every * 20) == 0 or n_stable >= stop_patience:
                        print(f"[stable] step {step + 1}: largest share of an eye's cells flipped in the last "
                              f"{stop_every} steps = {flip.max().item():.4f} (median {flip.median().item():.4f}), "
                              f"stable checks in a row {n_stable}/{stop_patience}")
                    stopped = n_stable >= stop_patience
                prev_hard = hard
        is_last = step == steps - 1 or stopped

        if snap_every and (step % snap_every == 0 or is_last):
            # float16 keeps the record small (~0.25 MB per snapshot at K=16) and is ample for a
            # 0/1-style mask that the probe thresholds at 0.5 anyway
            snaps.append(enc.masks().detach().cpu().numpy().astype(np.float16))
            snap_steps.append(step + 1)                    # optimizer steps taken so far
            if soft:
                q_snaps.append(q.detach().cpu().numpy())   # the family each channel was inferred to be

        if step % int(cfg.train.log_every) == 0 or is_last:
            with torch.no_grad():
                var = torch.diagonal(cov)                  # per-channel RAW variance [K]
                slow_ch = (gap ** 2).mean(dim=0)           # per-channel slowness (whitened if hard)
            writer.add_scalar("loss/total", loss.item(), step)
            writer.add_scalar("loss/slow", l_slow.item(), step)
            writer.add_scalar("loss/white", l_white.item(), step)
            writer.add_scalar("loss/var_hinge", l_var.item(), step)
            writer.add_scalar("loss/energy", l_energy.item(), step)
            writer.add_scalar("loss/size", l_size.item(), step)
            writer.add_scalar("mask/count_min", cnt.min().item(), step)
            writer.add_scalar("mask/count_max", cnt.max().item(), step)
            writer.add_scalar("loss/recon", l_recon.item(), step)
            writer.add_scalar("loss/cover", l_cover.item(), step)
            writer.add_scalar("loss/band", l_band.item(), step)
            writer.add_scalar("loss/line", l_line.item(), step)
            writer.add_scalar("loss/mem", l_mem.item(), step)
            writer.add_scalar("loss/level", l_level.item(), step)
            writer.add_scalar("loss/struct", l_struct.item(), step)
            if struct_sh is not None:
                # the readout's own cyclic/chaotic vote, live: cyclic rungs should climb toward 1,
                # fast rungs fall toward 0, and neither should linger at the 0.5 boundary (D-027)
                writer.add_scalar("struct/cyclic_min", struct_sh[is_cyc].min().item(), step)
                writer.add_scalar("struct/fast_max", struct_sh[is_fast].max().item(), step)
            if r_flat is not None:
                writer.add_scalar("band/flat_ratio_max", r_flat.max().item(), step)
            if soft:
                qm = q.detach().mean(dim=0)
                ent = -(q.detach() * q.detach().clamp_min(1e-8).log()).sum(dim=1).mean()
                writer.add_scalar("q/mean_stat", qm[0].item(), step)
                writer.add_scalar("q/mean_cyc", qm[1].item(), step)
                writer.add_scalar("q/mean_chao", qm[2].item(), step)
                if use_pred:                                   # D-035: the 4th family + the two scores behind the vote
                    writer.add_scalar("q/mean_noise", qm[3].item(), step)
                    writer.add_scalar("pred/p_long_mean", sdiag["p_long"].mean().item(), step)
                    writer.add_scalar("pred/g_mean", sdiag["g"].mean().item(), step)
                writer.add_scalar("q/entropy", ent.item(), step)
                writer.add_scalar("loss/family", l_family.item(), step)
                writer.add_scalar("loss/pop", l_pop.item(), step)
                hard = q.detach().argmax(dim=1)
                nf = q.shape[1]                                # 3 families (spectral) or 4 (predictability)
                extra = (f" p_long {sdiag['p_long'].min():.2f}..{sdiag['p_long'].max():.2f}"
                         f" g {sdiag['g'].min():+.2f}..{sdiag['g'].max():+.2f}" if use_pred else "")
                print(f"  step {step:5d} | soft q: mean {'/'.join(f'{qm[j]:.2f}' for j in range(nf))} "
                      f"argmax {'/'.join(str(int((hard == j).sum())) for j in range(nf))} "
                      f"H={ent:.2f} family={l_family.item():.4f} pop={l_pop.item():.4f} "
                      f"r_max={r_flat.max():.2f} tau={tau_now:.2f}{extra}")
            if rho_lag is not None:
                writer.add_scalar("band/rho_lag_max", rho_lag.max().item(), step)
            if sp_diag is not None:
                bf, lf = sp_diag["bandfrac"], sp_diag["linefrac"]
                writer.add_scalar("band/frac_min", bf.min().item(), step)
                writer.add_scalar("band/frac_mean", bf.mean().item(), step)
                writer.add_scalar("band/line_min", lf.min().item(), step)
                writer.add_scalar("band/line_max", lf.max().item(), step)
            writer.add_scalar("energy/density_min", (e_ch / e_ref).min().item(), step)
            writer.add_scalar("energy/density_max", (e_ch / e_ref).max().item(), step)
            writer.add_scalar("mask/count_mean", enc.soft_count().mean().item(), step)
            writer.add_scalar("var/mean", var.mean().item(), step)
            writer.add_scalar("var/min", var.min().item(), step)
            writer.add_scalar("var/max", var.max().item(), step)
            writer.add_scalar("slow_per_ch/min", slow_ch.min().item(), step)
            writer.add_scalar("slow_per_ch/max", slow_ch.max().item(), step)
            writer.add_scalar("temp", enc.temp, step)
            writer.add_scalar("cond", cond, step)
            writer.add_scalar("grad_norm", float(gnorm), step)
            print(f"  step {step:5d} | L={loss.item():.4f} slow={l_slow.item():.5f} "
                  f"offcorr2={l_white.item():.4f} energy={l_energy.item():.4f} "
                  f"recon={l_recon.item():.4f} size={l_size.item():.3f} cover={l_cover.item():.4f} "
                  f"band={l_band.item():.4f} line={l_line.item():.4f} "
                  f"mem={l_mem.item():.4f} level={l_level.item():.4f} "
                  f"struct={l_struct.item():.4f} | "
                  f"e/e_ref[{(e_ch/e_ref).min():.2f},{(e_ch/e_ref).max():.2f}] "
                  f"|g|={float(gnorm):.1e} temp={enc.temp:.2f}")
        if stopped:
            print(f"[stable] masks stable -> stopping at step {step + 1} of at most {steps}")
            break

    # --- final artifacts (ephemeral; promotion to results/ needs user OK) --------------------
    with torch.no_grad():
        S = enc(field).cpu().numpy()                       # [T,K] full scalar series
        masks = enc.masks().cpu().numpy()                  # [K,V,H,W]
        soft_out = {}
        if soft:
            # final inferred families on the TRAINING slice (what the loss saw); `roles` becomes the argmax name,
            # so every probe that reads `roles` (evaluate, plots_observer, ssh_to_sst, ...) keeps working
            S_fit = enc(field_fit)
            if use_pred:                                       # same scores + vote as the loss (D-035)
                q_stat, pen_flat = flat_vote(S_fit, sp, tau_now)
                _, _, _, q_t, fin = pred_family_terms(S_fit, q_stat, pen_flat, sp, pop, rff, tau_now)
                q_fin = q_t.cpu().numpy()
                pred_out = dict(p_long=fin["p_long"].cpu().numpy(), g=fin["g"].cpu().numpy())
            else:
                q_fin = soft_q(S_fit, sp, tau_now).cpu().numpy()   # final (annealed) temperature, configured measure
                pred_out = {}
            roles = [fam_names[j] for j in q_fin.argmax(axis=1)]
            soft_out = dict(q=q_fin, **pred_out, **(dict(q_snap=np.stack(q_snaps)) if q_snaps else {}))
            print(f"[train] final soft families (argmax q): {roles}")
    np.savez("artifacts.npz", S=S, masks=masks, masks_init=masks_init, families=np.array(fams),
             truth_amp=truth_amp, truth_phi=truth_phi, truth_scale=truth_scale,
             temp_final=np.float32(enc.temp),
             roles=np.array(roles),       # per-channel assigned role, for the probe to check against
             t_fit=np.int64(t_fit),       # end of the training slice, for out-of-sample probes
             **(dict(masks_snap=np.stack(snaps), snap_steps=np.array(snap_steps)) if snaps else {}),
             **soft_out)
    metrics = dict(final_band=float(l_band.item()), final_line=float(l_line.item()),
                   final_mem=float(l_mem.item()), final_level=float(l_level.item()),
                   final_struct=float(l_struct.item()),
                   final_loss=float(loss.item()), final_slow=float(l_slow.item()),
                   final_energy=float(l_energy.item()), final_recon=float(l_recon.item()),
                   final_size=float(l_size.item()),
                   mask_count_min=float(cnt.min().item()), mask_count_max=float(cnt.max().item()),
                   final_white=float(l_white.item()), var_mean=float(var.mean().item()),
                   var_min=float(var.min().item()), var_max=float(var.max().item()),
                   slow_ch_min=float(slow_ch.min().item()), slow_ch_max=float(slow_ch.max().item()))
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    writer.close()
    print(f"[train] done. run dir: {os.getcwd()}")
    print(f"[train] metrics: {metrics}")


if __name__ == "__main__":
    main()
