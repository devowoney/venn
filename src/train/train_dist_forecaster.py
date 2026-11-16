"""Train the distribution forecaster (D-057): sinh-arcsinh p(z(t+a)) per channel and lead, by log score.

Input : module 2's twin_seed{s} (which live channels, their observer families, the observer run it read); the observer's
        S and footprints from that run's artifacts.npz. z = live channels of S standardized on [0, t_tr) (canonical
        units of every module-3 prior, so latent log scores compare directly).
Output (Hydra run dir .tmps/runs_df/<stamp>/): model.pt (best held-out checkpoint + what rebuilds it), copula.npz
        (per-lead correlation of the held-out normal scores, shrunk), metrics.json, tb/.
Run:  python -m src.train.train_dist_forecaster df.obs_seed=0
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

import hydra                                              # noqa: E402
from omegaconf import DictConfig, OmegaConf               # noqa: E402
from torch.utils.tensorboard import SummaryWriter         # noqa: E402

from src.models.dist_forecaster import FAMILIES, DistForecaster, sas_quantile, sas_score   # noqa: E402
from src.train.train_history_forecaster import lead_mask  # noqa: E402


def dist_data(hf_dir: str, obs_seed: int, t_tr: int, device: str) -> dict:
    """Live channels, families, footprints and canonical z [T, k] of one observer seed (no field needed)."""
    twin = os.path.join(hf_dir, f"twin_seed{obs_seed}")
    enc = torch.load(os.path.join(twin, "model.pt"), map_location="cpu", weights_only=False)["encoder_run"]
    norm = np.load(os.path.join(twin, "norm.npz"))
    channels, fam = norm["channels"], [str(f) for f in norm["fam"]]
    art = np.load(os.path.join(enc, "artifacts.npz"), allow_pickle=True)
    S = art["S"][:, channels].astype(np.float64)
    mu, sd = S[:t_tr].mean(0), S[:t_tr].std(0) + 1e-8
    return dict(enc=enc, twin=twin, channels=channels, fam=fam, mu=mu, sd=sd,
                z=torch.tensor((S - mu) / sd, dtype=torch.float32, device=device),
                masks=torch.tensor(art["masks"][channels], dtype=torch.float32, device=device))


def targets(z: torch.Tensor, A: int) -> torch.Tensor:
    """[B,T,A,K]: z(t+a) at (t, a), padded past the end (those pairs are masked)."""
    T = z.shape[1]
    pad = torch.cat([z, z[:, -1:].expand(-1, A, -1)], dim=1)
    return torch.stack([pad[:, a:a + T] for a in range(1, A + 1)], dim=2)


@torch.no_grad()
def held_out_scores(model: DistForecaster, z: torch.Tensor, lo: int, hi: int):
    """Normal scores eta, log densities, median errors [A, n, K] and the parameters (w, delta) of the targets in [lo, hi)
    per lead (launch t = target - a)."""
    model.eval()
    A = model.A
    mu, w, eps, delta = model(z[None, :hi])
    tgt = targets(z[None, :hi], A)
    eta, logf = sas_score(tgt, mu, w, eps, delta)                  # [1,hi,A,K]
    err = sas_quantile(torch.zeros_like(mu), mu, w, eps, delta) - tgt
    out = {k: [] for k in ("eta", "logf", "err", "w", "delta")}
    for a in range(1, A + 1):
        t = torch.arange(lo - a, hi - a, device=z.device)
        for k, v in zip(out, (eta, logf, err, w, delta)):
            out[k].append(v[0, t, a - 1])
    return {k: torch.stack(v) for k, v in out.items()}             # each [A,n,K]


@hydra.main(version_base=None, config_path="../../config", config_name="dist_forecaster")
def main(cfg: DictConfig) -> None:
    df = cfg.df
    torch.manual_seed(cfg.seed)
    device = cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu"
    d = dist_data(str(df.hf_dir), int(df.obs_seed), int(df.t_tr), device)
    z, fam = d["z"], d["fam"]
    t_fit, t_tr, A = int(df.t_fit), int(df.t_tr), int(df.leads)
    K = z.shape[1]
    model = DistForecaster(K, fam, d["masks"], leads=A, d=int(df.d), layers=int(df.layers),
                           query_layers=int(df.query_layers), heads=int(df.heads), dropout=float(df.dropout)).to(device)
    if not bool(df.get("shapes", True)):
        # diagnostic: every family Gaussian (eps = 0, delta = 1), to separate the shape parameters from mu / w
        model.eps_free.zero_()
        model.delta_free.zero_()
    beta = float(df.get("beta_nll", 0.0))
    famidx = torch.as_tensor([FAMILIES.index(f) for f in fam], device=device)
    print(f"[df] observer {d['enc']}: {K} live channels ("
          + " / ".join(f"{f} {fam.count(f)}" for f in FAMILIES) + f"), {sum(p.numel() for p in model.parameters()):,} "
          f"params; fit targets < {t_fit}, held-out [{t_fit}, {t_tr}), validation [{t_tr}, {len(z)})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(df.lr), weight_decay=float(df.weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(df.steps))
    tb = SummaryWriter("tb")
    g = torch.Generator().manual_seed(cfg.seed + 1000)
    L = t_fit - int(df.max_start)                                  # every sequence has the same length -> one batch
    best, best_state, hist = float("inf"), None, []
    for step in range(1, int(df.steps) + 1):
        model.train()
        s0 = torch.randint(0, int(df.max_start), (int(df.batch),), generator=g).tolist()
        zb = torch.stack([z[s:s + L] for s in s0])                 # [B,L,K]
        mu, w, eps, delta = model(zb)
        _, logf = sas_score(targets(zb, A), mu, w, eps, delta)     # [B,L,A,K]
        # (position, lead) pairs with enough sight whose target stays inside the fitting range
        m = torch.stack([lead_mask(s, L, t_fit, A, int(df.min_sight), device) for s in s0])[..., None].float()
        nll = -(logf * m).sum() / (m.sum() * K)
        # beta-NLL (Seitzer et al. 2022): weight each term by w^(2 beta), held fixed in the gradient, so a sharp
        # forecast does not dominate the update by its 1/w^2 gradient. beta = 0 is the plain log score
        loss = nll if beta == 0 else -(logf * w.detach() ** (2 * beta) * m).sum() / (m.sum() * K)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(df.grad_clip)))
        opt.step()
        sched.step()
        if step % 50 == 0:
            tb.add_scalar("nll/train", nll.item(), step)
            tb.add_scalar("grad_norm", gn, step)
        if step % int(df.eval_every) == 0 or step == int(df.steps):
            ho = held_out_scores(model, z, t_fit, t_tr)
            logf_h = ho["logf"]
            h = float(-logf_h.mean())
            rm = (ho["err"] ** 2).mean((1, 2)).sqrt()                  # [A] RMSE of the median by lead
            wm = ho["w"].median(1).values.median(1).values             # [A] typical width
            chaos = famidx == 2
            dl = float(ho["delta"][..., chaos].median()) if chaos.any() else 1.0
            per = {f: float(-logf_h[..., famidx == i].mean()) for i, f in enumerate(FAMILIES) if (famidx == i).any()}
            tb.add_scalar("nll/held_out", h, step)
            for f, v in per.items():
                tb.add_scalar(f"nll_held_out/{f}", v, step)
            hist.append(dict(step=step, train=nll.item(), held_out=h, grad_norm=gn, rmse1=float(rm[0]),
                             rmse32=float(rm[31]), w1=float(wm[0]), w32=float(wm[31]), delta_chaotic=dl, **per))
            mark = ""
            if h < best:
                best, best_state, mark = h, copy.deepcopy(model.state_dict()), " *"
            print(f"[df] step {step:5d}  train nll {nll.item():.4f}  held-out nll {h:.4f}  ("
                  + ", ".join(f"{f} {v:.3f}" for f, v in per.items()) + f")  |g| {gn:.2g}  RMSE l1/l32 "
                  f"{float(rm[0]):.3f}/{float(rm[31]):.3f}  w l1/l32 {float(wm[0]):.3f}/{float(wm[31]):.3f}  "
                  f"δ chaotic {dl:.2f}{mark}", flush=True)
    model.load_state_dict(best_state)
    # --- fixed Gaussian copula per lead (D-057): correlation of the held-out normal scores, shrunk ---------------------
    eta = held_out_scores(model, z, t_fit, t_tr)["eta"]
    s = float(df.copula_shrink)
    R = np.stack([(1 - s) * np.corrcoef(e.cpu().numpy().T) + s * np.eye(K) for e in eta])        # [A,K,K]
    np.savez("copula.npz", R=R, chol=np.linalg.cholesky(R), shrink=s, n=eta.shape[1])
    torch.save(dict(state=best_state, masks=d["masks"].cpu(), fam=fam, channels=d["channels"], mu=d["mu"], sd=d["sd"],
                    encoder_run=d["enc"], twin=d["twin"], cfg=OmegaConf.to_container(df, resolve=True)), "model.pt")
    json.dump(dict(best_held_out_nll=best, history=hist), open("metrics.json", "w"), indent=2)
    print(f"[df] done, best held-out nll {best:.4f}. run dir: {os.getcwd()}")


if __name__ == "__main__":
    main()
