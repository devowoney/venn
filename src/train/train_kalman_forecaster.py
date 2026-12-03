"""Train the potential-well Kalman forecaster (D-058) by the exact Gaussian log score of z(t+a), a = 1..64.

Input / units: as the distribution forecaster (D-057, `dist_data`): twin_seed{s}'s live channels, families, footprints;
canonical z on [0, t_tr).
Output (Hydra run dir .tmps/runs_kf/<stamp>/): model.pt (best held-out checkpoint), copula.npz (per-lead correlation of
the held-out normal scores, shrunk), metrics.json, tb/.
Run:  python -m src.train.train_kalman_forecaster kf.obs_seed=0                 # physics read per launch
      python -m src.train.train_kalman_forecaster kf.physics=static            # control: constant physics per channel
      python -m src.train.train_kalman_forecaster kf.friction=gauss            # D-059: friction gamma exp(lambda (y-m)^2)
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

import hydra                                              # noqa: E402
from omegaconf import DictConfig, OmegaConf               # noqa: E402
from torch.utils.tensorboard import SummaryWriter         # noqa: E402

from src.models.dist_forecaster import FAMILIES           # noqa: E402
from src.models.kalman_forecaster import NAMES, KalmanForecaster   # noqa: E402
from src.train.train_dist_forecaster import dist_data     # noqa: E402


def gauss_logpdf(y, mean, var):
    return -0.5 * ((y - mean) ** 2 / var + torch.log(var) + math.log(2 * math.pi))


def build(K, fam, masks, c) -> KalmanForecaster:
    return KalmanForecaster(K, fam, masks, leads=int(c["leads"]), window=int(c["window"]), physics=str(c["physics"]),
                            d=int(c["d"]), layers=int(c["layers"]), query_layers=int(c["query_layers"]),
                            heads=int(c["heads"]), dropout=float(c["dropout"]),
                            friction=str(c.get("friction", "linear")), lambda_max=float(c.get("lambda_max", 0.5)))


@torch.no_grad()
def held_out(model: KalmanForecaster, z: torch.Tensor, lo: int, hi: int, chunk: int = 256):
    """Per lead: normal scores, log densities and mean errors [A, n, K] of the targets in [lo, hi) (launch = target - a)."""
    model.eval()
    A = model.A
    raw = model.physics(z[None, :hi])[0]
    launches = torch.arange(lo - A, hi - 1, device=z.device)      # every launch with at least one target in [lo, hi)
    mean, var = map(torch.cat, zip(*(model.forecast(z, raw, launches[i:i + chunk])
                                     for i in range(0, len(launches), chunk))))
    out = {k: [] for k in ("eta", "logf", "err")}
    for a in range(1, A + 1):
        t = torch.arange(lo - a, hi - a, device=z.device)
        j = t - launches[0]
        y, m, v = z[t + a], mean[j, a - 1], var[j, a - 1]
        out["eta"].append((y - m) / v.sqrt())
        out["logf"].append(gauss_logpdf(y, m, v))
        out["err"].append(m - y)
    return {k: torch.stack(v) for k, v in out.items()}


@hydra.main(version_base=None, config_path="../../config", config_name="kalman_forecaster")
def main(cfg: DictConfig) -> None:
    c = cfg.kf
    torch.manual_seed(cfg.seed)
    device = cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu"
    d = dist_data(str(c.hf_dir), int(c.obs_seed), int(c.t_tr), device)
    z, fam = d["z"], d["fam"]
    t_fit, t_tr, A, W = int(c.t_fit), int(c.t_tr), int(c.leads), int(c.window)
    K = z.shape[1]
    model = build(K, fam, d["masks"], c).to(device)
    famidx = torch.as_tensor([FAMILIES.index(f) for f in fam], device=device)
    print(f"[kf] {K} live channels (" + " / ".join(f"{f} {fam.count(f)}" for f in FAMILIES) + f"), physics "
          f"{c.physics}, friction {c.friction}, window {W}, {sum(p.numel() for p in model.parameters()):,} params", flush=True)
    groups = [dict(params=[model.base], lr=float(c.lr_static) if c.physics == "static" else float(c.lr))]
    if c.physics == "reader":
        groups.append(dict(params=[p for n, p in model.named_parameters() if n != "base"], lr=float(c.lr)))
    opt = torch.optim.AdamW(groups, weight_decay=float(c.weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(c.steps))
    tb = SummaryWriter("tb")
    g = torch.Generator().manual_seed(cfg.seed + 1000)
    L = t_fit - int(c.max_start)
    best, best_state, hist = float("inf"), None, []
    for step in range(1, int(c.steps) + 1):
        model.train()
        s0 = torch.randint(0, int(c.max_start), (int(c.batch),), generator=g).tolist()
        zb = torch.stack([z[s:s + L] for s in s0])
        raw = model.physics(zb)                                    # [B,L,K,5]
        nll, cnt = 0.0, 0.0
        for b, s in enumerate(s0):
            t = torch.randint(W - 1, L - 1, (int(c.launches),), generator=g).to(device)   # launches in the sequence
            mean, var = model.forecast(zb[b], raw[b], t)            # [n,A,K]
            tgt_t = t[:, None] + torch.arange(1, A + 1, device=device)[None]              # [n,A] sequence index
            m = (s + tgt_t < t_fit) & (tgt_t < L)                  # targets inside the fitting range
            y = zb[b][tgt_t.clamp(max=L - 1)]                      # [n,A,K]
            lp = gauss_logpdf(y, mean, var) * m[..., None]
            nll, cnt = nll - lp.sum(), cnt + m.sum() * K
        loss = nll / cnt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(c.grad_clip)))
        opt.step()
        sched.step()
        if step % 50 == 0:
            tb.add_scalar("nll/train", loss.item(), step)
            tb.add_scalar("grad_norm", gn, step)
        if step % int(c.eval_every) == 0 or step == int(c.steps):
            ho = held_out(model, z, t_fit, t_tr)
            h = float(-ho["logf"].mean())
            per = {f: float(-ho["logf"][..., famidx == i].mean()) for i, f in enumerate(FAMILIES) if (famidx == i).any()}
            rm = (ho["err"] ** 2).mean((1, 2)).sqrt()
            tb.add_scalar("nll/held_out", h, step)
            for f, v in per.items():
                tb.add_scalar(f"nll_held_out/{f}", v, step)
            hist.append(dict(step=step, train=loss.item(), held_out=h, grad_norm=gn, rmse1=float(rm[0]),
                             rmse32=float(rm[31]), **per))
            mark = ""
            if h < best:
                best, best_state, mark = h, copy.deepcopy(model.state_dict()), " *"
            print(f"[kf] step {step:5d}  train nll {loss.item():.4f}  held-out nll {h:.4f}  ("
                  + ", ".join(f"{f} {v:.3f}" for f, v in per.items()) + f")  |g| {gn:.2g}  RMSE l1/l32 "
                  f"{float(rm[0]):.3f}/{float(rm[31]):.3f}{mark}", flush=True)
    model.load_state_dict(best_state)
    eta = held_out(model, z, t_fit, t_tr)["eta"]
    s = float(c.copula_shrink)
    R = np.stack([(1 - s) * np.corrcoef(e.cpu().numpy().T) + s * np.eye(K) for e in eta])
    np.savez("copula.npz", R=R, chol=np.linalg.cholesky(R), shrink=s, n=eta.shape[1])
    torch.save(dict(state=best_state, masks=d["masks"].cpu(), fam=fam, channels=d["channels"], mu=d["mu"], sd=d["sd"],
                    encoder_run=d["enc"], twin=d["twin"], cfg=OmegaConf.to_container(c, resolve=True),
                    phys_names=list(NAMES) + (["lam"] if model.friction == "gauss" else [])), "model.pt")
    json.dump(dict(best_held_out_nll=best, history=hist), open("metrics.json", "w"), indent=2)
    print(f"[kf] done, best held-out nll {best:.4f}. run dir: {os.getcwd()}")


if __name__ == "__main__":
    main()
