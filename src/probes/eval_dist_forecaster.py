"""Readout of the distribution forecaster (D-057) on the VALIDATION launches (targets in [t_tr, T)).

  point      RMSE of the median by lead, per family, against module 1's twin (deterministic attention) and persistence
  marginal   mean log score of the true z(t+a) per family and lead; PIT histograms (flat = calibrated)
  joint      latent log score log p(z_true) = sum_i log f_i + log N(eta; 0, R_a) - log N(eta; 0, I) -- the quantity
             eval_kd reports for the module-3 priors (fixed Gaussian / network / exaggerated) at leads 1 and 32
  shapes     densities on launches per family, the learned skew / tail weight by lead, bands over time, cyclic skew
             against the cycle
Run:  python -m src.probes.eval_dist_forecaster --run .tmps/runs_df/df_seed0 --seed 0 --out .tmps/eval_df/seed0
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)

import matplotlib                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402

from src.models.dist_forecaster import FAMILIES, DistForecaster, sas_quantile, sas_score   # noqa: E402
from src.probes.eval_history_forecaster import load_run   # noqa: E402
from src.train.train_dist_forecaster import dist_data, targets   # noqa: E402
from src.train.train_kalman_forecaster import build as build_kalman   # noqa: E402

FAM_COL = dict(stationary="#2a78d6", cyclic="#eb6834", chaotic="#1baf7a", noise="#eda100")
DF_COL, TWIN_COL, PERS_COL, INK, MUTED = "#2a78d6", "#eb6834", "#8c8b86", "#1a1a19", "#8c8b86"
CMP_COL = "#e87ba4"
PRIOR_COL = dict(gauss="#eb6834", net="#1baf7a", dramatic="#e87ba4")
EVAL_KD = "/home/sysadmin/jlee/venn/.claude/worktrees/memory-interpreter/.tmps/eval_kd"


def lag_measures(med, z, t_tr, a=8, shifts=range(-4, 25)):
    """Per channel at lead a (F-58 addendum): how many steps the median is LATE (the shift s at which the forecast of
    z(t+a) best correlates with the truth z(t+a-s)) and its amplitude against the truth's (std ratio)."""
    t = np.arange(t_tr - a, len(z) - a - 4)                # validation launches; every shifted truth stays in range
    late, amp = [], []
    for ch in range(z.shape[1]):
        f = med[t, a - 1, ch]
        cs = [np.corrcoef(f, z[t + a - s, ch])[0, 1] for s in shifts]
        late.append(list(shifts)[int(np.nanargmax(cs))])
        amp.append(f.std() / z[t + a, ch].std())
    return np.array(late), np.array(amp)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--kind", default="sas", choices=("sas", "kalman"),
                    help="sas = distribution forecaster (D-057) | kalman = potential-well Kalman forecaster (D-058)")
    ap.add_argument("--compare", default=None, help="metrics.json of another eval: its curves are drawn for reference")
    ap.add_argument("--compare_label", default="distribution forecaster (D-057)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    ck = torch.load(os.path.join(args.run, "model.pt"), map_location=dev, weights_only=False)
    c = ck["cfg"]
    d = dist_data(c["hf_dir"], args.seed, int(c["t_tr"]), dev)
    z, fam = d["z"], d["fam"]
    T, K, A, t_tr = len(z), z.shape[1], int(c["leads"]), int(c["t_tr"])
    cop = np.load(os.path.join(args.run, "copula.npz"))
    famarr = np.array(fam)

    # --- one causal pass over the whole record = the forecast a streaming emulator makes at every t ---------------------
    kal = None
    if args.kind == "sas":
        model = DistForecaster(K, fam, d["masks"], leads=A, d=c["d"], layers=c["layers"],
                               query_layers=c["query_layers"], heads=c["heads"], dropout=c["dropout"]).to(dev)
        model.load_state_dict(ck["state"])
        model.eval()
        mu, w, eps, delta = model(z[None])
    else:
        # the Kalman forecast is Gaussian: sinh-arcsinh with eps = 0, delta = 1 and w = its std
        model = build_kalman(K, fam, d["masks"], c).to(dev)
        model.load_state_dict(ck["state"])
        model.eval()
        raw = model.physics(z[None])[0]
        W = model.W
        launches = torch.arange(W - 1, T - 1, device=dev)
        outs = [model.forecast(z, raw, launches[i:i + 256], keep_state=True) for i in range(0, len(launches), 256)]
        mean, var, state, Pst = (torch.cat(o) for o in zip(*outs))
        mu = z[:, None, :].expand(T, A, K).clone()[None]               # launches before the first window: persistence
        w = torch.ones_like(mu)
        mu[0, launches], w[0, launches] = mean, var.sqrt()
        eps, delta = torch.zeros_like(mu), torch.ones_like(mu)
        phys = {k: v.cpu().numpy() for k, v in model.named(raw).items()}        # each [T,K]
        kal = dict(launches=launches.cpu().numpy(), state=state.cpu().numpy(), Pmm=Pst[:, :, 2, 2].cpu().numpy(),
                   phys=phys)
    tgt = targets(z[None], A)
    eta, logf = sas_score(tgt, mu, w, eps, delta)
    med = sas_quantile(torch.zeros_like(mu), mu, w, eps, delta)          # median: eta = 0
    # module 1's twin in canonical units (it reads its own normalization)
    tw, nm, art, _ = load_run(d["twin"], dev)
    S = torch.tensor(art["S"][:, nm["channels"]], dtype=torch.float32, device=dev)
    mu_t, sd_t = torch.tensor(nm["mu"], device=dev).float(), torch.tensor(nm["sd"], device=dev).float()
    zt = tw(((S - mu_t) / sd_t)[None])                                  # [1,T,A,K] twin units
    twin = (zt * sd_t + mu_t - torch.tensor(d["mu"], device=dev).float()) / torch.tensor(d["sd"], device=dev).float()

    # gather the validation launches per lead: target t + a in [t_tr, T)
    def at(x, a):
        t = torch.arange(t_tr - a, T - a, device=dev)
        return x[0, t, a - 1]                                            # [n,K]

    res = dict(seed=args.seed, leads=list(range(1, A + 1)), families={f: int((famarr == f).sum()) for f in FAMILIES})
    rmse = {k: np.zeros((A, len(FAMILIES) + 1)) for k in ("df", "twin", "persist")}
    lscore = np.zeros((A, len(FAMILIES) + 1))
    joint = np.zeros(A)
    pit = {}
    for a in range(1, A + 1):
        y = at(tgt, a)
        z0 = z[torch.arange(t_tr - a, T - a, device=dev)]
        errs = dict(df=at(med, a) - y, twin=at(twin, a) - y, persist=z0 - y)
        lf, et = at(logf, a), at(eta, a)
        for j, f in enumerate(list(FAMILIES) + ["all"]):
            sel = torch.as_tensor(famarr == f if f != "all" else np.ones(K, bool), device=dev)
            for k, e in errs.items():
                rmse[k][a - 1, j] = float((e[:, sel] ** 2).mean().sqrt())
            lscore[a - 1, j] = float(lf[:, sel].mean())
        # joint latent log score with the fixed copula of this lead (as eval_kd's latent_logpdf)
        Lr = torch.tensor(cop["chol"][a - 1], dtype=torch.float32, device=dev)
        yv = torch.linalg.solve_triangular(Lr, et.T, upper=False).T
        log_cop = -0.5 * (yv ** 2).sum(1) - torch.log(torch.diagonal(Lr)).sum() + 0.5 * (et ** 2).sum(1)
        joint[a - 1] = float((lf.sum(1) + log_cop).mean())
        if a in (1, 8, 32, 64):
            pit[a] = 0.5 * (1 + torch.erf(et / 2 ** 0.5)).cpu().numpy()
    res.update(rmse={k: v.tolist() for k, v in rmse.items()}, log_score=lscore.tolist(), joint_log_score=joint.tolist(),
               columns=list(FAMILIES) + ["all"])
    kd = os.path.join(EVAL_KD, f"seed{args.seed}", "metrics.json")
    priors = {}
    if os.path.exists(kd):
        m = json.load(open(kd))
        priors = {a: {p: m[f"lead{a}_{p}"]["latent_log_score"] for p in ("gauss", "net", "dramatic")
                      if f"lead{a}_{p}" in m} for a in (1, 32)}
        res["module3_priors_latent_log_score"] = priors
    late, amp = lag_measures(med[0].cpu().numpy(), z.cpu().numpy(), t_tr)
    res["lead8_late_steps"], res["lead8_amplitude_ratio"] = late.tolist(), amp.tolist()
    json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

    lines = [f"seed {args.seed}, validation targets [{t_tr}, {T}), canonical z units"]
    for a in (1, 8, 32, 64):
        r = lambda k: rmse[k][a - 1, -1]
        lines.append(f"lead {a:2d}: RMSE median {r('df'):.3f} | twin {r('twin'):.3f} | persistence {r('persist'):.3f}"
                     f" | marginal log score {lscore[a - 1, -1]:+.3f}/channel | joint latent log score {joint[a - 1]:.1f}"
                     + (" | priors " + ", ".join(f"{p} {v:.1f}" for p, v in priors[a].items()) if a in priors else ""))
        lines.append("         per family RMSE df/twin: " + ", ".join(
            f"{f} {rmse['df'][a - 1, j]:.3f}/{rmse['twin'][a - 1, j]:.3f}" for j, f in enumerate(FAMILIES)))
    lines.append("lead  8 median vs truth, per family: late by (steps, median over channels) / amplitude ratio: " + ", ".join(
        f"{f} {np.median(late[famarr == f]):.0f} / {np.median(amp[famarr == f]):.2f}" for f in FAMILIES))
    eps_c = eps[0, t_tr - 64:T - 64].cpu().numpy()
    dl_c = delta[0, t_tr - 64:T - 64].cpu().numpy()
    for a in ((1, 32) if kal is None else ()):
        lines.append(f"lead {a:2d} shape: cyclic |eps| median {np.median(np.abs(eps_c[:, a - 1, famarr == 'cyclic'])):.2f}, "
                     f"chaotic eps median {np.median(eps_c[:, a - 1, famarr == 'chaotic']):+.2f}, chaotic delta median "
                     f"{np.median(dl_c[:, a - 1, famarr == 'chaotic']):.2f} (10-90 % "
                     f"{np.percentile(dl_c[:, a - 1, famarr == 'chaotic'], 10):.2f}-"
                     f"{np.percentile(dl_c[:, a - 1, famarr == 'chaotic'], 90):.2f})")
    print("\n".join(lines))
    open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines) + "\n")

    P = dict(mu=mu[0].cpu().numpy(), w=w[0].cpu().numpy(), eps=eps[0].cpu().numpy(), delta=delta[0].cpu().numpy(),
             twin=twin[0].cpu().numpy())
    label = "distribution forecaster, median" if kal is None else "Kalman forecaster, mean"
    cmp = None
    if args.compare:
        m = json.load(open(args.compare))
        cmp = dict(label=args.compare_label, rmse=np.array(m["rmse"]["df"]), joint=np.array(m["joint_log_score"]),
                   lscore=np.array(m["log_score"]))
    figures(res, rmse, lscore, joint, priors, pit, P, z.cpu().numpy(), famarr, t_tr, A, args.out, label, cmp, kal)
    if kal is not None:
        kalman_figures(kal, P, z.cpu().numpy(), famarr, t_tr, args.out)


def figures(res, rmse, lscore, joint, priors, pit, P, z, famarr, t_tr, A, out, label, cmp=None, kal=None):
    leads = np.arange(1, A + 1)
    cols = list(FAMILIES) + ["all"]
    # --- 1. RMSE of the median by lead, per family ---
    fig, ax = plt.subplots(1, 5, figsize=(20, 3.8), sharex=True)
    for j, f in enumerate(cols):
        ax[j].plot(leads, rmse["persist"][:, j], color=PERS_COL, lw=1.5, ls=":", label="persistence")
        ax[j].plot(leads, rmse["twin"][:, j], color=TWIN_COL, lw=2, label="module 1 (deterministic)")
        if cmp is not None:
            ax[j].plot(leads, cmp["rmse"][:, j], color=CMP_COL, lw=1.5, ls="--", label=cmp["label"])
        ax[j].plot(leads, rmse["df"][:, j], color=DF_COL, lw=2, label=label)
        ax[j].set_title(f"{f} ({int((famarr == f).sum()) if f != 'all' else len(famarr)} ch)", fontsize=10)
        ax[j].set_xlabel("lead")
        tidy(ax[j])
    ax[0].set_ylabel("RMSE (canonical z)")
    ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Validation RMSE by lead", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rmse_by_lead.png"), dpi=110)
    plt.close(fig)
    # --- 2. log scores by lead ---
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for j, f in enumerate(FAMILIES):
        ax[0].plot(leads, lscore[:, j], color=FAM_COL[f], lw=2, label=f)
    ax[0].set_title("marginal log score per channel (higher = better)"
                    + ("; dashed = " + cmp["label"] if cmp is not None else ""), fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    if cmp is not None:
        for j, f in enumerate(FAMILIES):
            ax[0].plot(leads, cmp["lscore"][:, j], color=FAM_COL[f], lw=1.2, ls="--")
        ax[1].plot(leads, cmp["joint"], color=CMP_COL, lw=1.5, ls="--", label=cmp["label"])
    ax[1].plot(leads, joint, color=DF_COL, lw=2, label=label.split(",")[0])
    for a, pv in priors.items():
        for p, v in pv.items():
            ax[1].scatter([a], [v], s=60, color=PRIOR_COL[p], edgecolor="white", zorder=3,
                          label=f"module-3 prior: {p}" if a == 1 else None)
    ax[1].set_ylim(max(-100, min(joint.min(), *(v for pv in priors.values() for v in pv.values())) - 10)
                   if priors else None, None)
    ax[1].set_title("joint latent log score log p(z true), 43 channels", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False)
    for x in ax:
        x.set_xlabel("lead")
        tidy(x)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "log_score_by_lead.png"), dpi=110)
    plt.close(fig)
    # --- 3. PIT per family x lead ---
    fig, ax = plt.subplots(4, len(pit), figsize=(3.4 * len(pit), 9), sharex=True)
    for i, f in enumerate(FAMILIES):
        for j, (a, u) in enumerate(pit.items()):
            ax[i, j].hist(u[:, famarr == f].ravel(), bins=20, range=(0, 1), density=True, color=FAM_COL[f],
                          edgecolor="white", lw=0.8)
            ax[i, j].axhline(1, color=INK, lw=1, ls=":")
            ax[i, j].set_ylim(0, 2.5)
            ax[i, j].set_title(f"{f}, lead {a}", fontsize=9)
            ax[i, j].spines[["top", "right"]].set_visible(False)
    fig.suptitle("PIT of the true z(t+a) (flat = calibrated; dome = too wide, U = too narrow)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pit.png"), dpi=110)
    plt.close(fig)
    sl = slice(t_tr - A, len(z) - A)
    if kal is not None:                                                  # Gaussian: no skew / tail weight to show
        shape_figures = False
    else:
        shape_figures = True
    # --- 4. learned shape parameters by lead ---
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
    for f in (FAMILIES if shape_figures else ()):
        sel = famarr == f
        for k, (key, x) in enumerate((("w", ax[0]), ("eps", ax[1]), ("delta", ax[2]))):
            if key == "eps" and f not in ("cyclic", "chaotic") or key == "delta" and f != "chaotic":
                continue
            v = P[key][sl][:, :, sel].transpose(1, 0, 2).reshape(A, -1)
            x.plot(leads, np.median(v, 1), color=FAM_COL[f], lw=2, label=f)
            x.fill_between(leads, np.percentile(v, 10, 1), np.percentile(v, 90, 1), color=FAM_COL[f], alpha=0.18, lw=0)
    for x, t in zip(ax, ("width w (median, 10-90 % over launches & channels)", "skew ε", "tail weight δ (>1 = flat middle)")):
        x.set_title(t, fontsize=10)
        x.set_xlabel("lead")
        x.legend(fontsize=8, frameon=False)
        tidy(x)
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[2].axhline(1, color=INK, lw=0.8)
    fig.tight_layout()
    if shape_figures:
        fig.savefig(os.path.join(out, "shape_params.png"), dpi=110)
    plt.close(fig)
    # --- 5. densities on launches: one channel per family (the most extreme shape), leads 1 and 32 ---
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(4, 2, figsize=(12, 11))
    for i, f in enumerate(FAMILIES):
        chs = np.flatnonzero(famarr == f)
        key = "delta" if f == "chaotic" else "eps"
        ch = chs[np.argmax([np.abs(P[key][sl][:, 31, k] - (1 if key == "delta" else 0)).mean() for k in chs])]
        launches = np.sort(rng.choice(np.arange(t_tr - A, len(z) - A), 3, replace=False))
        for j, a in enumerate((1, 32)):
            x = ax[i, j]
            for n, t in enumerate(launches):
                pr = [P[k][t, a - 1, ch] for k in ("mu", "w", "eps", "delta")]
                lo = sas_quantile(torch.tensor(-4.0), *map(torch.tensor, pr)).item()
                hi = sas_quantile(torch.tensor(4.0), *map(torch.tensor, pr)).item()
                g = torch.linspace(lo, hi, 400)
                _, lf = sas_score(g, *map(torch.tensor, pr))
                shade = (0.35, 0.65, 1.0)[n]
                x.plot(g, lf.exp(), color=FAM_COL[f], lw=2, alpha=shade, label=f"launch t={t}")
                x.axvline(z[t + a, ch], color=FAM_COL[f], lw=1.2, ls="--", alpha=shade)
                x.axvline(P["twin"][t, a - 1, ch], color=TWIN_COL if f != "cyclic" else INK, lw=1, ls=":", alpha=shade)
            x.set_title(f"{f} ch {ch}, lead {a}: density; dashed = truth, dotted = module 1", fontsize=9)
            x.legend(fontsize=7, frameon=False)
            tidy(x)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "densities.png"), dpi=110)
    plt.close(fig)
    # --- 6. bands over time at lead 8 and 32; the cyclic panel carries the skew underneath ---
    span = np.arange(t_tr, t_tr + 600)
    for a in (8, 32):
        fig, ax = plt.subplots(5, 1, figsize=(15, 13), sharex=True,
                               gridspec_kw=dict(height_ratios=[1, 1, 0.45, 1, 1]))
        rows = [("stationary", ax[0]), ("cyclic", ax[1]), (None, ax[2]), ("chaotic", ax[3]), ("noise", ax[4])]
        for f, x in rows:
            if f is None:
                continue
            chs = np.flatnonzero(famarr == f)
            ch = chs[np.argmax(z[t_tr:, chs].std(0))]
            t = span - a                                                # launches whose target is the plotted time
            pr = [torch.tensor(P[k][t, a - 1, ch]) for k in ("mu", "w", "eps", "delta")]
            q05, q50, q95 = (sas_quantile(torch.tensor(e), *pr).numpy() for e in (-1.645, 0.0, 1.645))
            x.fill_between(span, q05, q95, color=FAM_COL[f], alpha=0.25, lw=0, label="5-95 %")
            x.plot(span, q50, color=FAM_COL[f], lw=1.6, label="median")
            x.plot(span, P["twin"][t, a - 1, ch], color=INK if f == "cyclic" else TWIN_COL, lw=1, ls=":",
                   label="module 1")
            x.plot(span, z[span, ch], color=INK, lw=1.2, label="truth")
            x.set_title(f"{f} ch {ch}", fontsize=9, loc="left")
            x.legend(fontsize=7, frameon=False, ncol=4, loc="upper right")
            tidy(x)
            if f == "cyclic":
                ax[2].plot(span, P["eps"][t, a - 1, ch], color=FAM_COL[f], lw=1.5)
                ax[2].axhline(0, color=INK, lw=0.8)
                ax[2].set_title(f"cyclic ch {ch}: skew ε of the forecast for this time (>0 = tail upward)",
                                fontsize=9, loc="left")
                tidy(ax[2])
        ax[-1].set_xlabel("validation time (target)")
        fig.suptitle(f"Lead {a}: forecast distribution against the truth", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"bands_lead{a}.png"), dpi=110)
        plt.close(fig)


def kalman_figures(kal, P, z, famarr, t_tr, out):
    """What the filter reads (tendency m, filtered y) and the physics it was given, per family (D-058)."""
    L = kal["launches"]
    row = {int(t): i for i, t in enumerate(L)}
    span = np.arange(t_tr, t_tr + 600)
    ri = np.array([row[int(t)] for t in span])
    # --- tendency: truth, filtered level y, tendency m ± 2 sd, one channel per family ---
    fig, ax = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    for x, f in zip(ax, FAMILIES):
        chs = np.flatnonzero(famarr == f)
        ch = chs[np.argmax(z[t_tr:, chs].std(0))]
        m, sm = kal["state"][ri, ch, 2], np.sqrt(kal["Pmm"][ri, ch])
        x.fill_between(span, m - 2 * sm, m + 2 * sm, color=FAM_COL[f], alpha=0.2, lw=0, label="tendency m ± 2 sd")
        x.plot(span, z[span, ch], color=INK, lw=1, label="truth z")
        x.plot(span, kal["state"][ri, ch, 0], color=FAM_COL[f], lw=1.2, ls=":", label="filtered level y")
        x.plot(span, m, color=FAM_COL[f], lw=2.2, label="tendency m")
        ph = {k: np.median(v[span, ch]) for k, v in kal["phys"].items()}
        x.set_title(f"{f} ch {ch}: period 2π/√k {2 * np.pi / np.sqrt(ph['k']):.0f} steps, damping ratio "
                    f"γ/(2√k) {ph['gamma'] / (2 * np.sqrt(ph['k'])):.2f}, noise sd √r {np.sqrt(ph['r']):.3f}, "
                    f"tendency drift √q {np.sqrt(ph['q']):.1e} (medians)", fontsize=9, loc="left")
        x.legend(fontsize=7, frameon=False, ncol=4, loc="upper right")
        tidy(x)
    ax[-1].set_xlabel("validation time (launch)")
    fig.suptitle("What the Kalman filter reads: the slow tendency and the filtered level", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tendency.png"), dpi=110)
    plt.close(fig)
    # --- physics per family over validation launches ---
    val = np.arange(t_tr, len(z) - 1)
    k, g = kal["phys"]["k"][val], kal["phys"]["gamma"][val]
    q4 = [("period 2π/√k (steps)", 2 * np.pi / np.sqrt(k)), ("damping ratio γ/(2√k)", g / (2 * np.sqrt(k))),
          ("noise sd √r", np.sqrt(kal["phys"]["r"][val])), ("kick sd σ", kal["phys"]["sigma"][val]),
          ("tendency drift √q", np.sqrt(kal["phys"]["q"][val]))]
    if "lam" in kal["phys"]:                               # D-059: > 0 = free through the middle, braking at the crests
        q4.append(("friction exponent λ", kal["phys"]["lam"][val]))
    fig, ax = plt.subplots(1, len(q4), figsize=(4 * len(q4), 3.8))
    for x, (name, v) in zip(ax, q4):
        data = [v[:, famarr == f].ravel() for f in FAMILIES]
        bp = x.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.6)
        for b, f in zip(bp["boxes"], FAMILIES):
            b.set(facecolor=FAM_COL[f], alpha=0.6, edgecolor=INK, lw=0.8)
        for med in bp["medians"]:
            med.set(color=INK, lw=1.2)
        x.set_xticks(range(1, 5), FAMILIES, fontsize=8)
        if name.startswith("friction"):
            x.axhline(0, color=INK, lw=0.8, ls=":")
        else:
            x.set_yscale("log")
        x.set_title(name, fontsize=10)
        tidy(x)
    ax[1].axhline(1, color=INK, lw=0.8, ls=":")
    fig.suptitle("Physics given to each channel (validation launches; box 25-75 %, whiskers 5-95 %). "
                 "Damping ratio < 1 = oscillates, > 1 = relaxes without swinging", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "physics.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
