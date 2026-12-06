"""What the layer-2 CHILDREN give on QG (user, 2026-12-04: "let's see what their children give"; 48-day horizon,
every eye split).

Reads a layer-2 run (`train_layer2` on a QG layer-1 parent) and shows, for the live children (not faded):
  1. families: how many children per family, and the p_long / g plane they were voted in (children_families.png)
  2. readings: up to 4 children per family over the whole record, red line = start of the truth slice
     (children_series.png)
  3. where: for each family, how many of its children select each layer-0 cell, over the layer-0 std map
     (children_maps.png)
  4. summary.txt: per family the timescale split (> 120 d slow share, 20-80 d eddy share, training and truth) and
     the truth decode (ridge, as qg_eyes) from the parents vs from the live children

Run: python -m src.probes.qg_children --run .tmps/runs/qg_l2_3terms_K32_seed0
Outputs: <run>/figs_qg/children_*.png, children_summary.txt
"""
import argparse
import collections
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

from src.data.qg import load_qg_field

DT_DAYS = 4.0 / 24.0
FAMS = ["slow", "cyclic", "fast", "noise"]     # the layer-2 role names: slow = stationary, fast = chaotic (PRED_FAMILIES)
COL = dict(slow="C7", cyclic="C0", fast="C3", noise="C2")


def timescale_shares(X, t_fit, sl):
    """Median share of variance at periods > 120 d and in 20-80 d, over the slice `sl` (6 snapshots per day)."""
    fs = 6.0
    lo = butter(3, 1 / 120 / (fs / 2), btype="low")
    bd = butter(3, [1 / 80 / (fs / 2), 1 / 20 / (fs / 2)], btype="band")
    Xa = X - X[:t_fit].mean(0)
    tot = Xa[sl].var(0) + 1e-30
    return (np.median(filtfilt(*lo, Xa, axis=0)[sl].var(0) / tot),
            np.median(filtfilt(*bd, Xa, axis=0)[sl].var(0) / tot))


def decode(X, field, t_fit):
    """Ridge decode of each layer's anomalies (training-fitted, as qg_eyes) -> list of (train R^2, truth R^2)."""
    T = X.shape[0]
    Xs = (X - X[:t_fit].mean(0)) / (X[:t_fit].std(0) + 1e-12)
    A = np.c_[np.ones(T), Xs]
    tr, te = slice(0, t_fit), slice(t_fit, T)
    out = []
    for v in range(field.shape[1]):
        Y = field[:, v].reshape(T, -1).astype(np.float64)
        Y = Y - Y[tr].mean(0)
        Wd = np.linalg.solve(A[tr].T @ A[tr] + 1e-3 * t_fit * np.eye(A.shape[1]), A[tr].T @ Y[tr])
        out.append(tuple(1 - ((Y[s] - A[s] @ Wd) ** 2).sum() / (Y[s] ** 2).sum() for s in (tr, te)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "figs_qg"
    out.mkdir(exist_ok=True)

    a = np.load(run / "artifacts.npz", allow_pickle=True)
    kind, faded, roles = a["kind"], a["faded"], a["roles"]
    S, masks, t_fit = a["S"].astype(np.float64), a["masks"].astype(np.float32), int(a["t_fit"])
    p_long, g, parent_idx = a["p_long"], a["g"], a["parent_idx"]
    live = np.where((kind == "child") & ~faded)[0]
    field = load_qg_field()
    T = field.shape[0]
    t_days = np.arange(T) * DT_DAYS
    cnt = collections.Counter(roles[live])
    lines = [f"run {run.name}: {len(live)} live children of {int((kind == 'child').sum())} "
             f"({int(faded[kind == 'child'].sum())} faded), from {len(np.unique(parent_idx[kind == 'child']))} parents",
             "families of the live children: " + ", ".join(f"{f} {cnt.get(f, 0)}" for f in FAMS)]
    # how the families spread over each parent (a parent with 4 different families = a real split)
    per_parent = collections.Counter(len(set(roles[live][parent_idx[live] == k])) for k in np.unique(parent_idx[live]))
    lines.append("distinct families among a parent's live children: "
                 + ", ".join(f"{n} -> {c} parents" for n, c in sorted(per_parent.items())))

    # --- 1. families and the vote plane
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].bar(FAMS, [cnt.get(f, 0) for f in FAMS], color=[COL[f] for f in FAMS])
    ax[0].set_title("live children per family")
    for f in FAMS:
        sel = live[roles[live] == f]
        ax[1].scatter(p_long[sel], np.maximum(g[sel], -1.0), s=18, color=COL[f], label=f)
    ax[1].set_xlabel("p_long (predictability at the 48-day horizon)")
    ax[1].set_ylabel("g (nonlinear gain; values < -1 drawn at -1)")
    ax[1].legend(fontsize=8); ax[1].set_title("where each child was voted")
    fig.tight_layout(); fig.savefig(out / "children_families.png", dpi=90); plt.close(fig)

    # --- 2. readings, up to 4 per family
    shown = [(f, k) for f in FAMS for k in live[roles[live] == f][:4]]
    if shown:
        fig, ax = plt.subplots(len(shown), 1, figsize=(14, 1.5 * len(shown)), sharex=True, squeeze=False)
        for i, (f, k) in enumerate(shown):
            ax[i, 0].plot(t_days, S[:, k], lw=0.6, color=COL[f])
            ax[i, 0].axvline(t_fit * DT_DAYS, color="r", lw=0.8)
            ax[i, 0].set_ylabel(f"{f[:4]} {k}\n(eye {parent_idx[k]})", fontsize=7)
            ax[i, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax[-1, 0].set_xlabel("days (red line: start of the truth slice); raw vorticity summed over the child's cells")
        fig.tight_layout(); fig.savefig(out / "children_series.png", dpi=80); plt.close(fig)

    # --- 3. where each family looks (layer 0)
    sd0 = field[:t_fit:6, 0].std(0)
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    for x, f in zip(ax, FAMS):
        sel = live[roles[live] == f]
        x.imshow(sd0, origin="lower", cmap="Greys")
        if len(sel):
            dens = (masks[sel, 0] > 0.5).sum(0).astype(float)
            x.imshow(np.ma.masked_equal(dens, 0), origin="lower", cmap="magma", alpha=0.75)
        x.set_title(f"{f}: {len(sel)} children, cells selected (layer 0)", fontsize=9)
        x.set_xticks([]); x.set_yticks([])
    fig.tight_layout(); fig.savefig(out / "children_maps.png", dpi=80); plt.close(fig)

    # --- 4. timescales per family, decode parents vs children
    tr_sl, te_sl = slice(60, t_fit - 60), slice(t_fit + 60, None)
    lines.append("family | n | cells median | slow>120d share train/truth | eddy 20-80d share train/truth")
    for f in FAMS:
        sel = live[roles[live] == f]
        if not len(sel):
            continue
        s_tr, b_tr = timescale_shares(S[:, sel], t_fit, tr_sl)
        s_te, b_te = timescale_shares(S[:, sel], t_fit, te_sl)
        cells = np.median((masks[sel] > 0.5).reshape(len(sel), -1).sum(1))
        lines.append(f"{f:10s} | {len(sel):3d} | {cells:6.0f} | {s_tr:.2f} / {s_te:.2f} | {b_tr:.2f} / {b_te:.2f}")
    for nm, X in (("parents", a["parent_S"].astype(np.float64)), ("live children", S[:, live])):
        r = decode(X, field, t_fit)
        lines.append(f"decode R^2 from the {nm} ({X.shape[1]}) train/truth L0 L1 L2: "
                     + "  ".join(f"{a_:.3f}/{b_:.3f}" for a_, b_ in r))
    (out / "children_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
