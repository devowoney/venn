"""Figures for a layer-1 eye run on the QG double gyre (D-060), to look at WITH the user before layer 2.

The synthetic probes (kernels.py, coverage.py, capture.py) read the generator's hidden modes, which QG does not have.
Here the questions are the plain ones:
  1. WHERE does each eye look, in each of the 3 layers?  (masks_by_layer.png; eye footprints over the field's
     variability, eyes_over_variability.png)
  2. WHAT does each eye read over the whole record?      (eye_series.png: training [0, t_fit) and the never-trained
     truth [t_fit, T) side by side, drawn in raw units scaled by the RMS about ZERO -- standardizing would hide a
     level-dominated eye's flatness, the F-13 lesson)
  3. Did the eyes SETTLE?                                (stability.png: share of active cells (mask > 0.5) shared with
     the final mask, and with the previous copy, over training steps -- the F-24 measure)
  4. Do the 16 eyes TOGETHER carry the field?            (summary.txt: ridge decode of each layer's anomalies from the
     16 readings, fitted on training, scored on the truth slice; a coverage check, not a forecast)

Run: python -m src.probes.qg_eyes --run .tmps/runs/qg_l1_seed0
Outputs: <run>/figs_qg/
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.qg import load_qg_field

DT_DAYS = 4.0 / 24.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run = Path(ap.parse_args().run)
    out = run / "figs_qg"
    out.mkdir(exist_ok=True)

    a = np.load(run / "artifacts.npz")
    S, masks, t_fit = a["S"], a["masks"], int(a["t_fit"])          # [T,K], [K,3,H,W]
    K, V = masks.shape[:2]
    field = load_qg_field()                                           # [T,3,H,W], unscaled (A5)
    T = field.shape[0]
    lines = [f"run {run.name}: K={K}, V={V}, training [0, {t_fit}), truth [{t_fit}, {T})"]

    # --- where: cells per layer for every eye (soft count = sum of mask values)
    cells = np.abs(masks).reshape(K, V, -1).sum(-1)                   # [K,V] |mask|: ternary eyes count -1 cells too
    share = cells / cells.sum(1, keepdims=True)
    lines.append("eye | cells (soft count) | share of cells in layer 0 / 1 / 2 | level / fluctuation on training")
    for k in range(K):
        s = S[:t_fit, k]
        amp = s.std() / (abs(s.mean()) + 1e-12)                      # amp_ratio, the flatness measure (D-025)
        lines.append(f"{k:3d} | {cells[k].sum():8.0f} | {share[k, 0]:.2f} / {share[k, 1]:.2f} / {share[k, 2]:.2f}"
                     f" | |mean| {abs(s.mean()):.3g} std {s.std():.3g} (amp_ratio {amp:.2f})")

    # --- figure 1: every eye's mask in each layer (rows = eyes, columns = layers)
    fig, ax = plt.subplots(K, V, figsize=(3 * V, 2.6 * K))
    for k in range(K):
        for v in range(V):
            signed = masks.min() < -0.5                                # ternary test: show -1 / 0 / +1
            ax[k, v].imshow(masks[k, v], origin="lower", cmap="RdBu_r" if signed else "Greys",
                            vmin=-1 if signed else 0, vmax=1)
            ax[k, v].set_xticks([]); ax[k, v].set_yticks([])
            ax[k, v].set_title(f"eye {k}, layer {v}: {cells[k, v]:.0f} cells", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "masks_by_layer.png", dpi=70); plt.close(fig)

    # --- figure 2: eye footprints (mask > 0.5) over each layer's temporal std on training
    std = field[:t_fit].std(0)                                        # [3,H,W]
    colors = plt.cm.tab20(np.linspace(0, 1, K))
    fig, ax = plt.subplots(1, V, figsize=(6 * V, 6))
    for v in range(V):
        ax[v].imshow(std[v], origin="lower", cmap="magma")
        for k in range(K):
            if (masks[k, v] > 0.5).any():
                ax[v].contour(masks[k, v], levels=[0.5], colors=[colors[k]], linewidths=1.2)
        ax[v].set_title(f"layer {v}: temporal std (training) + eye outlines (mask 0.5)")
    fig.tight_layout(); fig.savefig(out / "eyes_over_variability.png", dpi=90); plt.close(fig)

    # --- figure 3: every eye's reading over the whole record; vertical line = start of the truth slice
    t_days = np.arange(T) * DT_DAYS
    fig, ax = plt.subplots(K, 1, figsize=(14, 1.4 * K), sharex=True)
    for k in range(K):
        s = S[:, k]
        rms = np.sqrt((S[:t_fit, k] ** 2).mean()) + 1e-12             # scale about ZERO, not about the mean
        ax[k].plot(t_days, s / rms, lw=0.6)
        ax[k].axvline(t_fit * DT_DAYS, color="r", lw=0.8)
        ax[k].set_ylabel(f"eye {k}", fontsize=8)
        sf = S[:t_fit, k]
        ax[k].text(0.005, 0.8, f"amp_ratio {sf.std() / (abs(sf.mean()) + 1e-12):.2f}", transform=ax[k].transAxes,
                   fontsize=7)
    ax[-1].set_xlabel("days (red line: start of the truth slice)")
    fig.tight_layout(); fig.savefig(out / "eye_series.png", dpi=80); plt.close(fig)

    # --- figure 4: did the eyes settle? (active-cell overlap, F-24)
    if "masks_snap" in a.files:
        snap, steps = np.round(a["masks_snap"].astype(np.float32)), a["snap_steps"]   # 0/1, or -1/0/+1 (ternary)
        if snap.min() >= 0:
            snap = a["masks_snap"].astype(np.float32) > 0.5                         # soft masks: active = > 0.5
        fin = snap[-1]
        def iou(x, y):  # a cell is kept when it is active in both copies WITH THE SAME SIGN
            return ((x != 0) & (x == y)).sum() / max(((x != 0) | (y != 0)).sum(), 1)
        iou_fin = [iou(s, fin) for s in snap]
        iou_prev = [np.nan] + [iou(snap[i], snap[i - 1]) for i in range(1, len(snap))]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(steps, iou_fin, label="overlap with the final masks")
        ax.plot(steps, iou_prev, label="overlap with the previous copy (250 steps earlier)")
        ax.set_xlabel("training step"); ax.set_ylabel("IoU of active cells (mask > 0.5)"); ax.legend()
        fig.tight_layout(); fig.savefig(out / "stability.png", dpi=90); plt.close(fig)
        lines.append(f"stability: IoU vs final at step {steps[len(steps) // 2]} = {iou_fin[len(steps) // 2]:.3f}; "
                     f"IoU vs previous copy at the end = {iou_prev[-1]:.3f}")

    # --- coverage: decode each layer's anomalies from the 16 readings (ridge, fitted on training only)
    Xs = (S - S[:t_fit].mean(0)) / (S[:t_fit].std(0) + 1e-12)
    A = np.c_[np.ones(T), Xs]
    tr, te = slice(0, t_fit), slice(t_fit, T)
    for v in range(V):
        Y = field[:, v].reshape(T, -1).astype(np.float64)
        Y = Y - Y[tr].mean(0)
        Wd = np.linalg.solve(A[tr].T @ A[tr] + 1e-3 * t_fit * np.eye(K + 1), A[tr].T @ Y[tr])
        r2 = lambda sl: 1 - ((Y[sl] - A[sl] @ Wd) ** 2).sum() / (Y[sl] ** 2).sum()
        lines.append(f"layer {v}: anomaly decode R^2 from the {K} eyes  training {r2(tr):.3f} | truth {r2(te):.3f}")

    C = np.corrcoef(S[:t_fit].T)
    off = np.abs(C[~np.eye(K, dtype=bool)])
    lines.append(f"eye-eye |corr| on training: median {np.median(off):.2f}, max {off.max():.2f}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
