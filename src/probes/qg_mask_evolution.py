"""How the eyes' masks develop over TRAINING, copy by copy (user, 2026-12-04, after F-69: "make a visualization of the
mask development during training in time step").

Uses the mask copies the training loop saves (`masks_snap`, one every `train.snap_every` steps). The masks are frozen
after training, so this is the only place they move; the test slice is read through the final copy alone.

Frame = one saved copy:
  top     the 16 eyes, each as its 3 layers side by side. Colour = what happened to a cell since the PREVIOUS copy:
          black = kept, green = newly selected, red = just dropped (a dropped cell is drawn although it is now 0, so
          the churn is visible), white = never selected.
  bottom  left: share of each eye's cells kept since the previous copy (IoU), all eyes, cursor at this copy.
          right: what the eye READS on training through this copy (corr with the final copy's reading) -- whether the
          reading moves with the cells. Readings on every 6th training snapshot (1 per day) to stay fast.
Also a static strip (`mask_evolution_strip.png`): one eye, layer 0, at 8 copies spread over training.

Run: python -m src.probes.qg_mask_evolution --run .tmps/runs/qg_l1_varfollow_seed0
Outputs: <run>/figs_qg/mask_evolution.gif, mask_evolution_curves.png, mask_evolution_strip.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
import numpy as np

from src.data.qg import load_qg_field

# cell states drawn per frame: 0 never/not selected, 1 kept, 2 newly selected, 3 just dropped
CMAP = ListedColormap(["white", "black", "#2ca02c", "#d62728"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--eye", type=int, default=0, help="eye shown in the static strip")
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "figs_qg"
    out.mkdir(exist_ok=True)

    a = np.load(run / "artifacts.npz")
    snap = np.abs(np.round(a["masks_snap"].astype(np.float32))) > 0     # [C,K,V,H,W] selected cells (sign-blind)
    steps, t_fit = a["snap_steps"], int(a["t_fit"])
    C, K, V = snap.shape[:3]

    # what each copy reads on training: the sum of the selected cells, one snapshot per day
    field = load_qg_field()[:t_fit:6].reshape(-1, V * snap.shape[3] * snap.shape[4])     # [T',N]
    flat = snap.reshape(C, K, -1).astype(np.float32)
    S = np.einsum("tn,ckn->ckt", field, flat)                          # [C,K,T']
    Sc = S - S.mean(-1, keepdims=True)
    Sc /= np.linalg.norm(Sc, axis=-1, keepdims=True) + 1e-12
    r_final = np.einsum("ckt,kt->ck", Sc, Sc[-1])                      # reading of copy c vs the final reading

    # cells kept between consecutive copies
    inter = (snap[1:] & snap[:-1]).reshape(C - 1, K, -1).sum(-1)
    union = (snap[1:] | snap[:-1]).reshape(C - 1, K, -1).sum(-1)
    iou = np.concatenate([np.ones((1, K)), inter / np.maximum(union, 1)])   # copy 0 has no predecessor

    def state(c):
        """[K,V,H,W] cell states of copy c against copy c-1 (codes as CMAP)."""
        now, prev = snap[c], snap[max(c - 1, 0)]
        s = np.zeros(now.shape, np.int8)
        s[now & prev] = 1
        s[now & ~prev] = 2
        s[~now & prev] = 3
        return s

    def tile(s):
        """[K,V,H,W] -> one image: eyes in a 4-column grid, each eye's layers side by side, 2-cell gaps."""
        H, W = s.shape[2:]
        ncol = 4
        nrow = int(np.ceil(K / ncol))
        img = np.zeros((nrow * (H + 2), ncol * (V * W + 6)), np.int8)
        for k in range(K):
            r, c = divmod(k, ncol)
            eye = np.concatenate([np.pad(s[k, v], ((0, 0), (0, 2))) for v in range(V)], axis=1)
            img[r * (H + 2): r * (H + 2) + H, c * (V * W + 6): c * (V * W + 6) + eye.shape[1]] = eye
        return img[::-1]                                               # origin lower within each tile row order

    # --- animation
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1])
    ax_m = fig.add_subplot(gs[0, :])
    ax_i = fig.add_subplot(gs[1, 0])
    ax_r = fig.add_subplot(gs[1, 1])
    im = ax_m.imshow(tile(state(0)), cmap=CMAP, vmin=0, vmax=3, interpolation="nearest", origin="upper")
    ax_m.set_xticks([]); ax_m.set_yticks([])
    for ax, y, lab in [(ax_i, iou, "cells kept since previous copy (IoU)"),
                       (ax_r, r_final, "training reading: corr with the final copy's")]:
        ax.plot(steps, y, lw=0.7)
        ax.set_xlabel("training step"); ax.set_title(lab, fontsize=10); ax.set_ylim(-1.05 if y is r_final else 0, 1.05)
    cur = [ax.axvline(steps[0], color="k", lw=1) for ax in (ax_i, ax_r)]

    def draw(c):
        im.set_data(tile(state(c)))
        ax_m.set_title(f"step {steps[c]}  (copy {c}/{C - 1}; eyes 0-15 row by row, each = layers 0 | 1 | 2)   "
                       f"black kept, green new, red dropped since step {steps[max(c - 1, 0)]}   "
                       f"median eye: {np.median(iou[c]):.2f} kept", fontsize=10)
        for ln in cur:
            ln.set_xdata([steps[c]] * 2)
        return [im] + cur

    fig.tight_layout()
    FuncAnimation(fig, draw, frames=C, blit=False).save(out / "mask_evolution.gif", writer=PillowWriter(fps=4), dpi=60)
    plt.close(fig)

    # --- static curves (same as the animation's bottom row, without the cursor)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    ax[0].plot(steps, iou, lw=0.7); ax[0].set_title("cells kept since previous copy (IoU), each eye")
    ax[1].plot(steps, r_final, lw=0.7); ax[1].set_title("training reading of each copy: corr with the final reading")
    for x in ax:
        x.set_xlabel("training step")
    fig.tight_layout(); fig.savefig(out / "mask_evolution_curves.png", dpi=90); plt.close(fig)

    # --- static strip: one eye, layer 0, 8 copies
    pick = np.unique(np.linspace(0, C - 1, 8).round().astype(int))
    fig, ax = plt.subplots(1, len(pick), figsize=(2.6 * len(pick), 3))
    for x, c in zip(ax, pick):
        x.imshow(state(c)[args.eye, 0], cmap=CMAP, vmin=0, vmax=3, origin="lower", interpolation="nearest")
        x.set_title(f"step {steps[c]}\nkept {iou[c, args.eye]:.2f}  r {r_final[c, args.eye]:+.2f}", fontsize=9)
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"eye {args.eye}, layer 0: black kept / green new / red dropped since the previous copy", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "mask_evolution_strip.png", dpi=90); plt.close(fig)
    print(f"wrote {out}/mask_evolution.gif ({C} frames), mask_evolution_curves.png, mask_evolution_strip.png")
    print("median IoU vs previous copy per copy (every 10th):", np.round(np.median(iou, 1)[::10], 2))
    print("median reading corr with final (every 10th):", np.round(np.median(r_final, 1)[::10], 2))


if __name__ == "__main__":
    main()
