"""Watch the QG dynamics through a layer-1 eye run (D-060, F-61): a GIF of the field and of where the eyes respond.

Asked by the user after F-61 ("give me visualization of the dynamic first"), to judge by eye whether the
level-plus-one-episode eyes are mixtures that layer 2 can decompose.

Frame (one every `--every` steps, default 12 = 2 days):
  row 1  the field's change, per layer: vorticity minus its TRAINING-mean map (raw units, A5: no scaling; each layer
         has its own fixed colour range, the 99th percentile of |change| on training)
  row 2  where the eyes respond, per layer: sum_k mask_k * a_k(t), a_k = (reading - training mean) / training std of
         eye k. A cell lights up when the eyes that select it are away from their usual level. Speckled masks
         give a speckled map: that is the eyes' own footprint, not noise added here.
  row 3  every eye's reading a_k(t) (same units), the cursor at t, red line = start of the never-trained truth slice
Plus a static figure of the readings in RAW units (eye_series_raw.png), one panel per eye.

Run: python -m src.probes.qg_dynamics --run .tmps/runs/qg_l1_seed0
Outputs: <run>/figs_qg/dynamics.gif, eye_series_raw.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from src.data.qg import load_qg_field

DT_DAYS = 4.0 / 24.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--every", type=int, default=12)
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "figs_qg"
    out.mkdir(exist_ok=True)

    a = np.load(run / "artifacts.npz")
    S, masks, t_fit = a["S"].astype(np.float64), a["masks"], int(a["t_fit"])
    K, V = masks.shape[:2]
    field = load_qg_field()
    T = field.shape[0]
    t_days = np.arange(T) * DT_DAYS

    # --- static: readings in RAW units (sum of the selected raw vorticity), one panel each
    fig, ax = plt.subplots(K, 1, figsize=(14, 1.5 * K), sharex=True)
    for k in range(K):
        ax[k].plot(t_days, S[:, k], lw=0.6)
        ax[k].axvline(t_fit * DT_DAYS, color="r", lw=0.8)
        ax[k].set_ylabel(f"eye {k}", fontsize=8)
        ax[k].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax[-1].set_xlabel("days (red line: start of the truth slice); readings in raw vorticity units, summed over cells")
    fig.tight_layout(); fig.savefig(out / "eye_series_raw.png", dpi=80); plt.close(fig)

    # --- the animation
    mean_fit = field[:t_fit].mean(0)                                         # [V,H,W] training-mean map
    change = field - mean_fit                                                # what moves, raw units
    lim = [np.percentile(np.abs(change[:t_fit:6, v]), 99) for v in range(V)]
    a_k = (S - S[:t_fit].mean(0)) / (S[:t_fit].std(0) + 1e-12)               # [T,K] eye departures
    resp = np.einsum("tk,kvhw->tvhw", a_k[::args.every], masks)              # [F,V,H,W] eye response maps
    rlim = [np.percentile(np.abs(resp[: t_fit // args.every, v]), 99) + 1e-12 for v in range(V)]
    frames = list(range(0, T, args.every))

    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(3, V, height_ratios=[1, 1, 0.9])
    im1 = [fig.add_subplot(gs[0, v]).imshow(change[0, v], origin="lower", cmap="RdBu_r", vmin=-lim[v], vmax=lim[v])
           for v in range(V)]
    im2 = [fig.add_subplot(gs[1, v]).imshow(resp[0, v], origin="lower", cmap="PuOr_r", vmin=-rlim[v], vmax=rlim[v])
           for v in range(V)]
    for v in range(V):
        im1[v].axes.set_title(f"layer {v}: vorticity - training mean", fontsize=9)
        im2[v].axes.set_title(f"layer {v}: where the eyes respond", fontsize=9)
        for im in (im1[v], im2[v]):
            im.axes.set_xticks([]); im.axes.set_yticks([])
    axl = fig.add_subplot(gs[2, :])
    for k in range(K):
        axl.plot(t_days, a_k[:, k], lw=0.5)
    axl.axvline(t_fit * DT_DAYS, color="r", lw=1)
    cur = axl.axvline(0, color="k", lw=1)
    axl.set_xlabel("days"); axl.set_ylabel("eye reading\n(training std from training mean)")
    title = fig.suptitle("")

    def draw(i):
        t = frames[i]
        for v in range(V):
            im1[v].set_data(change[t, v]); im2[v].set_data(resp[i, v])
        cur.set_xdata([t * DT_DAYS, t * DT_DAYS])
        title.set_text(f"day {t * DT_DAYS:.0f}  ({'TRAINING' if t < t_fit else 'TRUTH, never trained on'})")
        return im1 + im2 + [cur, title]

    FuncAnimation(fig, draw, frames=len(frames), blit=False).save(out / "dynamics.gif", writer=PillowWriter(fps=12),
                                                                    dpi=60)
    plt.close(fig)
    print(f"wrote {out / 'dynamics.gif'} ({len(frames)} frames) and {out / 'eye_series_raw.png'}")


if __name__ == "__main__":
    main()
