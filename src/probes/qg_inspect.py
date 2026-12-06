"""First look at the published QG double-gyre data (D-060), before any model touches it.

Data: Shevchenko, "QG energy-aware hybrid simulations (Double-Gyre configuration)", Zenodo 10.5281/zenodo.10722741,
group `129x129_2y_spinup50y_dt1800s_refsol` = the REFERENCE solution (3-layer QG run at 513^2, projected to 129^2).
The other groups of the record are coarse hybrid model runs, i.e. approximations of this truth, so they are not used.

File format (found by reading the bytes, not documented in the record): one file per snapshot,
`qg3_129_s_ref_zeta__projected_from_513.<i>.d`, a Fortran unformatted sequential file with 3 records (one per layer),
each record = [int32 length 133128][129*129 float64, column-major][int32 length]. So a snapshot is zeta[3, 129, 129].
The snapshot index runs 0..4380 over the 2 simulated years -> one snapshot every 4 h (inferred, not stated).

What this probe answers, before deciding anything with the user:
  - is the record complete and continuous (no missing index, no jumps)?
  - which way is the domain oriented (western boundary current, separated jet)?
  - how inhomogeneous is it (mean and temporal std maps per layer)? -- the reason we chose a double gyre
  - how fast does the field change in time at the 4 h step (decorrelation-time map, point spectra)?
    This sets what "a step" means for the eyes' families and for the forecaster's leads.

Outputs: `.tmps/qg_data/refsol_zeta.npy` (float32 [T, 3, 129, 129], the array every later step will read) and the
figures + summary in `.tmps/qg_inspect/`.

Run: python -m src.probes.qg_inspect
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / ".tmps/qg_data/extracted/129x129_2y_spinup50y_dt1800s_refsol"
PREFIX = "qg3_129_s_ref_zeta__projected_from_513"
ARRAY = ROOT / ".tmps/qg_data/refsol_zeta.npy"
OUT = ROOT / ".tmps/qg_inspect"
N = 129            # grid points per side
N_LAYER = 3        # layers of the QG model (record count per file)
DT_HOURS = 4.0     # 2 years / 4380 intervals; inferred from the record, see the docstring


def read_snapshot(path):
    """One file -> zeta[layer, y, x]. The record markers are checked so a wrong guess of the format fails loudly."""
    raw = np.fromfile(path, dtype=np.uint8)
    rec = N * N * 8
    out = np.empty((N_LAYER, N, N), dtype=np.float64)
    pos = 0
    for k in range(N_LAYER):
        head = raw[pos:pos + 4].view("<i4")[0]
        data = raw[pos + 4:pos + 4 + rec].view("<f8")
        tail = raw[pos + 4 + rec:pos + 8 + rec].view("<i4")[0]
        assert head == rec and tail == rec, f"unexpected record marker in {path.name}"
        # Fortran writes column-major: the fast index is the FIRST array index. Reshaping in 'F' order gives
        # a[i, j]. Which index is y was decided from the maps (2026-12-03): with a transpose the separated jet ran
        # north-south and the most variable cell sat on the bottom wall, i.e. the western boundary had been drawn as
        # the southern one. Without the transpose the boundary current lies on the western wall and the jet is
        # zonal, as a double gyre must be. So a[i, j] = [y, x].
        out[k] = data.reshape(N, N, order="F")
        pos += rec + 8
    assert pos == raw.size, f"trailing bytes in {path.name}"
    return out


def load_all():
    """Read every snapshot in index order (not file-listing order) and cache the result as float32."""
    if ARRAY.exists():
        return np.load(ARRAY, mmap_mode="r")
    idx = sorted(int(p.name.split(".")[-2]) for p in RAW_DIR.glob(PREFIX + ".*.d"))
    assert idx == list(range(len(idx))), "missing snapshot indices"
    field = np.empty((len(idx), N_LAYER, N, N), dtype=np.float32)
    for i in idx:
        field[i] = read_snapshot(RAW_DIR / f"{PREFIX}.{i}.d")
    np.save(ARRAY, field)
    return np.load(ARRAY, mmap_mode="r")


def decorrelation_time(x, max_lag):
    """Per cell: first lag (in steps) where the autocorrelation drops below 1/e. A rough 'how long it remembers'."""
    a = x - x.mean(0)
    var = (a * a).mean(0) + 1e-12
    tau = np.full(x.shape[1:], np.nan)
    for lag in range(1, max_lag + 1):
        r = (a[lag:] * a[:-lag]).mean(0) / var
        hit = np.isnan(tau) & (r < 1 / np.e)
        tau[hit] = lag
    return tau


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = load_all()
    T = z.shape[0]
    lines = [f"field {z.shape} float32, dt = {DT_HOURS} h (inferred), span = {T * DT_HOURS / 24:.0f} days"]

    # --- basic statistics per layer: size of the signal, how much is time-mean vs time-varying, the walls
    mean = np.asarray(z.mean(0))
    std = np.asarray(z.std(0))
    for k in range(N_LAYER):
        zk = np.asarray(z[:, k])
        wall = np.concatenate([zk[:, 0, :], zk[:, -1, :], zk[:, :, 0], zk[:, :, -1]], axis=1)
        lines.append(
            f"layer {k}: min {zk.min():.1f} max {zk.max():.1f} | spatial rms of time-mean {np.sqrt((mean[k]**2).mean()):.2f}"
            f" vs mean temporal std {std[k].mean():.2f} | wall |zeta| max {np.abs(wall).max():.2e}")

    # --- continuity: the largest step-to-step change relative to the typical one; a restart or a missing file
    # would show as an isolated spike
    d = np.asarray([np.sqrt(((z[t + 1] - z[t]) ** 2).mean()) for t in range(T - 1)])
    lines.append(f"step-to-step rms change: median {np.median(d):.3f}, max {d.max():.3f} at t={d.argmax()} "
                 f"(max/median {d.max() / np.median(d):.1f})")

    # --- memory per cell (top layer + bottom layer), on a sub-sampled grid to keep it quick
    sub = np.asarray(z[:, :, ::4, ::4])
    tau = np.stack([decorrelation_time(sub[:, k], 400) for k in range(N_LAYER)])
    for k in range(N_LAYER):
        lines.append(f"layer {k} decorrelation time (steps of 4 h): median {np.nanmedian(tau[k]):.0f}, "
                     f"10-90 % {np.nanpercentile(tau[k], 10):.0f}-{np.nanpercentile(tau[k], 90):.0f}, "
                     f"never below 1/e within 400 steps: {np.isnan(tau[k]).mean() * 100:.0f} % of cells")

    # --- figure 1: snapshots, three times x three layers
    fig, ax = plt.subplots(N_LAYER, 3, figsize=(12, 11))
    for k in range(N_LAYER):
        v = np.percentile(np.abs(z[::50, k]), 99)
        for c, t in enumerate([0, T // 2, T - 1]):
            im = ax[k, c].imshow(z[t, k], origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
            ax[k, c].set_title(f"layer {k}, t = {t} ({t * DT_HOURS / 24:.0f} d)")
        fig.colorbar(im, ax=ax[k], shrink=0.8)
    fig.savefig(OUT / "snapshots.png", dpi=110)
    plt.close(fig)

    # --- figure 2: time mean, temporal std, decorrelation time per layer -> where the dynamics live
    fig, ax = plt.subplots(N_LAYER, 3, figsize=(13, 11))
    for k in range(N_LAYER):
        vm = np.abs(mean[k]).max()
        im = ax[k, 0].imshow(mean[k], origin="lower", cmap="RdBu_r", vmin=-vm, vmax=vm)
        ax[k, 0].set_title(f"layer {k}: time mean"); fig.colorbar(im, ax=ax[k, 0], shrink=0.8)
        im = ax[k, 1].imshow(std[k], origin="lower", cmap="magma")
        ax[k, 1].set_title(f"layer {k}: temporal std"); fig.colorbar(im, ax=ax[k, 1], shrink=0.8)
        im = ax[k, 2].imshow(tau[k], origin="lower", cmap="viridis")
        ax[k, 2].set_title(f"layer {k}: decorrelation time (steps of 4 h)"); fig.colorbar(im, ax=ax[k, 2], shrink=0.8)
    fig.savefig(OUT / "mean_std_memory.png", dpi=110)
    plt.close(fig)

    # --- figure 3: time series and spectra at four characteristic cells of the top layer, chosen from the data:
    # the most variable cell (jet / boundary current), and three quiet-to-moderate cells across the basin
    s0 = std[0]
    picks = {"most variable": np.unravel_index(s0.argmax(), s0.shape),
             "north interior": (int(N * 0.8), int(N * 0.6)),
             "south interior": (int(N * 0.2), int(N * 0.6)),
             "east, mid-basin": (N // 2, int(N * 0.9))}
    fig, ax = plt.subplots(len(picks), 2, figsize=(14, 11))
    t_days = np.arange(T) * DT_HOURS / 24
    freq = np.fft.rfftfreq(T, d=DT_HOURS / 24)  # cycles per day
    for r, (name, (j, i)) in enumerate(picks.items()):
        x = np.asarray(z[:, 0, j, i])
        ax[r, 0].plot(t_days, x, lw=0.6)
        ax[r, 0].set_title(f"layer 0, {name} (y={j}, x={i})"); ax[r, 0].set_xlabel("days")
        p = np.abs(np.fft.rfft(x - x.mean())) ** 2
        ax[r, 1].loglog(1 / freq[1:], p[1:], lw=0.6)
        ax[r, 1].set_xlabel("period (days)"); ax[r, 1].invert_xaxis(); ax[r, 1].set_title("power spectrum")
    fig.tight_layout(); fig.savefig(OUT / "point_series.png", dpi=110)
    plt.close(fig)

    # --- figure 4: step-to-step change over the record (continuity check)
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(t_days[1:], d, lw=0.6); ax.set_xlabel("days"); ax.set_ylabel("rms(z[t+1]-z[t])")
    fig.tight_layout(); fig.savefig(OUT / "continuity.png", dpi=110)
    plt.close(fig)

    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
