"""Does each eye -- small ones included -- carry information the others do not? (user, 2026-12-04: "I want to see
even small kernels can get information")

For every eye: its size (cells), where it looks (layer shares, std of its cells vs the domain), and its UNIQUE
information = how much the field decode loses when that eye alone is dropped (R^2 of all K eyes minus R^2 of the other
K-1), on training and on the never-trained truth slice. Decode = the ridge decode of qg_eyes (training-fitted,
all 3 layers' anomalies together, each layer weighted by its own variance so the weak deep layers count).
A small eye with clearly positive unique R^2 on truth reads something no larger eye reads.

Figure: unique R^2 (truth) against eye size, coloured by layer-0 share; plus a sorted bar chart.

Run: python -m src.probes.qg_eye_info --run .tmps/runs/qg_l1_3terms_K32_seed0
Outputs: <run>/figs_qg/eye_info.png, eye_info.txt
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.qg import load_qg_field


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "figs_qg"
    out.mkdir(exist_ok=True)

    a = np.load(run / "artifacts.npz")
    S, masks, t_fit = a["S"].astype(np.float64), a["masks"].astype(np.float32) > 0.5, int(a["t_fit"])
    K, V = masks.shape[:2]
    field = load_qg_field()
    T = field.shape[0]
    tr, te = slice(0, t_fit), slice(t_fit, T)

    # target: every layer's anomaly, each layer scaled to unit mean variance on training (deep layers count equally)
    Y = []
    for v in range(V):
        y = field[:, v].reshape(T, -1).astype(np.float64)
        y = y - y[tr].mean(0)
        Y.append(y / np.sqrt((y[tr] ** 2).mean()))
    Y = np.concatenate(Y, 1)
    Ytr, Yte = Y[tr], Y[te]
    sst_tr, sst_te = (Ytr ** 2).sum(), (Yte ** 2).sum()

    Xs = (S - S[tr].mean(0)) / (S[tr].std(0) + 1e-12)

    def r2(cols):
        A = np.c_[np.ones(T), Xs[:, cols]]
        W = np.linalg.solve(A[tr].T @ A[tr] + 1e-3 * t_fit * np.eye(len(cols) + 1), A[tr].T @ Ytr)
        return (1 - ((Ytr - A[tr] @ W) ** 2).sum() / sst_tr, 1 - ((Yte - A[te] @ W) ** 2).sum() / sst_te)

    full = r2(list(range(K)))
    uniq = np.array([np.subtract(full, r2([j for j in range(K) if j != k])) for k in range(K)])   # [K,2]
    alone = np.array([r2([k]) for k in range(K)])                                                # [K,2]

    cells = masks.reshape(K, V, -1).sum(-1)                     # [K,V]
    size = cells.sum(1)
    share0 = cells[:, 0] / np.maximum(size, 1)
    sd = field[:t_fit:6].std(0)                                 # [V,H,W]
    sd_sel = np.array([(sd * masks[k]).sum() / max(masks[k].sum(), 1) for k in range(K)]) / sd.mean()

    order = np.argsort(size)
    lines = [f"run {run.name}: K={K}; decode R^2 (all layers, each unit-scaled) train {full[0]:.3f} | truth {full[1]:.3f}",
             "eye | cells | layer 0/1/2 share | std of its cells / domain mean | unique R^2 train, truth | alone R^2 truth"]
    for k in order:
        lines.append(f"{k:3d} | {size[k]:6d} | {cells[k, 0] / max(size[k], 1):.2f} / {cells[k, 1] / max(size[k], 1):.2f} / "
                     f"{cells[k, 2] / max(size[k], 1):.2f} | {sd_sel[k]:.2f} | {uniq[k, 0]:+.4f}, {uniq[k, 1]:+.4f} | "
                     f"{alone[k, 1]:+.3f}")
    (out / "eye_info.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sc = ax[0].scatter(size, uniq[:, 1], c=share0, cmap="viridis", vmin=0, vmax=1, s=40)
    ax[0].set_xscale("log"); ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel("eye size (cells, all layers)"); ax[0].set_ylabel("unique R^2 on truth (drop-one loss)")
    ax[0].set_title("does a small eye add information? (colour = layer-0 share)")
    plt.colorbar(sc, ax=ax[0])
    o2 = np.argsort(-uniq[:, 1])
    ax[1].bar(range(K), uniq[o2, 1], color="C0", label="truth")
    ax[1].bar(range(K), uniq[o2, 0], color="none", edgecolor="C3", label="training")
    ax[1].set_xticks(range(K)); ax[1].set_xticklabels([f"{k}\n{size[k]}" for k in o2], fontsize=6)
    ax[1].set_xlabel("eye (cells)"); ax[1].set_ylabel("unique R^2"); ax[1].legend(); ax[1].axhline(0, color="k", lw=0.6)
    fig.tight_layout(); fig.savefig(out / "eye_info.png", dpi=90); plt.close(fig)


if __name__ == "__main__":
    main()
