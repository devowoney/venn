"""Side-by-side numbers for several QG layer-1 eye runs (D-060; F-61 weight tests, asked by the user).

For each run, on the eyes' readings S[T, K] (raw units) and masks [K, 3, H, W]:
  level share   median over eyes of amp_ratio = std / |mean| on training (F-61: 0.01-0.04, level-dominated)
  episode share fraction of an eye's training anomaly energy (vs its training mean) inside its single busiest
                100-day window. A reading that moves evenly over the 487 training days gives ~0.2; one isolated
                episode gives ~1. This is the "eyes split the record in time" symptom of F-61, as one number.
  layer share   mean share of the eyes' cells in layers 0 / 1 / 2
  decode R^2    ridge decode of each layer's anomalies from the 16 readings, fitted on training, scored on the
                never-trained truth slice (coverage, not forecast). PCA-16 on the same split: +0.25 / +0.15 / +0.15.
  |corr|        median eye-eye |correlation| on training

Run: python -m src.probes.qg_compare_eyes .tmps/runs/qg_l1_seed0 .tmps/runs/qg_l1_worig_seed0 ...
"""
import sys
from pathlib import Path

import numpy as np

from src.data.qg import load_qg_field

WIN = 600   # 100 days of 4 h steps


def episode_share(s, t_fit):
    a = s[:t_fit] - s[:t_fit].mean()
    e = a ** 2
    c = np.concatenate([[0.0], np.cumsum(e)])
    best = (c[WIN:] - c[:-WIN]).max()
    return best / max(c[-1], 1e-30)


def decode(S, field, t_fit, ridge=1e-3):
    T, K = S.shape
    Xs = (S - S[:t_fit].mean(0)) / (S[:t_fit].std(0) + 1e-12)
    A = np.c_[np.ones(T), Xs]
    out = []
    for v in range(field.shape[1]):
        Y = field[:, v].reshape(T, -1).astype(np.float64)
        Y = Y - Y[:t_fit].mean(0)
        W = np.linalg.solve(A[:t_fit].T @ A[:t_fit] + ridge * t_fit * np.eye(K + 1), A[:t_fit].T @ Y[:t_fit])
        r = lambda sl: 1 - ((Y[sl] - A[sl] @ W) ** 2).sum() / (Y[sl] ** 2).sum()
        out.append((r(slice(0, t_fit)), r(slice(t_fit, T))))
    return out


def main(runs):
    field = load_qg_field()
    print("run | level share (median amp_ratio) | episode share median [min-max] | cells in layer 0/1/2 | "
          "decode R^2 train/truth layer 0, 1, 2 | median |corr|")
    for run in runs:
        a = np.load(Path(run) / "artifacts.npz")
        S, m, t_fit = a["S"].astype(np.float64), a["masks"], int(a["t_fit"])
        K = S.shape[1]
        amp = np.median([S[:t_fit, k].std() / (abs(S[:t_fit, k].mean()) + 1e-12) for k in range(K)])
        ep = np.array([episode_share(S[:, k], t_fit) for k in range(K)])
        share = (m.reshape(K, m.shape[1], -1).sum(-1) / m.reshape(K, -1).sum(-1, keepdims=True)).mean(0)
        dec = decode(S, field, t_fit)
        C = np.corrcoef(S[:t_fit].T)
        corr = np.median(np.abs(C[~np.eye(K, dtype=bool)]))
        print(f"{Path(run).name} | {amp:.3f} | {np.median(ep):.2f} [{ep.min():.2f}-{ep.max():.2f}] | "
              f"{share[0]:.2f}/{share[1]:.2f}/{share[2]:.2f} | "
              + "  ".join(f"{tr:.2f}/{te:+.2f}" for tr, te in dec) + f" | {corr:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
