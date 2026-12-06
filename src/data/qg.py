"""The published QG double-gyre field as the eye's input (D-060, F-60).

Source: Shevchenko, "QG energy-aware hybrid simulations (Double-Gyre configuration)", Zenodo 10.5281/zenodo.10722741,
group `129x129_2y_spinup50y_dt1800s_refsol` (3-layer QG at 513^2, projected to 129^2). The raw Fortran files are read
once by `src/probes/qg_inspect.py`, which caches them as `.tmps/qg_data/refsol_zeta.npy` (float32 [4381, 3, 129, 129],
relative vorticity, a[t, layer, y, x], one snapshot every 4 h).

Element rulings that shape what this loader returns (D-060, checked one by one with the user):
  A1  all 3 layers form the field (V = 3)
  A2  native 129 x 129 grid, no regrid / crop
  A3  native 4 h step, every snapshot kept
  A5  NO scaling across layers: the published units, so the top layer is ~7x the bottom one
The time split (A4) is NOT applied here: the loader returns the whole record, and the training code limits learning
to `train.t_train` (= 2920) exactly as for the synthetic field. The truth [2920, 4381) is only encoded, never trained on.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_PATH = _REPO / ".tmps/qg_data/refsol_zeta.npy"


def load_qg_field(path: str | None = None) -> np.ndarray:
    """field[T, 3, 129, 129] float32, unscaled (A5). Fails loudly if the cache from qg_inspect is missing."""
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `python -m src.probes.qg_inspect` first (reads the raw archive)")
    field = np.load(p)
    assert field.ndim == 4 and field.shape[1] == 3, f"unexpected QG array shape {field.shape}"
    return field.astype(np.float32, copy=False)
