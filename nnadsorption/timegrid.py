# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np


def grid_tau(tb_f, ts_f, M: int = 100, frac_densa: float = 0.70,
             margem: float = 0.05) -> np.ndarray:
    t0 = max(0.0, tb_f - margem)
    t1 = min(max(ts_f if np.isfinite(ts_f) else 1.0, t0 + 1e-3), 1.0)
    n_densa = int(round(frac_densa * M))
    n_pre = max(2, int(0.10 * M))
    n_pos = M - n_densa - n_pre
    if n_pos < 0:
        n_densa += n_pos
        n_pos = 0
    pre = np.linspace(0.0, t0, n_pre, endpoint=False)
    densa = np.linspace(t0, t1, n_densa, endpoint=(n_pos == 0))
    pos = np.linspace(t1, 1.0, n_pos + 1)[1:] if n_pos > 0 else np.array([])
    tau = np.clip(np.sort(np.concatenate([pre, densa, pos])), 0.0, 1.0)
    return tau if len(tau) == M else np.linspace(0, 1, M)


def build_time_axis(M: int, tb: float, ts: float, TF: float) -> np.ndarray:
    if TF <= 0:
        return np.zeros(M)
    return grid_tau(tb / TF, ts / TF, M=M) * TF
