# -*- coding: utf-8 -*-
"""timegrid.py — Malha τ e reconstrução do eixo de tempo real.

A rede de forma devolve M=100 pontos numa malha normalizada τ ∈ [0,1] (fração
de TF). Os pontos NÃO são igualmente espaçados: a malha é a mesma que o
gravador do treino usou, concentrada na zona de transferência de massa.

Regra (`grid_tau`, cópia literal de `exemplo_inferencia.py`):
  - 10% dos pontos até tb/TF - 0,05  (platô pré-ruptura)
  - 70% na zona densa, até ts/TF     (frente de transferência)
  - 20% até 1                        (platô pós-saturação)

O tempo real é `tau * TF`, com TF = 2·tst.
"""
from __future__ import annotations

import numpy as np


def grid_tau(tb_f, ts_f, M: int = 100, frac_densa: float = 0.70,
             margem: float = 0.05) -> np.ndarray:
    """Malha tau em [0,1]: 10% ate tb_f-margem, 70% na zona densa, 20% depois."""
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
    """Vetor de tempos reais [s], comprimento M, para os pontos da rede.

    É `grid_tau(tb/TF, ts/TF) * TF` — a malha em frações de TF, esticada para
    segundos.
    """
    if TF <= 0:
        return np.zeros(M)
    return grid_tau(tb / TF, ts / TF, M=M) * TF
