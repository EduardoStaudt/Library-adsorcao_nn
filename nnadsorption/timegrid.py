# -*- coding: utf-8 -*-
"""timegrid.py — Reconstrução do eixo de tempo real a partir da grade τ.

A rede de forma devolve M=100 pontos numa grade normalizada τ ∈ [0,1] (fração
de TF). Para virar uma curva de ruptura em segundos, é preciso mapear cada
ponto τ_j para um tempo real t_j, usando os tempos previstos (tb, ts, TF).

╔══════════════════════════════════════════════════════════════════════════╗
║  SLOT A CONFIRMAR COM O ORIENTADOR (algoritmo exato)                        ║
║  O artigo diz que a grade τ é NÃO-UNIFORME, mais densa na zona de           ║
║  transferência de massa, e "reconstruída a partir dos tempos previstos".    ║
║  A fórmula exata do posicionamento dos 100 pontos NÃO está no texto.        ║
║  A função abaixo é uma reconstrução PLAUSÍVEL (concentra pontos entre       ║
║  tb e ts); precisa ser trocada pela grade real do preprocessamento do       ║
║  treino, senão a forma sai certa mas o eixo-x fica deslocado.               ║
╚══════════════════════════════════════════════════════════════════════════╝

Assim que o orientador mandar o módulo/descrição da grade de treino, substituir
APENAS `tau_grid` — o resto (map para segundos, montagem da curva) já está certo.
"""
from __future__ import annotations

import numpy as np


def tau_grid(M: int, tb_frac: float, ts_frac: float,
             margin: float = 0.05,
             frac_pre: float = 0.10,
             frac_zone: float = 0.70,
             frac_post: float = 0.20) -> np.ndarray:
    """Grade τ ∈ [0,1] não-uniforme com M pontos (PLACEHOLDER — ver aviso acima).

    tb_frac, ts_frac : tb/TF e ts/TF (frações do horizonte).
    Distribui os M pontos em 3 blocos:
      - platô pré-ruptura   [0, tb_frac - margin)        → frac_pre dos pontos
      - zona de transferência [tb_frac - margin, ts_frac] → frac_zone (densa)
      - platô pós-saturação  (ts_frac, 1]                → frac_post

    Reconstrução plausível; a grade real do treino tem prioridade.
    """
    a = max(0.0, min(tb_frac - margin, 1.0))
    b = max(a, min(ts_frac, 1.0))

    n_pre = max(1, int(round(M * frac_pre)))
    n_post = max(1, int(round(M * frac_post)))
    n_zone = M - n_pre - n_post
    if n_zone < 1:
        n_zone = 1
        n_post = max(1, M - n_pre - n_zone)

    g_pre = np.linspace(0.0, a, n_pre, endpoint=False)
    g_zone = np.linspace(a, b, n_zone, endpoint=False)
    g_post = np.linspace(b, 1.0, n_post, endpoint=True)
    grid = np.concatenate([g_pre, g_zone, g_post])

    # garante exatamente M pontos monotônicos em [0,1]
    grid = np.clip(grid, 0.0, 1.0)
    if len(grid) != M:
        grid = np.interp(np.linspace(0, 1, M), np.linspace(0, 1, len(grid)), grid)
    return np.sort(grid)


def build_time_axis(M: int, tb: float, ts: float, TF: float) -> np.ndarray:
    """Retorna o vetor de tempos reais [s], comprimento M, para os pontos da rede.

    Usa tau_grid (frações de TF) e multiplica por TF.
    """
    tb_frac = float(np.clip(tb / TF, 0.0, 1.0)) if TF > 0 else 0.0
    ts_frac = float(np.clip(ts / TF, 0.0, 1.0)) if TF > 0 else 1.0
    tau = tau_grid(M, tb_frac, ts_frac)
    return tau * TF