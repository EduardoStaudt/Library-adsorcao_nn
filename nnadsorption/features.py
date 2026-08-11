# -*- coding: utf-8 -*-
"""features.py — Enriquecimento de atributos (31 crus → atributos derivados).

A forma da curva não depende dos parâmetros crus isolados, mas de COMBINAÇÕES
adimensionais (grupos de transporte, capacidade, competição, efeito térmico).
Entregá-las prontas facilita o aprendizado. Este módulo replica exatamente a
Tabela 2 do artigo V3 (15 atributos derivados + índice de severidade).

╔══════════════════════════════════════════════════════════════════════════╗
║  SLOT A CONFIRMAR COM O ORIENTADOR                                          ║
║  Este módulo DEVE produzir os mesmos atributos, na mesma ordem, que o       ║
║  `features_XX.py` usado no treino da rede V3. A versão do repositório do    ║
║  artigo é de 28 params (2 comp × 8, sem Cpg/Dt) — NÃO serve para V3.        ║
║  Quando o `features` V3 (31 params) chegar, conferir campo a campo.         ║
║                                                                            ║
║  DIMENSÃO: o artigo diz "31 → 47 atributos: 15 derivados". 31+15 = 46,      ║
║  não 47. Falta 1 — provável: a severidade conta como 16º derivado, ou      ║
║  uma das 31 entra duplicada/transformada. NÃO fixar 47 no código: a        ║
║  dimensão real vem de meta['xmu'].shape do modelo de tempos.               ║
╚══════════════════════════════════════════════════════════════════════════╝

Índices das 31 colunas cruas (ver contract.x_column_names):
  comp c (0,1): base = c*9 → [qm_ref,k2,B_ref,k4,n_ref,k6,kL,dH,Cpg]
  leito: eb=18, rho_b=19, Cps=20
  op/geom: vs=21, Tin=22, P=23, L=24, Dt=25, hw=26, lam=27, dp=28, Dm=29
  feed: y0=30  (y1 = 1 - y0)
"""
from __future__ import annotations

import numpy as np

R = 8.314

# Nomes dos atributos derivados (Tabela 2 do artigo), na ordem de concatenação.
# A severidade é o último; se o modelo V3 a contar dentro dos "47", ela entra aqui.
FEATURE_NAMES = [
    "tau_res", "NTU_0", "NTU_1", "Pe", "Pe_p",
    "cf_0", "cf_1", "K_cap_0", "K_cap_1",
    "selet_B", "selet_q", "ratio_kL",
    "adT_0", "adT_1", "NTU_wall", "severidade",
]

_N_COMP = 2
_BASE = 9   # params por componente


def _col(X, c, p):
    idx = {"qm_ref": 0, "k2": 1, "B_ref": 2, "k4": 3, "n_ref": 4,
           "k6": 5, "kL": 6, "dH": 7, "Cpg": 8}
    return X[:, c * _BASE + idx[p]]


def _norm01(v, lo, hi, log=False):
    v = np.asarray(v, np.float64)
    if log:
        v = np.log(np.maximum(v, 1e-30))
        lo = np.log(max(lo, 1e-30)); hi = np.log(max(hi, 1e-30))
    return np.clip((v - lo) / (hi - lo + 1e-12), 0.0, 1.0)


def severidade(X):
    """Índice de severidade s ∈ [0,1] (Equação 8 do artigo). Determinístico,
    calculado só das entradas — mesmo módulo em treino e inferência.

        s = 0.30·B̂1 + 0.15·k̂L,1 + 0.15·P̂ + 0.15·q̂m,0 + 0.15·(1−k̂6,0) + 0.10·N̂TU1
    """
    Bc1 = _col(X, 1, "B_ref"); kLc1 = _col(X, 1, "kL")
    qmc0 = _col(X, 0, "qm_ref"); k6c0 = _col(X, 0, "k6")
    P = X[:, 23]; vs = X[:, 21]; L = X[:, 24]
    NTU_c1 = kLc1 * L / np.maximum(vs, 1e-12)
    s = (0.30 * _norm01(Bc1, 1e-4, 1.0, log=True)
         + 0.15 * _norm01(kLc1, 0.01, 1.0, log=True)
         + 0.15 * _norm01(P, 1e5, 3e6)
         + 0.15 * _norm01(qmc0, 1.0, 15.0)
         + 0.15 * _norm01(-k6c0, -2200.0, 2200.0)
         + 0.10 * _norm01(NTU_c1, 0.0, 5.0))
    return s.astype(np.float64)


def derived(X, logar=True):
    """X [N,31] → F [N, len(FEATURE_NAMES)]. Grupos adimensionais da Tabela 2.

    Atributos multiplicativos (faixa ampla) recebem log; adT, NTU_wall e
    severidade (já normalizados ou lineares) não recebem.
    """
    eb = X[:, 18]; rho_b = X[:, 19]; Cps = X[:, 20]
    vs = X[:, 21]; Tin = X[:, 22]; P = X[:, 23]; L = X[:, 24]
    Dt = X[:, 25]; hw = X[:, 26]; dp = X[:, 28]; Dm = X[:, 29]
    y0 = X[:, 30]; y = [y0, 1.0 - y0]

    qm = [_col(X, c, "qm_ref") for c in range(_N_COMP)]
    B = [_col(X, c, "B_ref") for c in range(_N_COMP)]
    kL = [_col(X, c, "kL") for c in range(_N_COMP)]
    dH = [_col(X, c, "dH") for c in range(_N_COMP)]
    Cpg = [_col(X, c, "Cpg") for c in range(_N_COMP)]

    eps = 1e-12
    cf = [np.maximum(y[c] * P / (R * Tin), 1e-9) for c in range(_N_COMP)]
    denom = 1.0 + B[0] * cf[0] + B[1] * cf[1]
    qstar = [qm[c] * B[c] * cf[c] / denom for c in range(_N_COMP)]
    K_cap = [rho_b * qstar[c] / (eb * cf[c]) for c in range(_N_COMP)]

    ct = P / (R * Tin)
    Cpg_mix = y[0] * Cpg[0] + y[1] * Cpg[1]
    NTU_wall = 4.0 * hw * L / np.maximum(Dt, eps) / np.maximum(vs * ct * Cpg_mix, eps)

    F = np.stack([
        eb * L / np.maximum(vs, eps),                       # tau_res
        kL[0] * L / np.maximum(vs, eps),                    # NTU_0
        kL[1] * L / np.maximum(vs, eps),                    # NTU_1
        vs * L / np.maximum(Dm, eps),                       # Pe (axial)
        vs * dp / np.maximum(Dm, eps),                      # Pe_p (partícula)
        cf[0], cf[1],                                       # cf_0, cf_1
        np.maximum(K_cap[0], eps), np.maximum(K_cap[1], eps),
        np.maximum(B[1] / np.maximum(B[0], eps), eps),      # selet_B
        np.maximum((qm[1] * B[1]) / np.maximum(qm[0] * B[0], eps), eps),  # selet_q
        np.maximum(kL[1] / np.maximum(kL[0], eps), eps),    # ratio_kL
        dH[0] / np.maximum(rho_b * Cps, eps),               # adT_0
        dH[1] / np.maximum(rho_b * Cps, eps),               # adT_1
        NTU_wall,                                           # NTU_wall
        severidade(X),                                      # severidade [0,1]
    ], axis=1).astype(np.float64)

    if logar:
        # 1 = recebe log (multiplicativo), 0 = não (linear ou já [0,1])
        log_mask = np.array(
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], bool
        )
        F[:, log_mask] = np.log(np.maximum(F[:, log_mask], 1e-30))
    return F.astype(np.float64)


def enrich(X, logar=True):
    """Concatena X(31) + derived → [N, 31 + n_features]."""
    return np.concatenate([X, derived(X, logar=logar)], axis=1)