# -*- coding: utf-8 -*-
"""isotherm.py — Equilíbrio LRC e tempo estequiométrico tst.

Esta é a ÚNICA física que a biblioteca calcula em código (não é aprendida pela
rede). A rede prevê os tempos como razões sobre a âncora estequiométrica tst;
sem tst não há como desnormalizar tbreak/tsat para segundos.

A conta abaixo é a `tst_ancora` de `exemplo_inferencia.py`, escrita em lote.
Nenhum clamp extra: qualquer max/clip a mais aqui faria a lib divergir da
referência em casos de borda.

Isoterma LRC (extensão multicomponente de Sips), avaliada em pressões
PARCIAIS [atm] — não em concentração:

    q*_i = qm_i · B_i · p_i^n_i / (1 + Σ_j B_j · p_j^n_j)

com dependência de temperatura:
    qm_i = k1_i + k2_i·T
    B_i  = k3_i · exp(k4_i / T)      [1/atm]
    n_i  = k5_i + k6_i / T

Os valores de referência do contrato (qm_ref, B_ref, n_ref) são qm/B/n em
T = 298 K; os coeficientes k1, k3, k5 saem deles:
    k1 = qm_ref - k2·TREF
    k3 = B_ref · exp(-k4/TREF)
    k5 = n_ref - k6/TREF

Tempo estequiométrico:
    tst_i = (L/vs)·(eb + rho_b·q*_i,alim / c_i,alim)
    TF    = min(2·max_i(tst_i), 3600 s)
    tst   = TF/2       ← é este o valor com que as redes foram normalizadas
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from . import contract

R = 8.314           # J/mol·K
ATM = 101325.0      # Pa
TREF = 298.0        # K (referência das isotermas)
TF_FACTOR = 2.0     # TF = 2·tst (frente mais lenta)
TF_CAP = 3600.0     # s (mesmo cap do gravador do treino)


def coefs_from_ref(qm_ref, k2, B_ref, k4, n_ref, k6):
    """Reconstrói (k1, k3, k5) a partir dos valores de referência em TREF.

    Todos os argumentos podem ser escalares ou arrays. Retorna (k1, k3, k5).
    """
    qm_ref = np.asarray(qm_ref, float); k2 = np.asarray(k2, float)
    B_ref = np.asarray(B_ref, float); k4 = np.asarray(k4, float)
    n_ref = np.asarray(n_ref, float); k6 = np.asarray(k6, float)
    k1 = qm_ref - k2 * TREF
    k3 = B_ref * np.exp(-k4 / TREF)
    k5 = n_ref - k6 / TREF
    return k1, k3, k5


def qstar_batch(p_atm, T, k1, k2, k3, k4, k5, k6) -> np.ndarray:
    """LRC em lote. p_atm [N, n_comp] em atm; T [N] em K; k* [N, n_comp].

    Retorna q* [N, n_comp] em mol/kg.
    """
    p_atm = np.asarray(p_atm, float)
    T = np.asarray(T, float)[:, None]              # [N,1] para transmitir nas colunas
    qm = k1 + k2 * T
    B = k3 * np.exp(k4 / T)
    nn = k5 + k6 / T
    term = B * p_atm ** nn
    den = 1.0 + term.sum(axis=1, keepdims=True)
    return qm * term / den


def qstar(p_atm, T, k1, k2, k3, k4, k5, k6) -> np.ndarray:
    """LRC de uma linha. p_atm [n_comp] em atm, T escalar. Retorna q* [n_comp]."""
    p_atm = np.atleast_2d(np.asarray(p_atm, float))
    return qstar_batch(p_atm, np.atleast_1d(T),
                       np.atleast_2d(k1), np.atleast_2d(k2), np.atleast_2d(k3),
                       np.atleast_2d(k4), np.atleast_2d(k5), np.atleast_2d(k6))[0]


# Índice de cada coluna crua pelo nome, para ler a matriz X [N,31] sem contar
# posições na mão. A ordem é a do contrato — mudou lá, muda aqui junto.
_COL = {nome: i for i, nome in enumerate(contract.x_column_names())}


def stoichiometric_times_batch(X) -> Tuple[np.ndarray, np.ndarray]:
    """X [N, 31] → (tst_i [N, n_comp], TF [N]).

    Toda a física do tst sai daqui — a versão de uma linha só chama esta com
    N = 1, para não existirem duas contas do mesmo número.
    """
    X = np.atleast_2d(np.asarray(X, float))
    n = contract.NMAX

    def col(nome):
        return X[:, _COL[nome]]

    def por_componente(p):
        return np.stack([col("c%d_%s" % (c, p)) for c in range(n)], axis=1)

    qm_ref = por_componente("qm_ref")
    k2 = por_componente("k2")
    B_ref = por_componente("B_ref")
    k4 = por_componente("k4")
    n_ref = por_componente("n_ref")
    k6 = por_componente("k6")
    k1, k3, k5 = coefs_from_ref(qm_ref, k2, B_ref, k4, n_ref, k6)

    eb = col("eb"); rho_b = col("rho_b")
    vs = col("vs"); L = col("L"); Tin = col("Tin"); P = col("P")
    y0 = col("y0")
    y = np.stack([y0, 1.0 - y0], axis=1)           # [N,2]

    p_atm = y * (P / ATM)[:, None]                 # pressões parciais [atm]
    c_feed = y * (P / (R * Tin))[:, None]          # mol/m³ por componente

    qf = qstar_batch(p_atm, Tin, k1, k2, k3, k4, k5, k6)     # mol/kg no feed
    tst_i = (L / vs)[:, None] * (eb[:, None] + rho_b[:, None] * qf / c_feed)
    TF = np.minimum(TF_FACTOR * tst_i.max(axis=1), TF_CAP)
    return tst_i, TF


def stoichiometric_times(x_named: dict) -> Tuple[np.ndarray, float]:
    """Calcula tst_i por componente e TF a partir do dicionário de entrada cru.

    x_named deve conter as chaves do contrato (c0_*, c1_*, eb, rho_b, vs, L,
    Tin, P, y0, ...). Retorna (tst_i [n_comp], TF [s]).
    """
    x = contract.build_x_vector(x_named)
    tst_i, TF = stoichiometric_times_batch(x[None, :])
    return tst_i[0], float(TF[0])


def tst_ancora(x31) -> float:
    """Âncora temporal tst = TF/2 de um vetor X(31) cru.

    Mesma assinatura e mesmo número da `tst_ancora` de `exemplo_inferencia.py`.
    """
    _, TF = stoichiometric_times_batch(np.asarray(x31, float)[None, :])
    return float(TF[0]) / TF_FACTOR
