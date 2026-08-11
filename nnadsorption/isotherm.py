# -*- coding: utf-8 -*-
"""isotherm.py — Equilíbrio LRC e tempo estequiométrico tst.

Esta é a ÚNICA física que a biblioteca calcula em código (não é aprendida pela
rede). A rede prevê os tempos como razões sobre a âncora estequiométrica tst;
sem tst não há como desnormalizar tbreak/tsat para segundos.

Isoterma LRC (Loading Ratio Correlation, extensão multicomponente de Sips),
Equações (5)-(6) do artigo, avaliada em pressões parciais [atm]:

    q*_i = qm_i · B_i · p_i^n_i / (1 + Σ_j B_j · p_j^n_j)

com dependência de temperatura:
    qm_i = k1_i + k2_i·T
    B_i  = k3_i · exp(k4_i / T)      [1/atm]
    n_i  = k5_i + k6_i / T

Os valores de referência do contrato (qm_ref, B_ref, n_ref) são qm/B/n avaliados
em T=298 K. Para reconstruir os coeficientes k1,k3,k5 a partir dos de referência:
    k1 = qm_ref - k2·TREF
    k3 = B_ref / exp(k4/TREF)
    k5 = n_ref - k6/TREF

Tempo estequiométrico (Equação 7):
    tst_i = (L/vs)·(eb + rho_b·q*_i,alim / c_i,alim)
    TF    = 2·max_i(tst_i),  limitado a 3600 s
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

R = 8.314           # J/mol·K
ATM = 101325.0      # Pa
TREF = 298.0        # K
TF_FACTOR = 2.0     # TF = 2·tst (frente mais lenta)
TF_CAP = 3600.0     # s


def coefs_from_ref(qm_ref, k2, B_ref, k4, n_ref, k6):
    """Reconstrói (k1, k3, k5) a partir dos valores de referência em TREF.

    Todos os argumentos podem ser escalares ou arrays [n_comp].
    Retorna (k1, k3, k5) no mesmo formato.
    """
    qm_ref = np.asarray(qm_ref, float); k2 = np.asarray(k2, float)
    B_ref = np.asarray(B_ref, float); k4 = np.asarray(k4, float)
    n_ref = np.asarray(n_ref, float); k6 = np.asarray(k6, float)
    k1 = qm_ref - k2 * TREF
    k3 = B_ref / np.exp(k4 / TREF)
    k5 = n_ref - k6 / TREF
    return k1, k3, k5


def qstar(c, T, k1, k2, k3, k4, k5, k6) -> np.ndarray:
    """Carga de equilíbrio q* pela LRC. Vetorizado em componentes.

    c : concentrações [mol/m³], array [n_comp]
    T : temperatura [K], escalar
    k1..k6 : coeficientes LRC, arrays [n_comp]
    Retorna q* [mol/kg], array [n_comp].
    """
    c = np.asarray(c, float)
    qm = np.maximum(k1 + k2 * T, 1e-6)
    B = k3 * np.exp(k4 / T)
    nn = np.clip(k5 + k6 / T, 0.3, 3.0)
    p = np.maximum(c * R * T / ATM, 0.0)          # pressão parcial [atm]
    term = B * np.power(np.maximum(p, 1e-12), nn)
    den = 1.0 + term.sum()
    return qm * term / den


def stoichiometric_times(x_named: dict) -> Tuple[np.ndarray, float]:
    """Calcula tst_i por componente e TF a partir do dicionário de entrada cru.

    x_named deve conter (chaves do contrato, já como floats):
      c0_*, c1_* (params por componente), eb, rho_b, vs, L, Tin, P, y0.

    Retorna (tst_i [n_comp], TF [s]).
    """
    n = 2
    # coleta coeficientes por componente
    qm_ref = np.array([x_named["c%d_qm_ref" % c] for c in range(n)])
    k2 = np.array([x_named["c%d_k2" % c] for c in range(n)])
    B_ref = np.array([x_named["c%d_B_ref" % c] for c in range(n)])
    k4 = np.array([x_named["c%d_k4" % c] for c in range(n)])
    n_ref = np.array([x_named["c%d_n_ref" % c] for c in range(n)])
    k6 = np.array([x_named["c%d_k6" % c] for c in range(n)])
    k1, k3, k5 = coefs_from_ref(qm_ref, k2, B_ref, k4, n_ref, k6)

    eb = x_named["eb"]; rho_b = x_named["rho_b"]
    vs = x_named["vs"]; L = x_named["L"]; Tin = x_named["Tin"]; P = x_named["P"]
    y0 = x_named["y0"]
    y = np.array([y0, 1.0 - y0])

    c_tot = P / (R * Tin)          # mol/m³
    cfeed = y * c_tot              # mol/m³ por componente

    qf = qstar(cfeed, Tin, k1, k2, k3, k4, k5, k6)     # mol/kg no feed
    tst_i = (L / vs) * (eb + rho_b * qf / np.maximum(cfeed, 1e-9))
    TF = TF_FACTOR * float(tst_i.max())
    if TF > TF_CAP:
        TF = TF_CAP
    return tst_i, TF