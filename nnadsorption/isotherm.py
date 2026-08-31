# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Tuple

import numpy as np

from . import contract

R = 8.314
ATM = 101325.0
TREF = 298.0
TF_FACTOR = 2.0
TF_CAP = 3600.0


def coefs_from_ref(qm_ref, k2, B_ref, k4, n_ref, k6):
    qm_ref = np.asarray(qm_ref, float); k2 = np.asarray(k2, float)
    B_ref = np.asarray(B_ref, float); k4 = np.asarray(k4, float)
    n_ref = np.asarray(n_ref, float); k6 = np.asarray(k6, float)
    k1 = qm_ref - k2 * TREF
    k3 = B_ref * np.exp(-k4 / TREF)
    k5 = n_ref - k6 / TREF
    return k1, k3, k5


def qstar_batch(p_atm, T, k1, k2, k3, k4, k5, k6) -> np.ndarray:
    p_atm = np.asarray(p_atm, float)
    T = np.asarray(T, float)[:, None]
    qm = k1 + k2 * T
    B = k3 * np.exp(k4 / T)
    nn = k5 + k6 / T
    term = B * p_atm ** nn
    den = 1.0 + term.sum(axis=1, keepdims=True)
    return qm * term / den


def qstar(p_atm, T, k1, k2, k3, k4, k5, k6) -> np.ndarray:
    p_atm = np.atleast_2d(np.asarray(p_atm, float))
    return qstar_batch(p_atm, np.atleast_1d(T),
                       np.atleast_2d(k1), np.atleast_2d(k2), np.atleast_2d(k3),
                       np.atleast_2d(k4), np.atleast_2d(k5), np.atleast_2d(k6))[0]


_COL = {nome: i for i, nome in enumerate(contract.x_column_names())}


def stoichiometric_times_batch(X) -> Tuple[np.ndarray, np.ndarray]:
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
    y = np.stack([y0, 1.0 - y0], axis=1)

    p_atm = y * (P / ATM)[:, None]
    c_feed = y * (P / (R * Tin))[:, None]

    qf = qstar_batch(p_atm, Tin, k1, k2, k3, k4, k5, k6)
    tst_i = (L / vs)[:, None] * (eb[:, None] + rho_b[:, None] * qf / c_feed)
    TF = np.minimum(TF_FACTOR * tst_i.max(axis=1), TF_CAP)
    return tst_i, TF


def stoichiometric_times(x_named: dict) -> Tuple[np.ndarray, float]:
    x = contract.build_x_vector(x_named)
    tst_i, TF = stoichiometric_times_batch(x[None, :])
    return tst_i[0], float(TF[0])


def tst_ancora(x31) -> float:
    _, TF = stoichiometric_times_batch(np.asarray(x31, float)[None, :])
    return float(TF[0]) / TF_FACTOR
