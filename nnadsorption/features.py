# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np

R = 8.314

NMS = [
    "tau_resid",
    "NTU_0",
    "NTU_1",
    "Pe",
    "cf_0",
    "cf_1",
    "K_cap_0",
    "K_cap_1",
    "selet_B",
    "selet_q",
    "adT_0",
    "adT_1",
    "ratio_kL",
    "Bi_dp",
    "severidade",
    "NTU_wall",
]
N_FEAT = len(NMS)
FEATURE_NAMES = NMS

I_EB, I_RHOB, I_CPS = 18, 19, 20
I_VS, I_TIN, I_P, I_L, I_HW, I_LAM, I_DP, I_DM, I_DT = 21, 22, 23, 24, 25, 26, 27, 28, 29
I_Y0 = 30


def _col(X, c, p):
    base = c * 9
    idx = {
        "qm_ref": 0,
        "k2": 1,
        "B_ref": 2,
        "k4": 3,
        "n_ref": 4,
        "k6": 5,
        "kL": 6,
        "dH": 7,
        "Cpg": 8,
    }
    return X[:, base + idx[p]]


def _norm01(v, lo, hi, log=False):
    v = np.asarray(v, np.float64)
    if log:
        v = np.log(np.maximum(v, 1e-30))
        lo = np.log(max(lo, 1e-30))
        hi = np.log(max(hi, 1e-30))
    return np.clip((v - lo) / (hi - lo + 1e-12), 0.0, 1.0)


def severidade_regime(X):
    Bc1 = _col(X, 1, "B_ref")
    kLc1 = _col(X, 1, "kL")
    qmc0 = _col(X, 0, "qm_ref")
    k6c0 = _col(X, 0, "k6")
    P = X[:, I_P]
    vs = X[:, I_VS]
    L = X[:, I_L]
    NTU_c1 = kLc1 * L / np.maximum(vs, 1e-12)

    s = (
        0.30 * _norm01(Bc1, 1e-4, 1.0, log=True)
        + 0.15 * _norm01(kLc1, 0.01, 1.0, log=True)
        + 0.15 * _norm01(P, 1e5, 3e6)
        + 0.15 * _norm01(qmc0, 1.0, 15.0)
        + 0.15 * _norm01(-k6c0, -2200.0, 2200.0)
        + 0.10 * _norm01(NTU_c1, 0.0, 5.0)
    )
    return s.astype(np.float64)


def features_derivadas(X, logar=True):
    eb = X[:, I_EB]
    rho_b = X[:, I_RHOB]
    Cps = X[:, I_CPS]
    vs = X[:, I_VS]
    Tin = X[:, I_TIN]
    P = X[:, I_P]
    L = X[:, I_L]
    hw = X[:, I_HW]
    dp = X[:, I_DP]
    Dm = X[:, I_DM]
    Dt = X[:, I_DT]
    y0 = X[:, I_Y0]
    y = [y0, 1.0 - y0]

    qm = [_col(X, c, "qm_ref") for c in range(2)]
    B = [_col(X, c, "B_ref") for c in range(2)]
    kL = [_col(X, c, "kL") for c in range(2)]
    dH = [_col(X, c, "dH") for c in range(2)]
    Cpg = [_col(X, c, "Cpg") for c in range(2)]

    cf = [np.maximum(y[c] * P / (R * Tin), 1e-9) for c in range(2)]
    denom = 1.0 + B[0] * cf[0] + B[1] * cf[1]
    qstar = [qm[c] * B[c] * cf[c] / denom for c in range(2)]
    K_cap = [rho_b * qstar[c] / (eb * cf[c]) for c in range(2)]

    eps = 1e-12
    ct = np.maximum(P / (R * Tin), eps)
    Cpg_mist = y[0] * Cpg[0] + y[1] * Cpg[1]
    NTU_wall = (4.0 * hw * L / np.maximum(Dt, eps)) / np.maximum(vs * ct * Cpg_mist, eps)

    F = np.stack(
        [
            L * eb / np.maximum(vs, eps),
            kL[0] * L / np.maximum(vs, eps),
            kL[1] * L / np.maximum(vs, eps),
            vs * L / np.maximum(Dm, eps),
            cf[0],
            cf[1],
            np.maximum(K_cap[0], eps),
            np.maximum(K_cap[1], eps),
            np.maximum(B[1] / np.maximum(B[0], eps), eps),
            np.maximum((qm[1] * B[1]) / np.maximum(qm[0] * B[0], eps), eps),
            dH[0] / np.maximum(rho_b * Cps, eps),
            dH[1] / np.maximum(rho_b * Cps, eps),
            np.maximum(kL[1] / np.maximum(kL[0], eps), eps),
            vs * dp / np.maximum(Dm, eps),
            severidade_regime(X),
            np.maximum(NTU_wall, eps),
        ],
        axis=1,
    ).astype(np.float64)

    if logar:
        log_mask = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1], bool)
        F[:, log_mask] = np.log(np.maximum(F[:, log_mask], 1e-30))
    return F.astype(np.float32)


def X_enriquecido(X, logar=True):
    return np.concatenate([X, features_derivadas(X, logar=logar)], axis=1)


derived = features_derivadas
enrich = X_enriquecido
severidade = severidade_regime
