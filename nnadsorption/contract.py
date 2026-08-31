# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

NMAX = 2
NLAY = 1
TREF = 298.0

PARAM_COMP_NAMES = ["qm_ref", "k2", "B_ref", "k4", "n_ref", "k6", "kL", "dH", "Cpg"]
N_PARAM_COMP = len(PARAM_COMP_NAMES)
PROP_LAYER_NAMES = ["eb", "rho_b", "Cps"]
GLOB_NAMES = ["vs", "Tin", "P", "L", "hw", "lam", "dp", "Dm", "Dt"]
FEED_NAMES = ["y0"]

N_ISO = NLAY * NMAX * N_PARAM_COMP
N_PROP = NLAY * len(PROP_LAYER_NAMES)
N_GLOB = len(GLOB_NAMES)
N_FEED = len(FEED_NAMES)
X_DIM = N_ISO + N_PROP + N_GLOB + N_FEED


def x_column_names() -> List[str]:
    names: List[str] = []
    for c in range(NMAX):
        for p in PARAM_COMP_NAMES:
            names.append("c%d_%s" % (c, p))
    names += PROP_LAYER_NAMES
    names += GLOB_NAMES
    names += FEED_NAMES
    return names


def contract_column_names() -> List[str]:
    names: List[str] = []
    for c in range(NLAY):
        for i in range(NMAX):
            for p in PARAM_COMP_NAMES:
                names.append("L%d_c%d_%s" % (c, i, p))
    for c in range(NLAY):
        for p in PROP_LAYER_NAMES:
            names.append("L%d_%s" % (c, p))
    names += GLOB_NAMES
    names += FEED_NAMES
    return names


def log_x_idx() -> List[int]:
    bref, kl = [], []
    for c in range(NLAY):
        for i in range(NMAX):
            base = (c * NMAX + i) * N_PARAM_COMP
            bref.append(base + PARAM_COMP_NAMES.index("B_ref"))
            kl.append(base + PARAM_COMP_NAMES.index("kL"))
    return bref + kl


LOG_X_IDX = log_x_idx()

I_DP = N_ISO + N_PROP + GLOB_NAMES.index("dp")
I_DM = N_ISO + N_PROP + GLOB_NAMES.index("Dm")
I_DT = N_ISO + N_PROP + GLOB_NAMES.index("Dt")
I_Y0 = N_ISO + N_PROP + N_GLOB

X_RANGES = {
    "qm_ref": (1.0, 15.0),
    "k2": (-0.1, 0.0),
    "B_ref": (1e-4, 1.0),
    "k4": (0.0, 3200.0),
    "n_ref": (0.5, 1.5),
    "k6": (-2200.0, 2200.0),
    "kL": (0.01, 1.0),
    "dH": (5e3, 50e3),
    "Cpg": (25.0, 45.0),
    "eb": (0.30, 0.50),
    "rho_b": (400.0, 900.0),
    "Cps": (800.0, 1200.0),
    "vs": (0.001, 0.05),
    "Tin": (288.0, 323.0),
    "P": (1e5, 3e6),
    "L": (0.3, 1.5),
    "hw": (20.0, 100.0),
    "lam": (0.1, 0.8),
    "dp": (0.5e-3, 5e-3),
    "Dm": (5e-6, 3e-5),
    "Dt": (0.01, 0.06),
    "y0": (0.20, 0.75),
}


def _range_key(col_name: str) -> str:
    if col_name.startswith("c0_") or col_name.startswith("c1_"):
        return col_name[3:]
    return col_name


def build_x_vector(params: Dict[str, Any]) -> np.ndarray:
    out = []
    for c in range(NMAX):
        for p in PARAM_COMP_NAMES:
            flat_key = "c%d_%s" % (c, p)
            if flat_key in params:
                out.append(_as_float(params[flat_key]))
            elif p in params and _is_seq(params[p]):
                out.append(_as_float(params[p][c]))
            else:
                raise KeyError(
                    "Falta parâmetro do componente %d: '%s' "
                    "(esperado '%s' ou lista '%s')" % (c, p, flat_key, p)
                )
    for p in PROP_LAYER_NAMES + GLOB_NAMES + FEED_NAMES:
        if p not in params:
            raise KeyError("Falta parâmetro: '%s'" % p)
        out.append(_as_float(params[p]))
    return np.asarray(out, dtype=np.float64)


def build_x_matrix(params_list) -> np.ndarray:
    if len(params_list) == 0:
        raise ValueError("lote vazio: e preciso pelo menos um experimento")
    linhas = []
    for i, params in enumerate(params_list):
        try:
            linhas.append(build_x_vector(params))
        except (KeyError, TypeError, ValueError) as e:
            raise type(e)("linha %d: %s" % (i, e)) from e
    return np.stack(linhas, axis=0)


def validate_batch(X: np.ndarray) -> List[List[str]]:
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    names = x_column_names()
    warns: List[List[str]] = [[] for _ in range(X.shape[0])]
    for i, name in enumerate(names):
        key = _range_key(name)
        if key not in X_RANGES:
            continue
        lo, hi = X_RANGES[key]
        coluna = X[:, i]
        for linha in np.nonzero((coluna < lo) | (coluna > hi))[0]:
            warns[int(linha)].append(
                "%s = %.4g fora da faixa [%.4g, %.4g]" % (name, coluna[linha], lo, hi)
            )
    return warns


def validate(x: np.ndarray) -> List[str]:
    return validate_batch(np.asarray(x, dtype=np.float64)[None, :])[0]


def _as_float(v: Any) -> float:
    if isinstance(v, (int, float, np.number)):
        return float(v)
    if isinstance(v, str):
        return float(v.replace(",", ".").strip())
    raise TypeError("Valor inválido para número: %r" % (v,))


def _is_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple, np.ndarray))
