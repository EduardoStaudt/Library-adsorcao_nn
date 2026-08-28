# -*- coding: utf-8 -*-
"""contract.py — Contrato de entrada da rede V3 (31 parâmetros, binário/1 leito).

Fonte única da ORDEM das 31 colunas cruas de entrada e das FAIXAS de validação.
A rede foi treinada esperando o vetor X exatamente nesta ordem; qualquer front
(Flutter, API, script) monta o dicionário e este módulo o converte no vetor certo.

Estrutura das 31 entradas (ver Tabela 1 do artigo V3):
  - 2 componentes × 9 params  = 18
        [qm_ref, k2, B_ref, k4, n_ref, k6, kL, dH, Cpg]  (por componente)
  - leito/adsorvente          = 3   [eb, rho_b, Cps]
  - operação/geometria        = 9   [vs, Tin, P, L, Dt, hw, lam, dp, Dm]
  - alimentação               = 1   [y0]   (y1 = 1 - y0)

Diferença vs. versão antiga (28 params):
  + Cpg por componente (antes fixo em ~30 J/mol·K)
  + Dt (diâmetro interno da coluna) como variável de operação (antes fixo 0,037 m)

O componente 0 é o carreador (menor B_ref); componente 1 é a frente que avança.
Essa ordenação é feita pelo sampler no treino; na inferência assume-se que o
usuário já entrega comp0 = carreador.

IMPORTANTE: este contrato deve casar EXATAMENTE com o que o modelo V3 foi
treinado. Confirmar contra o `contrato_io` do orientador quando os artefatos
V3 chegarem. As faixas abaixo são as da Tabela 1 do artigo.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

# --- dimensões estruturais ---
NMAX = 2                                  # componentes
NLAY = 1                                  # camadas de leito
TREF = 298.0                              # K (referência das isotermas)

PARAM_COMP_NAMES = ["qm_ref", "k2", "B_ref", "k4", "n_ref", "k6", "kL", "dH", "Cpg"]
N_PARAM_COMP = len(PARAM_COMP_NAMES)      # 9 por componente
PROP_LAYER_NAMES = ["eb", "rho_b", "Cps"]        # 3
GLOB_NAMES = ["vs", "Tin", "P", "L", "Dt", "hw", "lam", "dp", "Dm"]   # 9
FEED_NAMES = ["y0"]                                # 1 (y1 = 1 - y0)

N_ISO = NLAY * NMAX * N_PARAM_COMP        # 18
N_PROP = NLAY * len(PROP_LAYER_NAMES)     # 3
N_GLOB = len(GLOB_NAMES)                  # 9
N_FEED = len(FEED_NAMES)                  # 1
X_DIM = N_ISO + N_PROP + N_GLOB + N_FEED  # 31


def x_column_names() -> List[str]:
    """Nomes das 31 colunas cruas, na ordem exata do vetor X."""
    names: List[str] = []
    for c in range(NMAX):
        for p in PARAM_COMP_NAMES:
            names.append("c%d_%s" % (c, p))
    names += PROP_LAYER_NAMES
    names += GLOB_NAMES
    names += FEED_NAMES
    return names


# Índices das colunas amostradas em escala log (precisam de log antes do z-score).
# B_ref e kL de cada componente. dp e Dm globais também são log no artigo, mas
# a lista abaixo replica o LOG_X_IDX do treino; o valor definitivo vem do meta.npz.
def _log_x_idx() -> List[int]:
    idx = []
    for c in range(NMAX):
        base = c * N_PARAM_COMP
        idx.append(base + PARAM_COMP_NAMES.index("B_ref"))
        idx.append(base + PARAM_COMP_NAMES.index("kL"))
    # globais dp, Dm
    g0 = N_ISO + N_PROP
    idx.append(g0 + GLOB_NAMES.index("dp"))
    idx.append(g0 + GLOB_NAMES.index("Dm"))
    return sorted(idx)


LOG_X_IDX = _log_x_idx()

# Faixas de treino (Tabela 1 do artigo V3), indexadas por tipo de parâmetro.
# Usadas para validar entradas do usuário antes de rodar a rede.
X_RANGES = {
    "qm_ref": (1.0, 15.0), "k2": (-0.1, 0.0), "B_ref": (1e-4, 1.0),
    "k4": (0.0, 3200.0), "n_ref": (0.5, 1.5), "k6": (-2200.0, 2200.0),
    "kL": (0.01, 1.0), "dH": (5e3, 50e3), "Cpg": (25.0, 45.0),
    "eb": (0.30, 0.50), "rho_b": (400.0, 900.0), "Cps": (800.0, 1200.0),
    "vs": (0.001, 0.05), "Tin": (288.0, 323.0), "P": (1e5, 3e6),
    "L": (0.3, 1.5), "Dt": (0.01, 0.06), "hw": (20.0, 100.0),
    "lam": (0.1, 0.8), "dp": (0.5e-3, 5e-3), "Dm": (5e-6, 3e-5),
    "y0": (0.20, 0.75),
}


def _range_key(col_name: str) -> str:
    """Mapeia nome de coluna ('c0_qm_ref', 'vs', 'y0') para a chave de X_RANGES."""
    if col_name.startswith("c0_") or col_name.startswith("c1_"):
        return col_name[3:]
    return col_name


def build_x_vector(params: Dict[str, Any]) -> np.ndarray:
    """Monta o vetor X(31) a partir de um dicionário de entradas.

    Aceita duas convenções de chave para params por componente:
      - achatada: 'c0_qm_ref', 'c1_B_ref', ...
      - por listas: params['qm_ref'] = [comp0, comp1], ...
    Globais e leito são escalares: params['vs'], params['eb'], etc.
    """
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
    """Empilha N dicionarios de entrada numa matriz X [N, 31].

    E a porta de entrada do modo lote: uma unica matriz alimenta uma unica
    chamada de rede. O indice da linha entra na mensagem de erro porque num
    lote de mil linhas saber "falta 'vs'" sem saber ONDE nao ajuda ninguem.
    """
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
    """Confere X [N, 31] contra X_RANGES. Retorna uma lista de avisos por linha.

    Fora da faixa nao e erro: o pesquisador pode querer explorar alem do
    dominio de treino. So marca.
    """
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
    """Confere cada coluna contra X_RANGES. Retorna lista de avisos (vazia = ok)."""
    return validate_batch(np.asarray(x, dtype=np.float64)[None, :])[0]


def _as_float(v: Any) -> float:
    if isinstance(v, (int, float, np.number)):
        return float(v)
    if isinstance(v, str):
        return float(v.replace(",", ".").strip())
    raise TypeError("Valor inválido para número: %r" % (v,))


def _is_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple, np.ndarray))