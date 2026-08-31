# -*- coding: utf-8 -*-
"""contract.py — Contrato de entrada da vertente v22 (31 parâmetros, binário/1 leito).

Fonte única da ORDEM das 31 colunas cruas e das FAIXAS de validação. A ordem,
os nomes e as faixas abaixo são cópia fiel do `contrato_io_22.py` do orientador
— é o mesmo contrato com que os `.onnx` foram treinados. Trocar a ordem aqui
quebra a inferência silenciosamente (a rede recebe números plausíveis nas
posições erradas e devolve uma curva errada sem erro nenhum).

Estrutura das 31 entradas:
  - 2 componentes × 9 params  = 18  [qm_ref, k2, B_ref, k4, n_ref, k6, kL, dH, Cpg]
  - leito/adsorvente          = 3   [eb, rho_b, Cps]
  - operação/geometria        = 9   [vs, Tin, P, L, hw, lam, dp, Dm, Dt]
  - alimentação               = 1   [y0]   (y1 = 1 - y0)

ATENÇÃO: `Dt` é a ÚLTIMA global (índice 29), não a quinta. Uma versão anterior
desta biblioteca supunha `vs, Tin, P, L, Dt, hw, lam, dp, Dm` — estava errado.

O componente 0 é o carreador; o componente 1 é a frente que avança. Essa
ordenação é feita pelo sampler no treino; na inferência assume-se que o
usuário já entrega comp0 = carreador.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

# --- dimensões estruturais (contrato_io_22) ---
NMAX = 2                                  # componentes
NLAY = 1                                  # camadas de leito
TREF = 298.0                              # K (referência das isotermas)

PARAM_COMP_NAMES = ["qm_ref", "k2", "B_ref", "k4", "n_ref", "k6", "kL", "dH", "Cpg"]
N_PARAM_COMP = len(PARAM_COMP_NAMES)      # 9 por (camada, componente)
PROP_LAYER_NAMES = ["eb", "rho_b", "Cps"]                              # 3 por camada
GLOB_NAMES = ["vs", "Tin", "P", "L", "hw", "lam", "dp", "Dm", "Dt"]    # 9
FEED_NAMES = ["y0"]                                                    # 1 (y1 = 1 - y0)

N_ISO = NLAY * NMAX * N_PARAM_COMP        # 18
N_PROP = NLAY * len(PROP_LAYER_NAMES)     # 3
N_GLOB = len(GLOB_NAMES)                  # 9
N_FEED = len(FEED_NAMES)                  # 1
X_DIM = N_ISO + N_PROP + N_GLOB + N_FEED  # 31


def x_column_names() -> List[str]:
    """Nomes das 31 colunas cruas, na ordem exata do vetor X.

    Como NLAY = 1, o prefixo de camada do contrato do orientador ('L0_') é
    omitido: 'c0_qm_ref' aqui é 'L0_c0_qm_ref' lá. A ORDEM é a mesma.
    """
    names: List[str] = []
    for c in range(NMAX):
        for p in PARAM_COMP_NAMES:
            names.append("c%d_%s" % (c, p))
    names += PROP_LAYER_NAMES
    names += GLOB_NAMES
    names += FEED_NAMES
    return names


def contract_column_names() -> List[str]:
    """Nomes das colunas na notação literal do `contrato_io_22.x_column_names()`."""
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
    """Índices de X amostrados em escala log (B_ref e kL de cada componente).

    Cópia de `contrato_io_22.log_x_idx()` — inclusive a ordem (todos os B_ref,
    depois todos os kL), que é a que o treino usou.
    """
    bref, kl = [], []
    for c in range(NLAY):
        for i in range(NMAX):
            base = (c * NMAX + i) * N_PARAM_COMP
            bref.append(base + PARAM_COMP_NAMES.index("B_ref"))
            kl.append(base + PARAM_COMP_NAMES.index("kL"))
    return bref + kl


LOG_X_IDX = log_x_idx()   # [2, 11, 6, 15]

# Índices úteis (as globais começam em N_ISO + N_PROP = 21).
I_DP = N_ISO + N_PROP + GLOB_NAMES.index("dp")   # 27
I_DM = N_ISO + N_PROP + GLOB_NAMES.index("Dm")   # 28
I_DT = N_ISO + N_PROP + GLOB_NAMES.index("Dt")   # 29
I_Y0 = N_ISO + N_PROP + N_GLOB                   # 30

# Faixas de treino por coluna física (contrato_io_22.X_RANGES). Usadas para
# avisar quando a entrada sai do domínio em que a rede foi treinada.
X_RANGES = {
    "qm_ref": (1.0, 15.0),
    "k2": (-0.1, 0.0),
    "B_ref": (1e-4, 1.0),
    "k4": (0.0, 3200.0),
    "n_ref": (0.5, 1.5),
    "k6": (-2200.0, 2200.0),
    "kL": (0.01, 1.0),
    "dH": (5e3, 50e3),
    "Cpg": (25.0, 45.0),        # J/(mol.K), por componente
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
    "Dt": (0.01, 0.06),         # m; com L >= 0.3 garante L/Dt >= 5
    "y0": (0.20, 0.75),         # faixa do sampler (não está em contrato_io_22)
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
