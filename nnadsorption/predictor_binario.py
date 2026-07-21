# -*- coding: utf-8 -*-
"""predictor_binario.py — ESQUELETO do modelo binário (não-isotérmico, 2 componentes).

⚠️ NÃO ESTÁ EM PRODUÇÃO. As redes treinadas ainda NÃO existem. Este arquivo é
aditivo e não toca em `predictor.py`, `plots.py`, `exporters.py` nem no
`__init__.py` — o app atual (1 espécie, perfis espaciais) continua intacto.

Objetivo: deixar o terreno pronto para plugar os artefatos rapidamente quando o
treino ficar pronto. Ver `docs/design_modelo_binario.md`.

Diferença fundamental para o modelo atual: a saída é no TEMPO (curva na saída da
coluna), não no espaço. Não existe mais perfil ao longo do leito nem `q(z)`.

O que já está implementado de verdade (fórmulas conhecidas):
    - `_calcular_isoterma_sips`
    - `_calcular_tempo_estequiometrico`
    - `_rotear_regime`
    - `_rotear_severidade`

O que fica como `NotImplementedError` explícito (fórmulas NÃO especificadas —
NÃO INVENTAR): enriquecimento 28→43, grade de tempo não-uniforme, reconstrução
do eixo de tempo real, e o próprio `predict`. Ver seção 6 do design.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


# Pasta onde ficarão os 6 .keras + scalers + meta do modelo binário.
BINARY_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts_binario"

# Temperatura de referência em que qm_ref, Bref e nref são avaliados.
T_REF = 298.0  # K

# --------------------------------------------------------------------------- #
# Contrato de entrada: os 28 inputs físicos brutos, em blocos legíveis.
# --------------------------------------------------------------------------- #

# Bloco A — isoterma/cinética, POR COMPONENTE (8 campos). Na entrada real cada
# um vem com sufixo _1 e _2 (ex.: qm_ref_1, qm_ref_2).
COMPONENT_FIELDS: List[str] = [
    "qm_ref",  # mol/kg        [1,0 – 15,0]        (= k1 da isoterma de Sips)
    "k2",      # mol/kg/K      [−0,1 – 0,0]
    "Bref",    # atm^-n        [1e-4 – 1,0 log]    (= k3; Bref menor = carreador)
    "k4",      # K             [0 – 3200]
    "nref",    # —             [0,5 – 1,5]         (= k5)
    "k6",      # K             [−2200 – 2200]
    "kL",      # s^-1          [0,01 – 1,0 log]
    "dH",      # kJ/mol        [5 – 50]
]

# Bloco B — leito (3 campos).
BED_FIELDS: List[str] = [
    "eps_b",   # —        [0,30 – 0,50]
    "rho_b",   # kg/m³    [400 – 900]
    "cp_s",    # J/kg/K   [800 – 1200]
]

# Bloco C — operação/geometria (8 campos).
OPERATION_FIELDS: List[str] = [
    "vs",         # m/s      [0,001 – 0,05]
    "T_in",       # K        [288 – 323]
    "P",          # MPa      [0,1 – 3,0]
    "L",          # m        [0,3 – 1,5]
    "hw",         # W/m²/K   [20 – 100]
    "lambda_ax",  # W/m/K    [0,1 – 0,8]
    "dp",         # mm       [0,5 – 5,0]
    "Dm",         # m²/s     [5e-6 – 3e-5]
]

# Bloco D — composição (1 campo). y0 = fração molar do carreador; roteia o regime.
COMPOSITION_FIELDS: List[str] = [
    "y0",  # —   [0,20 – 0,75]
]

# Ordem exata das 28 colunas de entrada: A(_1), A(_2), B, C, D.
INPUT_COLS: List[str] = (
    [f"{f}_1" for f in COMPONENT_FIELDS]
    + [f"{f}_2" for f in COMPONENT_FIELDS]
    + BED_FIELDS
    + OPERATION_FIELDS
    + COMPOSITION_FIELDS
)
assert len(INPUT_COLS) == 28, f"esperado 28 inputs, montado {len(INPUT_COLS)}"

# --------------------------------------------------------------------------- #
# Limites de roteamento (thresholds conhecidos do design).
# --------------------------------------------------------------------------- #
REGIME_MINORITARIO = (0.20, 0.50)   # [0,20 ; 0,50)
REGIME_DOMINANTE = (0.50, 0.75)     # [0,50 ; 0,75]

SEVERIDADE_2A = (0.0, 0.5)          # [0 ; 0,5)  → rede 2a
SEVERIDADE_2B = (0.5, 0.7)          # [0,5 ; 0,7) → rede 2b
# severidade >= 0,7 → fora do domínio (rejeitar)

# Janela de tempo máxima (passo 6 do pipeline).
T_F_MAX = 3600.0  # s

# Constante universal dos gases (relação de gás ideal usada em predict).
R_GAS = 8.314462618  # J/mol/K


class BinaryAdsorptionPredictor:
    """ESQUELETO do preditor binário. Não instanciável até os artefatos existirem.

    A ordem dos métodos segue o pipeline de inferência do design (seção 3).
    Os métodos de fórmula conhecida estão implementados; os demais levantam
    `NotImplementedError` de propósito — NÃO colocar placeholder.
    """

    INPUT_COLS = INPUT_COLS

    def __init__(self, artifacts_dir: Optional[Path] = None) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else BINARY_ARTIFACTS_DIR
        # As 6 redes treinadas ainda NÃO existem. Enquanto não houver artefatos
        # (.keras, scalers, meta), instanciar é um erro — não há o que carregar.
        raise NotImplementedError(
            "BinaryAdsorptionPredictor ainda não pode ser instanciado: as 6 redes "
            "da cascata (rede 1 + 2a + 2b, por regime) ainda não foram treinadas. "
            f"Aguardando artefatos em '{self.artifacts_dir}'. "
            "Ver 'Artefatos que vamos precisar' em docs/design_modelo_binario.md."
        )

    # ------------------------------------------------------------------ #
    # Isoterma de Sips multicomponente — fórmula CONHECIDA (implementada).
    # ------------------------------------------------------------------ #
    @staticmethod
    def _calcular_isoterma_sips(
        p_parciais: np.ndarray,
        T: float,
        qm_ref: np.ndarray,
        k2: np.ndarray,
        Bref: np.ndarray,
        k4: np.ndarray,
        nref: np.ndarray,
        k6: np.ndarray,
    ) -> np.ndarray:
        """q*_i (mol/kg) para cada componente, isoterma de Sips multicomponente.

            q*_i = (qm_i * B_i * p_i^n_i) / (1 + Σ_j B_j * p_j^n_j)
            qm_i = qm_ref_i + k2_i * T
            B_i  = Bref_i * exp(k4_i / T)
            n_i  = nref_i + k6_i / T

        Todos os parâmetros por componente são arrays de mesmo tamanho. `p_parciais`
        são as pressões parciais na mesma unidade em que Bref está definido (atm^-n).
        """
        p = np.asarray(p_parciais, dtype=float)
        qm = np.asarray(qm_ref, dtype=float) + np.asarray(k2, dtype=float) * T
        B = np.asarray(Bref, dtype=float) * np.exp(np.asarray(k4, dtype=float) / T)
        n = np.asarray(nref, dtype=float) + np.asarray(k6, dtype=float) / T

        termos = B * np.power(p, n)             # B_i * p_i^n_i
        return qm * termos / (1.0 + termos.sum())

    # ------------------------------------------------------------------ #
    # Tempo estequiométrico — fórmula CONHECIDA (implementada).
    # ------------------------------------------------------------------ #
    @staticmethod
    def _calcular_tempo_estequiometrico(
        L: float,
        vs: float,
        eps_b: float,
        rho_b: float,
        q_star_alim: np.ndarray,
        c_alim: np.ndarray,
    ) -> np.ndarray:
        """t_st,i (s) por componente, fórmula fechada:

            t_st,i = (L / vs) * (eps_b + rho_b * q*_i,alim / c_i,alim)

        `q_star_alim` = carga de equilíbrio na alimentação (mol/kg);
        `c_alim` = concentração molar de alimentação do componente i (mol/m³).
        """
        q_star = np.asarray(q_star_alim, dtype=float)
        c = np.asarray(c_alim, dtype=float)
        return (L / vs) * (eps_b + rho_b * q_star / c)

    # ------------------------------------------------------------------ #
    # Enriquecimento 28 → 43 — fórmula NÃO especificada (NÃO INVENTAR).
    # ------------------------------------------------------------------ #
    def _enriquecer_features(self, inputs_28: np.ndarray, t_st: np.ndarray) -> np.ndarray:
        """Transforma os 28 inputs brutos nos 43 atributos de entrada das redes.

        A fórmula do feature engineering (passo 3 do pipeline) NÃO foi
        especificada e não pode ser adivinhada. Precisamos do código real do
        treino. NÃO colocar placeholder aqui.
        """
        raise NotImplementedError(
            "Feature engineering 28→43 desconhecido: a fórmula que gera os 43 "
            "atributos a partir dos 28 inputs brutos não foi especificada. "
            "Aguardando o código real do treino (ver design, seção 6, item 1)."
        )

    # ------------------------------------------------------------------ #
    # Roteamento por regime (via y0) — limites CONHECIDOS (implementado).
    # ------------------------------------------------------------------ #
    @staticmethod
    def _rotear_regime(y0: float) -> str:
        """Escolhe o regime de composição a partir de y0 (fração do carreador).

            minoritário: y0 ∈ [0,20 ; 0,50)
            dominante:   y0 ∈ [0,50 ; 0,75]
            fora disso   → ValueError (fora do domínio)
        """
        lo_min, hi_min = REGIME_MINORITARIO
        lo_dom, hi_dom = REGIME_DOMINANTE
        if lo_min <= y0 < hi_min:
            return "minoritario"
        if lo_dom <= y0 <= hi_dom:
            return "dominante"
        raise ValueError(
            f"y0={y0} fora do domínio [{lo_min} ; {hi_dom}]; não há regime para essa composição."
        )

    # ------------------------------------------------------------------ #
    # Roteamento por severidade — thresholds CONHECIDOS (implementado).
    # ------------------------------------------------------------------ #
    @staticmethod
    def _rotear_severidade(indice_severidade: float) -> str:
        """Escolhe a rede de forma (2a ou 2b) a partir do índice JÁ CALCULADO.

            rede 2a: índice ∈ [0 ; 0,5)
            rede 2b: índice ∈ [0,5 ; 0,7)
            índice  ≥ 0,7 (ou < 0) → ValueError (fora do domínio)

        Este método NÃO calcula o índice — ele chega pronto (a definição/origem
        do índice ainda é desconhecida; ver design, seção 6).
        """
        lo_a, hi_a = SEVERIDADE_2A
        lo_b, hi_b = SEVERIDADE_2B
        if lo_a <= indice_severidade < hi_a:
            return "2a"
        if lo_b <= indice_severidade < hi_b:
            return "2b"
        raise ValueError(
            f"severidade={indice_severidade} fora do domínio [0 ; {hi_b}); rejeitar."
        )

    # ------------------------------------------------------------------ #
    # Reconstrução do eixo de tempo real — fórmula NÃO especificada (NÃO INVENTAR).
    # ------------------------------------------------------------------ #
    def _reconstruir_eixo_tempo(
        self, tau: np.ndarray, t_b: float, t_s: float, T_F: float
    ) -> np.ndarray:
        """Converte a grade normalizada `tau` em tempo real (segundos).

        Depende de duas coisas ainda desconhecidas (passos 8 e 10 do pipeline):
        a fórmula da grade `tau` não-uniforme e a fórmula que combina `tau` com
        t_b, t_s e T_F para gerar `t_points`. NÃO colocar placeholder aqui.
        """
        raise NotImplementedError(
            "Reconstrução do eixo de tempo desconhecida: nem a grade `tau` "
            "não-uniforme (passo 8) nem a fórmula que a combina com t_b/t_s/T_F "
            "(passo 10) foram especificadas. Ver design, seção 6, itens 2 e 3."
        )

    # ------------------------------------------------------------------ #
    # Predição principal — encadeia os passos até o primeiro NotImplementedError.
    # ------------------------------------------------------------------ #
    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Recebe os 28 inputs, devolve o contrato de saída no TEMPO.

        Contrato de saída (quando estiver completo):
            {
              "t_breakthrough": float,   # s
              "t_saturacao": float,      # s
              "t_final_janela": float,   # T_F, s
              "grau_saturacao": float,   # pi_max, 0..1
              "t_points": [...],
              "y0_points": [...],
              "y1_points": [...],
              "T_out_points": [...],
            }

        Segue a ordem exata do pipeline (design, seção 3) e bate no primeiro
        `NotImplementedError` (o enriquecimento 28→43) — comportamento esperado
        enquanto os artefatos e as fórmulas em aberto não chegarem.
        """
        # ⚠️ TODO (ponto em aberto — NÃO decidir sozinho): o artigo ordena os
        # componentes por afinidade (Bref menor = carreador) na GERAÇÃO dos dados
        # de treino. Não sabemos se a inferência também precisa reordenar _1/_2
        # antes de tudo. Confirmar com o orientador antes de mexer aqui.

        # Passo 1: extrai os 28 inputs na ordem do contrato.
        x = self._extrair_inputs(payload)
        vals = dict(zip(INPUT_COLS, x))

        # Parâmetros por componente, empilhados [comp 1, comp 2] a partir de uma
        # única fonte de verdade (COMPONENT_FIELDS). kL e dH são extraídos também,
        # mas ainda não são usados por Sips/t_st.
        comp = {f: np.array([vals[f"{f}_1"], vals[f"{f}_2"]]) for f in COMPONENT_FIELDS}

        y0 = vals["y0"]
        P = vals["P"]           # MPa
        T_in = vals["T_in"]     # K
        L, vs = vals["L"], vals["vs"]
        eps_b, rho_b = vals["eps_b"], vals["rho_b"]

        # Frações molares e pressões parciais de alimentação (Dalton).
        # y0 = carreador (componente 1), y1 = 1 - y0 (componente 2).
        y = np.array([y0, 1.0 - y0])
        p_parciais = y * P  # mesma unidade de P (MPa); ver nota de unidades abaixo.

        # Passo 2: isoterma de Sips na alimentação → q*_i,alim, e t_st,i.
        q_star_alim = self._calcular_isoterma_sips(
            p_parciais, T_in,
            comp["qm_ref"], comp["k2"], comp["Bref"], comp["k4"], comp["nref"], comp["k6"],
        )
        # Concentração molar de alimentação por gás ideal: c_i = p_i / (R * T).
        # NOTA DE UNIDADES a confirmar com o orientador: P está em MPa e Bref em
        # atm^-n. A escolha de unidade de pressão afeta p_parciais/c_alim, mas
        # NÃO altera qual NotImplementedError é atingido primeiro (enriquecimento).
        c_alim = (p_parciais * 1e6) / (R_GAS * T_in)  # p em Pa → c em mol/m³

        t_st = self._calcular_tempo_estequiometrico(L, vs, eps_b, rho_b, q_star_alim, c_alim)

        # Passo 4: regime de composição — valida y0 e rejeita fora de domínio.
        _regime = self._rotear_regime(y0)

        # Passo 6 (após a Rede 1, quando existir): T_F = min(2*max(t_st), T_F_MAX).

        # Passo 3: enriquecimento 28→43 — PRIMEIRO NotImplementedError do pipeline.
        # A chamada abaixo sempre levanta hoje; os passos seguintes ficam apenas
        # documentados até os artefatos/fórmulas existirem:
        #   Passo 5:  Rede 1 → log(t_b/t_st), log(t_s/t_st), log(T_F/t_st), pi_max
        #   Passo 7:  _rotear_severidade(indice) → 2a/2b
        #   Passo 8:  Rede 2 → y0(tau), T_out(tau)
        #   Passo 9:  y1(tau) = 1 - y0(tau)
        #   Passo 10: _reconstruir_eixo_tempo(tau, t_b, t_s, T_F) → t_points
        self._enriquecer_features(x, t_st)

    # ------------------------------------------------------------------ #
    # Utilitário de extração dos 28 inputs.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extrair_inputs(payload: Dict[str, Any]) -> np.ndarray:
        """Lê os 28 inputs do dict na ordem de INPUT_COLS; erra se faltar algum."""
        if "inputs" in payload and isinstance(payload["inputs"], dict):
            payload = payload["inputs"]
        missing = [k for k in INPUT_COLS if k not in payload]
        if missing:
            raise KeyError("Faltando inputs: " + ", ".join(missing))
        return np.array([float(payload[k]) for k in INPUT_COLS], dtype=float)
