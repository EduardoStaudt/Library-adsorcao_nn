# -*- coding: utf-8 -*-
"""predictor.py — Núcleo de inferência da NNAdsorption_Library.

Carrega o modelo treinado + scalers + metadados e executa predições.

PRINCÍPIO CENTRAL: tudo é lido de `model_meta.json`. Nada de inputs/outputs
hardcoded. Quando o orientador treinar um modelo novo (com mais ou menos
inputs), basta substituir os arquivos em `artifacts/` — nenhuma linha de
código aqui precisa mudar.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


# Pasta onde ficam os artefatos do modelo (relativa a este arquivo).
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

# Mapeamento opcional: chaves alternativas vindas do front → chaves do modelo.
# Ex.: o front pode mandar "rho_b" mas o modelo espera "rho_B".
DEFAULT_KEY_ALIASES = {
    "rho_b": "rho_B",
    "kl": "kL",
}


def _as_float(x: Any) -> float:
    """Converte qualquer entrada (int, float, str com vírgula) para float."""
    if isinstance(x, (int, float, np.number)):
        return float(x)
    if isinstance(x, str):
        return float(x.replace(",", ".").strip())
    raise TypeError(f"Valor inválido para número: {x!r} (tipo={type(x)})")


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Integral por regra do trapézio (compatível com versões do numpy)."""
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


class AdsorptionPredictor:
    """Carrega o modelo uma vez e faz predições a partir de um dicionário.

    Uso básico:
        pred = AdsorptionPredictor()
        result = pred.predict({"L": 0.3, "u": 0.1, ...})
    """

    def __init__(self, artifacts_dir: Optional[Path] = None, key_aliases: Optional[Dict[str, str]] = None) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
        self.key_aliases = DEFAULT_KEY_ALIASES if key_aliases is None else key_aliases

        # Caminhos dos artefatos.
        self.meta_path = self.artifacts_dir / "model_meta.json"
        self.model_path = self.artifacts_dir / "best_model.keras"
        self.scaler_in_path = self.artifacts_dir / "scaler_input.save"
        self.scaler_out_path = self.artifacts_dir / "scaler_output.save"

        self._check_files_exist()

        # Lê os metadados ANTES de carregar libs pesadas.
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta: Dict[str, Any] = json.load(f)

        # Extrai contrato do modelo a partir do meta (a fonte da verdade).
        self.input_cols: List[str] = self.meta["param_cols"]
        self.final_cols: List[str] = self.meta["final_cols"]
        self.output_cols: List[str] = self.meta["output_cols"]
        self.block_size: int = int(self.meta["block_size"])
        self.x_dim: int = int(self.meta["x_dim"])
        self.y_dim: int = int(self.meta["y_dim"])

        # Imports pesados só agora (deixa o erro de arquivo aparecer antes).
        import tensorflow as tf  # noqa: WPS433 (import local proposital)
        import joblib            # noqa: WPS433

        self.model = tf.keras.models.load_model(str(self.model_path), compile=False)
        self.scaler_in = joblib.load(self.scaler_in_path)
        self.scaler_out = joblib.load(self.scaler_out_path)

    # ------------------------------------------------------------------ #
    # Verificações de existência dos arquivos
    # ------------------------------------------------------------------ #
    def _check_files_exist(self) -> None:
        faltando = [
            p.name for p in (
                self.meta_path, self.model_path,
                self.scaler_in_path, self.scaler_out_path,
            ) if not p.exists()
        ]
        if faltando:
            raise FileNotFoundError(
                "Artefatos faltando em "
                f"'{self.artifacts_dir}': {', '.join(faltando)}.\n"
                "Coloque os arquivos gerados pelo treino nessa pasta."
            )

    # ------------------------------------------------------------------ #
    # Preparação dos inputs
    # ------------------------------------------------------------------ #
    def _normalize_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Aceita {"inputs": {...}} ou {...} direto, e aplica os aliases."""
        if "inputs" in payload and isinstance(payload["inputs"], dict):
            payload = payload["inputs"]

        normalized: Dict[str, Any] = dict(payload)
        for alias, real_key in self.key_aliases.items():
            if real_key not in normalized and alias in normalized:
                normalized[real_key] = normalized[alias]
        return normalized

    def _build_X(self, payload: Dict[str, Any]) -> np.ndarray:
        """Monta a matriz (1, x_dim) na ordem exata que o modelo espera."""
        payload = self._normalize_payload(payload)

        missing = [k for k in self.input_cols if k not in payload]
        if missing:
            raise KeyError("Faltando inputs: " + ", ".join(missing))

        values = [_as_float(payload[k]) for k in self.input_cols]
        X = np.array(values, dtype=float).reshape(1, -1)

        if X.shape[1] != self.x_dim:
            raise ValueError(
                f"Esperado {self.x_dim} inputs, recebido {X.shape[1]}."
            )
        return X

    # ------------------------------------------------------------------ #
    # Separação do vetor de saída em blocos
    # ------------------------------------------------------------------ #
    def _split_output(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        """Divide o vetor de saída em finais + perfis, guiado pelo meta.

        Estrutura: [finais (n)] + [perfil_1 (block)] + [perfil_2] + ...
        Os nomes dos perfis são deduzidos das colunas de output (prefixos
        antes do índice numérico: C_z, q_z, T_z, ...).
        """
        y = y.reshape(-1)
        n_finals = len(self.final_cols)

        blocks: Dict[str, np.ndarray] = {}
        # Finais
        for i, name in enumerate(self.final_cols):
            blocks[name] = y[i:i + 1]

        # Perfis: lê nomes únicos dos profile_cols (ex.: C_z, q_z, T_z)
        profile_cols = self.meta.get("profile_cols", [])
        prefixes: List[str] = []
        for col in profile_cols:
            # remove sufixo numérico: "C_z0" -> "C_z"
            pref = col.rstrip("0123456789")
            if pref not in prefixes:
                prefixes.append(pref)

        cursor = n_finals
        for pref in prefixes:
            blocks[pref] = y[cursor:cursor + self.block_size]
            cursor += self.block_size

        return blocks

    # ------------------------------------------------------------------ #
    # Predição principal
    # ------------------------------------------------------------------ #
    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Recebe dict de inputs, devolve dict pronto para JSON."""
        X = self._build_X(payload)
        norm = self._normalize_payload(payload)

        # Valores físicos usados em pós-processamento.
        L = _as_float(norm["L"])
        t_end = _as_float(norm.get("t_end", 0.0))
        D_col = _as_float(norm.get("D_col", 0.0))
        rho_B = _as_float(norm.get("rho_B", 0.0))

        # Pipeline: normaliza → modelo → desnormaliza.
        Xn = self.scaler_in.transform(X)
        y_norm = self.model.predict(Xn, verbose=0)
        y = self.scaler_out.inverse_transform(y_norm).reshape(-1)

        if y.shape[0] != self.y_dim:
            raise ValueError(
                f"Modelo retornou {y.shape[0]} saídas, esperado {self.y_dim}."
            )

        blocks = self._split_output(y)

        Cz = blocks.get("C_z", np.array([]))
        qz = blocks.get("q_z", np.array([]))
        Tz = blocks.get("T_z", np.array([]))

        # Eixos espacial e temporal.
        z_points = np.linspace(0.0, L, self.block_size)
        t_points = np.linspace(0.0, t_end, self.block_size)

        # Quantidade total adsorvida = A * rho_B * integral(q dz).
        A = np.pi * (D_col ** 2) / 4.0
        Qtot_final = A * rho_B * _trapz(qz, z_points) if qz.size else 0.0

        # Curva de saída aproximada (breakthrough simplificado).
        C_out_final = float(blocks["C_out_final"][0])
        C_out_points = np.linspace(0.0, C_out_final, self.block_size)

        result: Dict[str, Any] = {
            # escalares finais
            "C_out_final": C_out_final,
            "q_out_final": float(blocks["q_out_final"][0]),
            "T_out_final": float(blocks["T_out_final"][0]),
            "N_ads_final": float(blocks["N_ads_final"][0]),
            "Qtot_final": float(Qtot_final),
            # eixos
            "z_points": z_points.tolist(),
            "t_points": t_points.tolist(),
            # perfis espaciais
            "C_z_points": Cz.tolist(),
            "q_z_points": qz.tolist(),
            "T_z_points": Tz.tolist(),
            # curva de saída
            "C_out_points": C_out_points.tolist(),
        }
        return result

    # ------------------------------------------------------------------ #
    # Atalhos de exportação (delegam para exporters.py)
    # ------------------------------------------------------------------ #
    def predict_to_csv(self, payload: Dict[str, Any], path: str) -> str:
        from .exporters import to_csv
        return to_csv(self.predict(payload), path)

    def predict_to_xlsx(self, payload: Dict[str, Any], path: str) -> str:
        from .exporters import to_xlsx
        return to_xlsx(self.predict(payload), path)


# Singleton opcional: carrega o modelo uma vez só por processo.
_PREDICTOR: Optional[AdsorptionPredictor] = None


def get_predictor() -> AdsorptionPredictor:
    """Retorna uma instância única do predictor (lazy singleton)."""
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = AdsorptionPredictor()
    return _PREDICTOR
