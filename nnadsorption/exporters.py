# -*- coding: utf-8 -*-
"""exporters.py — Exportação dos resultados para CSV e XLSX.

Recebe o dicionário devolvido por `AdsorptionPredictor.predict()` e
grava em arquivo. Dois formatos:

- CSV:  uma tabela "longa" simples, fácil de abrir em qualquer lugar.
- XLSX: várias abas (escalares, perfis, curva de saída), mais organizado.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


# Chaves que são escalares (um único número por predição).
_SCALAR_KEYS = [
    "C_out_final", "q_out_final", "T_out_final",
    "N_ads_final", "Qtot_final",
]


def _scalars_df(result: Dict[str, Any]) -> pd.DataFrame:
    """Monta DataFrame com os resultados escalares (nome, valor)."""
    rows = [(k, result[k]) for k in _SCALAR_KEYS if k in result]
    return pd.DataFrame(rows, columns=["grandeza", "valor"])


def _profiles_df(result: Dict[str, Any]) -> pd.DataFrame:
    """Monta DataFrame dos perfis espaciais (z, C, q, T)."""
    data: Dict[str, Any] = {}
    if "z_points" in result:
        data["z"] = result["z_points"]
    if "C_z_points" in result:
        data["C_z"] = result["C_z_points"]
    if "q_z_points" in result:
        data["q_z"] = result["q_z_points"]
    if "T_z_points" in result:
        data["T_z"] = result["T_z_points"]
    return pd.DataFrame(data)


def _breakthrough_df(result: Dict[str, Any]) -> pd.DataFrame:
    """Monta DataFrame da curva de saída (t, C_out)."""
    data: Dict[str, Any] = {}
    if "t_points" in result:
        data["t"] = result["t_points"]
    if "C_out_points" in result:
        data["C_out"] = result["C_out_points"]
    return pd.DataFrame(data)


def to_csv(result: Dict[str, Any], path: str) -> str:
    """Exporta tudo num único CSV no formato longo (secao, chave, valor).

    Retorna o caminho do arquivo gravado.
    """
    linhas = []

    # Escalares
    for k in _SCALAR_KEYS:
        if k in result:
            linhas.append({"secao": "final", "chave": k, "indice": "", "valor": result[k]})

    # Perfis e curva (listas) — uma linha por ponto
    list_keys = ["z_points", "t_points", "C_z_points",
                "q_z_points", "T_z_points", "C_out_points"]
    for k in list_keys:
        if k in result:
            for i, v in enumerate(result[k]):
                linhas.append({"secao": "serie", "chave": k, "indice": i, "valor": v})

    df = pd.DataFrame(linhas, columns=["secao", "chave", "indice", "valor"])
    df.to_csv(path, index=False)
    return path


def to_xlsx(result: Dict[str, Any], path: str) -> str:
    """Exporta para XLSX com abas separadas. Retorna o caminho gravado."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        _scalars_df(result).to_excel(writer, sheet_name="Resultados Finais", index=False)
        _profiles_df(result).to_excel(writer, sheet_name="Perfis", index=False)
        bt = _breakthrough_df(result)
        if not bt.empty:
            bt.to_excel(writer, sheet_name="Curva de Saida", index=False)
    return path
