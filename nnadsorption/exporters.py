# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Any, Dict, List, Sequence

SCALAR_KEYS = ["tbreak", "tsat", "TF", "tst", "pi_max", "severidade"]

CURVE_COLUMNS = {
    "t_points": "t",
    "y_forte_points": "y_forte",
    "y_carrier_points": "y_carrier",
    "T_out_points": "T_out",
}

_UNIDADES = {
    "tbreak": "s", "tsat": "s", "TF": "s", "tst": "s",
    "pi_max": "-", "severidade": "-",
    "t": "s", "y_forte": "-", "y_carrier": "-", "T_out": "K",
}


def _pandas():
    try:
        import pandas as pd
    except ImportError as e:  # pragma: no cover - depende do ambiente
        raise ImportError(
            "exportar precisa do pandas: pip install nnadsorption[export]"
        ) from e
    return pd


def _exige_chaves(result: Dict[str, Any], chaves: Sequence[str], onde: str) -> None:
    faltando = [k for k in chaves if k not in result]
    if faltando:
        raise KeyError(
            "resultado sem %s: %s. Esperado o dict de "
            "AdsorptionPredictor.predict()." % (onde, ", ".join(faltando))
        )


def _scalars_df(result: Dict[str, Any]):
    pd = _pandas()
    _exige_chaves(result, SCALAR_KEYS, "escalares")
    linhas = [(k, result[k], _UNIDADES.get(k, "")) for k in SCALAR_KEYS]
    return pd.DataFrame(linhas, columns=["grandeza", "valor", "unidade"])


def _curves_df(result: Dict[str, Any]):
    pd = _pandas()
    _exige_chaves(result, list(CURVE_COLUMNS), "curvas")
    dados = {col: list(result[chave]) for chave, col in CURVE_COLUMNS.items()}
    tamanhos = {len(v) for v in dados.values()}
    if len(tamanhos) != 1:
        raise ValueError(
            "as curvas têm comprimentos diferentes (%s) — resultado inconsistente"
            % ", ".join("%s=%d" % (c, len(v)) for c, v in dados.items())
        )
    return pd.DataFrame(dados, columns=list(CURVE_COLUMNS.values()))


def _batch_scalars_df(resultados: Sequence[Dict[str, Any]]):
    pd = _pandas()
    if not resultados:
        raise ValueError("lote vazio: nada a exportar")
    linhas = []
    for i, r in enumerate(resultados):
        _exige_chaves(r, SCALAR_KEYS, "escalares (experimento %d)" % i)
        linha = {"experimento": i}
        linha.update({k: r[k] for k in SCALAR_KEYS})
        linha["avisos_faixa"] = "; ".join(r.get("avisos_faixa", []))
        linhas.append(linha)
    return pd.DataFrame(linhas)


def _batch_curves_df(resultados: Sequence[Dict[str, Any]]):
    pd = _pandas()
    partes = []
    for i, r in enumerate(resultados):
        df = _curves_df(r)
        df.insert(0, "experimento", i)
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


def to_csv(result: Dict[str, Any], path: str) -> str:
    escalares = _scalars_df(result)
    curvas = _curves_df(result)
    with open(path, "w", newline="", encoding="utf-8") as f:
        escalares.to_csv(f, index=False)
        f.write("\n")
        curvas.to_csv(f, index=False)
    return path


def to_xlsx(result: Dict[str, Any], path: str) -> str:
    pd = _pandas()
    escalares = _scalars_df(result)
    curvas = _curves_df(result)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        escalares.to_excel(writer, sheet_name="Escalares", index=False)
        curvas.to_excel(writer, sheet_name="Curvas", index=False)
    return path


def batch_to_csv(resultados: Sequence[Dict[str, Any]], path: str) -> str:
    resumo = _batch_scalars_df(resultados)
    curvas = _batch_curves_df(resultados)
    with open(path, "w", newline="", encoding="utf-8") as f:
        resumo.to_csv(f, index=False)
        f.write("\n")
        curvas.to_csv(f, index=False)
    return path


def batch_to_xlsx(resultados: Sequence[Dict[str, Any]], path: str) -> str:
    pd = _pandas()
    resumo = _batch_scalars_df(resultados)
    curvas = _batch_curves_df(resultados)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        resumo.to_excel(writer, sheet_name="Resumo", index=False)
        curvas.to_excel(writer, sheet_name="Curvas", index=False)
    return path


__all__: List[str] = [
    "SCALAR_KEYS", "CURVE_COLUMNS",
    "to_csv", "to_xlsx", "batch_to_csv", "batch_to_xlsx",
]
