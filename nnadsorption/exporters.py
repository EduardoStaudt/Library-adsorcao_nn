# -*- coding: utf-8 -*-
"""exporters.py — Exportação dos resultados da cascata v22 para CSV e XLSX.

Recebe o dicionário devolvido por `AdsorptionPredictor.predict()` (ou a lista
de `predict_batch()`) e grava em arquivo.

O resultado tem duas naturezas diferentes — um punhado de escalares (tbreak,
tsat, TF, ...) e quatro curvas de 100 pontos — então cada formato separa as
duas em vez de misturar:

- **CSV**: bloco de escalares, linha em branco, tabela das curvas. Abre direto
  no Excel; para reler com pandas, `pd.read_csv(path, skiprows=N)` a partir da
  linha em branco (o cabeçalho da tabela de curvas é `t`).
- **XLSX**: uma aba por natureza ("Escalares", "Curvas").

pandas e openpyxl são extras opcionais (`pip install nnadsorption[export]`),
então o import é tardio: quem não exporta não precisa deles instalados.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

# Escalares do resultado, na ordem em que aparecem no arquivo.
SCALAR_KEYS = ["tbreak", "tsat", "TF", "tst", "pi_max", "severidade"]

# Curvas: chave no resultado -> nome da coluna no arquivo.
CURVE_COLUMNS = {
    "t_points": "t",
    "y_forte_points": "y_forte",
    "y_carrier_points": "y_carrier",
    "T_out_points": "T_out",
}

# Unidades, para o arquivo não sair sem dimensão nenhuma.
_UNIDADES = {
    "tbreak": "s", "tsat": "s", "TF": "s", "tst": "s",
    "pi_max": "-", "severidade": "-",
    "t": "s", "y_forte": "-", "y_carrier": "-", "T_out": "K",
}


def _pandas():
    """Import tardio do pandas, com mensagem útil se faltar."""
    try:
        import pandas as pd
    except ImportError as e:  # pragma: no cover - depende do ambiente
        raise ImportError(
            "exportar precisa do pandas: pip install nnadsorption[export]"
        ) from e
    return pd


def _exige_chaves(result: Dict[str, Any], chaves: Sequence[str], onde: str) -> None:
    """Falha cedo e com o nome da chave, em vez de gerar um arquivo pela metade."""
    faltando = [k for k in chaves if k not in result]
    if faltando:
        raise KeyError(
            "resultado sem %s: %s. Esperado o dict de "
            "AdsorptionPredictor.predict()." % (onde, ", ".join(faltando))
        )


def _scalars_df(result: Dict[str, Any]):
    """DataFrame (grandeza, valor, unidade) com os escalares da predição."""
    pd = _pandas()
    _exige_chaves(result, SCALAR_KEYS, "escalares")
    linhas = [(k, result[k], _UNIDADES.get(k, "")) for k in SCALAR_KEYS]
    return pd.DataFrame(linhas, columns=["grandeza", "valor", "unidade"])


def _curves_df(result: Dict[str, Any]):
    """DataFrame das 4 curvas, uma linha por ponto da malha."""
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
    """Uma linha por experimento, colunas = escalares. É o resumo do lote."""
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
    """Curvas de todos os experimentos em formato longo (coluna `experimento`)."""
    pd = _pandas()
    partes = []
    for i, r in enumerate(resultados):
        df = _curves_df(r)
        df.insert(0, "experimento", i)
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


# ---------------------------------------------------------------------- #
# Uma predição
# ---------------------------------------------------------------------- #
def to_csv(result: Dict[str, Any], path: str) -> str:
    """Exporta uma predição para CSV. Retorna o caminho gravado.

    Duas seções separadas por uma linha em branco: os escalares e a tabela das
    curvas (t, y_forte, y_carrier, T_out).
    """
    escalares = _scalars_df(result)
    curvas = _curves_df(result)
    with open(path, "w", newline="", encoding="utf-8") as f:
        escalares.to_csv(f, index=False)
        f.write("\n")
        curvas.to_csv(f, index=False)
    return path


def to_xlsx(result: Dict[str, Any], path: str) -> str:
    """Exporta uma predição para XLSX com abas "Escalares" e "Curvas"."""
    pd = _pandas()
    escalares = _scalars_df(result)
    curvas = _curves_df(result)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        escalares.to_excel(writer, sheet_name="Escalares", index=False)
        curvas.to_excel(writer, sheet_name="Curvas", index=False)
    return path


# ---------------------------------------------------------------------- #
# Lote (saída de predict_batch)
# ---------------------------------------------------------------------- #
def batch_to_csv(resultados: Sequence[Dict[str, Any]], path: str) -> str:
    """Exporta um lote para CSV: resumo (uma linha por experimento), linha em
    branco, curvas em formato longo com a coluna `experimento`."""
    resumo = _batch_scalars_df(resultados)
    curvas = _batch_curves_df(resultados)
    with open(path, "w", newline="", encoding="utf-8") as f:
        resumo.to_csv(f, index=False)
        f.write("\n")
        curvas.to_csv(f, index=False)
    return path


def batch_to_xlsx(resultados: Sequence[Dict[str, Any]], path: str) -> str:
    """Exporta um lote para XLSX: aba "Resumo" (uma linha por experimento) e
    aba "Curvas" (formato longo, coluna `experimento`)."""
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
