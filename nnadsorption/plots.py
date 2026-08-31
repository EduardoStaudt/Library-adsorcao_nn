# -*- coding: utf-8 -*-
"""plots.py — Gráficos da saída da cascata v22.

Duas curvas interessam ao usuário: a de ruptura (frações molares na saída ao
longo do tempo) e a de temperatura. Cada uma é uma função independente.

Todas aceitam um `ax` opcional, para compor figuras:

    fig, (a1, a2) = plt.subplots(2, 1, sharex=True)
    plots.plot_breakthrough(r, ax=a1)
    plots.plot_temperature(r, ax=a2)

Quando `ax` é None a função cria a figura e aplica o tema escuro do mockup;
quando o chamador passa o próprio `ax`, o estilo dele é respeitado — só as
linhas são desenhadas.

matplotlib é extra opcional (`pip install nnadsorption[plot]`), então o import
é tardio: quem não plota não precisa dele instalado.
"""

from __future__ import annotations

from typing import Any, Dict, List

# Paleta inspirada no mockup HTML.
_BG = "#0E1013"
_PANEL = "#15181D"
_FORTE = "#E6D23C"    # amarelo-limão (componente forte)
_CARRIER = "#4FB7FF"  # azul (carreador)
_T_LINE = "#FF6B6B"   # vermelho (temperatura)
_MARCA = "#8A9099"    # cinza (linhas de tbreak/tsat)
_GRID = "#2A2E35"
_TEXT = "#E8EAED"


def _plt():
    """Import tardio do matplotlib, com mensagem útil se faltar."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # backend sem janela (servidor/headless)
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - depende do ambiente
        raise ImportError(
            "plotar precisa do matplotlib: pip install nnadsorption[plot]"
        ) from e
    return plt


def _exige_chaves(result: Dict[str, Any], chaves, onde: str) -> None:
    faltando = [k for k in chaves if k not in result]
    if faltando:
        raise KeyError(
            "resultado sem %s: %s. Esperado o dict de "
            "AdsorptionPredictor.predict()." % (onde, ", ".join(faltando))
        )


def _prepara(ax, titulo: str, xlabel: str, ylabel: str):
    """Devolve (fig, ax, proprio). `proprio` = a figura é nossa, então o tema
    escuro pode ser aplicado sem atropelar o estilo de quem chamou."""
    plt = _plt()
    proprio = ax is None
    if proprio:
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
        fig.patch.set_facecolor(_BG)
        ax.set_facecolor(_PANEL)
        ax.set_title(titulo, color=_TEXT, fontsize=13, pad=12)
        ax.set_xlabel(xlabel, color=_TEXT, fontsize=11)
        ax.set_ylabel(ylabel, color=_TEXT, fontsize=11)
        ax.tick_params(colors=_TEXT, labelsize=9)
        ax.grid(True, color=_GRID, linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color(_GRID)
    else:
        fig = ax.figure
        ax.set_title(titulo)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    return fig, ax, proprio


def _marca_tempos(ax, result: Dict[str, Any]) -> None:
    """Linhas verticais em tbreak e tsat, quando o resultado os traz.

    Sempre cinza: são anotação, não dado, e o cinza lê bem nos dois temas (com
    a cor do ciclo elas colidiriam com a primeira curva).
    """
    for chave, rotulo, traco in (("tbreak", "$t_b$", ":"), ("tsat", "$t_s$", "-.")):
        if result.get(chave) is None:
            continue
        ax.axvline(float(result[chave]), color=_MARCA, linestyle=traco,
                   linewidth=1.2, alpha=0.8, label=rotulo)


# ---------------------------------------------------------------------- #
# 1. Curva de ruptura (breakthrough)
# ---------------------------------------------------------------------- #
def plot_breakthrough(result: Dict[str, Any], ax=None, show_carrier: bool = True):
    """Curva de ruptura: frações molares na saída ao longo do tempo.

    Traça `y_forte_points` (sólida) e, se `show_carrier`, `y_carrier_points`
    (tracejada). Marca `tbreak` e `tsat` com linhas verticais.
    Retorna a figura.
    """
    _exige_chaves(result, ["t_points", "y_forte_points"], "as curvas")
    if show_carrier:
        _exige_chaves(result, ["y_carrier_points"], "a curva do carreador")

    fig, ax, proprio = _prepara(
        ax, "Curva de Ruptura", "tempo [s]", "fração molar [-]"
    )
    t = result["t_points"]
    ax.plot(t, result["y_forte_points"], color=_FORTE if proprio else None,
            linewidth=2.4, label="componente forte")
    if show_carrier:
        ax.plot(t, result["y_carrier_points"], color=_CARRIER if proprio else None,
                linewidth=2.0, linestyle="--", label="carreador")

    _marca_tempos(ax, result)
    leg = ax.legend(loc="best", fontsize=9)
    if proprio:
        leg.get_frame().set_facecolor(_PANEL)
        leg.get_frame().set_edgecolor(_GRID)
        for texto in leg.get_texts():
            texto.set_color(_TEXT)
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------- #
# 2. Temperatura de saída
# ---------------------------------------------------------------------- #
def plot_temperature(result: Dict[str, Any], ax=None):
    """Temperatura de saída ao longo do tempo. Retorna a figura."""
    _exige_chaves(result, ["t_points", "T_out_points"], "as curvas")

    fig, ax, proprio = _prepara(
        ax, "Temperatura de Saída", "tempo [s]", "T [K]"
    )
    ax.plot(result["t_points"], result["T_out_points"],
            color=_T_LINE if proprio else None, linewidth=2.4)
    _marca_tempos(ax, result)
    if proprio:
        fig.tight_layout()
    return fig


# ---------------------------------------------------------------------- #
# Registro dos gráficos — adicionar um terceiro é só escrever a função.
# ---------------------------------------------------------------------- #
ALL_PLOTS = {
    "breakthrough": plot_breakthrough,
    "temperature": plot_temperature,
}


def save_all_plots(result: Dict[str, Any], out_dir: str = ".",
                   prefix: str = "plot") -> List[str]:
    """Gera e salva todos os gráficos em PNG. Retorna os caminhos."""
    from pathlib import Path

    plt = _plt()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: List[str] = []
    for nome, fn in ALL_PLOTS.items():
        fig = fn(result)
        p = out / ("%s_%s.png" % (prefix, nome))
        fig.savefig(p, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        paths.append(str(p))
    return paths


__all__: List[str] = [
    "plot_breakthrough", "plot_temperature", "ALL_PLOTS", "save_all_plots",
]
