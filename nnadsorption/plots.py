# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Any, Dict, List

_BG = "#0E1013"
_PANEL = "#15181D"
_FORTE = "#E6D23C"
_CARRIER = "#4FB7FF"
_T_LINE = "#FF6B6B"
_MARCA = "#8A9099"
_GRID = "#2A2E35"
_TEXT = "#E8EAED"


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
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
    for chave, rotulo, traco in (("tbreak", "$t_b$", ":"), ("tsat", "$t_s$", "-.")):
        if result.get(chave) is None:
            continue
        ax.axvline(float(result[chave]), color=_MARCA, linestyle=traco,
                   linewidth=1.2, alpha=0.8, label=rotulo)


def plot_breakthrough(result: Dict[str, Any], ax=None, show_carrier: bool = True):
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


def plot_temperature(result: Dict[str, Any], ax=None):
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


ALL_PLOTS = {
    "breakthrough": plot_breakthrough,
    "temperature": plot_temperature,
}


def save_all_plots(result: Dict[str, Any], out_dir: str = ".",
                   prefix: str = "plot") -> List[str]:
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
