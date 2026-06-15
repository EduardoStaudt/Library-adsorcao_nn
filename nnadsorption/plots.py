# -*- coding: utf-8 -*-
"""plots.py — Geração dos gráficos da NNAdsorption_Library.

Cada gráfico é uma função independente. Adicionar um 5º gráfico no futuro
é só escrever mais uma função aqui — nenhuma das outras precisa mudar.

Todas as funções recebem o dict de `predict()` e retornam uma figura
matplotlib (`fig`). Quem chamou decide o que fazer: salvar, mostrar, ou
enviar pro front. Há também `save_all_plots()` que grava os 4 de uma vez.

Estilo visual segue o tema do mockup: fundo escuro, accent amarelo-limão.
"""

from __future__ import annotations

from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")  # backend sem janela (servidor/headless)
import matplotlib.pyplot as plt  # noqa: E402


# Paleta inspirada no mockup HTML.
_BG = "#0E1013"
_PANEL = "#15181D"
_ACCENT = "#E6D23C"   # amarelo-limão
_C_LINE = "#4FB7FF"   # azul (concentração)
_Q_LINE = "#E6D23C"   # amarelo (adsorvido)
_T_LINE = "#FF6B6B"   # vermelho (temperatura)
_GRID = "#2A2E35"
_TEXT = "#E8EAED"


def _style_ax(ax, title: str, xlabel: str, ylabel: str) -> None:
    """Aplica o tema escuro a um eixo."""
    ax.set_facecolor(_PANEL)
    ax.set_title(title, color=_TEXT, fontsize=13, pad=12)
    ax.set_xlabel(xlabel, color=_TEXT, fontsize=11)
    ax.set_ylabel(ylabel, color=_TEXT, fontsize=11)
    ax.tick_params(colors=_TEXT, labelsize=9)
    ax.grid(True, color=_GRID, linewidth=0.6, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_color(_GRID)


def _new_fig():
    """Cria figura+eixo já com o fundo escuro aplicado."""
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    fig.patch.set_facecolor(_BG)
    return fig, ax


# ---------------------------------------------------------------------- #
# 1. Perfil de concentração C(z)
# ---------------------------------------------------------------------- #
def plot_concentration_profile(result: Dict[str, Any]):
    """Concentração ao longo do leito: C(z) vs z."""
    fig, ax = _new_fig()
    z = result["z_points"]
    c = result["C_z_points"]
    ax.plot(z, c, color=_C_LINE, linewidth=2.2, marker="o", markersize=3)
    _style_ax(ax, "Perfil de Concentração C(z)", "Posição no leito z (m)", "Concentração C")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------- #
# 2. Perfil de quantidade adsorvida q(z)
# ---------------------------------------------------------------------- #
def plot_adsorbed_profile(result: Dict[str, Any]):
    """Quantidade adsorvida ao longo do leito: q(z) vs z."""
    fig, ax = _new_fig()
    z = result["z_points"]
    q = result["q_z_points"]
    ax.plot(z, q, color=_Q_LINE, linewidth=2.2, marker="o", markersize=3)
    _style_ax(ax, "Perfil de Quantidade Adsorvida q(z)", "Posição no leito z (m)", "Adsorvido q")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------- #
# 3. Perfil de temperatura T(z)
# ---------------------------------------------------------------------- #
def plot_temperature_profile(result: Dict[str, Any]):
    """Temperatura ao longo do leito: T(z) vs z."""
    fig, ax = _new_fig()
    z = result["z_points"]
    t = result["T_z_points"]
    ax.plot(z, t, color=_T_LINE, linewidth=2.2, marker="o", markersize=3)
    _style_ax(ax, "Perfil de Temperatura T(z)", "Posição no leito z (m)", "Temperatura T (K)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------- #
# 4. Curva de breakthrough (ruptura) C/C0 na saída
# ---------------------------------------------------------------------- #
def plot_breakthrough(result: Dict[str, Any]):
    """Curva de ruptura: concentração de saída ao longo do tempo."""
    fig, ax = _new_fig()
    t = result["t_points"]
    c = result["C_out_points"]
    ax.plot(t, c, color=_ACCENT, linewidth=2.4)
    ax.fill_between(t, c, color=_ACCENT, alpha=0.12)
    _style_ax(ax, "Curva de Breakthrough (Ruptura)", "Tempo t (s)", "Concentração de saída C_out")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------- #
# Registro dos gráficos — facilita iterar e adicionar o 5º depois.
# ---------------------------------------------------------------------- #
ALL_PLOTS = {
    "concentration": plot_concentration_profile,
    "adsorbed": plot_adsorbed_profile,
    "temperature": plot_temperature_profile,
    "breakthrough": plot_breakthrough,
}


def save_all_plots(result: Dict[str, Any], out_dir: str = ".", prefix: str = "plot") -> List[str]:
    """Gera e salva todos os gráficos em PNG. Retorna os caminhos."""
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: List[str] = []
    for name, fn in ALL_PLOTS.items():
        fig = fn(result)
        p = out / f"{prefix}_{name}.png"
        fig.savefig(p, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        paths.append(str(p))
    return paths
