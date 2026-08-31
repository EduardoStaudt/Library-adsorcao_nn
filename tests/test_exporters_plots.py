# -*- coding: utf-8 -*-
"""Testes de exporters.py e plots.py sobre um resultado sintetico.

Nao precisam dos artefatos .onnx: o que esta' em teste e' a traducao do dict de
saida para arquivo/figura, nao a rede. O resultado sintetico tem exatamente as
chaves que o predictor produz.
"""
import numpy as np
import pytest

from nnadsorption import exporters

pd = pytest.importorskip("pandas")


def resultado_sintetico(M=100):
    """Mesmas chaves de AdsorptionPredictor.predict(), com numeros de mentira."""
    t = np.linspace(0.0, 600.0, M)
    y_forte = np.clip((t - 200.0) / 200.0, 0.0, 1.0) * 0.5
    return {
        "tbreak": 200.0, "tsat": 400.0, "TF": 600.0, "tst": 300.0,
        "pi_max": 0.98, "severidade": 0.42,
        "tst_por_componente": [180.0, 300.0],
        "t_points": t.tolist(),
        "y_carrier_points": (1.0 - y_forte).tolist(),
        "y_forte_points": y_forte.tolist(),
        "T_out_points": (303.0 + 8.0 * y_forte).tolist(),
        "M": M,
        "avisos_faixa": [],
    }


# --- CSV de uma predicao ---

def test_csv_tem_as_duas_secoes(tmp_path):
    r = resultado_sintetico()
    destino = tmp_path / "saida.csv"
    assert exporters.to_csv(r, str(destino)) == str(destino)
    assert destino.exists()

    linhas = destino.read_text(encoding="utf-8").splitlines()
    assert linhas[0] == "grandeza,valor,unidade"
    assert linhas[1].startswith("tbreak,200.0")
    # linha em branco separa as secoes, e a tabela de curvas vem depois
    vazia = linhas.index("")
    assert linhas[vazia + 1] == "t,y_forte,y_carrier,T_out"
    assert len(linhas) - (vazia + 2) == r["M"]


def test_curvas_do_csv_relem_com_pandas(tmp_path):
    r = resultado_sintetico()
    destino = tmp_path / "saida.csv"
    exporters.to_csv(r, str(destino))

    linhas = destino.read_text(encoding="utf-8").splitlines()
    curvas = pd.read_csv(destino, skiprows=linhas.index("") + 1)
    assert list(curvas.columns) == ["t", "y_forte", "y_carrier", "T_out"]
    assert len(curvas) == r["M"]
    np.testing.assert_allclose(curvas["t"], r["t_points"])
    np.testing.assert_allclose(curvas["T_out"], r["T_out_points"])


# --- XLSX de uma predicao ---

def test_xlsx_tem_as_abas_escalares_e_curvas(tmp_path):
    pytest.importorskip("openpyxl")
    r = resultado_sintetico()
    destino = tmp_path / "saida.xlsx"
    exporters.to_xlsx(r, str(destino))
    assert destino.exists()

    abas = pd.read_excel(destino, sheet_name=None)
    assert set(abas) == {"Escalares", "Curvas"}
    assert list(abas["Escalares"]["grandeza"]) == exporters.SCALAR_KEYS
    assert list(abas["Curvas"].columns) == ["t", "y_forte", "y_carrier", "T_out"]
    assert len(abas["Curvas"]) == r["M"]


# --- lote ---

def test_lote_csv_tem_uma_linha_de_resumo_por_experimento(tmp_path):
    lote = [resultado_sintetico(), resultado_sintetico()]
    lote[1]["tbreak"] = 250.0
    destino = tmp_path / "lote.csv"
    exporters.batch_to_csv(lote, str(destino))

    linhas = destino.read_text(encoding="utf-8").splitlines()
    resumo = pd.read_csv(destino, nrows=len(lote))
    assert list(resumo["experimento"]) == [0, 1]
    assert list(resumo["tbreak"]) == [200.0, 250.0]

    curvas = pd.read_csv(destino, skiprows=linhas.index("") + 1)
    assert list(curvas.columns)[0] == "experimento"
    assert len(curvas) == 2 * lote[0]["M"]


def test_lote_xlsx_tem_resumo_e_curvas(tmp_path):
    pytest.importorskip("openpyxl")
    lote = [resultado_sintetico(), resultado_sintetico()]
    destino = tmp_path / "lote.xlsx"
    exporters.batch_to_xlsx(lote, str(destino))

    abas = pd.read_excel(destino, sheet_name=None)
    assert set(abas) == {"Resumo", "Curvas"}
    assert len(abas["Resumo"]) == 2
    assert set(abas["Curvas"]["experimento"]) == {0, 1}


def test_lote_vazio_e_erro(tmp_path):
    with pytest.raises(ValueError):
        exporters.batch_to_csv([], str(tmp_path / "x.csv"))


# --- erros claros ---

def test_chave_faltando_diz_qual_e(tmp_path):
    r = resultado_sintetico()
    del r["tsat"]
    with pytest.raises(KeyError, match="tsat"):
        exporters.to_csv(r, str(tmp_path / "x.csv"))


def test_curvas_de_tamanhos_diferentes_sao_erro(tmp_path):
    r = resultado_sintetico()
    r["T_out_points"] = r["T_out_points"][:50]
    with pytest.raises(ValueError, match="comprimentos diferentes"):
        exporters.to_csv(r, str(tmp_path / "x.csv"))


# --- plots ---

class TestPlots:
    """Os graficos so' precisam gerar sem erro e conter as linhas certas."""

    @pytest.fixture(autouse=True)
    def _matplotlib(self):
        pytest.importorskip("matplotlib")

    def test_breakthrough_traca_forte_carreador_e_os_tempos(self):
        from nnadsorption import plots
        r = resultado_sintetico()
        fig = plots.plot_breakthrough(r)
        ax = fig.axes[0]
        # 2 curvas + 2 verticais (tbreak, tsat)
        assert len(ax.lines) == 4
        np.testing.assert_allclose(ax.lines[0].get_ydata(), r["y_forte_points"])
        np.testing.assert_allclose(ax.lines[1].get_ydata(), r["y_carrier_points"])
        assert ax.get_xlabel() == "tempo [s]"

    def test_breakthrough_sem_carreador(self):
        from nnadsorption import plots
        fig = plots.plot_breakthrough(resultado_sintetico(), show_carrier=False)
        assert len(fig.axes[0].lines) == 3   # forte + 2 verticais

    def test_temperature_traca_T_out(self):
        from nnadsorption import plots
        r = resultado_sintetico()
        fig = plots.plot_temperature(r)
        ax = fig.axes[0]
        np.testing.assert_allclose(ax.lines[0].get_ydata(), r["T_out_points"])
        assert ax.get_ylabel() == "T [K]"

    def test_ax_do_chamador_e_respeitado(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from nnadsorption import plots

        r = resultado_sintetico()
        fig, (a1, a2) = plt.subplots(2, 1)
        assert plots.plot_breakthrough(r, ax=a1) is fig
        assert plots.plot_temperature(r, ax=a2) is fig
        assert len(a1.lines) == 4 and len(a2.lines) == 3
        plt.close(fig)

    def test_save_all_plots_grava_os_dois_png(self, tmp_path):
        from nnadsorption import plots
        caminhos = plots.save_all_plots(resultado_sintetico(), out_dir=str(tmp_path))
        assert len(caminhos) == 2
        for c in caminhos:
            assert c.endswith(".png")
            assert (tmp_path / c.split("\\")[-1].split("/")[-1]).exists()

    def test_chave_faltando_no_plot_diz_qual_e(self):
        from nnadsorption import plots
        r = resultado_sintetico()
        del r["T_out_points"]
        with pytest.raises(KeyError, match="T_out_points"):
            plots.plot_temperature(r)
