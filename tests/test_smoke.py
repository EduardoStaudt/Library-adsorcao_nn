# -*- coding: utf-8 -*-
"""Fumaca: a lib importa, o contrato fecha e uma predicao real sai sensata.

Nao compara contra a referencia (isso e' test_onnx_bate_exemplo.py); so' confere
que a cascata roda de ponta a ponta com os artefatos de verdade e devolve numeros
fisicamente plausiveis.
"""
from pathlib import Path

import numpy as np
import pytest

import nnadsorption
from nnadsorption import contract, features, isotherm, timegrid
from nnadsorption.predictor import AdsorptionPredictor

ARTIFACTS_DIR = Path(nnadsorption.__file__).resolve().parent / "artifacts"
MODELOS_PRESENTES = (ARTIFACTS_DIR / "modelo_tempos_v22.onnx").exists() and \
                    (ARTIFACTS_DIR / "modelo_forma_v22.onnx").exists()


def entrada_base(**troca):
    p = {}
    for c in range(2):
        p.update({
            "c%d_qm_ref" % c: 8.0, "c%d_k2" % c: -0.02, "c%d_B_ref" % c: 0.1,
            "c%d_k4" % c: 1500.0, "c%d_n_ref" % c: 1.0, "c%d_k6" % c: 0.0,
            "c%d_kL" % c: 0.1, "c%d_dH" % c: 25000.0, "c%d_Cpg" % c: 29.0,
        })
    p.update({
        "eb": 0.4, "rho_b": 650.0, "Cps": 1000.0, "vs": 0.01, "Tin": 298.0,
        "P": 1e6, "L": 0.5, "hw": 50.0, "lam": 0.4, "dp": 2e-3, "Dm": 1e-5,
        "Dt": 0.035, "y0": 0.5,
    })
    p.update(troca)
    return p


# --- contrato e enriquecimento ---

def test_contrato_tem_31_colunas_com_nomes_unicos():
    nomes = contract.x_column_names()
    assert len(nomes) == contract.X_DIM == 31
    assert len(set(nomes)) == 31


def test_toda_coluna_tem_faixa_declarada():
    for nome in contract.x_column_names():
        assert contract._range_key(nome) in contract.X_RANGES


def test_enriquecimento_leva_31_a_47():
    X = contract.build_x_matrix([entrada_base(), entrada_base(y0=0.3)])
    Xe = features.X_enriquecido(X)
    assert Xe.shape == (2, 47)
    assert np.isfinite(Xe).all()
    # as 31 primeiras colunas continuam sendo os valores fisicos crus
    np.testing.assert_allclose(Xe[:, :31], X)


def test_severidade_fica_em_0_1():
    X = contract.build_x_matrix([entrada_base(), entrada_base(P=3e6, c1_B_ref=1.0)])
    s = features.severidade_regime(X)
    assert ((s >= 0.0) & (s <= 1.0)).all()


# --- fisica ---

def test_tst_cresce_com_o_comprimento_do_leito():
    _, TF_curto = isotherm.stoichiometric_times(entrada_base(L=0.4))
    _, TF_longo = isotherm.stoichiometric_times(entrada_base(L=1.2))
    assert TF_longo > TF_curto


def test_TF_e_capado_em_3600_s():
    # leito longo + velocidade minima + muita capacidade estoura o horizonte
    _, TF = isotherm.stoichiometric_times(
        entrada_base(L=1.5, vs=0.001, c0_qm_ref=15.0, c1_qm_ref=15.0)
    )
    assert TF == pytest.approx(isotherm.TF_CAP)


def test_malha_tau_e_monotona_e_cobre_0_a_1():
    tau = timegrid.grid_tau(0.25, 0.7)
    assert len(tau) == 100
    assert (np.diff(tau) >= 0).all()
    assert tau[0] == pytest.approx(0.0) and tau[-1] == pytest.approx(1.0)


# --- cascata com os modelos reais ---

@pytest.mark.skipif(not MODELOS_PRESENTES, reason="artefatos .onnx v22 ausentes")
def test_predicao_real_sai_fisicamente_plausivel():
    params = entrada_base(y0=0.3)          # y0 = carreador; forte alimenta a 0,7
    r = AdsorptionPredictor().predict(params)

    t = np.asarray(r["t_points"])
    y_forte = np.asarray(r["y_forte_points"])
    T = np.asarray(r["T_out_points"])

    assert 0 < r["tbreak"] < r["tsat"] < r["TF"]
    assert r["TF"] == pytest.approx(2 * r["tst"])
    assert (np.diff(t) >= 0).all() and t[-1] == pytest.approx(r["TF"])
    assert ((y_forte >= 0) & (y_forte <= 1)).all()
    # ruptura: sai limpo antes de tb e, saturado, volta a composicao da alimentacao
    assert y_forte[0] < 0.05
    assert y_forte[-1] == pytest.approx(1.0 - params["y0"], abs=0.05)
    # exotermica: a saida esquenta acima da alimentacao, mas sem absurdo
    assert T.max() >= params["Tin"] - 1.0
    assert 250.0 < T.min() and T.max() < 500.0
    assert r["avisos_faixa"] == []
