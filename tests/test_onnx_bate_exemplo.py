# -*- coding: utf-8 -*-
"""Compara a biblioteca contra `reference/exemplo_inferencia.py`, a referencia
canonica do orientador.

O exemplo e' a verdade: se estes testes falharem, e' a lib que esta' errada.
Cada etapa da cascata e' comparada isoladamente (contrato, enriquecimento, tst,
malha tau) alem do resultado final, para que uma falha aponte ONDE divergiu em
vez de so' dizer "as curvas nao batem".
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from nnadsorption import contract, features, isotherm, timegrid
from nnadsorption.predictor import AdsorptionPredictor

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "reference"
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "nnadsorption" / "artifacts"

TOL = 1e-4


def _carrega_referencia():
    """Importa exemplo_inferencia.py da pasta reference/ (com seus vizinhos)."""
    if str(REFERENCE_DIR) not in sys.path:
        sys.path.insert(0, str(REFERENCE_DIR))
    spec = importlib.util.spec_from_file_location(
        "exemplo_inferencia", REFERENCE_DIR / "exemplo_inferencia.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ort = pytest.importorskip("onnxruntime")
EX = _carrega_referencia()
import contrato_io_22 as CIO  # noqa: E402  (vem do sys.path de reference/)
import features_22 as F22  # noqa: E402

MODELOS_PRESENTES = (ARTIFACTS_DIR / "modelo_tempos_v22.onnx").exists() and \
                    (ARTIFACTS_DIR / "modelo_forma_v22.onnx").exists()
precisa_modelos = pytest.mark.skipif(
    not MODELOS_PRESENTES, reason="artefatos .onnx v22 ausentes em nnadsorption/artifacts/"
)


# --- casos de teste: entradas dentro do dominio de treino ---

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


def _amostra_aleatoria(rng):
    """Sorteia uma entrada uniforme dentro das faixas do contrato."""
    p = {}
    for c in range(2):
        for nome in contract.PARAM_COMP_NAMES:
            lo, hi = contract.X_RANGES[nome]
            p["c%d_%s" % (c, nome)] = float(rng.uniform(lo, hi))
    for nome in contract.PROP_LAYER_NAMES + contract.GLOB_NAMES:
        lo, hi = contract.X_RANGES[nome]
        p[nome] = float(rng.uniform(lo, hi))
    p["y0"] = float(rng.uniform(0.20, 0.75))
    return p


CASOS = [entrada_base(), entrada_base(L=1.2, vs=0.03, y0=0.3),
         entrada_base(P=2.5e6, Tin=315.0, Dt=0.015, c1_B_ref=0.5)]
_rng = np.random.default_rng(0)
CASOS += [_amostra_aleatoria(_rng) for _ in range(12)]


# --- 1. contrato: mesma ordem de colunas ---

def test_ordem_das_colunas_bate_com_o_contrato_do_orientador():
    nossos = contract.contract_column_names()
    assert nossos == CIO.x_column_names()
    assert contract.X_DIM == CIO.X_DIM == 31
    assert list(contract.LOG_X_IDX) == list(CIO.LOG_X_IDX) == [2, 11, 6, 15]


def test_dt_e_a_ultima_global():
    nomes = contract.x_column_names()
    assert nomes[29] == "Dt" and nomes[25] == "hw"
    assert contract.I_DT == 29


def test_faixas_batem_com_o_contrato_do_orientador():
    for nome, faixa in CIO.X_RANGES.items():
        assert contract.X_RANGES[nome] == faixa


# --- 2. enriquecimento: 31 -> 47, campo a campo ---

def test_features_batem_bit_a_bit_com_features_22():
    X = contract.build_x_matrix(CASOS)
    assert features.N_FEAT == F22.N_FEAT == 16
    assert features.NMS == F22.NMS
    np.testing.assert_array_equal(features.features_derivadas(X), F22.features_derivadas(X))
    np.testing.assert_array_equal(features.X_enriquecido(X), F22.X_enriquecido(X))
    assert features.X_enriquecido(X).shape == (len(CASOS), 47)


def test_severidade_bate_com_a_do_orientador():
    X = contract.build_x_matrix(CASOS)
    np.testing.assert_array_equal(features.severidade_regime(X), F22.severidade_regime(X))


# --- 3. tst: formula fechada ---

def test_tst_bate_com_tst_ancora_do_exemplo():
    for params in CASOS:
        x31 = contract.build_x_vector(params)
        nosso = isotherm.tst_ancora(x31)
        deles = EX.tst_ancora(x31)
        assert nosso == pytest.approx(deles, rel=1e-12, abs=1e-9)


def test_tst_do_predictor_e_o_mesmo_tst_ancora():
    X = contract.build_x_matrix(CASOS)
    _, TF = isotherm.stoichiometric_times_batch(X)
    tst = TF / isotherm.TF_FACTOR
    for i, params in enumerate(CASOS):
        assert tst[i] == pytest.approx(EX.tst_ancora(contract.build_x_vector(params)))


# --- 4. malha tau ---

def test_grid_tau_bate_com_a_do_exemplo():
    for tb_f, ts_f in [(0.2, 0.6), (0.0, 1.0), (0.5, 0.51), (0.9, 1.5), (0.03, 0.04)]:
        np.testing.assert_array_equal(timegrid.grid_tau(tb_f, ts_f), EX.grid_tau(tb_f, ts_f))


def test_build_time_axis_e_tau_vezes_TF():
    tb, ts, TF = 120.0, 400.0, 900.0
    np.testing.assert_allclose(
        timegrid.build_time_axis(100, tb, ts, TF), EX.grid_tau(tb / TF, ts / TF) * TF
    )


# --- 5. cascata completa ---

@precisa_modelos
def test_cascata_completa_bate_com_o_exemplo():
    sess_t = ort.InferenceSession(str(ARTIFACTS_DIR / "modelo_tempos_v22.onnx"),
                                  providers=["CPUExecutionProvider"])
    sess_f = ort.InferenceSession(str(ARTIFACTS_DIR / "modelo_forma_v22.onnx"),
                                  providers=["CPUExecutionProvider"])
    pred = AdsorptionPredictor()

    piores = []
    nossos = pred.predict_batch(CASOS)
    for params, nosso in zip(CASOS, nossos):
        x31 = contract.build_x_vector(params)
        deles = EX.inferencia(x31, sess_t, sess_f)

        for chave_nossa, chave_deles in [("tbreak", "tb"), ("tsat", "ts"),
                                         ("TF", "TF"), ("tst", "tst"),
                                         ("pi_max", "maxprog")]:
            ref = float(deles[chave_deles])
            dif = abs(nosso[chave_nossa] - ref) / max(abs(ref), 1e-12)
            piores.append(dif)
            assert dif < TOL, "%s: %.6g vs %.6g" % (chave_nossa, nosso[chave_nossa], ref)

        for chave_nossa, chave_deles in [("t_points", "t"),
                                         ("y_carrier_points", "y_carreador"),
                                         ("y_forte_points", "y_forte"),
                                         ("T_out_points", "T")]:
            a = np.asarray(nosso[chave_nossa], float)
            b = np.asarray(deles[chave_deles], float)
            assert a.shape == b.shape
            escala = max(float(np.max(np.abs(b))), 1e-12)
            dif = float(np.max(np.abs(a - b))) / escala
            piores.append(dif)
            assert dif < TOL, "%s: dif relativa maxima %.3e" % (chave_nossa, dif)

    print("\ndiferenca relativa maxima lib vs exemplo: %.3e" % max(piores))


@precisa_modelos
def test_predict_de_um_bate_com_o_lote():
    pred = AdsorptionPredictor()
    lote = pred.predict_batch(CASOS)
    for params, do_lote in zip(CASOS, lote):
        um = pred.predict(params)
        assert um["tbreak"] == pytest.approx(do_lote["tbreak"])
        np.testing.assert_allclose(um["y_forte_points"], do_lote["y_forte_points"])


@precisa_modelos
def test_nao_ha_z_score_na_cascata():
    """Se alguem reintroduzir a normalizacao, a saida deixa de bater com o
    exemplo — mas este teste falha mais cedo e diz por que: os grafos recebem
    numeros fisicos, entao x47 precisa ter a MESMA escala do X cru."""
    X = contract.build_x_matrix([entrada_base()])
    x47 = features.X_enriquecido(X, logar=True)
    j_P = contract.x_column_names().index("P")
    assert x47[0, j_P] == pytest.approx(1e6), "coluna P foi normalizada em algum lugar"
