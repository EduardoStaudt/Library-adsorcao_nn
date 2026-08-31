# -*- coding: utf-8 -*-
"""Testes do modo lote: matriz de entrada, validacao por linha e cascata.

A cascata roda com duas sessoes ONNX de mentira (`_SessaoFake`) que devolvem
zeros do tamanho certo. Isso testa a parte que e' nossa — montagem da matriz,
formato da saida, uma chamada por rede, ordem preservada — sem depender dos
artefatos. A comparacao contra os modelos reais esta em
tests/test_onnx_bate_exemplo.py.
"""
import numpy as np
import pytest

from nnadsorption import contract, isotherm
from nnadsorption.predictor import AdsorptionPredictor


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


# --- matriz de entrada ---

def test_matriz_tem_uma_linha_por_experimento():
    X = contract.build_x_matrix([entrada_base(), entrada_base(y0=0.6)])
    assert X.shape == (2, contract.X_DIM)
    assert X[1, contract.x_column_names().index("y0")] == 0.6


def test_matriz_diz_qual_linha_esta_incompleta():
    with pytest.raises(KeyError, match="linha 1"):
        contract.build_x_matrix([entrada_base(), {"y0": 0.5}])


def test_lote_vazio_e_erro():
    with pytest.raises(ValueError):
        contract.build_x_matrix([])


# --- validacao de faixa ---

def test_fora_da_faixa_avisa_so_na_linha_errada():
    X = contract.build_x_matrix([entrada_base(), entrada_base(L=99.0)])
    avisos = contract.validate_batch(X)
    assert avisos[0] == []
    assert len(avisos[1]) == 1 and "L = 99" in avisos[1][0]


def test_validate_de_uma_linha_concorda_com_o_lote():
    X = contract.build_x_matrix([entrada_base(vs=10.0)])
    assert contract.validate(X[0]) == contract.validate_batch(X)[0]


# --- fisica vetorizada ---

def test_tst_em_lote_bate_com_o_de_uma_linha():
    entradas = [entrada_base(), entrada_base(L=1.2), entrada_base(vs=0.03)]
    X = contract.build_x_matrix(entradas)
    tst_lote, TF_lote = isotherm.stoichiometric_times_batch(X)
    for i, e in enumerate(entradas):
        tst_um, TF_um = isotherm.stoichiometric_times(e)
        assert np.allclose(tst_um, tst_lote[i])
        assert TF_um == pytest.approx(TF_lote[i])


# --- cascata com sessoes ONNX de mentira ---

class _SessaoFake:
    """Sessao ONNX que devolve zeros [N, n_saidas] e conta quantas vezes rodou."""

    def __init__(self, n_entradas, n_saidas):
        self.n_entradas = n_entradas
        self.n_saidas = n_saidas
        self.chamadas = 0
        self.ultimo_n = 0
        self.ultimo_dtype = None

    def get_inputs(self):
        class _E:
            name = "x"
        return [_E()]

    def run(self, _saidas, feeds):
        x = feeds["x"]
        assert x.shape[1] == self.n_entradas, \
            "entrada [%d] != esperado [%d]" % (x.shape[1], self.n_entradas)
        self.chamadas += 1
        self.ultimo_n = x.shape[0]
        self.ultimo_dtype = x.dtype
        return [np.zeros((x.shape[0], self.n_saidas), dtype=np.float32)]


def _predictor_fake(M=100):
    pred = AdsorptionPredictor()
    pred.sess_tempos = _SessaoFake(47, 3)
    pred.sess_forma = _SessaoFake(51, 2 * M)
    pred._loaded = True
    return pred


def test_cascata_roda_a_rede_uma_vez_so_para_o_lote_inteiro():
    pred = _predictor_fake()
    resultados = pred.predict_batch([entrada_base() for _ in range(50)])

    assert len(resultados) == 50
    assert pred.sess_tempos.chamadas == 1 and pred.sess_tempos.ultimo_n == 50
    assert pred.sess_forma.chamadas == 1 and pred.sess_forma.ultimo_n == 50


def test_entrada_dos_grafos_e_float32():
    pred = _predictor_fake()
    pred.predict(entrada_base())
    assert pred.sess_tempos.ultimo_dtype == np.float32
    assert pred.sess_forma.ultimo_dtype == np.float32


def test_batch_size_parte_o_lote_em_pedacos():
    pred = _predictor_fake()
    pred.predict_batch([entrada_base() for _ in range(10)], batch_size=4)
    assert pred.sess_tempos.chamadas == 3   # 4 + 4 + 2
    assert pred.sess_forma.chamadas == 3


def test_saida_do_lote_tem_escalares_e_curvas():
    pred = _predictor_fake()
    r = pred.predict_batch([entrada_base()])[0]

    for chave in ("tbreak", "tsat", "TF", "tst", "pi_max", "severidade"):
        assert isinstance(r[chave], float)
    assert len(r["t_points"]) == r["M"] == 100
    assert len(r["y_forte_points"]) == 100
    assert len(r["y_carrier_points"]) == 100
    assert len(r["T_out_points"]) == 100
    # conservacao de massa: y_forte = 1 - y_carrier
    assert np.allclose(np.array(r["y_forte_points"]) + np.array(r["y_carrier_points"]), 1.0)


def test_predict_de_um_e_o_lote_de_tamanho_um():
    pred = _predictor_fake()
    um = pred.predict(entrada_base())
    lote = pred.predict_batch([entrada_base()])[0]
    assert um.keys() == lote.keys()
    assert um["tbreak"] == pytest.approx(lote["tbreak"])


def test_ordem_do_lote_e_preservada():
    pred = _predictor_fake()
    entradas = [entrada_base(L=0.4), entrada_base(L=0.8), entrada_base(L=1.2)]
    resultados = pred.predict_batch(entradas)
    # TF cresce com L (mais leito, mais tempo) — confere que nao embaralhou
    assert resultados[0]["TF"] < resultados[1]["TF"] < resultados[2]["TF"]
