# -*- coding: utf-8 -*-
"""tests/test_predictor_binario.py — Testes do ESQUELETO do modelo binário.

Testa APENAS os métodos já implementados de verdade (isoterma de Sips, tempo
estequiométrico, roteamento de regime/severidade) e confirma que os métodos em
aberto — e a própria instanciação — levantam NotImplementedError.

As redes treinadas ainda não existem, então nada aqui carrega artefatos.

Rode:  pytest tests/test_predictor_binario.py
"""

import numpy as np
import pytest

from nnadsorption.predictor_binario import BinaryAdsorptionPredictor, INPUT_COLS


# --------------------------------------------------------------------------- #
# Contrato de entrada
# --------------------------------------------------------------------------- #
def test_input_cols_tem_28():
    assert len(INPUT_COLS) == 28
    assert len(set(INPUT_COLS)) == 28  # sem duplicatas
    # Blocos por componente com sufixos corretos.
    assert "qm_ref_1" in INPUT_COLS and "qm_ref_2" in INPUT_COLS
    assert INPUT_COLS[-1] == "y0"


# --------------------------------------------------------------------------- #
# Isoterma de Sips — valor calculado à mão
# --------------------------------------------------------------------------- #
def test_sips_valor_calculado_a_mao():
    # Com k2=k4=k6=0 e nref=1: B=Bref, n=1, qm=qm_ref, termo_i = Bref_i * p_i.
    # Comp 1: qm=2, Bref=0.5, p=2 -> termo1 = 1.0
    # Comp 2: qm=4, Bref=0.25, p=4 -> termo2 = 1.0
    # denom = 1 + (1.0 + 1.0) = 3
    # q1 = 2 * 1.0 / 3 = 0.6666...,  q2 = 4 * 1.0 / 3 = 1.3333...
    q = BinaryAdsorptionPredictor._calcular_isoterma_sips(
        p_parciais=np.array([2.0, 4.0]),
        T=298.0,
        qm_ref=np.array([2.0, 4.0]),
        k2=np.array([0.0, 0.0]),
        Bref=np.array([0.5, 0.25]),
        k4=np.array([0.0, 0.0]),
        nref=np.array([1.0, 1.0]),
        k6=np.array([0.0, 0.0]),
    )
    assert q[0] == pytest.approx(2.0 / 3.0)
    assert q[1] == pytest.approx(4.0 / 3.0)


def test_sips_usa_dependencia_de_temperatura():
    # Componente único (o outro é inerte com Bref=0) para conferir qm/B/n(T).
    # T=100: qm = 3 + (-0.01)*100 = 2 ; B = 0.2*exp(50/100)=0.2*e^0.5 ;
    # n = 1 + 100/100 = 2 ; termo = B * 2^2 = 4B ; q = 2 * 4B / (1 + 4B)
    T = 100.0
    B = 0.2 * np.exp(0.5)
    termo = B * (2.0 ** 2)
    esperado = 2.0 * termo / (1.0 + termo)
    q = BinaryAdsorptionPredictor._calcular_isoterma_sips(
        p_parciais=np.array([2.0, 0.0]),
        T=T,
        qm_ref=np.array([3.0, 0.0]),
        k2=np.array([-0.01, 0.0]),
        Bref=np.array([0.2, 0.0]),
        k4=np.array([50.0, 0.0]),
        nref=np.array([1.0, 1.0]),
        k6=np.array([100.0, 0.0]),
    )
    assert q[0] == pytest.approx(esperado)
    assert q[1] == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Tempo estequiométrico — valor calculado à mão
# --------------------------------------------------------------------------- #
def test_tempo_estequiometrico_calculado_a_mao():
    # L/vs = 1/0.01 = 100 ; eps_b=0.4 ; rho_b=500
    # t_st_1 = 100 * (0.4 + 500*1/10) = 100 * 50.4 = 5040
    # t_st_2 = 100 * (0.4 + 500*2/10) = 100 * 100.4 = 10040
    t_st = BinaryAdsorptionPredictor._calcular_tempo_estequiometrico(
        L=1.0, vs=0.01, eps_b=0.4, rho_b=500.0,
        q_star_alim=np.array([1.0, 2.0]),
        c_alim=np.array([10.0, 10.0]),
    )
    assert t_st[0] == pytest.approx(5040.0)
    assert t_st[1] == pytest.approx(10040.0)


# --------------------------------------------------------------------------- #
# Roteamento por regime (via y0)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("y0, regime", [
    (0.20, "minoritario"),   # limite inferior inclusivo
    (0.30, "minoritario"),
    (0.499, "minoritario"),
    (0.50, "dominante"),     # limite: 0,50 pertence ao dominante
    (0.60, "dominante"),
    (0.75, "dominante"),     # limite superior inclusivo
])
def test_rotear_regime_valido(y0, regime):
    assert BinaryAdsorptionPredictor._rotear_regime(y0) == regime


@pytest.mark.parametrize("y0", [0.0, 0.10, 0.199, 0.751, 0.80, 1.0])
def test_rotear_regime_fora_do_dominio(y0):
    with pytest.raises(ValueError):
        BinaryAdsorptionPredictor._rotear_regime(y0)


# --------------------------------------------------------------------------- #
# Roteamento por severidade (índice já calculado)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("indice, rede", [
    (0.0, "2a"),
    (0.3, "2a"),
    (0.499, "2a"),
    (0.5, "2b"),     # limite: 0,5 vai para 2b
    (0.6, "2b"),
    (0.699, "2b"),
])
def test_rotear_severidade_valido(indice, rede):
    assert BinaryAdsorptionPredictor._rotear_severidade(indice) == rede


@pytest.mark.parametrize("indice", [0.7, 0.71, 1.0, -0.1])
def test_rotear_severidade_fora_do_dominio(indice):
    with pytest.raises(ValueError):
        BinaryAdsorptionPredictor._rotear_severidade(indice)


# --------------------------------------------------------------------------- #
# Métodos em aberto e instanciação devem levantar NotImplementedError
# --------------------------------------------------------------------------- #
def test_init_levanta_not_implemented():
    with pytest.raises(NotImplementedError):
        BinaryAdsorptionPredictor()


def test_enriquecer_features_levanta_not_implemented():
    # Chamado sem instanciar (self=None): o método levanta antes de usar self.
    with pytest.raises(NotImplementedError):
        BinaryAdsorptionPredictor._enriquecer_features(
            None, np.zeros(28), np.zeros(2)
        )


def test_reconstruir_eixo_tempo_levanta_not_implemented():
    with pytest.raises(NotImplementedError):
        BinaryAdsorptionPredictor._reconstruir_eixo_tempo(
            None, np.linspace(0, 1, 10), t_b=1.0, t_s=2.0, T_F=3.0
        )


def test_predict_bate_no_primeiro_not_implemented():
    """predict deve rodar os passos reais e parar no enriquecimento 28→43."""
    # Instância sem __init__ (que levantaria antes de chegarmos ao predict).
    pred = object.__new__(BinaryAdsorptionPredictor)

    comp1 = {"qm_ref_1": 2.0, "k2_1": 0.0, "Bref_1": 0.5, "k4_1": 0.0,
             "nref_1": 1.0, "k6_1": 0.0, "kL_1": 0.1, "dH_1": 20.0}
    comp2 = {"qm_ref_2": 4.0, "k2_2": 0.0, "Bref_2": 0.25, "k4_2": 0.0,
             "nref_2": 1.0, "k6_2": 0.0, "kL_2": 0.1, "dH_2": 20.0}
    resto = {"eps_b": 0.4, "rho_b": 500.0, "cp_s": 1000.0,
             "vs": 0.01, "T_in": 298.0, "P": 1.0, "L": 1.0, "hw": 50.0,
             "lambda_ax": 0.5, "dp": 2.0, "Dm": 1e-5, "y0": 0.5}
    payload = {**comp1, **comp2, **resto}

    with pytest.raises(NotImplementedError):
        pred.predict(payload)


def test_predict_input_faltando_levanta_key_error():
    pred = object.__new__(BinaryAdsorptionPredictor)
    with pytest.raises(KeyError):
        pred.predict({"y0": 0.5})  # faltam os outros 27
