# -*- coding: utf-8 -*-
"""tests/test_predictor.py — Testes básicos da biblioteca.

Rode:  pytest
"""

import pandas as pd
import pytest

from nnadsorption import AdsorptionPredictor


INPUTS = {
    "L": 0.30, "Nz": 50, "eps": 0.40, "rho_B": 800.0, "u": 0.10,
    "D_ax": 1e-5, "kL": 0.5, "qmax": 3.0, "b": 0.2, "n": 1.0,
    "lam_z": 0.5, "rho_g": 1.2, "cp_g": 1000.0, "cp_s": 900.0,
    "D_col": 0.05, "h_w": 10.0, "T_wall": 298.0, "dH": -45000.0,
    "dt": 0.1, "t_end": 100.0, "C_in": 1.0, "T_in": 298.0,
}


@pytest.fixture(scope="module")
def pred():
    return AdsorptionPredictor()


def test_predict_keys(pred):
    """A predição deve devolver todas as chaves esperadas."""
    r = pred.predict(INPUTS)
    for k in ("C_out_final", "q_out_final", "T_out_final",
                "N_ads_final", "Qtot_final",
                "z_points", "C_z_points", "q_z_points", "T_z_points"):
        assert k in r


def test_profile_lengths(pred):
    """Os perfis devem ter block_size pontos."""
    r = pred.predict(INPUTS)
    n = pred.block_size
    assert len(r["C_z_points"]) == n
    assert len(r["q_z_points"]) == n
    assert len(r["T_z_points"]) == n


def test_missing_input_raises(pred):
    """Faltar um input deve levantar KeyError."""
    bad = dict(INPUTS)
    del bad["L"]
    with pytest.raises(KeyError):
        pred.predict(bad)


def test_alias_accepted(pred):
    """rho_b e kl (minúsculos) devem ser aceitos como aliases."""
    aliased = dict(INPUTS)
    aliased["rho_b"] = aliased.pop("rho_B")
    aliased["kl"] = aliased.pop("kL")
    r = pred.predict(aliased)
    assert "C_out_final" in r


def test_export_csv(pred, tmp_path):
    """Exportação CSV deve gerar arquivo legível."""
    out = tmp_path / "saida.csv"
    pred.predict_to_csv(INPUTS, str(out))
    df = pd.read_csv(out)
    assert len(df) > 0
