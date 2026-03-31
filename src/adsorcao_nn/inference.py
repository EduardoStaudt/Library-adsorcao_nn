import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from .defaults import ORDEM_INPUTS, VALORES_PADRAO_MAP


ASSETS_DIR = Path(__file__).resolve().parent / "assets"


@lru_cache(maxsize=1)
def _carregar_modelo():
    import tensorflow as tf

    caminho_modelo = ASSETS_DIR / "best_model.keras"

    def weighted_mse(y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred), axis=-1)

    return tf.keras.models.load_model(
        caminho_modelo,
        custom_objects={"weighted_mse": weighted_mse},
        compile=False,
    )


@lru_cache(maxsize=1)
def _carregar_scaler_input():
    caminho = ASSETS_DIR / "scaler_input.save"
    return joblib.load(caminho)


@lru_cache(maxsize=1)
def _carregar_scaler_output():
    caminho = ASSETS_DIR / "scaler_output.save"
    return joblib.load(caminho)


@lru_cache(maxsize=1)
def _carregar_metadata():
    caminho = ASSETS_DIR / "model_meta.json"
    if caminho.exists():
        with open(caminho, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _montar_parametros(kwargs: dict) -> dict:
    params = dict(VALORES_PADRAO_MAP)

    for chave, valor in kwargs.items():
        if chave not in VALORES_PADRAO_MAP:
            raise ValueError(f"Parâmetro desconhecido: {chave}")
        params[chave] = valor

    params["Nz"] = int(params["Nz"])
    return params


def _montar_vetor_entrada(params: dict) -> np.ndarray:
    valores = [params[chave] for chave in ORDEM_INPUTS]
    return np.array([valores], dtype=np.float32)


def _inverter_saida(y_pred_scaled):
    scaler_output = _carregar_scaler_output()

    y_pred_scaled = np.asarray(y_pred_scaled)

    if y_pred_scaled.ndim == 1:
        y_pred_scaled = y_pred_scaled.reshape(1, -1)

    y_pred = scaler_output.inverse_transform(y_pred_scaled)
    return y_pred.reshape(-1)


def _extrair_saidas(y_pred_flat, params):
    metadata = _carregar_metadata()

    y_pred_flat = np.asarray(y_pred_flat).reshape(-1)

    block_size = int(metadata.get("block_size", params["Nz"]))
    y_dim = int(metadata.get("y_dim", len(y_pred_flat)))
    final_cols = metadata.get("final_cols", [])

    if len(y_pred_flat) != y_dim:
        raise ValueError(
            f"Tamanho da saída inesperado: {len(y_pred_flat)}. "
            f"Esperado pelo metadata: {y_dim}."
        )

    n_finais = len(final_cols) if final_cols else 4
    esperado = n_finais + 4 * block_size

    if len(y_pred_flat) != esperado:
        raise ValueError(
            f"Saída incompatível com metadata. "
            f"len(y_pred_flat)={len(y_pred_flat)}, esperado={esperado}."
        )

    i = 0

    c_out_final = float(y_pred_flat[i]); i += 1
    q_out_final = float(y_pred_flat[i]); i += 1
    t_out_final = float(y_pred_flat[i]); i += 1
    n_ads_final = float(y_pred_flat[i]); i += 1

    c_z = y_pred_flat[i:i + block_size]; i += block_size
    q_z = y_pred_flat[i:i + block_size]; i += block_size
    t_z = y_pred_flat[i:i + block_size]; i += block_size
    qtot_t = y_pred_flat[i:i + block_size]; i += block_size

    z = np.linspace(0.0, float(params["L"]), block_size)

    qtot_final = n_ads_final

    return {
        "z": z.tolist(),
        "C_z": c_z.tolist(),
        "q_z": q_z.tolist(),
        "T_z": t_z.tolist(),
        "Qtot_final": qtot_final,
        "C_out_final": c_out_final,
        "q_out_final": q_out_final,
        "T_out_final": t_out_final,
        "N_ads_final": n_ads_final,
    }


def rodar_modelo(**kwargs) -> dict:
    params = _montar_parametros(kwargs)

    x = _montar_vetor_entrada(params)
    scaler_input = _carregar_scaler_input()
    modelo = _carregar_modelo()

    x_scaled = scaler_input.transform(x)
    y_pred_scaled = modelo.predict(x_scaled, verbose=0)
    y_pred_flat = _inverter_saida(y_pred_scaled)
    outputs = _extrair_saidas(y_pred_flat, params)

    return {
        "inputs": params,
        "outputs": outputs,
    }