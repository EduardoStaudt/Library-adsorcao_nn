# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import contract, features, isotherm, timegrid

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

TEMPOS_FILE = "modelo_tempos_v22.onnx"
FORMA_FILE = "modelo_forma_v22.onnx"


class AdsorptionPredictor:
    def __init__(self, artifacts_dir: Optional[Path] = None,
                 validate_inputs: bool = True) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
        self.validate_inputs = validate_inputs
        self._loaded = False
        self.sess_tempos = None
        self.sess_forma = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import onnxruntime as ort

        def load(fname):
            path = self.artifacts_dir / fname
            if not path.exists():
                raise FileNotFoundError(
                    "Artefato ausente: %s. Copie os modelos v22 do orientador "
                    "para %s (ver artifacts/README.md)." % (fname, self.artifacts_dir)
                )
            return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        self.sess_tempos = load(TEMPOS_FILE)
        self.sess_forma = load(FORMA_FILE)
        self._loaded = True

    @staticmethod
    def _run(sess, x: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        nome_in = sess.get_inputs()[0].name
        if batch_size is None or batch_size >= x.shape[0]:
            return sess.run(None, {nome_in: x})[0]
        partes = [sess.run(None, {nome_in: x[i:i + batch_size]})[0]
                  for i in range(0, x.shape[0], batch_size)]
        return np.concatenate(partes, axis=0)

    def predict(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return self.predict_batch([params])[0]

    def predict_batch(self, params_list: Sequence[Dict[str, Any]],
                      batch_size: Optional[int] = None) -> List[Dict[str, Any]]:
        self._ensure_loaded()

        X = contract.build_x_matrix(list(params_list))
        n = X.shape[0]
        avisos = contract.validate_batch(X) if self.validate_inputs else [[] for _ in range(n)]

        xl = features.X_enriquecido(X, logar=True)
        for j in list(contract.LOG_X_IDX):
            xl[:, j] = np.log(np.maximum(xl[:, j], 1e-30))
        xl = xl.astype(np.float32)

        tst_i, TF_fis = isotherm.stoichiometric_times_batch(X)
        tst = TF_fis / isotherm.TF_FACTOR

        yt = self._run(self.sess_tempos, xl, batch_size)
        tb = np.exp(yt[:, 0].astype(np.float64)) * tst
        ts = np.exp(yt[:, 1].astype(np.float64)) * tst
        pi_max = yt[:, 2].astype(np.float64)
        TF = isotherm.TF_FACTOR * tst

        extra = np.stack([
            yt[:, 0],
            yt[:, 1],
            np.full(n, np.log(2.0), dtype=yt.dtype),
            yt[:, 2],
        ], axis=1)
        xf = np.concatenate([xl, extra], axis=1).astype(np.float32)

        yf = self._run(self.sess_forma, xf, batch_size)
        M = yf.shape[1] // 2
        carrier = np.clip(yf[:, :M].astype(np.float64), 0.0, 1.0)
        Tout = yf[:, M:2 * M].astype(np.float64)
        forte = 1.0 - carrier

        sev = features.severidade_regime(X)

        resultados: List[Dict[str, Any]] = []
        for i in range(n):
            t_points = timegrid.build_time_axis(M, float(tb[i]), float(ts[i]), float(TF[i]))
            resultados.append({
                "tbreak": float(tb[i]), "tsat": float(ts[i]),
                "TF": float(TF[i]), "tst": float(tst[i]),
                "pi_max": float(pi_max[i]), "severidade": float(sev[i]),
                "tst_por_componente": tst_i[i].tolist(),
                "t_points": t_points.tolist(),
                "y_carrier_points": carrier[i].tolist(),
                "y_forte_points": forte[i].tolist(),
                "T_out_points": Tout[i].tolist(),
                "M": M,
                "avisos_faixa": avisos[i],
            })
        return resultados


_singleton: Optional[AdsorptionPredictor] = None


def get_predictor(artifacts_dir: Optional[Path] = None) -> AdsorptionPredictor:
    global _singleton
    if _singleton is None:
        _singleton = AdsorptionPredictor(artifacts_dir=artifacts_dir)
    return _singleton
