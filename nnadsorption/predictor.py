# -*- coding: utf-8 -*-
"""predictor.py — Núcleo de inferência da cascata V3 (2 redes: tempos + forma).

Carrega os 2 modelos treinados + scalers e executa a predição de ponta a ponta:

    entrada (31 params) ─► enriquece (→47) ─► rede TEMPOS ─► tb, ts, πmax
                                    │                            │
                                    └──────► + tempos + πmax ─► rede FORMA
                                                                 │
                                                    y0(τ), y1(τ), Tout(τ)  [200]
                                                                 │
                                            reconstrói eixo de tempo (tb,ts,TF)
                                                                 │
                                                    curva de ruptura em segundos

PRINCÍPIO CENTRAL (herdado da lib mono-gás): TUDO que é dimensão/escala é lido
dos metadados (xmu/xsd/ymu/ysd, M, flags). Nada de shapes hardcoded. Quando o
orientador treinar de novo (mais/menos features), basta trocar os artefatos.

ARTEFATOS ESPERADOS em artifacts/ (ver artifacts/README.md):
  modelo_tempos.keras   +  modelo_tempos_meta.npz
  modelo_forma.keras    +  modelo_forma_meta.npz
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from . import contract, features, isotherm, timegrid

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

# Nomes-base dos artefatos (sem extensão). Ajustáveis se o orientador nomear
# diferente — mas o ideal é padronizar nestes nomes ao dropar os arquivos.
TEMPOS_BASE = "modelo_tempos"
FORMA_BASE = "modelo_forma"


class AdsorptionPredictor:
    """Carrega os 2 modelos uma vez e prediz a partir de um dicionário de entrada.

    Uso:
        pred = AdsorptionPredictor()
        r = pred.predict({"c0_qm_ref": 3.0, "c1_qm_ref": 8.0, ..., "y0": 0.5})
        # r["t_points"], r["y_forte_points"], r["y_carrier_points"], r["T_out_points"]
    """

    def __init__(self, artifacts_dir: Optional[Path] = None,
                 validate_inputs: bool = True) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
        self.validate_inputs = validate_inputs
        self._loaded = False
        self.m_tempos = None
        self.m_forma = None
        self.meta_tempos: Dict[str, Any] = {}
        self.meta_forma: Dict[str, Any] = {}

    # ---- carga preguiçosa dos artefatos (só quando for prever) ----
    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        from tensorflow import keras  # import tardio: lib carrega sem TF instalado

        def load(base):
            kpath = self.artifacts_dir / (base + ".keras")
            mpath = self.artifacts_dir / (base + "_meta.npz")
            if not kpath.exists() or not mpath.exists():
                raise FileNotFoundError(
                    "Artefato ausente: %s(.keras/_meta.npz). "
                    "Copie os modelos V3 do orientador para %s "
                    "(ver artifacts/README.md)." % (base, self.artifacts_dir)
                )
            model = keras.models.load_model(str(kpath), compile=False)
            meta = {k: v for k, v in np.load(str(mpath)).items()}
            return model, meta

        self.m_tempos, self.meta_tempos = load(TEMPOS_BASE)
        self.m_forma, self.meta_forma = load(FORMA_BASE)
        self._loaded = True

    # ---- helpers de normalização (lê escalas do meta) ----
    @staticmethod
    def _apply_log(x_row: np.ndarray, log_idx) -> np.ndarray:
        out = x_row.copy()
        if log_idx is not None:
            idx = np.asarray(log_idx, int)
            out[idx] = np.log(np.maximum(out[idx], 1e-30))
        return out

    @staticmethod
    def _zscore(a: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
        return (a - meta["xmu"]) / meta["xsd"]

    @staticmethod
    def _unzscore(a: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
        return a * meta["ysd"] + meta["ymu"]

    # ---- API principal ----
    def predict(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_loaded()

        # 1) vetor cru X(31) + validação de faixa
        x = contract.build_x_vector(params)                     # [31]
        warnings_list = contract.validate(x) if self.validate_inputs else []

        # dicionário nomeado (para a física do tst)
        x_named = dict(zip(contract.x_column_names(), x.tolist()))

        # 2) tempo estequiométrico (âncora) — física, não aprendida
        tst_i, TF = isotherm.stoichiometric_times(x_named)
        tst = TF / isotherm.TF_FACTOR

        # 3) enriquecimento (31 → 31 + n_features); log nas colunas cruas certas
        log_idx = self.meta_tempos.get("log_x_idx", contract.LOG_X_IDX)
        x_log = self._apply_log(x, log_idx)
        Xe = features.enrich(x_log[None, :], logar=True)[0]     # [n_enriq]

        # confere dimensão contra o modelo (metadata-driven)
        n_in_tempos = int(self.meta_tempos["xmu"].shape[0])
        if Xe.shape[0] != n_in_tempos:
            raise ValueError(
                "Dimensão do vetor enriquecido (%d) != entrada do modelo de "
                "tempos (%d). O módulo features.py precisa casar com o treino "
                "V3 do orientador." % (Xe.shape[0], n_in_tempos)
            )

        # 4) rede TEMPOS → [log(tb/tst), log(ts/tst), πmax]
        z = self._zscore(Xe[None, :], self.meta_tempos)
        yt = self._unzscore(self.m_tempos.predict(z, verbose=0), self.meta_tempos)[0]
        tb = float(np.exp(yt[0]) * tst)
        ts = float(np.exp(yt[1]) * tst)
        pi_max = float(yt[2])

        # 5) monta entrada da rede FORMA = enriquecido + 3 tempos(log-ratios) + πmax
        ft = np.array([
            np.log(max(tb / tst, 1e-6)),
            np.log(max(ts / tst, 1e-6)),
            np.log(max(TF / tst, 1e-6)),
        ])
        Xf = np.concatenate([Xe, ft, [pi_max]])
        n_in_forma = int(self.meta_forma["xmu"].shape[0])
        if Xf.shape[0] != n_in_forma:
            raise ValueError(
                "Entrada da rede de forma (%d) != esperado (%d). Verificar "
                "ordem tempos+πmax vs. treino V3." % (Xf.shape[0], n_in_forma)
            )

        # 6) rede FORMA → 200 = carrier[M] + Tout[M]
        zf = self._zscore(Xf[None, :], self.meta_forma)
        yp = self._unzscore(self.m_forma.predict(zf, verbose=0), self.meta_forma)[0]
        M = int(self.meta_forma.get("M", len(yp) // 2))
        carrier = np.clip(yp[:M], 0.0, 1.0)     # y0(τ) normalizado
        Tout = yp[M:2 * M]
        forte = 1.0 - carrier                    # conservação de massa embutida

        # 7) reconstrói eixo de tempo real [s]  (SLOT: grade τ — ver timegrid.py)
        t_points = timegrid.build_time_axis(M, tb, ts, TF)

        result: Dict[str, Any] = {
            # escalares
            "tbreak": tb, "tsat": ts, "TF": TF, "tst": tst, "pi_max": pi_max,
            "tst_por_componente": tst_i.tolist(),
            # curvas (comprimento M)
            "t_points": t_points.tolist(),
            "y_carrier_points": carrier.tolist(),
            "y_forte_points": forte.tolist(),
            "T_out_points": Tout.tolist(),
            # meta útil
            "M": M,
            "avisos_faixa": warnings_list,
        }
        return result


_singleton: Optional[AdsorptionPredictor] = None


def get_predictor(artifacts_dir: Optional[Path] = None) -> AdsorptionPredictor:
    """Retorna um predictor único (carrega os modelos uma vez só)."""
    global _singleton
    if _singleton is None:
        _singleton = AdsorptionPredictor(artifacts_dir=artifacts_dir)
    return _singleton