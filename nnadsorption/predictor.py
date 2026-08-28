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

A cascata inteira é vetorizada: `predict_batch` recebe N entradas e faz UMA
chamada de cada rede (é onde o surrogate ganha do solver — mil curvas custam
quase o mesmo que uma). `predict` é o caso N = 1 dessa mesma cascata.

PRINCÍPIO CENTRAL (herdado da lib mono-gás): TUDO que é dimensão/escala é lido
dos metadados (xmu/xsd/ymu/ysd, M, flags). Nada de shapes hardcoded. Quando o
orientador treinar de novo (mais/menos features), basta trocar os artefatos.

ARTEFATOS ESPERADOS em artifacts/ (ver artifacts/README.md):
  modelo_tempos.keras   +  modelo_tempos_meta.npz
  modelo_forma.keras    +  modelo_forma_meta.npz
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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

    Em lote (N entradas, uma chamada de rede):
        rs = pred.predict_batch([params_1, params_2, ...])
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
    def _apply_log(x: np.ndarray, log_idx) -> np.ndarray:
        """Aplica log nas colunas amostradas em escala log. Aceita [31] ou [N,31]."""
        out = x.copy()
        if log_idx is not None:
            idx = np.asarray(log_idx, int)
            if out.ndim == 1:
                out[idx] = np.log(np.maximum(out[idx], 1e-30))
            else:
                out[:, idx] = np.log(np.maximum(out[:, idx], 1e-30))
        return out

    @staticmethod
    def _zscore(a: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
        return (a - meta["xmu"]) / meta["xsd"]

    @staticmethod
    def _unzscore(a: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
        return a * meta["ysd"] + meta["ymu"]

    # ---- API principal ----
    def predict(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Prediz uma entrada. É o lote de tamanho 1 — a cascata é a mesma."""
        return self.predict_batch([params])[0]

    def predict_batch(self, params_list: Sequence[Dict[str, Any]],
                      batch_size: Optional[int] = None) -> List[Dict[str, Any]]:
        """Prediz N entradas com UMA chamada de cada rede.

        É aqui que o surrogate ganha do solver: a rede é vetorizada, então
        N linhas num `.predict()` custam quase o mesmo que uma. Rodar em laço
        jogaria fora exatamente essa vantagem.

        params_list : lista de dicionários no formato do contrato (31 chaves).
        Retorna uma lista de dicionários, um por linha, na ordem de entrada.
        """
        self._ensure_loaded()

        # 1) matriz crua X [N,31] + validação de faixa (avisa, não bloqueia)
        X = contract.build_x_matrix(list(params_list))
        n = X.shape[0]
        avisos = contract.validate_batch(X) if self.validate_inputs else [[] for _ in range(n)]

        # 2) tempo estequiométrico (âncora) — física, não aprendida
        tst_i, TF = isotherm.stoichiometric_times_batch(X)       # [N,2], [N]
        tst = TF / isotherm.TF_FACTOR                            # [N]

        # 3) enriquecimento (31 → 31 + n_features); log nas colunas cruas certas
        log_idx = self.meta_tempos.get("log_x_idx", contract.LOG_X_IDX)
        Xe = features.enrich(self._apply_log(X, log_idx), logar=True)   # [N, n_enriq]

        # confere dimensão contra o modelo (metadata-driven)
        n_in_tempos = int(self.meta_tempos["xmu"].shape[0])
        if Xe.shape[1] != n_in_tempos:
            raise ValueError(
                "Dimensão do vetor enriquecido (%d) != entrada do modelo de "
                "tempos (%d). O módulo features.py precisa casar com o treino "
                "V3 do orientador." % (Xe.shape[1], n_in_tempos)
            )

        # 4) rede TEMPOS → [log(tb/tst), log(ts/tst), πmax]   (UMA chamada)
        z = self._zscore(Xe, self.meta_tempos)
        yt = self._unzscore(
            self.m_tempos.predict(z, verbose=0, batch_size=batch_size), self.meta_tempos
        )                                                        # [N,3]
        tb = np.exp(yt[:, 0]) * tst
        ts = np.exp(yt[:, 1]) * tst
        pi_max = yt[:, 2]

        # 5) entrada da rede FORMA = enriquecido + 3 tempos(log-ratios) + πmax
        ft = np.stack([
            np.log(np.maximum(tb / tst, 1e-6)),
            np.log(np.maximum(ts / tst, 1e-6)),
            np.log(np.maximum(TF / tst, 1e-6)),
        ], axis=1)                                               # [N,3]
        Xf = np.concatenate([Xe, ft, pi_max[:, None]], axis=1)
        n_in_forma = int(self.meta_forma["xmu"].shape[0])
        if Xf.shape[1] != n_in_forma:
            raise ValueError(
                "Entrada da rede de forma (%d) != esperado (%d). Verificar "
                "ordem tempos+πmax vs. treino V3." % (Xf.shape[1], n_in_forma)
            )

        # 6) rede FORMA → 200 = carrier[M] + Tout[M]   (UMA chamada)
        zf = self._zscore(Xf, self.meta_forma)
        yp = self._unzscore(
            self.m_forma.predict(zf, verbose=0, batch_size=batch_size), self.meta_forma
        )                                                        # [N, 2M]
        M = int(self.meta_forma.get("M", yp.shape[1] // 2))
        carrier = np.clip(yp[:, :M], 0.0, 1.0)                   # y0(τ) normalizado
        Tout = yp[:, M:2 * M]
        forte = 1.0 - carrier                                    # conservação de massa

        # severidade: mesmo índice determinístico que entra nos atributos
        sev = features.severidade(X)                             # [N]

        # 7) reconstrói o eixo de tempo real [s] de cada linha
        resultados: List[Dict[str, Any]] = []
        for i in range(n):
            t_points = timegrid.build_time_axis(M, float(tb[i]), float(ts[i]), float(TF[i]))
            resultados.append({
                # escalares
                "tbreak": float(tb[i]), "tsat": float(ts[i]),
                "TF": float(TF[i]), "tst": float(tst[i]),
                "pi_max": float(pi_max[i]), "severidade": float(sev[i]),
                "tst_por_componente": tst_i[i].tolist(),
                # curvas (comprimento M)
                "t_points": t_points.tolist(),
                "y_carrier_points": carrier[i].tolist(),
                "y_forte_points": forte[i].tolist(),
                "T_out_points": Tout[i].tolist(),
                # meta útil
                "M": M,
                "avisos_faixa": avisos[i],
            })
        return resultados


_singleton: Optional[AdsorptionPredictor] = None


def get_predictor(artifacts_dir: Optional[Path] = None) -> AdsorptionPredictor:
    """Retorna um predictor único (carrega os modelos uma vez só)."""
    global _singleton
    if _singleton is None:
        _singleton = AdsorptionPredictor(artifacts_dir=artifacts_dir)
    return _singleton