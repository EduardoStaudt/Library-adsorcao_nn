# -*- coding: utf-8 -*-
"""predictor.py — Núcleo de inferência da cascata v22 (2 redes: tempos + forma).

Carrega os 2 grafos ONNX e executa a predição de ponta a ponta:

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

╔══════════════════════════════════════════════════════════════════════════╗
║  A NORMALIZAÇÃO ESTÁ EMBUTIDA NOS GRAFOS.                                  ║
║  Os .onnx recebem e devolvem números FÍSICOS. Não existe z-score aqui:     ║
║  aplicar (x - xmu)/xsd antes de chamar o modelo dá resultado errado SEM    ║
║  levantar erro nenhum. O `normalizadores.json` do orientador é só          ║
║  documentação do treino — não entra na inferência.                         ║
╚══════════════════════════════════════════════════════════════════════════╝

A cadeia espelha `exemplo_inferencia.inferencia()` linha a linha; quando algo
divergir, o exemplo é a verdade (ver tests/test_onnx_bate_exemplo.py).

ARTEFATOS ESPERADOS em artifacts/ (ver artifacts/README.md):
  modelo_tempos_v22.onnx   (entrada [N,47] → saída [N,3])
  modelo_forma_v22.onnx    (entrada [N,51] → saída [N,200])
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import contract, features, isotherm, timegrid

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

TEMPOS_FILE = "modelo_tempos_v22.onnx"
FORMA_FILE = "modelo_forma_v22.onnx"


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
        self.sess_tempos = None
        self.sess_forma = None

    # ---- carga preguiçosa dos artefatos (só quando for prever) ----
    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import onnxruntime as ort  # import tardio: a lib importa sem ORT instalado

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

    # ---- execução de um grafo, opcionalmente em pedaços ----
    @staticmethod
    def _run(sess, x: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        """Roda a sessão ONNX sobre x [N, n_in]. Entrada e saída em float32.

        `batch_size` só existe para segurar o pico de memória em lotes enormes;
        o padrão (None) é uma chamada só, que é o caminho rápido.
        """
        nome_in = sess.get_inputs()[0].name
        if batch_size is None or batch_size >= x.shape[0]:
            return sess.run(None, {nome_in: x})[0]
        partes = [sess.run(None, {nome_in: x[i:i + batch_size]})[0]
                  for i in range(0, x.shape[0], batch_size)]
        return np.concatenate(partes, axis=0)

    # ---- API principal ----
    def predict(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Prediz uma entrada. É o lote de tamanho 1 — a cascata é a mesma."""
        return self.predict_batch([params])[0]

    def predict_batch(self, params_list: Sequence[Dict[str, Any]],
                      batch_size: Optional[int] = None) -> List[Dict[str, Any]]:
        """Prediz N entradas com UMA chamada de cada rede.

        É aqui que o surrogate ganha do solver: a rede é vetorizada, então
        N linhas numa chamada custam quase o mesmo que uma. Rodar em laço
        jogaria fora exatamente essa vantagem.

        params_list : lista de dicionários no formato do contrato (31 chaves).
        Retorna uma lista de dicionários, um por linha, na ordem de entrada.
        """
        self._ensure_loaded()

        # 1) matriz crua X [N,31] + validação de faixa (avisa, não bloqueia)
        X = contract.build_x_matrix(list(params_list))
        n = X.shape[0]
        avisos = contract.validate_batch(X) if self.validate_inputs else [[] for _ in range(n)]

        # 2) enriquecimento 31 → 47 sobre os valores CRUS, e SÓ DEPOIS o log
        #    nas colunas amostradas em escala log. A ordem importa: as features
        #    são combinações físicas, calculadas com os números físicos.
        xl = features.X_enriquecido(X, logar=True)               # [N,47]
        for j in list(contract.LOG_X_IDX):
            xl[:, j] = np.log(np.maximum(xl[:, j], 1e-30))
        xl = xl.astype(np.float32)

        # 3) âncora temporal (física, não aprendida)
        tst_i, TF_fis = isotherm.stoichiometric_times_batch(X)   # [N,2], [N]
        tst = TF_fis / isotherm.TF_FACTOR                        # [N]

        # 4) rede TEMPOS → [log(tb/tst), log(ts/tst), πmax]   (UMA chamada)
        yt = self._run(self.sess_tempos, xl, batch_size)         # [N,3]
        # exp() em float64 (o exemplo faz em float32). Única divergência
        # deliberada: rende tb/ts ~1e-8 relativo mais precisos, muito abaixo do
        # erro do próprio grafo (3,8e-4 segundo meta_modelos.json).
        tb = np.exp(yt[:, 0].astype(np.float64)) * tst
        ts = np.exp(yt[:, 1].astype(np.float64)) * tst
        pi_max = yt[:, 2].astype(np.float64)
        TF = isotherm.TF_FACTOR * tst

        # 5) entrada da rede FORMA = 47 enriquecidas + [log(tb/tst), log(ts/tst),
        #    log(2), πmax]. Os dois primeiros são a SAÍDA CRUA da rede de tempos,
        #    não recalculados a partir de tb/ts — é assim no exemplo.
        extra = np.stack([
            yt[:, 0],
            yt[:, 1],
            np.full(n, np.log(2.0), dtype=yt.dtype),
            yt[:, 2],
        ], axis=1)
        xf = np.concatenate([xl, extra], axis=1).astype(np.float32)   # [N,51]

        # 6) rede FORMA → 200 = carrier[M] + Tout[M]   (UMA chamada)
        yf = self._run(self.sess_forma, xf, batch_size)          # [N,2M]
        M = yf.shape[1] // 2
        carrier = np.clip(yf[:, :M].astype(np.float64), 0.0, 1.0)     # y0(τ)
        Tout = yf[:, M:2 * M].astype(np.float64)
        forte = 1.0 - carrier                                    # conservação de massa

        # severidade: mesmo índice determinístico que entra nos atributos
        sev = features.severidade_regime(X)                      # [N]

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
