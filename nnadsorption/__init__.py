# -*- coding: utf-8 -*-
"""NNAdsorption_Library — Inferência da rede neural de adsorção.

API pública:
    from nnadsorption import AdsorptionPredictor, get_predictor

    pred = AdsorptionPredictor()
    result = pred.predict({"L": 0.3, "u": 0.1, ...})
    pred.predict_to_csv({...}, "saida.csv")
    pred.predict_to_xlsx({...}, "saida.xlsx")

    from nnadsorption import plots
    fig = plots.plot_breakthrough(result)
"""

from .predictor import AdsorptionPredictor, get_predictor
from . import exporters
from . import plots

__version__ = "0.1.0"

__all__ = [
    "AdsorptionPredictor",
    "get_predictor",
    "exporters",
    "plots",
    "__version__",
]
