# -*- coding: utf-8 -*-
"""examples/basic_usage.py — Exemplo mínimo de uso da biblioteca (v22).

Roda a cascata para uma entrada, imprime os escalares, exporta CSV/XLSX e,
se matplotlib estiver instalado, salva os gráficos.

Rode:  python examples/basic_usage.py

Precisa dos grafos ONNX em nnadsorption/artifacts/ (ver artifacts/README.md).
"""

from nnadsorption import AdsorptionPredictor, exporters

# As 31 entradas do contrato v22, na ordem/nomes de contract.x_column_names().
# Valores ilustrativos, todos dentro das faixas de treino (contract.X_RANGES).
inputs = {
    # componente 0 — carreador (menor B_ref)
    "c0_qm_ref": 3.0, "c0_k2": -0.02, "c0_B_ref": 5e-3, "c0_k4": 1200.0,
    "c0_n_ref": 1.0, "c0_k6": 0.0, "c0_kL": 0.2, "c0_dH": 15e3, "c0_Cpg": 29.0,
    # componente 1 — frente forte
    "c1_qm_ref": 8.0, "c1_k2": -0.03, "c1_B_ref": 0.3, "c1_k4": 2000.0,
    "c1_n_ref": 1.0, "c1_k6": 0.0, "c1_kL": 0.5, "c1_dH": 35e3, "c1_Cpg": 37.0,
    # leito / adsorvente
    "eb": 0.40, "rho_b": 700.0, "Cps": 1000.0,
    # operação / geometria — vs, Tin, P, L, hw, lam, dp, Dm, Dt (Dt é a última)
    "vs": 0.02, "Tin": 303.0, "P": 1.5e6, "L": 1.0,
    "hw": 50.0, "lam": 0.4, "dp": 2e-3, "Dm": 1.5e-5, "Dt": 0.035,
    # alimentação
    "y0": 0.5,
}


def main() -> None:
    pred = AdsorptionPredictor()
    r = pred.predict(inputs)

    print("=== Escalares ===")
    print("  tempo de ruptura   tbreak = %10.2f s" % r["tbreak"])
    print("  tempo de saturacao tsat   = %10.2f s" % r["tsat"])
    print("  horizonte          TF     = %10.2f s" % r["TF"])
    print("  estequiometrico    tst    = %10.2f s" % r["tst"])
    print("  progressao maxima  pi_max = %10.4f" % r["pi_max"])
    print("  severidade                = %10.4f" % r["severidade"])

    if r["avisos_faixa"]:
        print("\n=== Avisos de faixa (fora do dominio de treino) ===")
        for aviso in r["avisos_faixa"]:
            print("  - %s" % aviso)

    print("\n=== Curva (primeiros 5 dos %d pontos) ===" % r["M"])
    print("  %10s  %10s  %10s  %10s" % ("t [s]", "y_forte", "y_carrier", "T [K]"))
    for i in range(5):
        print("  %10.2f  %10.4f  %10.4f  %10.2f" % (
            r["t_points"][i], r["y_forte_points"][i],
            r["y_carrier_points"][i], r["T_out_points"][i],
        ))

    exporters.to_csv(r, "saida.csv")
    exporters.to_xlsx(r, "saida.xlsx")
    print("\nArquivos saida.csv e saida.xlsx gravados.")

    # Gráficos são extra opcional — o exemplo continua útil sem matplotlib.
    # O import de `plots` sempre funciona (matplotlib é importado tarde, lá
    # dentro); quem levanta ImportError é a chamada.
    from nnadsorption import plots
    try:
        caminhos = plots.save_all_plots(r, out_dir="figs")
    except ImportError as e:
        print("\nGraficos pulados: %s" % e)
        return
    print("Graficos salvos:")
    for c in caminhos:
        print("  %s" % c)


if __name__ == "__main__":
    main()
