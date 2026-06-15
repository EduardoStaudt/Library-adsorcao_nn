# -*- coding: utf-8 -*-
"""examples/basic_usage.py — Exemplo mínimo de uso da biblioteca.

Rode:  python examples/basic_usage.py
"""

from nnadsorption import AdsorptionPredictor, plots


# Os 22 inputs do modelo atual. Valores ilustrativos — troque pelos seus.
inputs = {
    "L": 0.30, "Nz": 50, "eps": 0.40, "rho_B": 800.0, "u": 0.10,
    "D_ax": 1e-5, "kL": 0.5, "qmax": 3.0, "b": 0.2, "n": 1.0,
    "lam_z": 0.5, "rho_g": 1.2, "cp_g": 1000.0, "cp_s": 900.0,
    "D_col": 0.05, "h_w": 10.0, "T_wall": 298.0, "dH": -45000.0,
    "dt": 0.1, "t_end": 100.0, "C_in": 1.0, "T_in": 298.0,
}


def main() -> None:
    pred = AdsorptionPredictor()
    result = pred.predict(inputs)

    print("=== Resultados Finais ===")
    for k in ("C_out_final", "q_out_final", "T_out_final",
                "N_ads_final", "Qtot_final"):
        print(f"  {k:>14}: {result[k]:.6g}")

    # Exporta
    pred.predict_to_csv(inputs, "saida.csv")
    pred.predict_to_xlsx(inputs, "saida.xlsx")
    print("\nArquivos saida.csv e saida.xlsx gravados.")

    # Gera gráficos
    caminhos = plots.save_all_plots(result, out_dir="figs")
    print("Gráficos salvos:")
    for c in caminhos:
        print(f"  {c}")


if __name__ == "__main__":
    main()
