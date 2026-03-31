from pathlib import Path

import numpy as np
import pandas as pd


def exportar_xlsx(resultado: dict, caminho: str | Path) -> Path:
    caminho = Path(caminho)

    inputs = resultado["inputs"]
    outputs = resultado["outputs"]

    nz = int(inputs["Nz"])
    L = float(inputs["L"])

    # usa a malha do próprio resultado, se existir;
    # senão reconstrói com base em L e Nz
    if "z" in outputs and len(outputs["z"]) == nz:
        z = np.asarray(outputs["z"], dtype=float)
    else:
        z = np.linspace(0.0, L, nz)

    c_z = np.asarray(outputs["C_z"], dtype=float)
    q_z = np.asarray(outputs["q_z"], dtype=float)
    t_z = np.asarray(outputs["T_z"], dtype=float)

    c_out_final = float(outputs.get("C_out_final", c_z[-1]))
    q_out_final = float(outputs.get("q_out_final", q_z[-1]))
    t_out_final = float(outputs.get("T_out_final", t_z[-1]))
    qtot_final = float(outputs["Qtot_final"])

    if not (len(z) == len(c_z) == len(q_z) == len(t_z) == nz):
        raise ValueError(
            f"Os vetores não batem com Nz={nz}. "
            f"len(z)={len(z)}, len(C_z)={len(c_z)}, "
            f"len(q_z)={len(q_z)}, len(T_z)={len(t_z)}"
        )

    df = pd.DataFrame(
        {
            "ponto": np.arange(1, nz + 1),
            "z": z,
            "C_z": c_z,
            "q_z": q_z,
            "T_z": t_z,
            "C_out_final": [c_out_final] * nz,
            "q_out_final": [q_out_final] * nz,
            "T_out_final": [t_out_final] * nz,
            "Qtot_final": [qtot_final] * nz,
        }
    )

    # parâmetros estáticos repetidos em todas as linhas
    for chave, valor in inputs.items():
        df[chave] = [valor] * nz

    with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="resultado", index=False)

        ws = writer.sheets["resultado"]
        for col in ws.columns:
            col_letter = col[0].column_letter
            max_len = 0
            for cell in col:
                if cell.value is not None:
                    max_len = max(max_len, len(str(cell.value)))
            ws.column_dimensions[col_letter].width = min(max_len + 2, 22)

    return caminho