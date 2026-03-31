from adsorcao_nn import rodar_modelo, exportar_xlsx

resultado = rodar_modelo(
    L=0.51531,
    Nz=51,
    eps=0.254045,
    rho_B=268.888,
    u=0.406605,
    D_ax=4.02291e-06,
    kL=0.00142413,
    qmax=4.09085,
    b=2.48748,
    n=9.47332,
    lam_z=0.846334,
    rho_g=1.61495,
    cp_g=908.517,
    cp_s=963.364,
    D_col=0.179681,
    h_w=15.8527,
    T_wall=311.414,
    dH=45551.7,
    dt=0.0784778,
    t_end=78.4778,
    C_in=4.5456,
    T_in=306.848,
)

arquivo = exportar_xlsx(resultado, "resultado_modelo.xlsx")

print("Qtot_final =", resultado["outputs"]["Qtot_final"])
print("C_out_final =", resultado["outputs"].get("C_out_final"))
print("q_out_final =", resultado["outputs"].get("q_out_final"))
print("T_out_final =", resultado["outputs"].get("T_out_final"))
print("Pontos =", len(resultado["outputs"]["z"]))
print("Arquivo salvo em:", arquivo)