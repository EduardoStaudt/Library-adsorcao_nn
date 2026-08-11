# nnadsorption

Surrogate neural das **curvas de ruptura** (breakthrough curves) em colunas de
adsorção de leito fixo, para misturas **binárias não-isotérmicas**. Substitui o
solver numérico da coluna por uma **cascata de 2 redes** treinadas, entregando a
curva de saída em uma fração do tempo.

Baseado no artigo *"Neural network prediction of binary nonisothermal
breakthrough curves in fixed-bed adsorption"* (arquitetura V3).

## Arquitetura (cascata V3)

```
entrada (31 parâmetros) ─► enriquecimento (atributos derivados)
                                    │
                          ┌─────────┴─────────┐
                          ▼                   │
                    rede TEMPOS               │
              tb, ts, πmax (progressão)       │
                          │                   │
                          └─────────┬─────────┘
                                    ▼
                             rede FORMA
                     y₀(τ), y₁(τ), Tout(τ)  (200 saídas)
                                    │
                     reconstrução do eixo de tempo (tb, ts, TF)
                                    ▼
                       curva de ruptura em segundos
```

- **Rede de tempos** (10×768): prevê tempo de ruptura, tempo de saturação e a
  progressão máxima πmax, como razões sobre a âncora estequiométrica `tst`.
- **Rede de forma** (8×768): recebe o enriquecido + os tempos + πmax e reconstrói
  as frações molares e a temperatura de saída sobre uma grade τ normalizada.
- `tst` e `TF` são **forma fechada** (isoterma LRC), não aprendidos.

## Instalação

```bash
pip install nnadsorption            # núcleo (numpy)
pip install nnadsorption[full]      # + tensorflow, pandas, openpyxl, matplotlib
```

Para inferência é preciso o extra de TensorFlow:

```bash
pip install nnadsorption[inference]
```

## Uso

```python
from nnadsorption import AdsorptionPredictor

pred = AdsorptionPredictor()

r = pred.predict({
    # componente 0 (carreador, menor B_ref)
    "c0_qm_ref": 3.0, "c0_k2": -0.02, "c0_B_ref": 5e-3, "c0_k4": 1200.0,
    "c0_n_ref": 1.0, "c0_k6": 0.0, "c0_kL": 0.2, "c0_dH": 15e3, "c0_Cpg": 29.0,
    # componente 1 (frente forte)
    "c1_qm_ref": 8.0, "c1_k2": -0.03, "c1_B_ref": 0.3, "c1_k4": 2000.0,
    "c1_n_ref": 1.0, "c1_k6": 0.0, "c1_kL": 0.5, "c1_dH": 35e3, "c1_Cpg": 37.0,
    # leito/adsorvente
    "eb": 0.40, "rho_b": 700.0, "Cps": 1000.0,
    # operação/geometria
    "vs": 0.02, "Tin": 303.0, "P": 1.5e6, "L": 1.0, "Dt": 0.035,
    "hw": 50.0, "lam": 0.4, "dp": 2e-3, "Dm": 1.5e-5,
    # alimentação
    "y0": 0.5,
})

print(r["tbreak"], r["tsat"], r["TF"])       # escalares [s]
print(r["t_points"][:5])                     # eixo de tempo [s]
print(r["y_forte_points"][:5])               # fração do componente forte na saída
```

Exportar / plotar:

```python
from nnadsorption import exporters, plots
exporters.to_csv(r, "saida.csv")
exporters.to_xlsx(r, "saida.xlsx")
plots.plot_breakthrough(r)
plots.plot_temperature(r)
```

## Artefatos do modelo

Os pesos treinados **não** acompanham o código-fonte. Coloque os 4 arquivos em
`nnadsorption/artifacts/` (ver `artifacts/README.md`):

```
modelo_tempos.keras   modelo_tempos_meta.npz
modelo_forma.keras    modelo_forma_meta.npz
```

A biblioteca lê todas as dimensões e escalas dos metadados — nada é fixo no
código, então retreinos com mais/menos atributos só exigem trocar os artefatos.

## Estrutura

| Módulo         | Papel                                                        |
|----------------|-------------------------------------------------------------|
| `contract.py`  | Ordem das 31 entradas e faixas de validação (Tabela 1)      |
| `isotherm.py`  | Isoterma LRC e tempo estequiométrico `tst` (forma fechada)  |
| `features.py`  | Enriquecimento de atributos derivados (Tabela 2 + severidade)|
| `timegrid.py`  | Reconstrução do eixo de tempo a partir da grade τ           |
| `predictor.py` | Orquestra a cascata (tempos → forma), metadata-driven       |
| `exporters.py` | Exportação CSV/XLSX                                          |
| `plots.py`     | Gráficos da curva e da temperatura                          |

## Status

Em desenvolvimento. Três pontos dependem de confirmação com os artefatos V3 do
treino (marcados no código): (1) `features.py` deve casar campo-a-campo com o
módulo de atributos do treino; (2) a contagem 46-vs-47 atributos; (3) o
algoritmo exato da grade τ em `timegrid.py`.