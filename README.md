# nnadsorption

Surrogate neural das **curvas de ruptura** (breakthrough curves) em colunas de
adsorção de leito fixo, para misturas **binárias não-isotérmicas**. Substitui o
solver numérico da coluna por uma **cascata de 2 redes** treinadas, entregando a
curva de saída em uma fração do tempo.

Baseado no artigo *"Neural network prediction of binary nonisothermal
breakthrough curves in fixed-bed adsorption"* (vertente **v22**: 31 parâmetros
de entrada, 2 gases, 1 leito).

O runtime é o **ONNX Runtime** (~30 MB) — não há framework de treino na
dependência. A normalização está **embutida nos grafos**: entram e saem números
físicos.

## Arquitetura (cascata v22)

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

- **Enriquecimento**: as 31 entradas viram 47 (16 grupos adimensionais
  derivados), com log natural nas colunas amostradas em escala log — nessa
  ordem: enriquece primeiro, loga depois.
- **Rede de tempos** (`[N,47] → [N,3]`): prevê `log(tb/tst)`, `log(ts/tst)` e a
  progressão máxima πmax, como razões sobre a âncora estequiométrica `tst`.
- **Rede de forma** (`[N,51] → [N,200]`): recebe as 47 + `[log(tb/tst),
  log(ts/tst), log(2), πmax]` e reconstrói a fração molar do carreador e a
  temperatura de saída sobre a malha τ.
- `tst` e `TF = 2·tst` são **forma fechada** (isoterma LRC), não aprendidos.
- A malha τ é não-uniforme: 10% dos pontos até `tb/TF − 0,05`, 70% na zona
  densa até `ts/TF`, 20% até 1. Tempo real = `τ · TF`.

## Instalação

```bash
pip install nnadsorption            # núcleo (numpy)
pip install nnadsorption[full]      # + onnxruntime, pandas, openpyxl, matplotlib
```

Para inferência é preciso o extra do ONNX Runtime:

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
    # operação/geometria — ordem do contrato: vs, Tin, P, L, hw, lam, dp, Dm, Dt
    "vs": 0.02, "Tin": 303.0, "P": 1.5e6, "L": 1.0,
    "hw": 50.0, "lam": 0.4, "dp": 2e-3, "Dm": 1.5e-5, "Dt": 0.035,
    # alimentação
    "y0": 0.5,
})

print(r["tbreak"], r["tsat"], r["TF"])       # escalares [s]
print(r["t_points"][:5])                     # eixo de tempo [s]
print(r["y_forte_points"][:5])               # fração do componente forte na saída
```

`y_carrier_points` é a fração molar **absoluta** do carreador na saída;
`y_forte_points = 1 − y_carrier_points`. Saturado, a saída volta à composição
da alimentação (`y_forte → 1 − y0`).

Em lote — é aqui que o surrogate ganha do solver (uma chamada de rede para N
entradas):

```python
resultados = pred.predict_batch([params_1, params_2, ...])
```

Exportar e plotar (extras opcionais; o import de pandas/matplotlib é tardio,
então nenhum dos dois é carregado por um `import nnadsorption`):

```python
from nnadsorption import exporters, plots

exporters.to_csv(r, "saida.csv")           # escalares + tabela das curvas
exporters.to_xlsx(r, "saida.xlsx")         # abas "Escalares" e "Curvas"
exporters.batch_to_xlsx(resultados, "lote.xlsx")   # resumo + curvas do lote

plots.plot_breakthrough(r)                 # y_forte e y_carrier vs t
plots.plot_temperature(r)                  # T_out vs t
plots.save_all_plots(r, out_dir="figs")    # grava os dois em PNG
```

As funções de gráfico aceitam `ax=` para compor figuras — nesse caso o estilo
do eixo do chamador é respeitado (o tema escuro só é aplicado quando a função
cria a própria figura).

## Artefatos do modelo

Dois grafos ONNX em `nnadsorption/artifacts/` (ver `artifacts/README.md`):

```
modelo_tempos_v22.onnx    (21,4 MB)   [N,47] → [N,3]
modelo_forma_v22.onnx     (17,3 MB)   [N,51] → [N,200]
```

**Não** aplique z-score na entrada nem desnormalize a saída: os grafos fazem
isso por dentro. O `reference/normalizadores.json` é documentação do treino.

## Estrutura

| Módulo         | Papel                                                        |
|----------------|-------------------------------------------------------------|
| `contract.py`  | Ordem das 31 entradas e faixas de validação                 |
| `isotherm.py`  | Isoterma LRC e tempo estequiométrico `tst` (forma fechada)  |
| `features.py`  | Enriquecimento 31 → 47 (16 atributos derivados)             |
| `timegrid.py`  | Malha τ e reconstrução do eixo de tempo                     |
| `predictor.py` | Orquestra a cascata (tempos → forma) sobre o ONNX Runtime   |
| `exporters.py` | Exportação CSV/XLSX                                          |
| `plots.py`     | Gráficos da curva e da temperatura                          |

## Referência canônica

`reference/` guarda os arquivos do orientador — `exemplo_inferencia.py`
(a cadeia validada contra o holdout), `contrato_io_22.py`, `features_22.py`,
`meta_modelos.json`, `normalizadores.json`. Quando a biblioteca divergir do
exemplo, **o exemplo é a verdade**; `tests/test_onnx_bate_exemplo.py` compara
os dois etapa por etapa.

A pasta **não é versionada** (está no `.gitignore`), assim como os `.onnx`.
Sem ela o `pytest` roda normalmente — só o módulo de comparação contra a
referência é pulado, com a mensagem dizendo o que copiar e para onde.

## Status

A biblioteca inteira está alinhada ao contrato v22 e bate com o exemplo do
orientador (diferença relativa máxima 1,6e-07 — ver
`tests/test_onnx_bate_exemplo.py`). `examples/basic_usage.py` roda a cascata de
ponta a ponta e grava CSV, XLSX e os dois PNG.