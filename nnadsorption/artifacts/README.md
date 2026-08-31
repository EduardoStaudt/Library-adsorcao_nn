# Artefatos — modelos v22 (ONNX)

A cascata da vertente v22 (mistura binária, 1 leito, 31 parâmetros de entrada)
são dois grafos ONNX. Não há mais `.keras` nem `_meta.npz`: o runtime é o
ONNX Runtime e **a normalização está embutida nos grafos**.

| arquivo | entrada | saída | tamanho |
|---|---|---|---|
| `modelo_tempos_v22.onnx` | `x [N,47]` float32 | `y [N,3]` = `log(tb/tst)`, `log(ts/tst)`, `maxprog` | 21,4 MB |
| `modelo_forma_v22.onnx` | `x [N,51]` float32 | `y [N,200]` = 100 pontos de `y0` (carreador) + 100 de `T` [K] | 17,3 MB |

## Números físicos entram, números físicos saem

Os grafos aplicam z-score por dentro. **Não** aplicar `(x - xmu)/xsd` antes de
chamar, nem `y*ysd + ymu` depois — isso dá resultado errado sem levantar erro.
O `normalizadores.json` do orientador (em `reference/`) é documentação do
treino; não entra na inferência.

## O que entra em cada grafo

- **47** = as 31 colunas do contrato (`contract.x_column_names()`) + as 16
  features derivadas (`features.py`), com log natural aplicado nas colunas
  `contract.LOG_X_IDX = [2, 11, 6, 15]` **depois** do enriquecimento.
- **51** = essas 47 + `[log(tb/tst), log(ts/tst), log(2), maxprog]`, onde os
  três primeiros da rede de tempos vêm da saída crua dela.

## Malha de tempo

A rede de forma devolve os 100 pontos numa malha τ ∈ [0,1] não-uniforme
(`timegrid.grid_tau`): 10% dos pontos até `tb/TF - 0,05`, 70% na zona densa até
`ts/TF`, 20% até 1. Tempo real = `τ · TF`, com `TF = 2·tst`.

## Precisão declarada pelo orientador (`reference/meta_modelos.json`)

Diferença máxima do grafo ONNX contra o modelo de treino: `3,8e-4` (tempos) e
`7,2e-2` K (forma, na escala de temperatura).

## Referência canônica

`reference/exemplo_inferencia.py` é a cadeia completa validada contra o
holdout. `tests/test_onnx_bate_exemplo.py` compara a biblioteca contra ele —
se divergir, o exemplo é a verdade.
