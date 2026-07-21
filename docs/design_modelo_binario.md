# Design — Modelo Binário (não-isotérmico, 2 componentes)

> **Status:** esqueleto. As redes treinadas **ainda não existem**. Este documento
> e o `nnadsorption/predictor_binario.py` existem apenas para plugar os artefatos
> rapidamente quando o treino ficar pronto.
>
> **Regra de ouro:** o app atual (1 espécie, perfis espaciais) está em produção.
> Nada relacionado ao modelo binário pode alterar `predictor.py`, `plots.py`,
> `exporters.py` ou o `__init__.py` existente. Tudo é **aditivo**.

---

## 1. Diferença fundamental para o modelo atual

| | Modelo atual (produção) | Modelo binário (futuro) |
|---|---|---|
| Componentes | 1 espécie | 2 componentes (carreador + adsorvato) |
| Térmico | isotérmico | **não-isotérmico** |
| Domínio da saída | **espaço** (perfis ao longo do leito `z`) | **tempo** (curva na saída da coluna) |
| Grandezas | `C(z)`, `q(z)`, `T(z)` | `y0(t)`, `y1(t)`, `T_out(t)` |
| `q(z)` | existe | **não existe mais** |

A saída passa a ser uma **curva no tempo** medida na saída da coluna. Não há mais
perfil ao longo do leito nem "quantidade adsorvida `q(z)`".

---

## 2. Arquitetura: cascata de 6 redes

São **2 regimes de composição** × **3 redes cada** (1 rede de tempos + 2 redes de forma):

```
                            ┌─ Rede 1 (tempos)  → log(t_b/t_st), log(t_s/t_st), log(T_F/t_st), pi_max
  regime DOMINANTE  ────────┤
  (y0 ∈ [0,50 ; 0,75])      ├─ Rede 2a (forma)  → y0(tau), T_out(tau)   [severidade 0   ; 0,5)
                            └─ Rede 2b (forma)  → y0(tau), T_out(tau)   [severidade 0,5 ; 0,7)

                            ┌─ Rede 1 (tempos)  → log(t_b/t_st), log(t_s/t_st), log(T_F/t_st), pi_max
  regime MINORITÁRIO ───────┤
  (y0 ∈ [0,20 ; 0,50))      ├─ Rede 2a (forma)  → y0(tau), T_out(tau)   [severidade 0   ; 0,5)
                            └─ Rede 2b (forma)  → y0(tau), T_out(tau)   [severidade 0,5 ; 0,7)
```

Total: 2 × (1 + 2) = **6 redes `.keras`**.

### Roteamento por regime (via `y0` = fração molar do carreador)
- **dominante:** `y0 ∈ [0,50 ; 0,75]`
- **minoritário:** `y0 ∈ [0,20 ; 0,50)`
- fora desses limites → **rejeitar** (fora do domínio)

### Roteamento por severidade (dentro de cada regime)
- **rede 2a:** severidade `∈ [0 ; 0,5)`
- **rede 2b:** severidade `∈ [0,5 ; 0,7)`
- severidade `> 0,7` → **rejeitar** (fora do domínio)

O índice de severidade **não é calculado** pelo predictor: ele chega pronto e só é
roteado (ver "O que ainda não sabemos", item da severidade).

---

## 3. Pipeline de inferência (ordem exata)

1. Recebe **28 inputs físicos brutos** (ver seção 4).
2. Calcula `t_st` (tempo estequiométrico) por **fórmula fechada**:
   `t_st,i = (L/vs) * (eps_b + rho_b * q*_i,alim / c_i,alim)`  ✅ implementável
3. **Enriquece 28 → 43 atributos** (fórmula NÃO especificada — **NÃO INVENTAR**).
4. Roteia para o par de redes do regime certo (via `y0`)  ✅ implementável
5. **Rede 1** prevê: `log(t_b/t_st)`, `log(t_s/t_st)`, `log(T_F/t_st)`, `pi_max`.
6. `T_F = 2 * max(t_st,i)`, limitado a **3600 s**.  ✅ implementável
7. Roteia para **rede 2a** ou **rede 2b** conforme a severidade  ✅ implementável
8. **Rede 2** prevê `y0(tau)` e `T_out(tau)` numa **grade de tempo normalizada
   não-uniforme** (fórmula da grade NÃO especificada — **NÃO INVENTAR**).
9. `y1(tau) = 1 - y0(tau)`  ✅ implementável
10. **Reconstrói o eixo de tempo real** a partir de `t_b`, `t_s`, `T_F`
    (fórmula NÃO especificada — **NÃO INVENTAR**).

### Isoterma de Sips multicomponente ✅ implementável (fórmula conhecida)

```
q*_i = (qm_i * B_i * p_i^n_i) / (1 + Σ_j B_j * p_j^n_j)
qm_i = k1_i + k2_i * T          (k1_i = qm_ref)
B_i  = k3_i * exp(k4_i / T)     (k3_i = Bref)
n_i  = k5_i + k6_i / T          (k5_i = nref)
```

`qm_ref`, `Bref`, `nref` são os valores de referência avaliados em `T_ref = 298 K`.

---

## 4. Os 28 inputs (nomes exatos)

### Bloco A — isoterma/cinética (por componente, 8 campos × 2, sufixos `_1` e `_2`)

| campo | faixa | unidade |
|---|---|---|
| `qm_ref` | 1,0 – 15,0 | mol/kg |
| `k2` | −0,1 – 0,0 | mol/kg/K |
| `Bref` | 1e-4 – 1,0 (log-unif) | atm⁻ⁿ |
| `k4` | 0 – 3200 | K |
| `nref` | 0,5 – 1,5 | — |
| `k6` | −2200 – 2200 | K |
| `kL` | 0,01 – 1,0 (log-unif) | s⁻¹ |
| `dH` | 5 – 50 | kJ/mol |

### Bloco B — leito (3 campos)

| campo | faixa | unidade |
|---|---|---|
| `eps_b` | 0,30 – 0,50 | — |
| `rho_b` | 400 – 900 | kg/m³ |
| `cp_s` | 800 – 1200 | J/kg/K |

### Bloco C — operação/geometria (8 campos)

| campo | faixa | unidade |
|---|---|---|
| `vs` | 0,001 – 0,05 | m/s |
| `T_in` | 288 – 323 | K |
| `P` | 0,1 – 3,0 | MPa |
| `L` | 0,3 – 1,5 | m |
| `hw` | 20 – 100 | W/m²/K |
| `lambda_ax` | 0,1 – 0,8 | W/m/K |
| `dp` | 0,5 – 5,0 | mm |
| `Dm` | 5e-6 – 3e-5 | m²/s |

### Bloco D — composição (1 campo)

| campo | faixa | unidade |
|---|---|---|
| `y0` | 0,20 – 0,75 | — |

**Total: 8×2 + 3 + 8 + 1 = 28.**

---

## 5. Contrato de saída

```json
{
  "t_breakthrough": 0.0,
  "t_saturacao": 0.0,
  "t_final_janela": 0.0,
  "grau_saturacao": 0.0,
  "t_points": [],
  "y0_points": [],
  "y1_points": [],
  "T_out_points": []
}
```

- `t_breakthrough`, `t_saturacao`, `t_final_janela` (`T_F`): segundos.
- `grau_saturacao` (`pi_max`): 0 a 1.
- `t_points`: eixo de tempo real reconstruído (segundos).
- `y0_points`, `y1_points`: frações molares na saída (`y1 = 1 - y0`).
- `T_out_points`: temperatura na saída (K).

Saída é no **tempo**, não no espaço.

---

## 6. O que ainda não sabemos (NÃO INVENTAR)

As quatro fórmulas abaixo **não foram especificadas**. O código levanta
`NotImplementedError` explícito onde cada uma seria usada. Não colocar
"placeholder razoável" — levantar o erro é o comportamento correto.

1. **Enriquecimento 28 → 43 atributos** (passo 3): como os 28 inputs brutos viram
   43 features de entrada das redes.
2. **Grade de tempo normalizada não-uniforme** (passo 8): a fórmula da grade `tau`
   em que as redes de forma preveem.
3. **Reconstrução do eixo de tempo real** (passo 10): como `tau` + `t_b`, `t_s`,
   `T_F` viram `t_points` em segundos.
4. **Índice de severidade:** de onde sai o número que roteia 2a vs 2b. O predictor
   apenas roteia um índice **já pronto** — o cálculo dele é desconhecido.

### Ponto em aberto — ordenação de componentes

O artigo ordena os componentes por afinidade (**`Bref` menor = carreador**) durante
a **geração dos dados de treino**. **Não sabemos** se essa ordenação também precisa
acontecer na **inferência** (ou seja, se `_1`/`_2` chegam já ordenados ou se o
predictor deve reordenar). Marcado como **TODO explícito** no código —
**não decidir sozinho**.

---

## 7. Artefatos que vamos precisar (do treino)

Quando o orientador terminar o treino, precisaremos de:

1. **6 arquivos `.keras`** — as redes da cascata:
   - `rede1_dominante.keras`, `rede2a_dominante.keras`, `rede2b_dominante.keras`
   - `rede1_minoritario.keras`, `rede2a_minoritario.keras`, `rede2b_minoritario.keras`
   - (nomes finais a confirmar)
2. **Scalers** de entrada/saída de cada rede (input com 43 features).
3. **Código real do feature engineering** — a fórmula do passo 3 (28 → 43).
4. **Thresholds reais do treino** — confirmar limites de regime (`y0`) e severidade
   (0,5 / 0,7), e a definição/origem do índice de severidade.
5. Fórmulas da **grade de tempo** (passo 8) e da **reconstrução do eixo** (passo 10).
6. Definição de **`metadata`** (análogo ao `model_meta.json` atual): ordem das
   colunas de entrada (43), ordem das saídas de cada rede, `T_ref`, etc.
