# Matemática usada pelo fluxo `main_cpp`

Este documento descreve, passo a passo, as fórmulas matemáticas usadas pelo fluxo em `src/back_end/main_cpp.py`. Para cada etapa eu indico a(s) implementação(ões) relevante(s) (Python & C++). Use este arquivo para entender exatamente o que está sendo calculado em cada etapa.

---

## Sumário rápido
- Montagem FEM: matrizes de massa `M` e rigidez `K` (elemento 1D) — `src/back_end/fem/formulation.py`
- Condições de contorno Dirichlet aplicadas (bordas fixas)
- Amortecimento Rayleigh: cálculo de `α` e `β` a partir de 2 modos alvo → `C_base = α M + β K_base`
- Força localizada: envelope trapezoidal → construção de `Fmat` (matriz `n × n_steps`)
- Integração Newmark-β (β=1/4, γ=1/2) — constantes auxiliares, `K_eff`, RHS, atualizações → ambos Python e C++
- Eventos de pressão: modificam localmente `K` por incremento diagonal `ΔK`; o termo Rayleigh é fixo (usamos `C_fixed = α M + β K_base`) e `C_local` (cs) é opcional.
- Energia: Ec, Ep, Et definidas e calculadas.

---

## 1) Discretização e montagem (elemento 1D)
Arquivo: `src/back_end/fem/formulation.py` (função `_assemble_system_matrices_nonuniform`) e port C++ correspondente.

Elemento i com comprimento `dx_i`:
- Massa linear `μ` e tensão `T`.
- Matriz local de massa (elemento 2 nós):

  $M_{local} = \dfrac{\mu \, dx}{6} \begin{pmatrix} 2 & 1 \\\\ 1 & 2 \end{pmatrix}$

- Matriz local de rigidez (corda tensional):

  $K_{local} = \dfrac{T}{dx} \begin{pmatrix} 1 & -1 \\\\ -1 & 1 \end{pmatrix}$

- Assemblagem global (soma dos blocos): para cada elemento `i` faça `M[sl,sl] += M_local` e `K[sl,sl] += K_local`.

Condições de contorno (bordas fixas): funções auxiliares aplicam in-place
- Para `M` e `K`: zeram linhas/colunas das extremidades e colocam `diag=1` nas entradas de borda.
- Para `C` (amortecimento): zera linhas/colunas de borda mas NÃO põe `diag=1`.

(Implementação: `_appliquer_cl_fixes_en_place` e `_appliquer_cl_amortissement_en_place`)

---

## 2) Cálculo de α e β (Amortecimento Rayleigh)
Arquivo: `src/back_end/fem/formulation.py` → função `amortissement_rayleigh`.

Objetivo: encontrar `α` e `β` tais que o amortecimento modal desejado seja satisfeito em dois modos de referência. Para um modo com pulsação natural ω, o amortecimento modal ζ(ω) satisfaz:

  $\displaystyle \zeta(\omega) = \frac{1}{2}\left(\frac{\alpha}{\omega} + \beta \, \omega\right)$

Sejam dois modos de referência com pulsação `\omega_p` e `\omega_q` e amortecimentos alvo `\zeta_p` e `\zeta_q`. Formamos o sistema linear 2×2:

  $\begin{pmatrix} \dfrac{1}{\omega_p} & \omega_p \\\\ \dfrac{1}{\omega_q} & \omega_q \end{pmatrix} \begin{pmatrix} \alpha \\\\ \beta \end{pmatrix} = \begin{pmatrix} 2\zeta_p \\\\ 2\zeta_q \end{pmatrix}$

Resolve-se por `np.linalg.solve` (ou fórmula alternativa se singular numericamente). Depois monta-se:

  $C_{base} = \alpha\,M + \beta\,K$  (matriz de amortecimento global)

Observação: o código normalmente calcula `α, β` sobre as versões com BC aplicadas (cópias) para garantir consistência modal com DDL fixos.

### Nota sobre o efeito de `diag=1` em `M` para modos / α,β

Quando as condições de contorno Dirichlet são aplicadas por sobrescrever linhas/colunas e colocando `diag=1` (prática adotada em algumas rotinas deste repositório), isso altera diretamente a estrutura da matriz de massa usada na análise modal: os graus de liberdade fixos passam a ter entradas de massa unitária na diagonal. Consequências práticas:

- Os autovalores/auto-vetores calculados diretamente sobre essa matriz modificada incluem os DOFs 'fixos' com modos triviais (autovetores com entrada 1 no DOF fixo e zeros nos restantes).
- Se `α,β` forem obtidos a partir dos modos (p. ex. das pulsações ω de alguns modos), usar uma `M` com `diag=1` nas linhas fixas pode poluir os modos computados e distorcer levemente as pulsações naturais utilizadas no sistema linear para α/β.

Recomendações:

- Preferir eliminar/condensar os DOFs fixos antes da análise modal (construir `M_ff, K_ff` e realizar a decomposição somente em espaço livre). Isso garante que os `ω` usados para calibrar α/β reflitam apenas os modos físicos.
- Se for mantida a estratégia `diag=1` (por compatibilidade de código), documente que α/β foram calculados com essa convenção e, se necessário, re-calcule α/β em espaço livre para consistência rigorosa.

Implementação no repositório: existe código que cria cópias com BC aplicadas antes da chamada a `amortissement_rayleigh`, mas a forma recomendada (exata) é formar e diagonalizar `M_ff, K_ff`.

---

## 3) Força localizada (envelope trapézio)
Arquivos: `main_cpp.py` e `main_py.py` (função `trap_envelope` inline) e `time_integration.fournisseur_force_localisee`.

Definição (para um excitação com parâmetros `F_max, t_rise, t_hold, t_decay, t0`):

- Para tempo relativo `tr = t - t0`:
  - Se `tr < 0` → amplitude `0`
  - Se `0 ≤ tr < t_rise` → amplitude `F_max * (tr / t_rise)` (rampa)
  - Se `t_rise ≤ tr < t_rise + t_hold` → amplitude `F_max` (plateau)
  - Se `t_rise + t_hold ≤ tr < t_rise + t_hold + t_decay` → amplitude linear decaindo até 0
  - Depois → 0

Essa amplitude é aplicada a um único DOF `i_force` gerando um vetor força `f(t)` de dimensão `n` (zero exceto em `i_force`).

Para chamadas vetorizadas construímos `Fmat` com colunas correspondendo a `F(t_k)` em cada passo: `Fmat` tem shape `(n, n_steps)`.

Tempo discreto:

  $n_{steps} = \lfloor T_{total} / \Delta t \rfloor + 1$,
  $t_k = k \Delta t,\; k=0\ldots n_{steps}-1$.

---

## 4) Integração Newmark-β (β=1/4, γ=1/2)
Arquivos: Python: `src/back_end/fem/time_integration.py` (`integrer_newmark_beta`);
C++: `src/back_end/fem/c++/src/fem/time_integration.cpp`.

Constantes Newmark (com β=1/4, γ=1/2):

  $\beta = \dfrac{1}{4}, \quad \gamma = \dfrac{1}{2}$

Coefficients auxiliares usados em formulas (com `dt = \Delta t`):

  $a_0 = \dfrac{1}{\beta\,dt^2}, \quad a_1 = \dfrac{\gamma}{\beta\,dt}, \quad a_2 = \dfrac{1}{\beta\,dt},$ 

  $a_3 = \dfrac{1}{2\beta}-1, \quad a_4 = \dfrac{\gamma}{\beta}-1, \quad a_5 = dt\left(\dfrac{\gamma}{2\beta}-1\right)$

Extração de DOFs livres (remoção de DDLs Dirichlet):
- Detecta índices `constrained` (heurística: linhas/colunas ≈ 0 e diag≈1) e forma o conjunto `free`.
- Extrai submatrizes `M_ff, C_ff, K_ff` correspondentes aos `free` DOFs.

Matriz eficaz (constante no esquema):

  $K_{eff} = K_{ff} + a_1\,C_{ff} + a_0\,M_{ff}$

Para cada passo `k → k+1` resolvemos para `U_{k+1}^f`:

  $RHS = F_{k+1}^f + M_{ff}\bigl(a_0 U_k^f + a_2 V_k^f + a_3 A_k^f\bigr) + C_{ff}\bigl(a_1 U_k^f + a_4 V_k^f + a_5 A_k^f\bigr)$

  $K_{eff} \; U_{k+1}^f = RHS$

Atualizações (em espaço livre):

  $A_{k+1}^f = a_0 (U_{k+1}^f - U_k^f) - a_2 V_k^f - a_3 A_k^f$

  $V_{k+1}^f = V_k^f + dt\left((1-\gamma) A_k^f + \gamma A_{k+1}^f\right)$

Os valores para DOFs constrangidos ficam em geral mantidos em zero (ou um valor fixo) conforme a convenção do projeto.

Inicialização da aceleração A0 (se não fornecida):

  $A0_f = M_{ff}^{-1} (F_0^f - C_{ff} V0_f - K_{ff} U0_f)$

No código Python, `integrer_newmark_beta` admite tanto um provedor `F(t,k)` quanto uma matriz `Fmat` pré-computada; há variantes C++ equivalentes: `integrer_newmark_beta_with_forces` e `_with_forces_ic` (com condições iniciais fornecidas).

---

## 5) Eventos de pressão / integração por segmentos em `main_cpp` e `simulate_with_press`
Arquivos: `src/back_end/main_cpp.py`, `src/back_end/interactions/press.py`, `src/back_end/fem/c++/src/interactions/press.cpp`.

Fluxo por segmentos (quando `PRESS_EVENTS_ENABLED` e há `press_events`):
1. Construir `cut_times` (cortes) que incluem `t_on`, `t_off` e subdivisões de subida/descida para perfilar `ks(t)`.
2. Ordenar e deduplicar → obter segmentos `[t0s, t1s)`.
3. Para cada segmento:
   - Constrói `K_seg = K_base` e adiciona diagonal em `K_seg[node,node] += ks_eff` se o evento estiver ativo no segmento. Aqui `ks_eff` é a avaliação do perfil polynomial simétrico no tempo médio do segmento (ver `_profil_polynomial_symetrique`).
   - Computa `C_local` como diagonal contendo `cs` se presente.
   - Agora `C_seg` é formado como **C_seg = C_base + C_local** (observe: `C_base = α M + β K_base` e NÃO depende de `K_seg`).
   - Monta `Fmat_seg` (slice das colunas apropriadas de `Fmat`) — `n_steps_seg = floor((t1s - t0s)/dt) + 1`.
   - Chama integrador (C++ `integrer_newmark_beta_with_forces_ic` ou Python `integrer_newmark_beta`) com `M, C_seg, K_seg, Fmat_seg, dt` e ICs `U_prev, V_prev`.
   - Concatena históricos, mantendo continuidade (descarta primeira coluna dos segmentos subsequentes para evitar duplicatas).

Observação física: mesmo fixando a parte Rayleigh (β·K_base), a modificação de K (K_seg) muda as frequências naturais locais e portanto a redistribuição energia pot./cin. pode alterar a evolução aparente de energia total — isto é físico.

---

## 6) Energia (cinética, potencial, total)
Arquivos: `time_integration.py` e C++ `time_integration.cpp` (função `calculer_energies_dans_le_temps`).

Para cada instante `k`:

  $E_{k}^K = \dfrac{1}{2} V_k^T M V_k$ (energia cinética)

  $E_{k}^P = \dfrac{1}{2} U_k^T K U_k$ (energia potencial)

  $E_{k}^{tot} = E_{k}^K + E_{k}^P$

### Qual `K` usar em `E^P` quando `K` varia por segmentos

Quando `K` varia entre segmentos (por exemplo `K_seg = K_base + \Delta K` para modelar uma pressão localizada), há duas convenções possíveis para calcular a energia potencial em cada instante:

1. Usar o `K` efetivo no instante (`K_seg(t_k)`) — isto é, para cada coluna temporal `U_k` usar `E_k^P = 1/2 U_k^T K_seg(t_k) U_k`. Esta é a escolha física mais direta: a energia elástica depende da rigidez presente naquele instante.

2. Usar um `K_ref` fixo (por ex. `K_base`) para todas as instantes e comparar alterações relativas em relação a essa referência. Útil para análises comparativas onde se quer isolar o efeito da variação de rigidez sobre outras grandezas.

Recomendação prática adotada pelo fluxo de segmentos:

- Para relatórios físicos e gráficos temporais de energia use `K_seg(t_k)` (convenção 1). O código já produz históricos alinhados por segmento, então calculamos `E^P` com a `K` ativa no segmento correspondente.
- Para comparações de energia entre simulações (por exemplo, baseline vs press) ou para estimativas de perda atribuível exclusivamente ao amortecimento Rayleigh, é útil também reportar `E^P` com `K_base` como referência (convenção 2). Incluir ambos facilita interpretação.

---

## 7) Discretização do tempo e convenções
- `n_steps = floor(T_total / dt) + 1` e vetor de tempos `t = linspace(0, dt*(n_steps-1), n_steps)`.
- Slicing global → local usa índices: `start = k_acc`, `end = start + n_steps_seg`; `k_acc` é incrementado por `(cols_segment - 1)` após concatenar (pois descartamos primeiras colunas subsequentes).

---

## 8) Localização dos trechos relevantes do código
- Montagem M,K,C: `src/back_end/fem/formulation.py` (funções: `_assemble_system_matrices_nonuniform`, `build_global_mkc_from_config`, `amortissement_rayleigh`).
- Detecção de DDLs fixos: `src/back_end/fem/modal.py` (`detecter_ddl_contraints_mk`) e função similar em C++.
- Newmark (Python): `src/back_end/fem/time_integration.py` (`integrer_newmark_beta`).
- Newmark (C++): `src/back_end/fem/c++/src/fem/time_integration.cpp` (funções `integrer_newmark_beta`, `integrer_newmark_beta_with_forces`, `integrer_newmark_beta_with_forces_ic`).
- Orquestração por segmentos (Python): `src/back_end/interactions/press.py` (`simulate_with_press`) e `src/back_end/main_cpp.py` (fluxo que chama dt_timeint quando presente).
- Orquestração C++: `src/back_end/fem/c++/src/interactions/press.cpp` (versão C++ da lógica de segmentos).

---

## 9) Notas de implementação / convenções
- Vetores coluna: o código assume convenções do Eigen/Numpy (coluna por instante para `U`, `V`, `A` com shapes `(n, n_steps)`).
- Tipos: atenção a formas (full vs submatrizes livres). Ambas as implementações constróem submatrizes `Mff`, `Kff`, `Cff` para DOFs livres.
- Robustez: o código contém escolhas defensivas (checagens de dimensão, fallback ao ler Fmat, verificação de invertibilidade de `K_eff`).

### Nota prática sobre contiguidade e dtype ao chamar C++ / pybind11

Ao passar matrizes/vetores do NumPy para rotinas C++ via pybind11/Eigen, observe:

- Contiguidade de memória: preferir arrays C-contiguos (np.ascontiguousarray) para evitar cópias desnecessárias. O wrapper espera buffers contíguos para mapeamento direto a `Eigen::Map`.
- Dtype consistente: assegure `dtype=np.float64` (64-bit) se o lado C++ espera `double`. Misturar `float32` causa cópias e perda de precisão ou falha.
- Order/shape: para matrizes 2D, mantenha a convenção de armazenamento usada no wrapper (normalmente row-major na transferência para Eigen::Map, embora Eigen normalmente use column-major internamente — os bindings no projeto são escritos para esperar arrays C-contiguos e mapeá-los corretamente). Use `np.require(arr, dtype=np.float64, requirements=['C'])` quando for passar `M, K, C, U, V, A, Fmat`.
- Evitar cópias: quando possível crie os arrays NumPy com o dtype e contiguidade desejada já na construção (ex.: `np.zeros((n,n_steps), dtype=np.float64, order='C')`).

Exemplo mínimo seguro antes de chamar o binding C++:

```python
U = np.ascontiguousarray(U, dtype=np.float64)
M = np.ascontiguousarray(M, dtype=np.float64)
K = np.ascontiguousarray(K, dtype=np.float64)
Fmat = np.ascontiguousarray(Fmat, dtype=np.float64)
# então passe para a função pybind11
```

Seguir estas recomendações minimiza cópias ocultas e garante que o código C++ opere sobre os dados esperados.

---

## 10) Perguntas frequentes / dicas rápidas
- "Por que a energia muda mesmo com C fixo?"
  - Porque `K_seg` muda a rigidez local e, portanto, as frequências e a forma de redistribuição de energia — mesmo que a parte Rayleigh (β·K_base) esteja fixa, a energia total depende da rigidez instantânea.

- "Quero amortecimento totalmente constante (nem `cs`) — como faço?"
  - Defina `USE_LOCAL_DAMPING = False` em `src/back_end/config.py` (já adicionada) ou remova `C_local` antes de formar `C_seg`.

---

Se quiser, eu posso:
- adicionar uma seção com exemplos numéricos rápidos mostrando `Etot(t)` para um caso com/sem pressão;
- exportar uma versão em LaTeX das equações se você preferir uma documentação mais formal.

Arquivo salvo: `docs/main_cpp_formulas.md`  — revise e me diga se quer mais detalhes em alguma etapa específica (por exemplo, passo-a-passo da resolução de `K_eff U = RHS`).
