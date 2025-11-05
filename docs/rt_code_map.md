RT code map — funções e trechos relevantes para migração tempo-real
==================================================================

Objetivo: listar as funções e arquivos mais relevantes para a migração RT, com indicações de onde começar a portar/otimizar. Os locais indicados são os pontos de entrada e as rotinas que manipulam M, K, C, forças e integração.

Python (src/back_end)
---------------------

1) `src/back_end/main_cpp.py`
- Função principal: `main_cpp()` — orquestra simulação usando o módulo C++ `dt_timeint` quando disponível.
- Pontos-chave:
  - montagem M,K,C: `build_global_mkc_from_config(apply_fixed_bc=True, return_meta=True)`
  - cálculo de α,β: `amortissement_rayleigh(...)` (via `formulation.py`) se não fornecido em meta
  - construção de `Fmat` vetorizado e lógica de excitação (função interna `trap_envelope`)
  - construção de `press_events` (lista de dicts) e geração de `cut_times`
  - per-segment: montagem de `K_seg` (cópia de `K` com correções diagonais), `C_local`, e chamada C++:
    `dt_timeint.integrer_newmark_beta_with_forces_ic(M, C_seg, K_seg, Fmat_seg, delta_t, U_prev, V_prev)`
  - fallback: `dt_timeint.integrer_newmark_beta_with_forces(M, C, K, Fmat, delta_t)`
- Relevância RT: é o orquestrador que já demonstra como usar as chamadas C++ por segmento; ideal para mapear API pybind.

2) `src/back_end/interactions/press.py`
- Funções/classes principais:
  - `PressEvent` (dataclass) — estrutura de evento
  - `build_press_segments(n_nodes, press_events, t_start=0.0, t_end=None)` — produz segmentos (start/end + active nodes)
  - `_build_segments_profiled(n_nodes, press_events, T_total)` — subdivide perfis (n_sous_segments)
  - `simulate_with_press(M, K_base, alpha, beta, F_base, dt, press_events, T_total, U0=None, V0=None)` — realiza integração segmentada; usa `integrer_newmark_beta` (Python) ou `dt_timeint.integrer_newmark_beta_with_forces_ic` quando disponível.
- Pontos de atenção RT:
  - `simulate_with_press` constrói `K_seg` por cópia e `C_seg = C_base + C_local` — para RT precisamos evitar copiar `K` inteiro: manter `K_base` imutável e apenas atualizar um vetor diagonal `K_seg_diag`.
  - `decaller_force` helper lida com F_base callable vs precomputed matrix — RT needs preallocated F buffers.

3) `src/back_end/fem/time_integration.py`
- Funções principais (Python integrator reference):
  - `integrer_newmark_beta(M, C, K, F, dt, t_max, U0=None, V0=None, A0=None)` — implementa o esquema Newmark-β (β=1/4, γ=1/2).
  - helpers para extração DOFs livres, montagem `K_eff`, construção de `RHS` e atualizações de `U,V,A`.
- Relevância RT: algoritmo a portar/confirmar com a versão C++ e os coeficientes a precomputar por bloco.

4) `src/back_end/fem/formulation.py`
- Funções principais:
  - `_assemble_system_matrices_nonuniform(...)` — monta M_local e K_local e monta M,K globais
  - `build_global_mkc_from_config(...)` — wrapper que retorna M,K,C e meta (α,β)
  - `amortissement_rayleigh(M, K, modes, zetas)` — calcula α,β a partir de modos
- Relevância RT: `K_base`, `M` e `C_base` são produzidos aqui e devem ser tratados como imutáveis no RT core.

5) `src/back_end/fem/modal.py`
- `detecter_ddl_contraints_mk(...)` e `calculer_frequences_et_modes(M, K, num_modes)` — usados para calibrar α,β.

C++ (src/back_end/fem/c++)
--------------------------

1) `src/back_end/fem/c++/src/fem/time_integration.cpp` (ou equivalente)
- Funções a inspecionar:
  - `integrer_newmark_beta(...)`
  - `integrer_newmark_beta_with_forces(...)`
  - `integrer_newmark_beta_with_forces_ic(...)`
  - `calculer_energies_dans_le_temps(...)`
- Relevância RT: esta é a implementação de alto desempenho a manter e conectar ao RT loop. Inspecionar como são passados buffers (Eigen::Map) e se suportam operações in-place.

2) `src/back_end/fem/c++/src/interactions/press.cpp`
- Versão C++ da lógica de segmentos; ver como aplicam ΔK local e se cópias são feitas.
- Relevância RT: possivelmente reaproveitar utilitários para aplicar correções diagonais sem reconstruir K full.

3) pybind11 bindings (local)
- Módulo `dt_timeint` expõe as funções de integrador. Verificar assinatura exata no `pybind11` .cpp (procure por `PYBIND11_MODULE(dt_timeint, m)`).

Notas práticas (para migração RT)
---------------------------------
- Evitar cópia de `K` por segmento: manter `K_base` imutável, manter vetor `K_diag_corrections` e aplicar correção durante montagem de `K_eff`.
- Pre-alocar buffers NumPy/C++ e utilizar `np.ascontiguousarray(..., dtype=np.float64)` antes de passar para C++ (zero-copy se pybind11/Eigen::Map compatível).
- O Python `simulate_with_press` é um bom guia de lógica sequencial; para RT mova essa lógica para C++ e substitua estrutura de dados por versões in-place e lock-free onde necessário.

Próximo passo
-------------
- Gerar `docs/rt_code_map.md` (este arquivo), `scripts/rt/measure_baseline.py` e stubs C++/pybind (`include/rt_bindings.h`, `src/rt_bindings.cpp`).
- Se quiser, posso gerar stubs agora (bindings + harness).