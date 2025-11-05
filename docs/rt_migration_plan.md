Plano de Migração: Simulação FEM 1D → Tempo-Real (áudio em thread separada)
=====================================================================

Objetivo: Migrar a simulação offline para um simulador em tempo real local com áudio rodando em thread separada. O plano é dividido em fases (A..J). Cada passo inclui: título, descrição curta, justificativa, e referência quando aplicável.

A — Planejamento (requisitos & metas)
-------------------------------------
A.1 Definir metas de latência
- Descrição: Fixar metas numéricas (ex.: alvo 5 ms, máximo 10 ms).
- Justificativa: requisito perceptual e limite para dimensionamento de buffer áudio e taxa de integração.
- Critério de aceite: latência medida <10 ms na máquina alvo.

A.2 Estabelecer taxa de amostragem e tamanho de bloco de áudio
- Descrição: Escolher sample rate (ex.: 48 kHz) e block sizes a testar (256, 512).
- Justificativa: 256@48k ≈ 5.3 ms; 512@48k ≈ 10.7 ms. Iniciar com 256 para margem <10 ms.
- Referência: fase D (loop de áudio).

A.3 Mapear fluxo offline atual
- Descrição: Inventariar funções e arquivos: `src/back_end/main_cpp.py`, `src/back_end/interactions/press.py`, `src/back_end/fem/c++/src/interactions/press.cpp`, `src/back_end/fem/c++/src/fem/time_integration.cpp`, `src/back_end/fem/time_integration.py`.
- Justificativa: identificar pontos a portar para C++ e pontos que permanecem em Python (controle).
- Entregável: documento curto com lista de funções e linhas-chave.

A.4 Definir contratos API (Python ↔ C++)
- Descrição: Especificar funções expostas via pybind11: `rt_start()`, `rt_stop()`, `rt_press_event(event)`, `rt_get_metrics()`.
- Justificativa: reduzir interdependência e chamadas Python dentro do RT loop.

B — API de eventos de press (C++) e canal de eventos
----------------------------------------------------
B.1 Definir struct do evento RT
- Título: `RtPressEvent` (node:uint32, pressed:bool, pressure_level:double, timestamp:double)
- Justificativa: estrutura POD para copy direto em ring buffer.
- Referência: adaptar `press.cpp`.

B.2 Implementar ring buffer lock-free para eventos
- Descrição: SPSC/MPSC ring buffer atômico com capacidade pré-alocada (p.ex. 1024).
- Justificativa: evitar locks no caminho crítico e latência de enfileiramento.
- Sub-passos: escolher impl (custom ou existente), teste de performance, binding pybind.

B.3 Validação ao enfileirar
- Descrição: validação rápida (node range, pressure>=0, timestamp plausível) antes do push.
- Justificativa: evitar eventos inválidos que corrompam K_seg.

B.4 Binding Python
- Descrição: `rt_press_event(node, pressed, level, timestamp)` que empurra para o ring buffer sem bloquear.
- Justificativa: interface simples para GUI/controlador.

C — Loop de simulação tempo real (C++)
-------------------------------------
C.1 Paradigma de bloco e DT
- Descrição: associar 1 bloco de integração por bloco de áudio (recomendado) ou substeps internos se necessário.
- Justificativa: simplificar latência e sincronização com áudio.

C.2 Pré-alocar buffers (startup)
- Descrição: alocar U,V,A (vectors length n), U_block (n × n_steps_block), K_base, M, C_base (read-only), K_seg_diag (n), C_local_diag (n) e workspace numérico/fatorizações.
- Justificativa: evitar alocações dinâmicas no loop RT.

C.3 Representação eficiente de K_seg
- Descrição: manter `K_base` imutável e `K_seg_diag` apenas com correções diagonais; ao formar Keff aplicar diag sem copiar K_full.
- Justificativa: alterações de press são diagonais—update rápido O(#events).

C.4 Atualizar K_seg diagonal in-place no início do bloco
- Descrição: consumir todos eventos do ring buffer e aplicar atualizações (set/add) em `K_seg_diag[node]`; manter contadores por node para múltiplos press simultâneos.
- Justificativa: resposta imediata e consistente para press on/off.

C.5 Formar C_seg = C_base + diag(C_local_diag) (respeitar `USE_LOCAL_DAMPING`)
- Descrição: compor C_seg a cada bloco; se flag desligada usar somente C_base.
- Justificativa: política de amortecimento mantida e eficiente.

C.6 Pré-calcular coeficientes Newmark e montar K_eff
- Descrição: calcular a0..a5; montar `K_eff = (K_base + diag(K_seg_diag))_ff + a1*C_ff + a0*M_ff`. Reutilizar estrutura/fatorização simbólica.
- Justificativa: minimizar custo por bloco.

C.7 Resolver Newmark por bloco
- Descrição: executar 1 passo Newmark com dt = block_duration ou n_substeps se dt interno menor; atualizar U,V,A; preencher U_block com amostras para áudio.
- Justificativa: controle de latência vs estabilidade.

C.8 Saída para áudio/visualização
- Descrição: mover (ou apontar sem copy quando possível) U_block para buffer de áudio (ring buffer) e/ou histórico circular para debug.
- Justificativa: desacoplar gravação/visualização do RT loop.

C.9 Evitar sincronizações pesadas
- Descrição: usar operações atômicas e ring buffers; nenhuma espera bloqueante no loop RT.
- Justificativa: reduzir jitter.

D — Loop de áudio (thread separada)
-----------------------------------
D.1 Thread audio com API low-latency
- Descrição: usar PortAudio/ASIO/WASAPI; thread callback consome ring buffer SPSC.
- Justificativa: latência baixa e confiabilidade.

D.2 Buffer circular SPSC para áudio
- Descrição: sim thread escreve blocos (float32) e audio callback lê; pré-alocar capacidade (>2× block).
- Justificativa: evitar underruns.

D.3 Conversão U -> áudio
- Descrição: mapear nodes para canais/microsintetizador, aplicar ganho, converter para float32; realizar vetorizado no sim thread se possível.
- Justificativa: desempenho e estabilidade.

D.4 Medição underruns e occupancy
- Descrição: contador de underruns no callback e métricas de occupancy no sim thread.
- Justificativa: monitoramento contínuo.

D.5 Sincronização leve
- Descrição: usar atômicos para occupancy; opcional backpressure leve se buffer abaixo de threshold.
- Justificativa: evitar bloqueios.

E — Otimizações críticas
-------------------------
E.1 Evitar alocações dinâmicas no loop RT
- Descrição: reusar buffers e estruturas, evitar std::vector::resize.
- Justificativa: diminuir latência imprevisível.

E.2 Pré-calcular constantes Newmark
- Descrição: compute a0..a5 por mudança de dt.
- Justificativa: economia de operações.

E.3 Atualizar apenas diagonais
- Descrição: quando press altera K, atualizar `K_seg_diag[node]` e, se Keff já montada, apenas sua diagonal numérica.
- Justificativa: trabalho mínimo por evento.

E.4 Reusar factorização e atualizar numericamente
- Descrição: usar solver que suporte numeric updates (LDLT/CHOLMOD) e evitar symbolic refactor.
- Justificativa: grande ganho de performance.

E.5 Minimizar chamadas Python em RT
- Descrição: Python serve apenas para controlar (start/stop/events); evitar callbacks Python no RT thread.
- Justificativa: GIL e latência.

E.6 Memory layout & pybind11
- Descrição: garantir buffers C-contiguous e dtype=float64 para zero-copy; usar Eigen::Map no C++.
- Justificativa: evitar cópias e conversões (ver `docs/main_cpp_formulas.md`).

E.7 Thread priorities
- Descrição: set priorities (audio > sim > controller) quando permitido; documentar permissões necessárias.
- Justificativa: minimizar preemptions.

F — Testes, métricas e validação
-------------------------------
F.1 Unit tests: atualização de diagonal
- Descrição: tests que enfileiram eventos e verificam `K_seg_diag` e contadores por node.
- Justificativa: evitar regressões.

F.2 Unit tests: composição de C_seg
- Descrição: validar `C_seg = C_base + diag(C_local)` com flag True/False.

F.3 Smoke test integrado
- Descrição: executar sim+áudio em modo não-RT com logs; verificar fluxo end-to-end.

F.4 Medição de latência ponta-a-ponta
- Descrição: instrumentar tempos t0 (push), t1 (aplicação), t2 (saída audio) e calcular estatísticas (median, p99).
- Justificativa: requisito de latência.

F.5 Medição de jitter & underruns
- Descrição: coletar histograma de tempos de processamento e contador de underruns.

F.6 Perfil de CPU & WCET
- Descrição: medir tempo de execução por bloco e garantir WCET < block_duration - margin.

F.7 Teste A/B `USE_LOCAL_DAMPING`
- Descrição: validar corretude e perf com o damping local ligado/desligado.

G — Deploy / integração local
-----------------------------
G.1 Integrar Python como controller
- Descrição: Python inicia C++ RT via pybind, envia eventos e solicita métricas; evita executar lógica pesada.

G.2 Expor CLI/Bindings para start/stop/metrics
- Descrição: funções `rt_start`, `rt_stop`, `rt_get_stats` em pybind11.

G.3 Logging leve RT
- Descrição: Circular in-memory log com flush em thread separada.

G.4 Documentação de operação
- Descrição: documentar como ajustar prioridades, drivers recomendados e parâmetros de bloco.

H — Sprints incrementais (sprint-ready checklist)
-------------------------------------------------
H.1 Sprint 1 — Infra mínima
- Implementar ring buffer for events and audio (SPSC); pybind wrapper `rt_press_event`.
- Criar sim thread skeleton que consome events e escreve zeros no audio buffer.
- Acceptance: não travar, latência medida básica.

H.2 Sprint 2 — Integrador & diag updates
- Pré-alocar buffers, implementar `K_seg_diag` in-place update e `C_local_diag`.
- Integrar Newmark (1 step per block).
- Acceptance: testes unitários para diag updates passam.

H.3 Sprint 3 — Otimizações & audio glue
- Implementar conversão U->audio e set thread priorities; medir jitter.
- Acceptance: median latency <10ms em máquina alvo.

H.4 Sprint 4 — Polimento & testes
- Testes A/B damping, docs, scripts de benchmark, e demo script.
- Acceptance: documentação e testes finalizados.

I — Riscos e mitigação
----------------------
I.1 Fallback quando RT não disponível
- Descrição: alertar e usar best-effort scheduling.

I.2 Consistência de press on/off
- Descrição: manter contador por node para múltiplos presses; evitar race conditions.

I.3 Variabilidade do sistema
- Descrição: testar em máquinas target e documentar tuning.

J — Entregáveis
----------------
- Código: `rt_simulator.{cpp,h}`, `rt_audio_bridge.{cpp,h}`, ring buffer util.
- Bindings: pybind11 wrappers (`rt_start`, `rt_stop`, `rt_press_event`, `rt_get_metrics`).
- Tests: unit & integration smoke test.
- Docs: `docs/rt_migration_plan.md` (este arquivo), `docs/rt_run.md` (procedimentos de tuning).
- Demo: `scripts/rt/demo_rt_run.py` (exemplo controlador Python que envia eventos e coleta métricas).

Próximos passos sugeridos (curto prazo)
- Criar stubs C++ e bindings pybind11 (sprint 1), e testes unitários simples para a fila de eventos.
- Rodar smoke test não-RT integrando código existente para validar paths.

---

Fim do plano. Se desejar, eu já gero os stubs C++/pybind e um demo Python (escolha: gerar stubs agora?).