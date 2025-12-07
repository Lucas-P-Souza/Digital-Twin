
# Digital Twin — FEM 1D Hybrid Simulation (Python / C++)

Este repositório contém um protótipo de simulador físico (jumeau numérique) para uma corda vibrante usando Elementos Finitos 1D (FEM 1D). O projeto adota uma arquitetura híbrida: pré-processamento e orquestração em Python e núcleos numéricos de alta performance implementados em C++ e expostos a Python via `pybind11`.

Este README descreve como configurar, compilar e executar o projeto, além de apontar para os principais módulos e como desenvolver/estender o código.

> Observação: instruções específicas de plataforma na seção "Build do Módulo C++" seguem exemplos para Windows (PowerShell), que é o ambiente de desenvolvimento utilizado neste workspace.

## Sumário

- Visão geral
- Estrutura do repositório
- Tecnologias e dependências
- Como preparar o ambiente Python
- Build do módulo C++ (CMake / pybind11) — instruções Windows
- Uso básico / exemplos
- Testes rápidos
- Desenvolvimento e contribuição
- Troubleshooting

## Visão geral

O sistema simula a dinâmica de uma corda usando FEM 1D e integração temporal Newmark-β. Arquitetura principal:

- Python (pré-processamento): montagem das matrizes globais (`M`, `K`, `C`), preparação de eventos/segmentos, geração das forças e orquestração da simulação.
- C++ (núcleo numérico): integrador Newmark-β (free-DOF extraction, montagem de `K_eff`, fatoração com Eigen, resolução para múltiplos RHS). Ligado a Python via `pybind11` no pacote `dt_timeint`.
- Front-end (opcional): protótipo GUI em PyQt5 para controlar e visualizar a simulação (`src/front_end`).

O pipeline principal: Python monta as matrizes e configura segmentos locais, chama o integrador compilado (`dt_timeint`) por segmento, recebe blocos de solução e concatena resultados para post-processamento (ex.: geração de áudio, CSVs, plots).

## Estrutura chave do repositório

- `src/back_end/` — código Python de pré-processamento, montagem FEM, geração de forças e orquestração.
- `src/back_end/fem/c++/` — implementação C++ do integrador + bindings `pybind11`.
- `dt_timeint/` — pacote Python que recebe o `.pyd` compilado (extensão nativa) e carrega-o dinamicamente.
- `src/front_end/` — protótipo GUI (PyQt5).
- `docs/` — documentação e notas (inclui `temp.tex` com detalhes matemáticos e derivação).

## Principais conceitos numéricos (resumo)

- Elemento 1D linear: matrizes de elemento

	- Massa consistente: `M_e = (mu * dx / 6) * [[2,1],[1,2]]`
	- Rigidez: `K_e = (T / dx) * [[1,-1],[-1,1]]`

- Amortecimento de Rayleigh: `C = alpha * M + beta * K`. Os coeficientes `alpha,beta` são determinados impondo amortecimento desejado em duas frequências alvo (sistema 2×2 explicado em `docs/temp.tex`).

- Integração temporal: Newmark-β (no código: β=1/4, γ=1/2 por padrão). O integrador monta `K_eff = K_ff + a1*C_ff + a0*M_ff`, factoriza e resolve para `U_{k+1}^f`; depois atualiza `V` e `A`.

Detalhes completos das fórmulas e das manipulações algébricas estão em `docs/temp.tex`.

## Dependências

- Python 3.10+ recomendado (use um `venv`).
- Pacotes Python (veja `requirements.txt`): `numpy`, `scipy`, `pandas`, `matplotlib`, `pybind11`, `cmake`, entre outros.
- Build C++: `CMake` (>= 3.20 recomendado), compilador com suporte a C++17 (MSVC/MSBuild, g++, clang). No Windows, recomenda-se Visual Studio Build Tools (MSVC) ou Mingw-w64 se preferir g++.
- Biblioteca C++: `Eigen` já incluída como `third_party/eigen-3.4.1`.

## Preparar o ambiente Python (PowerShell)

Abra PowerShell na raiz do repositório e crie/ative um ambiente virtual:

```powershell
# criar venv (se ainda não existir)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# instalar dependências Python
pip install -r requirements.txt
```

Se usar Conda, ajuste conforme sua preferência.

### Instalação de dependências: runtime vs desenvolvimento

Este repositório usa dois ficheiros de dependências:

- `requirements.txt` — dependências mínimas para executar a aplicação (runtime). Use este ficheiro quando apenas quiser rodar a simulação e o artefato nativo (`.pyd`) já estiver disponível.
- `requirements-dev.txt` — dependências adicionais necessárias para desenvolvimento e build (ex.: `pybind11`, `cmake`, ferramentas de teste e empacotamento).

Comandos recomendados (PowerShell):

```powershell
# instalar apenas dependências runtime
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# instalar também dependências de desenvolvimento (build/test)
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

## Build do Módulo C++ (uso do script de build)

O projeto inclui um script de build PowerShell que automatiza toda a sequência: configuração com CMake, compilação e cópia do artefato `.pyd` para o diretório `dt_timeint/`. Recomendamos usar esse script para evitar passos manuais e garantir que o artefato seja colocado no local correto.

Exemplo (PowerShell, a partir da raiz do repositório):

```powershell
# ative o venv primeiro, se ainda não ativo
.\.venv\Scripts\Activate.ps1

# execute o script de build fornecido
.\build.ps1

# o script deve configurar, compilar e copiar o .pyd para dt_timeint\
```

Observações:
- O nome do script pode variar (por exemplo `build.ps1` ou outro helper fornecido no repositório). Use o script incluído no projeto; ele já trata da cópia do artefato para `dt_timeint/`.
- Se o script emitir mensagens de erro, copie o log e execute em um terminal com o ambiente de compilação adequado (ex.: "x64 Native Tools Command Prompt for VS" para MSVC).

## Teste rápido de importação

Após a execução bem-sucedida do script de build (que copia o `.pyd` para `dt_timeint/`), faça um teste rápido:

```powershell
python -c "import dt_timeint; print(dt_timeint._is_loaded())"
```

Se imprimir `True`, a extensão nativa foi carregada com sucesso.

## Uso básico / exemplos

Executar o orquestrador principal implementado em Python que chama o integrador C++ (arquivo utilizado pelo backend para execuções que dependem do núcleo nativo):

```powershell
# a partir da raiz do repositório, com o venv ativado
python src/back_end/main_cpp.py
```

Observação:
- `src/back_end/main_cpp.py` é o script Python que prepara segmentos, monta matrizes e invoca o módulo compilado (`dt_timeint`). Use este ponto de entrada quando quiser executar a simulação que depende diretamente do integrador C++.

Exemplo de chamada direta ao integrador (conceitual, para desenvolvimento/depuração):

```python
import numpy as np
import dt_timeint

# M, C, K, Fmat devem ser arrays NumPy (contíguos)
# dt_timeint.integrer_newmark_beta_with_forces_ic(M, C, K, Fmat, dt, U0, V0)
```

Consulte `src/back_end` para detalhes de montagem e exemplos de uso no código do projeto.

## Testes e verificação

- Há testes e scripts auxiliares no repositório (`scripts/`, `tools/`) que ajudam a validar a montagem das matrizes e a integridade do integrador.
- Teste de importação da extensão: ver seção anterior.
- Para testes unitários Python, execute o que for aplicável com `pytest` se houver testes configurados.

## Desenvolvimento

- Estilo de contribuição: abra issues/PRs para mudanças substanciais.
- Para desenvolver nos bindings C++: modifique o código fonte em `src/back_end/fem/c++/`, recompile e copie o `.pyd` para `dt_timeint/` para testar a integração com Python.
- Documente mudanças matemáticas em `docs/temp.tex` — esse arquivo contém as derivadas e as fórmulas usadas pelo integrador (massa, rigidez, Rayleigh, Newmark).

## Troubleshooting

- Erro de compilação CMake / compilador:
	- No Windows, instale o "Build Tools for Visual Studio" e certifique-se de selecionar o workload "C++ build tools".
	- Verifique que `cmake` está no `PATH` e que o gerador é compatível com seu compilador.
	- Para problemas de linking com Python: verifique se a versão do Python usada no `venv` é a mesma associada ao build (ABI compatível). Com MSVC, é preferível usar o `vcvars`/x64 Native Tools environment.

- O `.pyd` não é carregado:
	- Confirme o nome do arquivo gerado e copie para `dt_timeint/` com o nome `dt_timeint.pyd`.
	- Verifique que `dt_timeint/__init__.py` carrega o módulo esperado.

## Licença

Adicione aqui a licença escolhida para o projeto (por exemplo, MIT, BSD, ou outra). Se desejar, eu posso inserir um `LICENSE` com o texto apropriado.

## Contato / Agradecimentos

Desenvolvedor: Lucas (repositório local). Ferramentas e bibliotecas principais: `numpy`, `scipy`, `pybind11`, `Eigen`, `CMake`.

---

Se quiser, eu posso:

- criar um `LICENSE` e commitar os arquivos modificados;
- gerar um `CONTRIBUTING.md` curto com padrões de PR/commit;
- compilar uma versão PDF da documentação LaTeX (`docs/temp.tex`) localmente (se você autorizar executar `pdflatex` aqui e tiver TeX instalado).