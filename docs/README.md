
# Digital Twin — Simulação Híbrida FEM 1D (Python / C++)

## Vue d'ensemble / Visão Geral

Ce projet implémente un **jumeau numérique (digital twin)** pour la simulation physique d'une corde vibrante de guitare utilisant la **Méthode des Éléments Finis 1D (FEM 1D)**. Le système adopte une **architecture hybride stratégique** qui combine :

- **Python** pour le pré-traitement, l'assemblage matriciel et l'orchestration
- **C++** pour l'intégration temporelle haute performance (Newmark-β)
- **PyQt5** pour l'interface graphique (prototype)

L'objectif est d'atteindre une précision physique tout en préparant le terrain pour une future exécution en **temps réel** (compatible avec l'échantillonnage audio à 44.1 kHz).

### Caractéristiques Principales

- **Discrétisation non-uniforme** : 100 éléments suivant la géométrie des frettes (tempérament égal 12-TET)
- **Segmentation temporelle** : simulation dynamique du contact doigt/frette via méthode de pénalité
- **Amortissement de Rayleigh** : ciblage précis de l'amortissement modal sur modes 1 et 4
- **Pipeline hybride** : transfert minimal-copy entre Python (NumPy) et C++ (Eigen)
- **Génération audio** : export direct en fichiers WAV à partir des déplacements nodaux

> **Note** : Les instructions de build suivent l'environnement de développement Windows (PowerShell). Pour Linux/macOS, adaptez les commandes selon votre shell.

## Sumário / Table des Matières

- [Architecture du Système](#architecture-du-système)
- [Structure du Projet](#structure-du-projet)
- [Prérequis et Dépendances](#prérequis-et-dépendances)
- [Installation](#installation)
- [Build du Module C++](#build-du-module-c)
- [Utilisation](#utilisation)
- [Tests et Validation](#tests-et-validation)
- [Développement](#développement)
- [Troubleshooting](#troubleshooting)

## Architecture du Système

Le système implémente un **flux de données hybride Python ↔ C++** en 7 étapes :

1. **Capture des événements** : enregistrement des interactions utilisateur (pincement, pression)
2. **Assemblage matriciel** : construction des matrices globales M, K, C (Python)
3. **Segmentation temporelle** : calcul des corrections locales ΔK pour chaque segment
4. **Intégration C++** : appel du module `dt_timeint` via pybind11
5. **Concaténation** : assemblage des blocs de solution (t, U, V, A)
6. **Export CSV** : sauvegarde des résultats sur disque
7. **Post-traitement** : génération audio (WAV) et visualisations

### Composants Logiques

**Backend Python** (`src/back_end/`)
- Assemblage FEM : `fem/formulation.py`, `fem/modal.py`
- Interactions : `interactions/press.py`, `interactions/excitation.py`
- Audio : `audio/generate_audio_from_positions.py`
- Configuration centralisée : `config.py` (50+ paramètres)

**Backend C++** (`src/back_end/fem/c++/`)
- Intégrateur Newmark-β haute performance
- Opérations in-place avec Eigen 3.4.1
- Bindings pybind11 : module `dt_timeint`

**Front-end** (`src/front_end/`)
- Interface PyQt5 (prototype indépendant)
- Contrôles clavier pour positionnement des curseurs
- Visualisation temps réel des paramètres d'interaction

## Structure du Projet

```
digital_twin/
├── src/
│   ├── back_end/
│   │   ├── fem/
│   │   │   ├── formulation.py      # Assemblage M, K, C (éléments 1D)
│   │   │   ├── modal.py            # Analyse modale (valeurs propres)
│   │   │   ├── time_integration.py # Intégrateur Python (référence)
│   │   │   └── c++/
│   │   │       ├── src/fem/
│   │   │       │   └── time_integration.cpp  # Newmark-β (Eigen)
│   │   │       ├── pybind_bindings.cpp
│   │   │       └── CMakeLists.txt
│   │   ├── interactions/
│   │   │   ├── press.py            # Méthode de pénalité + Hermite smoothstep
│   │   │   └── excitation.py       # Enveloppe trapézoïdale
│   │   ├── audio/
│   │   │   └── generate_audio_from_positions.py  # CSV → WAV
│   │   ├── analysis/               # FFT, spectrogrammes
│   │   ├── viz/                    # Plots, animations
│   │   ├── io/                     # Export CSV
│   │   ├── config.py               # Configuration centralisée (50+ params)
│   │   └── main_cpp.py             # Orchestrateur principal
│   └── front_end/
│       ├── gui.py                  # Interface PyQt5
│       ├── corde_widget.py         # Widget de visualisation
│       └── styles/
├── dt_timeint/                     # Package Python (reçoit le .pyd/.so)
│   └── __init__.py
├── third_party/
│   └── eigen-3.4.1/                # Bibliothèque C++ (incluse)
├── docs/
│   └── README.md                   # Ce fichier
├── scripts/                        # Tests et validation
├── requirements.txt                # Dépendances runtime
├── requirements-dev.txt            # Dépendances build/développement
└── build.ps1                       # Script de build automatisé
```

## Formulation Mathématique (Résumé)

### Élément Fini 1D (Corde Vibrante)

**Matrices élémentaires** (2 nœuds, DOF transversal `u`):

- **Masse consistante** : `M_e = (μ·Δx/6) · [[2,1],[1,2]]`
- **Rigideur** : `K_e = (T/Δx) · [[1,-1],[-1,1]]`

où `μ` = densité linéique (kg/m), `T` = tension (N), `Δx` = longueur de l'élément.

### Amortissement de Rayleigh

```
C = α·M + β·K
```

Les coefficients `α`, `β` sont calculés en imposant l'amortissement cible `ζ` sur deux modes de référence (système 2×2). Voir `fem/formulation.py::amortissement_rayleigh()` pour l'implémentation.

### Intégration Temporelle (Newmark-β)

Paramètres : `β = 1/4`, `γ = 1/2` (inconditionnellement stable)

À chaque pas de temps :
1. Assemblage du système effectif : `K_eff = K_ff + a₁·C_ff + a₀·M_ff`
2. Factorisation (LDLT/LLT avec Eigen)
3. Résolution : `K_eff · U_{k+1} = RHS`
4. Mise à jour des vitesses et accélérations

### Méthode de Pénalité (Contact Frette)

```
K_seg = K_base + ΔK
ΔK_jj = k_s,eff(t)  (nœud pressé)
```

Profil temporel lisse (Hermite smoothstep) :
```
k_s,eff(t) = k_s,max · h(s)
h(s) = 3s² - 2s³,  s ∈ [0,1]
```

Garantit transitions C¹-continues (dérivées nulles aux extrémités).

## Prérequis et Dépendances

### Environnement Python

- **Python 3.10+** (recommandé : 3.11 ou 3.12)
- **Gestionnaire d'environnements** : `venv` ou Conda

### Bibliothèques Python

**Runtime** (`requirements.txt`) :
- `numpy >= 2.3.4` — Assemblage FEM, tampons mémoire contigus
- `scipy >= 1.16.3` — Valeurs propres, interpolation
- `pandas >= 2.3.3` — Manipulation de données
- `matplotlib` — Visualisations
- `PyQt5` — Interface graphique

**Développement** (`requirements-dev.txt`) :
- `pybind11 >= 3.0.1` — Bindings Python/C++
- `cmake >= 4.1.2` — Système de build
- Outils de test et packaging

### Build C++

**Compilateur** (support C++17 requis) :
- **Windows** : Visual Studio Build Tools 2019+ (MSVC) ou MinGW-w64 (g++ 12+)
- **Linux** : g++ 12+ ou clang 14+
- **macOS** : Xcode Command Line Tools (clang)

**CMake** : version >= 3.20 recommandée

**Bibliothèque numérique** :
- **Eigen 3.4.1** — Incluse dans `third_party/` (aucune installation requise)

### Outils Recommandés

- **Windows** : PowerShell 5.1+ ou PowerShell Core 7+
- **VS Code** : extensions Python, C++, CMake Tools (optionnel)

## Installation

### 1. Cloner le Dépôt

```powershell
git clone <repository-url>
cd digital_twin
```

### 2. Créer l'Environnement Python

**Avec venv** (recommandé) :
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows PowerShell
# source .venv/bin/activate     # Linux/macOS
```

**Avec Conda** (alternatif) :
```powershell
conda create -n digital_twin python=3.11
conda activate digital_twin
```

### 3. Installer les Dépendances Python

**Pour utilisation uniquement** (runtime) :
```powershell
pip install -r requirements.txt
```

**Pour développement** (build + test) :
```powershell
pip install -r requirements-dev.txt
```

> 💡 **Note** : `requirements-dev.txt` inclut `pybind11` et `cmake` nécessaires pour compiler le module C++. Utilisez ce fichier si vous devez rebuilder le module natif.

## Build du Module C++

### Méthode Automatisée (Recommandée)

Le projet fournit un **script de build PowerShell** qui automatise :
- Configuration CMake
- Compilation avec le compilateur système
- Copie de l'artefact `.pyd`/`.so` vers `dt_timeint/`

**Windows (PowerShell)** :
```powershell
# Activer l'environnement virtuel
.\.venv\Scripts\Activate.ps1

# Exécuter le script de build
.\build.ps1
```

**Linux/macOS** :
```bash
source .venv/bin/activate
./build.sh  # Si disponible, sinon voir build manuel
```

### Build Manuel (Avancé)

Si le script automatisé échoue ou pour debugging :

```powershell
# 1. Créer le répertoire de build
mkdir build_dt_rt -Force
cd build_dt_rt

# 2. Configurer avec CMake
cmake ../src/back_end/fem/c++ `
  -DCMAKE_BUILD_TYPE=Release `
  -DPYTHON_EXECUTABLE=(Get-Command python).Source

# 3. Compiler
cmake --build . --config Release

# 4. Copier l'artefact
cp Release/dt_timeint.pyd ../dt_timeint/  # Windows
# cp dt_timeint.so ../dt_timeint/          # Linux/macOS

cd ..
```

### Vérification du Build

Tester l'importation du module compilé :

```powershell
python -c "import dt_timeint; print(dt_timeint._is_loaded())"
```

✅ **Succès** : affiche `True`  
❌ **Échec** : voir [Troubleshooting](#troubleshooting)

> ⚠️ **Windows (MSVC)** : Pour éviter les erreurs de linking, compilez dans un terminal "x64 Native Tools Command Prompt for VS" ou configurez `vcvars64.bat`.

## Utilisation

### Exécution de la Simulation Complète

L'orchestrateur principal gère tout le pipeline (assemblage → segmentation → intégration C++ → post-traitement) :

```powershell
# Activer l'environnement
.\.venv\Scripts\Activate.ps1

# Lancer la simulation
python src/back_end/main_cpp.py
```

**Résultats générés** :
- `src/back_end/results/data/string_positions.csv` — Solution temporelle complète (t, u₀, u₁, ..., u₁₀₀)
- `src/back_end/results/audios/*.wav` — Fichiers audio (signal capté au nœud virtuel)
- `src/back_end/results/plots/*.png` — Visualisations (optionnel)

### Configuration de la Simulation

Modifier les paramètres dans `src/back_end/config.py` :

```python
# Paramètres physiques
L = 0.64802          # Longueur corde (m)
T = 72.0             # Tension (N)
MU = 0.00037         # Densité linéique (kg/m)

# Discrétisation temporelle
DT = 1/44100         # Pas de temps (s)

# Amortissement (modes 1 et 4)
DAMPING_MODES_REF = [1, 4]
DAMPING_ZETAS_REF = [0.001, 0.001]

# Événements de pression
PRESS_EVENTS_ENABLED = True
PRESS_KS = 1e9       # Raideur de pénalité (N/m)
```

### Lancement de l'Interface Graphique

Le front-end PyQt5 (prototype indépendant) :

```powershell
python src/front_end/main.py
```

**Contrôles clavier** :
- `A`/`D` : Déplacer curseur bleu (position de pression)
- `←`/`→` : Déplacer curseur orange (point d'attaque)
- `0-9`, `-`, `=` : Sauter directement aux frettes 1-12
- `W` : Activer pression (Press)
- `↑` : Déclencher pincement (Pluck)

### Utilisation Avancée (API Directe)

Appel direct au module C++ (pour développement/debug) :

```python
import numpy as np
from src.back_end.fem.formulation import build_global_mkc_from_config
import dt_timeint

# 1. Assembler les matrices
M, K, C = build_global_mkc_from_config()

# 2. Préparer les forces (matrice N_nodes × N_steps)
N_nodes = 101
N_steps = 44100  # 1 seconde @ 44.1 kHz
Fmat = np.zeros((N_nodes, N_steps))
Fmat[50, 100:500] = 10.0  # Force au nœud 50, 100-500 samples

# 3. Conditions initiales
U0 = np.zeros(N_nodes)
V0 = np.zeros(N_nodes)

# 4. Intégration
t, U, V, A = dt_timeint.integrer_newmark_beta_with_forces_ic(
    M, C, K, Fmat, dt=1/44100, U0=U0, V0=V0
)

print(f"Solution : {U.shape}")  # (N_nodes, N_steps)
```

## Tests et Validation

### Tests de Vérification

Le répertoire `scripts/` contient des tests de validation :

```powershell
# Test minimal de l'intégrateur
python scripts/test_dt_timeint_minimal.py

# Comparaison Python vs C++
python src/back_end/fem/compare_cpp_python_integrator.py

# Smoke test complet
python src/back_end/fem/smoke_test_dt_timeint.py
```

### Outils de Diagnostic

```powershell
# Vérifier matrices K, M
python tools/check_K.py
python tools/check_Fmat.py

# Inspecter positions calculées
python tools/check_positions.py
```

### Tests Unitaires (Optionnel)

Si `pytest` est configuré :

```powershell
pytest tests/ -v
```

## Documentation Technique

### Documentation Code

- **Docstrings Python** : modules `fem/`, `interactions/`, `audio/`
- **Commentaires C++** : `src/back_end/fem/c++/src/fem/time_integration.cpp`
- **Configuration** : annotations détaillées dans `config.py`

## Développement

### Workflow de Développement

1. **Créer une branche** pour votre fonctionnalité
   ```powershell
   git checkout -b feature/nouvelle-fonctionnalite
   ```

2. **Modifier le code** selon la composante :
   - **Formulation FEM** : `src/back_end/fem/formulation.py`
   - **Intégration C++** : `src/back_end/fem/c++/src/fem/time_integration.cpp`
   - **Interactions** : `src/back_end/interactions/press.py`
   - **Configuration** : `src/back_end/config.py`

3. **Rebuilder le module C++** (si modifié) :
   ```powershell
   .\build.ps1
   ```

4. **Tester les modifications** :
   ```powershell
   python scripts/test_dt_timeint_minimal.py
   python src/back_end/main_cpp.py
   ```

5. **Documenter les changements** :
   - Code : docstrings/commentaires
   - Utilisateur : ce README

### Conventions de Code

**Python** :
- Style : PEP 8 (snake_case pour fonctions/variables)
- Docstrings : format NumPy/Google
- Type hints recommandés pour fonctions publiques

**C++** :
- Style : camelCase pour variables locales, PascalCase pour classes
- Commentaires détaillés pour sections algorithmiques
- Utiliser `const` et références quand approprié

### Structure des Commits

```
type(scope): description courte

Détails optionnels sur les changements.

Exemples de type: feat, fix, docs, refactor, test, perf
```

### Débugger le Module C++

**Windows (Visual Studio)** :
1. Compiler en mode Debug : `cmake --build . --config Debug`
2. Lancer Python depuis VS avec debugger attaché
3. Points d'arrêt dans `time_integration.cpp`

**Linux/macOS (GDB)** :
```bash
gdb --args python src/back_end/main_cpp.py
(gdb) break time_integration.cpp:150
(gdb) run
```

## Troubleshooting

### Problèmes de Build C++

#### ❌ Erreur : "CMake not found" ou "compiler not found"

**Solution Windows** :
```powershell
# Installer Visual Studio Build Tools
winget install Microsoft.VisualStudio.2022.BuildTools

# OU installer CMake séparément
winget install Kitware.CMake

# Redémarrer PowerShell après installation
```

**Solution Linux** :
```bash
sudo apt install cmake g++  # Debian/Ubuntu
sudo dnf install cmake gcc-c++  # Fedora
```

#### ❌ Erreur : "Python.h not found"

**Cause** : Headers de développement Python manquants

**Solution** :
```bash
# Linux
sudo apt install python3-dev  # Debian/Ubuntu

# Windows : réinstaller Python avec "Include development headers"
```

#### ❌ Erreur de linking : "unresolved external symbol"

**Cause** : Incompatibilité ABI Python ou compilateur

**Solution** :
1. Vérifier la version Python utilisée :
   ```powershell
   python --version
   (Get-Command python).Source
   ```

2. Compiler dans l'environnement MSVC approprié :
   ```powershell
   # Ouvrir "x64 Native Tools Command Prompt for VS"
   cd C:\path\to\digital_twin
   .venv\Scripts\Activate.ps1
   .\build.ps1
   ```

### Problèmes d'Importation Python

#### ❌ ImportError: "cannot import name 'dt_timeint'"

**Diagnostics** :
```powershell
# Vérifier présence du .pyd/.so
ls dt_timeint/

# Vérifier compatibilité
python -c "import sys; print(sys.version)"
python -c "import dt_timeint; print(dt_timeint.__file__)"
```

**Solutions** :
1. Rebuilder avec la bonne version Python activée
2. Vérifier nom du fichier : doit être `dt_timeint.pyd` (Windows) ou `dt_timeint.so` (Linux)
3. Vérifier que `dt_timeint/__init__.py` existe

#### ❌ "DLL load failed" (Windows)

**Cause** : DLLs runtime manquantes (MSVC, ucrtbase, etc.)

**Solution** :
```powershell
# Installer Visual C++ Redistributables
winget install Microsoft.VCRedist.2015+.x64
```

### Problèmes de Simulation

#### ⚠️ "Solution contains NaN or Inf"

**Causes possibles** :
1. Pas de temps trop grand → réduire `DT` dans `config.py`
2. Conditions initiales instables → vérifier `U0`, `V0`
3. Amortissement trop faible → augmenter `DAMPING_ZETAS_REF`

#### ⚠️ Simulation très lente

**Optimisations** :
1. Vérifier build en mode Release (pas Debug)
2. Réduire `N_STEPS` ou augmenter `DT`
3. Profiler avec :
   ```python
   import cProfile
   cProfile.run('main_function()', sort='cumtime')
   ```

### Obtenir de l'Aide

**Logs détaillés** :
```powershell
# Build avec verbose
cmake --build . --config Release --verbose

# Exécution avec debug Python
python -v src/back_end/main_cpp.py
```

**Rapport de bug** : inclure
- Version Python (`python --version`)
- Version compilateur (`gcc --version` ou dans Visual Studio)
- Log complet CMake/build
- Trace d'erreur Python complète

## Roadmap

### Version Actuelle (Prototype)

✅ Architecture hybride Python/C++ fonctionnelle  
✅ Maillage non-uniforme (12-TET)  
✅ Segmentation temporelle (méthode de pénalité)  
✅ Génération audio (WAV)  
✅ Front-end PyQt5 (prototype indépendant)  

### Prochaines Étapes

🔲 **Intégration Front-end ↔ Backend**  
   - Communication temps réel via signaux Qt ou WebSocket
   - Streaming audio live

🔲 **Optimisations Performance**  
   - Parallélisation OpenMP dans l'intégrateur C++
   - Gestion GIL Python (release pendant calculs C++)
   - Cache de factorisations matricielles

🔲 **Extensions Physiques**  
   - Modèle de pickup électromagnétique
   - Couplage corde-corps (résonance caisse)
   - Raideur flexionnelle (correction hautes fréquences)

🔲 **Déploiement**  
   - Packaging (`setup.py`, wheels précompilés)
   - CI/CD (GitHub Actions : build multi-plateforme)
   - Documentation Sphinx/ReadTheDocs

## Licence

Ce projet est sous licence **MIT** — libre pour usage académique, commercial et modification.

Voir le fichier `LICENSE` pour les termes complets.

## Auteurs et Remerciements

**Développeurs** : Lucas P. SOUZA et Dilane Junior WANKAM
**Institution** : ENIB (École Nationale d'Ingénieurs de Brest)

**Bibliothèques et Outils** :
- [NumPy](https://numpy.org) — Calcul scientifique Python
- [SciPy](https://scipy.org) — Valeurs propres, interpolation
- [Eigen](https://eigen.tuxfamily.org) — Algèbre linéaire C++
- [pybind11](https://pybind11.readthedocs.io) — Bindings Python/C++
- [PyQt5](https://riverbankcomputing.com/software/pyqt) — Interface graphique
- [CMake](https://cmake.org) — Système de build cross-platform

**Remerciements spéciaux** : Professeurs et collègues ayant contribué à la formulation mathématique et validation physique du modèle.

---

📧 **Contact** : [Ajouter email ou lien GitHub]  
🎸 **Bonne simulation !**