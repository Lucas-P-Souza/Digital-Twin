"""Quick test: compare energy decay with (a) no press events, (b) press events with USE_LOCAL_DAMPING=False

This script constructs a small uniform chain, sets initial displacement, and runs
simulate_with_press for two cases. It prints the max relative difference in total
energy between the baseline (no press) and press-without-local-damping.
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
import sys
# ensure repository root is on sys.path so Python can import the 'src' package
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.back_end.fem.formulation import _assemble_system_matrices_nonuniform, amortissement_rayleigh
from src.back_end.interactions.press import PressEvent, simulate_with_press
from src.back_end.fem.time_integration import calculer_energies_dans_le_temps

# small uniform chain
n_elems = 10
dx = 0.05
dxs = [dx] * n_elems
T = 100.0
MU = 0.01

# assemble
M, K, C = _assemble_system_matrices_nonuniform(dxs, tension=T, lin_density=MU, apply_fixed_bc=True)
# compute rayleigh using two modes
alpha, beta, _, omegas = amortissement_rayleigh(M, K, (0, 1), (0.001, 0.001))

# time params
dt = 1e-4
T_total = 0.02

# initial displacement: first mode-like (sin)
n = M.shape[0]
x = np.linspace(0.0, 1.0, n)
U0 = np.sin(np.pi * x)
V0 = np.zeros_like(U0)

# no external forcing
def F_zero(t, k):
    return np.zeros(n, dtype=float)

# baseline: no press events -> use integrer_newmark_beta via simulate_with_press with empty events
t0, U0_hist, V0_hist, A0_hist = simulate_with_press(M, K, alpha, beta, F_zero, dt, [], T_total, U0=U0, V0=V0)
Ek0, Ep0, Et0 = calculer_energies_dans_le_temps(M, K, U0_hist, V0_hist)

# press event but disable local damping via config flag
from src.back_end import config as _cfg  # type: ignore
_cfg.USE_LOCAL_DAMPING = False

# small press event at internal node 3
pe = PressEvent(node=3, t_on=0.005, t_off=0.01, ks=1e5, cs=1.0, n_sous_segments=4)

t1, U1_hist, V1_hist, A1_hist = simulate_with_press(M, K, alpha, beta, F_zero, dt, [pe], T_total, U0=U0, V0=V0)
Ek1, Ep1, Et1 = calculer_energies_dans_le_temps(M, K, U1_hist, V1_hist)

# compare total energy
# resample if lengths differ
L0 = Et0.shape[0]
L1 = Et1.shape[0]
Lmin = min(L0, L1)
Et0s = Et0[:Lmin]
Et1s = Et1[:Lmin]

max_rel_diff = np.max(np.abs(Et0s - Et1s) / (np.maximum(1e-12, np.abs(Et0s))))
print(f"max relative diff in Etot (baseline vs press with USE_LOCAL_DAMPING=False): {max_rel_diff:.3e}")

# To inspect damping (decay) rates, estimate exponential decay slope of Etot
# after the press event (fit log(Et) = a + b*t, slope b is decay rate).
t_global = t0[:Lmin]
t_cut = 0.012
mask = t_global >= t_cut
if mask.sum() >= 3:
    import numpy as _np
    tt = t_global[mask]
    y0 = Et0s[mask]
    y1 = Et1s[mask]
    # avoid zeros
    y0[y0 <= 0] = 1e-16
    y1[y1 <= 0] = 1e-16
    ln0 = _np.log(y0)
    ln1 = _np.log(y1)
    # linear least squares for slope
    A = _np.vstack([tt, _np.ones_like(tt)]).T
    b0, a0 = _np.linalg.lstsq(A, ln0, rcond=None)[0]
    b1, a1 = _np.linalg.lstsq(A, ln1, rcond=None)[0]
    print(f"decay slope baseline (b0) = {b0:.6e}, press/no-local (b1) = {b1:.6e}, relative diff = {abs(b0-b1)/max(1e-12,abs(b0)):.3e}")
    if abs(b0 - b1) / max(1e-12, abs(b0)) < 1e-2:
        print("PASS: decay slopes match within 1%")
    else:
        print("NOTICE: decay slopes differ — inspect further")
else:
    print("Not enough points after t_cut to estimate decay slope reliably")

# restore flag
_cfg.USE_LOCAL_DAMPING = True
