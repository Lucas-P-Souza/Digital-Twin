import numpy as np
from pathlib import Path
import sys

# Ensure project root on sys.path
ROOT = Path('.').resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.back_end import config as _cfg
from src.back_end.fem.formulation import build_global_mkc_from_config, build_node_positions_from_config

# Build matrices (same as main_cpp)
res = build_global_mkc_from_config(apply_fixed_bc=True, return_meta=True)
if len(res) == 4:
    M, K, C, meta = res
else:
    M, K, C = res[:3]
    meta = {}

L_eff = float(getattr(_cfg, 'L', 1.0))
n = M.shape[0]
x_coords = build_node_positions_from_config(n)

# force location
x_p_rel = float(getattr(_cfg, 'PLUCK_POS', 0.25))
x_force = float(x_p_rel * L_eff)
i_force = int(np.argmin(np.abs(x_coords - x_force)))

F_max = float(getattr(_cfg, 'EXCITATION_F_MAX', 1.0))
t_rise = float(getattr(_cfg, 'EXCITATION_T_RISE', 0.01))
t_hold = float(getattr(_cfg, 'EXCITATION_T_HOLD', 0.03))
t_decay = float(getattr(_cfg, 'EXCITATION_T_DECAY', 0.005))

# compute T_total as in main_cpp
nos_press = [6, 11, 17, 21, 25, 29, 34, 38, 41, 44, 48, 51]
t0 = 1.0
exc_times = []
for idx, node_press in enumerate(nos_press, start=1):
    t_pinc = t0 + 1.0
    exc_times.append(t_pinc)
    if idx == 6:
        t0 = t0 + 2.0
    else:
        t0 = t0 + 1.0
T_total = t0 + 0.5

delta_t = float(getattr(_cfg, 'DT', 1e-4))

n_steps = int(np.floor(T_total / float(delta_t))) + 1
t_vec = np.linspace(0.0, float(delta_t) * (n_steps - 1), n_steps)
Fmat = np.zeros((n, n_steps), dtype=float)

def trap_envelope(t_arr: np.ndarray, t0_local: float) -> np.ndarray:
    tr = t_arr - float(t0_local)
    out = np.zeros_like(tr, dtype=float)
    t1 = float(t_rise)
    t2 = float(t_rise + t_hold)
    t3 = float(t_rise + t_hold + t_decay)
    if t1 > 0.0:
        mask_rise = (tr >= 0.0) & (tr < t1)
        out[mask_rise] = F_max * (tr[mask_rise] / t1)
        mask_hold = (tr >= t1) & (tr < t2)
        out[mask_hold] = F_max
    else:
        mask_hold = (tr >= 0.0) & (tr < t2)
        out[mask_hold] = F_max
    if t_decay > 0.0:
        mask_decay = (tr >= t2) & (tr < t3)
        out[mask_decay] = F_max * (1.0 - (tr[mask_decay] - t2) / t_decay)
    return out

for tt in exc_times:
    amp = trap_envelope(t_vec, tt)
    if 0 <= i_force < n:
        Fmat[i_force, :] += amp

print('i_force, n, max abs Fmat:', i_force, n, float(np.abs(Fmat).max()))
print('sum of Fmat row i_force:', float(Fmat[i_force, :].sum()), 'nonzeros:', int((Fmat[i_force, :] != 0).sum()))
