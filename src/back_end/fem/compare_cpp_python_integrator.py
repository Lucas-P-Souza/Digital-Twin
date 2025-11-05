import sys
from pathlib import Path
# ensure repo root on path
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.back_end.fem.time_integration import integrer_newmark_beta

# import compiled module
import dt_timeint

print('dt_timeint symbols:', [n for n in dir(dt_timeint) if not n.startswith('_')])

# build test matrices
n = 6
m_val = 0.01
M = np.eye(n) * m_val
# tridiagonal stiffness
K = np.zeros((n, n), dtype=float)
for i in range(n):
    if i > 0:
        K[i, i-1] = -1.0
    if i < n-1:
        K[i, i+1] = -1.0
    K[i, i] += 2.0
# small damping
C = np.zeros((n,n), dtype=float)

# time params
dt = 1e-4
T = 1e-3
n_steps = int(np.floor(T / dt)) + 1
print('n_steps=', n_steps)

# force: a pulse at node 2 at t=0 for first two steps
Fmat = np.zeros((n, n_steps), dtype=float)
Fmat[2, 0] = 1.0
if n_steps > 1:
    Fmat[2, 1] = 0.5

U0 = np.zeros(n, dtype=float)
V0 = np.zeros(n, dtype=float)

# run python integrator
t_py, U_py, V_py, A_py = integrer_newmark_beta(M, C, K, Fmat, dt, dt*(n_steps-1), U0, V0)
print('python shapes:', t_py.shape, U_py.shape)

# run c++ integrator
# choose integrer_newmark_beta_with_forces if available
if hasattr(dt_timeint, 'integrer_newmark_beta_with_forces'):
    t_cpp, U_cpp, V_cpp, A_cpp = dt_timeint.integrer_newmark_beta_with_forces(M, C, K, Fmat, float(dt))
else:
    raise SystemExit('C++ integrator missing')

print('cpp shapes:', np.array(t_cpp).shape, np.array(U_cpp).shape)

# compare shapes
assert U_py.shape == U_cpp.shape

# compute max abs diff
max_U = np.max(np.abs(U_py - U_cpp))
max_V = np.max(np.abs(V_py - V_cpp))
max_A = np.max(np.abs(A_py - A_cpp))
print(f'max abs diff U: {max_U:.3e}, V: {max_V:.3e}, A: {max_A:.3e}')

# tolerance
atol = 1e-9
if max_U <= atol and max_V <= atol and max_A <= atol:
    print('NUMERICALLY EQUIVALENT within atol=', atol)
    sys.exit(0)
else:
    print('DIFFERENCES exceed tolerance')
    sys.exit(1)
