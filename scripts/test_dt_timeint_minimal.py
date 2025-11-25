import sys
import numpy as np
import faulthandler
from pathlib import Path

# Ensure the repository root (parent of this scripts/ folder) is on sys.path
repo_root = str(Path(__file__).resolve().parents[1])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
faulthandler.enable()
print('Python:', sys.executable, sys.version)
print('numpy:', np.__version__)

try:
    import dt_timeint
    print('Imported dt_timeint:', dt_timeint)
    print('dir(dt_timeint):', [s for s in dir(dt_timeint) if not s.startswith('_')])
except Exception as e:
    print('Import dt_timeint failed:', e)
    sys.exit(2)

# Prepare tiny test system
n = 2
M = np.eye(n, dtype=np.float64)
K = np.eye(n, dtype=np.float64) * 4.0
C = np.zeros((n, n), dtype=np.float64)
Fmat = np.zeros((n, 10), dtype=np.float64)
dt = 1e-3

print('M.dtype, contiguous:', M.dtype, M.flags['C_CONTIGUOUS'])
print('K.dtype, contiguous:', K.dtype, K.flags['C_CONTIGUOUS'])
print('C.dtype, contiguous:', C.dtype, C.flags['C_CONTIGUOUS'])
print('Fmat.shape, dtype, contiguous:', Fmat.shape, Fmat.dtype, Fmat.flags['C_CONTIGUOUS'])

# Check presence of functions
for fname in ('integrer_newmark_beta_with_forces', 'integrer_newmark_beta_with_forces_ic', 'calculer_energies_dans_le_temps'):
    print(fname, 'available?', hasattr(dt_timeint, fname))

# Try calling integrer_newmark_beta_with_forces
try:
    print('\nCalling integrer_newmark_beta_with_forces...')
    res = dt_timeint.integrer_newmark_beta_with_forces(M, C, K, Fmat, float(dt))
    print('Call returned. Type:', type(res))
    try:
        tvec, U, V, A = res
        print('Returned shapes:', getattr(tvec, 'shape', None), getattr(U, 'shape', None), getattr(V, 'shape', None), getattr(A, 'shape', None))
    except Exception as ee:
        print('Could not unpack result:', ee)
except Exception as e:
    print('Call failed with exception:', type(e), e)

# Try calling IC variant
try:
    U0 = np.zeros(n, dtype=np.float64)
    V0 = np.zeros(n, dtype=np.float64)
    print('\nCalling integrer_newmark_beta_with_forces_ic...')
    res2 = dt_timeint.integrer_newmark_beta_with_forces_ic(M, C, K, Fmat, float(dt), U0, V0)
    print('IC call returned. Type:', type(res2))
    try:
        tout, U2, V2, A2 = res2
        print('Returned (IC) shapes:', getattr(tout, 'shape', None), getattr(U2, 'shape', None), getattr(V2, 'shape', None), getattr(A2, 'shape', None))
    except Exception as ee:
        print('Could not unpack IC result:', ee)
except Exception as e:
    print('IC call failed with exception:', type(e), e)

print('\nSmall system test completed (script end).')
