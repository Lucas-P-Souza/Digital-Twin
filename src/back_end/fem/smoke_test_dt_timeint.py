# smoke_test_dt_timeint.py
# Small smoke test to verify the dt_timeint pybind11 module is importable
# and returns sensible results for a trivial input.

import sys
import numpy as np

try:
    import dt_timeint
except Exception as e:
    print("IMPORT_ERROR", e)
    sys.exit(3)

print("IMPORT_OK")
print("exported_symbols:", [n for n in dir(dt_timeint) if not n.startswith('_')])

M = np.eye(2)
C = np.zeros((2,2))
K = np.zeros((2,2))
Fmat = np.zeros((2,5))

dt = 0.01
U0 = np.zeros(2)
V0 = np.zeros(2)

# Try per-segment IC variant if present, otherwise fallback
if hasattr(dt_timeint, 'integrer_newmark_beta_with_forces_ic'):
    print('using: integrer_newmark_beta_with_forces_ic')
    try:
        res = dt_timeint.integrer_newmark_beta_with_forces_ic(M, C, K, Fmat, dt, U0, V0)
    except Exception as e:
        print('RUNTIME_ERROR', e)
        sys.exit(4)
else:
    print('using: integrer_newmark_beta_with_forces (no IC)')
    try:
        res = dt_timeint.integrer_newmark_beta_with_forces(M, C, K, Fmat, dt)
    except Exception as e:
        print('RUNTIME_ERROR', e)
        sys.exit(4)

print('result_len =', len(res))
for i, arr in enumerate(res):
    a = np.array(arr)
    print(f'[{i}] shape={a.shape} dtype={a.dtype} min={a.min() if a.size else None} max={a.max() if a.size else None}')

# Basic correctness check for this trivial example: displacements/vel/acc should be zero
ok = True
for arr in res[:3]:
    if not np.allclose(np.array(arr), 0):
        ok = False
        break

print('SMOKE_OK' if ok else 'SMOKE_FAIL')
sys.exit(0 if ok else 5)
