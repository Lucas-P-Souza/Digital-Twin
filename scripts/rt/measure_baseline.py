"""
Baseline measurement harness for RT migration.

What it does:
- Assembles M, K, C from configuration (uses existing build_global_mkc_from_config)
- Builds a short Fmat and runs a small integration scenario
- Measures time per integrator call for both the Python integrator and the C++ binding (if available)
- Reports median and p99 timings and overhead Python -> C++ call

Usage:
  python scripts/rt/measure_baseline.py

This script is conservative: it falls back to the Python integrator if the C++ extension `dt_timeint` is not available.
"""

from __future__ import annotations
import time
import statistics
import json
from pathlib import Path
import numpy as np

# Local imports (try package import then fallback to relative)
try:
    from src.back_end.fem.formulation import build_global_mkc_from_config
    from src.back_end.fem.time_integration import integrer_newmark_beta
except Exception:
    from back_end.fem.formulation import build_global_mkc_from_config  # type: ignore
    from back_end.fem.time_integration import integrer_newmark_beta  # type: ignore

OUT_DIR = Path("scripts/rt/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Configurable parameters
N_REPEATS = 20
T_TOTAL = 0.1  # short scenario (s)
# Use chosen defaults from Phase A
SAMPLE_RATE = 48000
BLOCK_SIZE = 256
DT = float(BLOCK_SIZE) / float(SAMPLE_RATE)  # one integrator step per audio block (coarse)


def make_force_matrix(n: int, n_steps: int, node_idx: int = None) -> np.ndarray:
    if node_idx is None:
        node_idx = max(1, n // 3)
    Fmat = np.zeros((n, n_steps), dtype=float)
    # simple short pulse in the middle
    mid = n_steps // 4
    amp = 1.0
    width = max(1, n_steps // 20)
    for k in range(n_steps):
        if mid <= k < mid + width:
            Fmat[node_idx, k] = amp
    return Fmat


def measure_python_integrator(M, C, K, Fmat, dt):
    times = []
    n_steps = Fmat.shape[1]
    # run N_REPEATS calls to integrator (short scenario)
    for _ in range(N_REPEATS):
        t0 = time.perf_counter()
        t_vec, U, V, A = integrer_newmark_beta(M, C, K, Fmat, dt=dt, t_max=float(dt * (n_steps - 1)), U0=None, V0=None)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return times


def measure_cpp_integrator_if_available(M, C, K, Fmat, dt):
    try:
        import dt_timeint
    except Exception:
        return None
    if not hasattr(dt_timeint, 'integrer_newmark_beta_with_forces'):
        return None
    times = []
    for _ in range(N_REPEATS):
        t0 = time.perf_counter()
        t_vec, U, V, A = dt_timeint.integrer_newmark_beta_with_forces(M, C, K, Fmat, float(dt))
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return times


def summarize_times(times):
    if not times:
        return None
    arr = np.array(times, dtype=float)
    return {
        'n': int(len(arr)),
        'median_s': float(np.median(arr)),
        'p90_s': float(np.percentile(arr, 90)),
        'p99_s': float(np.percentile(arr, 99)),
        'min_s': float(np.min(arr)),
        'max_s': float(np.max(arr)),
    }


def main():
    print("Baseline measurement: assembling matrices...")
    res = build_global_mkc_from_config(apply_fixed_bc=True, return_meta=True)
    if isinstance(res, tuple) and len(res) >= 3:
        M, K, C, *_ = res
    else:
        raise RuntimeError("build_global_mkc_from_config returned unexpected shape")

    n = M.shape[0]
    n_steps = int(np.floor(T_TOTAL / DT)) + 1
    print(f"Scenario: n={n}, n_steps={n_steps}, dt={DT:.6e} s, total_time~{DT*(n_steps-1):.6f}s")

    Fmat = make_force_matrix(n, n_steps)

    print("Measuring Python integrator... (this may take some seconds)")
    times_py = measure_python_integrator(M, C, K, Fmat, DT)
    stats_py = summarize_times(times_py)
    print("Python integrator stats:")
    print(json.dumps(stats_py, indent=2))

    print("Attempting to measure C++ integrator (dt_timeint)...")
    times_cpp = measure_cpp_integrator_if_available(M, C, K, Fmat, DT)
    stats_cpp = summarize_times(times_cpp) if times_cpp is not None else None
    if stats_cpp is None:
        print("C++ integrator not available or does not expose expected API; skipping C++ measurement.")
    else:
        print("C++ integrator stats:")
        print(json.dumps(stats_cpp, indent=2))

    # measure Python->C++ call overhead if both available
    overhead = None
    if stats_cpp is not None:
        # compute ratio of median times
        overhead = {
            'median_ratio': stats_cpp['median_s'] / max(1e-12, stats_py['median_s']),
            'median_diff_s': stats_py['median_s'] - stats_cpp['median_s']
        }
        print("Overhead (python - cpp median):")
        print(json.dumps(overhead, indent=2))

    # Save results
    out = {
        'sample_rate': SAMPLE_RATE,
        'block_size': BLOCK_SIZE,
        'dt': DT,
        'python_stats': stats_py,
        'cpp_stats': stats_cpp,
        'overhead': overhead,
    }
    out_path = OUT_DIR / 'baseline_measurement.json'
    with open(out_path, 'w', encoding='utf8') as f:
        json.dump(out, f, indent=2)
    print(f"Saved baseline measurement to {out_path}")

if __name__ == '__main__':
    main()
