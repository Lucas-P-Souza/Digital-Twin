"""Stage 1 main for the Digital Twin — mirror the flow from `main_cpp.py`.

This script builds M, C, K from the project configuration and runs a
continuous loop that advances the state using the existing compiled
C++ time-integrator exposed by the `dt_timeint` module. The loop does not
add any excitation or pressure events — it runs the base (unforced)
simulation and prints the central node displacement periodically.

Behavioural contract:
- dt = 1/44100
- Use the same assembly functions as `main_cpp.py` (no custom solver here)
- Advance in chunks (0.1 s) by calling `dt_timeint.integrer_newmark_beta_with_forces_ic`
- Interrupt with Ctrl+C; prints "Simulação finalizada." on exit
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from collections import deque
import numpy as np

# Try to import project helpers in the same way as `main_cpp.py` so this script
# can be executed either as a package or directly from the repository root.
try:
    from src.back_end import config as _cfg
    from src.back_end.utils.validators import valider_mck
    from src.back_end.fem.formulation import (
        build_global_mkc_from_config,
        build_node_positions_from_config,
        amortissement_rayleigh,
    )
    from src.back_end.fem.modal import calculer_frequences_et_modes
except ModuleNotFoundError:
    # Add repository root to path and retry (same fallback as main_cpp)
    ROOT = Path(__file__).resolve().parents[0]
    repo_root = ROOT
    # climb out until we find src/back_end
    for _ in range(4):
        if (repo_root / "src" / "back_end").exists():
            break
        repo_root = repo_root.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.back_end import config as _cfg
    from src.back_end.utils.validators import valider_mck
    from src.back_end.fem.formulation import (
        build_global_mkc_from_config,
        build_node_positions_from_config,
        amortissement_rayleigh,
    )
    from src.back_end.fem.modal import calculer_frequences_et_modes


def main() -> None:
    print("Starting stage-1 continuous FEM loop (C++ integrator path)")

    # Build global matrices using the project's formulation helper
    res = build_global_mkc_from_config(apply_fixed_bc=True, return_meta=True)
    if not (isinstance(res, tuple) and len(res) >= 3):
        raise RuntimeError("Unexpected return from build_global_mkc_from_config")
    if len(res) == 4:
        M, K, C, meta = res
    else:
        M, K, C = res[:3]
        meta = {}

    # Basic validation
    valider_mck(M, C, K, verbose=True)

    # Use requested dt (user requirement overrides config to 1/44100)
    dt = 1.0 / 44100.0

    # number of DOFs / nodes
    n = int(M.shape[0])
    x_coords = build_node_positions_from_config(n)

    # Center node index for printing
    center = n // 2

    # Determine Rayleigh alpha/beta (follow main_cpp logic)
    try:
        alpha = float(meta.get('alpha')) if isinstance(meta, dict) and ('alpha' in meta) else None
        beta = float(meta.get('beta')) if isinstance(meta, dict) and ('beta' in meta) else None
    except Exception:
        alpha, beta = None, None
    if (alpha is None) or (beta is None):
        try:
            modes_ref = getattr(_cfg, "DAMPING_MODES_REF")
            zetas_ref = getattr(_cfg, "DAMPING_ZETAS_REF")
            alpha, beta, _, _ = amortissement_rayleigh(M, K, modes_ref, zetas_ref)
        except Exception:
            # fallback to zeros if unavailable
            alpha, beta = 0.0, 0.0

    try:
        C_fixed = alpha * M + beta * K
    except Exception:
        C_fixed = np.asarray(alpha * M + beta * K)

    # Import the compiled integrator module (dt_timeint) — helpful error message if missing
    try:
        import dt_timeint  # type: ignore
    except Exception as exc:
        # Try the common development build location and re-import
        candidate = repo_root / 'src' / 'back_end' / 'fem' / 'c++' / 'build' / 'Release'
        if candidate.exists():
            sys.path.insert(0, str(candidate))
            import importlib as _importlib
            try:
                dt_timeint = _importlib.import_module('dt_timeint')
            except Exception:
                raise ImportError(
                    "dt_timeint (C++ time integration extension) not found. Build it via src/back_end/fem/c++ and copy the .pyd into the dt_timeint package."
                ) from exc
        else:
            raise ImportError(
                "dt_timeint (C++ time integration extension) not found. Build it via src/back_end/fem/c++ and copy the .pyd into the dt_timeint package."
            ) from exc

    if not hasattr(dt_timeint, "integrer_newmark_beta_with_forces_ic"):
        raise ImportError("dt_timeint does not expose 'integrer_newmark_beta_with_forces_ic' — incompatible build or API change.")

    # Simulation control
    running = True
    chunk_seconds = 0.1  # advance in 0.1s chunks and print center value each chunk
    chunk_n = max(1, int(round(chunk_seconds / dt)))

    # initial conditions (zeros)
    U_prev = np.zeros(n, dtype=float)
    V_prev = np.zeros(n, dtype=float)
    A_prev = np.zeros(n, dtype=float)

    # prepare a zero force chunk (no excitation for stage 1)
    # For stage-3 we'll update this chunk per-iteration depending on flags
    F_chunk = np.zeros((n, chunk_n), dtype=float)

    # --- Stage-3 interaction flags and parameters ---
    excite_flag = False  # when True, apply a pluck; rising edge triggers pluck at that instant
    press_flag = False   # when True, enable press-event handling (ΔK local) while held
    # previous flag states (to detect transitions)
    prev_excite_flag = False
    prev_press_flag = False

    # dynamic press events active while press_flag is True
    active_press_events = []  # list of dicts with node, t_on, t_off (t_off may be large until release)
    finalize_press_now = False

    # Prepare pluck / excitation parameters (same defaults as main_cpp)
    x_p_rel = float(getattr(_cfg, "PLUCK_POS", 0.25))
    L_eff = float(getattr(_cfg, "L", 1.0))
    x_force = float(x_p_rel * L_eff)
    i_force = int(np.argmin(np.abs(x_coords - x_force)))
    F_max = float(getattr(_cfg, "EXCITATION_F_MAX", 1.0))
    t_rise = float(getattr(_cfg, "EXCITATION_T_RISE", 0.01))
    t_hold = float(getattr(_cfg, "EXCITATION_T_HOLD", 0.03))
    t_decay = float(getattr(_cfg, "EXCITATION_T_DECAY", 0.005))

    # Build a demo press_events list mirroring main_cpp (can be replaced by realtime input)
    nos_press = [6, 11, 17, 21, 25, 29, 34, 38, 41, 44, 48, 51]
    press_events = []
    dur_press = 1
    t0_press = 1.0
    ti = 1.0
    tp = 1.0
    for idx, node_press in enumerate(nos_press, start=1):
        # Pre-create event templates (not scheduled) so we have node indices available.
        press_events.append({
            "node": int(node_press),
            "ks": float(5e4),
            "cs": float(0.0),
            "n_sous_segments": 20,
        })

    # Helper: trapezoidal envelope (copied from main_cpp behaviour)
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

    # Helper: cubic symmetric profile used by main_cpp (copied)
    def _profil_polynomial_symetrique(t: float, t_debut: float, t_montee: float, t_plateau: float, k_max: float) -> float:
        t_fin_montee = t_debut + t_montee
        t_fin_plateau = t_fin_montee + t_plateau
        t_fin_descente = t_fin_plateau + t_montee
        if t < t_debut:
            return 0.0
        elif t < t_fin_montee:
            s = (t - t_debut) / max(1e-12, t_montee)
            return k_max * (3.0 * s * s - 2.0 * s * s * s)
        elif t < t_fin_plateau:
            return k_max
        elif t < t_fin_descente:
            s = (t_fin_descente - t) / max(1e-12, t_montee)
            return k_max * (3.0 * s * s - 2.0 * s * s * s)
        else:
            return 0.0

    # Helper: build cut times for press events inside a given time window [ta, tb]
    def build_cut_times_for_interval(events, ta: float, tb: float) -> list:
        cut_times = [ta, tb]
        for ev in events:
            # only consider events that overlap the interval
            if ev["t_off"] <= ta or ev["t_on"] >= tb:
                continue
            # add on/off and subdivisions
            cut_times.extend([max(ta, ev["t_on"]), min(tb, ev["t_off"])])
            dur = max(0.0, ev["t_off"] - ev["t_on"]) if ev is not None else 0.0
            t_mon = float(ev.get("t_montee", 0.25 * dur))
            t_plate = float(ev.get("t_plateau", max(0.0, dur - 2.0 * t_mon)))
            t_rise_end = ev["t_on"] + t_mon
            t_fall_start = ev["t_off"] - t_mon
            nseg = max(1, int(ev.get("n_sous_segments", 20)))
            # add subdivisions clipped to interval
            rise = np.linspace(ev["t_on"], t_rise_end, nseg + 1)
            fall = np.linspace(t_fall_start, ev["t_off"], nseg + 1)
            for x in rise:
                if ta <= x <= tb: cut_times.append(x)
            for x in fall:
                if ta <= x <= tb: cut_times.append(x)
        return sorted(set(cut_times))

    # circular buffer to store recent center-node displacements
    center_buffer = deque(maxlen=1024)

    iter_count = 0
    t_acc = 0.0
    loop_iter = 0  # counts main loop iterations (chunks)

    print(f"dt={dt:.8e}s | n={n} DOFs | chunk_n={chunk_n} steps (~{chunk_seconds}s)")
    try:
        while running:
            # record wall-clock start of this chunk (used to map transitions if needed)
            chunk_wall_start = time.perf_counter()

            # Prepare a fresh force chunk for this iteration (may be modified by interactions)
            F_chunk[:, :] = 0.0

            # absolute time vector for this chunk (simulation time)
            t_vec_chunk = np.linspace(0.0, float(dt) * (chunk_n - 1), chunk_n)
            t_vec_abs = t_acc + t_vec_chunk

            # --- detect flag transitions (rising/falling edges) and schedule immediate events ---
            # Excite rising edge: False -> True
            if (not prev_excite_flag) and excite_flag:
                # schedule pluck at current simulation time (t_acc)
                t0_pluck = float(t_acc)
                # compute envelope relative to absolute times of this chunk
                amp = trap_envelope(t_vec_abs, t0_pluck)
                try:
                    F_chunk[i_force, :] += amp
                except Exception:
                    pass

            # Press rising edge: start press now (create active events with open t_off)
            if (not prev_press_flag) and press_flag:
                press_start = float(t_acc)
                # create active events for all template press_events with t_on=now and t_off open
                active_press_events = []
                for ev_template in press_events:
                    ev = {
                        "node": int(ev_template["node"]),
                        "t_on": press_start,
                        # keep t_off large until release
                        "t_off": 1e12,
                        # set a small rise and no plateau for immediate effect while held
                        "t_montee": float(getattr(_cfg, "PRESS_T_MONTEE", 0.01)),
                        "t_plateau": float(getattr(_cfg, "PRESS_T_PLATEAU", 0.0)),
                        "ks": float(ev_template.get("ks", 5e4)),
                        "cs": float(ev_template.get("cs", 0.0)),
                        "n_sous_segments": int(ev_template.get("n_sous_segments", 20)),
                    }
                    active_press_events.append(ev)

            # Press falling edge: close active events at current sim time
            if prev_press_flag and (not press_flag) and active_press_events:
                press_end = float(t_acc)
                for ev in active_press_events:
                    # set t_off to end time (clip if already smaller)
                    ev["t_off"] = min(ev.get("t_off", 1e12), press_end)
                finalize_press_now = True

            # If press_flag is set (held) or we need to finalize a just-released press,
            # perform segmented integration over the chunk using active_press_events
            if (press_flag and active_press_events) or finalize_press_now:
                # build cut times inside this chunk interval
                ta = float(t_acc)
                tb = float(t_acc + float(dt) * (chunk_n - 1))
                cut_sorted = build_cut_times_for_interval(active_press_events, ta, tb)

                # per-segment integration, accumulate pieces
                U_pieces = []
                V_pieces = []
                A_pieces = []
                t_pieces = []
                first_seg = True

                for i_seg in range(len(cut_sorted) - 1):
                    t0s = cut_sorted[i_seg]
                    t1s = cut_sorted[i_seg + 1]
                    if t1s <= t0s:
                        continue
                    T_seg = float(t1s - t0s)
                    # Build K_seg and local C
                    K_seg = K.copy()
                    C_local = np.zeros_like(M)
                    t_mid = t0s + 0.5 * T_seg
                    for ev in active_press_events:
                        if ev["t_on"] <= t0s < ev["t_off"]:
                            dur = max(0.0, ev["t_off"] - ev["t_on"]) if ev is not None else 0.0
                            t_mon = float(ev.get("t_montee", 0.25 * dur))
                            t_plate = float(ev.get("t_plateau", max(0.0, dur - 2.0 * t_mon)))
                            ks_eff = _profil_polynomial_symetrique(t_mid, ev["t_on"], t_mon, t_plate, ev.get("ks", 5e4))
                            # apply local stiffness and optional damping
                            try:
                                K_seg[ev["node"], ev["node"]] += float(ks_eff)
                            except Exception:
                                pass
                            if ev.get("cs", 0.0) and ev.get("cs", 0.0) > 0.0:
                                C_local[ev["node"], ev["node"]] += float(ev.get("cs", 0.0))

                    # Optionally include local viscous damping 'cs' according to config
                    try:
                        use_local = bool(getattr(_cfg, "USE_LOCAL_DAMPING", True))
                    except Exception:
                        use_local = True
                    if not use_local:
                        C_local[:, :] = 0.0

                    C_seg = C_fixed + C_local

                    # Build Fmat slice corresponding to this segment
                    start_idx = int(round((t0s - ta) / float(dt)))
                    n_steps_seg = int(np.floor(T_seg / float(dt))) + 1
                    if start_idx < 0:
                        start_idx = 0
                    end_idx = start_idx + n_steps_seg
                    if end_idx > chunk_n:
                        # trim to available columns
                        n_steps_seg = max(1, chunk_n - start_idx)
                        end_idx = start_idx + n_steps_seg
                    Fmat_seg = np.zeros((n, n_steps_seg), dtype=float)
                    if F_chunk.ndim == 2 and F_chunk.shape[1] >= end_idx:
                        Fmat_seg[:, :] = F_chunk[:, start_idx:end_idx]
                    else:
                        # fallback: slice available columns and pad with zeros
                        available = max(0, min(chunk_n - start_idx, n_steps_seg))
                        if available > 0:
                            Fmat_seg[:, :available] = F_chunk[:, start_idx:start_idx + available]

                    # Call C++ integrator for this segment with IC
                    try:
                        t_loc_out, U_loc, V_loc, A_loc = dt_timeint.integrer_newmark_beta_with_forces_ic(
                            np.asarray(M, dtype=float),
                            np.asarray(C_seg, dtype=float),
                            np.asarray(K_seg, dtype=float),
                            np.asarray(Fmat_seg, dtype=float),
                            float(dt),
                            np.asarray(U_prev, dtype=float),
                            np.asarray(V_prev, dtype=float),
                        )
                    except Exception as e:
                        raise RuntimeError("C++ per-segment integrator failed: " + str(e)) from e

                    # accumulate pieces (drop first column for continuity except for first segment)
                    if first_seg:
                        t_pieces.append(np.asarray(t_loc_out, dtype=float))
                        U_pieces.append(U_loc)
                        V_pieces.append(V_loc)
                        A_pieces.append(A_loc)
                        first_seg = False
                    else:
                        t_pieces.append(np.asarray(t_loc_out, dtype=float)[1:])
                        U_pieces.append(U_loc[:, 1:])
                        V_pieces.append(V_loc[:, 1:])
                        A_pieces.append(A_loc[:, 1:])

                    # update previous state
                    U_prev = np.asarray(U_loc[:, -1], dtype=float)
                    V_prev = np.asarray(V_loc[:, -1], dtype=float)
                    A_prev = np.asarray(A_loc[:, -1], dtype=float)

                # Concatenate pieces
                if t_pieces:
                    t_loc_cat = np.concatenate(t_pieces, axis=0)
                    U_loc_cat = np.concatenate(U_pieces, axis=1)
                    V_loc_cat = np.concatenate(V_pieces, axis=1)
                    A_loc_cat = np.concatenate(A_pieces, axis=1)
                else:
                    # Nothing integrated (shouldn't happen) — fall back to empty arrays
                    t_loc_cat = np.array([0.0])
                    U_loc_cat = np.zeros((n, 1), dtype=float)
                    V_loc_cat = np.zeros((n, 1), dtype=float)
                    A_loc_cat = np.zeros((n, 1), dtype=float)

                # update bookkeeping from concatenated result
                t_acc += float(t_loc_cat[-1])
                iter_count += int(U_loc_cat.shape[1] - 1)
                loop_iter += 1
                center_val = float(U_prev[center])
                center_buffer.append(center_val)
                print(f"t={t_acc:.5f}s | steps_total={iter_count} | center u={center_val:.6e}")

                # If we were finalizing a press (release in this chunk), clear active events
                if finalize_press_now:
                    active_press_events = []
                    finalize_press_now = False

            else:
                # No press segmentation -> single chunk integration using fixed K/C
                try:
                    t_loc_out, U_loc, V_loc, A_loc = dt_timeint.integrer_newmark_beta_with_forces_ic(
                        np.asarray(M, dtype=float),
                        np.asarray(C_fixed, dtype=float),
                        np.asarray(K, dtype=float),
                        np.asarray(F_chunk, dtype=float),
                        float(dt),
                        np.asarray(U_prev, dtype=float),
                        np.asarray(V_prev, dtype=float),
                    )
                except Exception as e:
                    raise RuntimeError("C++ per-segment integrator failed: " + str(e)) from e

                # advance accumulators and update IC for next chunk
                U_prev = np.asarray(U_loc[:, -1], dtype=float)
                V_prev = np.asarray(V_loc[:, -1], dtype=float)
                A_prev = np.asarray(A_loc[:, -1], dtype=float)

                t_acc += float(t_loc_out[-1])
                iter_count += int(U_loc.shape[1] - 1)
                loop_iter += 1

                # compute center node displacement and store in circular buffer
                center_val = float(U_prev[center])
                center_buffer.append(center_val)

                # print center node displacement (most recent)
                print(f"t={t_acc:.5f}s | steps_total={iter_count} | center u={center_val:.6e}")

            # every 1000 main-loop iterations show last 5 values from the buffer
            if loop_iter % 1000 == 0:
                last5 = list(center_buffer)[-5:]
                print(f"[buffer] last 5 center values (most recent last): {last5}")

            # update previous-flag trackers for edge detection in next iteration
            prev_excite_flag = bool(excite_flag)
            prev_press_flag = bool(press_flag)

    except KeyboardInterrupt:
        print("\nKeyboardInterrupt received — stopping simulation loop.")
        running = False

    print("Simulação finalizada.")


if __name__ == "__main__":
    main()
