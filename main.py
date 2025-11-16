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
import os
import queue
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

    # --- Integration with front-end controller ---
    # Use the SimulationController bridge so GUI can trigger plucks and presses
    try:
        from src.back_end.sim_ctrl import SimulationController  # type: ignore
    except Exception:
        # fallback to local import if package path differs
        from back_end.sim_ctrl import SimulationController  # type: ignore

    sim_ctrl = SimulationController()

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

    # Helper: map cursor percent (0..100) to nearest node index
    def get_node_from_percent(percent: float) -> int:
        try:
            p = float(percent)
        except Exception:
            return int(i_force)
        # if fraction (0..1) convert to percent
        if 0.0 <= p <= 1.0:
            p = p * 100.0
        p = max(0.0, min(100.0, p))
        x = (p / 100.0) * float(L_eff)
        try:
            idx = int(np.argmin(np.abs(x_coords - x)))
        except Exception:
            idx = int(i_force)
        idx = max(0, min(n - 1, idx))
        return idx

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
    # transient metadata from GUI triggers (consumed by worker)
    last_press_nodes = None
    last_press_release_wall_ts = None
    last_press_nodes_wall_ts = None


    print(f"dt={dt:.8e}s | n={n} DOFs | chunk_n={chunk_n} steps (~{chunk_seconds}s)")

    # Simulation worker: runs in a background thread, polls sim_ctrl for inputs
    import threading
    import signal

    # --- CSV writer background thread (non-blocking for simulation) ---
    from src.back_end.io.exports import append_deplacement_csv_block

    pos_queue: "queue.Queue" = queue.Queue(maxsize=128)

    # --- Instrumentation / telemetry ---
    # collect processing times (seconds), sleep times applied (seconds), and dropped blocks
    inst_process_times = []  # list of recent process_time samples
    inst_sleep_times = []    # list of recent sleep_time samples
    inst_dropped_blocks_total = 0
    inst_dropped_blocks_since_report = 0
    inst_log_interval = 100  # report every N chunks
    inst_chunks_processed = 0
    def csv_writer_worker(savepath: str, q: "queue.Queue"):
        """Background thread that consumes (t_abs, U_block) tuples and appends them to CSV.

        The worker exits when it receives a None sentinel.
        """
        try:
            while True:
                try:
                    item = q.get(timeout=0.5)
                except Exception:
                    # timeout: check again for graceful shutdown
                    continue
                if item is None:
                    break
                try:
                    t_block, U_block = item
                    # ensure numpy arrays
                    t_block = np.asarray(t_block, dtype=float)
                    U_block = np.asarray(U_block, dtype=float)
                    append_deplacement_csv_block(t_block, U_block, savepath)
                except Exception as e:
                    # swallow to avoid crashing writer thread; print for debugging
                    print("CSV writer error:", e)
                finally:
                    try:
                        q.task_done()
                    except Exception:
                        pass
        except Exception as e:
            print("CSV writer fatal error:", e)

    def simulation_worker():
        nonlocal running, t_acc, iter_count, loop_iter, U_prev, V_prev, A_prev, last_press_nodes, last_press_release_wall_ts, last_press_nodes_wall_ts, inst_process_times, inst_sleep_times, inst_dropped_blocks_total, inst_dropped_blocks_since_report, inst_log_interval, inst_chunks_processed
        prev_press = False
        # main loop (similar logic as before) but sources flags from sim_ctrl
        try:
            while running:
                # Prepare a fresh force chunk for this iteration
                F_chunk[:, :] = 0.0

                # absolute time vector for this chunk (simulation time)
                t_vec_chunk = np.linspace(0.0, float(dt) * (chunk_n - 1), chunk_n)
                t_vec_abs = t_acc + t_vec_chunk

                # mark wall-clock start for this chunk (used to map GUI timestamps to chunk indices)
                chunk_wall_start = time.perf_counter()

                # handle pluck/press metadata requests from GUI (scheduled as immediate)
                pop_time = time.perf_counter()
                plucks = sim_ctrl.pop_plucks()
                if plucks:
                    for req in plucks:
                        try:
                            # collect press metadata if provided so it's available at rising edge
                            if 'press_nodes' in req:
                                last_press_nodes = list(req.get('press_nodes') or [])
                                last_press_nodes_wall_ts = float(req.get('wall_ts')) if ('wall_ts' in req and req.get('wall_ts') is not None) else pop_time
                            elif 'press_cursor_pos_percent' in req:
                                try:
                                    last_press_nodes = [get_node_from_percent(req.get('press_cursor_pos_percent'))]
                                    last_press_nodes_wall_ts = float(req.get('wall_ts')) if ('wall_ts' in req and req.get('wall_ts') is not None) else pop_time
                                except Exception:
                                    last_press_nodes = None
                                    last_press_nodes_wall_ts = None
                            # collect release wall_ts if provided
                            if 'press_release_wall_ts' in req:
                                last_press_release_wall_ts = float(req.get('press_release_wall_ts'))

                            # determine node for pluck
                            node_idx = None
                            if 'pluck_node' in req and req.get('pluck_node') is not None:
                                try:
                                    node_idx = int(req.get('pluck_node'))
                                except Exception:
                                    node_idx = None
                            elif 'pluck_cursor_pos_percent' in req:
                                node_idx = get_node_from_percent(req.get('pluck_cursor_pos_percent'))
                            else:
                                node_idx = int(i_force)

                            # timestamp mapping: prefer provided wall_ts, else use pop_time
                            wall_ts = float(req.get('wall_ts')) if ('wall_ts' in req and req.get('wall_ts') is not None) else pop_time
                            # compute index inside chunk
                            rel = (wall_ts - chunk_wall_start) / float(dt)
                            idx = int(round(rel)) if not np.isnan(rel) else 0
                            if idx < 0:
                                idx = 0
                            if idx >= chunk_n:
                                idx = chunk_n - 1
                            t0_pluck_sim = t_acc + float(idx) * float(dt)
                            amp = trap_envelope(t_vec_abs, t0_pluck_sim)
                            try:
                                F_chunk[node_idx, :] += amp
                            except Exception:
                                pass
                        except Exception:
                            # skip malformed requests but continue processing others
                            continue

                # read press state
                press_flag_now = bool(sim_ctrl.get_press_state())

                # rising edge -> start press events (use last_press_nodes if provided by GUI)
                if (not prev_press) and press_flag_now:
                    press_start = float(t_acc)
                    active_press_events.clear()
                    nodes_to_use = None
                    ts_for_nodes = None
                    if last_press_nodes is not None:
                        nodes_to_use = list(last_press_nodes)
                        ts_for_nodes = last_press_nodes_wall_ts
                    else:
                        # fallback to template press_events
                        nodes_to_use = [int(ev["node"]) for ev in press_events]
                        ts_for_nodes = None

                    # compute t_on for nodes: if we have a wall_ts for the press request map to an index inside this chunk
                    for node_idx in nodes_to_use:
                        t_on = press_start
                        if ts_for_nodes is not None:
                            try:
                                rel_idx = int(round((float(ts_for_nodes) - chunk_wall_start) / float(dt)))
                                rel_idx = max(0, min(chunk_n - 1, rel_idx))
                                t_on = t_acc + float(rel_idx) * float(dt)
                            except Exception:
                                t_on = press_start
                        ev = {
                            "node": int(node_idx),
                            "t_on": float(t_on),
                            "t_off": 1e12,
                            "t_montee": float(getattr(_cfg, "PRESS_T_MONTEE", 0.01)),
                            "t_plateau": float(getattr(_cfg, "PRESS_T_PLATEAU", 0.0)),
                            "ks": float(5e4),
                            "cs": float(0.0),
                            "n_sous_segments": 20,
                        }
                        active_press_events.append(ev)
                    # clear last_press_nodes after consuming
                    last_press_nodes = None
                    last_press_nodes_wall_ts = None

                # falling edge -> close active events at current sim time (use release wall_ts if available)
                finalize_press = False
                if prev_press and (not press_flag_now) and active_press_events:
                    # default release sim time
                    press_end = float(t_acc)
                    if last_press_release_wall_ts is not None:
                        try:
                            rel_idx = int(round((float(last_press_release_wall_ts) - chunk_wall_start) / float(dt)))
                            rel_idx = max(0, min(chunk_n - 1, rel_idx))
                            press_end = t_acc + float(rel_idx) * float(dt)
                        except Exception:
                            press_end = float(t_acc)
                    for ev in active_press_events:
                        ev["t_off"] = min(ev.get("t_off", 1e12), press_end)
                    finalize_press = True
                    # consumed the release timestamp
                    last_press_release_wall_ts = None

                # decide whether to do segmented integration
                do_segmented = (press_flag_now and active_press_events) or finalize_press

                if do_segmented:
                    ta = float(t_acc)
                    tb = float(t_acc + float(dt) * (chunk_n - 1))
                    cut_sorted = build_cut_times_for_interval(active_press_events, ta, tb)

                    U_pieces = []
                    V_pieces = []
                    A_pieces = []
                    t_pieces = []
                    first_seg = True

                    seg_time_offset = 0.0
                    for i_seg in range(len(cut_sorted) - 1):
                        t0s = cut_sorted[i_seg]
                        t1s = cut_sorted[i_seg + 1]
                        if t1s <= t0s:
                            continue
                        T_seg = float(t1s - t0s)
                        K_seg = K.copy()
                        C_local = np.zeros_like(M)
                        t_mid = t0s + 0.5 * T_seg
                        for ev in active_press_events:
                            if ev["t_on"] <= t0s < ev["t_off"]:
                                dur = max(0.0, ev["t_off"] - ev["t_on"]) if ev is not None else 0.0
                                t_mon = float(ev.get("t_montee", 0.25 * dur))
                                t_plate = float(ev.get("t_plateau", max(0.0, dur - 2.0 * t_mon)))
                                ks_eff = _profil_polynomial_symetrique(t_mid, ev["t_on"], t_mon, t_plate, ev.get("ks", 5e4))
                                try:
                                    K_seg[ev["node"], ev["node"]] += float(ks_eff)
                                except Exception:
                                    pass
                                if ev.get("cs", 0.0) and ev.get("cs", 0.0) > 0.0:
                                    C_local[ev["node"], ev["node"]] += float(ev.get("cs", 0.0))

                        try:
                            use_local = bool(getattr(_cfg, "USE_LOCAL_DAMPING", True))
                        except Exception:
                            use_local = True
                        if not use_local:
                            C_local[:, :] = 0.0
                        C_seg = C_fixed + C_local

                        start_idx = int(round((t0s - ta) / float(dt)))
                        n_steps_seg = int(np.floor(T_seg / float(dt))) + 1
                        if start_idx < 0:
                            start_idx = 0
                        end_idx = start_idx + n_steps_seg
                        if end_idx > chunk_n:
                            n_steps_seg = max(1, chunk_n - start_idx)
                            end_idx = start_idx + n_steps_seg
                        Fmat_seg = np.zeros((n, n_steps_seg), dtype=float)
                        if F_chunk.ndim == 2 and F_chunk.shape[1] >= end_idx:
                            Fmat_seg[:, :] = F_chunk[:, start_idx:end_idx]
                        else:
                            available = max(0, min(chunk_n - start_idx, n_steps_seg))
                            if available > 0:
                                Fmat_seg[:, :available] = F_chunk[:, start_idx:start_idx + available]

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

                        # enqueue this segment's outputs (time absolute = t_acc + seg_time_offset + t_loc_out)
                        try:
                            t_loc_arr = np.asarray(t_loc_out, dtype=float)
                            t_abs_block = t_acc + float(seg_time_offset) + t_loc_arr
                            # copy U_loc to avoid mutation
                            try:
                                pos_queue.put_nowait((t_abs_block, U_loc.copy()))
                            except queue.Full:
                                # queue full: count dropped block and continue (don't block sim)
                                inst_dropped_blocks_total += 1
                                inst_dropped_blocks_since_report += 1
                            except Exception as _e:
                                # unexpected enqueue error: log and continue
                                print("pos_queue enqueue error (segment):", _e)
                        except Exception:
                            pass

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

                        U_prev = np.asarray(U_loc[:, -1], dtype=float)
                        V_prev = np.asarray(V_loc[:, -1], dtype=float)
                        A_prev = np.asarray(A_loc[:, -1], dtype=float)
                        # advance local time offset by the segment duration
                        try:
                            seg_time_offset += float(np.asarray(t_loc_out, dtype=float)[-1])
                        except Exception:
                            pass

                    if t_pieces:
                        t_loc_cat = np.concatenate(t_pieces, axis=0)
                        U_loc_cat = np.concatenate(U_pieces, axis=1)
                        V_loc_cat = np.concatenate(V_pieces, axis=1)
                        A_loc_cat = np.concatenate(A_pieces, axis=1)
                    else:
                        t_loc_cat = np.array([0.0])
                        U_loc_cat = np.zeros((n, 1), dtype=float)
                        V_loc_cat = np.zeros((n, 1), dtype=float)
                        A_loc_cat = np.zeros((n, 1), dtype=float)

                    t_acc += float(t_loc_cat[-1])
                    iter_count += int(U_loc_cat.shape[1] - 1)
                    loop_iter += 1
                    center_val = float(U_prev[center])
                    center_buffer.append(center_val)
                    print(f"t={t_acc:.5f}s | steps_total={iter_count} | center u={center_val:.6e}")

                    if finalize_press:
                        active_press_events.clear()

                else:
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

                    # enqueue whole-chunk block (absolute times = t_acc + t_loc_out)
                    try:
                        t_loc_arr = np.asarray(t_loc_out, dtype=float)
                        t_abs_block = t_acc + t_loc_arr
                        try:
                            pos_queue.put_nowait((t_abs_block, U_loc.copy()))
                        except queue.Full:
                            inst_dropped_blocks_total += 1
                            inst_dropped_blocks_since_report += 1
                        except Exception as _e:
                            print("pos_queue enqueue error (chunk):", _e)
                    except Exception:
                        pass

                    U_prev = np.asarray(U_loc[:, -1], dtype=float)
                    V_prev = np.asarray(V_loc[:, -1], dtype=float)
                    A_prev = np.asarray(A_loc[:, -1], dtype=float)

                    t_acc += float(t_loc_out[-1])
                    iter_count += int(U_loc.shape[1] - 1)
                    loop_iter += 1

                    center_val = float(U_prev[center])
                    center_buffer.append(center_val)
                    print(f"t={t_acc:.5f}s | steps_total={iter_count} | center u={center_val:.6e}")

                if loop_iter % 1000 == 0:
                    last5 = list(center_buffer)[-5:]
                    print(f"[buffer] last 5 center values (most recent last): {last5}")

                prev_press = press_flag_now
                # --- Instrumentation: pacing and logging ---
                try:
                    inst_chunks_processed += 1
                    loop_end = time.perf_counter()
                    # chunk_wall_start defined at start of iteration
                    process_time = float(loop_end - chunk_wall_start)
                    sleep_time = max(0.0, float(chunk_seconds) - process_time)
                    inst_process_times.append(process_time)
                    inst_sleep_times.append(sleep_time)
                    # apply pacing to try to match sim time to wall-clock
                    if sleep_time > 0.0:
                        try:
                            time.sleep(sleep_time)
                        except Exception:
                            pass

                    # periodic reporting: mean + percentiles
                    if (inst_chunks_processed % inst_log_interval) == 0:
                        try:
                            import numpy as _np
                            proc_arr = _np.asarray(inst_process_times, dtype=float)
                            sleep_arr = _np.asarray(inst_sleep_times, dtype=float)
                            mean_proc = float(proc_arr.mean()) if proc_arr.size > 0 else 0.0
                            p50 = float(_np.percentile(proc_arr, 50)) if proc_arr.size > 0 else 0.0
                            p90 = float(_np.percentile(proc_arr, 90)) if proc_arr.size > 0 else 0.0
                            p99 = float(_np.percentile(proc_arr, 99)) if proc_arr.size > 0 else 0.0
                            mean_sleep = float(sleep_arr.mean()) if sleep_arr.size > 0 else 0.0
                            print(f"[instr] chunks={inst_chunks_processed} proc_mean={mean_proc:.6f}s p50={p50:.6f}s p90={p90:.6f}s p99={p99:.6f}s sleep_mean={mean_sleep:.6f}s dropped_total={inst_dropped_blocks_total} dropped_recent={inst_dropped_blocks_since_report}")
                        except Exception as _e:
                            print("Instrumentation logging error:", _e)
                        # reset recent counter and trim stored samples to avoid unbounded growth
                        inst_dropped_blocks_since_report = 0
                        if len(inst_process_times) > 10000:
                            inst_process_times[:] = inst_process_times[-5000:]
                            inst_sleep_times[:] = inst_sleep_times[-5000:]
                except Exception as _e:
                    print("Instrumentation error:", _e)
        except Exception as exc:
            print("Simulation worker error:", exc)

    # Start GUI (if available) and the simulation worker thread
    gui_app = None
    try:
        from PyQt5.QtWidgets import QApplication
        from src.front_end.gui import MainWindow
        gui_app = QApplication(sys.argv)
        # load the front-end stylesheet (same path used by src/front_end/main.py)
        try:
            from pathlib import Path
            qss_path = Path(__file__).resolve().parent / "src" / "front_end" / "styles" / "main_style.qss"
            if qss_path.exists():
                with open(qss_path, 'r', encoding='utf-8') as f:
                    gui_app.setStyleSheet(f.read())
        except Exception as _e:
            # non-fatal: keep going without the QSS
            print(f"avertissement : impossible de charger le stylesheet front-end: {_e}")

        main_win = MainWindow(sim_ctrl=sim_ctrl)
        main_win.show()
    except Exception:
        # GUI not available; continue headless
        main_win = None

    # start CSV writer thread
    try:
        from pathlib import Path as _Path
        csv_default = str((_Path(__file__).resolve().parent / 'results' / 'data' / 'positions_stream.csv'))
    except Exception:
        csv_default = 'results/data/positions_stream.csv'
    csv_savepath = getattr(_cfg, 'POSITIONS_CSV_PATH', csv_default)
    writer_thread = threading.Thread(target=csv_writer_worker, args=(csv_savepath, pos_queue), daemon=True)
    writer_thread.start()

    sim_thread = threading.Thread(target=simulation_worker, daemon=True)
    sim_thread.start()

    # allow Ctrl+C to stop the Qt loop
    def _sigint_handler(sig, frame):
        nonlocal running
        running = False
        try:
            if gui_app is not None:
                gui_app.quit()
        except Exception:
            pass

    try:
        signal.signal(signal.SIGINT, _sigint_handler)
    except Exception:
        pass

    if gui_app is not None:
        try:
            gui_app.exec_()
        finally:
            running = False
            sim_thread.join(timeout=1.0)
            # stop CSV writer and wait for it to finish
            try:
                pos_queue.put_nowait(None)
            except Exception:
                try:
                    pos_queue.put(None)
                except Exception:
                    pass
            try:
                writer_thread.join(timeout=2.0)
            except Exception:
                pass
    else:
        # headless: run until KeyboardInterrupt
        try:
            while running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            running = False
        sim_thread.join()
        # stop CSV writer and wait for it to finish
        try:
            pos_queue.put_nowait(None)
        except Exception:
            try:
                pos_queue.put(None)
            except Exception:
                pass
        try:
            writer_thread.join(timeout=2.0)
        except Exception:
            pass

    print("Simulação finalizada.")


if __name__ == "__main__":
    main()
