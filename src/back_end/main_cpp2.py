from __future__ import annotations
from pathlib import Path
import numpy as np
import time

# Similar import strategy as main_cpp: try package import, fallback to sys.path insert
try:
    from src.back_end import config as _cfg
    from src.back_end.utils.validators import valider_mck
    from src.back_end.io import enregistrer_deplacement_csv
    from src.back_end.audio.generate_audio_from_positions import generate_multiple_positions_audio
    from src.back_end.fem.modal import (
        detecter_ddl_contraints_mk,
        calculer_frequences_et_modes,
    )
    from src.back_end.fem.formulation import (
        build_global_mkc_from_config,
        build_node_positions_from_config,
        amortissement_rayleigh,
    )
except ModuleNotFoundError:
    import sys as _sys
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    from src.back_end import config as _cfg
    from src.back_end.utils.validators import valider_mck
    from src.back_end.io import enregistrer_deplacement_csv
    from src.back_end.audio.generate_audio_from_positions import generate_multiple_positions_audio
    from src.back_end.fem.modal import (
        detecter_ddl_contraints_mk,
        calculer_frequences_et_modes,
    )
    from src.back_end.fem.formulation import (
        build_global_mkc_from_config,
        build_node_positions_from_config,
        amortissement_rayleigh,
    )


# A small, Python-friendly representation of the songs from exemplo.txt
SONGS = [
    {
        "name": "Happy Birthday",
        "bpm": 80,
        "subdivision": 2,
        "frets_sequence": [0, 0, 2, 0, 5, 4, 100,100, 0, 0, 2, 0, 7, 5, 100,100,0,0,12,9,5,4,2,100,100,10,10,9,5,7,5,100,100],
    },
    {
        "name": "Smoke on the Water",
        "bpm": 100,
        "subdivision": 2,
        "frets_sequence": [0,100, 3,100, 5,100,100, 0,100, 3,100, 6, 5,100,100,0,100, 3,100, 5,100,100, 3,100,0,100,100],
    },
    {
        "name": "Come As You Are",
        "bpm": 110,
        "subdivision": 2,
        "frets_sequence": [0, 0, 1, 2,100, 5, 2, 5, 2, 2, 1, 0, 7, 0, 0, 100,7,0,1,2,5,2,5,2,2,1,0,7,0,0,100],
    },
]


def _trap_envelope(t_arr: np.ndarray, t0_local: float, t_rise: float, t_hold: float, t_decay: float, F_max: float) -> np.ndarray:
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


def song_to_schedule(song: dict, x_coords: np.ndarray, L: float, node_count: int, pluck_node_idx: int, max_fret: int = 24):
    """Convert a song frets_sequence into press_events and pluck times.

    - codes: 0 = pluck open string, >0 = fret press, 100 = hold, 101 = pause
    Returns: press_events (list), pluck_times (list of times)
    """
    bpm = float(song.get("bpm", 80.0))
    subdivision = int(song.get("subdivision", 2))
    dur = 60.0 / bpm / float(subdivision)

    press_events = []
    pluck_times = []

    t = 0.0
    for code in song["frets_sequence"]:
        if code == 101:
            # pause: advance time only
            t += dur
            continue
        if code == 100:
            # hold: keep previous press (we just extend time)
            t += dur
            continue

        if code == 0:
            # open string pluck: schedule pluck at t
            pluck_times.append(t)
            t += dur
            continue

        # Real fret: schedule press for this fret and optionally pluck
        fret = int(code)
        # map fret to a position along the string (approximate)
        frac = float(fret) / float(max_fret)
        x_fret = frac * L
        node_idx = int(np.argmin(np.abs(x_coords - x_fret))) if node_count > 0 else 0
        press_events.append({
            "node": int(node_idx),
            "t_on": float(t),
            "t_off": float(t + dur),
            "ks": float(5e4),
            "cs": float(0.0),
            "t_montee": float(0.25 * dur),
            "t_plateau": float(max(0.0, dur - 2.0 * 0.25 * dur)),
            "n_sous_segments": 8,
        })
        # we also pluck (simulate picking) at the same time
        pluck_times.append(t)
        t += dur

    # total duration estimated
    T_total = t + 0.5
    return press_events, pluck_times, T_total


def main_cpp2(song_index: int = 0) -> None:
    """Main that builds system matrices and runs a simulation driven by a song.

    The code attempts to use the C++ integrator `dt_timeint` when available (like `main_cpp`).
    """
    print("Running main_cpp2() — song-driven simulation")
    t0_main = time.perf_counter()

    # Build M, K, C (same as main_cpp)
    res = build_global_mkc_from_config(apply_fixed_bc=True, return_meta=True)
    if not (isinstance(res, tuple) and len(res) >= 3):
        raise RuntimeError("Unexpected return from build_global_mkc_from_config")
    if len(res) == 4:
        M, K, C, meta = res
    else:
        M, K, C = res[:3]
        meta = {}

    valider_mck(M, C, K, verbose=True)

    delta_t = float(getattr(_cfg, "DT", 1e-4))
    n = M.shape[0]
    L_eff = float(getattr(_cfg, "L", 1.0))

    # Node positions
    x_coords = build_node_positions_from_config(n)

    # pick pluck node (configurable pluck position)
    try:
        x_p_rel = float(getattr(_cfg, "PLUCK_POS", 0.25))
    except Exception:
        x_p_rel = 0.25
    x_force = float(x_p_rel * L_eff)
    i_force = int(np.argmin(np.abs(x_coords - x_force)))

    # Determine Rayleigh parameters
    try:
        alpha = float(meta.get('alpha')) if isinstance(meta, dict) and ('alpha' in meta) else None
        beta = float(meta.get('beta')) if isinstance(meta, dict) and ('beta' in meta) else None
    except Exception:
        alpha, beta = None, None
    if alpha is None or beta is None:
        modes_ref = getattr(_cfg, "DAMPING_MODES_REF", 6)
        zetas_ref = getattr(_cfg, "DAMPING_ZETAS_REF", 0.01)
        alpha, beta, _, _ = amortissement_rayleigh(M, K, modes_ref, zetas_ref)

    C_fixed = alpha * M + beta * K

    # Pick the song
    song = SONGS[song_index]
    press_events, pluck_times, T_total = song_to_schedule(song, x_coords, L_eff, n, i_force)

    # Force parameters (reused from main_cpp)
    F_max = float(getattr(_cfg, "EXCITATION_F_MAX", 1.0))
    t_rise = float(getattr(_cfg, "EXCITATION_T_RISE", 0.01))
    t_hold = float(getattr(_cfg, "EXCITATION_T_HOLD", 0.03))
    t_decay = float(getattr(_cfg, "EXCITATION_T_DECAY", 0.005))

    # Build global Fmat from pluck_times
    n_steps = int(np.floor(T_total / float(delta_t))) + 1
    t_vec = np.linspace(0.0, float(delta_t) * (n_steps - 1), n_steps)
    Fmat = np.zeros((n, n_steps), dtype=float)

    # Add trap envelopes for each pluck at i_force
    for tp in pluck_times:
        amp = _trap_envelope(t_vec, tp, t_rise, t_hold, t_decay, F_max)
        if 0 <= i_force < n:
            Fmat[i_force, :] += amp

    # Try import dt_timeint (like main_cpp)
    try:
        import dt_timeint
    except Exception as exc:
        # try adding common build path (development)
        try:
            import sys as _sys
            from pathlib import Path as _Path
            this_file = _Path(__file__).resolve()
            repo_root = this_file.parents[2]
            candidate = repo_root / 'src' / 'back_end' / 'fem' / 'c++' / 'build' / 'Release'
            if candidate.exists():
                _sys.path.insert(0, str(candidate))
                import importlib as _importlib
                dt_timeint = _importlib.import_module('dt_timeint')
        except Exception:
            pass
        if 'dt_timeint' not in locals():
            print('[WARN] dt_timeint not available; main_cpp2 requires dt_timeint for fast integration.')
            raise

    # If press_events exist, do per-segment integration like main_cpp
    if press_events:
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

        # Build cut times
        cut_times = [0.0, float(T_total)]
        for ev in press_events:
            cut_times.extend([ev["t_on"], ev["t_off"]])
            dur = max(0.0, ev["t_off"] - ev["t_on"]) if ev is not None else 0.0
            t_mon = float(ev.get("t_montee", 0.25 * dur))
            t_plate = float(ev.get("t_plateau", max(0.0, dur - 2.0 * t_mon)))
            t_rise_end = ev["t_on"] + t_mon
            t_fall_start = ev["t_off"] - t_mon
            nseg = max(1, int(ev.get("n_sous_segments", 8)))
            cut_times.extend(list(np.linspace(ev["t_on"], t_rise_end, nseg + 1)))
            cut_times.extend(list(np.linspace(t_fall_start, ev["t_off"], nseg + 1)))

        cut_sorted = sorted(set(float(x) for x in cut_times if 0.0 <= float(x) <= float(T_total)))

        U_prev = np.zeros(n, dtype=float)
        V_prev = np.zeros(n, dtype=float)
        t_lists = []
        U_lists = []
        V_lists = []
        A_lists = []
        t_acc = 0.0
        k_acc = 0
        first_seg = True
        for i in range(len(cut_sorted) - 1):
            t0s, t1s = cut_sorted[i], cut_sorted[i + 1]
            if t1s <= t0s:
                continue
            K_seg = K.copy()
            C_local = np.zeros_like(M)
            t_mid = t0s + 0.5 * (t1s - t0s)
            for ev in press_events:
                if ev["t_on"] <= t0s < ev["t_off"]:
                    ks_eff = _profil_polynomial_symetrique(t_mid, ev["t_on"], ev["t_montee"], ev["t_plateau"], ev["ks"])
                    K_seg[ev["node"], ev["node"]] += float(ks_eff)
                    if ev.get("cs", 0.0) and ev.get("cs", 0.0) > 0.0:
                        C_local[ev["node"], ev["node"]] += float(ev.get("cs", 0.0))

            use_local = bool(getattr(_cfg, "USE_LOCAL_DAMPING", True))
            if not use_local:
                C_local[:, :] = 0.0
            C_seg = C_fixed + C_local

            n_steps_seg = int(np.floor((t1s - t0s) / float(delta_t))) + 1
            t_loc = np.linspace(0.0, float(delta_t) * (n_steps_seg - 1), n_steps_seg)
            start = int(k_acc)
            end = start + n_steps_seg
            Fmat_seg = np.zeros((n, n_steps_seg), dtype=float)
            if Fmat.ndim == 2 and Fmat.shape[1] >= end:
                Fmat_seg[:, :] = Fmat[:, start:end]
            else:
                for kk in range(n_steps_seg):
                    idxk = start + kk
                    if 0 <= idxk < Fmat.shape[1]:
                        Fmat_seg[:, kk] = Fmat[:, idxk]
                    else:
                        Fmat_seg[:, kk] = np.zeros(n, dtype=float)

            try:
                t_loc_out, U_loc, V_loc, A_loc = dt_timeint.integrer_newmark_beta_with_forces_ic(
                    M, C_seg, K_seg, Fmat_seg, float(delta_t), np.asarray(U_prev, dtype=float), np.asarray(V_prev, dtype=float)
                )
            except Exception as e:
                raise RuntimeError("C++ per-segment integrator failed: " + str(e)) from e

            if first_seg:
                t_lists.append(np.asarray(t_loc_out, dtype=float) + t_acc)
                U_lists.append(U_loc)
                V_lists.append(V_loc)
                A_lists.append(A_loc)
                first_seg = False
            else:
                t_local_arr = np.asarray(t_loc_out, dtype=float)
                t_lists.append(t_local_arr[1:] + t_acc)
                U_lists.append(U_loc[:, 1:])
                V_lists.append(V_loc[:, 1:])
                A_lists.append(A_loc[:, 1:])

            U_prev = U_loc[:, -1]
            V_prev = V_loc[:, -1]
            t_acc += float(t_loc_out[-1])
            k_acc += (U_loc.shape[1] - 1)

        t_vec_out = np.concatenate(t_lists, axis=0)
        U_hist = np.concatenate(U_lists, axis=1)
        V_hist = np.concatenate(V_lists, axis=1)
        A_hist = np.concatenate(A_lists, axis=1)
    else:
        t_vec_out, U_hist, V_hist, A_hist = dt_timeint.integrer_newmark_beta_with_forces(M, C, K, Fmat, float(delta_t))

    # save CSV and optionally generate audio
    try:
        data_dir = Path(getattr(_cfg, 'RESULTS_DATA_DIR', 'results/data'))
        data_dir.mkdir(parents=True, exist_ok=True)
        csv_path = data_dir / 'song_string_positions.csv'
        enregistrer_deplacement_csv(t_vec_out, U_hist, str(csv_path))
        try:
            generate_multiple_positions_audio(str(csv_path))
        except Exception as e:
            print('[WARN] Unable to generate audio:', e)
    except Exception as e:
        print('[WARN] saving results failed:', e)

    try:
        elapsed = time.perf_counter() - t0_main
        print(f"[TIMING] main_cpp2 duration: {elapsed:.6f} s")
    except Exception:
        pass


if __name__ == '__main__':
    # run first song by default
    main_cpp2(song_index=0)
