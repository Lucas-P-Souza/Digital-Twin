from __future__ import annotations
from pathlib import Path
import numpy as np
import time

# Tentative d'importation normale (exécution via package)
try:
    from src.back_end import config as _cfg  
    from src.back_end.utils.validators import valider_mck  
    from src.back_end.io import enregistrer_deplacement_csv  
    # Do not import PressEvent/simulate_with_press here to avoid importing
    # the Python `time_integration` module (press.py depends on it). main_cpp
    # does not support segmented press events with the C++ integrator.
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
    # Note: do NOT import Python time_integration here — main_cpp must rely on the
    # compiled C++ extension `dt_timeint` for heavy lifting. Any Python helpers
    # that were previously in `time_integration.py` are intentionally not imported.

# Si l'importation échoue (exécution directe), ajuster le sys.path
except ModuleNotFoundError:
    import sys as _sys
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    from src.back_end import config as _cfg
    from src.back_end.utils.validators import valider_mck  
    from src.back_end.io import enregistrer_deplacement_csv
    # Do not import press here in the fallback path either.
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
    # Intentionally do not import the Python `time_integration` module here.


def main_cpp() -> None:
    # main that mirrors main_py but uses the C++ time_integration bindings (pybind11)
    # This duplicates the logic of main_py but calls the C++ integrator where possible.
    # The goal is to run the same simulation flow but with dt_timeint (compiled module).
    print("Running main() with C++ time integration bindings")

    # Définir le chemin racine du projet pour les sorties
    ROOT = Path(__file__).resolve().parents[2]
    t0_main = time.perf_counter()

    # Assemblage de M, K, C depuis la configuration (maillage des frettes requis)
    res = build_global_mkc_from_config(apply_fixed_bc=True, return_meta=True)
    if not (isinstance(res, tuple) and len(res) >= 3):
        raise RuntimeError("Retour inattendu de build_global_mkc_from_config")
    if len(res) == 4:
        M, K, C, meta = res
    else:
        M, K, C = res[:3]
        meta = {}

    if getattr(_cfg, "DEBUG_ENABLED", False):
        print("[INFO] Matrices assemblées depuis la configuration. (main - C++ path)")

    # Validate
    valider_mck(M, C, K, verbose=True)

    # Paramètres pour la simulation temporelle (copiés de main1)
    delta_t = float(getattr(_cfg, "DT", 1e-4))
    # excitation timings (simple sequence of plucks) — no press events in C++ main
    #nos_press = [6, 11, 17, 21, 25, 29, 34, 38, 41, 44, 48, 51, 51, 48, 44, 41, 38, 34, 29, 25, 21, 17, 11, 6]
    nos_press = [6, 17, 25, 34, 41, 41, 41, 6, 17, 6, 17, 17, 17]
    exc_times = []
    t0 = 1.0
    for idx, node_press in enumerate(nos_press, start=1):
        t_pinc = t0 + 1.0
        exc_times.append(t_pinc)
        if idx == 6 or idx == 18:
            t0 = t0 + 1.0 + 1.0
        else:
            t0 = t0 + 1.0

    T_total = t0 + 0.5
    # Skipping Python definir_parametres_simulation: not required for C++ main

    # Conditions initiales
    L_eff = float(getattr(_cfg, "L", 1.0))
    U0 = np.zeros(M.shape[0], dtype=float)
    U_nm1 = U0.copy()
    U_n = U0.copy()

    # NOTE: removed Python `calculer_u1` diagnostic call to avoid depending on
    # the Python integrator. main_cpp uses the compiled C++ integrator below.

    # Analyse modale (optionnel)
    n = M.shape[0]
    x_coords = build_node_positions_from_config(n)
    freqs_hz, modes_full = calculer_frequences_et_modes(M, K, num_modes=4)

    # Préparer forces Fmat vectorisé (comme dans main1)
    V0_zero = np.zeros(n, dtype=float)
    x_coords = build_node_positions_from_config(n)
    x_p_rel = float(getattr(_cfg, "PLUCK_POS", 0.25))
    x_force = float(x_p_rel * L_eff)
    i_force = int(np.argmin(np.abs(x_coords - x_force)))

    F_max = float(getattr(_cfg, "EXCITATION_F_MAX", 1.0))
    t_rise = float(getattr(_cfg, "EXCITATION_T_RISE", 0.01))
    t_hold = float(getattr(_cfg, "EXCITATION_T_HOLD", 0.03))
    t_decay = float(getattr(_cfg, "EXCITATION_T_DECAY", 0.005))

    # construire Fmat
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

    # --- Construire le fournisseur de force composite (réutilisé par simulate_with_press) ---
    # Créer une liste de fournisseurs temporels pour chaque exc_time et sommer
    # We will pass the precomputed Fmat directly to the C++ integrator. Do not
    # construct Python force providers here to avoid importing time_integration.
    F_total = None

    # --- Paramètres de Rayleigh (alpha, beta) et validation des PressEvent ---
    try:
        alpha = float(meta.get('alpha')) if isinstance(meta, dict) and ('alpha' in meta) else None  # type: ignore[arg-type]
        beta = float(meta.get('beta')) if isinstance(meta, dict) and ('beta' in meta) else None  # type: ignore[arg-type]
    except Exception:
        alpha, beta = None, None
    if (alpha is None) or (beta is None):
        try:
            modes_ref = getattr(_cfg, "DAMPING_MODES_REF")
            zetas_ref = getattr(_cfg, "DAMPING_ZETAS_REF")
            alpha, beta, _, _ = amortissement_rayleigh(M, K, modes_ref, zetas_ref)
        except Exception as _e_rb:  # pragma: no cover
            raise RuntimeError("Impossible de déterminer α et β (Rayleigh) pour la simulation") from _e_rb

    # Build a fixed Rayleigh damping matrix once from the baseline K (before any press modifications).
    # This prevents the Rayleigh term β·K from changing when K is modified locally during press events.
    # Use C_fixed for all segments; local viscous 'cs' (if present in press events) will be added
    # on top of C_fixed as a diagonal contribution (not recomputing α or β).
    try:
        C_fixed = alpha * M + beta * K
    except Exception:
        # defensive fallback: compute via numpy if types differ
        import numpy as _np
        C_fixed = _np.asarray(alpha * M + beta * K)

    # Build press events and excitation schedule (same logic as main_py)
    # so main_cpp behaves like main_py but uses the C++ integrator when possible.
    # Build a simple in-memory list of press events (dicts) — avoid importing
    # `interactions.press` to keep main_cpp independent from the Python
    # integrator. main_cpp will perform per-segment integration itself using
    # the C++ bindings when PRESS_EVENTS_ENABLED=True.
    dur_press = 1
    t0_press = 1.0
    ti = 1.0
    tp = 1.0
    exc_times = []
    #nos_press = [6, 11, 17, 21, 25, 29, 34, 38, 41, 44, 48, 51, 51 , 48, 44, 41, 38, 34, 29, 25, 21, 17, 11, 6]
    nos_press = [6, 17, 25, 34, 41, 41, 41, 6, 17, 6, 17, 17, 17]
    press_events = []
    for idx, node_press in enumerate(nos_press, start=1):
        t_press_on = t0_press
        t_pinc = t_press_on + ti
        t_press_off = t_press_on + dur_press
        exc_times.append(t_pinc)
        dur = max(0.0, t_press_off - t_press_on)
        t_montee = 0.25 * dur
        t_plateau = max(0.0, dur - 2.0 * t_montee)
        press_events.append({
            "node": int(node_press),
            "t_on": float(t_press_on),
            "t_off": float(t_press_off),
            "ks": float(5e4),
            "cs": float(0.0),
            "t_montee": float(t_montee),
            "t_plateau": float(t_plateau),
            "n_sous_segments": 20,
        })
        if idx == 6:
            t0_press = t_press_off + tp
        else:
            t0_press = t_press_off

    # If PRESS_EVENTS_ENABLED, we'll call the Python helper simulate_with_press
    # which will use the C++ per-segment integrator when available.

    # Import and require the compiled extension
    try:
        import dt_timeint  # pybind11 module (required)
    except Exception as exc:  # pragma: no cover - surface informative error
        # If the module was built but not installed, try adding the build
        # Release directory to sys.path (common during local development).
        try:
            import sys as _sys
            from pathlib import Path as _Path
            this_file = _Path(__file__).resolve()
            # repository root is two levels up from src/back_end
            repo_root = this_file.parents[2]
            candidate = repo_root / 'src' / 'back_end' / 'fem' / 'c++' / 'build' / 'Release'
            if candidate.exists():
                _sys.path.insert(0, str(candidate))
                # retry import
                import importlib as _importlib
                try:
                    dt_timeint = _importlib.import_module('dt_timeint')
                except Exception:
                    # fallthrough to original error handling below
                    pass
        except Exception:
            # ignore errors while attempting to fix sys.path and re-raise below
            pass

        if 'dt_timeint' not in locals():
            raise ImportError(
                "dt_timeint (C++ time integration extension) is required by main_cpp but was not found. "
                "Build/install the extension (see src/back_end/fem/c++) or run main_py instead. Original error: " + str(exc)
            ) from exc

    if not hasattr(dt_timeint, "integrer_newmark_beta_with_forces"):
        raise ImportError("dt_timeint does not expose 'integrer_newmark_beta_with_forces' — incompatible build or API change.")

    # Call the integrator (timed).
    t_integr_start = time.perf_counter()
    if bool(getattr(_cfg, "PRESS_EVENTS_ENABLED", False)) and press_events:
        # Perform segmented integration here using the compiled C++ integrator.
        # Build cut times from press events and subdivide rise/fall as in the
        # Python helper.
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
            nseg = max(1, int(ev.get("n_sous_segments", 20)))
            cut_times.extend(list(np.linspace(ev["t_on"], t_rise_end, nseg + 1)))
            cut_times.extend(list(np.linspace(t_fall_start, ev["t_off"], nseg + 1)))

        cut_sorted = sorted(set(float(x) for x in cut_times if 0.0 <= float(x) <= float(T_total)))

        # Per-segment integration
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
            # build K_seg and C_local
            K_seg = K.copy()
            C_local = np.zeros_like(M)
            t_mid = t0s + 0.5 * (t1s - t0s)
            for ev in press_events:
                if ev["t_on"] <= t0s < ev["t_off"]:
                    ks_eff = _profil_polynomial_symetrique(t_mid, ev["t_on"], ev["t_montee"], ev["t_plateau"], ev["ks"])
                    K_seg[ev["node"], ev["node"]] += float(ks_eff)
                    if ev.get("cs", 0.0) and ev.get("cs", 0.0) > 0.0:
                        # keep local viscous damping additive but do NOT alter the Rayleigh baseline
                        C_local[ev["node"], ev["node"]] += float(ev.get("cs", 0.0))
            # Optionally include local viscous damping 'cs' according to config
            try:
                use_local = bool(getattr(_cfg, "USE_LOCAL_DAMPING", True))
            except Exception:
                use_local = True
            if not use_local:
                # ignore local cs
                C_local[:, :] = 0.0
            # Use the fixed Rayleigh damping matrix computed from the baseline K and only add local cs (if any).
            C_seg = C_fixed + C_local
            # Build segment Fmat slice
            n_steps_seg = int(np.floor((t1s - t0s) / float(delta_t))) + 1
            t_loc = np.linspace(0.0, float(delta_t) * (n_steps_seg - 1), n_steps_seg)
            start = int(k_acc)
            end = start + n_steps_seg
            Fmat_seg = np.zeros((n, n_steps_seg), dtype=float)
            if Fmat.ndim == 2 and Fmat.shape[1] >= end:
                Fmat_seg[:, :] = Fmat[:, start:end]
            else:
                # fallback: sample global analytic envelope (should not commonly happen)
                for kk in range(n_steps_seg):
                    idxk = start + kk
                    if 0 <= idxk < Fmat.shape[1]:
                        Fmat_seg[:, kk] = Fmat[:, idxk]
                    else:
                        Fmat_seg[:, kk] = np.zeros(n, dtype=float)

            # Call C++ per-segment integrator (with IC)
            try:
                t_loc_out, U_loc, V_loc, A_loc = dt_timeint.integrer_newmark_beta_with_forces_ic(
                    M, C_seg, K_seg, Fmat_seg, float(delta_t), np.asarray(U_prev, dtype=float), np.asarray(V_prev, dtype=float)
                )
            except Exception as e:
                raise RuntimeError("C++ per-segment integrator failed: " + str(e)) from e

            # concatenate (drop duplicate first frame except for first segment)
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
        print("[INFO] Integrator chosen: C++ (dt_timeint) — running integrer_newmark_beta_with_forces")
        t_vec_out, U_hist, V_hist, A_hist = dt_timeint.integrer_newmark_beta_with_forces(
            M, C, K, Fmat, float(delta_t)
        )
    t_integr_end = time.perf_counter()
    print(f"[TIMING] integrator (C++) duration: {t_integr_end - t_integr_start:.6f} s")
    # Use the C++ energy calculator exposed by dt_timeint. If it's not
    # available (unexpected), skip energy plots.
    Ek = Ep = Et = None
    if hasattr(dt_timeint, "calculer_energies_dans_le_temps"):
        Ek, Ep, Et = dt_timeint.calculer_energies_dans_le_temps(M, K, U_hist, V_hist)

    # Escrever CSV e gerar tratamentos posteriores (reutiliza código de main1)
    try:
        plots_dir = Path(_cfg.RESULTS_PLOTS_DIR)
    except Exception:
        plots_dir = Path(__file__).resolve().parent / "results" / "plots"

    if bool(getattr(_cfg, "OUTPUT_ENABLE_CSV", True)):
        try:
            data_dir = Path(_cfg.RESULTS_DATA_DIR)
        except Exception:
            data_dir = Path(__file__).resolve().parent / "results" / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        csv_path = data_dir / "string_positions.csv"
        enregistrer_deplacement_csv(t_vec_out, U_hist, str(csv_path))
        try:
            generate_multiple_positions_audio(str(csv_path))
        except Exception as _ea:
            print(f"[WARN] Unable to generate audio from positions: {_ea}")

    # Plots (reuse main1 logic)
    if bool(getattr(_cfg, "OUTPUT_ENABLE_IMAGES", True)):
        from src.back_end.viz.plots import plot_first_modes, plot_snapshots_png, save_string_frame_png  # type: ignore
        from src.back_end.analysis.fft import tracer_fft_png, tracer_fft_logdb_remplie  # type: ignore
        from src.back_end.analysis.spectrogram import plot_spectrogram  # type: ignore
        from src.back_end.viz.anim import animate_string_motion  # type: ignore

        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_first_modes(x_coords, modes_full, freqs_hz, max_modes=4, savepath=str(plots_dir / "modes_first4.png"))

        try:
            import matplotlib.pyplot as plt  # type: ignore
        except Exception as _eplt:
            print("[AVERTISSEMENT] matplotlib indisponible pour tracer x(t):", _eplt)
        else:
            node_idx = 51
            plt.figure(figsize=(8, 4))
            plt.plot(t_vec_out, U_hist[node_idx, :], lw=1.2)
            plt.title(f"Déplacement au nœud {node_idx} — Newmark (β=1/4, γ=1/2), U0=V0=0; force localisée")
            plt.xlabel("temps (s)")
            plt.ylabel("x (m)")
            plt.grid(True, alpha=0.3)
            outp = plots_dir / "newmark_node_displacement.png"
            plt.tight_layout(); plt.savefig(outp, dpi=150); plt.close()
            print(f"[INFO] Tracé de x(t) enregistré dans: {outp}")

            # Energies plot
            plt.figure(figsize=(9, 5))
            plt.plot(t_vec_out, Ek, label="E cinétique")
            plt.plot(t_vec_out, Ep, label="E potentielle")
            plt.plot(t_vec_out, Et, label="E totale", lw=1.8)
            plt.title("Énergies au cours du temps")
            plt.xlabel("temps (s)")
            plt.ylabel("énergie (J)")
            plt.grid(True, alpha=0.3)
            plt.legend()
            outpE = plots_dir / "newmark_energies.png"
            plt.tight_layout(); plt.savefig(outpE, dpi=150); plt.close()
            print(f"[INFO] Tracé des énergies enregistré dans: {outpE}")

    # End of main()
    # Timing print
    try:
        elapsed = time.perf_counter() - t0_main
        print(f"[TIMING] main duration: {elapsed:.6f} s")
    except Exception:
        pass

if __name__ == "__main__":
    main_cpp()
