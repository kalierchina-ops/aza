# -*- coding: utf-8 -*-
"""
Runner for 3D OpenSees analysis.

3D Model characteristics:
- ndm = 3, ndf = 6 (Ux, Uy, Uz, Rx, Ry, Rz)
- Uses tcl_builder_3d.py for model generation
- Uses post_3d.py for results processing
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from .tcl_builder_3d import build_two_span_pointload_tcl_3d
from .post_3d import (
    read_p_delta_3d,
    read_reactions_3d,
    read_mphi_3d,
    read_mphi_3d_series,
    summarize_3d,
    read_force_reactions_3d,
    read_moment_reactions_3d,
    read_node_displacements_3d,
    read_node_rotations_3d,
    read_stress_strain_3d,
    read_bolt_firstrow_slip_3d,
    extract_failure_sequence_3d,
)

from .post import calculate_moment_redistribution


def _read_disp_times_3d(run_dir: Path, which: str = "L") -> list[float]:
    """Read time column from results/curve_disp.out safely (3D)."""
    disp_file = run_dir / "results" / "curve_disp.out"
    if not disp_file.exists():
        disp_file = run_dir / "results" / f"disp_{which}.out"
    times: list[float] = []
    try:
        for line in disp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    times.append(float(parts[0]))
                except Exception:
                    pass
    except Exception:
        pass

    # Forensic timeline (AI-ready): initiator, ductility, redistribution index
    try:
        mphi_series = read_mphi_3d_series(run_dir, make_positive=True)
        out["timeline_data"] = extract_failure_sequence_3d(
            run_dir,
            params=params,
            stress_strain=stress_strain if "stress_strain" in locals() else None,
            delta_mm=delta_mm,
            bolt_slip_mm=(bolt_diag.get("slip_mm") if isinstance(bolt_diag, dict) else None),
            mphi_series=mphi_series,
        )
    except Exception:
        pass

    # Persist a compact summary next to raw output files (useful for dataset generation)
    try:
        summary_path = run_dir / "result_summary.json"
        compact = {
            "status": out.get("status"),
            "completion_ratio": out.get("completion_ratio"),
            "peak_P_kN": out.get("peak_P_kN"),
            "peak_delta_mm": out.get("peak_delta_mm"),
            "failure_mode": out.get("failure_mode"),
            "failure_time": out.get("failure_time"),
            "failure_disp_mm": out.get("failure_disp_mm"),
            "moment_redistribution": out.get("moment_redistribution"),
            "timeline_data": out.get("timeline_data"),
        }
        summary_path.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    except Exception:
        pass
    return times


def _summarize_mphi(phi_list: list, M_list: list) -> dict:
    """Summarize M-phi curve."""
    if not phi_list or not M_list:
        return {"phi_max": 0.0, "M_max": 0.0, "n_points": 0}
    return {
        "phi_max": max(abs(p) for p in phi_list) if phi_list else 0.0,
        "M_max": max(abs(m) for m in M_list) if M_list else 0.0,
        "n_points": len(phi_list)
    }


def run_opensees_3d(
    params: Dict[str, Any],
    exe_path: str | Path,
    results_root: str | Path = "results",
    tcl_library: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run 3D OpenSees analysis.
    
    This function:
    1. Creates run directory
    2. Builds 3D TCL model using tcl_builder_3d.py
    3. Runs OpenSees
    4. Reads results using post_3d.py
    
    Parameters:
    -----------
    params : dict
        Analysis parameters (geometry, materials, loads, etc.)
    exe_path : str or Path
        Path to OpenSees executable
    results_root : str or Path
        Root directory for results
    tcl_library : Path, optional
        Path to TCL library
        
    Returns:
    --------
    dict : Analysis results including:
        - delta_mm: displacement history (vertical Y)
        - P_kN: load history
        - Rleft_kN, Rmid_kN, Rright_kN: vertical reactions
        - mphi: moment-curvature data
        - force_reactions: 3D force reactions at supports
        - moment_reactions: 3D moment reactions at supports
        - model_dim: "3D"
    """
    exe = Path(exe_path)
    if not exe.exists():
        raise FileNotFoundError(f"OpenSees executable not found: {exe}")
    
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    
    # Create unique run directory
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = results_root / f"run_3d_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(exist_ok=True)
    
    # Save params with model dimension marker
    params_with_dim = params.copy()
    params_with_dim["analysis"] = params_with_dim.get("analysis", {}).copy()
    params_with_dim["analysis"]["model_dim"] = "3D"
    (run_dir / "meta.json").write_text(json.dumps(params_with_dim, indent=2), encoding="utf-8")
    
    # Build 3D TCL model
    tcl_path = run_dir / "model.tcl"
    print(f"[3D Analysis] Building TCL model...")
    build_info = build_two_span_pointload_tcl_3d(params, str(tcl_path))

    # ---- Sync meta.json with *actual* plate geometry used in builder ----
    try:
        meta_path = run_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        beam = meta.get("beam", {}) or {}
        plate = meta.get("plate", {}) or {}
        b = float(beam.get("b", 250.0))
        t_side = float(plate.get("t_side", 0.0))
        bp_in = float(plate.get("bp", b))
        bp_used = float(b + 2.0 * t_side)
        plate["bp_in"] = bp_in
        plate["bp_used"] = bp_used
        meta["plate"] = plate
        meta.setdefault("analysis", {})
        meta["analysis"]["build_info"] = build_info
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except Exception:
        pass

    
    print(f"[3D Analysis] TCL file: {tcl_path}")
    print(f"[3D Analysis] Run directory: {run_dir}")
    print(f"[3D Analysis] Running OpenSees...")
    
    # Setup environment
    env = os.environ.copy()
    if tcl_library:
        env["TCL_LIBRARY"] = str(tcl_library)
    env["RESULTS_DIR"] = str((run_dir / "results").resolve())
    
    # Run OpenSees
    proc = subprocess.run(
        [str(exe.resolve()), "model.tcl"],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    
    # Save logs
    (run_dir / "opensees_stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
    (run_dir / "opensees_stderr.txt").write_text(proc.stderr or "", encoding="utf-8")
    
    print(f"[3D Analysis] Return code: {proc.returncode}")
    if proc.stderr:
        print(f"[3D Analysis] STDERR:\n{proc.stderr[:500]}")
    
    # Check for errors
    if proc.returncode != 0:
        raise RuntimeError(
            f"3D OpenSees analysis failed (return code {proc.returncode}).\n"
            f"Check: {run_dir / 'opensees_stdout.txt'}"
        )
    
    # Check output files
    disp_file = run_dir / "results" / "curve_disp.out"
    if not disp_file.exists():
        disp_file = run_dir / "results" / "Node_displacements.out"
    if not disp_file.exists():
        results_folder = run_dir / "results"
        if results_folder.exists():
            files = list(results_folder.iterdir())
            print(f"[3D Analysis] Files in results: {[f.name for f in files]}")
        raise RuntimeError(
            f"3D OpenSees ran but no output files created.\n"
            f"Run dir: {run_dir}"
        )
    
    # Check if analysis produced meaningful results
    disp_content = disp_file.read_text().strip()
    n_lines = len(disp_content.split('\n')) if disp_content else 0
    print(f"[3D Analysis] Output has {n_lines} data lines")
    
    if n_lines < 2:
        stdout_content = (run_dir / "opensees_stdout.txt").read_text()
        error_msg = "3D Analysis failed at first step (convergence issue).\n"
        if "WARNING" in stdout_content:
            warnings = [line for line in stdout_content.split('\n') if 'WARNING' in line]
            error_msg += f"Warnings: {warnings[:5]}\n"
        raise RuntimeError(error_msg)
    
    # Read results using 3D post-processor
    try:
        load_span = str(params.get("analysis", {}).get("load_span", "Left")).strip().lower()
        n_load_nodes = 2 if load_span.startswith("b") else 1
        pref_total_N = float(n_load_nodes) * 1.0
        
        delta_mm, P_kN, pdiag = read_p_delta_3d(run_dir, which="L", pref_total_N=pref_total_N)
        delta_mm = [abs(x) for x in delta_mm]
        
        disp_times = _read_disp_times_3d(run_dir, which="L")
        if disp_times:
            Rl_kN, Rm_kN, Rr_kN = read_reactions_3d(run_dir, disp_times)
        else:
            Rl_kN, Rm_kN, Rr_kN = ([], [], [])
        
        mphi = read_mphi_3d(run_dir)
        summ = summarize_3d(run_dir)
        bolt_diag = read_bolt_firstrow_slip_3d(run_dir)
        stress_strain = read_stress_strain_3d(run_dir)
        # 3D specific: detailed reactions
        force_reac = read_force_reactions_3d(run_dir)
        moment_reac = read_moment_reactions_3d(run_dir)
        node_disp = read_node_displacements_3d(run_dir)
        node_rot = read_node_rotations_3d(run_dir)
        
    except Exception as e:
        raise RuntimeError(f"Failed to read 3D results: {e}\nCheck: {run_dir}")
    
    # M-phi summary
    hog = mphi.get('hogging', {}) or {}
    sag = mphi.get('sagging', {}) or {}
    hog_s = _summarize_mphi(hog.get('phi_1_per_mm', []), hog.get('M_kNm', []))
    sag_s = _summarize_mphi(sag.get('phi_1_per_mm', []), sag.get('M_kNm', []))
    
    out = {
        "run_dir": str(run_dir),
        "tcl_path": str(tcl_path),
        "model_dim": "3D",
        "delta_mm": delta_mm,
        "P_kN": P_kN,
        "pdiag": pdiag,
        "Rleft_kN": Rl_kN,
        "Rmid_kN": Rm_kN,
        "Rright_kN": Rr_kN,
        "mphi": mphi,
        "stress_strain": stress_strain,
        "bolt_diag": bolt_diag,
        "mphi_hog_summary": hog_s,
        "mphi_sag_summary": sag_s,
        "node_ids": build_info.get("node_ids", {}),
        "coords": build_info.get("x", {}),
        "opensees_returncode": proc.returncode,
        # 3D specific outputs
        "force_reactions_3d": force_reac,
        "moment_reactions_3d": moment_reac,
        "node_displacements_3d": node_disp,
        "node_rotations_3d": node_rot,
    }

    # Detect early termination (the Tcl loop can stop without a non-zero return code)
    try:
        target_disp = abs(float(params.get("analysis", {}).get("target_disp_mm", 0.0)))
    except Exception:
        target_disp = 0.0
    

    delta_end = float(max(delta_mm) if delta_mm else 0.0)
    progress_ratio = (delta_end / target_disp) if target_disp > 1e-9 else 0.0

    # Early-stop detection: if the solver stops far from the requested target displacement,
    # treat the run as non-physical / non-converged for capacity comparison and AI calibration.
    terminated_early = (target_disp > 0.0) and (progress_ratio < 0.90)

    status = "SUCCESS"
    if not delta_mm:
        status = "FAIL_NO_STEPS"
    elif terminated_early:
        status = "EARLY_STOP"

    out["status"] = status
    out["completion_ratio"] = float(progress_ratio)
    out["target_disp_mm"] = float(target_disp)
    out["delta_end_mm"] = float(delta_end)
    out["terminated_early"] = bool(terminated_early)
    out["analysis_ok"] = (status == "SUCCESS")

    # ------------------------------------------------------------
    # Failure classification (heuristic based on dedicated sensors)
    # ------------------------------------------------------------
    try:
        mats = params.get("materials", {}) or {}
        fy = float(mats.get("fy", 420.0) or 420.0)
        Es = float(mats.get("Es", 200000.0) or 200000.0)
        eps_y = (fy / Es) if Es != 0.0 else 0.0
        eps_cu = float(mats.get("epscu", 0.004) or 0.004)

        analysis = params.get("analysis", {}) or {}
        bolt_slip_lim = float(analysis.get("bolt_shear_slip_limit_mm", 4.0) or 4.0)

        plate = params.get("plate", {}) or {}
        fy_plate = float(plate.get("fy_plate_MPa", plate.get("fy_plate", 355.0)) or 355.0)
        Es_plate = float(plate.get("Es_plate_MPa", plate.get("Es_plate", 200000.0)) or 200000.0)
        eps_y_plate = (fy_plate / Es_plate) if Es_plate != 0.0 else 0.0
        eps_u_plate = float(plate.get("epsu_plate", plate.get("eps_ult_plate", 0.15)) or 0.15)

        def _max_abs(arr):
            return max((abs(v) for v in arr), default=0.0)

        def _min_val(arr):
            return min(arr) if arr else 0.0

        max_bolt_slip = float(bolt_diag.get("max_slip_mm", 0.0) or 0.0)
        top_rebar_hog = _max_abs(stress_strain.get("rebar_top_hog", {}).get("strain", []))
        bot_rebar_sag = _max_abs(stress_strain.get("rebar_bot_sag", {}).get("strain", []))
        conc_bot_hog_min = _min_val(stress_strain.get("conc_bot_hog", {}).get("strain", []))
        conc_bot_hog_comp = -conc_bot_hog_min if conc_bot_hog_min < 0.0 else 0.0

        plate_top_mid = _max_abs(stress_strain.get("plate_mid_top", {}).get("strain", []))
        plate_bot_mid = _max_abs(stress_strain.get("plate_mid_bot", {}).get("strain", []))
        plate_webL_mid = _max_abs(stress_strain.get("plate_webL_mid", {}).get("strain", []))
        plate_webR_mid = _max_abs(stress_strain.get("plate_webR_mid", {}).get("strain", []))
        plate_mid_max_strain = max(plate_top_mid, plate_bot_mid, plate_webL_mid, plate_webR_mid)

        def _first_exceed_time(ss: dict, limit: float) -> float | None:
            t = ss.get("time", []) or []
            e = ss.get("strain", []) or []
            for ti, ei in zip(t, e):
                if abs(ei) > limit:
                    return float(ti)
            return None

        plate_yield_time = min(
            [t for t in [
                _first_exceed_time(stress_strain.get("plate_mid_top", {}) or {}, eps_y_plate),
                _first_exceed_time(stress_strain.get("plate_mid_bot", {}) or {}, eps_y_plate),
                _first_exceed_time(stress_strain.get("plate_webL_mid", {}) or {}, eps_y_plate),
                _first_exceed_time(stress_strain.get("plate_webR_mid", {}) or {}, eps_y_plate),
            ] if t is not None],
            default=None,
        )
        plate_rupture_time = min(
            [t for t in [
                _first_exceed_time(stress_strain.get("plate_mid_top", {}) or {}, eps_u_plate),
                _first_exceed_time(stress_strain.get("plate_mid_bot", {}) or {}, eps_u_plate),
                _first_exceed_time(stress_strain.get("plate_webL_mid", {}) or {}, eps_u_plate),
                _first_exceed_time(stress_strain.get("plate_webR_mid", {}) or {}, eps_u_plate),
            ] if t is not None],
            default=None,
        )

        if status != "SUCCESS":
            failure_mode = "NUMERICAL_EARLY_STOP"
        # Plate rupture is NOT enforced in OpenSees (no MinMax). We detect it from measured strain.
        elif plate_mid_max_strain > eps_u_plate:
            failure_mode = "PLATE_RUPTURE_DETECTED"
        elif max_bolt_slip > bolt_slip_lim:
            failure_mode = "BOLT_SHEAR_FIRST_ROW"
        elif conc_bot_hog_comp > 1.05 * eps_cu:
            failure_mode = "CONCRETE_CRUSHING_PLATE_END"
        elif plate_mid_max_strain > 1.05 * eps_y_plate:
            failure_mode = "PLATE_YIELDING_MID_SUPPORT"
        elif top_rebar_hog > 1.05 * eps_y:
            failure_mode = "TOP_REBAR_YIELD_PLATE_END"
        elif bot_rebar_sag > 1.05 * eps_y:
            failure_mode = "BOTTOM_REBAR_YIELD_MIDSPAN"
        else:
            failure_mode = "NO_LIMIT_STATE_DETECTED"

        out["failure_mode"] = failure_mode
        out["diagnostics"] = {
            "max_bolt_slip_mm": max_bolt_slip,
            "bolt_slip_limit_mm": bolt_slip_lim,
            "eps_y": eps_y,
            "eps_cu": eps_cu,
            "top_rebar_hog_max_strain": top_rebar_hog,
            "bottom_rebar_sag_max_strain": bot_rebar_sag,
            "conc_bot_hog_max_comp_strain": conc_bot_hog_comp,
            "eps_y_plate": eps_y_plate,
            "eps_u_plate": eps_u_plate,
            "plate_mid_max_strain": plate_mid_max_strain,
            "plate_mid_top_max_strain": plate_top_mid,
            "plate_mid_bot_max_strain": plate_bot_mid,
            "plate_yield_time": plate_yield_time,
            "plate_rupture_time": plate_rupture_time,
        }
    except Exception:
        out["failure_mode"] = "UNKNOWN"


    if terminated_early:
        out["analysis_note"] = (
            f"Analysis terminated early (reached {delta_end:.3g} mm of target {target_disp:.3g} mm). "
            "Check opensees_stdout.txt for convergence warnings."
        )

    out.update(summ)

    # Moment redistribution diagnostic (β)
    try:
        span_L_mm = float(params.get("beam", {}).get("span_L_mm", params.get("beam", {}).get("span_mm", 0.0)))
        if span_L_mm > 0.0:
            out["moment_redistribution"] = calculate_moment_redistribution(
                run_dir,
                span_L_mm=span_L_mm,
                load_span=str(params.get("analysis", {}).get("load_span", "Both"))
            )
    except Exception:
        pass

    # Forensic timeline (AI-ready)
    try:
        bolt_series = None
        try:
            bolt_series = bolt_diag.get("slip_mm") if isinstance(bolt_diag, dict) else None
        except Exception:
            bolt_series = None

        mphi_series = read_mphi_3d_series(run_dir, make_positive=True)
        out["timeline_data"] = extract_failure_sequence_3d(
            run_dir,
            params=params,
            stress_strain=stress_strain if isinstance(locals().get("stress_strain"), dict) else None,
            delta_mm=delta_mm if isinstance(locals().get("delta_mm"), list) else None,
            bolt_slip_mm=bolt_series,
            mphi_series=mphi_series,
        )
    except Exception:
        pass

    # Persist a compact summary (useful for dataset building / ML)
    try:
        summary = {
            "status": out.get("status"),
            "completion_ratio": out.get("completion_ratio"),
            "peak_P_kN": out.get("peak_P_kN"),
            "peak_delta_mm": out.get("peak_delta_mm"),
            "failure_mode": out.get("failure_mode"),
            "analysis_note": out.get("analysis_note"),
            "diagnostics": out.get("diagnostics"),
            "moment_redistribution": out.get("moment_redistribution"),
            "timeline_data": out.get("timeline_data"),
        }
        (Path(run_dir) / "result_summary.json").write_text(json.dumps(summary, indent=2))
    except Exception:
        pass
    
    print(f"[3D Analysis] Completed successfully!")
    print(f"[3D Analysis] Max deflection: {max(delta_mm) if delta_mm else 0:.2f} mm")
    print(f"[3D Analysis] Max load: {max(P_kN) if P_kN else 0:.2f} kN")
    
    return out
