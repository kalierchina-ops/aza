# -*- coding: utf-8 -*-
"""
Post-processing utilities for 3D OpenSees analysis.

3D Model characteristics:
- ndm = 3, ndf = 6 (Ux, Uy, Uz, Rx, Ry, Rz)
- Section deformation: [eps, kappa_y, kappa_z, gamma_yz, gamma_xz, gamma_xy]
- Section force: [N, My, Mz, Vyz, Vxz, T]
- Node reactions: [Rx, Ry, Rz, Mx, My, Mz]

Files expected in run_dir/results:
- curve_disp.out : columns (lam, dispY_mm)
- curve_load.out : columns (lam, R_Ly_N, R_My_N, R_Ry_N)
- mphi_*_def.out : columns (time, eps, kappa_y, kappa_z, gamma_yz, gamma_xz, gamma_xy)
- mphi_*_force.out : columns (time, N, My, Mz, Vyz, Vxz, T)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict


def _read_cols(path: Path) -> List[List[float]]:
    """Read whitespace-separated numeric columns, skipping non-numeric lines."""
    rows: List[List[float]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        try:
            rows.append([float(x) for x in parts])
        except Exception:
            continue
    return rows



def read_bolt_firstrow_slip_3d(run_dir: str | Path) -> dict:
    """Reads first-row bolt zeroLength deformations (shear slip) from results/bolt_firstrow_def.out."""
    run_dir = Path(run_dir)
    fpath = run_dir / 'results' / 'bolt_firstrow_def.out'
    rows = _read_cols(fpath)
    t = []
    slip_mm = []
    tension_mm = []
    max_slip = 0.0
    max_tension = 0.0
    n_elems = 0
    if rows:
        # Columns: time, (dx, dy, dz) per element, repeated.
        # We treat shear slip magnitude as sqrt(dx^2 + dz^2).
        ncols = max(len(r) for r in rows)
        if ncols >= 4:
            n_elems = (ncols - 1) // 3
        for i, r in enumerate(rows):
            # time / load factor
            try:
                t_i = float(r[0]) if r else float(i)
            except Exception:
                t_i = float(i)

            step_max_slip = 0.0
            step_max_tension = 0.0
            for k in range(1, len(r), 3):
                if k + 2 >= len(r):
                    continue
                dx, dy, dz = float(r[k]), float(r[k + 1]), float(r[k + 2])
                slip = (dx * dx + dz * dz) ** 0.5
                if slip > step_max_slip:
                    step_max_slip = slip
                if abs(dy) > step_max_tension:
                    step_max_tension = abs(dy)

            t.append(t_i)
            slip_mm.append(step_max_slip)
            tension_mm.append(step_max_tension)

            if step_max_slip > max_slip:
                max_slip = step_max_slip
            if step_max_tension > max_tension:
                max_tension = step_max_tension

    return {
        "time": t,
        "slip_mm": slip_mm,
        "tension_mm": tension_mm,
        "max_slip_mm": max_slip,
        "max_tension_mm": max_tension,
        "n_elems": n_elems,
    }


def read_bolt_slip_3d(run_dir: str | Path) -> list[float]:
    """Return a per-step maximum bolt slip series (mm).

    For 3D runs we record the first-row web-bolt deformations in
    `results/bolt_firstrow_def.out`. This helper reduces those triplets
    into a single "max slip per step" list.
    """
    diag = read_bolt_firstrow_slip_3d(run_dir)
    if isinstance(diag, dict):
        s = diag.get("slip_mm")
        if isinstance(s, list):
            return [float(v) for v in s]
    return []

def _read_ss_file(path: Path) -> dict:
    rows = _read_cols(path)
    time, stress, strain = [], [], []
    for r in rows:
        if len(r) >= 3:
            time.append(float(r[0]))
            stress.append(float(r[1]))
            strain.append(float(r[2]))
    return {"time": time, "stress": stress, "strain": strain}

def _pick_worst_ss(paths: list[Path]) -> dict:
    best = {"time": [], "stress": [], "strain": [], "source": ""}
    best_peak = -1.0
    for fp in paths:
        c = _read_ss_file(fp)
        if not c["strain"]:
            continue
        peak = max(abs(x) for x in c["strain"])
        if peak > best_peak:
            best_peak = peak
            best = {"time": c["time"], "stress": c["stress"], "strain": c["strain"], "source": fp.name}
    return best

def read_stress_strain_3d(run_dir: str | Path) -> dict:
    """Reads stress/strain gauges exported by the 3D builder.

    Returns a dict with keys compatible with the GUI:
    conc_bot_hog, rebar_top_hog, conc_top_sag, rebar_bot_sag
    Each value is {stress: [...], strain: [...], source: <filename>}
    """
    run_dir = Path(run_dir)
    rdir = run_dir / 'results'
    gauges = {
        'conc_bot_hog': list(rdir.glob('ss_conc_bot_hog_*_s*.out')),
        'rebar_top_hog': list(rdir.glob('ss_rebar_top_hog_*_s*.out')),
        'conc_top_sag': list(rdir.glob('ss_conc_top_sag_*_s*.out')),
        'rebar_bot_sag': list(rdir.glob('ss_rebar_bot_sag_*_s*.out')),
        'plate_mid_top': [rdir / 'ss_plate_mid_top.out'],
        'plate_mid_bot': [rdir / 'ss_plate_mid_bot.out'],
        'plate_webL_mid': [rdir / 'ss_plate_webL_mid.out'],
        'plate_webR_mid': [rdir / 'ss_plate_webR_mid.out'],
    }
    return {k: _pick_worst_ss(v) for k, v in gauges.items()}
def read_p_delta_3d(run_dir: str | Path, which: str = "L", pref_total_N: float | None = None) -> Tuple[List[float], List[float], Dict]:
    """Return displacement (mm) and total load (kN) for plotting P-δ.

    3D specific: reads vertical displacement (DOF 2 = Y) and vertical reactions.
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"

    disp_file = results_dir / "curve_disp.out"
    if not disp_file.exists():
        disp_file = results_dir / f"disp_{which}.out"

    reac_file = results_dir / "curve_load.out"
    if not reac_file.exists():
        reac_file = results_dir / "reactions.out"

    disp = _read_cols(disp_file)
    reac = _read_cols(reac_file)

    # Align by row index (step order)
    n = len(disp)
    if reac:
        n = min(n, len(reac))

    delta_mm: List[float] = []
    P_kN: List[float] = []
    P_from_lambda_kN: List[float] = []
    P_from_reac_kN: List[float] = []

    can_use_lambda = pref_total_N is not None and float(pref_total_N) > 0.0
    use_reactions = bool(reac)
    used = "reactions" if use_reactions else ("lambda" if can_use_lambda else "none")

    for i in range(n):
        drow = disp[i]
        if len(drow) < 2:
            continue

        lam = float(drow[0])
        uy = float(drow[1])
        delta_mm.append(abs(uy))  # positive magnitude

        if use_reactions:
            rrow = reac[i]
            if len(rrow) >= 4:
                # 3D: reactions are vertical (Y direction)
                RL, RM, RR = float(rrow[1]), float(rrow[2]), float(rrow[3])
                P_N = RL + RM + RR
            elif len(rrow) >= 2:
                P_N = float(rrow[1])
            else:
                P_N = 0.0
            P_from_reac_kN.append(abs(P_N) / 1000.0)
            P_kN.append(P_from_reac_kN[-1])
        else:
            if can_use_lambda:
                P_from_lambda_kN.append(abs(lam) * float(pref_total_N) / 1000.0)
                P_kN.append(P_from_lambda_kN[-1])
            else:
                P_kN.append(0.0)

    diag: Dict = {
        "disp_file": str(disp_file),
        "reac_file": str(reac_file),
        "n_steps": len(P_kN),
        "used": used,
        "mode": "3D",
    }

    # Additional diagnostics (signed reactions + optional guided-loading drift)
    try:
        if reac:
            RL_s = [float(r[1]) for r in reac if len(r) >= 4]
            RR_s = [float(r[3]) for r in reac if len(r) >= 4]
            diag["has_uplift"] = any((rl < 0.0) or (rr < 0.0) for rl, rr in zip(RL_s, RR_s))
            if RL_s:
                diag["R_L_min_kN"] = min(RL_s) / 1000.0
                diag["R_L_last_kN"] = RL_s[-1] / 1000.0
            if RR_s:
                diag["R_R_min_kN"] = min(RR_s) / 1000.0
                diag["R_R_last_kN"] = RR_s[-1] / 1000.0
            # If the Tcl curve_load file has extra columns (uLoadLx, uLoadRx, uLoadLz, uLoadRz), store max abs values
            if len(reac[0]) >= 8:
                uLx = [float(r[4]) for r in reac]
                uRx = [float(r[5]) for r in reac]
                uLz = [float(r[6]) for r in reac]
                uRz = [float(r[7]) for r in reac]
                diag["uLoadLx_maxAbs_mm"] = max(abs(v) for v in uLx) if uLx else 0.0
                diag["uLoadRx_maxAbs_mm"] = max(abs(v) for v in uRx) if uRx else 0.0
                diag["uLoadLz_maxAbs_mm"] = max(abs(v) for v in uLz) if uLz else 0.0
                diag["uLoadRz_maxAbs_mm"] = max(abs(v) for v in uRz) if uRz else 0.0
    except Exception:
        pass
    if use_reactions and can_use_lambda and disp and reac:
        lam_last = float(disp[n-1][0])
        diag["P_last_lambda_kN"] = abs(lam_last) * float(pref_total_N) / 1000.0
        diag["P_last_reac_kN"] = P_from_reac_kN[-1] if P_from_reac_kN else None
        if diag["P_last_reac_kN"] is not None:
            denom = max(1e-9, abs(diag["P_last_lambda_kN"]))
            diag["P_mismatch_rel"] = abs(diag["P_last_reac_kN"] - diag["P_last_lambda_kN"]) / denom

    return delta_mm, P_kN, diag


def read_reactions_3d(run_dir: str | Path, times: List[float]) -> Tuple[List[float], List[float], List[float]]:
    """Read support reactions from curve_load.out.

    Returns reaction magnitudes (kN) for plotting/diagnostics. This avoids sign-convention
    confusion in the GUI and makes capacity comparisons easier.

    If you need signed values, use diag information returned by read_p_delta_3d().
    """
    reac_file = Path(run_dir) / "results" / "curve_load.out"
    reac = _read_cols(reac_file)
    n = min(len(times), len(reac)) if reac else 0
    RL_kN, RM_kN, RR_kN = [], [], []
    for i in range(n):
        r = reac[i]
        if len(r) >= 4:
            RL_kN.append(abs(float(r[1])) / 1000.0)
            RM_kN.append(abs(float(r[2])) / 1000.0)
            RR_kN.append(abs(float(r[3])) / 1000.0)
    return RL_kN, RM_kN, RR_kN



def _mphi_from_files_3d(def_path: Path, force_path: Path) -> dict:
    """Read a 3D moment-curvature curve from OpenSees recorder files.

    The exact column order of `section deformation` / `section force` can vary with element
    formulation and OpenSees builds. We therefore:
      1) parse deformation into (kappaY, kappaZ) using common conventions,
      2) parse force into (My, Mz) using common conventions,
      3) pick the dominant bending axis automatically (largest max |M|).

    Units:
      - curvature is returned in 1/mm
      - moment is returned in kN-m (assuming model uses N and mm, so moment is N-mm)
    """
    drows = _read_cols(def_path)
    frows = _read_cols(force_path)
    if not drows or not frows:
        return {"phi_1_per_mm": [], "M_kNm": [], "axis": None}

    n = min(len(drows), len(frows))

    t = []
    kY, kZ = [], []
    My, Mz = [], []

    for i in range(n):
        d = drows[i]
        f = frows[i]
        if len(d) < 2 or len(f) < 2:
            continue

        # time / load factor (column 0)
        try:
            t.append(float(d[0]))
        except Exception:
            t.append(float(i))

        dvec = d[1:]  # exclude time
        fvec = f[1:]  # exclude time

        # --- Deformation vector (common for 3D fiber+torsion):
        # [eps_axial, kappaY, kappaZ] or [eps_axial, kappaY, kappaZ, gammaT]
        if len(dvec) >= 3:
            ky = float(dvec[1])
            kz = float(dvec[2])
        else:
            # fallback: take last two as curvatures (best effort)
            ky = float(dvec[-2]) if len(dvec) >= 2 else 0.0
            kz = float(dvec[-1]) if len(dvec) >= 1 else 0.0

        # --- Force vector:
        # Often for 3D beam sections: [P, Vy, Vz, T, My, Mz] (moments are last two)
        # Sometimes: [P, My, Mz, T] or [P, My, Mz]
        if len(fvec) >= 6:
            my = float(fvec[-2])
            mz = float(fvec[-1])
        elif len(fvec) >= 3:
            my = float(fvec[1])
            mz = float(fvec[2])
        else:
            my = 0.0
            mz = 0.0

        kY.append(ky)
        kZ.append(kz)
        # Convert N-mm -> kN-m
        My.append(my / 1.0e6)
        Mz.append(mz / 1.0e6)

    if not My and not Mz:
        return {"t": [], "phi_1_per_mm": [], "M_kNm": [], "axis": None}

    maxMy = max(abs(m) for m in My) if My else 0.0
    maxMz = max(abs(m) for m in Mz) if Mz else 0.0

    if maxMz >= maxMy:
        return {"t": t, "phi_1_per_mm": kZ, "M_kNm": Mz, "axis": "Z", "My_kNm": My, "Mz_kNm": Mz, "kY": kY, "kZ": kZ}
    else:
        return {"t": t, "phi_1_per_mm": kY, "M_kNm": My, "axis": "Y", "My_kNm": My, "Mz_kNm": Mz, "kY": kY, "kZ": kZ}



def read_mphi_3d(run_dir: str | Path, make_positive: bool = True) -> dict:
    """Read hogging and sagging M-phi curves for the 3D model.

    If make_positive=True, both hogging and sagging are returned in the positive quadrant
    (absolute values) to simplify comparison in the GUI.

    The chosen bending axis is detected automatically for each curve.
    """
    run_dir = Path(run_dir)
    rdir = run_dir / "results"

    curves = {}
    for key in ["hog_L", "hog_R", "sag_L", "sag_R"]:
        curves[key] = _mphi_from_files_3d(
            rdir / f"mphi_{key}_def.out",
            rdir / f"mphi_{key}_force.out",
        )

    def _pick_best(a: dict, b: dict) -> dict:
        # Prefer the curve with more points; tie-break by larger max |M|
        la = len(a.get("M_kNm", []) or [])
        lb = len(b.get("M_kNm", []) or [])
        if la != lb:
            return a if la > lb else b
        ma = max((abs(x) for x in (a.get("M_kNm") or [])), default=0.0)
        mb = max((abs(x) for x in (b.get("M_kNm") or [])), default=0.0)
        return a if ma >= mb else b

    hog = _pick_best(curves["hog_L"], curves["hog_R"])
    sag = _pick_best(curves["sag_L"], curves["sag_R"])

    def _posify(curve: dict) -> dict:
        phi = curve.get("phi_1_per_mm", []) or []
        M = curve.get("M_kNm", []) or []
        axis = curve.get("axis", None)
        if make_positive:
            phi = [abs(v) for v in phi]
            M = [abs(v) for v in M]
        return {"phi_1_per_mm": phi, "M_kNm": M, "axis": axis}

    return {"hogging": _posify(hog), "sagging": _posify(sag), "mode": "3D", "positive": bool(make_positive)}


def read_mphi_3d_series(run_dir: str | Path, make_positive: bool = True) -> dict:
    """Read step-synchronized M-phi series for 3D runs.

    This is similar to :func:`read_mphi_3d` but keeps the *step/time* column
    (load factor) so that other scripts can align M-phi with P-Δ and strain gauges.

    Returns:
        {
          "hogging": {"t": [...], "phi_1_per_mm": [...], "M_kNm": [...], "axis": "Y"|"Z"|None},
          "sagging": {"t": [...], "phi_1_per_mm": [...], "M_kNm": [...], "axis": "Y"|"Z"|None},
          "mode": "3D",
          "positive": True/False
        }
    """
    run_dir = Path(run_dir)
    rdir = run_dir / "results"

    curves = {}
    for key in ["hog_L", "hog_R", "sag_L", "sag_R"]:
        curves[key] = _mphi_from_files_3d(
            rdir / f"mphi_{key}_def.out",
            rdir / f"mphi_{key}_force.out",
        )

    def _pick_best(a: dict, b: dict) -> dict:
        la = len(a.get("M_kNm", []) or [])
        lb = len(b.get("M_kNm", []) or [])
        if la != lb:
            return a if la > lb else b
        ma = max((abs(x) for x in (a.get("M_kNm") or [])), default=0.0)
        mb = max((abs(x) for x in (b.get("M_kNm") or [])), default=0.0)
        return a if ma >= mb else b

    hog = _pick_best(curves["hog_L"], curves["hog_R"])
    sag = _pick_best(curves["sag_L"], curves["sag_R"])

    def _posify(curve: dict) -> dict:
        t = curve.get("t", []) or []
        phi = curve.get("phi_1_per_mm", []) or []
        M = curve.get("M_kNm", []) or []
        axis = curve.get("axis", None)
        if make_positive:
            phi = [abs(v) for v in phi]
            M = [abs(v) for v in M]
        return {"t": t, "phi_1_per_mm": phi, "M_kNm": M, "axis": axis}

    return {"hogging": _posify(hog), "sagging": _posify(sag), "mode": "3D", "positive": bool(make_positive)}



def read_node_displacements_3d(run_dir: str | Path) -> dict:
    """Read all node displacements (3D: Ux, Uy, Uz)."""
    run_dir = Path(run_dir)
    disp_file = run_dir / "results" / "Node_displacements.out"
    
    if not disp_file.exists():
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    rows = _read_cols(disp_file)
    if not rows:
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    # First column is time, then 3 DOFs per node (Ux, Uy, Uz)
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_nodes = n_dofs // 3
    
    nodes = {}
    for i in range(n_nodes):
        base = 1 + i * 3
        if base + 2 < len(rows[0]):
            nodes[i] = {
                "Ux": [r[base] for r in rows],
                "Uy": [r[base + 1] for r in rows],
                "Uz": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "nodes": nodes, "mode": "3D"}


def read_node_rotations_3d(run_dir: str | Path) -> dict:
    """Read all node rotations (3D: Rx, Ry, Rz)."""
    run_dir = Path(run_dir)
    rot_file = run_dir / "results" / "Node_rotations.out"
    
    if not rot_file.exists():
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    rows = _read_cols(rot_file)
    if not rows:
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_nodes = n_dofs // 3
    
    nodes = {}
    for i in range(n_nodes):
        base = 1 + i * 3
        if base + 2 < len(rows[0]):
            nodes[i] = {
                "Rx": [r[base] for r in rows],
                "Ry": [r[base + 1] for r in rows],
                "Rz": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "nodes": nodes, "mode": "3D"}


def read_force_reactions_3d(run_dir: str | Path) -> dict:
    """Read support force reactions (3D: Rx, Ry, Rz)."""
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "Node_forceReactions.out"
    
    if not reac_file.exists():
        return {"times": [], "supports": {}, "mode": "3D"}
    
    rows = _read_cols(reac_file)
    if not rows:
        return {"times": [], "supports": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_supports = n_dofs // 3
    
    supports = {}
    support_names = ["Left", "Middle", "Right"]
    for i in range(min(n_supports, 3)):
        base = 1 + i * 3
        name = support_names[i] if i < len(support_names) else f"Support_{i}"
        if base + 2 < len(rows[0]):
            supports[name] = {
                "Rx_N": [r[base] for r in rows],
                "Ry_N": [r[base + 1] for r in rows],
                "Rz_N": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "supports": supports, "mode": "3D"}


def read_moment_reactions_3d(run_dir: str | Path) -> dict:
    """Read support moment reactions (3D: Mx, My, Mz)."""
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "Node_momentReactions.out"
    
    if not reac_file.exists():
        return {"times": [], "supports": {}, "mode": "3D"}
    
    rows = _read_cols(reac_file)
    if not rows:
        return {"times": [], "supports": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_supports = n_dofs // 3
    
    supports = {}
    support_names = ["Left", "Middle", "Right"]
    for i in range(min(n_supports, 3)):
        base = 1 + i * 3
        name = support_names[i] if i < len(support_names) else f"Support_{i}"
        if base + 2 < len(rows[0]):
            supports[name] = {
                "Mx_Nmm": [r[base] for r in rows],
                "My_Nmm": [r[base + 1] for r in rows],
                "Mz_Nmm": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "supports": supports, "mode": "3D"}


def summarize_3d(run_dir: str | Path) -> dict:
    """Return a summary dict of analysis results (3D)."""
    run_dir = Path(run_dir)
    
    delta, P, diag = read_p_delta_3d(run_dir)
    
    peak_delta = max(delta) if delta else 0.0
    peak_P = max(P) if P else 0.0
    
    summary = {
        "run_dir": str(run_dir),
        "n_steps": len(delta),
        "delta_max_mm": peak_delta,
        "P_max_kN": peak_P,
        "peak_delta_mm": peak_delta,  # kept for GUI compatibility
        "peak_P_kN": peak_P,          # kept for GUI compatibility
        "mode": "3D",
    }
    
    # Reactions at max load
    if delta and P:
        idx_max = P.index(max(P))
        times = list(range(len(delta)))
        RL, RM, RR = read_reactions_3d(run_dir, times)
        if idx_max < len(RL):
            summary["R_L_kN"] = RL[idx_max]
            summary["R_M_kN"] = RM[idx_max]
            summary["R_R_kN"] = RR[idx_max]
    
    # 3D specific: read force and moment reactions
    force_reac = read_force_reactions_3d(run_dir)
    moment_reac = read_moment_reactions_3d(run_dir)
    
    if force_reac.get("supports"):
        summary["force_reactions"] = force_reac["supports"]
    if moment_reac.get("supports"):
        summary["moment_reactions"] = moment_reac["supports"]
    
    return summary


def _first_idx_abs_ge(values: list[float], limit: float) -> int | None:
    """Return first index where abs(values[i]) >= limit (None if never)."""
    if not values:
        return None
    for i, v in enumerate(values):
        try:
            if abs(float(v)) >= limit:
                return i
        except Exception:
            continue
    return None


def _first_idx_le(values: list[float], limit: float) -> int | None:
    """Return first index where values[i] <= limit (None if never)."""
    if not values:
        return None
    for i, v in enumerate(values):
        try:
            if float(v) <= limit:
                return i
        except Exception:
            continue
    return None


def extract_failure_sequence_3d(run_dir, params=None):
    """
    Return a compact, step-based event sequence from a 3D run directory.

    Notes:
    - Indices refer to recorder rows (time steps).
    - "Failure" is defined as the earliest of: plate rupture, bolt first-row shear-slip limit,
      concrete crushing, rebar rupture, or (optionally) plate local buckling threshold.
    """
    run_dir = Path(run_dir)

    if params is None:
        params_path = run_dir / "params.json"
        params = json.loads(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}

    plate = (params.get("analysis", {}) or {}).get("plate", {}) or {}
    conn = (params.get("analysis", {}) or {}).get("connection", {}) or {}

    # --- Thresholds (defaults can be overridden in params) ---
    eps_y_rebar = float(conn.get("eps_y_rebar", 0.0025))   # typical
    eps_u_rebar = float(conn.get("eps_u_rebar", 0.06))     # typical
    eps_cu = float(conn.get("eps_cu_conc", -0.0035))       # crushing (negative)

    fy_plate = float(plate.get("fy_plate", 355.0))
    Es_plate = float(plate.get("Es_plate", 200000.0))
    eps_y_plate = fy_plate / Es_plate if Es_plate > 0 else 0.0
    eps_u_plate = float(plate.get("eps_u_plate", 0.15))

    bolt_slip_limit_mm = float(conn.get("bolt_slip_limit_mm", conn.get("bolt_shear_slip_limit_mm", 4.0)))

    # --- Read curves ---
    d_mm, P_kN, _ = read_p_delta_3d(run_dir)
    ss = read_stress_strain_3d(run_dir)
    bolt = read_bolt_slip_3d(run_dir)

    # Helper to safely get a strain series
    def _strain_series(key):
        if key not in ss:
            return []
        return ss[key].get("strain", []) or []

    # Consolidated gauges (worst of L/R already selected by read_stress_strain_3d)
    eps_hog_rebar = _strain_series("rebar_top_hog")
    eps_sag_rebar = _strain_series("rebar_bot_sag")
    eps_hog_conc = _strain_series("conc_bot_hog")
    eps_sag_conc = _strain_series("conc_top_sag")

    eps_plate_top = _strain_series("plate_mid_top")
    eps_plate_bot = _strain_series("plate_mid_bot")

    # --- Align lengths ---
    n = min(
        len(d_mm), len(P_kN),
        len(eps_plate_top) or 10**9, len(eps_plate_bot) or 10**9,
        len(eps_hog_rebar) or 10**9, len(eps_sag_rebar) or 10**9,
        len(eps_hog_conc) or 10**9, len(eps_sag_conc) or 10**9,
        len(bolt.get("slip_mm", [])) or 10**9,
    )
    if n == 10**9:
        n = min(len(d_mm), len(P_kN))

    d_mm = d_mm[:n]
    P_kN = P_kN[:n]

    eps_plate_top = eps_plate_top[:n] if eps_plate_top else [0.0] * n
    eps_plate_bot = eps_plate_bot[:n] if eps_plate_bot else [0.0] * n
    eps_hog_rebar = eps_hog_rebar[:n] if eps_hog_rebar else [0.0] * n
    eps_sag_rebar = eps_sag_rebar[:n] if eps_sag_rebar else [0.0] * n
    eps_hog_conc = eps_hog_conc[:n] if eps_hog_conc else [0.0] * n
    eps_sag_conc = eps_sag_conc[:n] if eps_sag_conc else [0.0] * n

    bolt_slip = (bolt.get("slip_mm", []) or [])[:n] if bolt else [0.0] * n

    # Derived plate tension/compression histories
    plate_tension = [max(et, eb) for et, eb in zip(eps_plate_top, eps_plate_bot)]
    plate_comp_abs = [max(0.0, -min(et, eb)) for et, eb in zip(eps_plate_top, eps_plate_bot)]

    # Event index helper
    def _first_idx(cond_list):
        for i, ok in enumerate(cond_list):
            if ok:
                return i
        return None

    # --- Yield indices ---
    idx_hog_y = _first_idx([abs(e) >= eps_y_rebar for e in eps_hog_rebar])
    idx_sag_y = _first_idx([abs(e) >= eps_y_rebar for e in eps_sag_rebar])
    idx_plate_y = _first_idx([abs(e) >= eps_y_plate for e in plate_tension])

    # First yield
    yield_candidates = [(idx_hog_y, "HOGGING"), (idx_sag_y, "SAGGING"), (idx_plate_y, "PLATE")]
    yield_candidates = [(i, s) for i, s in yield_candidates if i is not None]
    if yield_candidates:
        idx_first_y, first_loc = min(yield_candidates, key=lambda t: t[0])
    else:
        idx_first_y, first_loc = (None, "NONE")

    # --- Severe limit states ---
    idx_rupture_plate = _first_idx([e >= eps_u_plate for e in plate_tension])
    idx_rupture_rebar = _first_idx([max(abs(eh), abs(es)) >= eps_u_rebar for eh, es in zip(eps_hog_rebar, eps_sag_rebar)])

    # Concrete crushing: use the most negative (compressive) among hog/sag concrete gauges
    conc_min = [min(eh, es) for eh, es in zip(eps_hog_conc, eps_sag_conc)]
    idx_crush_conc = _first_idx([e <= eps_cu for e in conc_min])

    # Bolt first-row shear-slip
    idx_bolt = _first_idx([s >= bolt_slip_limit_mm for s in bolt_slip])

    # --- Optional local buckling (EC3-style) ---
    lb_cfg = plate.get("local_buckling", {}) or {}
    if isinstance(lb_cfg, bool):
        lb_mode = "on" if lb_cfg else "off"
        k_sigma = 4.0
        nu = 0.3
        b_eff = float(plate.get("bp", 1.0))
    elif isinstance(lb_cfg, dict):
        lb_mode = str(lb_cfg.get("mode", "auto")).lower()
        k_sigma = float(lb_cfg.get("k_sigma", 4.0))
        nu = float(lb_cfg.get("nu", 0.3))
        b_eff = float(lb_cfg.get("b_eff", plate.get("bp", 1.0)))
    else:
        lb_mode = "auto"
        k_sigma = 4.0
        nu = 0.3
        b_eff = float(plate.get("bp", 1.0))

    t_top = float(plate.get("t_top", plate.get("t_plate_top", 0.0)))
    b_eff = max(float(b_eff), 1e-9)

    sigma_cr = None
    lambda_p = None
    rho = None
    eps_buckling = None
    lb_active = False
    if t_top > 0 and Es_plate > 0:
        sigma_cr = k_sigma * (math.pi**2 * Es_plate) / (12.0 * (1.0 - nu**2)) * (t_top / b_eff) ** 2
        lambda_p = math.sqrt(max(fy_plate, 1e-9) / max(sigma_cr, 1e-9))
        buckling_expected = lambda_p > 0.673
        lb_active = (lb_mode in ("on", "true", "1", "yes")) or (lb_mode == "auto" and buckling_expected)
        if lb_active:
            rho = (lambda_p - 0.22) / (lambda_p**2)
            rho = max(0.0, min(1.0, rho))
            f_buck = rho * fy_plate
            eps_buckling = f_buck / Es_plate if Es_plate > 0 else None

    idx_buckling_plate = None
    if lb_active and eps_buckling and eps_buckling > 0:
        idx_buckling_plate = _first_idx([c >= eps_buckling for c in plate_comp_abs])

    # --- Failure index & mode (earliest severe event) ---
    severe = [
        ("PLATE_RUPTURE_DETECTED", idx_rupture_plate),
        ("BOLT_SHEAR_FIRST_ROW", idx_bolt),
        ("CONCRETE_CRUSHING", idx_crush_conc),
        ("REBAR_RUPTURE", idx_rupture_rebar),
        ("LOCAL_BUCKLING_OF_PLATE", idx_buckling_plate),
    ]
    severe = [(m, i) for m, i in severe if i is not None]
    if severe:
        failure_mode, idx_fail = min(severe, key=lambda t: t[1])
    else:
        # fallback: if any yielding occurred, call it ductile; otherwise elastic
        if idx_first_y is not None:
            failure_mode, idx_fail = ("DUCTILE_YIELDING", n - 1 if n > 0 else None)
        else:
            failure_mode, idx_fail = ("ELASTIC", n - 1 if n > 0 else None)

    # --- Ductility (based on displacement at first yield vs failure) ---
    if idx_first_y is not None and idx_first_y < n and d_mm[idx_first_y] != 0:
        yield_disp = abs(d_mm[idx_first_y])
    else:
        yield_disp = None

    failure_disp = abs(d_mm[idx_fail]) if idx_fail is not None and idx_fail < n else None

    if yield_disp and failure_disp is not None and yield_disp > 1e-12:
        ductility_ratio = float(failure_disp / yield_disp)
        ductility_delta = float(failure_disp - yield_disp)
    else:
        ductility_ratio = None
        ductility_delta = None

    # --- Redistribution / balance indices (lightweight, curve-based) ---
    redistribution_index = None
    if idx_hog_y is not None and idx_sag_y is not None:
        # Positive means sagging yields after hogging (redistribution occurred)
        redistribution_index = float((idx_sag_y - idx_hog_y) / max(idx_hog_y + 1, 1))

    balance_index = None
    if idx_hog_y is not None and idx_sag_y is not None:
        balance_index = float(abs(idx_hog_y - idx_sag_y) / max(min(idx_hog_y, idx_sag_y) + 1, 1))

    full_mechanism = bool(idx_hog_y is not None and idx_sag_y is not None and idx_hog_y < idx_fail and idx_sag_y < idx_fail)

    return {
        "First_Yield_Loc": first_loc,
        "Yield_Index_Hog": idx_hog_y,
        "Yield_Index_Sag": idx_sag_y,
        "First_Yield_Index": idx_first_y,
        "Failure_Mode": failure_mode,
        "Failure_Index": idx_fail,
        "Yield_Disp_mm": yield_disp,
        "Failure_Disp_mm": failure_disp,
        "Ductility_Ratio": ductility_ratio,
        "Ductility_Delta_mm": ductility_delta,
        "Full_Mechanism": full_mechanism,
        "Redistribution_Index": redistribution_index,
        "Balance_Index": balance_index,
        "eps_y_rebar": eps_y_rebar,
        "eps_y_plate": eps_y_plate,
        "eps_u_plate": eps_u_plate,
        "eps_u_rebar": eps_u_rebar,
        "eps_cu": eps_cu,
        "bolt_slip_limit_mm": bolt_slip_limit_mm,
        # Added (buckling)
        "Buckling_Active": bool(lb_active),
        "Buckling_Index_Plate": idx_buckling_plate,
        "eps_buckling": eps_buckling,
        "lambda_p": lambda_p,
        "rho": rho,
        "sigma_cr": sigma_cr,
    }



def summarize_3d_advanced(run_dir: str | Path, params: dict | None = None) -> dict:
    """Summary for AI / research export (adds failure sequence + key extrema)."""
    run_dir = Path(run_dir)

    base = summarize_3d(run_dir)
    delta_mm, P_kN, _ = read_p_delta_3d(run_dir)
    ss = read_stress_strain_3d(run_dir)
    bolt = read_bolt_slip_3d(run_dir)
    seq = extract_failure_sequence_3d(run_dir, params=params, stress_strain=ss, delta_mm=delta_mm, bolt_slip_mm=bolt)

    # extrema for convenience
    plate_peak = max([abs(x) for x in ss.get("plate_mid", {}).get("strain", [])] or [0.0])
    rebar_hog_peak = max([abs(x) for x in ss.get("rebar_top_hog", {}).get("strain", [])] or [0.0])
    rebar_sag_peak = max([abs(x) for x in ss.get("rebar_bot_sag", {}).get("strain", [])] or [0.0])
    conc_min = min(ss.get("conc_bot_hog", {}).get("strain", []) or [0.0])
    bolt_peak = max([abs(x) for x in bolt] or [0.0])

    advanced = dict(base)
    advanced.update({
        "timeline_data": seq,
        "plate_peak_strain": plate_peak,
        "rebar_top_hog_peak_strain": rebar_hog_peak,
        "rebar_bot_sag_peak_strain": rebar_sag_peak,
        "conc_bot_hog_min_strain": conc_min,
        "bolt_peak_slip_mm": bolt_peak,
        "P_series_kN": P_kN,
        "delta_series_mm": delta_mm,
    })

    return advanced
