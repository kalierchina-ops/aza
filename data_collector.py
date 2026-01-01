"""AI-ready dataset builder (3D forensic features).

This module scans the `results/` folder, reads each run's:
  - meta.json (inputs/context)
  - result_summary.json (if available)
  - OpenSees recorder outputs (fallback)

and exports a single CSV that can be used to train multi-output models:
  - Initiator (Hogging vs Sagging)
  - Redistribution_Index
  - Ductility (ratio + delta)
  - Failure_Mode

No third-party dependencies are required.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _get(d: dict, path: str, default: Any = None) -> Any:
    """Safe nested-get using dot-separated path."""
    cur: Any = d
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _flatten_timeline(tl: dict | None) -> dict:
    if not isinstance(tl, dict):
        return {}
    out = {}
    for k, v in tl.items():
        if isinstance(v, (str, int, float)) or v is None:
            out[f"timeline.{k}"] = v
    return out


def build_ai_dataset(results_root: str | Path = "results", out_csv: str | Path = "comprehensive_ai_db.csv") -> Path:
    """Build a single CSV dataset from all `run_*` folders under `results_root`."""
    from opensees.post_3d import summarize_3d_advanced  # local import to keep module light

    results_root = Path(results_root)
    out_csv = Path(out_csv)

    rows: list[dict[str, Any]] = []

    for run_dir in sorted(results_root.glob("run_*")):
        if not run_dir.is_dir():
            continue

        meta = _load_json(run_dir / "meta.json") or {}
        params = meta.get("params", {}) if isinstance(meta, dict) else {}

        # Prefer summary written by runner_3d (fast, stable)
        summary = _load_json(run_dir / "result_summary.json")
        if not summary:
            # Fallback: compute directly from recorder outputs
            try:
                summary = summarize_3d_advanced(run_dir)
            except Exception:
                summary = {}

        timeline = summary.get("timeline_data") if isinstance(summary, dict) else None

        entry: dict[str, Any] = {
            "run_dir": run_dir.name,

            # ------------------------
            # Context / constraints (X)
            # ------------------------
            "span_len_mm": float(_get(params, "beam.span_L", 0.0) or 0.0),
            "beam_width_mm": float(_get(params, "beam.b", 0.0) or 0.0),
            "beam_depth_mm": float(_get(params, "beam.h", 0.0) or 0.0),
            "fc_MPa": float(_get(params, "materials.fc", 0.0) or 0.0),
            "Ec_MPa": float(_get(params, "materials.Ec", 0.0) or 0.0),
            "fy_rebar_MPa": float(_get(params, "materials.fy", 0.0) or 0.0),
            "Es_rebar_MPa": float(_get(params, "materials.Es", 0.0) or 0.0),

            # ------------------------
            # Design variables (X)
            # ------------------------
            "plate_t_top_mm": float(_get(params, "plate.t_top", 0.0) or 0.0),
            "plate_t_side_mm": float(_get(params, "plate.t_side", 0.0) or 0.0),
            "plate_Lp_mm": float(_get(params, "plate.Lp", 0.0) or 0.0),
            "plate_Le_mm": float(_get(params, "plate.Le", 0.0) or 0.0),
            "web_bolt_dia_mm": float(_get(params, "connection.web_bolts.diameter", 0.0) or 0.0),
            "top_anchor_dia_mm": float(_get(params, "connection.top_anchors.diameter", 0.0) or 0.0),
        }

        # ------------------------
        # Outputs / targets (Y)
        # ------------------------
        if isinstance(summary, dict):
            entry.update({
                "status": summary.get("status"),
                "completion_ratio": summary.get("completion_ratio"),
                "peak_P_kN": summary.get("peak_P_kN"),
                "peak_delta_mm": summary.get("peak_delta_mm"),
                "failure_mode": summary.get("failure_mode"),
                "max_bolt_slip_mm": summary.get("max_bolt_slip_mm"),
                "max_plate_strain": summary.get("max_plate_strain"),
                "max_rebar_strain": summary.get("max_rebar_strain"),
                "min_conc_strain": summary.get("min_conc_strain"),
                "redistribution": summary.get("redistribution"),
                "moment_redistribution": summary.get("moment_redistribution"),
            })

        entry.update(_flatten_timeline(timeline))

        rows.append(entry)

    # Write CSV
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)

    return out_csv


def main() -> int:
    p = argparse.ArgumentParser(description="Build an AI-ready dataset from OpenSees 3D runs")
    p.add_argument("--results", default="results", help="Path to results folder (default: results)")
    p.add_argument("--out", default="comprehensive_ai_db.csv", help="Output CSV path")
    args = p.parse_args()

    out = build_ai_dataset(args.results, args.out)
    print(f"[OK] Wrote dataset: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
