# -*- coding: utf-8 -*-
"""
Plotly-based 3D viewer for BridgeJointSuite (no OpenGL required).
Generates an interactive HTML file and opens it in the default browser.

Notes:
- OpenSees uses (X=length, Y=vertical, Z=width).
- Plotly is displayed as (X=length, Y=width, Z=vertical).
"""
from __future__ import annotations

from pathlib import Path
import re
import webbrowser
from typing import Dict, List, Tuple, Optional

import numpy as np


def _safe_int(x, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def parse_connectivity(tcl_path: str | Path) -> List[Tuple[int, int]]:
    """
    Parse model.tcl and return a list of (node_i, node_j) connections.

    Captures common commands:
    - element <type> <tag> <nodeI> <nodeJ> ...
    - rigidLink <type> <master> <slave>
    - equalDOF <master> <slave> <dof...>  (treated as a link)
    """
    tcl_path = Path(tcl_path)
    if not tcl_path.exists():
        return []

    ele_re = re.compile(r"^\s*element\s+\S+\s+\S+\s+(\d+)\s+(\d+)", re.IGNORECASE)
    rlink_re = re.compile(r"^\s*rigidLink\s+\S+\s+(\d+)\s+(\d+)", re.IGNORECASE)
    eqdof_re = re.compile(r"^\s*equalDOF\s+(\d+)\s+(\d+)\s+", re.IGNORECASE)

    links: List[Tuple[int, int]] = []
    for line in tcl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = ele_re.search(line)
        if m:
            links.append((_safe_int(m.group(1)), _safe_int(m.group(2))))
            continue
        m = rlink_re.search(line)
        if m:
            links.append((_safe_int(m.group(1)), _safe_int(m.group(2))))
            continue
        m = eqdof_re.search(line)
        if m:
            links.append((_safe_int(m.group(1)), _safe_int(m.group(2))))
            continue

    # Deduplicate
    seen = set()
    out = []
    for a, b in links:
        if a <= 0 or b <= 0:
            continue
        key = (a, b) if a <= b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        out.append((a, b))
    return out


def load_nodes_and_displacements(results_dir: str | Path) -> Tuple[np.ndarray, np.ndarray, Dict[int, int], np.ndarray]:
    """
    Load:
    - NODE_COORDS.out: [nodeId, x, y, z]
    - GLOBAL_DISP.out: [time, dx1, dy1, dz1, dx2, ...]
    Returns (coords_xyz0, disps, id_to_index, times)
    """
    results_dir = Path(results_dir)
    coords_file = results_dir / "NODE_COORDS.out"
    disp_file = results_dir / "GLOBAL_DISP.out"

    if not coords_file.exists() or not disp_file.exists():
        raise FileNotFoundError("Missing NODE_COORDS.out or GLOBAL_DISP.out in results folder.")

    nodes_arr = np.loadtxt(coords_file)
    if nodes_arr.ndim == 1:
        nodes_arr = nodes_arr.reshape(1, -1)

    node_ids = nodes_arr[:, 0].astype(int)
    xyz0 = nodes_arr[:, 1:4].astype(float)
    id_to_index = {nid: i for i, nid in enumerate(node_ids.tolist())}

    disp_arr = np.loadtxt(disp_file)
    if disp_arr.ndim == 1:
        disp_arr = disp_arr.reshape(1, -1)

    times = disp_arr[:, 0]
    flat = disp_arr[:, 1:]

    n_nodes = len(node_ids)
    expected = 3 * n_nodes
    if flat.shape[1] < expected:
        raise ValueError(f"GLOBAL_DISP.out has {flat.shape[1]} columns, expected at least {expected}.")
    flat = flat[:, :expected]

    disps = flat.reshape(len(times), n_nodes, 3).astype(float)
    return xyz0, disps, id_to_index, times


def build_html(
    run_dir: str | Path,
    out_html: Optional[str | Path] = None,
    scale: float = 20.0,
    max_frames: int = 40,
) -> Path:
    """
    Build an interactive HTML viewer.

    - run_dir: results/run_xxx folder that contains model.tcl and results/
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"
    tcl_path = run_dir / "model.tcl"

    xyz0, disps, id_to_index, times = load_nodes_and_displacements(results_dir)
    links = parse_connectivity(tcl_path)

    valid_links: List[Tuple[int, int]] = []
    for a, b in links:
        if a in id_to_index and b in id_to_index:
            valid_links.append((id_to_index[a], id_to_index[b]))

    # Downsample to max_frames
    n_steps = len(times)
    stride = max(1, int(np.ceil(n_steps / max_frames)))
    step_ids = list(range(0, n_steps, stride))

    # Map OpenSees -> Plotly axes
    x0 = xyz0[:, 0]
    y0 = xyz0[:, 2]  # OpenSees Z -> Plotly Y
    z0 = xyz0[:, 1]  # OpenSees Y -> Plotly Z (vertical)

    def make_lines(x, y, z):
        lx, ly, lz = [], [], []
        for i, j in valid_links:
            lx.extend([x[i], x[j], None])
            ly.extend([y[i], y[j], None])
            lz.extend([z[i], z[j], None])
        return lx, ly, lz

    # Lazy import plotly to keep base app light
    try:
        import plotly.graph_objects as go
    except Exception as e:
        raise ImportError("Plotly is not installed. Install with: pip install plotly") from e

    # Initial frame
    d0 = disps[0] * scale
    x = x0 + d0[:, 0]
    y = y0 + d0[:, 2]
    z = z0 + d0[:, 1]
    lx, ly, lz = make_lines(x, y, z)

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode="markers",
        marker=dict(size=3, color=z, opacity=0.85),
        name="Nodes"
    ))
    fig.add_trace(go.Scatter3d(
        x=lx, y=ly, z=lz,
        mode="lines",
        line=dict(width=4),
        name="Elements"
    ))

    frames = []
    for k in step_ids:
        dk = disps[k] * scale
        xk = x0 + dk[:, 0]
        yk = y0 + dk[:, 2]
        zk = z0 + dk[:, 1]
        lxk, lyk, lzk = make_lines(xk, yk, zk)
        frames.append(go.Frame(
            data=[
                go.Scatter3d(x=xk, y=yk, z=zk),
                go.Scatter3d(x=lxk, y=lyk, z=lzk),
            ],
            name=f"fr{k}"
        ))

    fig.frames = frames

    fig.update_layout(
        title=f"3D Deformation Viewer (scale={scale}x, frames={len(frames)})",
        scene=dict(
            xaxis=dict(title="Length (X)"),
            yaxis=dict(title="Width (Z)"),
            zaxis=dict(title="Vertical (Y)"),
            aspectmode="data",
        ),
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "buttons": [
                {"label": "Play", "method": "animate",
                 "args": [None, {"frame": {"duration": 60, "redraw": True}, "fromcurrent": True}]},
                {"label": "Pause", "method": "animate",
                 "args": [[None], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]},
            ],
            "direction": "left",
            "x": 0.05,
            "y": 0.0,
        }],
        sliders=[{
            "steps": [
                {"args": [[f"fr{k}"], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                 "label": str(k), "method": "animate"}
                for k in step_ids
            ],
            "x": 0.1,
            "len": 0.9,
        }],
    )

    if out_html is None:
        out_html = run_dir / "interactive_view.html"
    out_html = Path(out_html)
    fig.write_html(str(out_html))
    return out_html


def open_html(html_path: str | Path) -> None:
    webbrowser.open(Path(html_path).resolve().as_uri())


def build_and_open(run_dir: str | Path, scale: float = 20.0, max_frames: int = 40) -> Path:
    html = build_html(run_dir, scale=scale, max_frames=max_frames)
    open_html(html)
    return html
