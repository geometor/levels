"""Export 4 ancestor-traced SVG plates for Level 2 & Level 3 discoveries.

Generates into ``docsrc/_static/l3_wonders/``:
1. ``l3_pentagons_ancestors.svg`` — all 96 axial pentagons & 4 decagons + Seed A (C26) DAG proof.
2. ``l3_iconic_circles_ngons.svg`` — C0 (24-gon), C13 (15-gon), C26 (10-gon/5-gon) with ancestors.
3. ``l3_descartes_soddy_kisses.svg`` — all 8 exact Descartes 4-circle kisses + Seed B quad DAG.
4. ``l3_proportional_spectrum.svg`` — L2 vs L3 exact proportions, null controls & near-misses.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable
from html import escape
from pathlib import Path

import numpy as np
import sympy as sp

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels import build_level  # noqa: E402

_LBL_BG = 'stroke="#090d16" stroke-width="3.6" paint-order="stroke"'
_SEED_IDS = {"A", "B"}
_VESICA_IDS = {"A", "B", "C", "D", "E", "F"}


def _load_context() -> dict[str, object]:
    """Load Level 2 model, Level 3 signatures, and raw symbolic definitions once."""
    runs = _REPO / "runs"
    sigs = np.load(runs / "l3_structures_sigs.npz")
    struct = json.loads((runs / "l3_structures.json").read_text(encoding="utf-8"))
    m2 = build_level(2)

    l2_xy: dict[str, tuple[float, float]] = {}
    l2_by_id: dict[str, object] = {}
    for el in (*m2.points, *m2.lines, *m2.circles):
        eid = m2[el].ID
        l2_by_id[eid] = el
        if isinstance(el, sp.Point2D):
            l2_xy[eid] = (float(el.x.evalf()), float(el.y.evalf()))

    id_list = list(l2_xy.keys())
    arr = np.asarray([l2_xy[k] for k in id_list], dtype=np.float64)

    l2_lines_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    for ln in m2.lines:
        lid = m2[ln].ID
        l2_lines_xy[lid] = (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        )

    l2_circs_xy: dict[str, tuple[float, float, float]] = {}
    for c in m2.circles:
        cid = m2[c].ID
        l2_circs_xy[cid] = (
            float(c.center.x.evalf()),
            float(c.center.y.evalf()),
            float(c.radius.evalf()),
        )

    return {
        "m2": m2,
        "lsigs": sigs["lsigs"],
        "csigs": sigs["csigs"],
        "lines_s": struct["lines"],
        "circles_s": struct["circles"],
        "l2_xy": l2_xy,
        "l2_by_id": l2_by_id,
        "l2_lines_xy": l2_lines_xy,
        "l2_circs_xy": l2_circs_xy,
        "id_list": id_list,
        "arr": arr,
    }


def _match_l2_id(ctx: dict[str, object], x: float, y: float) -> str | None:
    arr: np.ndarray = ctx["arr"]  # type: ignore[assignment]
    ids: list[str] = ctx["id_list"]  # type: ignore[assignment]
    ds = np.hypot(arr[:, 0] - x, arr[:, 1] - y)
    bi = int(np.argmin(ds))
    return ids[bi] if ds[bi] < 1e-8 else None


def _trace_l2_ancestors(
    ctx: dict[str, object], seed_point_ids: set[str]
) -> tuple[set[str], set[str], set[str]]:
    """Recursively collect all Level-2 ancestor ``(pts, lines, circles)`` back to A, B."""
    m2 = ctx["m2"]
    l2_by_id: dict[str, object] = ctx["l2_by_id"]  # type: ignore[assignment]
    l2_xy: dict[str, tuple[float, float]] = ctx["l2_xy"]  # type: ignore[assignment]
    l2_lines: dict[str, object] = ctx["l2_lines_xy"]  # type: ignore[assignment]
    l2_circs: dict[str, object] = ctx["l2_circs_xy"]  # type: ignore[assignment]

    pts_out: set[str] = set()
    lines_out: set[str] = set()
    circs_out: set[str] = set()
    visited: set[str] = set()
    stack = list(seed_point_ids)

    while stack:
        eid = stack.pop()
        if eid in visited:
            continue
        visited.add(eid)
        if eid in l2_xy:
            pts_out.add(eid)
        elif eid in l2_lines:
            lines_out.add(eid)
        elif eid in l2_circs:
            circs_out.add(eid)
        el = l2_by_id.get(eid)
        if el is None:
            continue
        parents = getattr(m2[el], "parents", None) or {}
        iter_p = parents.keys() if isinstance(parents, dict) else parents
        for par in iter_p:
            if par in m2:
                stack.append(m2[par].ID)
    return pts_out, lines_out, circs_out


def _svg_line_ext(
    parts: list[str],
    p1: tuple[float, float],
    p2: tuple[float, float],
    tx_fn: Callable[[float], float],
    ty_fn: Callable[[float], float],
    stroke: str,
    width: float,
    opacity: float,
    dash: str = "",
    span: float = 40.0,
) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    nm = math.hypot(dx, dy)
    if nm < 1e-12:
        return
    ux, uy = dx / nm, dy / nm
    mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
    d_attr = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<line x1="{tx_fn(mx - ux * span):.2f}" y1="{ty_fn(my - uy * span):.2f}" '
        f'x2="{tx_fn(mx + ux * span):.2f}" y2="{ty_fn(my + uy * span):.2f}" '
        f'stroke="{stroke}" stroke-width="{width:.2f}" stroke-opacity="{opacity:.2f}"{d_attr}/>'
    )


def _draw_l1_vesica(
    parts: list[str],
    tx_fn: Callable[[float], float],
    ty_fn: Callable[[float], float],
    scale: float,
    op: float = 0.65,
) -> None:
    for gx in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{tx_fn(gx):.2f}" cy="{ty_fn(0.0):.2f}" r="{scale:.2f}" '
            f'fill="none" stroke="#ff4dff" stroke-width="1.9" stroke-opacity="{op:.2f}"/>'
        )


def _draw_ngon_trace(
    ctx: dict[str, object],
    cid: int,
    n: int,
    phase_deg: float,
) -> tuple[list[tuple[float, float]], list[int], set[str]]:
    """Find polygon vertices, minimal L3 line indices, and L2 defining point IDs."""
    lsigs: np.ndarray = ctx["lsigs"]  # type: ignore[assignment]
    csigs: np.ndarray = ctx["csigs"]  # type: ignore[assignment]
    lines_s: list[str] = ctx["lines_s"]  # type: ignore[assignment]

    cx, cy, r = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
    a, b, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]
    norm = np.hypot(a, b)
    verts: list[tuple[float, float]] = []
    lids: list[int] = []
    seen_l: set[int] = set()
    l2_seeds: set[str] = set()

    c_id = _match_l2_id(ctx, cx, cy)
    if c_id:
        l2_seeds.add(c_id)

    for k in range(n):
        ang = math.radians(phase_deg + k * 360.0 / n)
        vx, vy = cx + r * math.cos(ang), cy + r * math.sin(ang)
        verts.append((vx, vy))
        dists = np.abs(a * vx + b * vy + c) / norm
        hits = np.flatnonzero(dists < 1e-9)
        if len(hits) == 0:
            continue
        lid = int(hits[0])
        if lid not in seen_l:
            seen_l.add(lid)
            lids.append(lid)
            ln = sp.sympify(lines_s[lid])
            for pt in (ln.p1, ln.p2):
                pid = _match_l2_id(ctx, float(pt.x.evalf()), float(pt.y.evalf()))
                if pid:
                    l2_seeds.add(pid)
    return verts, lids, l2_seeds


def _render_ancestor_dag_layers(
    ctx: dict[str, object],
    parts: list[str],
    l2_seeds: set[str],
    l3_lids: list[int],
    tx_fn: Callable[[float], float],
    ty_fn: Callable[[float], float],
    scale: float,
    *,
    show_l2_labels: bool = True,
    max_label_dist: float = 4.2,
    cx_w: float = 0.0,
    cy_w: float = 0.0,
    label_filter: set[str] | None = None,
) -> tuple[int, int, int]:
    """Render Layers 1-3 (magenta L1, violet L2 DAG, cyan L3 cutting lines) and return counts."""
    l2_xy: dict[str, tuple[float, float]] = ctx["l2_xy"]  # type: ignore[assignment]
    l2_lines_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = ctx[
        "l2_lines_xy"
    ]  # type: ignore[assignment]
    l2_circs_xy: dict[str, tuple[float, float, float]] = ctx[
        "l2_circs_xy"
    ]  # type: ignore[assignment]
    lsigs: np.ndarray = ctx["lsigs"]  # type: ignore[assignment]

    anc_pts, anc_lines, anc_circs = _trace_l2_ancestors(ctx, l2_seeds)

    # Layer 2: Violet recursive Level-2 ancestor circles and lines
    for cid_l2 in sorted(anc_circs):
        ccx, ccy, cr = l2_circs_xy[cid_l2]
        if cid_l2 in {"( A B )", "( B A )"}:
            continue
        parts.append(
            f'<circle cx="{tx_fn(ccx):.2f}" cy="{ty_fn(ccy):.2f}" r="{cr * scale:.2f}" '
            'fill="none" stroke="#8b5cf6" stroke-width="1.0" stroke-opacity="0.30"/>'
        )
    for lid_l2 in sorted(anc_lines):
        p1, p2 = l2_lines_xy[lid_l2]
        _svg_line_ext(parts, p1, p2, tx_fn, ty_fn, "#a78bfa", 1.0, 0.28)

    # Layer 1: Magenta Level-1 Vesica
    _draw_l1_vesica(parts, tx_fn, ty_fn, scale, op=0.68)

    # Layer 3: Exact minimal Level-3 cutting lines (teal/cyan)
    for lid in l3_lids:
        a_v, b_v, c_v = float(lsigs[lid, 0]), float(lsigs[lid, 1]), float(lsigs[lid, 2])
        n2 = a_v * a_v + b_v * b_v
        if n2 < 1e-30:
            continue
        nm = math.sqrt(n2)
        p0 = (-a_v * c_v / n2, -b_v * c_v / n2)
        p1 = (p0[0] - b_v / nm, p0[1] + a_v / nm)
        _svg_line_ext(parts, p0, p1, tx_fn, ty_fn, "#00f5d4", 1.35, 0.62, span=14.0)

    # Layer 2 dots + labels (direct defining pts highlighted brighter than indirect ancestors)
    for pid in sorted(anc_pts):
        px, py = l2_xy[pid]
        is_direct = pid in l2_seeds
        is_seed = pid in _SEED_IDS
        if is_seed:
            col, rad = "#ff4dff", 5.2
        elif is_direct:
            col, rad = "#c4b5fd", 4.6
        else:
            col, rad = "#7c3aed", 2.8
        parts.append(
            f'<circle cx="{tx_fn(px):.2f}" cy="{ty_fn(py):.2f}" r="{rad:.1f}" '
            f'fill="{col}" stroke="#05070c" stroke-width="1.2"/>'
        )
        if show_l2_labels and (is_direct or is_seed):
            if label_filter is not None and pid not in label_filter:
                continue
            if math.hypot(px - cx_w, py - cy_w) <= max_label_dist:
                off_x, off_y = 7.0, -6.0
                if pid == "K4":
                    off_x, off_y = -24.0, -8.0
                parts.append(
                    f'<text x="{tx_fn(px) + off_x:.1f}" y="{ty_fn(py) + off_y:.1f}" '
                    f'fill="{col}" font-family="monospace" font-size="11" '
                    f'font-weight="bold" {_LBL_BG}>{escape(pid)}</text>'
                )
    return len(anc_pts), len(anc_lines), len(anc_circs)


def export_pentagons_ancestors_svg(ctx: dict[str, object], out_path: Path) -> Path:
    """Export all 96 axial pentagons & 4 decagons + complete Seed A (C26) ancestor proof."""
    lsigs: np.ndarray = ctx["lsigs"]  # type: ignore[assignment]
    csigs: np.ndarray = ctx["csigs"]  # type: ignore[assignment]
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    c36, c72 = phi / 2.0, 1.0 / (2.0 * phi)

    vert_x = -lsigs[np.abs(lsigs[:, 1]) < 1e-10, 2] / lsigs[np.abs(lsigs[:, 1]) < 1e-10, 0]
    horiz_y = -lsigs[np.abs(lsigs[:, 0]) < 1e-10, 2] / lsigs[np.abs(lsigs[:, 0]) < 1e-10, 1]

    pentagons: list[tuple[str, float, float, float, float]] = []
    decagons: list[tuple[float, float, float]] = []
    for cid in range(len(csigs)):
        cx_i, cy_i, r_i = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
        for sgn in (1.0, -1.0):
            if (
                np.min(np.abs(vert_x - (cx_i + sgn * r_i * c72))) < 1e-9
                and np.min(np.abs(vert_x - (cx_i - sgn * r_i * c36))) < 1e-9
                and np.min(np.abs(horiz_y - cy_i)) < 1e-9
            ):
                pentagons.append(("H", cx_i, cy_i, r_i, sgn))
            if (
                np.min(np.abs(horiz_y - (cy_i + sgn * r_i * c72))) < 1e-9
                and np.min(np.abs(horiz_y - (cy_i - sgn * r_i * c36))) < 1e-9
                and np.min(np.abs(vert_x - cx_i)) < 1e-9
            ):
                pentagons.append(("V", cx_i, cy_i, r_i, sgn))
        if (
            np.min(np.abs(vert_x - (cx_i + r_i * c72))) < 1e-9
            and np.min(np.abs(vert_x - (cx_i - r_i * c72))) < 1e-9
            and np.min(np.abs(vert_x - (cx_i + r_i * c36))) < 1e-9
            and np.min(np.abs(vert_x - (cx_i - r_i * c36))) < 1e-9
            and np.min(np.abs(horiz_y - cy_i)) < 1e-9
        ):
            decagons.append((cx_i, cy_i, r_i))

    w, h = 1500, 720
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        "<defs>",
        '<clipPath id="pa-left"><rect x="24" y="122" width="706" height="492"/></clipPath>',
        '<clipPath id="pa-right"><rect x="758" y="122" width="718" height="492"/></clipPath>',
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
        f'<text x="{w // 2}" y="34" fill="#f8f9fa" font-family="monospace" '
        'font-size="21" font-weight="bold" text-anchor="middle">'
        "Pentagons &amp; Decagons Awaken in Level 3 (0 in Level 2)</text>",
        f'<text x="{w // 2}" y="58" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        f"Pure axial L3 lines alone carve {len(pentagons)} exact pentagons &amp; "
        f"{len(decagons)} exact decagons  ·  depth-2 radical √(10 − 2√5)</text>",
        '<rect x="24" y="82" width="706" height="614" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        '<rect x="758" y="82" width="718" height="614" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        f'<text x="46" y="112" fill="#ffd166" font-family="monospace" '
        f'font-size="14.5" font-weight="bold">'
        f"I. All {len(pentagons)} Exact Axial Pentagons &amp; {len(decagons)} Decagons</text>",
        '<text x="780" y="112" fill="#ffd166" font-family="monospace" '
        'font-size="14.5" font-weight="bold">'
        "II. Complete Ancestor Proof · Seed A Pentagon (C26, R = √3)</text>",
    ]

    # --- Left Panel: all 96 pentagons + 4 decagons ---
    l_cx, l_cy, l_sc = 377.0, 368.0, 40.5
    parts.append('<g clip-path="url(#pa-left)">')
    for cx_i, cy_i, r_i in decagons:
        parts.append(
            f'<circle cx="{l_cx + cx_i * l_sc:.1f}" cy="{l_cy - cy_i * l_sc:.1f}" '
            f'r="{r_i * l_sc:.1f}" fill="none" stroke="#4cc9f0" stroke-width="1.2" '
            'stroke-opacity="0.48"/>'
        )
        dpts = [
            f"{l_cx + (cx_i + r_i * math.cos(k * math.pi / 5.0)) * l_sc:.1f},"
            f"{l_cy - (cy_i + r_i * math.sin(k * math.pi / 5.0)) * l_sc:.1f}"
            for k in range(10)
        ]
        parts.append(
            f'<polygon points="{" ".join(dpts)}" fill="#4cc9f0" fill-opacity="0.06" '
            'stroke="#4cc9f0" stroke-width="1.7" stroke-opacity="0.82"/>'
        )

    for ori, cx_i, cy_i, r_i, sgn in pentagons:
        base_a = 0.0 if (ori == "H" and sgn > 0) else math.pi
        if ori == "V":
            base_a = math.pi * 0.5 if sgn > 0 else -math.pi * 0.5
        ppts = [
            f"{l_cx + (cx_i + r_i * math.cos(base_a + k * 2.0 * math.pi / 5.0)) * l_sc:.1f},"
            f"{l_cy - (cy_i + r_i * math.sin(base_a + k * 2.0 * math.pi / 5.0)) * l_sc:.1f}"
            for k in range(5)
        ]
        parts.append(
            f'<polygon points="{" ".join(ppts)}" fill="none" stroke="#ffd166" '
            'stroke-width="1.0" stroke-opacity="0.28"/>'
        )

    _draw_l1_vesica(
        parts, lambda x: l_cx + x * l_sc, lambda y: l_cy - y * l_sc, l_sc, op=0.88
    )
    for gx, lbl in ((-0.5, "A"), (0.5, "B")):
        parts.append(
            f'<circle cx="{l_cx + gx * l_sc:.1f}" cy="{l_cy:.1f}" r="4.2" fill="#ff4dff"/>'
        )
        parts.append(
            f'<text x="{l_cx + gx * l_sc:.1f}" y="{l_cy + 18:.1f}" fill="#ff7aff" '
            f'font-family="monospace" font-size="11" font-weight="bold" text-anchor="middle" '
            f'{_LBL_BG}>{lbl}</text>'
        )
    parts.append("</g>")
    parts.extend(
        [
            '<rect x="46" y="624" width="662" height="56" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>',
            '<text x="377" y="648" fill="#ffd166" font-family="monospace" '
            'font-size="12" font-weight="bold" text-anchor="middle">'
            "Gold: 96 exact axial pentagons  ·  Cyan: 4 exact decagons (C619, C620, C1013, C1242)"
            "</text>",
            '<text x="377" y="667" fill="#94a3b8" font-family="monospace" '
            'font-size="11" text-anchor="middle">'
            "Magenta: Level-1 Vesica seeds A, B  ·  Level 2 contained 0 pentagons &amp; 0 decagons"
            "</text>",
        ]
    )

    # --- Right Panel: Full 4-layer ancestor proof for C26 (Seed A, R=sqrt(3)) 5-gon ---
    verts, lids, l2_seeds = _draw_ngon_trace(ctx, 26, 5, 90.0)
    r_cx_w, r_cy_w, r_sc = -0.5, 0.0, 108.0
    r_vx, r_vy = 1117.0, 368.0

    def rtx(x: float) -> float:
        return r_vx + (x - r_cx_w) * r_sc

    def rty(y: float) -> float:
        return r_vy - (y - r_cy_w) * r_sc

    parts.append('<g clip-path="url(#pa-right)">')
    n_ap, n_al, n_ac = _render_ancestor_dag_layers(
        ctx, parts, l2_seeds, lids, rtx, rty, r_sc,
        cx_w=r_cx_w, cy_w=r_cy_w, max_label_dist=4.5,
    )
    # Host circle C26
    parts.append(
        f'<circle cx="{rtx(-0.5):.2f}" cy="{rty(0.0):.2f}" r="{math.sqrt(3.0) * r_sc:.2f}" '
        'fill="#00f5d4" fill-opacity="0.05" stroke="#00f5d4" stroke-width="2.4"/>'
    )
    # Pentagram star (connecting k -> k+2 mod 5) + Pentagon rim
    star_idx = [0, 2, 4, 1, 3]
    s_pts = " ".join(f"{rtx(verts[i][0]):.2f},{rty(verts[i][1]):.2f}" for i in star_idx)
    p_pts = " ".join(f"{rtx(vx):.2f},{rty(vy):.2f}" for vx, vy in verts)
    parts.append(
        f'<polygon points="{p_pts}" fill="#ffd166" fill-opacity="0.11" '
        'stroke="#ffd166" stroke-width="3.0"/>'
    )
    parts.append(
        f'<polygon points="{s_pts}" fill="none" stroke="#f77f00" '
        'stroke-width="2.0" stroke-opacity="0.90"/>'
    )
    for k, (vx, vy) in enumerate(verts):
        parts.append(
            f'<circle cx="{rtx(vx):.2f}" cy="{rty(vy):.2f}" r="5.5" fill="#f8f9fa" '
            'stroke="#05070c" stroke-width="1.5"/>'
        )
        ang = math.radians(90.0 + k * 72.0)
        parts.append(
            f'<text x="{rtx(vx) + 16 * math.cos(ang):.1f}" '
            f'y="{rty(vy) - 16 * math.sin(ang) + 4:.1f}" fill="#ffd166" '
            f'font-family="monospace" font-size="12" font-weight="bold" text-anchor="middle" '
            f'{_LBL_BG}>V{k + 1}</text>'
        )
    parts.append("</g>")
    parts.extend(
        [
            '<rect x="780" y="624" width="674" height="56" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>',
            f'<text x="1117" y="648" fill="#00f5d4" font-family="monospace" '
            f'font-size="12" font-weight="bold" text-anchor="middle">'
            f"3 minimal L3 lines (cyan)  ·  6 L2 defining pts: "
            f"{', '.join(sorted(l2_seeds - {'A'}))}</text>",
            f'<text x="1117" y="667" fill="#cbd5e1" font-family="monospace" '
            f'font-size="11" text-anchor="middle">'
            f"Full recursive DAG to A, B: {n_ap} L2 pts · {n_al} L2 lines · "
            f"{n_ac} L2 circles (violet)</text>",
        ]
    )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_iconic_circles_ngons_svg(ctx: dict[str, object], out_path: Path) -> Path:
    """Export 3-panel ancestor-traced SVG of C0 (24-gon), C13 (15-gon), and C26 (10-gon)."""
    csigs: np.ndarray = ctx["csigs"]  # type: ignore[assignment]
    specs = [
        (0, 24, 0.0, "I. C0 · Vesica A (R = 1) · 24-gon", "Also hosts 3, 4, 6, 8, 12-gons"),
        (13, 15, 78.0, "II. C13 · E (R = √3) · 15-gon", "Euclid IV.16 + 3, 4, 5, 6, 8, 12, 24"),
        (26, 10, 90.0, "III. C26 · A (R = √3) · 10-gon", "Also hosts 3, 4, 5, 6, 8, 12, 24-gons"),
    ]
    w, h = 1500, 680
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        "<defs>",
        '<clipPath id="ic-0"><rect x="20" y="122" width="468" height="442"/></clipPath>',
        '<clipPath id="ic-1"><rect x="516" y="122" width="468" height="442"/></clipPath>',
        '<clipPath id="ic-2"><rect x="1012" y="122" width="468" height="442"/></clipPath>',
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
        f'<text x="{w // 2}" y="34" fill="#f8f9fa" font-family="monospace" '
        'font-size="21" font-weight="bold" text-anchor="middle">'
        "Iconic Polygon Host Circles With Complete Ancestor Lineage</text>",
        f'<text x="{w // 2}" y="58" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        "Level 2 stops at 3, 4, 6, 12-gons  ·  Level 3 awakens 5-, 8-, 10-, 15- &amp; 24-gons "
        "on single circles</text>",
    ]

    for pidx, (cid, n, phase, title, sub_info) in enumerate(specs):
        x0 = 20 + pidx * 496
        parts.append(
            f'<rect x="{x0}" y="82" width="468" height="574" rx="10" fill="#090d16" '
            'stroke="#1e293b" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x0 + 20}" y="112" fill="#ffd166" font-family="monospace" '
            f'font-size="13.5" font-weight="bold">{escape(title)}</text>'
        )
        cx_c, cy_c, r_c = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
        sc = 152.0 / r_c
        vx_c, vy_c = x0 + 234.0, 343.0

        def ptx(x: float, _cx: float = cx_c, _vc: float = vx_c, _sc: float = sc) -> float:
            return _vc + (x - _cx) * _sc

        def pty(y: float, _cy: float = cy_c, _vc: float = vy_c, _sc: float = sc) -> float:
            return _vc - (y - _cy) * _sc

        verts, lids, l2_seeds = _draw_ngon_trace(ctx, cid, n, phase)
        parts.append(f'<g clip-path="url(#ic-{pidx})">')
        n_ap, n_al, n_ac = _render_ancestor_dag_layers(
            ctx, parts, l2_seeds, lids, ptx, pty, sc,
            cx_w=cx_c, cy_w=cy_c, max_label_dist=r_c * 1.45,
        )
        # Host circle
        parts.append(
            f'<circle cx="{ptx(cx_c):.2f}" cy="{pty(cy_c):.2f}" r="{r_c * sc:.2f}" '
            'fill="#00f5d4" fill-opacity="0.05" stroke="#00f5d4" stroke-width="2.3"/>'
        )
        # For C13 15-gon, also faintly highlight the inscribed 5-gon & 3-gon!
        if n == 15:
            p3 = " ".join(f"{ptx(verts[i][0]):.1f},{pty(verts[i][1]):.1f}" for i in range(0, 15, 5))
            p5 = " ".join(f"{ptx(verts[i][0]):.1f},{pty(verts[i][1]):.1f}" for i in range(0, 15, 3))
            parts.append(
                f'<polygon points="{p3}" fill="none" stroke="#ff4dff" stroke-width="1.6" '
                'stroke-opacity="0.78"/>'
            )
            parts.append(
                f'<polygon points="{p5}" fill="none" stroke="#f77f00" stroke-width="1.8" '
                'stroke-opacity="0.88"/>'
            )
        elif n == 10:
            p5 = " ".join(f"{ptx(verts[i][0]):.1f},{pty(verts[i][1]):.1f}" for i in range(0, 10, 2))
            parts.append(
                f'<polygon points="{p5}" fill="none" stroke="#f77f00" stroke-width="1.8" '
                'stroke-opacity="0.88"/>'
            )

        poly = " ".join(f"{ptx(vx):.2f},{pty(vy):.2f}" for vx, vy in verts)
        parts.append(
            f'<polygon points="{poly}" fill="#ffd166" fill-opacity="0.08" '
            'stroke="#ffd166" stroke-width="2.6"/>'
        )
        for vx, vy in verts:
            parts.append(
                f'<circle cx="{ptx(vx):.2f}" cy="{pty(vy):.2f}" r="4.0" fill="#f8f9fa" '
                'stroke="#05070c" stroke-width="1.2"/>'
            )
        parts.append("</g>")

        parts.append(
            f'<rect x="{x0 + 18}" y="574" width="432" height="66" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>'
        )
        parts.append(
            f'<text x="{x0 + 234}" y="596" fill="#ffd166" font-family="monospace" '
            f'font-size="11.5" font-weight="bold" text-anchor="middle">{escape(sub_info)}</text>'
        )
        parts.append(
            f'<text x="{x0 + 234}" y="614" fill="#00f5d4" font-family="monospace" '
            f'font-size="10.8" text-anchor="middle">'
            f"{len(lids)} minimal L3 lines · {len(l2_seeds)} direct L2 defining pts</text>"
        )
        parts.append(
            f'<text x="{x0 + 234}" y="631" fill="#94a3b8" font-family="monospace" '
            f'font-size="10.5" text-anchor="middle">'
            f"DAG to A, B: {n_ap} pts · {n_al} lines · {n_ac} circles</text>"
        )

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def _find_descartes_quads(csigs: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find all exact Descartes 4-circle mutually externally tangent quads in core."""
    mask = (csigs[:, 2] <= 3.5) & (np.abs(csigs[:, 0]) <= 3.5) & (np.abs(csigs[:, 1]) <= 3.5)
    idx = np.flatnonzero(mask)
    sx, sy, sr = csigs[idx, 0], csigs[idx, 1], csigs[idx, 2]
    m = len(idx)
    ext_adj: dict[int, set[int]] = defaultdict(set)
    bsz = 512
    for i0 in range(0, m, bsz):
        i1 = min(m, i0 + bsz)
        d = np.hypot(sx[i0:i1, None] - sx[None, i0:], sy[i0:i1, None] - sy[None, i0:])
        rsum = sr[i0:i1, None] + sr[None, i0:]
        li, lj = np.nonzero(np.abs(d - rsum) < 1e-9)
        for a, b in zip(li.tolist(), lj.tolist(), strict=True):
            ga, gb = i0 + a, i0 + b
            if gb > ga:
                ext_adj[ga].add(gb)
                ext_adj[gb].add(ga)

    quads: list[tuple[int, int, int, int]] = []
    for a in sorted(ext_adj):
        nb = sorted(x for x in ext_adj[a] if x > a)
        for i, b in enumerate(nb):
            for c in ext_adj[b].intersection(nb[i + 1 :]):
                for d_i in ext_adj[a] & ext_adj[b] & ext_adj[c]:
                    if d_i > c:
                        quads.append((int(idx[a]), int(idx[b]), int(idx[c]), int(idx[d_i])))
    return quads


def export_descartes_soddy_svg(ctx: dict[str, object], out_path: Path) -> Path:
    """Export all 8 exact Descartes 4-circle kisses + Seed B quad ancestor proof."""
    csigs: np.ndarray = ctx["csigs"]  # type: ignore[assignment]
    circles_s: list[str] = ctx["circles_s"]  # type: ignore[assignment]
    quads = _find_descartes_quads(csigs)

    w, h = 1500, 720
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        "<defs>",
        '<clipPath id="ds-left"><rect x="24" y="122" width="706" height="492"/></clipPath>',
        '<clipPath id="ds-right"><rect x="758" y="122" width="718" height="492"/></clipPath>',
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
        f'<text x="{w // 2}" y="34" fill="#f8f9fa" font-family="monospace" '
        'font-size="21" font-weight="bold" text-anchor="middle">'
        "Exact Descartes 4-Circle Kisses &amp; Soddy Circles in Level 3</text>",
        f'<text x="{w // 2}" y="58" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        f"Level 2: 0 kisses  ·  Level 3 core: 228 3-kisses &amp; {len(quads)} exact Descartes "
        "4-kisses  ·  r_inner = 2 − √3 = tan(15°)</text>",
        '<rect x="24" y="82" width="706" height="614" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        '<rect x="758" y="82" width="718" height="614" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        f'<text x="46" y="112" fill="#ffd166" font-family="monospace" '
        f'font-size="14.5" font-weight="bold">'
        f"I. All {len(quads)} Exact Descartes 4-Circle Kisses</text>",
        '<text x="780" y="112" fill="#ffd166" font-family="monospace" '
        'font-size="14.5" font-weight="bold">'
        "II. Seed B Quad [C12, C404, C816, C821] &amp; Ancestors</text>",
    ]

    # --- Left Panel: all 8 exact quads ---
    l_cx, l_cy, l_sc = 377.0, 368.0, 50.0
    parts.append('<g clip-path="url(#ds-left)">')
    seen_big: set[int] = set()
    soddy_ids: list[int] = []
    for quad in quads:
        for cid in quad:
            cx_i, cy_i, r_i = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
            if r_i < 0.5:
                soddy_ids.append(cid)
            elif cid not in seen_big:
                seen_big.add(cid)
                parts.append(
                    f'<circle cx="{l_cx + cx_i * l_sc:.1f}" cy="{l_cy - cy_i * l_sc:.1f}" '
                    f'r="{r_i * l_sc:.1f}" fill="#4cc9f0" fill-opacity="0.03" '
                    'stroke="#4cc9f0" stroke-width="1.15" stroke-opacity="0.52"/>'
                )
    _draw_l1_vesica(
        parts, lambda x: l_cx + x * l_sc, lambda y: l_cy - y * l_sc, l_sc, op=0.82
    )
    for sid in sorted(set(soddy_ids)):
        cx_i, cy_i, r_i = float(csigs[sid, 0]), float(csigs[sid, 1]), float(csigs[sid, 2])
        is_ab = abs(cy_i) < 1e-6 and abs(abs(cx_i) - 0.5) < 1e-6
        col = "#ffd166" if is_ab else "#00f5d4"
        parts.append(
            f'<circle cx="{l_cx + cx_i * l_sc:.1f}" cy="{l_cy - cy_i * l_sc:.1f}" '
            f'r="{r_i * l_sc:.1f}" fill="{col}" fill-opacity="0.32" '
            f'stroke="{col}" stroke-width="2.2"/>'
        )
        lbl = _match_l2_id(ctx, cx_i, cy_i) or f"C{sid}"
        parts.append(
            f'<text x="{l_cx + cx_i * l_sc:.1f}" y="{l_cy - cy_i * l_sc + 4:.1f}" '
            f'fill="#f8f9fa" font-family="monospace" font-size="10.5" font-weight="bold" '
            f'text-anchor="middle" {_LBL_BG}>{escape(lbl)}</text>'
        )
    parts.append("</g>")
    parts.extend(
        [
            '<rect x="46" y="624" width="662" height="56" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>',
            '<text x="377" y="648" fill="#ffd166" font-family="monospace" '
            'font-size="12" font-weight="bold" text-anchor="middle">'
            "Gold Soddy circles: A &amp; B (2 quads) · Teal: I, R, H, P (4 hubs, 8 quads total)"
            "</text>",
            '<text x="377" y="667" fill="#94a3b8" font-family="monospace" '
            'font-size="11" text-anchor="middle">'
            "Every triple has r = √3  ·  Descartes residual 2∑k² − (∑k)² = 0.00e+00</text>",
        ]
    )

    # --- Right Panel: Flagship Seed B Quad [12, 404, 816, 821] with full ancestor DAG ---
    target_quad = [12, 404, 816, 821]
    l2_seeds: set[str] = set()
    for cid in target_quad:
        cx_i, cy_i, _ = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
        pid = _match_l2_id(ctx, cx_i, cy_i)
        if pid:
            l2_seeds.add(pid)
        c_sym = sp.sympify(circles_s[cid])
        # Also pull in the center's defining point from SymPy if available
        cp = c_sym.center
        cp_id = _match_l2_id(ctx, float(cp.x.evalf()), float(cp.y.evalf()))
        if cp_id:
            l2_seeds.add(cp_id)

    r_cx_w, r_cy_w, r_sc = 0.65, 0.0, 62.0
    r_vx, r_vy = 1117.0, 368.0

    def rtx(x: float) -> float:
        return r_vx + (x - r_cx_w) * r_sc

    def rty(y: float) -> float:
        return r_vy - (y - r_cy_w) * r_sc

    parts.append('<g clip-path="url(#ds-right)">')
    n_ap, n_al, n_ac = _render_ancestor_dag_layers(
        ctx, parts, l2_seeds, [], rtx, rty, r_sc,
        cx_w=r_cx_w, cy_w=r_cy_w, max_label_dist=4.0,
    )
    # Draw the 3 outer r = sqrt(3) circles + inner Soddy C404 at B
    for cid, col, fill_op in (
        (12, "#4cc9f0", 0.08),
        (816, "#4cc9f0", 0.08),
        (821, "#4cc9f0", 0.08),
        (404, "#ffd166", 0.34),
    ):
        cx_i, cy_i, r_i = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
        parts.append(
            f'<circle cx="{rtx(cx_i):.2f}" cy="{rty(cy_i):.2f}" r="{r_i * r_sc:.2f}" '
            f'fill="{col}" fill-opacity="{fill_op:.2f}" stroke="{col}" stroke-width="2.6"/>'
        )
    # Equilateral triangle connecting the 3 outer centers (C, W2, B3)
    tri_ids = [12, 816, 821]
    tpts = " ".join(f"{rtx(float(csigs[c, 0])):.1f},{rty(float(csigs[c, 1])):.1f}" for c in tri_ids)
    parts.append(
        f'<polygon points="{tpts}" fill="none" stroke="#c4b5fd" stroke-width="1.3" '
        'stroke-dasharray="5,4" stroke-opacity="0.72"/>'
    )
    # Compute & mark ALL 6 exact mutual kissing points T1..T6!
    t_idx = 0
    for i in range(4):
        for j in range(i + 1, 4):
            c1, c2 = target_quad[i], target_quad[j]
            x1, y1, r1 = float(csigs[c1, 0]), float(csigs[c1, 1]), float(csigs[c1, 2])
            x2, y2, _r2 = float(csigs[c2, 0]), float(csigs[c2, 1]), float(csigs[c2, 2])
            d = math.hypot(x2 - x1, y2 - y1)
            kx = x1 + (x2 - x1) * (r1 / d)
            ky = y1 + (y2 - y1) * (r1 / d)
            t_idx += 1
            parts.append(
                f'<circle cx="{rtx(kx):.2f}" cy="{rty(ky):.2f}" r="5.2" fill="#f8f9fa" '
                'stroke="#05070c" stroke-width="1.5"/>'
            )
            toff_x, toff_y = 8.0, -8.0
            if t_idx == 1:
                toff_x, toff_y = -24.0, -8.0
            elif t_idx == 4:
                toff_x, toff_y = 10.0, -10.0
            elif t_idx == 5:
                toff_x, toff_y = 10.0, 14.0
            parts.append(
                f'<text x="{rtx(kx) + toff_x:.1f}" y="{rty(ky) + toff_y:.1f}" fill="#ffd166" '
                f'font-family="monospace" font-size="11" font-weight="bold" {_LBL_BG}>'
                f"T{t_idx}</text>"
            )
    parts.append("</g>")
    parts.extend(
        [
            '<rect x="780" y="624" width="674" height="56" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>',
            '<text x="1117" y="648" fill="#ffd166" font-family="monospace" '
            'font-size="12" font-weight="bold" text-anchor="middle">'
            "k = (1/√3, 1/√3, 1/√3, 2 + √3)  ·  2∑k² = (∑k)² = 16 + 8√3</text>",
            f'<text x="1117" y="667" fill="#cbd5e1" font-family="monospace" '
            f'font-size="11" text-anchor="middle">'
            f"Centers C, B, W2, B3  ·  DAG to A, B: {n_ap} L2 pts · {n_al} lines · "
            f"{n_ac} circles</text>",
        ]
    )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_proportional_spectrum_svg(out_path: Path) -> Path:
    """Export paired L2 vs L3 exact proportional spectrum & classical near-misses SVG."""
    w, h = 1440, 760
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
        f'<text x="{w // 2}" y="34" fill="#f8f9fa" font-family="monospace" '
        'font-size="21" font-weight="bold" text-anchor="middle">'
        "Beyond Phi · Proportional Spectrum (Level 2 → Level 3)</text>",
        f'<text x="{w // 2}" y="58" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        "Exact hits (tol = 1e-12): all 10 L2 lines vs. L3 x-axis (|x| ≤ 3, 20,771 pts) "
        "with cubic &amp; transcendental null controls</text>",
        '<rect x="24" y="82" width="872" height="654" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        '<rect x="920" y="82" width="496" height="654" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        '<text x="46" y="112" fill="#ffd166" font-family="monospace" '
        'font-size="14.5" font-weight="bold">'
        "I. Exact Sections (log₁₀): Level 2 vs. Level 3 x-axis</text>",
        '<text x="942" y="112" fill="#ffd166" font-family="monospace" '
        'font-size="14.5" font-weight="bold">'
        "II. Near-Misses &amp; Exact Surprises</text>",
    ]

    # (label, L2_count, L3_count, L3_max_k, color)
    rows = [
        ("Octave 2:1", 120, 21499, "k=7", "#38bdf8"),
        ("Vesica √3", 110, 13509, "k=6", "#4cc9f0"),
        ("Fifth 3:2", 36, 8812, "k=4", "#38bdf8"),
        ("Dodecagon 2+√3", 108, 8650, "k=5", "#4cc9f0"),
        ("Golden φ", 34, 5854, "k=8*", "#ffd166"),
        ("Bronze (3+√13)/2", 48, 3816, "k=6", "#f59e0b"),
        ("√6 (√2·√3)", 8, 3781, "k=5", "#a78bfa"),
        ("Fourth 4:3", 8, 3548, "k=5", "#38bdf8"),
        ("Copper φ³", 10, 3158, "k=5", "#f59e0b"),
        ("Double-Sq √5", 18, 2988, "k=5", "#a78bfa"),
        ("Octagon √2", 8, 2785, "k=6", "#a78bfa"),
        ("Silver 1+√2", 8, 2535, "k=5", "#f59e0b"),
        ("Major Third 5:4", 4, 2463, "k=4", "#38bdf8"),
        ("√7", 0, 371, "k=4", "#c084fc"),
        ("√15 (√3·√5)", 0, 278, "k=3", "#c084fc"),
        ("17-gon (1+√17)/2", 0, 53, "k=4", "#00f5d4"),
        ("NULL: Plastic ρ", 0, 6, "k=3", "#64748b"),
        ("NULL: Supergold ψ", 0, 3, "k=3", "#64748b"),
        ("NULL: π/2", 0, 2, "k=3", "#64748b"),
    ]
    bx0 = 216.0
    bw_max = 500.0
    max_log = math.log10(25000.0)
    for idx, (lbl, c2, c3, mk, col) in enumerate(rows):
        yy = 136.0 + idx * 29.5
        if idx == 16:
            parts.append(
                f'<line x1="46" y1="{yy - 6:.1f}" x2="874" y2="{yy - 6:.1f}" '
                'stroke="#334155" stroke-width="1.0" stroke-dasharray="4,4"/>'
            )
        w3 = max(5.0, (math.log10(c3 + 1.0) / max_log) * bw_max)
        w2 = (math.log10(c2 + 1.0) / max_log) * bw_max if c2 > 0 else 0.0
        parts.append(
            f'<text x="{bx0 - 12:.1f}" y="{yy + 13:.1f}" fill="#e2e8f0" '
            f'font-family="monospace" font-size="11.2" font-weight="bold" text-anchor="end">'
            f"{escape(lbl)}</text>"
        )
        parts.append(
            f'<rect x="{bx0:.1f}" y="{yy:.1f}" width="{bw_max:.1f}" height="17" rx="3" '
            'fill="#111827"/>'
        )
        parts.append(
            f'<rect x="{bx0:.1f}" y="{yy:.1f}" width="{w3:.1f}" height="11" rx="2" '
            f'fill="{col}" fill-opacity="0.88"/>'
        )
        if w2 > 0.5:
            parts.append(
                f'<rect x="{bx0:.1f}" y="{yy + 12:.1f}" width="{w2:.1f}" height="5" rx="1.5" '
                'fill="#ff4dff" fill-opacity="0.85"/>'
            )
        parts.append(
            f'<text x="{bx0 + bw_max + 12:.1f}" y="{yy + 12:.1f}" fill="{col}" '
            f'font-family="monospace" font-size="10.8" font-weight="bold">'
            f"{c3:,} ({mk})</text>"
        )
        parts.append(
            f'<text x="{bx0 + bw_max + 102:.1f}" y="{yy + 12:.1f}" fill="#ff7aff" '
            f'font-family="monospace" font-size="10.0">L2:{c2}</text>'
        )

    parts.append(
        '<text x="46" y="716" fill="#94a3b8" font-family="monospace" font-size="10.8">'
        "Colors: Cyan=Hex/Dodec · Sky=Musical · Gold/Amber=Metallic · Violet=Radicals · "
        "Teal=17-gon · Pink bar=L2 · *φ hits k=14 globally</text>"
    )

    # --- Right Panel Cards ---
    cards = [
        (
            136, 136, "#ffd166", "Classical \"Impossibles\" — Near-Misses",
            [
                "Heptagon 360°/7 = 51.428571°",
                "  → L3 line: 51.426895°  (6.04 arcsec!)",
                "π = 3.14159265  →  r = 3.141743 (0.0048%)",
                "√π = 1.772454   →  r = 1.773368 (0.052%)",
                "2·sin(π/7)      →  r = 0.867497 (0.031%)",
            ],
        ),
        (
            286, 120, "#00f5d4", "Gauss 17-Gon Prime Enters Level 3",
            [
                "22 exact Level-3 circles have radius √17",
                "53 exact (1+√17)/2 sections on x-axis (k=4)",
                "Null noise floor is 2–6 hits (10× below!)",
                "Depth-1 √17 sets up the 17-gon tower",
            ],
        ),
        (
            420, 136, "#f59e0b", "Three Big Proportional Surprises",
            [
                "1. √3 (13,509) &amp; 2+√3 (8,650) beat φ",
                "   in raw x-axis count (hexagonal Vesica)",
                "2. Bronze (3,816) beats Silver (2,535)",
                "   in BOTH Level 2 (48 vs 8) and Level 3!",
                "3. Only φ climbs to k=14 (φⁿ = φⁿ⁻¹ + φⁿ⁻²)",
            ],
        ),
        (
            570, 140, "#c4b5fd", "36 Exact √n Radicals in Level-2 Points",
            [
                "2, 3, 5, 6, 7, 10, 11, 13, 14, 15, 17, 19,",
                "21, 22, 23, 30, 31, 33, 34, 35, 37, 39,",
                "43, 46, 51, 57, 58, 66, 73, 82, 93, 94,",
                "111, 141, 201, 219",
                "(Depth-1 in L2 → depth-2 nested in L3)",
            ],
        ),
    ]
    for cy0, ch0, acc, ctitle, lines_c in cards:
        parts.append(
            f'<rect x="942" y="{cy0}" width="452" height="{ch0}" rx="8" fill="#0d1321" '
            f'stroke="{acc}" stroke-width="1.2" stroke-opacity="0.55"/>'
        )
        parts.append(
            f'<text x="960" y="{cy0 + 26}" fill="{acc}" font-family="monospace" '
            f'font-size="12.5" font-weight="bold">{ctitle}</text>'
        )
        for li, line_s in enumerate(lines_c):
            parts.append(
                f'<text x="960" y="{cy0 + 49 + li * 19}" fill="#cbd5e1" '
                f'font-family="monospace" font-size="11.0">{line_s}</text>'
            )

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def main() -> None:
    """Export all 4 discovery SVG plates into docsrc/_static/l3_wonders/."""
    out_dir = _REPO / "docsrc" / "_static" / "l3_wonders"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = _load_context()
    for name, fn in (
        ("l3_pentagons_ancestors.svg", lambda p: export_pentagons_ancestors_svg(ctx, p)),
        ("l3_iconic_circles_ngons.svg", lambda p: export_iconic_circles_ngons_svg(ctx, p)),
        ("l3_descartes_soddy_kisses.svg", lambda p: export_descartes_soddy_svg(ctx, p)),
        ("l3_proportional_spectrum.svg", export_proportional_spectrum_svg),
    ):
        dest = out_dir / name
        fn(dest)
        print(f"Wrote {dest} ({dest.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
