"""Export title-free, square (1:1) vector SVGs for Levels 1–3 and interactive switchers."""

from __future__ import annotations

import json
import math
from html import escape
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from geometor.divine.golden import GoldenFieldTracker, find_golden_sections_in_model
from geometor.model import Model

from .l3_fast_scan import extract_progressive_ranges_from_triples
from .levels import build_level, fundamental, order_pairs_round_robin


def _simplify_exact(expr: sp.Expr) -> sp.Expr:
    """Simplify and denest nested radicals in an exact SymPy expression."""
    out = sp.sqrtdenest(sp.simplify(expr))
    out = sp.radsimp(out)
    out = sp.sqrtdenest(sp.simplify(out))
    return sp.simplify(out)


def _fmt_alg(expr: sp.Expr) -> str:
    """Format an exact SymPy expression using clean Unicode radicals."""
    return str(expr).replace("sqrt(", "√(")


def _build_section_metadata(
    tri: tuple[str, str, str],
    sym_pts: list[sp.Point2D],
) -> dict[str, Any]:
    """Build exact algebraic and float coordinate/segment tables for a golden section."""
    points_meta: list[dict[str, str]] = []
    for pid, pt in zip(tri, sym_pts, strict=True):
        x_s = _simplify_exact(pt.x)
        y_s = _simplify_exact(pt.y)
        points_meta.append(
            {
                "id": pid,
                "x_alg": _fmt_alg(x_s),
                "x_tex": sp.latex(x_s),
                "x_num": f"{float(x_s.evalf(12)):.10f}",
                "y_alg": _fmt_alg(y_s),
                "y_tex": sp.latex(y_s),
                "y_num": f"{float(y_s.evalf(12)):.10f}",
            }
        )

    d01 = _simplify_exact(sym_pts[0].distance(sym_pts[1]))
    d12 = _simplify_exact(sym_pts[1].distance(sym_pts[2]))
    f01 = float(d01.evalf(12))
    f12 = float(d12.evalf(12))
    if f01 >= f12:
        maj = (f"{tri[0]}–{tri[1]}", d01, f01)
        mnr = (f"{tri[1]}–{tri[2]}", d12, f12)
    else:
        maj = (f"{tri[1]}–{tri[2]}", d12, f12)
        mnr = (f"{tri[0]}–{tri[1]}", d01, f01)

    ratio_expr = _simplify_exact(maj[1] / mnr[1])
    ratio_num = maj[2] / mnr[2]

    segments_meta = [
        {
            "role": "a",
            "label": maj[0],
            "len_alg": _fmt_alg(maj[1]),
            "len_tex": sp.latex(maj[1]),
            "len_num": f"{maj[2]:.10f}",
        },
        {
            "role": "b",
            "label": mnr[0],
            "len_alg": _fmt_alg(mnr[1]),
            "len_tex": sp.latex(mnr[1]),
            "len_num": f"{mnr[2]:.10f}",
        },
        {
            "role": "a / b",
            "label": f"({maj[0]}) / ({mnr[0]})",
            "len_alg": _fmt_alg(ratio_expr),
            "len_tex": (
                rf"\frac{{{sp.latex(maj[1])}}}{{{sp.latex(mnr[1])}}}"
                rf" = {sp.latex(ratio_expr)}"
            ),
            "len_num": f"{ratio_num:.10f}",
        },
    ]
    return {"points": points_meta, "segments": segments_meta}


def _mul(*args: float) -> float:
    out = 1.0
    for a in args:
        out *= a
    return out


_FLOAT_ENV = {
    "Point2D": lambda x, y: (float(x), float(y)),
    "Add": lambda *args: sum(args),
    "Mul": _mul,
    "Pow": lambda a, b: a**b,
    "Rational": lambda a, b: a / b,
    "Integer": float,
    "Float": float,
    "sqrt": math.sqrt,
    "GoldenRatio": (1.0 + math.sqrt(5.0)) / 2.0,
    "S": type("S", (), {"Half": 0.5, "One": 1.0, "Zero": 0.0, "NegativeOne": -1.0})(),
}


def _eval_point_float(sym_str: str) -> tuple[float, float]:
    res = eval(sym_str, {"__builtins__": {}}, _FLOAT_ENV)  # noqa: S307
    return (float(res[0]), float(res[1]))


def _render_square_svg(
    *,
    pts_xy: dict[str, tuple[float, float]],
    lines_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]],
    circles_xy: dict[str, tuple[tuple[float, float], float]],
    anc_keys: set[str],
    highlight_segments: list[tuple[tuple[float, float], tuple[float, float], str]],
    highlight_pts: list[tuple[str, tuple[float, float]]],
    out_path: Path,
    size: int = 1000,
    show_labels: bool = True,
) -> None:
    """Render a pure, title-free square SVG fitting all highlighted points and ancestor circles."""
    xs = [xy[0] for _, xy in highlight_pts]
    ys = [xy[1] for _, xy in highlight_pts]
    for k in anc_keys:
        if k in pts_xy:
            px, py = pts_xy[k]
            xs.append(px)
            ys.append(py)
        if k in circles_xy:
            (ccx, ccy), cr = circles_xy[k]
            xs.extend([ccx - cr, ccx + cr])
            ys.extend([ccy - cr, ccy + cr])

    if not xs or not ys:
        xs, ys = [-1.5, 1.5], [-1.5, 1.5]

    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    half = max(max(xs) - min(xs), max(ys) - min(ys), 1.4) * 0.58
    scale = (size / 2.0) / half

    def tx(x: float) -> float:
        return (x - cx) * scale + size / 2.0

    def ty(y: float) -> float:
        return size / 2.0 - (y - cy) * scale

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="100%" height="100%" class="levels-svg">',
        f'<defs><clipPath id="sq-clip"><rect x="0" y="0" width="{size}" height="{size}"/>'
        "</clipPath></defs>",
        f'<rect x="0" y="0" width="{size}" height="{size}" fill="#0b0e14"/>',
        '<g clip-path="url(#sq-clip)">',
    ]

    span = half * 2.5

    def _line_endpoints(p1: tuple[float, float], p2: tuple[float, float]) -> str | None:
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        norm = math.hypot(dx, dy)
        if norm == 0.0:
            return None
        ux, uy = dx / norm, dy / norm
        mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
        return (
            f'x1="{tx(mx - ux * span):.2f}" y1="{ty(my - uy * span):.2f}" '
            f'x2="{tx(mx + ux * span):.2f}" y2="{ty(my + uy * span):.2f}"'
        )

    # 1. Dimmed background lines & circles
    for k, (lp1, lp2) in lines_xy.items():
        if k not in anc_keys:
            coords_attr = _line_endpoints(lp1, lp2)
            if coords_attr:
                parts.append(
                    f'<line {coords_attr} stroke="#1a2332" '
                    f'stroke-width="1.0" stroke-opacity="0.45"/>'
                )
    for k, (center, r) in circles_xy.items():
        if k not in anc_keys:
            parts.append(
                f'<circle cx="{tx(center[0]):.2f}" cy="{ty(center[1]):.2f}" '
                f'r="{r * scale:.2f}" fill="none" stroke="#161f2c" '
                'stroke-width="1.0" stroke-opacity="0.45"/>'
            )

    # 2. Solid cyan ancestor lines & solid magenta ancestor circles
    for k, (lp1, lp2) in lines_xy.items():
        if k in anc_keys:
            coords_attr = _line_endpoints(lp1, lp2)
            if coords_attr:
                parts.append(
                    f'<line {coords_attr} stroke="#4cc9f0" stroke-width="2.2" '
                    'stroke-linecap="round"/>'
                )
    for k, (center, r) in circles_xy.items():
        if k in anc_keys:
            parts.append(
                f'<circle cx="{tx(center[0]):.2f}" cy="{ty(center[1]):.2f}" '
                f'r="{r * scale:.2f}" fill="none" stroke="#ff4dff" stroke-width="2.2"/>'
            )

    # 3. Ancestor defining points
    hl_ids = {pid for pid, _ in highlight_pts}
    for k in sorted(anc_keys):
        if k in pts_xy and k not in hl_ids:
            px, py = pts_xy[k]
            sx, sy = tx(px), ty(py)
            if 0 <= sx <= size and 0 <= sy <= size:
                parts.append(
                    f'<circle class="geom-point" data-pt-id="{escape(k)}" '
                    f'cx="{sx:.2f}" cy="{sy:.2f}" r="3.5" data-base-r="3.5" '
                    'fill="#f8f9fa" stroke="#0b0e14" stroke-width="3.5"/>'
                )
                if show_labels:
                    oy = 20 if sy < size - 28 else -12
                    lbl_y = sy + oy
                    parts.append(
                        f'<text class="geom-label" data-pt-id="{escape(k)}" '
                        f'x="{sx:.2f}" y="{lbl_y:.2f}" '
                        f'data-anchor-x="{sx:.2f}" data-anchor-y="{sy:.2f}" '
                        f'data-offset-y="{oy}" data-base-font="16" '
                        'fill="#4cc9f0" stroke="#0b0e14" stroke-width="4" '
                        'stroke-linejoin="round" paint-order="stroke fill" '
                        'font-family="monospace" font-size="16" '
                        f'font-weight="bold" text-anchor="middle">{escape(k)}</text>'
                    )

    # 4. Highlighted golden segments & points
    for p1, p2, color in highlight_segments:
        seg_role = "major" if color == "#ffd166" else "minor"
        parts.append(
            f'<line class="geom-seg" data-seg-role="{seg_role}" '
            f'x1="{tx(p1[0]):.2f}" y1="{ty(p1[1]):.2f}" '
            f'x2="{tx(p2[0]):.2f}" y2="{ty(p2[1]):.2f}" '
            f'stroke="{color}" stroke-width="5.5" stroke-linecap="round"/>'
        )
    for pid, (px, py) in highlight_pts:
        sx, sy = tx(px), ty(py)
        parts.append(
            f'<circle class="geom-point" data-pt-id="{escape(pid)}" '
            f'cx="{sx:.2f}" cy="{sy:.2f}" r="7.5" data-base-r="7.5" '
            'fill="#0b0e14" stroke="#ffd166" stroke-width="2.5"/>'
        )
        parts.append(
            f'<circle class="geom-point" data-pt-id="{escape(pid)}" '
            f'cx="{sx:.2f}" cy="{sy:.2f}" r="3.5" data-base-r="3.5" '
            'fill="#f8f9fa" stroke="none"/>'
        )
        if show_labels:
            oy = -14 if sy > 36 else 26
            lbl_y = sy + oy
            parts.append(
                f'<text class="geom-label" data-pt-id="{escape(pid)}" '
                f'x="{sx:.2f}" y="{lbl_y:.2f}" '
                f'data-anchor-x="{sx:.2f}" data-anchor-y="{sy:.2f}" '
                f'data-offset-y="{oy}" data-base-font="16" '
                'fill="#ffd166" stroke="#0b0e14" stroke-width="4" '
                'stroke-linejoin="round" paint-order="stroke fill" '
                'font-family="monospace" font-size="16" '
                f'font-weight="bold" text-anchor="middle">{escape(pid)}</text>'
            )

    parts.append("</g></svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def export_level1_svg(out_path: Path) -> Path:
    """Export a clean square SVG for Level 1 (vesica pisces)."""
    m = Model("level-1", use_point_subscript=True, enable_logging=False)
    pt_a = m.set_point(sp.Rational(-1, 2), 0, classes=["given"])
    pt_b = m.set_point(sp.Rational(1, 2), 0, classes=["given"])
    fundamental(m, pt_a, pt_b)

    pts_xy = {m[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m.points}
    lines_xy = {
        m[ln].ID: (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        )
        for ln in m.lines
    }
    circles_xy = {
        m[c].ID: (
            (float(c.center.x.evalf()), float(c.center.y.evalf())),
            float(c.radius.evalf()),
        )
        for c in m.circles
    }
    anc = set(pts_xy.keys()) | set(lines_xy.keys()) | set(circles_xy.keys())
    _render_square_svg(
        pts_xy=pts_xy,
        lines_xy=lines_xy,
        circles_xy=circles_xy,
        anc_keys=anc,
        highlight_segments=[],
        highlight_pts=[(pid, pts_xy[pid]) for pid in ("A", "B")],
        out_path=out_path,
    )
    return out_path


def export_level2_svgs(out_dir: Path) -> list[dict[str, Any]]:
    """Export square SVGs for Level 2 overview and each of its 34 explicit-line golden sections."""
    m = Model("level-2", use_point_subscript=True, enable_logging=False)
    tracker = GoldenFieldTracker(tag_model=True).attach(m)
    pt_a = m.set_point(sp.Rational(-1, 2), 0, classes=["given"])
    pt_b = m.set_point(sp.Rational(1, 2), 0, classes=["given"])
    fundamental(m, pt_a, pt_b)
    for p1, p2 in combinations(m.points, 2):
        fundamental(m, p1, p2)
    tracker.sync(m)

    all_secs, _ = find_golden_sections_in_model(m, include_collinear=True)
    pts_xy = {m[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m.points}
    lines_xy = {
        m[ln].ID: (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        )
        for ln in m.lines
    }
    circles_xy = {
        m[c].ID: (
            (float(c.center.x.evalf()), float(c.center.y.evalf())),
            float(c.radius.evalf()),
        )
        for c in m.circles
    }

    # Overview SVG of all 50 golden sections
    ov_segs = [
        (pts_xy[m[s.points[0]].ID], pts_xy[m[s.points[2]].ID], "#ffd166")
        for s in all_secs
    ]
    _render_square_svg(
        pts_xy=pts_xy,
        lines_xy=lines_xy,
        circles_xy=circles_xy,
        anc_keys=set(lines_xy.keys()) | set(circles_xy.keys()),
        highlight_segments=ov_segs,
        highlight_pts=[("A", pts_xy["A"]), ("B", pts_xy["B"])],
        out_path=out_dir / "l2_overview.svg",
    )

    items: list[dict[str, Any]] = []
    for idx, sec in enumerate(tracker.sections, 1):
        tri = tuple(m[p].ID for p in sec.points)
        anc: set[str] = set()
        stack = list(sec.points)
        visited = set()
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in m:
                continue
            visited.add(cur)
            anc.add(m[cur].ID)
            if "given" in m[cur].classes:
                continue
            for par in list(m[cur].parents.keys())[:2]:
                if par not in visited:
                    stack.append(par)

        p0, p1, p2 = (pts_xy[k] for k in tri)
        q1 = (p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2
        q2 = (p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2
        c1, c2 = ("#ffd166", "#f77f00") if q1 >= q2 else ("#f77f00", "#ffd166")
        fname = f"l2_{idx:02d}.svg"
        _render_square_svg(
            pts_xy=pts_xy,
            lines_xy=lines_xy,
            circles_xy=circles_xy,
            anc_keys=anc,
            highlight_segments=[(p0, p1, c1), (p1, p2, c2)],
            highlight_pts=[(k, pts_xy[k]) for k in tri],
            out_path=out_dir / fname,
        )
        meta = _build_section_metadata(tri, list(sec.points))
        items.append(
            {
                "src": fname,
                "caption": f"Section {idx}/34: {tri[0]} — {tri[1]} — {tri[2]}",
                **meta,
            }
        )
    return items


def export_level3_ancestor_svgs(
    ckpt_path: Path,
    out_dir: Path,
    *,
    count: int = 24,
) -> list[dict[str, Any]]:
    """Export ``count`` square SVGs of Level 3 golden sections with full recursive ancestors."""
    data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    elements = data["elements"]
    del data

    pts_xy: dict[str, tuple[float, float]] = {}
    pts_sym_raw: dict[str, str] = {}
    lines_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    circles_xy: dict[str, tuple[tuple[float, float], float]] = {}
    parents_map: dict[str, list[str]] = {}
    given_keys: set[str] = set()
    golden_triples: list[tuple[str, str, str]] = []

    for k, v in elements.items():
        parents_map[k] = list(v.get("parents", []))
        if "given" in v.get("classes", []):
            given_keys.add(k)
        sym = v.get("sympy_obj", "")
        if sym.startswith("Point2D("):
            pts_xy[k] = _eval_point_float(sym)
            pts_sym_raw[k] = sym
        elif sym.startswith("Line2D("):
            ln = sp.sympify(sym)
            lines_xy[k] = (
                (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
                (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
            )
        elif sym.startswith("Circle("):
            c = sp.sympify(sym)
            circles_xy[k] = (
                (float(c.center.x.evalf()), float(c.center.y.evalf())),
                float(c.radius.evalf()),
            )
        elif "golden" in v.get("classes", []):
            pts_list = v.get("pts", [])
            if len(pts_list) == 3:
                golden_triples.append((pts_list[0], pts_list[1], pts_list[2]))

    del elements
    sp.core.cache.clear_cache()

    def _get_anc(keys: tuple[str, str, str]) -> set[str]:
        visited: set[str] = set()
        stack = list(keys)
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            if cur in given_keys:
                continue
            for p in parents_map.get(cur, ())[:2]:
                if p not in visited:
                    stack.append(p)
        return visited

    annotated: list[tuple[tuple[str, str, str], set[str], int]] = []
    for tri in golden_triples:
        if all(p in pts_xy for p in tri):
            anc = _get_anc(tri)
            n_structs = sum(1 for a in anc if a in lines_xy or a in circles_xy)
            annotated.append((tri, anc, n_structs))
    annotated.sort(key=lambda item: item[2])

    indices = np.linspace(0, len(annotated) - 1, count, dtype=int)
    items: list[dict[str, Any]] = []
    for step, idx in enumerate(indices, 1):
        tri, anc, n_structs = annotated[int(idx)]
        p0, p1, p2 = (pts_xy[k] for k in tri)
        q1 = (p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2
        q2 = (p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2
        c1, c2 = ("#ffd166", "#f77f00") if q1 >= q2 else ("#f77f00", "#ffd166")
        fname = f"l3_{step:02d}.svg"
        _render_square_svg(
            pts_xy=pts_xy,
            lines_xy=lines_xy,
            circles_xy=circles_xy,
            anc_keys=anc,
            highlight_segments=[(p0, p1, c1), (p1, p2, c2)],
            highlight_pts=[(k, pts_xy[k]) for k in tri],
            out_path=out_dir / fname,
        )
        sym_pts = [sp.sympify(pts_sym_raw[k]) for k in tri]
        meta = _build_section_metadata(tri, sym_pts)
        items.append(
            {
                "src": fname,
                "caption": (
                    f"{step}/{count}: {tri[0]} — {tri[1]} — {tri[2]} "
                    f"({n_structs} ancestor lines/circles)"
                ),
                **meta,
            }
        )
    return items


def export_round_robin_pairs(
    ckpt_path: Path,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Export per-pair overlays (no labels + size stats) and individual golden SVGs."""
    m = Model("level-2", use_point_subscript=True, enable_logging=False)
    pt_a = m.set_point(sp.Rational(-1, 2), 0, classes=["given"])
    pt_b = m.set_point(sp.Rational(1, 2), 0, classes=["given"])
    fundamental(m, pt_a, pt_b)
    for p1, p2 in combinations(m.points, 2):
        fundamental(m, p1, p2)
    l2_ids = [m[p].ID for p in m.points]
    l2_elem_keys = {m[e].ID for e in m}
    pairs = order_pairs_round_robin(l2_ids)[:70]
    pair_idx_map = {frozenset(pair): i + 1 for i, pair in enumerate(pairs)}

    data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    elements = data["elements"]
    del data

    pts_xy: dict[str, tuple[float, float]] = {}
    pts_sym_raw: dict[str, str] = {}
    lines_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    circles_xy: dict[str, tuple[tuple[float, float], float]] = {}
    parents_map: dict[str, list[str]] = {}
    given_keys: set[str] = set()
    birth_pair: dict[str, int] = {}
    golden_triples: list[tuple[str, str, str]] = []

    for k, v in elements.items():
        parents_map[k] = list(v.get("parents", []))
        if "given" in v.get("classes", []):
            given_keys.add(k)
        if k in l2_elem_keys:
            birth_pair[k] = 0
        sym = v.get("sympy_obj", "")
        if sym.startswith("Point2D("):
            pts_xy[k] = _eval_point_float(sym)
            pts_sym_raw[k] = sym
            if k not in birth_pair:
                birth_pair[k] = max(
                    (birth_pair.get(p, 0) for p in parents_map[k][:2]),
                    default=0,
                )
        elif sym.startswith("Line2D("):
            ln = sp.sympify(sym)
            lines_xy[k] = (
                (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
                (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
            )
            if k not in birth_pair:
                birth_pair[k] = pair_idx_map.get(frozenset(parents_map[k][:2]), 0)
        elif sym.startswith("Circle("):
            c = sp.sympify(sym)
            circles_xy[k] = (
                (float(c.center.x.evalf()), float(c.center.y.evalf())),
                float(c.radius.evalf()),
            )
            if k not in birth_pair:
                birth_pair[k] = pair_idx_map.get(frozenset(parents_map[k][:2]), 0)
        elif "golden" in v.get("classes", []):
            pts_list = v.get("pts", [])
            if len(pts_list) == 3:
                golden_triples.append((pts_list[0], pts_list[1], pts_list[2]))

    del elements
    sp.core.cache.clear_cache()

    def _get_anc(keys: tuple[str, str, str]) -> set[str]:
        visited: set[str] = set()
        stack = list(keys)
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            if cur in given_keys:
                continue
            for p in parents_map.get(cur, ())[:2]:
                if p not in visited:
                    stack.append(p)
        return visited

    sym_pt_cache: dict[str, sp.Point2D] = {}

    def _get_sym_pt(pid: str) -> sp.Point2D:
        if pid not in sym_pt_cache:
            sym_pt_cache[pid] = sp.sympify(pts_sym_raw[pid])
        return sym_pt_cache[pid]

    by_pair_pts: dict[int, int] = {i: 0 for i in range(6, 71)}
    by_pair_lines: dict[int, int] = {i: 0 for i in range(6, 71)}
    by_pair_circles: dict[int, int] = {i: 0 for i in range(6, 71)}
    for k, bp in birth_pair.items():
        if 6 <= bp <= 70:
            if k in pts_xy:
                by_pair_pts[bp] += 1
            elif k in lines_xy:
                by_pair_lines[bp] += 1
            elif k in circles_xy:
                by_pair_circles[bp] += 1

    by_pair_goldens: dict[int, list[tuple[str, str, str]]] = {i: [] for i in range(6, 71)}
    for tri in golden_triples:
        if all(p in pts_xy for p in tri):
            bp = max(birth_pair.get(p, 0) for p in tri)
            if 6 <= bp <= 70:
                by_pair_goldens[bp].append(tri)

    cum_pts = sum(1 for k, bp in birth_pair.items() if bp == 0 and k in pts_xy)
    cum_lines = sum(1 for k, bp in birth_pair.items() if bp == 0 and k in lines_xy)
    cum_circles = sum(1 for k, bp in birth_pair.items() if bp == 0 and k in circles_xy)
    cum_goldens = sum(
        1
        for tri in golden_triples
        if all(p in pts_xy for p in tri) and max(birth_pair.get(p, 0) for p in tri) == 0
    )

    summaries: list[dict[str, Any]] = []
    for p_idx in range(6, 71):
        pt_p, pt_q = pairs[p_idx - 1]
        new_pts = by_pair_pts[p_idx]
        new_lines = by_pair_lines[p_idx]
        new_circles = by_pair_circles[p_idx]
        tris = by_pair_goldens[p_idx]
        new_goldens = len(tris)

        cum_pts += new_pts
        cum_lines += new_lines
        cum_circles += new_circles
        cum_goldens += new_goldens

        size_groups: dict[float, dict[str, Any]] = {}
        manifest_items: list[dict[str, Any]] = []
        ov_anc: set[str] = set()
        ov_segs: list[tuple[tuple[float, float], tuple[float, float], str]] = []
        ov_pts: dict[str, tuple[float, float]] = {}

        if new_goldens > 0:
            pair_dir = out_dir / f"pair_{p_idx:02d}"
            pair_dir.mkdir(parents=True, exist_ok=True)

            for sec_i, tri in enumerate(tris, 1):
                anc = _get_anc(tri)
                ov_anc |= anc
                p0, p1, p2 = (pts_xy[k] for k in tri)
                q1 = (p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2
                q2 = (p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2
                c1, c2 = ("#ffd166", "#f77f00") if q1 >= q2 else ("#f77f00", "#ffd166")
                ov_segs.append((p0, p1, c1))
                ov_segs.append((p1, p2, c2))
                for k in tri:
                    ov_pts[k] = pts_xy[k]

                sym_pts = [_get_sym_pt(k) for k in tri]
                meta = _build_section_metadata(tri, sym_pts)
                maj_seg = meta["segments"][0]
                size_key = round(float(maj_seg["len_num"]), 9)
                if size_key not in size_groups:
                    size_groups[size_key] = {
                        "a_alg": maj_seg["len_alg"],
                        "a_tex": maj_seg["len_tex"],
                        "a_num": maj_seg["len_num"],
                        "count": 0,
                    }
                size_groups[size_key]["count"] += 1

                fname = f"sec_{sec_i:03d}.svg"
                _render_square_svg(
                    pts_xy=pts_xy,
                    lines_xy=lines_xy,
                    circles_xy=circles_xy,
                    anc_keys=anc,
                    highlight_segments=[(p0, p1, c1), (p1, p2, c2)],
                    highlight_pts=[(k, pts_xy[k]) for k in tri],
                    out_path=pair_dir / fname,
                    show_labels=True,
                )
                n_structs = sum(1 for a in anc if a in lines_xy or a in circles_xy)
                manifest_items.append(
                    {
                        "src": fname,
                        "caption": (
                            f"{sec_i}/{new_goldens}: {tri[0]} — {tri[1]} — {tri[2]} "
                            f"({n_structs} ancestor lines/circles)"
                        ),
                        **meta,
                    }
                )

            size_counts = sorted(
                size_groups.values(),
                key=lambda item: (-item["count"], float(item["a_num"])),
            )
            _render_square_svg(
                pts_xy=pts_xy,
                lines_xy=lines_xy,
                circles_xy=circles_xy,
                anc_keys=ov_anc,
                highlight_segments=ov_segs,
                highlight_pts=list(ov_pts.items()),
                out_path=pair_dir / "overlay.svg",
                show_labels=False,
            )
            overlay_item: dict[str, Any] = {
                "src": "overlay.svg",
                "caption": (
                    f"Pair {p_idx:02d} ({pt_p} — {pt_q}) Overlay: "
                    f"{new_goldens} new golden sections & ancestors"
                ),
                "stats": {
                    "pair_idx": p_idx,
                    "pair": f"{pt_p} — {pt_q}",
                    "new_pts": new_pts,
                    "new_lines": new_lines,
                    "new_circles": new_circles,
                    "new_goldens": new_goldens,
                    "cum_pts": cum_pts,
                    "cum_lines": cum_lines,
                    "cum_circles": cum_circles,
                    "cum_goldens": cum_goldens,
                    "size_counts": size_counts,
                },
            }
            full_manifest = [overlay_item, *manifest_items]
            (pair_dir / "manifest.json").write_text(
                json.dumps(full_manifest, indent=2),
                encoding="utf-8",
            )

        summaries.append(
            {
                "pair_idx": p_idx,
                "pt_p": pt_p,
                "pt_q": pt_q,
                "new_pts": new_pts,
                "new_lines": new_lines,
                "new_circles": new_circles,
                "new_goldens": new_goldens,
                "cum_pts": cum_pts,
                "cum_lines": cum_lines,
                "cum_circles": cum_circles,
                "cum_goldens": cum_goldens,
                "has_manifest": new_goldens > 0,
            }
        )

    return summaries


_SUP_MAP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUB_MAP = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _phi_power_label(power: int) -> str:
    """Format a power of phi cleanly with Unicode superscripts."""
    if power == 0:
        return "1"
    if power == 1:
        return "φ"
    return f"φ{str(power).translate(_SUP_MAP)}"


def _pt_label(idx: int) -> str:
    """Format a ladder point label with Unicode subscripts."""
    return f"P{str(idx).translate(_SUB_MAP)}"


def _render_k14_twin_svg(
    exp_x: list[float],
    con_x: list[float],
    y0: float,
    out_path: Path,
) -> Path:
    """Render the full symmetric panorama of the twin 14-segment Lucas-29 ladders."""
    width, height = 1200, 460
    pad_x = 48.0
    x_min, x_max = -30.8, 30.8
    scale = (width - 2.0 * pad_x) / (x_max - x_min)
    base_y = 326.0

    def tx(x: float) -> float:
        return pad_x + (x - x_min) * scale

    def ty(y: float) -> float:
        return base_y - (y - y0) * scale

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" height="100%" class="levels-svg">',
        f'<defs><clipPath id="twin-clip"><rect x="0" y="0" width="{width}" height="{height}"/>'
        "</clipPath></defs>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0b0e14"/>',
        '<g clip-path="url(#twin-clip)">',
    ]

    # Subtle axes and Level-1 Vesica reference at center
    parts.append(
        f'<line x1="{tx(0.0):.2f}" y1="36" x2="{tx(0.0):.2f}" y2="415" '
        'stroke="#2a394f" stroke-width="1.2" stroke-dasharray="5,5"/>'
    )
    parts.append(
        f'<line x1="{tx(x_min):.2f}" y1="{ty(0.0):.2f}" x2="{tx(x_max):.2f}" y2="{ty(0.0):.2f}" '
        'stroke="#1d2838" stroke-width="1.0"/>'
    )
    for cx_v in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{tx(cx_v):.2f}" cy="{ty(0.0):.2f}" r="{1.0 * scale:.2f}" '
            'fill="none" stroke="#ff4dff" stroke-width="1.4" stroke-opacity="0.65"/>'
        )
    parts.append(
        f'<line x1="{tx(x_min):.2f}" y1="{base_y:.2f}" x2="{tx(x_max):.2f}" y2="{base_y:.2f}" '
        'stroke="#4cc9f0" stroke-width="1.2" stroke-opacity="0.55"/>'
    )

    # Twin semicircular golden arches & baseline segments
    for xs in (con_x, exp_x):
        for m in range(len(xs) - 1):
            x0, x1 = xs[m], xs[m + 1]
            sx0, sx1 = tx(x0), tx(x1)
            r_px = (sx1 - sx0) / 2.0
            color = "#ffd166" if m % 2 == 0 else "#f77f00"
            if r_px >= 1.2:
                parts.append(
                    f'<path d="M {sx0:.2f} {base_y:.2f} A {r_px:.2f} {r_px:.2f} 0 0 1 '
                    f'{sx1:.2f} {base_y:.2f}" fill="{color}" fill-opacity="0.07" '
                    f'stroke="{color}" stroke-width="2.0" stroke-opacity="0.92"/>'
                )
            parts.append(
                f'<line x1="{sx0:.2f}" y1="{base_y:.2f}" x2="{sx1:.2f}" y2="{base_y:.2f}" '
                f'stroke="{color}" stroke-width="4.2" stroke-linecap="round"/>'
            )

        for idx, x in enumerate(xs):
            sx = tx(x)
            r_dot = 3.6 if abs(x) >= 2.0 or idx in (0, 14) else 2.0
            parts.append(
                f'<circle cx="{sx:.2f}" cy="{base_y:.2f}" r="{r_dot:.1f}" '
                'fill="#f8f9fa" stroke="#0b0e14" stroke-width="1.2"/>'
            )

    # Clean span brackets under each wing
    bracket_y = 382.0
    for xs, label, wing_title in (
        (con_x, "span = L₇ = 29", "Contracting wing · 14 segments (15 points)"),
        (exp_x, "span = L₇ = 29", "Expanding wing · 14 segments (15 points)"),
    ):
        sx0, sx1 = tx(xs[0]), tx(xs[-1])
        mid_x = (sx0 + sx1) / 2.0
        parts.append(
            f'<line x1="{sx0:.2f}" y1="{bracket_y - 10:.2f}" x2="{sx0:.2f}" '
            f'y2="{bracket_y + 6:.2f}" stroke="#ffd166" stroke-width="1.6"/>'
        )
        parts.append(
            f'<line x1="{sx1:.2f}" y1="{bracket_y - 10:.2f}" x2="{sx1:.2f}" '
            f'y2="{bracket_y + 6:.2f}" stroke="#ffd166" stroke-width="1.6"/>'
        )
        parts.append(
            f'<line x1="{sx0:.2f}" y1="{bracket_y:.2f}" x2="{sx1:.2f}" '
            f'y2="{bracket_y:.2f}" stroke="#ffd166" stroke-width="1.6" stroke-opacity="0.8"/>'
        )
        parts.append(
            f'<text x="{mid_x:.2f}" y="{bracket_y + 24:.2f}" fill="#ffd166" '
            'font-family="monospace" font-size="14" font-weight="bold" '
            f'text-anchor="middle">{escape(label)}</text>'
        )
        parts.append(
            f'<text x="{mid_x:.2f}" y="110" fill="#cdd6f4" '
            'font-family="monospace" font-size="13" text-anchor="middle">'
            f"{escape(wing_title)}</text>"
        )
        # Endpoint coordinate ticks (offset inner endpoints to avoid overlap near x=0)
        is_left_wing = xs[0] < 0.0
        left_anchor = "middle" if is_left_wing else "start"
        right_anchor = "end" if is_left_wing else "middle"
        left_x = sx0 if is_left_wing else sx0 + 6.0
        right_x = sx1 - 6.0 if is_left_wing else sx1
        parts.append(
            f'<text x="{left_x:.2f}" y="{bracket_y - 16:.2f}" fill="#8be9fd" '
            f'font-family="monospace" font-size="11" text-anchor="{left_anchor}">'
            f"{xs[0]:.3f}</text>"
        )
        parts.append(
            f'<text x="{right_x:.2f}" y="{bracket_y - 16:.2f}" fill="#8be9fd" '
            f'font-family="monospace" font-size="11" text-anchor="{right_anchor}">'
            f"{xs[-1]:.3f}</text>"
        )

    # Power callouts above the largest 4 arches on each wing
    for xs, powers in (
        (exp_x, range(-8, 6)),
        (con_x, range(5, -9, -1)),
    ):
        for m, pw in enumerate(powers):
            sx0, sx1 = tx(xs[m]), tx(xs[m + 1])
            r_px = (sx1 - sx0) / 2.0
            if r_px >= 20.0:
                color = "#ffd166" if m % 2 == 0 else "#f77f00"
                parts.append(
                    f'<text x="{(sx0 + sx1) / 2.0:.2f}" y="{base_y - r_px - 10:.2f}" '
                    f'fill="{color}" font-family="monospace" font-size="12" '
                    f'font-weight="bold" text-anchor="middle">{_phi_power_label(pw)}</text>'
                )

    # Center carrier line label
    parts.append(
        f'<text x="{tx(0.0):.2f}" y="44" fill="#f8f9fa" '
        'font-family="monospace" font-size="15" font-weight="bold" text-anchor="middle">'
        "Orbit 3265 · Twin 14-Segment Progressive Golden Ladders</text>"
    )
    parts.append(
        f'<text x="{tx(0.0):.2f}" y="68" fill="#4cc9f0" '
        'font-family="monospace" font-size="13" text-anchor="middle">'
        "y = (√15 − √3)/4 = √3 / (2φ) ≈ 0.535233   ·   φ⁻⁸ … 1 … φ⁵</text>"
    )
    parts.append(
        f'<text x="{tx(0.0):.2f}" y="434" fill="#94a3b8" '
        'font-family="monospace" font-size="11" text-anchor="middle">'
        "x = 0 (D2 reflection axis · Level-1 Vesica shown in magenta at center)</text>"
    )

    parts.append("</g></svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def _render_k14_scales_svg(exp_x: list[float], out_path: Path) -> Path:
    """Render a 3-tier telescopic zoom plate of the expanding k=14 golden ladder."""
    width, height = 1200, 1080
    plot_x0, plot_x1 = 76.0, 1124.0
    plot_w = plot_x1 - plot_x0

    tiers = [
        (8, 14, 336.0, "Tier 1 · Outer scale", "P₈ – P₁₄  (1 … φ⁵)"),
        (4, 10, 676.0, "Tier 2 · Middle scale (×φ⁴ ≈ 6.85×)", "P₄ – P₁₀  (φ⁻⁴ … φ¹)"),
        (0, 6, 1016.0, "Tier 3 · Inner scale (×φ⁸ ≈ 46.98×)", "P₀ – P₆  (φ⁻⁸ … φ⁻³)"),
    ]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" height="100%" class="levels-svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#0b0e14"/>',
        '<text x="600" y="36" fill="#f8f9fa" font-family="monospace" font-size="16" '
        'font-weight="bold" text-anchor="middle">'
        "Telescopic Self-Similarity · Expanding Wing (P₀ → P₁₄)</text>",
        '<text x="600" y="58" fill="#94a3b8" font-family="monospace" font-size="12" '
        'text-anchor="middle">'
        "Each tier zooms by φ⁴ ≈ 6.854× on the overlapping 2-segment window</text>",
    ]

    def _map_tier(x: float, x0: float, x1: float) -> float:
        return plot_x0 + ((x - x0) / (x1 - x0)) * plot_w

    # Zoom-connector bands between adjacent tiers (true circular arch clearance)
    for idx in range(len(tiers) - 1):
        p_lo_top, p_hi_top, y_top, _, _ = tiers[idx]
        p_lo_bot, p_hi_bot, y_bot, _, _ = tiers[idx + 1]
        ov_lo, ov_hi = p_lo_top, p_hi_bot  # exact 2-segment overlap window
        xt0 = _map_tier(exp_x[ov_lo], exp_x[p_lo_top], exp_x[p_hi_top])
        xt1 = _map_tier(exp_x[ov_hi], exp_x[p_lo_top], exp_x[p_hi_top])
        xb0 = plot_x0
        xb1 = plot_x1
        yb_top = y_top + 48.0
        yb_bot = y_bot - 252.0
        parts.append(
            f'<polygon points="{xt0:.2f},{yb_top:.2f} {xt1:.2f},{yb_top:.2f} '
            f'{xb1:.2f},{yb_bot:.2f} {xb0:.2f},{yb_bot:.2f}" '
            'fill="#4cc9f0" fill-opacity="0.06" stroke="none"/>'
        )
        parts.append(
            f'<line x1="{xt0:.2f}" y1="{yb_top:.2f}" x2="{xb0:.2f}" y2="{yb_bot:.2f}" '
            'stroke="#4cc9f0" stroke-width="1.2" stroke-dasharray="5,4" stroke-opacity="0.6"/>'
        )
        parts.append(
            f'<line x1="{xt1:.2f}" y1="{yb_top:.2f}" x2="{xb1:.2f}" y2="{yb_bot:.2f}" '
            'stroke="#4cc9f0" stroke-width="1.2" stroke-dasharray="5,4" stroke-opacity="0.6"/>'
        )

    # Render each tier strip
    for p_lo, p_hi, base_y, title, subtitle in tiers:
        x0, x1 = exp_x[p_lo], exp_x[p_hi]
        parts.append(
            f'<text x="{plot_x0:.2f}" y="{base_y - 236:.2f}" fill="#4cc9f0" '
            f'font-family="monospace" font-size="13" font-weight="bold">{escape(title)}</text>'
        )
        parts.append(
            f'<text x="{plot_x1:.2f}" y="{base_y - 236:.2f}" fill="#cbd5e1" '
            f'font-family="monospace" font-size="12" text-anchor="end">{escape(subtitle)}</text>'
        )
        parts.append(
            f'<line x1="{plot_x0 - 24:.2f}" y1="{base_y:.2f}" '
            f'x2="{plot_x1 + 24:.2f}" y2="{base_y:.2f}" '
            'stroke="#2a394f" stroke-width="1.2"/>'
        )

        # Semicircular golden arches and power labels (segments p_lo .. p_hi-1)
        for seg_idx in range(p_lo, p_hi):
            local_m = seg_idx - p_lo
            sx0 = _map_tier(exp_x[seg_idx], x0, x1)
            sx1 = _map_tier(exp_x[seg_idx + 1], x0, x1)
            r_px = (sx1 - sx0) / 2.0
            color = "#ffd166" if seg_idx % 2 == 0 else "#f77f00"
            parts.append(
                f'<path d="M {sx0:.2f} {base_y:.2f} A {r_px:.2f} {r_px:.2f} 0 0 1 '
                f'{sx1:.2f} {base_y:.2f}" fill="{color}" fill-opacity="0.09" '
                f'stroke="{color}" stroke-width="2.6"/>'
            )
            parts.append(
                f'<line x1="{sx0:.2f}" y1="{base_y:.2f}" x2="{sx1:.2f}" y2="{base_y:.2f}" '
                f'stroke="{color}" stroke-width="5.2" stroke-linecap="round"/>'
            )
            pw_lbl = _phi_power_label(seg_idx - 8)
            mid_x = (sx0 + sx1) / 2.0
            if local_m >= 2:
                lbl_y = base_y - r_px - 11.0
                parts.append(
                    f'<text x="{mid_x:.2f}" y="{lbl_y:.2f}" fill="{color}" '
                    'font-family="monospace" font-size="13" font-weight="bold" '
                    f'text-anchor="middle">{pw_lbl}</text>'
                )
            else:
                lbl_y = base_y - r_px - (44.0 if local_m == 0 else 26.0)
                parts.append(
                    f'<line x1="{mid_x:.2f}" y1="{base_y - r_px - 2.0:.2f}" '
                    f'x2="{mid_x:.2f}" y2="{lbl_y + 4.0:.2f}" '
                    f'stroke="{color}" stroke-width="1.0" stroke-opacity="0.65"/>'
                )
                parts.append(
                    f'<text x="{mid_x:.2f}" y="{lbl_y:.2f}" fill="{color}" '
                    'font-family="monospace" font-size="12" font-weight="bold" '
                    f'text-anchor="middle">{pw_lbl}</text>'
                )

        # Vertices & clean staggered labels below baseline
        for pt_idx in range(p_lo, p_hi + 1):
            local_i = pt_idx - p_lo
            sx = _map_tier(exp_x[pt_idx], x0, x1)
            parts.append(
                f'<circle cx="{sx:.2f}" cy="{base_y:.2f}" r="5.5" '
                'fill="#0b0e14" stroke="#ffd166" stroke-width="2.2"/>'
            )
            parts.append(
                f'<circle cx="{sx:.2f}" cy="{base_y:.2f}" r="2.2" fill="#f8f9fa"/>'
            )
            dy = 22.0 if local_i != 1 else 40.0
            parts.append(
                f'<text x="{sx:.2f}" y="{base_y + dy:.2f}" fill="#f8f9fa" '
                'font-family="monospace" font-size="12" font-weight="bold" '
                f'text-anchor="middle">{_pt_label(pt_idx)}</text>'
            )
            if local_i in (0, 2, 4, 6):
                parts.append(
                    f'<text x="{sx:.2f}" y="{base_y + 39.0:.2f}" fill="#94a3b8" '
                    'font-family="monospace" font-size="10" text-anchor="middle">'
                    f"x={exp_x[pt_idx]:.3f}</text>"
                )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def _render_k14_core_svg(
    exp_x: list[float],
    y0: float,
    parent_lines: list[tuple[int, tuple[float, float], tuple[float, float]]],
    out_path: Path,
) -> Path:
    """Render the square Vesica core showing the 15 exact Level-3 parent lines."""
    size = 1000
    x_min, x_max = -1.8, 4.8
    y_min = -2.4
    scale = size / (x_max - x_min)

    def tx(x: float) -> float:
        return (x - x_min) * scale

    def ty(y: float) -> float:
        return size - (y - y_min) * scale

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="100%" height="100%" class="levels-svg">',
        f'<defs><clipPath id="core-clip"><rect x="0" y="0" width="{size}" height="{size}"/>'
        "</clipPath></defs>",
        f'<rect x="0" y="0" width="{size}" height="{size}" fill="#0b0e14"/>',
        '<g clip-path="url(#core-clip)">',
    ]

    # Subtle coordinate axes
    parts.append(
        f'<line x1="{tx(0.0):.2f}" y1="0" x2="{tx(0.0):.2f}" y2="{size}" '
        'stroke="#1d2838" stroke-width="1.0" stroke-dasharray="4,5"/>'
    )
    parts.append(
        f'<line x1="0" y1="{ty(0.0):.2f}" x2="{size}" y2="{ty(0.0):.2f}" '
        'stroke="#1d2838" stroke-width="1.0" stroke-dasharray="4,5"/>'
    )

    # All 15 exact Level-3 parent lines that birth P0..P14
    span = 20.0
    for _sid, p1, p2 in parent_lines:
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        norm = math.hypot(dx, dy)
        if norm == 0.0:
            continue
        ux, uy = dx / norm, dy / norm
        mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
        parts.append(
            f'<line x1="{tx(mx - ux * span):.2f}" y1="{ty(my - uy * span):.2f}" '
            f'x2="{tx(mx + ux * span):.2f}" y2="{ty(my + uy * span):.2f}" '
            'stroke="#4cc9f0" stroke-width="1.35" stroke-opacity="0.58"/>'
        )

    # Level-1 Vesica circles centered at A and B
    for cx_v in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{tx(cx_v):.2f}" cy="{ty(0.0):.2f}" r="{1.0 * scale:.2f}" '
            'fill="none" stroke="#ff4dff" stroke-width="2.0" stroke-opacity="0.72"/>'
        )

    # Horizontal carrier line y = sqrt(3)/(2*phi)
    sy0 = ty(y0)
    parts.append(
        f'<line x1="0" y1="{sy0:.2f}" x2="{size}" y2="{sy0:.2f}" '
        'stroke="#8be9fd" stroke-width="2.0" stroke-opacity="0.88"/>'
    )

    # Illuminated ladder segments and upper semicircular arches inside frame
    for m in range(len(exp_x) - 1):
        x0, x1 = exp_x[m], exp_x[m + 1]
        if x0 > x_max:
            break
        sx0, sx1 = tx(x0), tx(x1)
        r_px = (sx1 - sx0) / 2.0
        color = "#ffd166" if m % 2 == 0 else "#f77f00"
        if r_px >= 2.0:
            parts.append(
                f'<path d="M {sx0:.2f} {sy0:.2f} A {r_px:.2f} {r_px:.2f} 0 0 1 '
                f'{sx1:.2f} {sy0:.2f}" fill="{color}" fill-opacity="0.08" '
                f'stroke="{color}" stroke-width="2.4" stroke-opacity="0.95"/>'
            )
        parts.append(
            f'<line x1="{sx0:.2f}" y1="{sy0:.2f}" x2="{sx1:.2f}" y2="{sy0:.2f}" '
            f'stroke="{color}" stroke-width="4.8" stroke-linecap="round"/>'
        )

    # Vertices along the ladder inside frame
    milestone_offsets = {0: 30.0, 4: 52.0, 6: 30.0, 8: 30.0, 9: 30.0, 10: 30.0}
    for idx, x in enumerate(exp_x):
        if x > x_max:
            break
        sx = tx(x)
        is_key = idx in milestone_offsets
        parts.append(
            f'<circle cx="{sx:.2f}" cy="{sy0:.2f}" r="{5.5 if is_key else 3.2:.1f}" '
            'fill="#0b0e14" stroke="#ffd166" stroke-width="2.0"/>'
        )
        parts.append(
            f'<circle cx="{sx:.2f}" cy="{sy0:.2f}" r="{2.2 if is_key else 1.2:.1f}" '
            'fill="#f8f9fa"/>'
        )
        if is_key:
            dy = milestone_offsets[idx]
            if dy > 36.0:
                parts.append(
                    f'<line x1="{sx:.2f}" y1="{sy0 + 7:.2f}" '
                    f'x2="{sx:.2f}" y2="{sy0 + dy - 16:.2f}" '
                    'stroke="#ffd166" stroke-width="1.0" stroke-opacity="0.65"/>'
                )
            parts.append(
                f'<text x="{sx:.2f}" y="{sy0 + dy:.2f}" fill="#ffd166" '
                'stroke="#0b0e14" stroke-width="4" stroke-linejoin="round" '
                'paint-order="stroke fill" font-family="monospace" font-size="14" '
                f'font-weight="bold" text-anchor="middle">{_pt_label(idx)}</text>'
            )

    # Given points A and B
    for pid, gx in (("A", -0.5), ("B", 0.5)):
        sx, sy = tx(gx), ty(0.0)
        parts.append(
            f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="6.0" '
            'fill="#0b0e14" stroke="#ff4dff" stroke-width="2.4"/>'
        )
        parts.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="2.4" fill="#f8f9fa"/>')
        parts.append(
            f'<text x="{sx:.2f}" y="{sy + 26:.2f}" fill="#ff4dff" '
            'stroke="#0b0e14" stroke-width="4" stroke-linejoin="round" '
            'paint-order="stroke fill" font-family="monospace" font-size="15" '
            f'font-weight="bold" text-anchor="middle">{pid}</text>'
        )

    # Carrier line annotation
    parts.append(
        f'<text x="24" y="{sy0 - 12:.2f}" fill="#8be9fd" '
        'stroke="#0b0e14" stroke-width="4" stroke-linejoin="round" '
        'paint-order="stroke fill" font-family="monospace" font-size="13" '
        'font-weight="bold">y = √3 / (2φ)</text>'
    )
    parts.append(
        '<text x="24" y="34" fill="#f8f9fa" '
        'stroke="#0b0e14" stroke-width="4" stroke-linejoin="round" '
        'paint-order="stroke fill" font-family="monospace" font-size="14" '
        'font-weight="bold">Orbit 3265 · 15 Exact Level-3 Parent Lines</text>'
    )
    parts.append(
        '<text x="24" y="56" fill="#94a3b8" '
        'stroke="#0b0e14" stroke-width="4" stroke-linejoin="round" '
        'paint-order="stroke fill" font-family="monospace" font-size="12">'
        "Cyan: parent lines birthing P₀–P₁₄ · Magenta: Level-1 Vesica</text>"
    )

    parts.append("</g></svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_l3_progressive_range_svgs(
    sections_dir: Path,
    structures_path: Path,
    out_dir: Path,
    *,
    orbit_id: int = 3265,
) -> list[Path]:
    """Export three SVG plates illustrating the record twin k=14 progressive golden ladders.

    Generates:
        - ``l3_range_k14_twin.svg`` (1200×460 symmetric panorama, Lucas span 29)
        - ``l3_range_k14_scales.svg`` (1200×680 3-tier telescopic zoom plate)
        - ``l3_range_k14_core.svg`` (1000×1000 square Vesica core with 15 parent lines)

    Args:
        sections_dir: Directory containing Tier B ``orbit_*.npz`` archives.
        structures_path: Path to ``l3_structures.json``.
        out_dir: Output directory for the three SVG plates.
        orbit_id: Target D2 orbit ID (default ``3265``).

    Returns:
        List of the three written SVG file paths.
    """
    npz_path = sections_dir / f"orbit_{orbit_id:04d}.npz"
    with np.load(npz_path) as data:
        triples = data["triples"]
        pt_s = data["pt_s"]
        pt_x = data["pt_x"]
        pt_y = data["pt_y"]
        pt_kind = data["pt_kind"]
        pt_sid = data["pt_struct_id"]

    _, _, longs, _ = extract_progressive_ranges_from_triples(
        triples,
        pt_s,
        min_segments=3,
        top_min_segments=14,
    )
    exp_rec = next(item for item in longs if item["direction"] == "expanding")
    con_rec = next(item for item in longs if item["direction"] == "contracting")
    exp_pts = exp_rec["point_indices"]
    con_pts = con_rec["point_indices"]
    assert isinstance(exp_pts, list) and isinstance(con_pts, list)

    exp_x = [float(pt_x[i]) for i in exp_pts]
    con_x = [float(pt_x[i]) for i in con_pts]
    y0 = float(pt_y[exp_pts[0]])

    raw = json.loads(structures_path.read_text(encoding="utf-8"))
    lines_srepr: list[str] = raw["lines"]
    parent_lines: list[tuple[int, tuple[float, float], tuple[float, float]]] = []
    for idx in exp_pts:
        if int(pt_kind[idx]) != 0:
            continue
        sid = int(pt_sid[idx])
        line_obj: sp.Line = sp.sympify(lines_srepr[sid])
        p1 = (float(line_obj.p1.x.evalf()), float(line_obj.p1.y.evalf()))
        p2 = (float(line_obj.p2.x.evalf()), float(line_obj.p2.y.evalf()))
        parent_lines.append((sid, p1, p2))

    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _render_k14_twin_svg(exp_x, con_x, y0, out_dir / "l3_range_k14_twin.svg"),
        _render_k14_scales_svg(exp_x, out_dir / "l3_range_k14_scales.svg"),
        _render_k14_core_svg(exp_x, y0, parent_lines, out_dir / "l3_range_k14_core.svg"),
    ]


def export_l3_k14_full_ancestors_svg(
    sections_dir: Path,
    structures_path: Path,
    out_path: Path,
    *,
    orbit_id: int = 3265,
) -> Path:
    """Export the 4-layer vector proof plate tracing orbit 3265 k=14 back to A and B."""
    npz_path = sections_dir / f"orbit_{orbit_id:04d}.npz"
    with np.load(npz_path) as data:
        triples = data["triples"]
        pt_s = data["pt_s"]
        pt_x = data["pt_x"]
        pt_y = data["pt_y"]
        pt_sid = data["pt_struct_id"]
        rep_li = int(data["rep_line_idx"])

    _, _, longs, _ = extract_progressive_ranges_from_triples(
        triples, pt_s, min_segments=3, top_min_segments=14
    )
    exp_pts = next(item for item in longs if item["direction"] == "expanding")["point_indices"]
    assert isinstance(exp_pts, list)
    exp_x = [float(pt_x[i]) for i in exp_pts]
    y0 = float(pt_y[exp_pts[0]])

    m2 = build_level(2)
    l2_xy: dict[str, tuple[float, float]] = {
        m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points
    }
    l2_lines_xy: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
        m2[ln].ID: (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        )
        for ln in m2.lines
    }
    l2_circles_xy: dict[str, tuple[tuple[float, float], float]] = {
        m2[c].ID: ((float(c.center.x.evalf()), float(c.center.y.evalf())), float(c.radius.evalf()))
        for c in m2.circles
    }
    l2_id_list = list(l2_xy.keys())
    l2_xy_arr = np.asarray(list(l2_xy.values()), dtype=np.float64)

    raw = json.loads(structures_path.read_text(encoding="utf-8"))
    lines_srepr: list[str] = raw["lines"]

    # Map carrier + 15 parent lines to their L2 defining points
    l3_parent_segs: list[tuple[int, str, str, tuple[float, float], tuple[float, float]]] = []
    l2_used: set[str] = set()
    for p_ord, idx in enumerate(exp_pts):
        sid = int(pt_sid[idx])
        line_obj: sp.Line = sp.sympify(lines_srepr[sid])
        p1 = (float(line_obj.p1.x.evalf()), float(line_obj.p1.y.evalf()))
        p2 = (float(line_obj.p2.x.evalf()), float(line_obj.p2.y.evalf()))
        pids: list[str] = []
        for px, py in (p1, p2):
            dists = np.hypot(l2_xy_arr[:, 0] - px, l2_xy_arr[:, 1] - py)
            bi = int(np.argmin(dists))
            if dists[bi] < 1e-8:
                pid = l2_id_list[bi]
                l2_used.add(pid)
                pids.append(pid)
            else:
                pids.append("")
        l3_parent_segs.append((p_ord, pids[0], pids[1], p1, p2))

    # Also add carrier defining points
    carrier_obj: sp.Line = sp.sympify(lines_srepr[rep_li])
    for pt in (carrier_obj.p1, carrier_obj.p2):
        px, py = float(pt.x.evalf()), float(pt.y.evalf())
        dists = np.hypot(l2_xy_arr[:, 0] - px, l2_xy_arr[:, 1] - py)
        bi = int(np.argmin(dists))
        if dists[bi] < 1e-8:
            l2_used.add(l2_id_list[bi])

    # Trace minimal L2 ancestor lines & circles birthing those 24 L2 points
    l2_anc_lines: set[str] = set()
    l2_anc_circles: set[str] = set()
    l2_by_id = {m2[el].ID: el for el in (*m2.points, *m2.lines, *m2.circles)}
    for pid in l2_used:
        el = l2_by_id.get(pid)
        if el is None:
            continue
        parents = getattr(m2[el], "parents", None) or {}
        for par in parents:
            par_id = m2[par].ID
            if par_id in l2_lines_xy:
                l2_anc_lines.add(par_id)
            elif par_id in l2_circles_xy:
                l2_anc_circles.add(par_id)

    size = 1200
    x_min, x_max = -3.2, 5.2
    y_min = -3.6
    scale = size / (x_max - x_min)

    def tx(x: float) -> float:
        return (x - x_min) * scale

    def ty(y: float) -> float:
        return size - (y - y_min) * scale

    def _inf_line(p1: tuple[float, float], p2: tuple[float, float]) -> str | None:
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        norm = math.hypot(dx, dy)
        if norm == 0.0:
            return None
        ux, uy = dx / norm, dy / norm
        mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
        sp_half = 24.0
        return (
            f'x1="{tx(mx - ux * sp_half):.2f}" y1="{ty(my - uy * sp_half):.2f}" '
            f'x2="{tx(mx + ux * sp_half):.2f}" y2="{ty(my + uy * sp_half):.2f}"'
        )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="100%" height="100%" class="levels-svg">',
        f'<defs><clipPath id="anc-clip"><rect x="0" y="0" width="{size}" height="{size}"/>'
        "</clipPath></defs>",
        f'<rect x="0" y="0" width="{size}" height="{size}" fill="#0b0e14"/>',
        '<g clip-path="url(#anc-clip)">',
    ]

    # Layer 1: Minimal Level-2 ancestor circles & lines (deep violet)
    for cid in sorted(l2_anc_circles):
        (cx, cy), cr = l2_circles_xy[cid]
        parts.append(
            f'<circle cx="{tx(cx):.2f}" cy="{ty(cy):.2f}" r="{cr * scale:.2f}" '
            'fill="none" stroke="#7b61ff" stroke-width="1.2" stroke-opacity="0.34"/>'
        )
    for lid in sorted(l2_anc_lines):
        attrs = _inf_line(*l2_lines_xy[lid])
        if attrs:
            parts.append(
                f'<line {attrs} stroke="#7b61ff" stroke-width="1.1" '
                'stroke-opacity="0.32" stroke-dasharray="6,5"/>'
            )

    # Layer 0: Level-1 Vesica circles (magenta)
    for cx_v in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{tx(cx_v):.2f}" cy="{ty(0.0):.2f}" r="{1.0 * scale:.2f}" '
            'fill="none" stroke="#ff4dff" stroke-width="2.1" stroke-opacity="0.72"/>'
        )

    # Layer 2: 15 Level-3 parent lines (cyan, with 4-ray pencil from D in bright teal)
    for p_ord, pid1, pid2, p1, p2 in l3_parent_segs:
        attrs = _inf_line(p1, p2)
        if not attrs:
            continue
        is_d_pencil = p_ord in (5, 6, 7, 8) and ("D" in (pid1, pid2))
        if is_d_pencil:
            parts.append(
                f'<line {attrs} stroke="#00f5d4" stroke-width="2.1" stroke-opacity="0.90"/>'
            )
        else:
            parts.append(
                f'<line {attrs} stroke="#4cc9f0" stroke-width="1.25" stroke-opacity="0.48"/>'
            )

    # Horizontal carrier line [K4 — F7]
    sy0 = ty(y0)
    parts.append(
        f'<line x1="0" y1="{sy0:.2f}" x2="{size}" y2="{sy0:.2f}" '
        'stroke="#8be9fd" stroke-width="1.9" stroke-opacity="0.88"/>'
    )

    # Layer 3: Gold / amber k=14 progressive ladder segments & semicircular arches
    for m in range(len(exp_x) - 1):
        x0, x1 = exp_x[m], exp_x[m + 1]
        if x0 > x_max:
            break
        sx0, sx1 = tx(x0), tx(x1)
        r_px = (sx1 - sx0) / 2.0
        color = "#ffd166" if m % 2 == 0 else "#f77f00"
        if r_px >= 2.0:
            parts.append(
                f'<path d="M {sx0:.2f} {sy0:.2f} A {r_px:.2f} {r_px:.2f} 0 0 1 '
                f'{sx1:.2f} {sy0:.2f}" fill="{color}" fill-opacity="0.08" '
                f'stroke="{color}" stroke-width="2.6" stroke-opacity="0.96"/>'
            )
        parts.append(
            f'<line x1="{sx0:.2f}" y1="{sy0:.2f}" x2="{sx1:.2f}" y2="{sy0:.2f}" '
            f'stroke="{color}" stroke-width="5.0" stroke-linecap="round"/>'
        )

    # L2 defining points (24 total)
    hub_labels = {"A", "B", "D", "F", "J", "M", "K4", "B3"}
    for pid in sorted(l2_used):
        px, py = l2_xy[pid]
        sx, sy = tx(px), ty(py)
        if not (-20 <= sx <= size + 20 and -20 <= sy <= size + 20):
            continue
        is_hub = pid in hub_labels
        col = "#00f5d4" if pid == "D" else ("#ff4dff" if pid in ("A", "B") else "#b39dff")
        parts.append(
            f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="{6.2 if is_hub else 4.2:.1f}" '
            f'fill="#0b0e14" stroke="{col}" stroke-width="2.0"/>'
        )
        parts.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="2.0" fill="#f8f9fa"/>')
        if is_hub:
            dy = -12 if pid in ("D", "F", "K4") else 22
            parts.append(
                f'<text x="{sx:.2f}" y="{sy + dy:.2f}" fill="{col}" '
                'stroke="#0b0e14" stroke-width="4" stroke-linejoin="round" '
                'paint-order="stroke fill" font-family="monospace" font-size="14" '
                f'font-weight="bold" text-anchor="middle">{escape(pid)}</text>'
            )

    # Ensure A and B are always visible as seeds even if A is in l2_used and B is not
    for seed_id, gx in (("A", -0.5), ("B", 0.5)):
        if seed_id not in l2_used:
            sx, sy = tx(gx), ty(0.0)
            parts.append(
                f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="6.2" '
                'fill="#0b0e14" stroke="#ff4dff" stroke-width="2.2"/>'
            )
            parts.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="2.2" fill="#f8f9fa"/>')
            parts.append(
                f'<text x="{sx:.2f}" y="{sy + 24:.2f}" fill="#ff4dff" '
                'stroke="#0b0e14" stroke-width="4" stroke-linejoin="round" '
                'paint-order="stroke fill" font-family="monospace" font-size="14" '
                f'font-weight="bold" text-anchor="middle">{seed_id}</text>'
            )

    # Ladder point markers P0..P10
    p_labels = {0: 26, 4: 48, 6: 26, 8: 26, 9: 26, 10: 26}
    for idx, x in enumerate(exp_x):
        if x > x_max:
            break
        sx = tx(x)
        is_key = idx in p_labels
        parts.append(
            f'<circle cx="{sx:.2f}" cy="{sy0:.2f}" r="{5.0 if is_key else 3.0:.1f}" '
            'fill="#0b0e14" stroke="#ffd166" stroke-width="2.0"/>'
        )
        if is_key:
            dy = p_labels[idx]
            parts.append(
                f'<text x="{sx:.2f}" y="{sy0 + dy:.2f}" fill="#ffd166" '
                'stroke="#0b0e14" stroke-width="4" stroke-linejoin="round" '
                'paint-order="stroke fill" font-family="monospace" font-size="13" '
                f'font-weight="bold" text-anchor="middle">{_pt_label(idx)}</text>'
            )

    # Crisp dark-backed legend card top-left
    parts.append(
        '<rect x="24" y="24" width="520" height="122" rx="8" '
        'fill="#05070c" fill-opacity="0.88" stroke="#2a394f" stroke-width="1.2"/>'
    )
    legend_rows = [
        ("Orbit 3265 · Complete 4-Layer Ancestor Proof (k = 14)", "#f8f9fa", 14, True, 52),
        ("Gold/Amber: 14-segment progressive ladder (L₇ = 29)", "#ffd166", 12, False, 76),
        (
            "Teal: 4-ray pencil from D births P₅–P₈ · Cyan: other 11 L3 lines",
            "#00f5d4",
            12,
            False,
            98,
        ),
        (
            "Violet: minimal L2 ancestors (24/203 pts) · Magenta: L1 Vesica",
            "#b39dff",
            12,
            False,
            120,
        ),
    ]
    for txt, col, fsz, bold, y_pos in legend_rows:
        wt = ' font-weight="bold"' if bold else ""
        parts.append(
            f'<text x="40" y="{y_pos}" fill="{col}" font-family="monospace" '
            f'font-size="{fsz}"{wt}>{escape(txt)}</text>'
        )

    parts.append("</g></svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_l3_k13_constellation_svg(
    ranges_json_path: Path,
    out_path: Path,
    *,
    extent: float = 42.0,
) -> Path:
    """Export D2-symmetric constellation plate of all 36 record ranges (k=13 and k=14)."""
    pr_data = json.loads(ranges_json_path.read_text(encoding="utf-8"))
    top = [r for r in pr_data.get("top_ranges", []) if int(r["k_segments"]) >= 13]

    # Deduplicate exact D2-expanded segments
    segs_k13: dict[tuple[int, int, int, int], tuple[float, float, float, float]] = {}
    segs_k14: dict[tuple[int, int, int, int], tuple[float, float, float, float]] = {}
    for item in top:
        k_seg = int(item["k_segments"])
        x0, y0 = float(item["xy_start"][0]), float(item["xy_start"][1])
        x1, y1 = float(item["xy_end"][0]), float(item["xy_end"][1])
        dst = segs_k14 if k_seg == 14 else segs_k13
        for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            p_a = (fx * x0, fy * y0)
            p_b = (fx * x1, fy * y1)
            if p_b < p_a:
                p_a, p_b = p_b, p_a
            key = (
                round(p_a[0] * 1000),
                round(p_a[1] * 1000),
                round(p_b[0] * 1000),
                round(p_b[1] * 1000),
            )
            dst[key] = (p_a[0], p_a[1], p_b[0], p_b[1])

    size = 1200
    scale = size / (2.0 * extent)

    def tx(x: float) -> float:
        return (x + extent) * scale

    def ty(y: float) -> float:
        return size - (y + extent) * scale

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="100%" height="100%" class="levels-svg">',
        f'<defs><clipPath id="con-clip"><rect x="0" y="0" width="{size}" height="{size}"/>'
        "</clipPath></defs>",
        f'<rect x="0" y="0" width="{size}" height="{size}" fill="#05070c"/>',
        '<g clip-path="url(#con-clip)">',
    ]

    # Subtle radial grid rings at r = 10, 20, 29.23, 40
    for rr, col, dash in (
        (10.0, "#1e293b", "4,6"),
        (20.0, "#1e293b", "4,6"),
        (29.2254, "#ffd166", "6,5"),
        (40.0, "#1e293b", "4,6"),
    ):
        op = "0.42" if rr > 25 and rr < 30 else "0.65"
        parts.append(
            f'<circle cx="{tx(0.0):.2f}" cy="{ty(0.0):.2f}" r="{rr * scale:.2f}" '
            f'fill="none" stroke="{col}" stroke-width="1.1" stroke-dasharray="{dash}" '
            f'stroke-opacity="{op}"/>'
        )
    parts.append(
        f'<line x1="{tx(0.0):.2f}" y1="0" x2="{tx(0.0):.2f}" y2="{size}" '
        'stroke="#1a2434" stroke-width="1.0"/>'
    )
    parts.append(
        f'<line x1="0" y1="{ty(0.0):.2f}" x2="{size}" y2="{ty(0.0):.2f}" '
        'stroke="#1a2434" stroke-width="1.0"/>'
    )

    # Level-1 Vesica at center
    for cx_v in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{tx(cx_v):.2f}" cy="{ty(0.0):.2f}" r="{1.0 * scale:.2f}" '
            'fill="none" stroke="#ff4dff" stroke-width="1.8" stroke-opacity="0.80"/>'
        )

    # All 32 k=13 beams (glow + crisp core in cyan/amber)
    for x0, y0, x1, y1 in segs_k13.values():
        parts.append(
            f'<line x1="{tx(x0):.2f}" y1="{ty(y0):.2f}" x2="{tx(x1):.2f}" y2="{ty(y1):.2f}" '
            'stroke="#4cc9f0" stroke-width="6.5" stroke-opacity="0.18" stroke-linecap="round"/>'
        )
        parts.append(
            f'<line x1="{tx(x0):.2f}" y1="{ty(y0):.2f}" x2="{tx(x1):.2f}" y2="{ty(y1):.2f}" '
            'stroke="#4cc9f0" stroke-width="2.1" stroke-opacity="0.88" stroke-linecap="round"/>'
        )
        parts.append(
            f'<circle cx="{tx(x0):.2f}" cy="{ty(y0):.2f}" r="3.2" fill="#4cc9f0"/>'
        )
        parts.append(
            f'<circle cx="{tx(x1):.2f}" cy="{ty(y1):.2f}" r="3.2" fill="#4cc9f0"/>'
        )

    # All 4 k=14 twin Lucas-29 beams (blazing white-gold!)
    for x0, y0, x1, y1 in segs_k14.values():
        parts.append(
            f'<line x1="{tx(x0):.2f}" y1="{ty(y0):.2f}" x2="{tx(x1):.2f}" y2="{ty(y1):.2f}" '
            'stroke="#ffd166" stroke-width="12.0" stroke-opacity="0.26" stroke-linecap="round"/>'
        )
        parts.append(
            f'<line x1="{tx(x0):.2f}" y1="{ty(y0):.2f}" x2="{tx(x1):.2f}" y2="{ty(y1):.2f}" '
            'stroke="#fff4d1" stroke-width="3.6" stroke-opacity="1.0" stroke-linecap="round"/>'
        )
        parts.append(
            f'<circle cx="{tx(x0):.2f}" cy="{ty(y0):.2f}" r="4.8" '
            'fill="#fff8e7" stroke="#f77f00" stroke-width="1.8"/>'
        )
        parts.append(
            f'<circle cx="{tx(x1):.2f}" cy="{ty(y1):.2f}" r="4.8" '
            'fill="#fff8e7" stroke="#f77f00" stroke-width="1.8"/>'
        )

    # Annotations
    parts.append(
        f'<text x="{size // 2}" y="42" fill="#f8f9fa" font-family="monospace" '
        'font-size="18" font-weight="bold" text-anchor="middle">'
        "Constellation of All 36 Record Progressive Ranges (k ≥ 13)</text>"
    )
    parts.append(
        f'<text x="{size // 2}" y="68" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        "White-gold: 4 twin k=14 Lucas-29 ladders  ·  Cyan: 32 k=13 ladders (D2-expanded)</text>"
    )
    parts.append(
        f'<text x="{tx(0.0):.2f}" y="{ty(29.225) - 10:.2f}" fill="#ffd166" '
        'font-family="monospace" font-size="11" text-anchor="middle">r = 29.23</text>'
    )
    parts.append(
        f'<text x="{size // 2}" y="{size - 26}" fill="#94a3b8" font-family="monospace" '
        'font-size="12" text-anchor="middle">'
        "Window: x, y ∈ [−42, +42] · Outer tips of orbits 275 &amp; 804 extend to r ≈ 108</text>"
    )

    parts.append("</g></svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path



def export_l3_twisted_star_svg(
    sigs_path: Path | str,
    out_path: Path | str,
    *,
    extent: float = 5.5,
) -> Path:
    """Export the 150-line Level 3 twisted 12-fold golden star as a chiral vector SVG.

    Selects all Level 3 lines matching theta_fold in
    {theta*, 30-theta*, 30+theta*, 60-theta*, 60+theta*, 90-theta*} within 0.01
    degrees, where theta* = arctan(1 / (sqrt(3) * phi^3)) ~= 7.761244 deg, and splits
    them into the two exact 75-line chiral 6-fold families:

    - Chiral A (+theta* mod 30 deg, gold #ffd166)
    - Chiral B (-theta* mod 30 deg, cyan #4cc9f0)

    Args:
        sigs_path: Path to runs/l3_structures_sigs.npz.
        out_path: Destination SVG file path.
        extent: Half-width of the square world viewport (default 5.5).

    Returns:
        Path to the written SVG file.
    """
    out_path = Path(out_path)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    theta_star = math.degrees(math.atan(1.0 / (math.sqrt(3.0) * (phi**3))))
    targets = (
        theta_star,
        30.0 - theta_star,
        30.0 + theta_star,
        60.0 - theta_star,
        60.0 + theta_star,
        90.0 - theta_star,
    )
    chiral_a_targets = (
        theta_star,
        30.0 + theta_star,
        60.0 + theta_star,
        90.0 + theta_star,
        120.0 + theta_star,
        150.0 + theta_star,
    )

    with np.load(sigs_path) as data:
        lsigs = data["lsigs"]

    chiral_a: list[tuple[float, float, float]] = []
    chiral_b: list[tuple[float, float, float]] = []
    for a_val, b_val, c_val in lsigs:
        a, b, c = float(a_val), float(b_val), float(c_val)
        ang = math.degrees(math.atan2(a, -b)) % 180.0
        deg_fold = min(ang, 180.0 - ang)
        if not any(abs(deg_fold - tgt) < 0.01 for tgt in targets):
            continue
        if any(abs(ang - tgt) < 0.01 for tgt in chiral_a_targets):
            chiral_a.append((a, b, c))
        else:
            chiral_b.append((a, b, c))

    size = 1200
    scale = size / (2.0 * extent)
    half_span = extent * 3.0

    def tx(x: float) -> float:
        return (x + extent) * scale

    def ty(y: float) -> float:
        return size - (y + extent) * scale

    def _line_attrs(a: float, b: float, c: float) -> str | None:
        norm2 = a * a + b * b
        if norm2 < 1e-30:
            return None
        norm = math.sqrt(norm2)
        p0x = -a * c / norm2
        p0y = -b * c / norm2
        ux = -b / norm
        uy = a / norm
        return (
            f'x1="{tx(p0x - ux * half_span):.2f}" y1="{ty(p0y - uy * half_span):.2f}" '
            f'x2="{tx(p0x + ux * half_span):.2f}" y2="{ty(p0y + uy * half_span):.2f}"'
        )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="100%" height="100%" class="levels-svg">',
        f'<defs><clipPath id="star12-clip"><rect x="0" y="0" width="{size}" height="{size}"/>'
        "</clipPath></defs>",
        f'<rect x="0" y="0" width="{size}" height="{size}" fill="#05070c"/>',
        '<g clip-path="url(#star12-clip)">',
    ]

    # Subtle radial tangent envelope circle at r = 2.477 (max origin dist of the 150 lines)
    parts.append(
        f'<circle cx="{tx(0.0):.2f}" cy="{ty(0.0):.2f}" r="{2.477 * scale:.2f}" '
        'fill="none" stroke="#334155" stroke-width="1.2" stroke-dasharray="6,6" '
        'stroke-opacity="0.75"/>'
    )

    # Chiral B (-theta* mod 30 deg): 75 cyan lines
    for a, b, c in chiral_b:
        attrs = _line_attrs(a, b, c)
        if attrs:
            parts.append(
                f'<line {attrs} stroke="#4cc9f0" stroke-width="1.35" stroke-opacity="0.72"/>'
            )

    # Chiral A (+theta* mod 30 deg): 75 gold lines
    for a, b, c in chiral_a:
        attrs = _line_attrs(a, b, c)
        if attrs:
            parts.append(
                f'<line {attrs} stroke="#ffd166" stroke-width="1.35" stroke-opacity="0.72"/>'
            )

    # Level-1 Vesica circles centered at A=(-0.5, 0), B=(0.5, 0)
    for cx_v in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{tx(cx_v):.2f}" cy="{ty(0.0):.2f}" r="{1.0 * scale:.2f}" '
            'fill="none" stroke="#ff4dff" stroke-width="2.0" stroke-opacity="0.88"/>'
        )
    for gx in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{tx(gx):.2f}" cy="{ty(0.0):.2f}" r="4.0" '
            'fill="#05070c" stroke="#ff4dff" stroke-width="2.0"/>'
        )

    # Clean dark-backed header scrim
    parts.append(
        f'<rect x="0" y="0" width="{size}" height="92" fill="#05070c" fill-opacity="0.84"/>'
    )
    parts.append(
        f'<text x="{size // 2}" y="38" fill="#f8f9fa" font-family="monospace" '
        'font-size="20" font-weight="bold" text-anchor="middle">'
        "Level 3 · The Hidden 12-Fold Twisted Golden Star</text>"
    )
    parts.append(
        f'<text x="{size // 2}" y="68" fill="#cbd5e1" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        "150 lines (0.85%) · 7,405,244 exact golden sections (15.91%) · "
        "θ* = arctan(1/(√3·φ³)) ≈ 7.761°</text>"
    )

    # Clean dark-backed footer legend scrim
    parts.append(
        f'<rect x="0" y="{size - 56}" width="{size}" height="56" '
        'fill="#05070c" fill-opacity="0.84"/>'
    )
    parts.append(
        f'<text x="{size // 2}" y="{size - 22}" fill="#cbd5e1" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        f"Gold: {len(chiral_a)} lines (+θ* mod 30°)  ·  "
        f"Cyan: {len(chiral_b)} lines (−θ* mod 30°)  ·  "
        "Magenta: Level-1 Vesica  ·  Dashed: r = 2.477</text>"
    )

    parts.append("</g></svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_l3_polar_star_proof_svg(out_path: Path | str) -> Path:
    """Export a two-panel geometric proof SVG for the 12-fold twisted polar star.

    Left panel shows the exact Level-2 origin connecting Vesica vertex
    ``D = (0, -sqrt(3)/2)`` to ``Q± = (-1/4, ±sqrt(15)/4)`` with slopes
    ``-sqrt(3)*phi^3`` and ``+sqrt(3)/phi^3``. Right panel illustrates the
    exact golden projection identity
    ``sin(30° - θ*) : sin(30° + θ*) : cos(θ*) = φ⁻¹ : 1 : φ``.
    """
    out_path = Path(out_path)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    theta_rad = math.atan(1.0 / (math.sqrt(3.0) * (phi**3)))
    theta_deg = math.degrees(theta_rad)
    s3 = math.sqrt(3.0)
    s15 = math.sqrt(15.0)

    w, h = 1400, 720
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        "<defs>",
        '<clipPath id="ps-left"><rect x="24" y="124" width="656" height="476"/></clipPath>',
        '<clipPath id="ps-right"><rect x="720" y="124" width="656" height="476"/></clipPath>',
        '<filter id="ps-glow" x="-30%" y="-30%" width="160%" height="160%">',
        '<feGaussianBlur stdDeviation="2.6" result="b"/>',
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>',
        "</filter>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
        # Global header
        f'<text x="{w // 2}" y="34" fill="#f8f9fa" font-family="monospace" '
        'font-size="21" font-weight="bold" text-anchor="middle">'
        "Hexagonal–Golden Diffraction Theorem · Why the ±7.761° Star Exists</text>",
        f'<text x="{w // 2}" y="60" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        f"θ* = arctan(1 / (√3·φ³)) = arctan((√15 − 2√3) / 3) ≈ {theta_deg:.6f}°  ·  "
        "tan(30° − θ*) = √3 / φ³  (exact 30° chiral mirror)</text>",
        # Panel frames
        '<rect x="24" y="84" width="656" height="612" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        '<rect x="720" y="84" width="656" height="612" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        # Panel titles
        '<text x="44" y="114" fill="#ffd166" font-family="monospace" '
        'font-size="15" font-weight="bold">'
        "I. Origin in the Vesica (√3 meets √15)</text>",
        '<text x="740" y="114" fill="#ffd166" font-family="monospace" '
        'font-size="15" font-weight="bold">'
        "II. The Golden Diffraction Engine (φ⁻¹ : 1 : φ)</text>",
    ]

    # --- LEFT PANEL: Vesica + Q± + Right Triangles ---
    l_cx, l_cy = 382.0, 348.0
    l_scale = 172.0

    def lx(x: float) -> float:
        return l_cx + x * l_scale

    def ly(y: float) -> float:
        return l_cy - y * l_scale

    parts.append('<g clip-path="url(#ps-left)">')
    parts.append(
        f'<line x1="24" y1="{ly(0.0):.2f}" x2="680" y2="{ly(0.0):.2f}" '
        'stroke="#1d2838" stroke-width="1.1"/>'
    )
    parts.append(
        f'<line x1="{lx(0.0):.2f}" y1="126" x2="{lx(0.0):.2f}" y2="594" '
        'stroke="#1d2838" stroke-width="1.1"/>'
    )
    parts.append(
        f'<line x1="{lx(-0.25):.2f}" y1="128" x2="{lx(-0.25):.2f}" y2="592" '
        'stroke="#334155" stroke-width="1.1" stroke-dasharray="5,5"/>'
    )
    for cx_v in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{lx(cx_v):.2f}" cy="{ly(0.0):.2f}" r="{l_scale:.2f}" '
            'fill="none" stroke="#ff4dff" stroke-width="1.7" stroke-opacity="0.52"/>'
        )
    pt_d = (0.0, -s3 / 2.0)
    pt_c = (0.0, s3 / 2.0)
    pt_qp = (-0.25, s15 / 4.0)
    pt_qm = (-0.25, -s15 / 4.0)
    pt_r = (-0.25, -s3 / 2.0)

    def _ext_line(
        p0: tuple[float, float], p1: tuple[float, float], k0: float, k1: float
    ) -> tuple[float, float, float, float]:
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        return (
            lx(p0[0] + k0 * dx),
            ly(p0[1] + k0 * dy),
            lx(p0[0] + k1 * dx),
            ly(p0[1] + k1 * dy),
        )

    parts.append(
        f'<polygon points="{lx(pt_d[0]):.2f},{ly(pt_d[1]):.2f} '
        f'{lx(pt_r[0]):.2f},{ly(pt_r[1]):.2f} '
        f'{lx(pt_qp[0]):.2f},{ly(pt_qp[1]):.2f}" '
        'fill="#ffd166" fill-opacity="0.09" stroke="none"/>'
    )
    parts.append(
        f'<polygon points="{lx(pt_d[0]):.2f},{ly(pt_d[1]):.2f} '
        f'{lx(pt_r[0]):.2f},{ly(pt_r[1]):.2f} '
        f'{lx(pt_qm[0]):.2f},{ly(pt_qm[1]):.2f}" '
        'fill="#4cc9f0" fill-opacity="0.14" stroke="none"/>'
    )
    sq = 9.0
    parts.append(
        f'<polyline points="{lx(pt_r[0]) + sq:.2f},{ly(pt_r[1]):.2f} '
        f'{lx(pt_r[0]) + sq:.2f},{ly(pt_r[1]) - sq:.2f} '
        f'{lx(pt_r[0]):.2f},{ly(pt_r[1]) - sq:.2f}" '
        'fill="none" stroke="#94a3b8" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{lx(pt_d[0]):.2f}" y1="{ly(pt_d[1]):.2f}" '
        f'x2="{lx(pt_r[0]):.2f}" y2="{ly(pt_r[1]):.2f}" '
        'stroke="#cbd5e1" stroke-width="1.8"/>'
    )
    parts.append(
        f'<line x1="{lx(pt_r[0]):.2f}" y1="{ly(pt_r[1]):.2f}" '
        f'x2="{lx(pt_qp[0]):.2f}" y2="{ly(pt_qp[1]):.2f}" '
        'stroke="#ffd166" stroke-width="1.6" stroke-opacity="0.85"/>'
    )
    parts.append(
        f'<line x1="{lx(pt_r[0]):.2f}" y1="{ly(pt_r[1]):.2f}" '
        f'x2="{lx(pt_qm[0]):.2f}" y2="{ly(pt_qm[1]):.2f}" '
        'stroke="#4cc9f0" stroke-width="2.0" stroke-opacity="0.9"/>'
    )

    gx1, gy1, gx2, gy2 = _ext_line(pt_d, pt_qp, -0.35, 1.38)
    cx1, cy1, cx2, cy2 = _ext_line(pt_d, pt_qm, -5.0, 6.2)
    parts.append(
        f'<line x1="{gx1:.2f}" y1="{gy1:.2f}" x2="{gx2:.2f}" y2="{gy2:.2f}" '
        'stroke="#ffd166" stroke-width="2.5" filter="url(#ps-glow)"/>'
    )
    parts.append(
        f'<line x1="{cx1:.2f}" y1="{cy1:.2f}" x2="{cx2:.2f}" y2="{cy2:.2f}" '
        'stroke="#4cc9f0" stroke-width="2.3" filter="url(#ps-glow)"/>'
    )

    arc_r = 96.0
    a_start = math.radians(90.0)
    a_end = math.radians(90.0 + theta_deg)
    ax0 = lx(pt_d[0]) + arc_r * math.cos(a_start)
    ay0 = ly(pt_d[1]) - arc_r * math.sin(a_start)
    ax1 = lx(pt_d[0]) + arc_r * math.cos(a_end)
    ay1 = ly(pt_d[1]) - arc_r * math.sin(a_end)
    parts.append(
        f'<path d="M {ax0:.2f} {ay0:.2f} A {arc_r:.1f} {arc_r:.1f} 0 0 0 '
        f'{ax1:.2f} {ay1:.2f}" fill="none" stroke="#ffd166" stroke-width="1.6"/>'
    )
    parts.append(
        f'<text x="{lx(pt_d[0]) + 8:.2f}" y="{ly(pt_d[1]) - arc_r - 6:.2f}" '
        'fill="#ffd166" font-family="monospace" font-size="12" font-weight="bold">'
        "θ* = 7.761°</text>"
    )

    arc2_r = 74.0
    b_start = math.radians(180.0)
    b_end = math.radians(180.0 + (30.0 - theta_deg))
    bx0 = lx(pt_d[0]) + arc2_r * math.cos(b_start)
    by0 = ly(pt_d[1]) - arc2_r * math.sin(b_start)
    bx1 = lx(pt_d[0]) + arc2_r * math.cos(b_end)
    by1 = ly(pt_d[1]) - arc2_r * math.sin(b_end)
    parts.append(
        f'<path d="M {bx0:.2f} {by0:.2f} A {arc2_r:.1f} {arc2_r:.1f} 0 0 0 '
        f'{bx1:.2f} {by1:.2f}" fill="none" stroke="#4cc9f0" stroke-width="1.6"/>'
    )
    parts.append(
        f'<text x="{lx(pt_d[0]) + 150:.2f}" y="{ly(pt_d[1]) - 36:.2f}" '
        'fill="#4cc9f0" font-family="monospace" font-size="11.5" font-weight="bold" '
        'stroke="#090d16" stroke-width="4" paint-order="stroke">'
        "30° − θ* = 22.239°</text>"
    )

    for px, py, col, rad in (
        (-0.5, 0.0, "#ff4dff", 5.0),
        (0.5, 0.0, "#ff4dff", 5.0),
        (pt_c[0], pt_c[1], "#c084fc", 4.5),
        (pt_d[0], pt_d[1], "#f8f9fa", 5.8),
        (pt_qp[0], pt_qp[1], "#ffd166", 5.8),
        (pt_qm[0], pt_qm[1], "#4cc9f0", 5.8),
        (pt_r[0], pt_r[1], "#94a3b8", 3.6),
    ):
        parts.append(
            f'<circle cx="{lx(px):.2f}" cy="{ly(py):.2f}" r="{rad:.1f}" '
            f'fill="{col}" stroke="#05070c" stroke-width="1.6"/>'
        )

    lbl_bg = 'stroke="#090d16" stroke-width="4" paint-order="stroke"'
    parts.extend(
        [
            f'<text x="{lx(-0.5) - 10:.2f}" y="{ly(0.0) - 10:.2f}" fill="#ff7aff" '
            f'font-family="monospace" font-size="12" font-weight="bold" text-anchor="end" {lbl_bg}>'
            "A (−½, 0)</text>",
            f'<text x="{lx(0.5) + 10:.2f}" y="{ly(0.0) - 10:.2f}" fill="#ff7aff" '
            f'font-family="monospace" font-size="12" font-weight="bold" {lbl_bg}>'
            "B (+½, 0)</text>",
            f'<text x="{lx(0.0) + 12:.2f}" y="{ly(s3 / 2.0) + 4:.2f}" fill="#c084fc" '
            f'font-family="monospace" font-size="12" font-weight="bold" {lbl_bg}>'
            "C (0, +√3/2)</text>",
            f'<text x="{lx(0.0) + 12:.2f}" y="{ly(-s3 / 2.0) + 5:.2f}" fill="#f8f9fa" '
            f'font-family="monospace" font-size="12.5" font-weight="bold" {lbl_bg}>'
            "D (0, −√3/2)</text>",
            f'<text x="{lx(-0.25) - 12:.2f}" y="{ly(s15 / 4.0) - 6:.2f}" fill="#ffd166" '
            f'font-family="monospace" font-size="12" font-weight="bold" text-anchor="end" {lbl_bg}>'
            "Q₊ (−¼, +√15/4)</text>",
            f'<text x="{lx(-0.25) - 12:.2f}" y="{ly(-s15 / 4.0) + 26:.2f}" fill="#4cc9f0" '
            f'font-family="monospace" font-size="12" font-weight="bold" text-anchor="end" {lbl_bg}>'
            "Q₋ (−¼, −√15/4)</text>",
            f'<text x="{lx(-0.125):.2f}" y="{ly(-s3 / 2.0) - 13:.2f}" fill="#cbd5e1" '
            f'font-family="monospace" font-size="11" text-anchor="middle" {lbl_bg}>'
            "Δx = ¼</text>",
            f'<text x="{lx(-0.25) - 12:.2f}" y="{ly(0.28):.2f}" fill="#ffd166" '
            f'font-family="monospace" font-size="11.5" text-anchor="end" {lbl_bg}>'
            "Δy₊ = √3·φ³/4</text>",
            f'<text x="{lx(-0.25) - 12:.2f}" y="{ly(-0.91) - 4:.2f}" fill="#4cc9f0" '
            f'font-family="monospace" font-size="11.5" text-anchor="end" {lbl_bg}>'
            "Δy₋ = √3/(4φ³)</text>",
            f'<text x="{lx(-0.12) + 8:.2f}" y="{ly(0.45):.2f}" fill="#fde68a" '
            f'font-family="monospace" font-size="11" {lbl_bg}>'
            "hyp = √2·φ²/2</text>",
            f'<text x="{lx(-0.25) + 8:.2f}" y="146" fill="#64748b" '
            f'font-family="monospace" font-size="11" {lbl_bg}>x = −¼</text>',
        ]
    )
    parts.append("</g>")

    parts.extend(
        [
            '<rect x="44" y="608" width="616" height="72" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.2"/>',
            '<text x="352" y="633" fill="#ffd166" font-family="monospace" '
            'font-size="13" font-weight="bold" text-anchor="middle">'
            "slope(D→Q₊) = −√3·φ³  (97.761°)    ·    slope(D→Q₋) = +√3/φ³  (22.239°)</text>",
            '<text x="352" y="655" fill="#cbd5e1" font-family="monospace" '
            'font-size="12" text-anchor="middle">'
            "Applied under D₆ hexagonal symmetry → 6 chiral gold + 6 chiral cyan spokes</text>",
            '<text x="352" y="672" fill="#94a3b8" font-family="monospace" '
            'font-size="11" text-anchor="middle">'
            "(75 lines at +θ* mod 30°  +  75 lines at −θ* mod 30°  =  150 lines total)</text>",
        ]
    )

    # --- RIGHT PANEL: Equilateral Triangle Golden Projection ---
    r_ox, r_oy = 928.0, 358.0
    r_scale = 232.0

    def rx(x: float) -> float:
        return r_ox + x * r_scale

    def ry(y: float) -> float:
        return r_oy - y * r_scale

    parts.append('<g clip-path="url(#ps-right)">')

    tri_h = s3 / 2.0
    for row in range(-2, 3):
        yy0 = row * tri_h
        yy1 = (row + 1) * tri_h
        x_off = 0.5 if (row % 2) != 0 else 0.0
        for col in range(-2, 4):
            xx0 = col + x_off
            p_a = (xx0, yy0)
            p_b = (xx0 + 1.0, yy0)
            p_c = (xx0 + 0.5, yy1)
            pts_s = (
                f"{rx(p_a[0]):.1f},{ry(p_a[1]):.1f} "
                f"{rx(p_b[0]):.1f},{ry(p_b[1]):.1f} "
                f"{rx(p_c[0]):.1f},{ry(p_c[1]):.1f}"
            )
            parts.append(
                f'<polygon points="{pts_s}" fill="none" stroke="#1e293b" '
                'stroke-width="1.0" stroke-opacity="0.72"/>'
            )

    p1 = (0.0, 0.0)
    p2 = (1.0, 0.0)
    p3 = (0.5, tri_h)
    parts.append(
        f'<polygon points="{rx(p1[0]):.2f},{ry(p1[1]):.2f} '
        f'{rx(p2[0]):.2f},{ry(p2[1]):.2f} '
        f'{rx(p3[0]):.2f},{ry(p3[1]):.2f}" '
        'fill="#8b5cf6" fill-opacity="0.18" stroke="#c084fc" stroke-width="2.4"/>'
    )

    ux, uy = math.cos(theta_rad), math.sin(theta_rad)
    nx, ny = math.sin(theta_rad), -math.cos(theta_rad)
    d_off = 0.34
    line_p0 = (nx * d_off - ux * 1.4, ny * d_off - uy * 1.4)
    line_p1 = (nx * d_off + ux * 2.2, ny * d_off + uy * 2.2)

    parts.append(
        f'<line x1="{rx(line_p0[0]):.2f}" y1="{ry(line_p0[1]):.2f}" '
        f'x2="{rx(line_p1[0]):.2f}" y2="{ry(line_p1[1]):.2f}" '
        'stroke="#ffd166" stroke-width="2.6" filter="url(#ps-glow)"/>'
    )

    def _proj(p: tuple[float, float]) -> tuple[float, float, float]:
        t_val = p[0] * ux + p[1] * uy
        return (nx * d_off + ux * t_val, ny * d_off + uy * t_val, t_val)

    t1x, t1y, _ = _proj(p1)
    t3x, t3y, _ = _proj(p3)
    t2x, t2y, _ = _proj(p2)

    for pv, (txv, tyv) in ((p1, (t1x, t1y)), (p3, (t3x, t3y)), (p2, (t2x, t2y))):
        parts.append(
            f'<line x1="{rx(pv[0]):.2f}" y1="{ry(pv[1]):.2f}" '
            f'x2="{rx(txv):.2f}" y2="{ry(tyv):.2f}" '
            'stroke="#4cc9f0" stroke-width="1.5" stroke-dasharray="5,4" stroke-opacity="0.9"/>'
        )
        tk = 0.032
        sx_t = txv + ux * tk
        sy_t = tyv + uy * tk
        sx_u = txv - nx * tk
        sy_u = tyv - ny * tk
        sx_c = sx_t - nx * tk
        sy_c = sy_t - ny * tk
        parts.append(
            f'<polyline points="{rx(sx_t):.2f},{ry(sy_t):.2f} '
            f'{rx(sx_c):.2f},{ry(sy_c):.2f} '
            f'{rx(sx_u):.2f},{ry(sy_u):.2f}" '
            'fill="none" stroke="#4cc9f0" stroke-width="1.1" stroke-opacity="0.85"/>'
        )

    def _tilted_arch(
        a: tuple[float, float],
        b: tuple[float, float],
        color: str,
        fill_op: float,
        stroke_w: float,
        outward: bool = True,
    ) -> tuple[float, float, float]:
        mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
        rad = 0.5 * math.hypot(b[0] - a[0], b[1] - a[1])
        sgn = 1.0 if outward else -1.0
        pts_arc: list[str] = []
        for k in range(33):
            ang = math.pi * (k / 32.0)
            px_a = mx + (-math.cos(ang) * ux + sgn * math.sin(ang) * nx) * rad
            py_a = my + (-math.cos(ang) * uy + sgn * math.sin(ang) * ny) * rad
            pts_arc.append(f"{rx(px_a):.2f},{ry(py_a):.2f}")
        d_str = "M " + " L ".join(pts_arc)
        parts.append(
            f'<path d="{d_str} Z" fill="{color}" fill-opacity="{fill_op:.2f}" '
            f'stroke="{color}" stroke-width="{stroke_w:.1f}" stroke-opacity="0.95"/>'
        )
        lx_apex = mx + sgn * nx * (rad * 0.52)
        ly_apex = my + sgn * ny * (rad * 0.52)
        return rx(lx_apex), ry(ly_apex), rad

    _tilted_arch((t1x, t1y), (t2x, t2y), "#fde68a", 0.04, 1.3, outward=True)
    ap1_x, ap1_y, _ = _tilted_arch((t1x, t1y), (t3x, t3y), "#ffd166", 0.16, 2.4, outward=True)
    ap2_x, ap2_y, _ = _tilted_arch((t3x, t3y), (t2x, t2y), "#f77f00", 0.18, 2.4, outward=True)

    parts.append(
        f'<line x1="{rx(t1x):.2f}" y1="{ry(t1y):.2f}" '
        f'x2="{rx(t3x):.2f}" y2="{ry(t3y):.2f}" '
        'stroke="#ffd166" stroke-width="4.5" stroke-linecap="round"/>'
    )
    parts.append(
        f'<line x1="{rx(t3x):.2f}" y1="{ry(t3y):.2f}" '
        f'x2="{rx(t2x):.2f}" y2="{ry(t2y):.2f}" '
        'stroke="#f77f00" stroke-width="4.5" stroke-linecap="round"/>'
    )

    parts.append(
        f'<text x="{rx(0.5):.2f}" y="{ry(0.28):.2f}" fill="#e9d5ff" '
        f'font-family="monospace" font-size="13" font-weight="bold" text-anchor="middle" {lbl_bg}>'
        "60° lattice cell</text>"
    )
    parts.append(
        f'<text x="{rx(1.16):.2f}" y="{ry(ny * d_off + uy * 1.16) - 10:.2f}" '
        f'fill="#ffd166" font-family="monospace" font-size="11.5" font-weight="bold" {lbl_bg}>'
        "θ* = +7.761°</text>"
    )

    for px, py, col, rad in (
        (p1[0], p1[1], "#c084fc", 5.5),
        (p2[0], p2[1], "#c084fc", 5.5),
        (p3[0], p3[1], "#c084fc", 5.5),
        (t1x, t1y, "#f8f9fa", 5.5),
        (t3x, t3y, "#f8f9fa", 5.5),
        (t2x, t2y, "#f8f9fa", 5.5),
    ):
        parts.append(
            f'<circle cx="{rx(px):.2f}" cy="{ry(py):.2f}" r="{rad:.1f}" '
            f'fill="{col}" stroke="#05070c" stroke-width="1.6"/>'
        )

    parts.extend(
        [
            f'<text x="{rx(p1[0]) - 12:.2f}" y="{ry(p1[1]) - 8:.2f}" fill="#e9d5ff" '
            f'font-family="monospace" font-size="12.5" font-weight="bold" text-anchor="end" '
            f'{lbl_bg}>P₁</text>',
            f'<text x="{rx(p2[0]) + 12:.2f}" y="{ry(p2[1]) - 8:.2f}" fill="#e9d5ff" '
            f'font-family="monospace" font-size="12.5" font-weight="bold" {lbl_bg}>P₂</text>',
            f'<text x="{rx(p3[0]):.2f}" y="{ry(p3[1]) - 14:.2f}" fill="#e9d5ff" '
            f'font-family="monospace" font-size="12.5" font-weight="bold" text-anchor="middle" '
            f'{lbl_bg}>P₃</text>',
            f'<text x="{rx(t1x) - 14:.2f}" y="{ry(t1y) + 6:.2f}" fill="#f8f9fa" '
            f'font-family="monospace" font-size="12" font-weight="bold" text-anchor="end" '
            f'{lbl_bg}>T₁</text>',
            f'<text x="{rx(t3x) + 12:.2f}" y="{ry(t3y) - 8:.2f}" fill="#f8f9fa" '
            f'font-family="monospace" font-size="12" font-weight="bold" {lbl_bg}>T₃</text>',
            f'<text x="{rx(t2x) + 14:.2f}" y="{ry(t2y) + 14:.2f}" fill="#f8f9fa" '
            f'font-family="monospace" font-size="12" font-weight="bold" {lbl_bg}>T₂</text>',
            f'<text x="{ap1_x:.2f}" y="{ap1_y + 5:.2f}" fill="#ffd166" '
            f'font-family="monospace" font-size="16" font-weight="bold" text-anchor="middle" '
            f'{lbl_bg}>1</text>',
            f'<text x="{ap2_x:.2f}" y="{ap2_y + 5:.2f}" fill="#fb923c" '
            f'font-family="monospace" font-size="15" font-weight="bold" text-anchor="middle" '
            f'{lbl_bg}>φ⁻¹</text>',
            f'<text x="{rx(0.5 * (t1x + t2x) + nx * 0.50):.2f}" '
            f'y="{ry(0.5 * (t1y + t2y) + ny * 0.50) + 32:.2f}" fill="#fde68a" '
            f'font-family="monospace" font-size="12.5" font-weight="bold" text-anchor="middle" '
            f'{lbl_bg}>total = cos(θ*) ∝ φ</text>',
        ]
    )
    parts.append("</g>")

    parts.extend(
        [
            '<rect x="740" y="608" width="616" height="72" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.2"/>',
            '<text x="1048" y="633" fill="#ffd166" font-family="monospace" '
            'font-size="13" font-weight="bold" text-anchor="middle">'
            "sin(30° − θ*) : sin(30° + θ*) : cos(θ*)  =  φ⁻¹ : 1 : φ  (exact)</text>",
            '<text x="1048" y="655" fill="#cbd5e1" font-family="monospace" '
            'font-size="12" text-anchor="middle">'
            "Every equilateral triangle projects onto a θ*-line as an exact golden section</text>",
            '<text x="1048" y="672" fill="#4cc9f0" font-family="monospace" '
            'font-size="11.5" text-anchor="middle">'
            "150 lines (0.85%) → 7,405,244 sections (15.91%)  ·  49,368 / line  (18.7× avg)</text>",
        ]
    )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_l3_mystery_circles_svg(out_path: Path | str) -> Path:
    """Export 3-panel SVG of all-3-circle miracles and the 30.15B:1 dynamic range."""
    out_path = Path(out_path)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    w, h = 1500, 700
    lbl_bg = 'stroke="#090d16" stroke-width="3.6" paint-order="stroke"'
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        "<defs>",
        '<clipPath id="mc-p1"><rect x="20" y="122" width="468" height="456"/></clipPath>',
        '<clipPath id="mc-p2"><rect x="516" y="122" width="468" height="456"/></clipPath>',
        '<clipPath id="mc-p3"><rect x="1012" y="122" width="468" height="456"/></clipPath>',
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
        f'<text x="{w // 2}" y="34" fill="#f8f9fa" font-family="monospace" '
        'font-size="21" font-weight="bold" text-anchor="middle">'
        "All-3-Circle Miracles &amp; the 30.15 Billion : 1 Dynamic Range</text>",
        f'<text x="{w // 2}" y="58" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        "1,020,071 golden sections cut purely by 3 circles  ·  "
        "span ratio across Level 3: 30,149,276,701× (10¹⁰·⁴⁸)</text>",
    ]

    for x0, title in (
        (20, "I. Concentric √15 Golden Bullseye"),
        (516, "II. Integer Radii {2, 2, 8} Miracle"),
        (1012, "III. Dynamic Range · 30.15 Billion : 1"),
    ):
        parts.append(
            f'<rect x="{x0}" y="82" width="468" height="594" rx="10" fill="#090d16" '
            'stroke="#1e293b" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x0 + 20}" y="112" fill="#ffd166" font-family="monospace" '
            f'font-size="14" font-weight="bold">{escape(title)}</text>'
        )

    # --- Panel I: Concentric sqrt(15) Bullseye ---
    c1x, c1y = 254.0, 354.0
    s1 = 22.8
    r_inner, r_mid, r_outer = 1.92953373, 5.80251708, 8.19615242
    parts.append('<g clip-path="url(#mc-p1)">')
    for rr, col, sw in (
        (r_outer, "#ff4dff", 2.2),
        (r_mid, "#c084fc", 2.2),
        (r_inner, "#4cc9f0", 2.2),
    ):
        parts.append(
            f'<circle cx="{c1x:.2f}" cy="{c1y:.2f}" r="{rr * s1:.2f}" '
            f'fill="{col}" fill-opacity="0.04" stroke="{col}" stroke-width="{sw:.1f}"/>'
        )
    # 3 radial golden rays at 18°, 138°, 258°
    for deg_r in (18.0, 138.0, 258.0):
        ar = math.radians(deg_r)
        ux, uy = math.cos(ar), -math.sin(ar)
        nx, ny = -uy, ux
        p0 = (c1x + ux * r_inner * s1, c1y + uy * r_inner * s1)
        p1 = (c1x + ux * r_mid * s1, c1y + uy * r_mid * s1)
        p2 = (c1x + ux * r_outer * s1, c1y + uy * r_outer * s1)
        parts.append(
            f'<line x1="{c1x:.1f}" y1="{c1y:.1f}" x2="{p2[0] + ux * 18:.1f}" '
            f'y2="{p2[1] + uy * 18:.1f}" stroke="#475569" stroke-width="1.2" '
            'stroke-dasharray="4,4"/>'
        )
        for qa, qb, col_a in ((p0, p1, "#ffd166"), (p1, p2, "#f77f00")):
            mx, my = 0.5 * (qa[0] + qb[0]), 0.5 * (qa[1] + qb[1])
            rad_a = 0.5 * math.hypot(qb[0] - qa[0], qb[1] - qa[1])
            pts_a = [
                f"{mx + (-math.cos(math.pi * k / 24.0) * ux + math.sin(math.pi * k / 24.0) * nx) * rad_a:.1f},"  # noqa: E501
                f"{my + (-math.cos(math.pi * k / 24.0) * uy + math.sin(math.pi * k / 24.0) * ny) * rad_a:.1f}"  # noqa: E501
                for k in range(25)
            ]
            parts.append(
                f'<path d="M {" L ".join(pts_a)} Z" fill="{col_a}" fill-opacity="0.14" '
                f'stroke="{col_a}" stroke-width="2.0"/>'
            )
            parts.append(
                f'<line x1="{qa[0]:.1f}" y1="{qa[1]:.1f}" x2="{qb[0]:.1f}" y2="{qb[1]:.1f}" '
                f'stroke="{col_a}" stroke-width="3.6" stroke-linecap="round"/>'
            )
        for qx, qy in (p0, p1, p2):
            parts.append(
                f'<circle cx="{qx:.1f}" cy="{qy:.1f}" r="4.0" fill="#f8f9fa" '
                'stroke="#05070c" stroke-width="1.3"/>'
            )
    # Center marker & gap labels on 18° ray
    parts.append(
        f'<circle cx="{c1x:.1f}" cy="{c1y:.1f}" r="4.5" fill="#ffd166" '
        'stroke="#05070c" stroke-width="1.4"/>'
    )
    parts.append(
        f'<text x="{c1x + 86:.1f}" y="{c1y - 68:.1f}" fill="#ffd166" '
        f'font-family="monospace" font-size="12" font-weight="bold" {lbl_bg}>√15</text>'
    )
    parts.append(
        f'<text x="{c1x + 150:.1f}" y="{c1y - 72:.1f}" fill="#fb923c" '
        f'font-family="monospace" font-size="11.5" font-weight="bold" {lbl_bg}>√15/φ</text>'
    )
    parts.append(
        f'<text x="{c1x:.1f}" y="{c1y + r_outer * s1 + 18:.1f}" fill="#cbd5e1" '
        f'font-family="monospace" font-size="11" text-anchor="middle" {lbl_bg}>'
        "center (−4.098, −1.500)</text>"
    )
    parts.append("</g>")
    parts.extend(
        [
            '<rect x="38" y="592" width="432" height="68" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>',
            '<text x="254" y="616" fill="#ffd166" font-family="monospace" '
            'font-size="12" font-weight="bold" text-anchor="middle">'
            "Circles 28766 · 28893 · 29723</text>",
            '<text x="254" y="636" fill="#cbd5e1" font-family="monospace" '
            'font-size="11" text-anchor="middle">'
            "r = 1.930, 5.803, 8.196  ·  gaps = √15 &amp; √15/φ</text>",
            '<text x="254" y="652" fill="#4cc9f0" font-family="monospace" '
            'font-size="10.8" text-anchor="middle">'
            "Every radial line cuts span = √15·φ ≈ 6.267</text>",
        ]
    )

    # --- Panel II: Integer-Radius {2, 2, 8} Miracle (orbit 4294) ---
    parts.append('<g clip-path="url(#mc-p2)">')
    p2_ox, p2_oy = 688.0, 392.0
    s2 = 22.0

    def m2x(x: float) -> float:
        return p2_ox + x * s2

    def m2y(y: float) -> float:
        return p2_oy - y * s2

    # Horizontal x-axis and slice y = -sqrt(11)/2
    y_cut = -math.sqrt(11.0) / 2.0
    parts.append(
        f'<line x1="516" y1="{m2y(0.0):.1f}" x2="984" y2="{m2y(0.0):.1f}" '
        'stroke="#2a394f" stroke-width="1.1"/>'
    )
    parts.append(
        f'<line x1="516" y1="{m2y(y_cut):.1f}" x2="984" y2="{m2y(y_cut):.1f}" '
        'stroke="#4cc9f0" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )
    for ccx, cr, col_c, rlbl, ly_off in (
        (-4.5, 2.0, "#ff4dff", "r=2", -10),
        (1.5, 2.0, "#c084fc", "r=2", 20),
        (4.5, 8.0, "#4cc9f0", "r=8", -10),
    ):
        parts.append(
            f'<circle cx="{m2x(ccx):.1f}" cy="{m2y(0.0):.1f}" r="{cr * s2:.1f}" '
            f'fill="{col_c}" fill-opacity="0.06" stroke="{col_c}" stroke-width="2.1"/>'
        )
        parts.append(
            f'<circle cx="{m2x(ccx):.1f}" cy="{m2y(0.0):.1f}" r="3.5" fill="{col_c}"/>'
        )
        parts.append(
            f'<text x="{m2x(ccx):.1f}" y="{m2y(0.0) + ly_off:.1f}" fill="{col_c}" '
            f'font-family="monospace" font-size="11" font-weight="bold" text-anchor="middle" '
            f'{lbl_bg}>{rlbl}</text>'
        )

    x0_c = -4.5 + math.sqrt(4.0 - 11.0 / 4.0)
    x1_c = 1.5 + math.sqrt(4.0 - 11.0 / 4.0)
    x2_c = 4.5 + math.sqrt(64.0 - 11.0 / 4.0)
    sy_cut = m2y(y_cut)
    # Semicircular golden arches ABOVE cut line
    for xa, xb, col_a, tlbl, lw in (
        (x0_c, x2_c, "#fde68a", "6φ² ≈ 15.708", 1.4),
        (x0_c, x1_c, "#ffd166", "6", 2.4),
        (x1_c, x2_c, "#f77f00", "6φ ≈ 9.708", 2.4),
    ):
        sx0, sx1 = m2x(xa), m2x(xb)
        rr = 0.5 * (sx1 - sx0)
        parts.append(
            f'<path d="M {sx0:.1f} {sy_cut:.1f} A {rr:.1f} {rr:.1f} 0 0 1 '
            f'{sx1:.1f} {sy_cut:.1f}" fill="{col_a}" fill-opacity="0.11" '
            f'stroke="{col_a}" stroke-width="{lw:.1f}"/>'
        )
        if col_a != "#fde68a":
            parts.append(
                f'<line x1="{sx0:.1f}" y1="{sy_cut:.1f}" x2="{sx1:.1f}" y2="{sy_cut:.1f}" '
                f'stroke="{col_a}" stroke-width="4.2" stroke-linecap="round"/>'
            )
            parts.append(
                f'<text x="{0.5 * (sx0 + sx1):.1f}" y="{sy_cut - rr - 8:.1f}" fill="{col_a}" '
                f'font-family="monospace" font-size="12" font-weight="bold" text-anchor="middle" '
                f'{lbl_bg}>{tlbl}</text>'
            )
        else:
            parts.append(
                f'<text x="{0.5 * (sx0 + sx1):.1f}" y="{sy_cut - rr - 10:.1f}" fill="{col_a}" '
                f'font-family="monospace" font-size="11.5" text-anchor="middle" '
                f'{lbl_bg}>{tlbl}</text>'
            )
    for xv in (x0_c, x1_c, x2_c):
        parts.append(
            f'<circle cx="{m2x(xv):.1f}" cy="{sy_cut:.1f}" r="4.5" fill="#f8f9fa" '
            'stroke="#05070c" stroke-width="1.4"/>'
        )
    parts.append(
        f'<text x="530" y="{sy_cut + 22:.1f}" fill="#4cc9f0" font-family="monospace" '
        f'font-size="11" {lbl_bg}>y = −√11/2 ≈ −1.658</text>'
    )
    parts.append("</g>")
    parts.extend(
        [
            '<rect x="534" y="592" width="432" height="68" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>',
            '<text x="750" y="616" fill="#ffd166" font-family="monospace" '
            'font-size="12" font-weight="bold" text-anchor="middle">'
            "Orbit 4294 · Largest All-3-Circle Section</text>",
            '<text x="750" y="636" fill="#cbd5e1" font-family="monospace" '
            'font-size="11" text-anchor="middle">'
            "Centers (−4.5,0), (1.5,0), (4.5,0)  ·  integer radii 2, 2, 8</text>",
            '<text x="750" y="652" fill="#4cc9f0" font-family="monospace" '
            'font-size="10.8" text-anchor="middle">'
            "x = −3.382 → 2.618 → 12.326  ·  6 : 6φ : 6φ²</text>",
        ]
    )

    # --- Panel III: 30.15 Billion : 1 Logarithmic Dynamic Range ---
    parts.append('<g clip-path="url(#mc-p3)">')
    y_top, y_bot = 166.0, 540.0
    log_min, log_max = -4.2, 7.0

    def ly(val: float) -> float:
        lv = math.log10(val)
        return y_bot - ((lv - log_min) / (log_max - log_min)) * (y_bot - y_top)

    axis_x = 1134.0
    parts.append(
        f'<line x1="{axis_x:.1f}" y1="{y_top - 10:.1f}" x2="{axis_x:.1f}" y2="{y_bot + 10:.1f}" '
        'stroke="#334155" stroke-width="2.0"/>'
    )
    for exp in range(-4, 8):
        yp = ly(10.0**exp)
        parts.append(
            f'<line x1="{axis_x - 8:.1f}" y1="{yp:.1f}" x2="{axis_x + 8:.1f}" y2="{yp:.1f}" '
            'stroke="#64748b" stroke-width="1.3"/>'
        )
        parts.append(
            f'<text x="{axis_x - 16:.1f}" y="{yp + 4:.1f}" fill="#94a3b8" '
            f'font-family="monospace" font-size="11" text-anchor="end">10^{exp}</text>'
        )

    marks = [
        (0.00013705288, "#4cc9f0", "Smallest exact section", "0.00013705 (orbit 3449)", 0.0),
        (1.0, "#ff4dff", "Level-1 Vesica unit", "1.000 (seed distance A–B)", 0.0),
        (29.0, "#ffd166", "Record k=14 wing", "L₇ = 29.000 (orbit 3265)", 16.0),
        (111.137066, "#38bdf8", "Widest k=13 wing", "111.137 (orbits 275 / 804)", -18.0),
        (4132045.16, "#fb923c", "Largest exact section", "4,132,045.16 (orbit 2542)", 0.0),
    ]
    for val, col_m, label, sub, y_nudge in marks:
        yp = ly(val)
        yt = yp + y_nudge
        parts.append(
            f'<polyline points="{axis_x:.1f},{yp:.1f} {axis_x + 20:.1f},{yp:.1f} '
            f'{axis_x + 32:.1f},{yt:.1f} {axis_x + 40:.1f},{yt:.1f}" '
            f'fill="none" stroke="{col_m}" stroke-width="2.0"/>'
        )
        parts.append(
            f'<circle cx="{axis_x:.1f}" cy="{yp:.1f}" r="5.5" fill="{col_m}" '
            'stroke="#05070c" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{axis_x + 46:.1f}" y="{yt - 2:.1f}" fill="{col_m}" '
            f'font-family="monospace" font-size="12" font-weight="bold">{escape(label)}</text>'
        )
        parts.append(
            f'<text x="{axis_x + 46:.1f}" y="{yt + 15:.1f}" fill="#cbd5e1" '
            f'font-family="monospace" font-size="10.8">{escape(sub)}</text>'
        )

    # Vertical span arrow from smallest to largest
    y_lo, y_hi = ly(0.00013705288), ly(4132045.16)
    parts.append(
        f'<line x1="1044" y1="{y_lo:.1f}" x2="1044" y2="{y_hi:.1f}" '
        'stroke="#ffd166" stroke-width="2.0" stroke-dasharray="4,4"/>'
    )
    parts.append(
        f'<text x="1038" y="{0.5 * (y_lo + y_hi):.1f}" fill="#ffd166" font-family="monospace" '
        'font-size="11.5" font-weight="bold" text-anchor="middle" '
        f'transform="rotate(-90 1038 {0.5 * (y_lo + y_hi):.1f})">'
        "30,149,276,701× (10.48 orders)</text>"
    )
    parts.append("</g>")
    parts.extend(
        [
            '<rect x="1030" y="592" width="432" height="68" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>',
            '<text x="1246" y="616" fill="#ffd166" font-family="monospace" '
            'font-size="12" font-weight="bold" text-anchor="middle">'
            "Exact Ratio = 30.15 Billion : 1</text>",
            '<text x="1246" y="636" fill="#cbd5e1" font-family="monospace" '
            'font-size="11" text-anchor="middle">'
            "Same single compass-and-straightedge rule</text>",
            '<text x="1246" y="652" fill="#4cc9f0" font-family="monospace" '
            'font-size="10.8" text-anchor="middle">'
            f"φ⁵² ≈ {phi**52:.2e}  ·  Zero floating-point drift</text>",
        ]
    )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_l3_lucas_fibonacci_atlas_svg(out_path: Path | str) -> Path:
    """Export two-panel Binet–Lucas Cancellation Law & exact L₀–L₇ census SVG."""
    out_path = Path(out_path)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    w, h = 1400, 740
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
        f'<text x="{w // 2}" y="34" fill="#f8f9fa" font-family="monospace" '
        'font-size="21" font-weight="bold" text-anchor="middle">'
        "Binet–Lucas Cancellation Law Across 5,647,366 Level 3 Ranges</text>",
        f'<text x="{w // 2}" y="58" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        "∑ φᵐ = φᵇ⁺² − φᵃ⁺¹  ·  Odd n → exact integer Lucas Lₙ  ·  "
        "Even n → exact Fibonacci Fₙ·√5</text>",
        '<rect x="24" y="84" width="664" height="624" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        '<rect x="712" y="84" width="664" height="624" rx="10" fill="#090d16" '
        'stroke="#1e293b" stroke-width="1.5"/>',
        '<text x="46" y="116" fill="#ffd166" font-family="monospace" '
        'font-size="15" font-weight="bold">'
        "I. Alternating Lucas / Fibonacci Staircase</text>",
        '<text x="734" y="116" fill="#ffd166" font-family="monospace" '
        'font-size="15" font-weight="bold">'
        "II. Exact Lucas-Number Span Census (log₁₀)</text>",
    ]

    # --- Panel I: Staircase k = 2, 4, 6, 8, 10, 12, 13, 14 ---
    rows_st = [
        ("k = 2  (n=1)", 1.0, "L₁ = 1", "exact integer", "#ffd166"),
        ("k = 4  (n=2)", math.sqrt(5.0), "F₂·√5 = √5 ≈ 2.236", "pure √5", "#4cc9f0"),
        ("k = 6  (n=3)", 4.0, "L₃ = 4", "28,306 ranges (#1!)", "#ffd166"),
        ("k = 8  (n=4)", 3.0 * math.sqrt(5.0), "F₄·√5 = 3√5 ≈ 6.708", "pure √5", "#4cc9f0"),
        ("k = 10 (n=5)", 11.0, "L₅ = 11", "216 exact k=10", "#ffd166"),
        (
            "k = 12 (n=6)",
            8.0 * math.sqrt(5.0),
            "F₆·√5 = 8√5 ≈ 17.889",
            "orbits 1, 68, 129",
            "#4cc9f0",
        ),
        ("k = 13 (top)", 18.0 - phi**-5, "L₆ − φ⁻⁵ ≈ 17.910", "orbits 4331, 3735", "#c084fc"),
        ("k = 14 (n=7)", 29.0, "L₇ = 29", "4 twin orbit-3265", "#ffe082"),
    ]
    bx0 = 192.0
    bw_max = 310.0
    for idx, (k_lbl, val, formula, note, col) in enumerate(rows_st):
        yy = 162.0 + idx * 58.0
        bw = (val / 29.0) * bw_max
        parts.append(
            f'<text x="{bx0 - 14:.1f}" y="{yy + 18:.1f}" fill="#e2e8f0" '
            f'font-family="monospace" font-size="12" font-weight="bold" text-anchor="end">'
            f"{escape(k_lbl)}</text>"
        )
        parts.append(
            f'<rect x="{bx0:.1f}" y="{yy:.1f}" width="{bw_max:.1f}" height="28" rx="4" '
            'fill="#111827" stroke="#1f2937" stroke-width="1"/>'
        )
        parts.append(
            f'<rect x="{bx0:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="28" rx="4" '
            f'fill="{col}" fill-opacity="0.82"/>'
        )
        parts.append(
            f'<text x="{bx0 + bw_max + 12:.1f}" y="{yy + 13:.1f}" fill="{col}" '
            f'font-family="monospace" font-size="11.5" font-weight="bold">{escape(formula)}</text>'
        )
        parts.append(
            f'<text x="{bx0 + bw_max + 12:.1f}" y="{yy + 28:.1f}" fill="#94a3b8" '
            f'font-family="monospace" font-size="10.2">{escape(note)}</text>'
        )

    parts.extend(
        [
            '<rect x="46" y="622" width="620" height="68" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>',
            '<text x="356" y="646" fill="#ffd166" font-family="monospace" '
            'font-size="12" font-weight="bold" text-anchor="middle">'
            "Scale Ratios φᵏ⁻¹ Hug Lucas Numbers Lₖ₋₁</text>",
            '<text x="356" y="668" fill="#cbd5e1" font-family="monospace" '
            'font-size="11" text-anchor="middle">'
            "k = 8..14  →  29.03 · 46.98 · 76.01 · 122.99 · 199.01 · 322.00 · 521.00</text>",
        ]
    )

    # --- Panel II: Exact Census Bar Chart L0..L7 ---
    census = [
        ("L₀ = 2", 12318, "#2 most common integer span", "#fde68a"),
        ("L₁ = 1", 1986, "k=3..6", "#ffd166"),
        ("L₂ = 3", 4076, "k=3..6, 8", "#ffd166"),
        ("L₃ = 4", 28306, "#1 most common (1,156 k=6)", "#f77f00"),
        ("L₄ = 7", 552, "k=3, 4", "#ffd166"),
        ("L₅ = 11", 548, "216 exact k=10 ladders", "#ffd166"),
        ("L₆ = 18", 384, "k=3, 6, 8", "#ffd166"),
        ("L₇ = 29", 4, "ALL 4 are twin k=14 record wings", "#4cc9f0"),
    ]
    cx0 = 838.0
    cw_max = 390.0
    max_log = math.log10(32000.0)
    for idx, (lbl, cnt, note, col) in enumerate(census):
        yy = 162.0 + idx * 58.0
        bw = max(14.0, (math.log10(cnt + 1.0) / max_log) * cw_max)
        parts.append(
            f'<text x="{cx0 - 14:.1f}" y="{yy + 18:.1f}" fill="#e2e8f0" '
            f'font-family="monospace" font-size="12" font-weight="bold" text-anchor="end">'
            f"{escape(lbl)}</text>"
        )
        parts.append(
            f'<rect x="{cx0:.1f}" y="{yy:.1f}" width="{cw_max:.1f}" height="28" rx="4" '
            'fill="#111827" stroke="#1f2937" stroke-width="1"/>'
        )
        parts.append(
            f'<rect x="{cx0:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="28" rx="4" '
            f'fill="{col}" fill-opacity="0.86"/>'
        )
        parts.append(
            f'<text x="{cx0 + bw + 10:.1f}" y="{yy + 19:.1f}" fill="{col}" '
            f'font-family="monospace" font-size="12" font-weight="bold">{cnt:,}</text>'
        )
        parts.append(
            f'<text x="{cx0 + 8:.1f}" y="{yy + 44:.1f}" fill="#94a3b8" '
            f'font-family="monospace" font-size="10.2">{escape(note)}</text>'
        )

    parts.extend(
        [
            '<rect x="734" y="622" width="620" height="68" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>',
            '<text x="1044" y="646" fill="#4cc9f0" font-family="monospace" '
            'font-size="12" font-weight="bold" text-anchor="middle">'
            "Zero Branching Vertices Across All 5,647,366 Ranges</text>",
            '<text x="1044" y="668" fill="#cbd5e1" font-family="monospace" '
            'font-size="11" text-anchor="middle">'
            "Every monotonic golden range is a pure, unbranched geometric ladder</text>",
        ]
    )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_l3_projective_pencils_svg(
    sections_dir: Path | str,
    structures_path: Path | str,
    out_path: Path | str,
) -> Path:
    """Export 3-panel SVG of the projective ray pencils in orbits 3265, 741, and 4331."""
    sections_dir = Path(sections_dir)
    structures_path = Path(structures_path)
    out_path = Path(out_path)
    lines_srepr: list[str] = json.loads(structures_path.read_text(encoding="utf-8"))["lines"]

    m2 = build_level(2)
    l2_xy = {m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points}
    id_list = list(l2_xy.keys())
    arr = np.asarray(list(l2_xy.values()), dtype=np.float64)

    specs = [
        (3265, "expanding", 14, [("D", "#00f5d4"), ("M", "#c084fc")], "I. Orbit 3265 · k = 14",
         "D: 4-ray pencil (P₅–P₈) · M: 3 rays"),
        (741, "expanding", 13, [("B", "#00f5d4")], "II. Orbit 741 · k = 13",
         "Seed B: 7-ray pencil onto one line"),
        (4331, "contracting", 13, [("V", "#00f5d4"), ("W", "#fb923c")], "III. Orbit 4331 · k = 13",
         "Twin 5-ray pencils: V (5) & W (5)"),
    ]

    w, h = 1500, 640
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        "<defs>",
        '<clipPath id="pp-0"><rect x="20" y="122" width="468" height="414"/></clipPath>',
        '<clipPath id="pp-1"><rect x="516" y="122" width="468" height="414"/></clipPath>',
        '<clipPath id="pp-2"><rect x="1012" y="122" width="468" height="414"/></clipPath>',
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
        f'<text x="{w // 2}" y="34" fill="#f8f9fa" font-family="monospace" '
        'font-size="21" font-weight="bold" text-anchor="middle">'
        "Projective Ray Pencils Behind the Longest Level 3 Ladders</text>",
        f'<text x="{w // 2}" y="58" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        "10 of 11 record k ≥ 13 ranges are 100% pure line–line constructions "
        "fanned out from Level-2 hub points</text>",
    ]

    lbl_bg = 'stroke="#090d16" stroke-width="3.6" paint-order="stroke"'
    for pidx, (oid, direction, k_min, hubs, title, subtitle) in enumerate(specs):
        x0 = 20 + pidx * 496
        parts.append(
            f'<rect x="{x0}" y="82" width="468" height="534" rx="10" fill="#090d16" '
            'stroke="#1e293b" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x0 + 20}" y="112" fill="#ffd166" font-family="monospace" '
            f'font-size="14" font-weight="bold">{escape(title)}</text>'
        )

        with np.load(sections_dir / f"orbit_{oid:04d}.npz") as dat:
            tri = dat["triples"]
            pt_s = dat["pt_s"]
            pt_x = dat["pt_x"]
            pt_y = dat["pt_y"]
            pt_sid = dat["pt_struct_id"]
            pt_kind = dat["pt_kind"]

        _, _, longs, _ = extract_progressive_ranges_from_triples(
            tri, pt_s, min_segments=k_min, top_min_segments=k_min
        )
        item = next(it for it in longs if it["direction"] == direction)
        p_idxs = list(item["point_indices"])
        xs = [float(pt_x[i]) for i in p_idxs]
        ys = [float(pt_y[i]) for i in p_idxs]

        # Focus framing on the ladder core + hub points (trim outermost tail for clarity!)
        hub_map = dict(hubs)
        hub_pts = [l2_xy[hid] for hid, _c in hubs]
        # Include hub points + central 11 ladder vertices (keeps pencil fan dramatic!)
        if oid == 3265:
            focus_x = [p[0] for p in hub_pts] + xs[:12]
            focus_y = [p[1] for p in hub_pts] + ys[:12]
        else:
            # Find core end (where segment lengths are smallest)
            if math.hypot(xs[1] - xs[0], ys[1] - ys[0]) < math.hypot(
                xs[-1] - xs[-2], ys[-1] - ys[-2]
            ):
                focus_x = [p[0] for p in hub_pts] + xs[:11]
                focus_y = [p[1] for p in hub_pts] + ys[:11]
            else:
                focus_x = [p[0] for p in hub_pts] + xs[-11:]
                focus_y = [p[1] for p in hub_pts] + ys[-11:]

        fx0, fx1 = min(focus_x), max(focus_x)
        fy0, fy1 = min(focus_y), max(focus_y)
        cx_w, cy_w = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
        span_w = max(fx1 - fx0, fy1 - fy0, 1.5) * 1.28
        sc = 414.0 / span_w
        vx_c = x0 + 234.0
        vy_c = 329.0

        def px(xv: float, _cx: float = cx_w, _vc: float = vx_c, _sc: float = sc) -> float:
            return _vc + (xv - _cx) * _sc

        def py(yv: float, _cy: float = cy_w, _vc: float = vy_c, _sc: float = sc) -> float:
            return _vc - (yv - _cy) * _sc

        parts.append(f'<g clip-path="url(#pp-{pidx})">')
        # Carrier line segment extending cleanly past ladder
        dx_c, dy_c = xs[-1] - xs[0], ys[-1] - ys[0]
        nm_c = math.hypot(dx_c, dy_c)
        ux_c, uy_c = dx_c / nm_c, dy_c / nm_c
        parts.append(
            f'<line x1="{px(xs[0] - ux_c * 30):.1f}" y1="{py(ys[0] - uy_c * 30):.1f}" '
            f'x2="{px(xs[-1] + ux_c * 30):.1f}" y2="{py(ys[-1] + uy_c * 30):.1f}" '
            'stroke="#4cc9f0" stroke-width="1.5" stroke-opacity="0.45"/>'
        )

        # Draw every parent line; highlight lines belonging to hubs!
        for idx in p_idxs:
            if int(pt_kind[idx]) != 0:
                continue
            vx_pt, vy_pt = float(pt_x[idx]), float(pt_y[idx])
            ln = sp.sympify(lines_srepr[int(pt_sid[idx])])
            lp1 = (float(ln.p1.x.evalf()), float(ln.p1.y.evalf()))
            lp2 = (float(ln.p2.x.evalf()), float(ln.p2.y.evalf()))
            matched_col = None
            matched_hub = None
            for pt_end in (lp1, lp2):
                ds = np.hypot(arr[:, 0] - pt_end[0], arr[:, 1] - pt_end[1])
                bi = int(np.argmin(ds))
                if ds[bi] < 1e-8 and id_list[bi] in hub_map:
                    matched_hub = id_list[bi]
                    matched_col = hub_map[matched_hub]
                    break
            if matched_col and matched_hub:
                hx, hy = l2_xy[matched_hub]
                rdx, rdy = vx_pt - hx, vy_pt - hy
                parts.append(
                    f'<line x1="{px(hx):.1f}" y1="{py(hy):.1f}" '
                    f'x2="{px(hx + rdx * 1.18):.1f}" y2="{py(hy + rdy * 1.18):.1f}" '
                    f'stroke="{matched_col}" stroke-width="2.0" stroke-opacity="0.88"/>'
                )
            else:
                rdx, rdy = lp2[0] - lp1[0], lp2[1] - lp1[1]
                rnm = math.hypot(rdx, rdy)
                if rnm > 0:
                    parts.append(
                        f'<line x1="{px(vx_pt - rdx / rnm * 25):.1f}" '
                        f'y1="{py(vy_pt - rdy / rnm * 25):.1f}" '
                        f'x2="{px(vx_pt + rdx / rnm * 25):.1f}" '
                        f'y2="{py(vy_pt + rdy / rnm * 25):.1f}" '
                        'stroke="#334155" stroke-width="0.9" stroke-opacity="0.55"/>'
                    )

        # Highlight ladder baseline segments in gold/amber
        for m in range(len(xs) - 1):
            col_s = "#ffd166" if m % 2 == 0 else "#f77f00"
            parts.append(
                f'<line x1="{px(xs[m]):.1f}" y1="{py(ys[m]):.1f}" '
                f'x2="{px(xs[m + 1]):.1f}" y2="{py(ys[m + 1]):.1f}" '
                f'stroke="{col_s}" stroke-width="3.6" stroke-linecap="round"/>'
            )
        for xv, yv in zip(xs, ys, strict=True):
            parts.append(
                f'<circle cx="{px(xv):.1f}" cy="{py(yv):.1f}" r="3.4" fill="#f8f9fa" '
                'stroke="#05070c" stroke-width="1.1"/>'
            )

        # Hub point markers + labels
        for hid, hcol in hubs:
            hx, hy = l2_xy[hid]
            parts.append(
                f'<circle cx="{px(hx):.1f}" cy="{py(hy):.1f}" r="8.5" fill="#090d16" '
                f'stroke="{hcol}" stroke-width="2.6"/>'
            )
            parts.append(
                f'<circle cx="{px(hx):.1f}" cy="{py(hy):.1f}" r="3.2" fill="{hcol}"/>'
            )
            parts.append(
                f'<text x="{px(hx) + 12:.1f}" y="{py(hy) + 5:.1f}" fill="{hcol}" '
                f'font-family="monospace" font-size="14" font-weight="bold" {lbl_bg}>'
                f"{escape(hid)}</text>"
            )
        parts.append("</g>")

        # Bottom summary card
        parts.append(
            f'<rect x="{x0 + 18}" y="544" width="432" height="54" rx="7" fill="#0d1321" '
            'stroke="#243247" stroke-width="1.1"/>'
        )
        parts.append(
            f'<text x="{x0 + 234}" y="568" fill="#ffd166" font-family="monospace" '
            f'font-size="11.8" font-weight="bold" text-anchor="middle">{escape(subtitle)}</text>'
        )
        parts.append(
            f'<text x="{x0 + 234}" y="586" fill="#94a3b8" font-family="monospace" '
            f'font-size="10.8" text-anchor="middle">'
            f"orbit {oid}  ·  {len(p_idxs)} vertices  ·  100% line–line</text>"
        )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_l3_k13_by_scale_family_svg(
    ranges_json_path: Path | str,
    out_path: Path | str,
    *,
    extent: float = 116.0,
) -> Path:
    """Export 1400x820 SVG coloring all 36 record k>=13 ranges by radical scale family."""
    from .field_render import SCALE_FAMILY_SPECS, classify_scale_family

    ranges_json_path = Path(ranges_json_path)
    out_path = Path(out_path)
    pr_data = json.loads(ranges_json_path.read_text(encoding="utf-8"))
    top = [r for r in pr_data.get("top_ranges", []) if int(r["k_segments"]) >= 13]

    # Collect exact D2-expanded beams tagged with (family_idx, k_segments, orbit_id)
    beams: dict[
        tuple[int, int, int, int],
        tuple[float, float, float, float, int, int, int],
    ] = {}
    fam_counts: dict[int, int] = {}
    for item in top:
        k_seg = int(item["k_segments"])
        oid = int(item["orbit_id"])
        sc = [float(v) for v in item["s_coords"]]
        g0 = min(abs(sc[j + 1] - sc[j]) for j in range(len(sc) - 1))
        fidx = classify_scale_family(g0)
        if fidx < 0:
            fidx = 0
        mult = int(item["multiplicity"])
        fam_counts[fidx] = fam_counts.get(fidx, 0) + mult
        x0, y0 = float(item["xy_start"][0]), float(item["xy_start"][1])
        x1, y1 = float(item["xy_end"][0]), float(item["xy_end"][1])
        for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            p_a = (fx * x0, fy * y0)
            p_b = (fx * x1, fy * y1)
            if p_b < p_a:
                p_a, p_b = p_b, p_a
            key = (
                round(p_a[0] * 1000),
                round(p_a[1] * 1000),
                round(p_b[0] * 1000),
                round(p_b[1] * 1000),
            )
            beams[key] = (p_a[0], p_a[1], p_b[0], p_b[1], fidx, k_seg, oid)

    w, h = 1400, 820
    map_x, map_y, map_w, map_h = 20, 80, 800, 720
    cx_p = map_x + map_w * 0.5
    cy_p = map_y + map_h * 0.5
    scale = (min(map_w, map_h) - 24.0) / (2.0 * extent)

    def tx(xv: float) -> float:
        return cx_p + xv * scale

    def ty(yv: float) -> float:
        return cy_p - yv * scale

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        "<defs>",
        f'<clipPath id="k13sf-clip"><rect x="{map_x}" y="{map_y}" '
        f'width="{map_w}" height="{map_h}" rx="10"/></clipPath>',
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
        f'<text x="{w // 2}" y="34" fill="#f8f9fa" font-family="monospace" '
        'font-size="21" font-weight="bold" text-anchor="middle">'
        "All 36 Record Progressive Ranges (k ≥ 13) by Algebraic Scale Family</text>",
        f'<text x="{w // 2}" y="58" fill="#94a3b8" font-family="monospace" '
        'font-size="13" text-anchor="middle">'
        "Every k = 13 span is an exact algebraic multiple of L₆ − φ⁻⁵  ·  "
        "All 4 twin k = 14 wings span exact L₇ = 29</text>",
        f'<rect x="{map_x}" y="{map_y}" width="{map_w}" height="{map_h}" rx="10" '
        'fill="#090d16" stroke="#1e293b" stroke-width="1.5"/>',
        '<g clip-path="url(#k13sf-clip)">',
    ]

    # Subtle coordinate axes
    parts.append(
        f'<line x1="{tx(0):.1f}" y1="{map_y}" x2="{tx(0):.1f}" y2="{map_y + map_h}" '
        'stroke="#172235" stroke-width="1.0"/>'
    )
    parts.append(
        f'<line x1="{map_x}" y1="{ty(0):.1f}" x2="{map_x + map_w}" y2="{ty(0):.1f}" '
        'stroke="#172235" stroke-width="1.0"/>'
    )

    # Concentric reference rings at r = 29.23, 60, 108
    for rr, rcol, rdash, rop, rlbl in (
        (29.2254, "#ffd166", "5,5", "0.52", "r = 29.23 (L₇)"),
        (60.0, "#334155", "4,6", "0.75", "r = 60"),
        (108.0, "#ff4dff", "6,6", "0.42", "r = 108 (275, 804)"),
    ):
        parts.append(
            f'<circle cx="{tx(0):.1f}" cy="{ty(0):.1f}" r="{rr * scale:.2f}" '
            f'fill="none" stroke="{rcol}" stroke-width="1.2" stroke-dasharray="{rdash}" '
            f'stroke-opacity="{rop}"/>'
        )
        parts.append(
            f'<text x="{tx(0):.1f}" y="{ty(rr) - 6:.1f}" fill="{rcol}" '
            'font-family="monospace" font-size="10.8" text-anchor="middle" '
            f'fill-opacity="0.88">{escape(rlbl)}</text>'
        )

    # Level-1 Vesica at center
    for cx_v in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{tx(cx_v):.1f}" cy="{ty(0):.1f}" r="{max(2.6, scale):.2f}" '
            'fill="none" stroke="#ff4dff" stroke-width="1.5" stroke-opacity="0.9"/>'
        )

    # Draw outer magenta, cyan, emerald, gold (k=14 on top!) so none are buried
    draw_order = {5: 0, 2: 1, 1: 2, 0: 3}
    sorted_beams = sorted(
        beams.values(), key=lambda b: (draw_order.get(b[4], 0), b[5])
    )
    for x0, y0, x1, y1, fidx, k_seg, _oid in sorted_beams:
        col = str(SCALE_FAMILY_SPECS[fidx]["hex"])
        if k_seg == 14:
            parts.append(
                f'<line x1="{tx(x0):.2f}" y1="{ty(y0):.2f}" '
                f'x2="{tx(x1):.2f}" y2="{ty(y1):.2f}" '
                f'stroke="{col}" stroke-width="9.5" stroke-opacity="0.30" '
                'stroke-linecap="round"/>'
            )
            parts.append(
                f'<line x1="{tx(x0):.2f}" y1="{ty(y0):.2f}" '
                f'x2="{tx(x1):.2f}" y2="{ty(y1):.2f}" '
                'stroke="#fff4d1" stroke-width="3.0" stroke-linecap="round"/>'
            )
            for ex, ey in ((x0, y0), (x1, y1)):
                parts.append(
                    f'<circle cx="{tx(ex):.2f}" cy="{ty(ey):.2f}" r="4.0" '
                    'fill="#fff8e7" stroke="#f77f00" stroke-width="1.5"/>'
                )
        else:
            parts.append(
                f'<line x1="{tx(x0):.2f}" y1="{ty(y0):.2f}" '
                f'x2="{tx(x1):.2f}" y2="{ty(y1):.2f}" '
                f'stroke="{col}" stroke-width="6.5" stroke-opacity="0.22" '
                'stroke-linecap="round"/>'
            )
            parts.append(
                f'<line x1="{tx(x0):.2f}" y1="{ty(y0):.2f}" '
                f'x2="{tx(x1):.2f}" y2="{ty(y1):.2f}" '
                f'stroke="{col}" stroke-width="2.4" stroke-opacity="0.95" '
                'stroke-linecap="round"/>'
            )
            for ex, ey in ((x0, y0), (x1, y1)):
                parts.append(
                    f'<circle cx="{tx(ex):.2f}" cy="{ty(ey):.2f}" r="2.8" '
                    f'fill="{col}" stroke="#05070c" stroke-width="0.7"/>'
                )

    parts.append(
        f'<text x="{map_x + 18}" y="{map_y + map_h - 16}" fill="#94a3b8" '
        'font-family="monospace" font-size="11.2">'
        f"Window: x, y ∈ [−{extent:g}, +{extent:g}]  ·  Magenta Vesica at origin (0, 0)</text>"
    )
    parts.append("</g>")

    # Right legend card (540x720)
    lx, ly, lw_c, lh_c = 840, 80, 540, 720
    parts.extend(
        [
            f'<rect x="{lx}" y="{ly}" width="{lw_c}" height="{lh_c}" rx="10" '
            'fill="#090d16" stroke="#1e293b" stroke-width="1.5"/>',
            f'<text x="{lx + 24}" y="{ly + 36}" fill="#f8f9fa" font-family="monospace" '
            'font-size="15.5" font-weight="bold">'
            "Exact Radical Scale Families (36 Ranges)</text>",
            f'<text x="{lx + 24}" y="{ly + 58}" fill="#94a3b8" font-family="monospace" '
            'font-size="11.8">'
            "Let C₁₃ = L₆ − φ⁻⁵ = 18 − φ⁻⁵ ≈ 17.909830</text>",
        ]
    )

    cards = [
        (
            0,
            "Rational  ℚ · φⁿ",
            "12 ranges",
            "α ∈ {1, ½φ²} mod φ",
            [
                ("orbit 3265 · k=14 (×4 twin)", "span = L₇ = 29.000"),
                ("orbit 4331 · k=13 (×4)", "span = C₁₃ ≈ 17.910"),
                ("orbit 3735 · k=13 (×4 twin)", "span = ½·C₁₃ ≈ 8.955"),
            ],
        ),
        (
            1,
            "Hexagonal  √3 · ℚ · φⁿ",
            "4 ranges",
            "α = √3 / φ ≈ 1.0705",
            [
                ("orbit 1170 · k=13 (×4)", "span = √3 · C₁₃ ≈ 31.021"),
            ],
        ),
        (
            2,
            "Diagonal  √2 · ℚ · φⁿ",
            "12 ranges",
            "α ∈ {√2, φ/√2} mod φ",
            [
                ("orbits 273, 741 · k=13 (×8)", "span = √2·φ · C₁₃ ≈ 40.982"),
                ("orbit 217 · k=13 (×4)", "span = (φ/√2) · C₁₃ ≈ 20.491"),
            ],
        ),
        (
            5,
            "Golden-Hex  √(7−3φ) · φⁿ",
            "8 ranges",
            "α = √(1 + 3φ⁻²) ≈ 1.4649",
            [
                ("orbits 275, 804 · k=13 (×8)", "span = √(7−3φ)·φ³·C₁₃ ≈ 111.137"),
            ],
        ),
    ]

    cur_y = ly + 82
    for fidx, title_c, cnt_lbl, alpha_lbl, lines_c in cards:
        col = str(SCALE_FAMILY_SPECS[fidx]["hex"])
        card_h = 64 + 26 * len(lines_c)
        parts.append(
            f'<rect x="{lx + 20}" y="{cur_y}" width="{lw_c - 40}" height="{card_h}" rx="8" '
            'fill="#0d1321" stroke="#243247" stroke-width="1.2"/>'
        )
        parts.append(
            f'<rect x="{lx + 20}" y="{cur_y}" width="8" height="{card_h}" rx="3" fill="{col}"/>'
        )
        parts.append(
            f'<text x="{lx + 42}" y="{cur_y + 26}" fill="{col}" font-family="monospace" '
            f'font-size="14" font-weight="bold">{escape(title_c)}</text>'
        )
        parts.append(
            f'<text x="{lx + lw_c - 34}" y="{cur_y + 26}" fill="#f8f9fa" '
            f'font-family="monospace" font-size="13" font-weight="bold" text-anchor="end">'
            f"{escape(cnt_lbl)}</text>"
        )
        parts.append(
            f'<text x="{lx + 42}" y="{cur_y + 46}" fill="#94a3b8" font-family="monospace" '
            f'font-size="11.2">{escape(alpha_lbl)}</text>'
        )
        for li, (left_t, right_t) in enumerate(lines_c):
            yy = cur_y + 72 + li * 25
            parts.append(
                f'<text x="{lx + 42}" y="{yy}" fill="#e2e8f0" font-family="monospace" '
                f'font-size="11.6">{escape(left_t)}</text>'
            )
            parts.append(
                f'<text x="{lx + lw_c - 34}" y="{yy}" fill="{col}" font-family="monospace" '
                f'font-size="11.4" text-anchor="end">{escape(right_t)}</text>'
            )
        cur_y += card_h + 16

    # Summary footer box inside legend card
    total_k13 = sum(fam_counts.values())
    parts.extend(
        [
            f'<rect x="{lx + 20}" y="{ly + lh_c - 118}" width="{lw_c - 40}" height="96" '
            'rx="8" fill="#0d1321" stroke="#334155" stroke-width="1.2"/>',
            f'<text x="{lx + lw_c // 2}" y="{ly + lh_c - 88}" fill="#ffd166" '
            'font-family="monospace" font-size="13.2" font-weight="bold" text-anchor="middle">'
            f"12 + 4 + 12 + 8 = {total_k13} D2-Expanded Ladders</text>",
            f'<text x="{lx + lw_c // 2}" y="{ly + lh_c - 64}" fill="#cbd5e1" '
            'font-family="monospace" font-size="11.2" text-anchor="middle">'
            "Zero √6 or √5/√15 ladders reach k ≥ 13</text>",
            f'<text x="{lx + lw_c // 2}" y="{ly + lh_c - 42}" fill="#4cc9f0" '
            'font-family="monospace" font-size="11.0" text-anchor="middle">'
            "(√5 &amp; √15 peak at k = 12: exact F₆√5, F₆√15)</text>",
        ]
    )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def export_l3_spread_bundles_svg(
    jsonl_path: Path | str,
    sigs_path: Path | str,
    out_path: Path | str,
    *,
    extent: float = 5.0,
) -> Path:
    """Export 1500x1040 SVG of 5 reflected-slope rational spread bundles + top-12 bar chart."""
    from fractions import Fraction

    jsonl_path = Path(jsonl_path)
    sigs_path = Path(sigs_path)
    out_path = Path(out_path)

    with np.load(sigs_path) as data:
        lsigs = data["lsigs"]
    a_arr = lsigs[:, 0].astype(np.float64)
    b_arr = lsigs[:, 1].astype(np.float64)
    c_arr = lsigs[:, 2].astype(np.float64)
    n2 = a_arr * a_arr + b_arr * b_arr
    spread = (a_arr * a_arr) / n2

    recs = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    line_goldens = np.zeros(len(lsigs), dtype=np.int64)
    for rec in recs:
        ng = int(rec["n_sections"])
        for li in rec["members"]:
            line_goldens[int(li)] = ng
    total_goldens = int(line_goldens.sum())

    bundles = [
        (3 / 4, "s = 3/4  (±60°)", "Hexagonal diagonal"),
        (3 / 8, "s = 3/8  (±37.761°)", "Twisted Star rational spoke"),
        (1 / 16, "s = 1/16  (±14.478°)", "Split-Dodecagon anchor"),
        (1 / 2, "s = 1/2  (±45°)", "Diagonal checkerboard"),
        (1 / 28, "s = 1/28  (±10.893°)", "Rational 28-spread lattice"),
    ]

    w, h = 1500, 1040
    pw, ph = 464, 430
    gx, gy = 26, 28
    top_y = 92

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'width="100%" height="100%" class="levels-svg">',
        "<defs>",
    ]
    for idx in range(5):
        row, col = divmod(idx, 3)
        px = 28 + col * (pw + gx)
        py = top_y + row * (ph + gy)
        parts.append(
            f'<clipPath id="sb-{idx}"><rect x="{px + 1}" y="{py + 44}" '
            f'width="{pw - 2}" height="{ph - 84}"/></clipPath>'
        )
    parts.extend(
        [
            "</defs>",
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#05070c"/>',
            f'<text x="{w // 2}" y="38" fill="#f8f9fa" font-family="monospace" '
            'font-size="22" font-weight="bold" text-anchor="middle">'
            "Reflected Same-Slope Spread Bundles in Level 3</text>",
            f'<text x="{w // 2}" y="66" fill="#94a3b8" font-family="monospace" '
            'font-size="13.5" text-anchor="middle">'
            "Gold: +θ positive slope  ·  Cyan: −θ reflected slope  ·  "
            "Both share identical rational spread s = a² / (a² + b²)</text>",
        ]
    )

    for idx, (s_target, title_b, note_b) in enumerate(bundles):
        row, col = divmod(idx, 3)
        px = 28 + col * (pw + gx)
        py = top_y + row * (ph + gy)
        mask = np.abs(spread - s_target) < 1e-7
        idxs = np.flatnonzero(mask)
        n_l = int(idxs.size)
        g_tot = int(line_goldens[idxs].sum())

        vx_c = px + pw * 0.5
        vy_c = py + 44 + (ph - 84) * 0.5
        sc = (ph - 102) / (2.0 * extent)
        half_span = extent * 2.5

        def _tx(xv: float, _vc: float = vx_c, _sc: float = sc) -> float:
            return _vc + xv * _sc

        def _ty(yv: float, _vc: float = vy_c, _sc: float = sc) -> float:
            return _vc - yv * _sc

        parts.append(
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" '
            'fill="#090d16" stroke="#1e293b" stroke-width="1.4"/>'
        )
        parts.append(
            f'<text x="{px + 18}" y="{py + 28}" fill="#f8f9fa" font-family="monospace" '
            f'font-size="14.5" font-weight="bold">{escape(title_b)}</text>'
        )
        parts.append(
            f'<text x="{px + pw - 18}" y="{py + 28}" fill="#ffd166" font-family="monospace" '
            f'font-size="12" text-anchor="end">{n_l} lines</text>'
        )

        parts.append(f'<g clip-path="url(#sb-{idx})">')
        parts.append(
            f'<rect x="{px + 1}" y="{py + 44}" width="{pw - 2}" height="{ph - 84}" '
            'fill="#060911"/>'
        )
        n_pos = 0
        n_neg = 0
        for li in idxs:
            a = float(a_arr[li])
            b = float(b_arr[li])
            c = float(c_arr[li])
            nm2 = a * a + b * b
            nm = math.sqrt(nm2)
            p0x = -a * c / nm2
            p0y = -b * c / nm2
            ux = -b / nm
            uy = a / nm
            # Slope sign: (-a/b) > 0 iff a*b < 0
            is_pos = (a * b) <= 0.0
            if is_pos:
                n_pos += 1
                col_s = "#ffd166"
            else:
                n_neg += 1
                col_s = "#4cc9f0"
            parts.append(
                f'<line x1="{_tx(p0x - ux * half_span):.1f}" '
                f'y1="{_ty(p0y - uy * half_span):.1f}" '
                f'x2="{_tx(p0x + ux * half_span):.1f}" '
                f'y2="{_ty(p0y + uy * half_span):.1f}" '
                f'stroke="{col_s}" stroke-width="1.35" stroke-opacity="0.72"/>'
            )

        # Level-1 Vesica reference
        for cx_v in (-0.5, 0.5):
            parts.append(
                f'<circle cx="{_tx(cx_v):.1f}" cy="{_ty(0.0):.1f}" r="{sc:.1f}" '
                'fill="none" stroke="#ff4dff" stroke-width="1.6" stroke-opacity="0.88"/>'
            )
        parts.append("</g>")

        parts.append(
            f'<text x="{px + 18}" y="{py + ph - 16}" fill="#cbd5e1" '
            f'font-family="monospace" font-size="11.2">'
            f"{escape(note_b)} · +{n_pos}/−{n_neg}</text>"
        )
        parts.append(
            f'<text x="{px + pw - 18}" y="{py + ph - 16}" fill="#94a3b8" '
            f'font-family="monospace" font-size="11.2" text-anchor="end">'
            f"{g_tot:,} goldens</text>"
        )

    # Panel 5: Horizontal log-bar chart of Top 12 Pure Rational Spreads (q <= 100)
    px = 28 + 2 * (pw + gx)
    py = top_y + 1 * (ph + gy)
    parts.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" '
        'fill="#090d16" stroke="#1e293b" stroke-width="1.4"/>'
    )
    parts.append(
        f'<text x="{px + 18}" y="{py + 28}" fill="#ffd166" font-family="monospace" '
        'font-size="14.5" font-weight="bold">Top 12 Pure Rational Spreads (q ≤ 100)</text>'
    )

    rat_hits: dict[Fraction, tuple[int, int]] = {}
    rat_mask = np.zeros(len(lsigs), dtype=bool)
    for sv in np.unique(np.round(spread, 9)):
        fr = Fraction(float(sv)).limit_denominator(100)
        if abs(float(fr) - float(sv)) < 1e-7:
            m = np.abs(spread - float(fr)) < 1e-7
            rat_mask |= m
            rat_hits[fr] = (int(m.sum()), int(line_goldens[m].sum()))
    top_rat = sorted(rat_hits.items(), key=lambda kv: -kv[1][1])[:12]
    max_log = math.log10(max(top_rat[0][1][1], 10))
    bx0 = px + 88
    bw_max = 260.0
    for bi, (fr, (nl_r, ng_r)) in enumerate(top_rat):
        yy = py + 50 + bi * 26
        bw = (math.log10(max(ng_r, 1)) / max_log) * bw_max
        col_b = "#ffd166" if bi < 4 else ("#00f5d4" if bi < 6 else "#c084fc")
        parts.append(
            f'<text x="{bx0 - 10}" y="{yy + 13}" fill="#e2e8f0" font-family="monospace" '
            f'font-size="11.2" font-weight="bold" text-anchor="end">{escape(str(fr))}</text>'
        )
        parts.append(
            f'<rect x="{bx0}" y="{yy + 2}" width="{bw_max:.0f}" height="15" rx="3" '
            'fill="#111827"/>'
        )
        parts.append(
            f'<rect x="{bx0}" y="{yy + 2}" width="{bw:.1f}" height="15" rx="3" '
            f'fill="{col_b}" fill-opacity="0.86"/>'
        )
        parts.append(
            f'<text x="{bx0 + bw_max + 8}" y="{yy + 13}" fill="{col_b}" '
            f'font-family="monospace" font-size="10.4">{ng_r // 1000:,}k ({nl_r})</text>'
        )

    tot_rat_l = int(rat_mask.sum())
    tot_rat_g = int(line_goldens[rat_mask].sum())
    parts.extend(
        [
            f'<rect x="{px + 18}" y="{py + ph - 62}" width="{pw - 36}" height="46" rx="7" '
            'fill="#0d1321" stroke="#334155" stroke-width="1.1"/>',
            f'<text x="{px + pw // 2}" y="{py + ph - 40}" fill="#ffd166" '
            'font-family="monospace" font-size="11.4" font-weight="bold" text-anchor="middle">'
            f"{len(rat_hits)} Rational Spreads · {tot_rat_l:,} Lines "
            f"({100.0 * tot_rat_l / len(lsigs):.2f}%)</text>",
            f'<text x="{px + pw // 2}" y="{py + ph - 23}" fill="#cbd5e1" '
            'font-family="monospace" font-size="10.8" text-anchor="middle">'
            f"{tot_rat_g:,} Golden Sections ({100.0 * tot_rat_g / total_goldens:.2f}%)</text>",
        ]
    )

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path
