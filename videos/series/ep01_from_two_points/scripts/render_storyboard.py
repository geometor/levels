"""Render Episode 1's 20 real 1280x720 storyboard keyframes + 2x10 contact sheet.

Strictly uses real exact geometry from ``build_level(0..2)``,
``runs/l3_structures_sigs.npz``, and ``common/fabric_render.py`` rendered in
canonical Explorer style (2x supersampled ``LANCZOS``) and native exact-viewport
C99 HDR. Zero Matplotlib, zero synthetic cartoons, zero PNG upscaling.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp
import sympy.geometry as spg
from PIL import Image, ImageDraw

_SERIES_ROOT = Path(__file__).resolve().parents[2]
_COMMON_DIR = _SERIES_ROOT / "common"
_REPO_ROOT = _SERIES_ROOT.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_COMMON_DIR, _SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from explorer_render import (  # noqa: E402
    BG_RGB,
    EXPLORER_CIRCLE,
    EXPLORER_CORAL,
    EXPLORER_GOLD,
    EXPLORER_LINE,
    EXPLORER_SEED,
    EXPLORER_SELECT,
    EXPLORER_TEAL,
    EXPLORER_WHITE,
    ExplorerCanvas,
    draw_left_element_panel,
    draw_left_tally,
    draw_tv_overlay,
    norm_line,
    render_l3_structures_native,
)
from fabric_render import (  # noqa: E402
    FabricContext,
    ensure_oort_cloud_cache,
    get_fabric_context,
    load_opening_discovery_bundle,
    render_microscope_frame,
    render_oort_cloud_frame,
    render_open_kf01_archipelago,
    render_open_kf02_caverns,
    render_open_kf03_crown,
    render_open_kf04_soddy_b,
    render_open_kf05_crown_8,
    render_open_kf06_polygons,
    render_open_kf07_pentagons,
    render_open_kf08_galaxy,
    render_strata_frame,
)
from geometor.model import intersect_2d  # noqa: E402
from geometor.model.utils import clean_expr  # noqa: E402
from mathjax_render import render_mathjax_rgba  # noqa: E402

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font, accum_segments  # noqa: E402

W, H = 1280, 720
OUT_DIR = Path(__file__).resolve().parents[1] / "storyboard"
SIGS_PATH = _REPO_ROOT / "runs" / "l3_structures_sigs.npz"


def _fmt_sym(expr: sp.Expr) -> str:
    """Format a SymPy expression cleanly with Unicode radicals and minus signs."""
    s = str(sp.simplify(expr))
    s = s.replace("sqrt(", "√(")
    s = s.replace("√(3)", "√3").replace("√(5)", "√5").replace("√(15)", "√15")
    s = s.replace("*", "").replace("-", "−")
    return s


def _exact_box_intersections(
    lines: np.ndarray,
    circs: np.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[tuple[float, float]]:
    """Compute exact L-L, L-C, and C-C intersections inside a small viewport."""
    raw: list[tuple[float, float]] = []

    nl = len(lines)
    for i in range(nl):
        a1, b1, c1 = float(lines[i, 0]), float(lines[i, 1]), float(lines[i, 2])
        for j in range(i + 1, nl):
            a2, b2, c2 = float(lines[j, 0]), float(lines[j, 1]), float(lines[j, 2])
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-12:
                continue
            x = (b1 * c2 - b2 * c1) / det
            y = (c1 * a2 - c2 * a1) / det
            if xmin <= x <= xmax and ymin <= y <= ymax:
                raw.append((x, y))

    nc = len(circs)
    for i in range(nl):
        a, b, c = float(lines[i, 0]), float(lines[i, 1]), float(lines[i, 2])
        nrm = math.hypot(a, b)
        if nrm < 1e-12:
            continue
        an, bn, cn = a / nrm, b / nrm, c / nrm
        for j in range(nc):
            cx, cy, r = float(circs[j, 0]), float(circs[j, 1]), float(circs[j, 2])
            d = an * cx + bn * cy + cn
            if abs(d) > r + 1e-11:
                continue
            h2 = max(0.0, r * r - d * d)
            h = math.sqrt(h2)
            px, py = cx - d * an, cy - d * bn
            tx, ty = -bn, an
            for sgn in (1.0, -1.0) if h > 1e-11 else (1.0,):
                x, y = px + sgn * h * tx, py + sgn * h * ty
                if xmin <= x <= xmax and ymin <= y <= ymax:
                    raw.append((x, y))

    for i in range(nc):
        x1, y1, r1 = float(circs[i, 0]), float(circs[i, 1]), float(circs[i, 2])
        for j in range(i + 1, nc):
            x2, y2, r2 = float(circs[j, 0]), float(circs[j, 1]), float(circs[j, 2])
            dx, dy = x2 - x1, y2 - y1
            d = math.hypot(dx, dy)
            if d < 1e-11 or d > r1 + r2 + 1e-11 or d < abs(r1 - r2) - 1e-11:
                continue
            a_val = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
            h2 = max(0.0, r1 * r1 - a_val * a_val)
            h = math.sqrt(h2)
            ux, uy = dx / d, dy / d
            px, py = x1 + a_val * ux, y1 + a_val * uy
            for sgn in (1.0, -1.0) if h > 1e-11 else (1.0,):
                x, y = px + sgn * h * (-uy), py + sgn * h * ux
                if xmin <= x <= xmax and ymin <= y <= ymax:
                    raw.append((x, y))

    # Deduplicate points within tolerance proportional to box width
    tol = (xmax - xmin) * 1.5e-4
    tol2 = tol * tol
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    uniq: list[tuple[float, float]] = []
    inv_t = 1.0 / max(tol, 1e-12)
    for x, y in raw:
        gx, gy = int(math.floor(x * inv_t)), int(math.floor(y * inv_t))
        dup = False
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for qx, qy in grid.get((gx + ox, gy + oy), ()):
                    if (x - qx) ** 2 + (y - qy) ** 2 <= tol2:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            grid.setdefault((gx, gy), []).append((x, y))
            uniq.append((x, y))
    return uniq


def _extract_l2_data() -> dict[str, object]:
    """Load real Level 1 and Level 2 geometry and symbolic properties dynamically."""
    m1 = build_level(1)
    m2 = build_level(2)

    pts_xy: dict[str, tuple[float, float]] = {}
    pts_sym: dict[str, tuple[sp.Expr, sp.Expr]] = {}
    pts_latex: dict[str, tuple[str, str]] = {}
    pts_parents: dict[str, list[str]] = {}
    for p in m2.points:
        info = m2[p]
        pid = info.ID
        pts_xy[pid] = (float(p.x.evalf()), float(p.y.evalf()))
        pts_sym[pid] = (sp.simplify(p.x), sp.simplify(p.y))
        pts_latex[pid] = (sp.latex(clean_expr(p.x)), sp.latex(clean_expr(p.y)))
        pts_parents[pid] = [m2[par].ID for par in (info.parents or [])]

    lines_info: dict[str, dict[str, object]] = {}
    for ln in m2.lines:
        info = m2[ln]
        lid = info.ID
        parts = lid.strip("[] ").split()
        def_ids = (
            [parts[0], parts[1]]
            if len(parts) == 2
            else [m2[q].ID for q in list(info.pts or ())[:2]]
        )
        lines_info[lid] = {
            "p1": (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            "p2": (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
            "eq_str": _fmt_sym(ln.equation()),
            "latex_abc": [sp.latex(clean_expr(c)) for c in ln.coefficients],
            "pts": [m2[q].ID for q in list(info.pts or ())],
            "def_ids": def_ids,
        }

    circs_info: dict[str, dict[str, object]] = {}
    for c in m2.circles:
        info = m2[c]
        cid = info.ID
        # Find defining center and outer point R from ID format "( C R )"
        parts = cid.strip("() ").split()
        c_id, r_id = (parts[0], parts[1]) if len(parts) == 2 else ("A", "B")
        circs_info[cid] = {
            "center": (float(c.center.x.evalf()), float(c.center.y.evalf())),
            "r": float(c.radius.evalf()),
            "r_sym": _fmt_sym(c.radius),
            "c_sym": f"({_fmt_sym(c.center.x)}, {_fmt_sym(c.center.y)})",
            "latex_hkr": [
                sp.latex(clean_expr(c.center.x)),
                sp.latex(clean_expr(c.center.y)),
                sp.latex(clean_expr(c.radius)),
            ],
            "c_id": c_id,
            "r_id": r_id,
            "pts": [m2[q].ID for q in (info.pts or [])],
        }

    l1_pts = {m1[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m1.points}
    return {
        "m1": m1,
        "m2": m2,
        "l1_pts": l1_pts,
        "pts_xy": pts_xy,
        "pts_sym": pts_sym,
        "pts_latex": pts_latex,
        "pts_parents": pts_parents,
        "lines": lines_info,
        "circles": circs_info,
    }


def _draw_l2_backdrop(
    cv: ExplorerCanvas,
    data: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    *,
    line_alpha: int = 230,
    circ_alpha: int = 215,
    pt_alpha: int = 255,
    line_w: float = 1.9,
    circ_w: float = 2.0,
    pt_r: float = 3.4,
    ring_px: float = 1.6,
    skip_lines: set[str] | None = None,
    skip_circs: set[str] | None = None,
) -> None:
    lines: dict[str, dict[str, object]] = data["lines"]  # type: ignore[assignment]
    circs: dict[str, dict[str, object]] = data["circles"]  # type: ignore[assignment]
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]

    for lid, li in lines.items():
        if skip_lines and lid in skip_lines:
            continue
        cv.draw_ray_line(
            li["p1"],  # type: ignore[arg-type]
            li["p2"],  # type: ignore[arg-type]
            1.0,
            cx,
            cy,
            half_x,
            color=EXPLORER_LINE,
            alpha=line_alpha,
            width_px=line_w,
            tip_glow=False,
        )
    for cid, ci in circs.items():
        if skip_circs and cid in skip_circs:
            continue
        cv.draw_circle_static(
            ci["center"],  # type: ignore[arg-type]
            float(ci["r"]),  # type: ignore[arg-type]
            cx,
            cy,
            half_x,
            color=EXPLORER_CIRCLE,
            alpha=circ_alpha,
            width_px=circ_w,
        )
    if pt_alpha > 0:
        for pid, (px, py) in pts_xy.items():
            if pid in ("A", "B"):
                continue
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                half_x,
                radius_px=pt_r,
                ring_px=ring_px,
                alpha=pt_alpha,
            )
        for sid in ("A", "B"):
            px, py = pts_xy[sid]
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                half_x,
                radius_px=pt_r + 1.4,
                ring_px=ring_px + 0.5,
                alpha=pt_alpha,
                is_seed=True,
            )


def _kf01_overture_seed_b_15000x(fc: FabricContext) -> tuple[Image.Image, dict[str, object]]:
    """Pure edge-to-edge opening graphic: 15,000x Seed B compass graze, ZERO text."""
    im, info = render_microscope_frame(
        0.5,
        0.0,
        0.00090,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 130),
        circle_rgba=(232, 121, 249, 140),
        line_w_720=1.25,
        circle_w_720=1.35,
        hi_circles=[
            (5394, (*EXPLORER_CORAL, 240), 1.9),
            (5674, (*EXPLORER_CORAL, 240), 1.9),
        ],
        show_points=True,
        compute_incidences=True,
        dot_radii_720=(1.55, 2.35, 3.2),
        beacons=[(0.5, 0.0, "", EXPLORER_SEED, (0.0, 0.0))],
        beacon_r_720=3.4,
        axis_guides=(True, False),
    )
    return im, info


def _kf02_overture_hub_v_2250x(
    fc: FabricContext,
    n_lines_total: int,
    n_circs_total: int,
) -> tuple[Image.Image, dict[str, object]]:
    """2,250x microscope around golden super-pencil hub V = (0, -sqrt(15)/2)."""
    vy = -math.sqrt(15.0) * 0.5
    im, info = render_microscope_frame(
        0.0,
        vy,
        0.006,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 108),
        circle_rgba=(232, 121, 249, 118),
        line_w_720=1.05,
        circle_w_720=1.10,
        show_points=True,
        compute_incidences=True,
        dot_radii_720=(1.45, 2.25, 3.0),
        beacons=[(0.0, vy, "V", EXPLORER_WHITE, (18.0, -24.0))],
        beacon_r_720=3.8,
        beacon_font_720=22.0,
    )
    draw_tv_overlay(
        im,
        title="Super-Hub V",
        kicker="LEVEL 3  ·  2,250× MICROSCOPE",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points="~1.72B",
        lines=n_lines_total,
        circles=n_circs_total,
        extras=[
            ("WINDOW CROSSINGS", f"{int(info['unique_pts']):,}", EXPLORER_GOLD),  # type: ignore[arg-type]
        ],
    )
    return im, info


def _kf03_overture_rosette_f_600x(
    fc: FabricContext,
    n_lines_total: int,
    n_circs_total: int,
) -> tuple[Image.Image, dict[str, object]]:
    """600x microscope around Vesica peak F = (0, +sqrt(3)/2): universal 202-circle rosette."""
    fy = math.sqrt(3.0) * 0.5
    im, info = render_microscope_frame(
        0.0,
        fy,
        0.0225,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 126),
        circle_rgba=(232, 121, 249, 138),
        line_w_720=0.95,
        circle_w_720=1.20,
        show_points=False,
        beacons=[(0.0, fy, "F", EXPLORER_WHITE, (18.0, -24.0))],
        beacon_r_720=3.8,
        beacon_font_720=22.0,
    )
    draw_tv_overlay(
        im,
        title="202-Circle Rosette",
        kicker="LEVEL 3  ·  600× MICROSCOPE",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points="~1.72B",
        lines=n_lines_total,
        circles=n_circs_total,
        extras=[("CIRCLES PER L2 HUB", "202", EXPLORER_CIRCLE)],
    )
    return im, info


def _kf04_overture_tangent_arches(fc: FabricContext) -> Image.Image:
    """Coaxial x/y circle weave framed between A, B, and F with 66 gold axis-tangent arches."""
    mx_c = fc.masks["x_centered_c"]
    my_c = fc.masks["y_centered_c"]
    tx_c = fc.masks["axis_tangent_c"]
    tang_ids = np.where(tx_c)[0]
    im = render_strata_frame(
        0.0,
        math.sqrt(3.0) * 0.25,
        0.96,
        W,
        H,
        ctx=fc,
        circle_mask_a=mx_c,
        circle_mask_b=my_c,
        rgb_a=(56.0, 206.0, 248.0),
        rgb_b=(236.0, 86.0, 252.0),
        gamma_a=1.28,
        gamma_b=1.30,
        floor_pct=8.0,
        hi_circles=tang_ids,
        hi_circle_rgba=(*EXPLORER_GOLD, 165),
        hi_circle_w_720=1.0,
        beacons=[
            (-0.5, 0.0, "A", EXPLORER_SEED, (-20.0, -24.0)),
            (0.5, 0.0, "B", EXPLORER_SEED, (10.0, -24.0)),
            (0.0, math.sqrt(3.0) * 0.5, "F", EXPLORER_WHITE, (10.0, -24.0)),
        ],
    )
    draw_tv_overlay(
        im,
        title="Coaxial Arch Lattice",
        kicker="FILTER  ·  AXIS-ALIGNED CIRCLES",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("X-AXIS CIRCLES", f"{int(mx_c.sum()):,}", EXPLORER_LINE),
            ("Y-AXIS CIRCLES", f"{int(my_c.sum()):,}", EXPLORER_CIRCLE),
        ],
        extras=[("TANGENT ARCHES", f"{int(len(tang_ids)):,}", EXPLORER_GOLD)],
    )
    return im


def _kf05_overture_prime_filter(fc: FabricContext) -> Image.Image:
    """Dual-hue radical filter comparing root-11 (teal) against root-5 (gold) strata."""
    p11_l, p11_c = fc.masks["p11_l"], fc.masks["p11_c"]
    p5_l, p5_c = fc.masks["p5_l"], fc.masks["p5_c"]
    np_c = fc.masks["new_prime_c"]
    im = render_strata_frame(
        0.0,
        0.0,
        2.45,
        W,
        H,
        ctx=fc,
        line_mask_a=p11_l,
        circle_mask_a=p11_c,
        line_mask_b=p5_l,
        circle_mask_b=p5_c,
        rgb_a=(46.0, 224.0, 240.0),
        rgb_b=(255.0, 198.0, 72.0),
        gamma_a=1.52,
        gamma_b=1.55,
        floor_pct=16.0,
        show_seeds=True,
        seed_radius_720=1.6,
    )
    draw_tv_overlay(
        im,
        title="Radical Strata",
        kicker="FILTER  ·  PRIME SQUARE ROOTS",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("ROOT 11 CURVES", f"{int(p11_l.sum() + p11_c.sum()):,}", EXPLORER_TEAL),
            ("ROOT 5 CURVES", f"{int(p5_l.sum() + p5_c.sum()):,}", EXPLORER_GOLD),
        ],
        extras=[("NEW-PRIME CIRCLES", f"{int(np_c.sum()):,}", EXPLORER_CIRCLE)],
    )
    return im


def _kf06_overture_totality(lsigs: np.ndarray, csigs: np.ndarray) -> Image.Image:
    """Full Level-3 totality (half_x = 14.8) immediately prior to the collapse to A, B."""
    im = render_l3_structures_native(
        lsigs[:, 0],
        lsigs[:, 1],
        lsigs[:, 2],
        csigs[:, 0],
        csigs[:, 1],
        csigs[:, 2],
        cx=0.0,
        cy=0.0,
        half_x=14.8,
        w=W,
        h=H,
        mode="combined",
        l_gain=1.05,
        c_gain=1.12,
        gamma=1.82,
    )
    ov = ExplorerCanvas(W, H, ss=2, transparent=True)
    ov.draw_point(-0.5, 0.0, 0.0, 0.0, 14.8, radius_px=1.8, ring_px=0.9, is_seed=True)
    ov.draw_point(0.5, 0.0, 0.0, 0.0, 14.8, radius_px=1.8, ring_px=0.9, is_seed=True)
    im = Image.alpha_composite(im.convert("RGBA"), ov.finish()).convert("RGB")
    draw_tv_overlay(
        im,
        title="The Full Totality",
        kicker="LEVEL 3  ·  FULL HORIZON",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points="~1.72B",
        lines=len(lsigs),
        circles=len(csigs),
        extras=[("UNIQUE CURVES", f"{len(lsigs) + len(csigs):,}", EXPLORER_GOLD)],
    )
    return im


def _kf07_level0_two_points(data: dict[str, object]) -> Image.Image:
    """Pure Level-0 frame: strictly the two given green points A and B alone."""
    l1_pts: dict[str, tuple[float, float]] = data["l1_pts"]  # type: ignore[assignment]
    hx = 2.3
    cv = ExplorerCanvas(W, H, ss=2)
    for sid, off in (("A", (-20, 26)), ("B", (20, 26))):
        px, py = l1_pts[sid]
        cv.draw_point(px, py, 0.0, 0.0, hx, radius_px=6.2, ring_px=2.8, is_seed=True)
        cv.draw_label(px, py, sid, 0.0, 0.0, hx, offset_px=off, size_px=26, color=EXPLORER_SEED)
    im = cv.finish()
    draw_tv_overlay(
        im,
        title="It Starts With Two Points",
        kicker="LEVEL 0  ·  THE GIVEN PAIR",
        title_alpha=1.0,
    )
    draw_left_tally(im, points=2, lines=0, circles=0, points_is_seed=True)
    return im


def _kf08_l1_one_pair(data: dict[str, object]) -> Image.Image:
    """Pair-first L0 -> L1: the single unordered pair {A, B} highlighted before construction."""
    l1_pts: dict[str, tuple[float, float]] = data["l1_pts"]  # type: ignore[assignment]
    hx = 2.3
    a_pt, b_pt = l1_pts["A"], l1_pts["B"]
    cv = ExplorerCanvas(W, H, ss=2)
    cv.draw_highlight_segment(
        a_pt, b_pt, 0.0, 0.0, hx, color=EXPLORER_GOLD, width_px=8.4, marker_radius_px=11.8
    )
    cv.draw_segment(a_pt, b_pt, 0.0, 0.0, hx, color=EXPLORER_GOLD, width_px=2.8)
    for sid, off in (("A", (-20, 26)), ("B", (20, 26))):
        px, py = l1_pts[sid]
        cv.draw_point(px, py, 0.0, 0.0, hx, radius_px=6.2, ring_px=2.8, is_seed=True)
        cv.draw_label(px, py, sid, 0.0, 0.0, hx, offset_px=off, size_px=26, color=EXPLORER_SEED)
    im = cv.finish()
    draw_tv_overlay(
        im,
        title="One Pair to Traverse",
        kicker="LEVEL 0 → LEVEL 1",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points=2,
        lines=0,
        circles=0,
        points_is_seed=True,
        extras=[("PAIRS", "1", EXPLORER_GOLD)],
    )
    return im


def _kf10_l2_fifteen_pairs(data: dict[str, object]) -> Image.Image:
    """Pair-first L1 -> L2: all C(6,2) = 15 unordered pairs across {A..F} before cascade."""
    l1_pts: dict[str, tuple[float, float]] = data["l1_pts"]  # type: ignore[assignment]
    hx = 2.3
    a_pt, b_pt = l1_pts["A"], l1_pts["B"]
    cv = ExplorerCanvas(W, H, ss=2)
    # Soft dimmed L1 Vesica curves
    cv.draw_ray_line(
        a_pt, b_pt, 1.0, 0.0, 0.0, hx, color=EXPLORER_LINE, alpha=52, width_px=1.8, tip_glow=False
    )
    cv.draw_circle_static(a_pt, 1.0, 0.0, 0.0, hx, color=EXPLORER_CIRCLE, alpha=52, width_px=1.9)
    cv.draw_circle_static(b_pt, 1.0, 0.0, 0.0, hx, color=EXPLORER_CIRCLE, alpha=52, width_px=1.9)

    ids = ("A", "B", "C", "D", "E", "F")
    # Layer 2 highlight on one active non-axial pair (E, D)
    cv.draw_highlight_segment(
        l1_pts["E"],
        l1_pts["D"],
        0.0,
        0.0,
        hx,
        color=EXPLORER_GOLD,
        width_px=7.2,
        marker_radius_px=10.6,
    )
    # All 15 unordered pair chords connecting {A, B, C, D, E, F}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            p1, p2 = l1_pts[ids[i]], l1_pts[ids[j]]
            is_act = (ids[i], ids[j]) in (("D", "E"), ("E", "D"))
            cv.draw_segment(
                p1,
                p2,
                0.0,
                0.0,
                hx,
                color=EXPLORER_GOLD,
                alpha=245 if is_act else 165,
                width_px=2.6 if is_act else 1.9,
            )

    for pid in ("C", "D", "E", "F"):
        cv.draw_point(*l1_pts[pid], 0.0, 0.0, hx, radius_px=5.2, ring_px=2.6)
    for sid in ("A", "B"):
        cv.draw_point(*l1_pts[sid], 0.0, 0.0, hx, radius_px=5.8, ring_px=2.8, is_seed=True)

    offsets = {
        "A": (-24, 24),
        "B": (24, 24),
        "C": (-26, -24),
        "D": (26, -24),
        "E": (0, 32),
        "F": (0, -32),
    }
    for pid in ids:
        px, py = l1_pts[pid]
        cv.draw_label(
            px,
            py,
            pid,
            0.0,
            0.0,
            hx,
            offset_px=offsets[pid],
            size_px=26,
            color=EXPLORER_SEED if pid in ("A", "B") else EXPLORER_WHITE,
        )

    im = cv.finish()
    draw_tv_overlay(
        im,
        title="Fifteen Pairs to Traverse",
        kicker="LEVEL 1 → LEVEL 2",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points=6,
        lines=1,
        circles=2,
        extras=[("PAIRS", "15", EXPLORER_GOLD)],
    )
    return im


def _kf18_l3_20503_pairs(data: dict[str, object]) -> Image.Image:
    """Pair-first L2 -> L3: symmetric mid-sweep of C(203,2)=20,503 pairs, 1 active chord."""
    hx = 5.2
    hy = hx * H / W
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]
    coords = list(pts_xy.values())
    n = len(coords)
    orbits: dict[
        tuple[tuple[float, float], tuple[float, float]],
        list[tuple[tuple[float, float], tuple[float, float]]],
    ] = {}
    for i in range(n):
        p0 = coords[i]
        for j in range(i + 1, n):
            p1 = coords[j]
            variants = []
            for sx, sy in ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)):
                a = (round(sx * p0[0], 5), round(sy * p0[1], 5))
                b = (round(sx * p1[0], 5), round(sy * p1[1], 5))
                variants.append((a, b) if a <= b else (b, a))
            orbits.setdefault(min(variants), []).append((p0, p1))

    sorted_orbs = [
        segs
        for _, segs in sorted(
            orbits.items(),
            key=lambda kv: (
                round(
                    math.hypot(
                        0.5 * (kv[1][0][0][0] + kv[1][0][1][0]),
                        0.5 * (kv[1][0][0][1] + kv[1][0][1][1]),
                    ),
                    4,
                ),
                round(
                    abs(
                        math.atan2(
                            abs(0.5 * (kv[1][0][0][1] + kv[1][0][1][1])),
                            abs(0.5 * (kv[1][0][0][0] + kv[1][0][1][0])),
                        )
                    ),
                    4,
                ),
            ),
        )
    ]
    n_orbs_show = int(round(len(sorted_orbs) * 0.62))
    shown_segs = [seg for orb in sorted_orbs[:n_orbs_show] for seg in orb]
    frontier_orb = sorted_orbs[n_orbs_show - 1]
    x0 = np.ascontiguousarray([s[0][0] for s in shown_segs], dtype=np.float64)
    y0 = np.ascontiguousarray([s[0][1] for s in shown_segs], dtype=np.float64)
    x1 = np.ascontiguousarray([s[1][0] for s in shown_segs], dtype=np.float64)
    y1 = np.ascontiguousarray([s[1][1] for s in shown_segs], dtype=np.float64)
    weights = np.ones(len(shown_segs), dtype=np.float32)

    buf = np.zeros((H, W), dtype=np.float32)
    accum_segments(
        buf, x0, y0, x1, y1, weights, xmin=-hx, xmax=hx, ymin=-hy, ymax=hy, reflect_d2=False
    )
    nz = buf[buf > 0]
    p_hi = max(1.0, float(np.percentile(nz, 99.6))) if nz.size > 0 else 1.0
    val = np.clip(np.log1p(buf * (9.0 / p_hi)) / math.log1p(12.0), 0.0, 1.0) ** 1.25
    rgb = np.empty((H, W, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + (val**0.82) * 246.0
    rgb[:, :, 1] = BG_RGB[1] + (val**1.08) * 194.0
    rgb[:, :, 2] = BG_RGB[2] + (val**1.85) * 92.0
    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    ov = ExplorerCanvas(W, H, ss=2, transparent=True)
    _draw_l2_backdrop(
        ov, data, 0.0, 0.0, hx, line_alpha=44, circ_alpha=40, pt_alpha=0, line_w=1.3, circ_w=1.3
    )
    # Single active individual segment + delicate non-collared D2 siblings
    for si, (pa, pb) in enumerate(frontier_orb):
        if si > 0:
            ov.draw_segment(pa, pb, 0.0, 0.0, hx, color=EXPLORER_GOLD, alpha=135, width_px=1.5)
    pa_act, pb_act = frontier_orb[0]
    ov.draw_highlight_segment(
        pa_act, pb_act, 0.0, 0.0, hx, color=EXPLORER_GOLD, width_px=4.8, marker_radius_px=6.8
    )
    ov.draw_segment(pa_act, pb_act, 0.0, 0.0, hx, color=EXPLORER_GOLD, alpha=245, width_px=2.2)

    for pid, (px, py) in pts_xy.items():
        if pid in ("A", "B"):
            continue
        ov.draw_point(px, py, 0.0, 0.0, hx, radius_px=2.8, ring_px=1.3, alpha=255)
    for sid in ("A", "B"):
        ov.draw_point(*pts_xy[sid], 0.0, 0.0, hx, radius_px=4.2, ring_px=1.9, is_seed=True)

    im = Image.alpha_composite(base.convert("RGBA"), ov.finish()).convert("RGB")
    draw_tv_overlay(
        im,
        title="20,503 Pairs to Traverse",
        kicker="LEVEL 2 → LEVEL 3",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points=n,
        lines=10,
        circles=16,
        extras=[("PAIRS", f"{len(shown_segs):,}", EXPLORER_GOLD)],
    )
    return im


def _kf03_l0_l1_vesica(data: dict[str, object]) -> Image.Image:
    l1_pts: dict[str, tuple[float, float]] = data["l1_pts"]  # type: ignore[assignment]
    hx = 2.3
    cv = ExplorerCanvas(W, H, ss=2)
    a_pt, b_pt = l1_pts["A"], l1_pts["B"]
    # Layer 2: Explorer defining-radius highlight under active sweeping circle ( B A )
    cv.draw_highlight_segment(
        b_pt, a_pt, 0.0, 0.0, hx, color=EXPLORER_CIRCLE, width_px=8.4, marker_radius_px=11.8
    )
    # Layer 3: Construction elements
    cv.draw_ray_line(
        a_pt, b_pt, 1.0, 0.0, 0.0, hx, color=EXPLORER_LINE, width_px=3.0, tip_glow=False
    )
    cv.draw_ccw_circle(
        a_pt, b_pt, 1.0, 0.0, 0.0, hx, color=EXPLORER_CIRCLE, width_px=3.2, tip_glow=False
    )
    cv.draw_ccw_circle(
        b_pt, a_pt, 0.82, 0.0, 0.0, hx, color=EXPLORER_CIRCLE, width_px=3.4, tip_glow=True
    )

    c_obs = [(a_pt, 1.0), (b_pt, 1.0)]
    l_obs = [(a_pt, b_pt)]
    for pid in ("C", "D", "E", "F"):
        px, py = l1_pts[pid]
        cv.draw_point(px, py, 0.0, 0.0, hx, radius_px=5.2, ring_px=2.6)
    for sid in ("A", "B"):
        px, py = l1_pts[sid]
        cv.draw_point(px, py, 0.0, 0.0, hx, radius_px=5.8, ring_px=2.8, is_seed=True)

    offsets = {
        "A": (-24, 24),
        "B": (24, 24),
        "C": (-26, -24),
        "D": (26, -24),
        "E": (0, 32),
        "F": (0, -32),
    }
    for pid, (px, py) in l1_pts.items():
        cv.draw_label(
            px,
            py,
            pid,
            0.0,
            0.0,
            hx,
            offset_px=offsets.get(pid),
            circle_obstacles=c_obs,
            line_obstacles=l_obs,
            size_px=26,
            color=EXPLORER_SEED if pid in ("A", "B") else EXPLORER_WHITE,
        )
    im = cv.finish()
    draw_tv_overlay(
        im,
        title="The Vesica Piscis",
        kicker="LEVEL 0 → LEVEL 1",
        title_alpha=1.0,
    )
    draw_left_tally(im, points=6, lines=1, circles=2, extras=[("PAIRS", "1", EXPLORER_GOLD)])
    return im


def _kf04_l2_203_points(data: dict[str, object]) -> Image.Image:
    hx = 5.2
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_backdrop(
        cv, data, 0.0, 0.0, hx, line_alpha=220, circ_alpha=210, pt_alpha=255, pt_r=3.6
    )
    im = cv.finish()
    draw_tv_overlay(
        im,
        title="All Point Pairs",
        kicker="LEVEL 1 → LEVEL 2",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points=203,
        lines=10,
        circles=16,
        extras=[("PAIRS", "15", EXPLORER_GOLD)],
    )
    return im


def _kf05_l2_dedup_collinear(data: dict[str, object]) -> Image.Image:
    hx = 4.2
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_backdrop(
        cv,
        data,
        0.0,
        0.0,
        hx,
        line_alpha=46,
        circ_alpha=42,
        pt_alpha=80,
        line_w=1.4,
        circ_w=1.4,
        pt_r=2.4,
        ring_px=1.0,
        skip_lines={"[ A B ]"},
    )
    # Layer 2: Explorer defining-segment highlight on [ A B ] + back-rings on C, D
    cv.draw_highlight_segment(
        pts_xy["A"], pts_xy["B"], 0.0, 0.0, hx, width_px=8.4, marker_radius_px=11.8
    )
    cv.draw_highlight_point(*pts_xy["C"], 0.0, 0.0, hx, color=EXPLORER_GOLD, outer_radius_px=11.8)
    cv.draw_highlight_point(*pts_xy["D"], 0.0, 0.0, hx, color=EXPLORER_GOLD, outer_radius_px=11.8)
    # Layer 3: Collapsed baseline [ A B ]
    cv.draw_ray_line(
        pts_xy["A"],
        pts_xy["B"],
        1.0,
        0.0,
        0.0,
        hx,
        color=EXPLORER_LINE,
        width_px=2.8,
        tip_glow=False,
    )
    # Layer 4: Canonical white constructed points C, D & green seeds A, B + Layer 5 labels
    for pid, lbl_col, r_p, off in (
        ("C", EXPLORER_GOLD, 5.8, (0, -34)),
        ("A", EXPLORER_SEED, 5.8, (0, 34)),
        ("B", EXPLORER_SEED, 5.8, (0, -34)),
        ("D", EXPLORER_GOLD, 5.8, (0, 34)),
    ):
        px, py = pts_xy[pid]
        cv.draw_point(
            px,
            py,
            0.0,
            0.0,
            hx,
            radius_px=r_p,
            ring_px=2.6,
            is_seed=pid in ("A", "B"),
        )
        cv.draw_label(px, py, pid, 0.0, 0.0, hx, offset_px=off, size_px=26, color=lbl_col)

    im = cv.finish()
    draw_tv_overlay(
        im,
        title="Exact Deduplication",
        kicker="LEVEL 2",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points=203,
        lines=10,
        circles=16,
        extras=[("PAIRS ON [ A B ]", "6 → 1", EXPLORER_GOLD)],
    )
    return im


def _kf06_l2_inspect_points_ce(data: dict[str, object]) -> Image.Image:
    cx, cy, hx = -0.75, 0.0, 4.5
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]
    pts_latex: dict[str, tuple[str, str]] = data["pts_latex"]  # type: ignore[assignment]
    lines: dict[str, dict[str, object]] = data["lines"]  # type: ignore[assignment]
    circs: dict[str, dict[str, object]] = data["circles"]  # type: ignore[assignment]

    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_backdrop(
        cv,
        data,
        cx,
        cy,
        hx,
        line_alpha=36,
        circ_alpha=34,
        pt_alpha=54,
        line_w=1.3,
        circ_w=1.3,
        pt_r=2.2,
        ring_px=0.9,
        skip_lines={"[ A B ]"},
        skip_circs={"( A B )", "( B A )"},
    )
    # Softly show the 3 Level-1 Vesica curves that birth C and E from seeds A, B
    ab = lines["[ A B ]"]
    cv.draw_ray_line(
        ab["p1"],  # type: ignore[arg-type]
        ab["p2"],  # type: ignore[arg-type]
        1.0,
        cx,
        cy,
        hx,
        color=EXPLORER_LINE,
        alpha=110,
        width_px=1.9,
        tip_glow=False,
    )
    for cid in ("( A B )", "( B A )"):
        ci = circs[cid]
        cv.draw_circle_static(
            ci["center"],  # type: ignore[arg-type]
            float(ci["r"]),  # type: ignore[arg-type]
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=105,
            width_px=1.9,
        )

    # Layer 2: Explorer back-rings on defining points C and E
    cv.draw_highlight_point(*pts_xy["C"], cx, cy, hx, color=EXPLORER_SELECT, outer_radius_px=10.8)
    cv.draw_highlight_point(*pts_xy["E"], cx, cy, hx, color=EXPLORER_SELECT, outer_radius_px=10.8)

    # Layer 4: Green seeds A, B and canonical white constructed points C, E
    for sid in ("A", "B"):
        cv.draw_point(*pts_xy[sid], cx, cy, hx, radius_px=4.4, ring_px=2.0, is_seed=True)
    for pid in ("C", "E"):
        cv.draw_point(*pts_xy[pid], cx, cy, hx, radius_px=5.2, ring_px=2.4, alpha=255)

    # Layer 5: Haloed labels
    for sid in ("A", "B"):
        cv.draw_label(
            *pts_xy[sid], sid, cx, cy, hx, offset_px=(0, -22), size_px=20, color=EXPLORER_SEED
        )
    cv.draw_label(
        *pts_xy["C"], "C", cx, cy, hx, offset_px=(-24, -26), size_px=26, color=EXPLORER_SELECT
    )
    cv.draw_label(
        *pts_xy["E"], "E", cx, cy, hx, offset_px=(24, 18), size_px=26, color=EXPLORER_SELECT
    )

    im = cv.finish()
    cx_tex, cy_tex = pts_latex["C"]
    ex_tex, ey_tex = pts_latex["E"]
    draw_left_element_panel(
        im,
        [
            {
                "label": "C",
                "accent": EXPLORER_SELECT,
                "math_imgs": [
                    render_mathjax_rgba(
                        rf"x = {cx_tex}", ex_px=13.0, color=EXPLORER_WHITE, halo_px=2
                    ),
                    render_mathjax_rgba(
                        rf"y = {cy_tex}", ex_px=13.0, color=EXPLORER_WHITE, halo_px=2
                    ),
                ],
            },
            {
                "label": "E",
                "accent": EXPLORER_SELECT,
                "math_imgs": [
                    render_mathjax_rgba(
                        rf"x = {ex_tex}", ex_px=13.0, color=EXPLORER_WHITE, halo_px=2
                    ),
                    render_mathjax_rgba(
                        rf"y = {ey_tex}", ex_px=13.0, color=EXPLORER_WHITE, halo_px=2
                    ),
                ],
            },
        ],
    )
    return im


def _kf07_l2_inspect_line(data: dict[str, object]) -> Image.Image:
    cx, cy, hx = -0.75, 0.0, 4.5
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]
    li = data["lines"]["[ C E ]"]  # type: ignore[index]
    on_pts: list[str] = li["pts"]  # type: ignore[assignment]
    p1_id, p2_id = li["def_ids"]  # type: ignore[misc]
    latex_abc: list[str] = li["latex_abc"]  # type: ignore[assignment]

    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_backdrop(
        cv,
        data,
        cx,
        cy,
        hx,
        line_alpha=40,
        circ_alpha=36,
        pt_alpha=58,
        line_w=1.3,
        circ_w=1.3,
        pt_r=2.2,
        ring_px=0.9,
        skip_lines={"[ C E ]"},
    )
    # Layer 2: Explorer defining-segment highlight strictly between C and E
    cv.draw_highlight_segment(
        pts_xy[p1_id], pts_xy[p2_id], cx, cy, hx, width_px=8.4, marker_radius_px=10.5
    )
    # Layer 3: Infinite cyan line [ C E ]
    cv.draw_ray_line(
        li["p1"], li["p2"], 1.0, cx, cy, hx, color=EXPLORER_LINE, width_px=2.6, tip_glow=False
    )
    # Layer 4: Collinear constructed white points
    for pid in on_pts:
        px, py = pts_xy[pid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=5.0, ring_px=2.3, alpha=255)
    # Layer 5: Selected defining-point labels in --geom-select (#00ffff)
    cv.draw_label(
        *pts_xy[p1_id], p1_id, cx, cy, hx, offset_px=(-24, -28), size_px=26, color=EXPLORER_SELECT
    )
    cv.draw_label(
        *pts_xy[p2_id], p2_id, cx, cy, hx, offset_px=(24, -26), size_px=26, color=EXPLORER_SELECT
    )

    im = cv.finish()
    abc_imgs = [
        render_mathjax_rgba(rf"{sym} = {tex}", ex_px=13.0, color=EXPLORER_WHITE, halo_px=2)
        for sym, tex in zip(("a", "b", "c"), latex_abc, strict=True)
    ]
    draw_left_element_panel(
        im,
        [
            {
                "label": "[ C E ]",
                "accent": EXPLORER_LINE,
                "math_imgs": abc_imgs,
                "facts": [("POINTS", str(len(on_pts)), EXPLORER_WHITE)],
            }
        ],
    )
    return im


def _kf08_l2_inspect_circle(data: dict[str, object]) -> Image.Image:
    cx, cy, hx = -0.75, 0.0, 4.5
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]
    ci = data["circles"]["( E C )"]  # type: ignore[index]
    on_pts: list[str] = ci["pts"]  # type: ignore[assignment]
    r_val = float(ci["r"])  # type: ignore[arg-type]
    latex_hkr: list[str] = ci["latex_hkr"]  # type: ignore[assignment]
    e_xy = pts_xy["E"]
    c_xy = pts_xy["C"]

    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_backdrop(
        cv,
        data,
        cx,
        cy,
        hx,
        line_alpha=38,
        circ_alpha=36,
        pt_alpha=56,
        line_w=1.3,
        circ_w=1.3,
        pt_r=2.2,
        ring_px=0.9,
        skip_circs={"( E C )"},
    )
    # Layer 2: Explorer defining-radius highlight from center E to rim point C (magenta)
    cv.draw_highlight_segment(
        e_xy, c_xy, cx, cy, hx, color=EXPLORER_CIRCLE, width_px=8.4, marker_radius_px=10.5
    )
    # Layer 3: Magenta circle ( E C )
    cv.draw_circle_static(e_xy, r_val, cx, cy, hx, color=EXPLORER_CIRCLE, width_px=3.0)

    # Layer 4: Canonical white rim points and center E
    for pid in on_pts:
        px, py = pts_xy[pid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=5.0, ring_px=2.3, alpha=255)
    cv.draw_point(*e_xy, cx, cy, hx, radius_px=5.0, ring_px=2.3, alpha=255)
    # Layer 5: Selected defining-point labels in magenta matching the circle
    cv.draw_label(*e_xy, "E", cx, cy, hx, offset_px=(24, 18), size_px=26, color=EXPLORER_CIRCLE)
    cv.draw_label(*c_xy, "C", cx, cy, hx, offset_px=(-26, -24), size_px=26, color=EXPLORER_CIRCLE)

    im = cv.finish()
    hkr_imgs = [
        render_mathjax_rgba(
            rf"{sym} = {tex}",
            ex_px=13.0,
            color=EXPLORER_CIRCLE if sym == "r" else EXPLORER_WHITE,
            halo_px=2,
        )
        for sym, tex in zip(("h", "k", "r"), latex_hkr, strict=True)
    ]
    draw_left_element_panel(
        im,
        [
            {
                "label": "( E C )",
                "accent": EXPLORER_CIRCLE,
                "math_imgs": hkr_imgs,
                "facts": [("POINTS", str(len(on_pts)), EXPLORER_WHITE)],
            }
        ],
    )
    return im


def _kf09_l2_poke_complex_points(data: dict[str, object]) -> Image.Image:
    cx, cy, hx = -0.75, -0.55, 3.10
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]
    pts_latex: dict[str, tuple[str, str]] = data["pts_latex"]  # type: ignore[assignment]
    pts_parents: dict[str, list[str]] = data["pts_parents"]  # type: ignore[assignment]
    lines: dict[str, dict[str, object]] = data["lines"]  # type: ignore[assignment]
    circs: dict[str, dict[str, object]] = data["circles"]  # type: ignore[assignment]

    l4_pars = pts_parents["L4"]
    d5_pars = pts_parents["D5"]
    all_hl = set(l4_pars) | set(d5_pars)

    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_backdrop(
        cv,
        data,
        cx,
        cy,
        hx,
        line_alpha=34,
        circ_alpha=30,
        pt_alpha=46,
        line_w=1.2,
        circ_w=1.2,
        pt_r=2.0,
        ring_px=0.8,
        skip_lines={p for p in all_hl if p in lines},
        skip_circs={p for p in all_hl if p in circs},
    )

    # Illuminate exact parent curves of L4 ([ C E ], ( A D )) and D5 (( F A ), ( C E ))
    for lid in (" [ C E ] ".strip(),):
        if lid in lines:
            li = lines[lid]
            cv.draw_ray_line(
                li["p1"],  # type: ignore[arg-type]
                li["p2"],  # type: ignore[arg-type]
                1.0,
                cx,
                cy,
                hx,
                color=EXPLORER_LINE,
                width_px=2.8,
                tip_glow=False,
            )
    for cid in ("( A D )", "( F A )", "( C E )"):
        if cid in circs:
            ci = circs[cid]
            cv.draw_circle_static(
                ci["center"],  # type: ignore[arg-type]
                float(ci["r"]),  # type: ignore[arg-type]
                cx,
                cy,
                hx,
                color=EXPLORER_CIRCLE,
                width_px=2.8,
            )

    # Layer 2: Back-ring highlights behind canonical white points L4 and D5
    cv.draw_highlight_point(*pts_xy["L4"], cx, cy, hx, color=EXPLORER_TEAL, outer_radius_px=11.4)
    cv.draw_highlight_point(*pts_xy["D5"], cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=11.4)

    # Layer 4: Green seeds A, B and canonical white points L4, D5
    for sid in ("A", "B"):
        cv.draw_point(*pts_xy[sid], cx, cy, hx, radius_px=4.8, ring_px=2.2, is_seed=True)
        cv.draw_label(
            *pts_xy[sid], sid, cx, cy, hx, offset_px=(0, -24), size_px=21, color=EXPLORER_SEED
        )

    cv.draw_point(*pts_xy["L4"], cx, cy, hx, radius_px=5.4, ring_px=2.5)
    cv.draw_point(*pts_xy["D5"], cx, cy, hx, radius_px=5.4, ring_px=2.5)
    cv.draw_label(
        *pts_xy["D5"], "D5", cx, cy, hx, offset_px=(26, -22), size_px=24, color=EXPLORER_GOLD
    )
    cv.draw_label(
        *pts_xy["L4"], "L4", cx, cy, hx, offset_px=(28, 18), size_px=24, color=EXPLORER_TEAL
    )

    im = cv.finish()

    lx, ly = pts_latex["L4"]
    dx, dy = pts_latex["D5"]
    draw_left_element_panel(
        im,
        [
            {
                "label": "L4",
                "accent": EXPLORER_TEAL,
                "sub": "[ C E ] ∩ ( A D )",
                "math_imgs": [
                    render_mathjax_rgba(rf"x = {lx}", ex_px=11.5, color=EXPLORER_WHITE, halo_px=2),
                    render_mathjax_rgba(rf"y = {ly}", ex_px=11.5, color=EXPLORER_WHITE, halo_px=2),
                ],
            },
            {
                "label": "D5",
                "accent": EXPLORER_GOLD,
                "sub": "( F A ) ∩ ( C E )",
                "math_imgs": [
                    render_mathjax_rgba(rf"x = {dx}", ex_px=11.5, color=EXPLORER_WHITE, halo_px=2),
                    render_mathjax_rgba(rf"y = {dy}", ex_px=11.5, color=EXPLORER_WHITE, halo_px=2),
                ],
            },
        ],
    )
    return im


def _kf10_l3_nested_radicals(data: dict[str, object]) -> Image.Image:
    m2 = data["m2"]
    by_id = {m2[el].ID: el for el in m2}  # type: ignore[attr-defined]
    ln_l3 = spg.Line(by_id["C"], by_id["L4"])
    ci_l3 = spg.Circle(by_id["A"], by_id["A"].distance(by_id["D5"]))
    p3 = intersect_2d(ln_l3, ci_l3)[0]

    # Verify exact algebraic equality with the compact factored nested-radical form
    rad_inner = sp.sqrt(45 + 15 * sp.sqrt(5) - 6 * sp.sqrt(33) - 2 * sp.sqrt(165))
    ex_x = -sp.Rational(3, 4) - (sp.sqrt(10) - sp.sqrt(2)) * rad_inner / 16
    ex_y = -sp.sqrt(3) / 4 + (sp.sqrt(30) - sp.sqrt(6)) * rad_inner / 48
    if sp.simplify(ex_x - p3.x) != 0 or sp.simplify(ex_y - p3.y) != 0:
        raise ValueError("Nested radical form failed exact SymPy identity check for P3")

    p3_x, p3_y = float(p3.x.evalf()), float(p3.y.evalf())
    r_val = float(by_id["A"].distance(by_id["D5"]).evalf())
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]

    cx, cy, hx = -1.85, -0.52, 3.10
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_backdrop(
        cv,
        data,
        cx,
        cy,
        hx,
        line_alpha=24,
        circ_alpha=22,
        pt_alpha=34,
        line_w=1.1,
        circ_w=1.1,
        pt_r=1.8,
        ring_px=0.7,
    )

    # Layer 2: Explorer defining highlights for L3 line [ C L4 ], L3 circle ( A D5 ), and P3
    cv.draw_highlight_segment(
        pts_xy["C"],
        pts_xy["L4"],
        cx,
        cy,
        hx,
        color=EXPLORER_SELECT,
        width_px=8.4,
        marker_radius_px=10.5,
    )
    cv.draw_highlight_segment(
        pts_xy["A"],
        pts_xy["D5"],
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        width_px=8.4,
        marker_radius_px=10.5,
    )
    cv.draw_highlight_point(p3_x, p3_y, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=12.0)

    # Layer 3: Real Level-3 line [ C L4 ] and Level-3 circle ( A D5 )
    cv.draw_ray_line(
        pts_xy["C"],
        pts_xy["L4"],
        1.0,
        cx,
        cy,
        hx,
        color=EXPLORER_LINE,
        width_px=2.8,
        tip_glow=False,
    )
    cv.draw_circle_static(pts_xy["A"], r_val, cx, cy, hx, color=EXPLORER_CIRCLE, width_px=3.0)

    # Layer 4: Green seed A, canonical white points C, L4, D5, and nested-radical crossing P3
    cv.draw_point(*pts_xy["A"], cx, cy, hx, radius_px=5.2, ring_px=2.4, is_seed=True)
    for pid in ("C", "L4", "D5"):
        cv.draw_point(*pts_xy[pid], cx, cy, hx, radius_px=5.2, ring_px=2.4, alpha=255)
    cv.draw_point(p3_x, p3_y, cx, cy, hx, radius_px=5.6, ring_px=2.6, alpha=255)

    # Layer 5: Consistent upright sans-serif Explorer labels
    cv.draw_label(
        *pts_xy["A"], "A", cx, cy, hx, offset_px=(0, -24), size_px=22, color=EXPLORER_SEED
    )
    cv.draw_label(
        *pts_xy["C"], "C", cx, cy, hx, offset_px=(-22, -24), size_px=24, color=EXPLORER_SELECT
    )
    cv.draw_label(
        *pts_xy["L4"], "L4", cx, cy, hx, offset_px=(-28, 22), size_px=24, color=EXPLORER_SELECT
    )
    cv.draw_label(
        *pts_xy["D5"], "D5", cx, cy, hx, offset_px=(26, 18), size_px=24, color=EXPLORER_CIRCLE
    )
    cv.draw_label(
        p3_x, p3_y, "P3", cx, cy, hx, offset_px=(-20, 26), size_px=25, color=EXPLORER_GOLD
    )

    im = cv.finish()

    tx_p3 = (
        r"x = -\frac{3}{4} - "
        r"\frac{(\sqrt{10} - \sqrt{2})\,\sqrt{45 + 15\sqrt{5} - 6\sqrt{33} - 2\sqrt{165}}}{16}"
    )
    ty_p3 = (
        r"y = -\frac{\sqrt{3}}{4} + "
        r"\frac{(\sqrt{30} - \sqrt{6})\,\sqrt{45 + 15\sqrt{5} - 6\sqrt{33} - 2\sqrt{165}}}{48}"
    )
    draw_left_element_panel(
        im,
        [
            {
                "label": "P3",
                "accent": EXPLORER_GOLD,
                "sub": "[ C L4 ] ∩ ( A D5 )  ·  LEVEL 3",
                "math_imgs": [
                    render_mathjax_rgba(tx_p3, ex_px=9.8, color=EXPLORER_WHITE, halo_px=2),
                    render_mathjax_rgba(ty_p3, ex_px=9.8, color=EXPLORER_WHITE, halo_px=2),
                ],
                "facts": [("LEVEL 3 CROSSINGS", "~1.72B", EXPLORER_GOLD)],
            }
        ],
    )
    return im


def _group_d2_line_orbits(lsigs: np.ndarray) -> list[list[int]]:
    """Partition normalized L3 lines into exact Klein D2 reflection orbits."""
    orbits: dict[tuple[float, float, float], list[int]] = {}
    for i in range(len(lsigs)):
        a, b, c = float(lsigs[i, 0]), float(lsigs[i, 1]), float(lsigs[i, 2])
        nrm = math.hypot(a, b)
        key = (round(abs(a) / nrm, 5), round(abs(b) / nrm, 5), round(abs(c) / nrm, 5))
        orbits.setdefault(key, []).append(i)
    return [idxs for _, idxs in sorted(orbits.items(), key=lambda kv: (kv[0][2], kv[0][0]))]


def _group_d2_circle_orbits(csigs: np.ndarray) -> list[list[int]]:
    """Partition L3 circles into exact Klein D2 reflection orbits."""
    orbits: dict[tuple[float, float, float], list[int]] = {}
    for i in range(len(csigs)):
        cx, cy, r = float(csigs[i, 0]), float(csigs[i, 1]), float(csigs[i, 2])
        key = (round(abs(cx), 5), round(abs(cy), 5), round(r, 5))
        orbits.setdefault(key, []).append(i)
    return [
        idxs
        for _, idxs in sorted(
            orbits.items(),
            key=lambda kv: (math.hypot(kv[0][0], kv[0][1]) + kv[0][2], kv[0][2]),
        )
    ]


def _draw_line_eq_ray(
    cv: ExplorerCanvas,
    a: float,
    b: float,
    c: float,
    hx: float,
    *,
    progress: float = 1.0,
    color: tuple[int, int, int] = EXPLORER_LINE,
    alpha: int = 105,
    width_px: float = 1.25,
    tip_glow: bool = False,
) -> None:
    if abs(b) >= abs(a):
        p1 = (-hx * 1.1, -(a * (-hx * 1.1) + c) / b)
        p2 = (hx * 1.1, -(a * (hx * 1.1) + c) / b)
    else:
        p1 = (-(b * (-hx * 0.7) + c) / a, -hx * 0.7)
        p2 = (-(b * (hx * 0.7) + c) / a, hx * 0.7)
    cv.draw_ray_line(
        p1,
        p2,
        progress,
        0.0,
        0.0,
        hx,
        color=color,
        alpha=alpha,
        width_px=width_px,
        tip_glow=tip_glow,
    )


def _kf11_l3_symmetric_big_bang(
    data: dict[str, object],
    lsigs: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    hx = 7.6
    l_orbs = _group_d2_line_orbits(lsigs)
    c_orbs = _group_d2_circle_orbits(csigs)

    c_beyond = [
        idxs
        for idxs in c_orbs
        if 4.55
        <= math.hypot(float(csigs[idxs[0], 0]), float(csigs[idxs[0], 1])) + float(csigs[idxs[0], 2])
        <= 8.2
    ]
    l_settled_orbs = l_orbs[:: max(1, len(l_orbs) // 35)][:35]
    c_settled_orbs = c_beyond[:: max(1, len(c_beyond) // 35)][:35]
    l_settled = [idx for idxs in l_settled_orbs for idx in idxs]
    c_settled = [idx for idxs in c_settled_orbs for idx in idxs]

    # Pick one true 4-member D2 line quartet and one 4-member D2 circle quartet sweeping in unison
    l_active = next(
        idxs for idxs in l_orbs if len(idxs) == 4 and 0.9 <= abs(float(lsigs[idxs[0], 2])) <= 2.4
    )
    c_active = next(
        idxs
        for idxs in c_beyond
        if len(idxs) == 4
        and abs(float(csigs[idxs[0], 0])) >= 0.8
        and abs(float(csigs[idxs[0], 1])) >= 0.8
        and 1.6 <= float(csigs[idxs[0], 2]) <= 3.0
    )

    cv = ExplorerCanvas(W, H, ss=2)
    for idx in l_settled:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        _draw_line_eq_ray(cv, a, b, c, hx, alpha=105, width_px=1.25)

    for idx in c_settled:
        cv.draw_circle_static(
            (float(csigs[idx, 0]), float(csigs[idx, 1])),
            float(csigs[idx, 2]),
            0.0,
            0.0,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=102,
            width_px=1.25,
        )

    _draw_l2_backdrop(
        cv,
        data,
        0.0,
        0.0,
        hx,
        line_alpha=240,
        circ_alpha=235,
        pt_alpha=255,
        line_w=2.3,
        circ_w=2.3,
        pt_r=3.2,
        ring_px=1.5,
    )

    # Active 4-member Klein D2 symmetric wave sweeping mid-stroke across all four quadrants
    for idx in l_active:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        _draw_line_eq_ray(cv, a, b, c, hx, progress=0.88, alpha=238, width_px=2.2, tip_glow=True)

    for idx in c_active:
        cx_i, cy_i, r_i = float(csigs[idx, 0]), float(csigs[idx, 1]), float(csigs[idx, 2])
        cv.draw_ccw_circle(
            (cx_i, cy_i),
            (cx_i + r_i, cy_i),
            0.84,
            0.0,
            0.0,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=238,
            width_px=2.4,
            tip_glow=True,
        )

    l2_lines: dict[str, dict[str, object]] = data["lines"]  # type: ignore[assignment]
    l2_circs: dict[str, dict[str, object]] = data["circles"]  # type: ignore[assignment]
    l2_l_arr = np.asarray(
        [norm_line(li["p1"], li["p2"]) for li in l2_lines.values()],  # type: ignore[arg-type]
        dtype=np.float64,
    )
    l2_c_arr = np.asarray(
        [(*ci["center"], float(ci["r"])) for ci in l2_circs.values()],  # type: ignore[arg-type,misc]
        dtype=np.float64,
    )
    wave_l_idx = list(dict.fromkeys([*l_settled, *l_active]))
    wave_c_idx = list(dict.fromkeys([*c_settled, *c_active]))
    wave_l = np.vstack([l2_l_arr, lsigs[wave_l_idx]])
    wave_c = np.vstack([l2_c_arr, csigs[wave_c_idx]])
    wave_pts = _exact_box_intersections(wave_l, wave_c, -15.0, 15.0, -15.0, 15.0)
    im = cv.finish()
    draw_tv_overlay(
        im,
        title="Symmetric Big Bang",
        kicker="203 POINTS → LEVEL 3",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points=len(wave_pts),
        lines=len(wave_l),
        circles=len(wave_c),
        extras=[("PAIRS", "20,503", EXPLORER_GOLD)],
    )
    return im


def _kf12_l3_bounds_reach(
    fc: FabricContext,
    oort: dict[str, np.ndarray],
) -> Image.Image:
    im = render_oort_cloud_frame(
        fc,
        oort,
        56_000_000.0,
        W,
        H,
        show_stars=True,
        show_rings=True,
        show_frontier=True,
        frontier_progress=1.0,
    )
    draw_tv_overlay(
        im,
        title="Bounds & Total Reach",
        kicker="50,281 UNIQUE CURVES",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points="~1.72B",
        lines=len(fc.lsigs),
        circles=len(fc.csigs),
        y_top_720=126,
        extras=[
            ("CIRCLE REACH", "13.5", EXPLORER_CIRCLE),
            ("TOTAL REACH", "30.36M", EXPLORER_LINE),
            ("FRONTIER POINTS", "4", EXPLORER_GOLD),
        ],
    )
    return im


def _build_contact_sheet(
    items: list[tuple[str, Image.Image]],
    out_path: Path,
) -> None:
    cols = 2
    rows = math.ceil(len(items) / cols)
    tw, th = 960, 540
    hdr_h = 38
    pad = 16
    cw = cols * tw + (cols + 1) * pad
    ch = rows * (th + hdr_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (cw, ch), BG_RGB)
    d = ImageDraw.Draw(sheet)
    fnt = _load_font(20, bold=True)
    for idx, (label, img) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + hdr_h + pad)
        d.text((x0 + 6, y0 + 7), label, fill=EXPLORER_GOLD, font=fnt)
        tile = img.resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x0, y0 + hdr_h))
        d.rectangle([x0, y0 + hdr_h, x0 + tw, y0 + hdr_h + th], outline=(40, 56, 82), width=2)
    sheet.save(out_path)


def main() -> None:
    """Render all 22 Episode 1 storyboard keyframes and the 2x11 contact sheet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fc = get_fabric_context()
    lsigs = fc.lsigs
    csigs = fc.csigs
    data = _extract_l2_data()
    open_bundle = load_opening_discovery_bundle(fc)
    oort_cloud = ensure_oort_cloud_cache(fc)

    # KF 09: pure #05070c collapse to lone green seeds A, B (zero title/tally)
    kf09_ec = ExplorerCanvas(W, H, ss=2, transparent=False)
    kf09_ec.draw_point(-0.5, 0.0, 0.0, 0.0, 2.3, radius_px=6.2, ring_px=2.8, is_seed=True)
    kf09_ec.draw_point(0.5, 0.0, 0.0, 0.0, 2.3, radius_px=6.2, ring_px=2.8, is_seed=True)
    kf09_ec.draw_label(
        -0.5, 0.0, "A", 0.0, 0.0, 2.3, offset_px=(-20, 26), size_px=26, color=EXPLORER_SEED
    )
    kf09_ec.draw_label(
        0.5, 0.0, "B", 0.0, 0.0, 2.3, offset_px=(20, 26), size_px=26, color=EXPLORER_SEED
    )
    kf09_im = kf09_ec.finish().convert("RGB")

    frames: list[tuple[str, str, Image.Image]] = [
        (
            "kf_01_micro_vesica_archipelago.png",
            "KF 01 · 0:00–0:07 · Zero-Text Binary Micro-Vesica Archipelago",
            render_open_kf01_archipelago(fc, 0.198, 1.052, 0.118, W, H),
        ),
        (
            "kf_02_caustic_caverns_valley.png",
            "KF 02 · 0:07–0:14 · Zero-Text Caustic Caverns Valley",
            render_open_kf02_caverns(fc, 0.485, 0.155, 0.285, W, H),
        ),
        (
            "kf_03_bilateral_vesica_crown.png",
            "KF 03 · 0:14–0:20 · Zero-Text Bilateral Vesica Crown",
            render_open_kf03_crown(fc, 0.0, 1.045, 0.345, W, H),
        ),
        (
            "kf_04_kissing_soddy_hexagram_b.png",
            "KF 04 · 0:20–0:27 · Zero-Text Double Descartes & Soddy C404",
            render_open_kf04_soddy_b(fc, open_bundle, 0.50, 0.0, 0.78, W, H),
        ),
        (
            "kf_05_kissing_8_descartes_crown.png",
            "KF 05 · 0:27–0:33 · Zero-Text Crown of 8 Descartes Quads",
            render_open_kf05_crown_8(fc, open_bundle, 0.0, 0.0, 2.32, W, H),
        ),
        (
            "kf_06_hidden_polygons_15_10_24.png",
            "KF 06 · 0:33–0:40 · Zero-Text Polygons (15/10/24-gons)",
            render_open_kf06_polygons(fc, open_bundle, -0.25, -0.433, 4.30, W, H),
        ),
        (
            "kf_07_hidden_96_pentagons_4_decagons.png",
            "KF 07 · 0:40–0:46 · Zero-Text 96 Pentagons & 4 Decagons",
            render_open_kf07_pentagons(fc, open_bundle, 0.0, 0.0, 10.95, W, H),
        ),
        (
            "kf_08_full_galaxy_widescreen.png",
            "KF 08 · 0:46–0:52 · Zero-Text Full Widescreen Galaxy",
            render_open_kf08_galaxy(fc, 0.0, 0.0, 7.80, W, H),
        ),
        (
            "kf_09_collapse_two_seeds_ab.png",
            "KF 09 · 0:52–0:56 · Collapse to Lone Seeds A & B (L0)",
            kf09_im,
        ),
        (
            "kf_10_l1_one_pair.png",
            "KF 10 · L0 → L1 — 1 Pair to Traverse",
            _kf08_l1_one_pair(data),
        ),
        (
            "kf_11_l0_l1_vesica.png",
            "KF 11 · L0 → L1 — The Vesica Piscis",
            _kf03_l0_l1_vesica(data),
        ),
        (
            "kf_12_l2_fifteen_pairs.png",
            "KF 12 · L1 → L2 — 15 Pairs to Traverse",
            _kf10_l2_fifteen_pairs(data),
        ),
        (
            "kf_13_l2_203_points.png",
            "KF 13 · L1 → L2 — Cascade (203 pts)",
            _kf04_l2_203_points(data),
        ),
        (
            "kf_14_l2_dedup_collinear.png",
            "KF 14 · Symbolic Deduplication",
            _kf05_l2_dedup_collinear(data),
        ),
        (
            "kf_15_l2_inspect_points_ce.png",
            "KF 15 · Inspect Points C & E",
            _kf06_l2_inspect_points_ce(data),
        ),
        (
            "kf_16_l2_inspect_line.png",
            "KF 16 · Inspect Line [ C E ]",
            _kf07_l2_inspect_line(data),
        ),
        (
            "kf_17_l2_inspect_circle.png",
            "KF 17 · Inspect Circle ( E C )",
            _kf08_l2_inspect_circle(data),
        ),
        (
            "kf_18_l2_poke_complex_points.png",
            "KF 18 · Complex L2 Values (L4 & D5)",
            _kf09_l2_poke_complex_points(data),
        ),
        (
            "kf_19_l3_nested_radicals.png",
            "KF 19 · Level-3 Nested Radicals (P3)",
            _kf10_l3_nested_radicals(data),
        ),
        (
            "kf_20_l3_20503_pairs.png",
            "KF 20 · L2 → L3 — 20,503 Pairs to Traverse",
            _kf18_l3_20503_pairs(data),
        ),
        (
            "kf_21_l3_symmetric_big_bang.png",
            "KF 21 · Symmetric D2 Big Bang",
            _kf11_l3_symmetric_big_bang(data, lsigs, csigs),
        ),
        (
            "kf_22_l3_bounds_reach.png",
            "KF 22 · Bounds & Total Reach (Oort Cloud · 30.36M)",
            _kf12_l3_bounds_reach(fc, oort_cloud),
        ),
    ]

    for old in OUT_DIR.glob("kf_*.png"):
        old.unlink()

    for fname, _, im in frames:
        p = OUT_DIR / fname
        im.save(p)
        print(f"Wrote {p.name}")

    contact = OUT_DIR / "storyboard_contact.png"
    _build_contact_sheet([(lbl, im) for _, lbl, im in frames], contact)
    print(f"Wrote {contact}")


if __name__ == "__main__":
    main()
