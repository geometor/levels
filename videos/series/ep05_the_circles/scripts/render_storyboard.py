"""Render Episode 5's 14 real 1280x720 storyboard keyframes + contact sheet.

Single-process Gate A renderer using strictly exact real geometry from
``build_level(1..2)``, ``runs/l3_structures_sigs.npz``,
``runs/l3_structures.json``,
``runs/runpod_l3_waves/l3_tangency_networks_summary.json``,
and ``common/fabric_render.py``. Zero Matplotlib, zero synthetic cartoons,
zero Gaussian point blur, zero static PNG zooming.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import sympy as sp
from PIL import Image, ImageDraw

_EP_DIR = Path(__file__).resolve().parents[1]
_SERIES_ROOT = _EP_DIR.parent
_COMMON_DIR = _SERIES_ROOT / "common"
_REPO_ROOT = _SERIES_ROOT.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_COMMON_DIR, _SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mathjax_render as _mj  # noqa: E402
from explorer_render import (  # noqa: E402
    BG_RGB,
    EXPLORER_CIRCLE,
    EXPLORER_CORAL,
    EXPLORER_GOLD,
    EXPLORER_LINE,
    EXPLORER_SEED,
    EXPLORER_TEAL,
    EXPLORER_WHITE,
    GRAY_CIRC,
    GRAY_LINE,
    PT_R_720,
    PT_RING_720,
    SEED_R_720,
    SEED_RING_720,
    VESICA_GHOST,
    ExplorerCanvas,
    composite_explorer_over_rgb,
    draw_left_element_panel,
    draw_left_tally,
    draw_tv_overlay,
)
from fabric_render import (  # noqa: E402
    FabricContext,
    draw_exact_circle_arcs_ss,
    get_fabric_context,
    render_microscope_frame,
    render_strata_frame,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from series_common import save_contact_sheet_from_frames  # noqa: E402

from geometor.levels import build_level  # noqa: E402

W, H = 1280, 720
OUT_DIR = _EP_DIR / "storyboard"
_mj._CACHE_DIR = OUT_DIR / ".mathjax_cache"

SQRT3 = math.sqrt(3.0)
VIOLET_DAG = (155, 118, 255)
TANGENCY_JSON = (
    _REPO_ROOT / "runs" / "runpod_l3_waves" / "l3_tangency_networks_summary.json"
)
STRUCT_JSON = _REPO_ROOT / "runs" / "l3_structures.json"

L2LinesMap = dict[str, tuple[tuple[float, float], tuple[float, float]]]
L2CircsMap = dict[str, tuple[float, float, float]]


def _draw_dashed_circle(
    cv: ExplorerCanvas,
    center: tuple[float, float],
    r_world: float,
    cx: float,
    cy: float,
    half_x: float,
    *,
    color: tuple[int, int, int] = EXPLORER_CORAL,
    alpha: int = 210,
    width_px: float = 1.8,
    n_dashes: int = 26,
    duty: float = 0.56,
) -> None:
    """Draw a crisp dashed circle outline on a 2x-supersampled ExplorerCanvas."""
    pc = cv.to_px(center[0], center[1], cx, cy, half_x)
    rad = cv._px_radius(r_world, half_x)
    if rad < 1.2:
        return
    wd = max(1, round(width_px * cv.scale))
    step = (2.0 * math.pi) / n_dashes
    for i in range(n_dashes):
        t0 = i * step
        t1 = t0 + step * duty
        n_seg = max(3, math.ceil(rad * (t1 - t0) / 8.0))
        pts = [
            (
                pc[0] + rad * math.cos(t0 + (t1 - t0) * k / n_seg),
                pc[1] + rad * math.sin(t0 + (t1 - t0) * k / n_seg),
            )
            for k in range(n_seg + 1)
        ]
        cv.d.line(pts, fill=(*color, alpha), width=wd, joint="curve")


def _draw_dashed_polygon(
    cv: ExplorerCanvas,
    pts_w: list[tuple[float, float]],
    cx: float,
    cy: float,
    half_x: float,
    *,
    color: tuple[int, int, int] = VIOLET_DAG,
    alpha: int = 200,
    width_px: float = 1.6,
    dash_px: float = 7.0,
    gap_px: float = 5.0,
) -> None:
    """Draw a crisp dashed polygon outline in screen pixels."""
    wd = max(1, round(width_px * cv.scale))
    d_len = dash_px * cv.scale
    g_len = gap_px * cv.scale
    n = len(pts_w)
    for i in range(n):
        a = cv.to_px(pts_w[i][0], pts_w[i][1], cx, cy, half_x)
        b = cv.to_px(pts_w[(i + 1) % n][0], pts_w[(i + 1) % n][1], cx, cy, half_x)
        dx, dy = b[0] - a[0], b[1] - a[1]
        tot = math.hypot(dx, dy)
        if tot < 1e-3:
            continue
        ux, uy = dx / tot, dy / tot
        pos = 0.0
        while pos < tot:
            end = min(tot, pos + d_len)
            cv.d.line(
                [
                    (a[0] + ux * pos, a[1] + uy * pos),
                    (a[0] + ux * end, a[1] + uy * end),
                ],
                fill=(*color, alpha),
                width=wd,
            )
            pos = end + g_len


def _draw_hollow_ring_marker(
    cv: ExplorerCanvas,
    x: float,
    y: float,
    cx: float,
    cy: float,
    half_x: float,
    *,
    r_px: float = 5.2,
    color: tuple[int, int, int] = EXPLORER_CORAL,
    alpha: int = 245,
) -> None:
    """Draw a crisp hollow circle ring marker with dark halo for absent centers."""
    sx, sy = cv.to_px(x, y, cx, cy, half_x)
    rr = r_px * cv.scale
    wd_bg = max(2, round(4.0 * cv.scale))
    wd_fg = max(1, round(2.0 * cv.scale))
    cv.d.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], outline=(*BG_RGB, alpha), width=wd_bg)
    cv.d.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], outline=(*color, alpha), width=wd_fg)


def _draw_diamond_marker(
    cv: ExplorerCanvas,
    x: float,
    y: float,
    cx: float,
    cy: float,
    half_x: float,
    *,
    r_px: float = 6.5,
    color: tuple[int, int, int] = EXPLORER_CORAL,
    alpha: int = 245,
) -> None:
    """Draw a crisp hollow diamond marker with a dark halo for isolated corners."""
    sx, sy = cv.to_px(x, y, cx, cy, half_x)
    rr = r_px * cv.scale
    pts = [(sx, sy - rr), (sx + rr, sy), (sx, sy + rr), (sx - rr, sy)]
    wd_bg = max(2, round(4.0 * cv.scale))
    wd_fg = max(1, round(2.0 * cv.scale))
    cv.d.line([*pts, pts[0]], fill=(*BG_RGB, alpha), width=wd_bg, joint="curve")
    cv.d.line([*pts, pts[0]], fill=(*color, alpha), width=wd_fg, joint="curve")


def _to_eisen_mn(x: float, y: float) -> tuple[int, int] | None:
    nf = y / (SQRT3 * 0.5)
    n = round(nf)
    if abs(nf - n) > 1e-7:
        return None
    mf = x + 0.5 - 0.5 * n
    m = round(mf)
    if abs(mf - m) > 1e-7:
        return None
    return (m, n)


def _to_dual_mn(x: float, y: float, oy: float = SQRT3 * 0.5) -> tuple[int, int] | None:
    m_f = x / 1.5
    m = round(m_f)
    if abs(m_f - m) > 1e-7:
        return None
    n_f = (y - oy - m * SQRT3 * 0.5) / SQRT3
    n = round(n_f)
    if abs(n_f - n) > 1e-7:
        return None
    return (m, n)


def _hex_dist(m1: int, n1: int, m2: int, n2: int) -> int:
    dm, dn = m1 - m2, n1 - n2
    return max(abs(dm), abs(dn), abs(dm + dn))


def _load_model_context() -> dict[str, object]:
    m1 = build_level(1)
    m2 = build_level(2)
    l2_xy: dict[str, tuple[float, float]] = {}
    l2_by_id: dict[str, object] = {}
    l2_lines_xy: L2LinesMap = {}
    l2_circs_xy: L2CircsMap = {}
    for el in (*m2.points, *m2.lines, *m2.circles):
        eid = m2[el].ID
        l2_by_id[eid] = el
        if isinstance(el, sp.Point2D):
            l2_xy[eid] = (float(el.x.evalf()), float(el.y.evalf()))
    for ln in m2.lines:
        l2_lines_xy[m2[ln].ID] = (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        )
    for c in m2.circles:
        l2_circs_xy[m2[c].ID] = (
            float(c.center.x.evalf()),
            float(c.center.y.evalf()),
            float(c.radius.evalf()),
        )
    l1_pts = {m1[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m1.points}
    l1_lines = [
        (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        )
        for ln in m1.lines
    ]
    l1_circs = [
        (float(c.center.x.evalf()), float(c.center.y.evalf()), float(c.radius.evalf()))
        for c in m1.circles
    ]
    return {
        "m1": m1,
        "m2": m2,
        "l1_pts": l1_pts,
        "l1_lines": l1_lines,
        "l1_circs": l1_circs,
        "l2_xy": l2_xy,
        "l2_by_id": l2_by_id,
        "l2_lines_xy": l2_lines_xy,
        "l2_circs_xy": l2_circs_xy,
    }


def _match_l2_id(mctx: dict[str, object], x: float, y: float) -> str | None:
    l2_xy: dict[str, tuple[float, float]] = mctx["l2_xy"]  # type: ignore[assignment]
    best_id: str | None = None
    best_d = 1e-7
    for pid, (px, py) in l2_xy.items():
        d = math.hypot(x - px, y - py)
        if d < best_d:
            best_d = d
            best_id = pid
    return best_id


def _trace_l2_ancestors(
    mctx: dict[str, object], seed_ids: set[str]
) -> tuple[set[str], set[str], set[str]]:
    m2 = mctx["m2"]
    l2_by_id: dict[str, object] = mctx["l2_by_id"]  # type: ignore[assignment]
    l2_xy: dict[str, tuple[float, float]] = mctx["l2_xy"]  # type: ignore[assignment]
    l2_lines: dict[str, object] = mctx["l2_lines_xy"]  # type: ignore[assignment]
    l2_circs: dict[str, object] = mctx["l2_circs_xy"]  # type: ignore[assignment]

    pts_out: set[str] = set()
    lines_out: set[str] = set()
    circs_out: set[str] = set()
    visited: set[str] = set()
    stack = list(seed_ids)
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


def _dim_image(im: Image.Image, factor: float) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32) * factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _draw_l1_vesica_ghost(
    cv: ExplorerCanvas,
    cx: float,
    cy: float,
    half_x: float,
    *,
    alpha: int = 125,
    width_px: float = 1.5,
) -> None:
    for gx in (-0.5, 0.5):
        cv.draw_circle_static(
            (gx, 0.0),
            1.0,
            cx,
            cy,
            half_x,
            color=VESICA_GHOST,
            alpha=alpha,
            width_px=width_px,
        )


def _draw_circle_backdrop(
    fc: FabricContext,
    cx: float,
    cy: float,
    half_x: float,
    *,
    dim: float = 0.34,
) -> Image.Image:
    all_c = np.ones(len(fc.ccx), dtype=bool)
    base = render_strata_frame(
        cx,
        cy,
        half_x,
        W,
        H,
        ctx=fc,
        circle_mask_a=all_c,
        single_hue="magenta",
        gamma_a=1.82,
        floor_pct=18.0,
        show_seeds=False,
    )
    return _dim_image(base, dim)


# ---------------------------------------------------------------------------
# KF 01: 100% Zero-Text 6,100x Soddy Kiss X4 Microscope
# ---------------------------------------------------------------------------
def _kf01_hook_x4_6100x(fc: FabricContext) -> tuple[Image.Image, dict[str, object]]:
    x4 = SQRT3 - 1.5
    return render_microscope_frame(
        x4,
        0.0,
        0.0022,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 122),
        circle_rgba=(232, 121, 249, 130),
        line_w_720=1.25,
        circle_w_720=1.35,
        hi_circles=[
            (12, (*EXPLORER_TEAL, 240), 2.1),
            (404, (*EXPLORER_GOLD, 248), 2.1),
        ],
        show_points=True,
        compute_incidences=True,
        dot_radii_720=(1.65, 2.55, 3.45),
        beacons=[(x4, 0.0, "", EXPLORER_GOLD, (0.0, 0.0))],
        beacon_r_720=3.5,
        axis_guides=(True, False),
    )


# ---------------------------------------------------------------------------
# KF 02: L1 Orientation — 2/7 Vesica Piscis
# ---------------------------------------------------------------------------
def _kf02_l1_vesica(mctx: dict[str, object]) -> Image.Image:
    l1_pts: dict[str, tuple[float, float]] = mctx["l1_pts"]  # type: ignore[assignment]
    l1_lines: list[tuple[tuple[float, float], tuple[float, float]]] = mctx["l1_lines"]  # type: ignore[assignment]
    l1_circs: list[tuple[float, float, float]] = mctx["l1_circs"]  # type: ignore[assignment]
    cx, cy, hx = -0.80, 0.0, 3.20
    cv = ExplorerCanvas(W, H, ss=2)

    # Subtle dashed target slots for the 5 missing Seed-of-Life circles around A = (-0.5, 0)
    for k in range(1, 6):
        tx = -0.5 + math.cos(k * math.pi / 3.0)
        ty = math.sin(k * math.pi / 3.0)
        _draw_dashed_circle(
            cv,
            (tx, ty),
            1.0,
            cx,
            cy,
            hx,
            color=GRAY_CIRC,
            alpha=170,
            width_px=1.5,
            n_dashes=24,
        )

    for p1, p2 in l1_lines:
        cv.draw_ray_line(
            p1,
            p2,
            1.0,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=215,
            width_px=1.8,
            tip_glow=False,
        )
    for ccx, ccy, cr in l1_circs:
        cv.draw_circle_static(
            (ccx, ccy),
            cr,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=245,
            width_px=2.3,
        )

    for pid in ("C", "D", "E", "F"):
        px, py = l1_pts[pid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    for sid in ("A", "B"):
        px, py = l1_pts[sid]
        cv.draw_point(
            px,
            py,
            cx,
            cy,
            hx,
            radius_px=SEED_R_720,
            ring_px=SEED_RING_720,
            is_seed=True,
        )

    offs = {
        "A": (-16, 20),
        "B": (16, 20),
        "C": (-18, -18),
        "D": (18, -18),
        "E": (0, 26),
        "F": (0, -26),
    }
    for pid, (px, py) in l1_pts.items():
        cv.draw_label(
            px,
            py,
            pid,
            cx,
            cy,
            hx,
            offset_px=offs[pid],
            size_px=19,
            color=EXPLORER_SEED if pid in ("A", "B") else EXPLORER_WHITE,
        )

    im = cv.finish()
    draw_tv_overlay(
        im,
        title="The Vesica Seed",
        kicker="LEVEL 1  ·  ORIENTATION",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points=len(l1_pts),
        lines=len(l1_lines),
        circles=len(l1_circs),
        extras=[("SEED OF LIFE", "2 / 7", EXPLORER_GOLD)],
    )
    return im


# ---------------------------------------------------------------------------
# KF 03: L2 Orientation — 5/7 Incomplete Seed of Life, 18 Tangencies, 0 Kisses
# ---------------------------------------------------------------------------
def _kf03_l2_seed_5_7(mctx: dict[str, object]) -> Image.Image:
    l2_xy: dict[str, tuple[float, float]] = mctx["l2_xy"]  # type: ignore[assignment]
    l2_lines: L2LinesMap = mctx["l2_lines_xy"]  # type: ignore[assignment]
    l2_circs: L2CircsMap = mctx["l2_circs_xy"]  # type: ignore[assignment]
    cx, cy, hx = -1.25, 0.0, 5.15
    cv = ExplorerCanvas(W, H, ss=2)

    for p1, p2 in l2_lines.values():
        cv.draw_ray_line(
            p1,
            p2,
            1.0,
            cx,
            cy,
            hx,
            color=GRAY_LINE,
            alpha=140,
            width_px=1.0,
            tip_glow=False,
        )
    for ccx, ccy, cr in l2_circs.values():
        if abs(cr - 1.0) >= 1e-8:
            cv.draw_circle_static(
                (ccx, ccy),
                cr,
                cx,
                cy,
                hx,
                color=GRAY_CIRC,
                alpha=130,
                width_px=1.15,
            )

    for ccx, ccy, cr in l2_circs.values():
        if abs(cr - 1.0) < 1e-8:
            cv.draw_circle_static(
                (ccx, ccy),
                cr,
                cx,
                cy,
                hx,
                color=EXPLORER_CIRCLE,
                alpha=238,
                width_px=2.1,
            )

    missing_slots = [
        ("I", (-1.0, SQRT3 * 0.5)),
        ("H", (-1.0, -SQRT3 * 0.5)),
        ("R", (1.0, SQRT3 * 0.5)),
        ("P", (1.0, -SQRT3 * 0.5)),
    ]
    for _, pt in missing_slots:
        _draw_dashed_circle(
            cv,
            pt,
            1.0,
            cx,
            cy,
            hx,
            color=EXPLORER_CORAL,
            alpha=225,
            width_px=1.9,
            n_dashes=26,
        )

    for pid, (px, py) in l2_xy.items():
        if pid in ("A", "B"):
            continue
        cv.draw_point(px, py, cx, cy, hx, radius_px=1.9, ring_px=0.9, alpha=205)
    for sid in ("A", "B"):
        px, py = l2_xy[sid]
        cv.draw_point(
            px,
            py,
            cx,
            cy,
            hx,
            radius_px=SEED_R_720,
            ring_px=SEED_RING_720,
            is_seed=True,
        )

    cv.draw_label(
        *l2_xy["A"],
        "A",
        cx,
        cy,
        hx,
        offset_px=(-16, 22),
        size_px=19,
        color=EXPLORER_SEED,
    )
    cv.draw_label(
        *l2_xy["B"],
        "B",
        cx,
        cy,
        hx,
        offset_px=(16, 22),
        size_px=19,
        color=EXPLORER_SEED,
    )
    slot_offs = {"I": (-20, -20), "H": (-20, 20), "R": (20, -20), "P": (20, 20)}
    for _, pt in missing_slots:
        cv.draw_highlight_point(
            pt[0],
            pt[1],
            cx,
            cy,
            hx,
            color=EXPLORER_CORAL,
            outer_radius_px=6.2,
        )
    for pid, pt in missing_slots:
        cv.draw_point(
            pt[0],
            pt[1],
            cx,
            cy,
            hx,
            radius_px=PT_R_720,
            ring_px=PT_RING_720,
        )
        cv.draw_label(
            pt[0],
            pt[1],
            pid,
            cx,
            cy,
            hx,
            offset_px=slot_offs[pid],
            size_px=19,
            color=EXPLORER_CORAL,
        )

    im = cv.finish()
    draw_tv_overlay(
        im,
        title="Five of Seven Petals",
        kicker="LEVEL 2  ·  INCOMPLETE SEED",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points=len(l2_xy),
        lines=len(l2_lines),
        circles=len(l2_circs),
        extras=[
            ("TANGENCIES", "18", EXPLORER_GOLD),
            ("3- / 4-KISSES", "0", EXPLORER_CORAL),
        ],
    )
    return im


# ---------------------------------------------------------------------------
# KF 04: L3 Exact Flower of Life Reach (30/167 r=1, 7/7 Double Seed, 17/19)
# ---------------------------------------------------------------------------
def _kf04_l3_flower_17_19(fc: FabricContext) -> Image.Image:
    cx, cy, hx = -1.85, 0.0, 6.25
    r1_idx = np.where(np.abs(fc.ccr - 1.0) < 1e-8)[0]
    double_seed_mn = {
        (m, n)
        for cm, cn in ((0, 0), (1, 0))
        for m in range(cm - 1, cm + 2)
        for n in range(cn - 1, cn + 2)
        if _hex_dist(m, n, cm, cn) <= 1
    }

    cv = ExplorerCanvas(W, H, ss=2)
    lattice_ids: list[tuple[int, tuple[int, int]]] = []
    for cid in r1_idx:
        ccx, ccy = float(fc.ccx[cid]), float(fc.ccy[cid])
        mn = _to_eisen_mn(ccx, ccy)
        if mn is None:
            cv.draw_circle_static(
                (ccx, ccy),
                1.0,
                cx,
                cy,
                hx,
                color=GRAY_CIRC,
                alpha=68,
                width_px=0.9,
            )
        else:
            lattice_ids.append((int(cid), mn))

    for cid, mn in lattice_ids:
        if mn not in double_seed_mn:
            cv.draw_circle_static(
                (float(fc.ccx[cid]), float(fc.ccy[cid])),
                1.0,
                cx,
                cy,
                hx,
                color=EXPLORER_CIRCLE,
                alpha=195,
                width_px=1.6,
            )
    for cid, mn in lattice_ids:
        if mn in double_seed_mn:
            cv.draw_circle_static(
                (float(fc.ccx[cid]), float(fc.ccy[cid])),
                1.0,
                cx,
                cy,
                hx,
                color=EXPLORER_GOLD,
                alpha=238,
                width_px=2.05,
            )

    for cid, mn in lattice_ids:
        if mn in ((0, 0), (1, 0)):
            continue
        cv.draw_point(
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            cx,
            cy,
            hx,
            radius_px=2.1,
            ring_px=1.0,
            alpha=235,
        )
    cv.draw_point(
        -0.5,
        0.0,
        cx,
        cy,
        hx,
        radius_px=SEED_R_720,
        ring_px=SEED_RING_720,
        is_seed=True,
    )
    cv.draw_point(
        0.5,
        0.0,
        cx,
        cy,
        hx,
        radius_px=SEED_R_720,
        ring_px=SEED_RING_720,
        is_seed=True,
    )
    cv.draw_label(
        -0.5, 0.0, "A", cx, cy, hx, offset_px=(-15, 20), size_px=18, color=EXPLORER_SEED
    )
    cv.draw_label(
        0.5, 0.0, "B", cx, cy, hx, offset_px=(15, 20), size_px=18, color=EXPLORER_SEED
    )

    im = cv.finish()
    eq_mn = render_mathjax_rgba(
        r"P_{m,n} = \left(-\tfrac{1}{2}+m+\tfrac{n}{2},\,\tfrac{n\sqrt{3}}{2}\right)",
        ex_px=13.0,
        color=EXPLORER_WHITE,
        halo_px=2,
    )
    draw_tv_overlay(
        im,
        title="Flower of Life Reach",
        kicker="LEVEL 3  ·  UNIT LATTICE",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("UNIT CIRCLES", f"{len(lattice_ids)} / {len(r1_idx)}", EXPLORER_CIRCLE),
            ("DOUBLE SEED", f"{len(double_seed_mn)} / 10", EXPLORER_GOLD),
            ("FLOWER REACH", "17 / 19", EXPLORER_TEAL),
        ],
        extras=[("SHELL 3 · SHELL 4", "25/37 · 29/61", EXPLORER_WHITE)],
        math_extra=("HEX LATTICE", eq_mn),
    )
    return im


# ---------------------------------------------------------------------------
# KF 05: The Two Missing Outer Petals & Four Isolated L2 Corners
# ---------------------------------------------------------------------------
def _kf05_l3_missing_petals(
    fc: FabricContext, mctx: dict[str, object]
) -> Image.Image:
    l2_xy: dict[str, tuple[float, float]] = mctx["l2_xy"]  # type: ignore[assignment]
    # Shift slightly up in world y & zoom out so M8/K6 clear top and L7/V4 clear bottom 18%
    cx, cy, hx = -1.45, -0.45, 6.20
    r1_idx = np.where(np.abs(fc.ccr - 1.0) < 1e-8)[0]
    double_seed_mn = {
        (m, n)
        for cm, cn in ((0, 0), (1, 0))
        for m in range(cm - 1, cm + 2)
        for n in range(cn - 1, cn + 2)
        if _hex_dist(m, n, cm, cn) <= 1
    }

    cv = ExplorerCanvas(W, H, ss=2)
    lattice_ids: list[tuple[int, tuple[int, int]]] = []
    for cid in r1_idx:
        ccx, ccy = float(fc.ccx[cid]), float(fc.ccy[cid])
        mn = _to_eisen_mn(ccx, ccy)
        if mn is not None:
            lattice_ids.append((int(cid), mn))

    for cid, mn in lattice_ids:
        is_ds = mn in double_seed_mn
        cv.draw_circle_static(
            (float(fc.ccx[cid]), float(fc.ccy[cid])),
            1.0,
            cx,
            cy,
            hx,
            color=EXPLORER_GOLD if is_ds else EXPLORER_LINE,
            alpha=155 if is_ds else 100,
            width_px=1.65 if is_ds else 1.25,
        )

    missing_petals = [
        (-2.0, SQRT3 * 0.5),
        (-2.0, -SQRT3 * 0.5),
        (2.0, SQRT3 * 0.5),
        (2.0, -SQRT3 * 0.5),
    ]
    for mx, my in missing_petals:
        _draw_dashed_circle(
            cv,
            (mx, my),
            1.0,
            cx,
            cy,
            hx,
            color=EXPLORER_CORAL,
            alpha=240,
            width_px=2.15,
            n_dashes=26,
        )
        _draw_hollow_ring_marker(
            cv,
            mx,
            my,
            cx,
            cy,
            hx,
            r_px=5.2,
            color=EXPLORER_CORAL,
        )

    corner_offs = {
        "M8": (-26, -12),
        "L7": (-26, -14),
        "K6": (26, -12),
        "V4": (26, -14),
    }
    for pid, off in corner_offs.items():
        px, py = l2_xy[pid]
        _draw_diamond_marker(cv, px, py, cx, cy, hx, r_px=7.2, color=EXPLORER_CORAL)
        cv.draw_point(px, py, cx, cy, hx, radius_px=2.2, ring_px=1.0)
        cv.draw_label(
            px, py, pid, cx, cy, hx, offset_px=off, size_px=17, color=EXPLORER_CORAL
        )

    cv.draw_point(
        -0.5,
        0.0,
        cx,
        cy,
        hx,
        radius_px=SEED_R_720,
        ring_px=SEED_RING_720,
        is_seed=True,
    )
    cv.draw_point(
        0.5,
        0.0,
        cx,
        cy,
        hx,
        radius_px=SEED_R_720,
        ring_px=SEED_RING_720,
        is_seed=True,
    )
    cv.draw_label(
        -0.5, 0.0, "A", cx, cy, hx, offset_px=(-15, 20), size_px=17, color=EXPLORER_SEED
    )
    cv.draw_label(
        0.5, 0.0, "B", cx, cy, hx, offset_px=(15, 20), size_px=17, color=EXPLORER_SEED
    )

    im = cv.finish()
    eq_gap = render_mathjax_rgba(
        r"(\pm 2,\,\pm\tfrac{\sqrt{3}}{2})",
        ex_px=13.5,
        color=EXPLORER_CORAL,
        halo_px=2,
    )
    draw_tv_overlay(
        im,
        title="Two Missing Petals",
        kicker="EXACT GAP  ·  LEVEL-2 BOUNDARY",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("MISSING / SEED", "2", EXPLORER_CORAL),
            ("ISOLATED L2", "4", EXPLORER_CORAL),
            ("L2 LATTICE", "34 − 4 = 30", EXPLORER_GOLD),
        ],
        math_extra=("ABSENT CENTERS", eq_gap),
    )
    return im


# ---------------------------------------------------------------------------
# KF 06: 30-deg Rotated r = sqrt(3) Dual Flower (16/19, 20 of 157)
# ---------------------------------------------------------------------------
def _kf06_l3_dual_flower(fc: FabricContext) -> Image.Image:
    cx, cy, hx = -2.20, 0.0, 8.45
    r3_idx = np.where(np.abs(fc.ccr - SQRT3) < 1e-8)[0]
    dual_seed_f = {
        (m, n) for m in range(-1, 2) for n in range(-1, 2) if _hex_dist(m, n, 0, 0) <= 1
    }
    dual_seed_e = {
        (m, n)
        for m in range(-1, 2)
        for n in range(-2, 1)
        if _hex_dist(m, n, 0, -1) <= 1
    }

    cv = ExplorerCanvas(W, H, ss=2)
    dual_ids: list[tuple[int, tuple[int, int]]] = []
    for cid in r3_idx:
        ccx, ccy = float(fc.ccx[cid]), float(fc.ccy[cid])
        mn = _to_dual_mn(ccx, ccy, SQRT3 * 0.5)
        if mn is None:
            cv.draw_circle_static(
                (ccx, ccy),
                SQRT3,
                cx,
                cy,
                hx,
                color=GRAY_CIRC,
                alpha=60,
                width_px=0.85,
            )
        else:
            dual_ids.append((int(cid), mn))

    for cid, mn in dual_ids:
        if mn not in dual_seed_f and mn not in dual_seed_e:
            cv.draw_circle_static(
                (float(fc.ccx[cid]), float(fc.ccy[cid])),
                SQRT3,
                cx,
                cy,
                hx,
                color=EXPLORER_TEAL,
                alpha=165,
                width_px=1.45,
            )
    for cid, mn in dual_ids:
        if mn in dual_seed_f or mn in dual_seed_e:
            cv.draw_circle_static(
                (float(fc.ccx[cid]), float(fc.ccy[cid])),
                SQRT3,
                cx,
                cy,
                hx,
                color=EXPLORER_GOLD,
                alpha=215,
                width_px=1.8,
            )

    dual_missing = [
        (-1.5, 2.0 * SQRT3),
        (0.0, 2.5 * SQRT3),
        (1.5, 2.0 * SQRT3),
        (-1.5, -2.0 * SQRT3),
        (0.0, -2.5 * SQRT3),
        (1.5, -2.0 * SQRT3),
    ]
    for mx, my in dual_missing:
        _draw_dashed_circle(
            cv,
            (mx, my),
            SQRT3,
            cx,
            cy,
            hx,
            color=EXPLORER_CORAL,
            alpha=175,
            width_px=1.5,
            n_dashes=28,
        )

    for cid, _ in dual_ids:
        cv.draw_point(
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            cx,
            cy,
            hx,
            radius_px=2.0,
            ring_px=0.9,
            alpha=210,
        )
    for py_pk in (SQRT3 * 0.5, -SQRT3 * 0.5):
        cv.draw_highlight_point(
            0.0,
            py_pk,
            cx,
            cy,
            hx,
            color=EXPLORER_GOLD,
            outer_radius_px=6.4,
        )
    cv.draw_point(
        0.0,
        SQRT3 * 0.5,
        cx,
        cy,
        hx,
        radius_px=PT_R_720,
        ring_px=PT_RING_720,
    )
    cv.draw_point(
        0.0,
        -SQRT3 * 0.5,
        cx,
        cy,
        hx,
        radius_px=PT_R_720,
        ring_px=PT_RING_720,
    )
    cv.draw_label(
        0.0,
        SQRT3 * 0.5,
        "F",
        cx,
        cy,
        hx,
        offset_px=(14, -14),
        size_px=17,
        color=EXPLORER_GOLD,
    )
    cv.draw_label(
        0.0,
        -SQRT3 * 0.5,
        "E",
        cx,
        cy,
        hx,
        offset_px=(14, 16),
        size_px=17,
        color=EXPLORER_GOLD,
    )
    cv.draw_point(
        -0.5,
        0.0,
        cx,
        cy,
        hx,
        radius_px=SEED_R_720,
        ring_px=SEED_RING_720,
        is_seed=True,
    )
    cv.draw_point(
        0.5,
        0.0,
        cx,
        cy,
        hx,
        radius_px=SEED_R_720,
        ring_px=SEED_RING_720,
        is_seed=True,
    )

    im = cv.finish()
    eq_r3 = render_mathjax_rgba(
        r"r = \sqrt{3}", ex_px=16.0, color=EXPLORER_TEAL, halo_px=2
    )
    draw_tv_overlay(
        im,
        title="The Dual Flower",
        kicker="30° ROTATED  ·  VESICA PEAKS E, F",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("DUAL LATTICE", f"{len(dual_ids)} / {len(r3_idx)}", EXPLORER_TEAL),
            ("DUAL REACH", "16 / 19", EXPLORER_GOLD),
            ("MISSING / PEAK", "3", EXPLORER_CORAL),
        ],
        math_extra=("DUAL RADIUS", eq_r3),
    )
    return im


# ---------------------------------------------------------------------------
# KF 07: Universal 202-Circle Rosette Law — 600x Microscope at F
# ---------------------------------------------------------------------------
def _kf07_rosette_f_600x(fc: FabricContext) -> tuple[Image.Image, dict[str, object]]:
    fy = SQRT3 * 0.5
    im, info = render_microscope_frame(
        -0.0058,
        fy,
        0.0225,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 122),
        circle_rgba=(232, 121, 249, 142),
        line_w_720=0.95,
        circle_w_720=1.22,
        show_points=False,
        beacons=[(0.0, fy, "F", EXPLORER_WHITE, (20.0, -26.0))],
        beacon_r_720=3.8,
        beacon_font_720=21.0,
    )
    draw_tv_overlay(
        im,
        title="Universal Rosette Law",
        kicker="600× MICROSCOPE  ·  ALL 203 L2 HUBS",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("CIRCLES / HUB", "202", EXPLORER_CIRCLE),
            ("MIN TO MAX SPREAD", "0", EXPLORER_GOLD),
        ],
        extras=[
            ("LINES: Q8 · F · B", "87 · 109 · 129", EXPLORER_LINE),
            ("LINES: W · L2", "181 · 186", EXPLORER_TEAL),
        ],
    )
    return im, info


# ---------------------------------------------------------------------------
# KF 08: Coaxial Weave — 1,277 x-centered, 1,163 y-centered, 66 gold arches
# ---------------------------------------------------------------------------
def _kf08_coaxial_weave_66(fc: FabricContext) -> Image.Image:
    mx_c = fc.masks["x_centered_c"]
    my_c = fc.masks["y_centered_c"]
    tx_c = fc.masks["axis_tangent_c"]
    tang_ids = np.where(tx_c)[0]
    im = render_strata_frame(
        -0.18,
        SQRT3 * 0.25,
        1.04,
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
        hi_circle_rgba=(*EXPLORER_GOLD, 168),
        hi_circle_w_720=1.0,
        show_seeds=False,
        beacons=[
            (-0.5, 0.0, "A", EXPLORER_SEED, (-20.0, -24.0)),
            (0.5, 0.0, "B", EXPLORER_SEED, (12.0, -24.0)),
            (0.0, SQRT3 * 0.5, "F", EXPLORER_WHITE, (12.0, -24.0)),
        ],
    )
    draw_tv_overlay(
        im,
        title="Coaxial Arch Lattice",
        kicker="ORTHOGONAL AXES  ·  LEVEL 3",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("X-CENTERED", f"{int(mx_c.sum()):,}", EXPLORER_LINE),
            ("Y-CENTERED", f"{int(my_c.sum()):,}", EXPLORER_CIRCLE),
            ("TANGENT ARCHES", f"{len(tang_ids)}", EXPLORER_GOLD),
        ],
        extras=[("X-TAN  ·  Y-TAN", "28  ·  38", EXPLORER_GOLD)],
    )
    return im


# ---------------------------------------------------------------------------
# KF 09: Origin Q8 123x Horn-Angle Wings
# ---------------------------------------------------------------------------
def _kf09_q8_horns_123x(fc: FabricContext) -> Image.Image:
    cx, cy, hx = -0.024, 0.0, 0.115
    hy = hx * H / W
    xmin, xmax, ymin, ymax = cx - hx, cx + hx, cy - hy, cy + hy
    all_l = np.ones(len(fc.la), dtype=bool)
    all_c = np.ones(len(fc.ccx), dtype=bool)
    base = _dim_image(
        render_strata_frame(
            cx,
            cy,
            hx,
            W,
            H,
            ctx=fc,
            line_mask_a=all_l,
            circle_mask_b=all_c,
            rgb_a=(68.0, 198.0, 240.0),
            rgb_b=(228.0, 96.0, 248.0),
            gamma_a=1.78,
            gamma_b=1.80,
            floor_pct=14.0,
            show_seeds=False,
        ),
        0.52,
    )

    tx_orig = np.where(
        (np.abs(np.abs(fc.ccy) - fc.ccr) < 1e-8) & (np.abs(fc.ccx) < 1e-8)
    )[0]
    ty_orig = np.where(
        (np.abs(np.abs(fc.ccx) - fc.ccr) < 1e-8) & (np.abs(fc.ccy) < 1e-8)
    )[0]
    ox_orig = np.where(
        (np.abs(fc.ccy) < 1e-8) & (np.abs(np.abs(fc.ccx) - fc.ccr) < 1e-8)
    )[0]
    oy_orig = np.where(
        (np.abs(fc.ccx) < 1e-8) & (np.abs(np.abs(fc.ccy) - fc.ccr) < 1e-8)
    )[0]

    ss = 2
    sw, sh = W * ss, H * ss
    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")
    for cid in np.concatenate([ox_orig, oy_orig]):
        draw_exact_circle_arcs_ss(
            od,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_CIRCLE, 178),
            2,
        )
    for cid in tx_orig:
        draw_exact_circle_arcs_ss(
            od,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_GOLD, 228),
            3,
        )
    for cid in ty_orig:
        draw_exact_circle_arcs_ss(
            od,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_TEAL, 228),
            3,
        )
    im = composite_explorer_over_rgb(base, ov.resize((W, H), Image.Resampling.LANCZOS))
    lbl_ov = ExplorerCanvas(W, H, ss=2, transparent=True)
    lbl_ov.draw_point(0.0, 0.0, cx, cy, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720)
    lbl_ov.draw_label(
        0.0, 0.0, "Q8", cx, cy, hx, offset_px=(20, -24), size_px=19, color=EXPLORER_WHITE
    )
    im = composite_explorer_over_rgb(im, lbl_ov.finish())

    eq_vac = render_mathjax_rgba(
        r"0 < |d - r| < 3\times 10^{-4}",
        ex_px=12.5,
        color=EXPLORER_CORAL,
        halo_px=2,
    )
    draw_tv_overlay(
        im,
        title="Origin Horn-Angle Wings",
        kicker="Q8 = (0, 0)  ·  123× VIEW",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("X-TAN · Y-CEN", f"{len(tx_orig)} · {len(oy_orig)}", EXPLORER_GOLD),
            ("Y-TAN · X-CEN", f"{len(ty_orig)} · {len(ox_orig)}", EXPLORER_TEAL),
            ("STRAY CIRCLES", "0", EXPLORER_CORAL),
        ],
        math_extra=("CLEARANCE ZONE", eq_vac),
    )
    return im


# ---------------------------------------------------------------------------
# KF 10: Origin Q8 18,000x Inner Diamond (L9104, L9266, L10509, L10658)
# ---------------------------------------------------------------------------
def _kf10_q8_diamond_18000x(fc: FabricContext) -> tuple[Image.Image, dict[str, object]]:
    cx, cy, hx = -0.00018, 0.0, 0.00075
    diamond_ids = [9104, 9266, 10509, 10658]
    hi_lines = [(lid, (*EXPLORER_GOLD, 240), 2.2) for lid in diamond_ids]
    im, info = render_microscope_frame(
        cx,
        cy,
        hx,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 122),
        circle_rgba=(232, 121, 249, 134),
        line_w_720=1.25,
        circle_w_720=1.35,
        hi_lines=hi_lines,
        show_points=True,
        compute_incidences=True,
        dot_radii_720=(1.6, 2.55, 3.45),
        beacons=[(0.0, 0.0, "Q8", EXPLORER_WHITE, (18.0, -24.0))],
        beacon_r_720=3.5,
        beacon_font_720=20.0,
        axis_guides=(True, True),
    )

    lov = ExplorerCanvas(W, H, ss=2, transparent=True)
    x_int, y_int = 0.00013504, 0.00035721
    l_labels = [
        (-x_int * 0.55, -y_int * 0.55, "L9104", (-48, 22)),
        (-x_int * 0.55, y_int * 0.55, "L9266", (-48, -22)),
        (x_int * 0.55, -y_int * 0.55, "L10509", (50, 22)),
        (x_int * 0.55, y_int * 0.55, "L10658", (50, -22)),
    ]
    for lx, ly, txt, off in l_labels:
        lov.draw_label(
            lx, ly, txt, cx, cy, hx, offset_px=off, size_px=17, color=EXPLORER_GOLD
        )
    im = composite_explorer_over_rgb(im, lov.finish())

    eq_cuts = render_mathjax_rgba(
        r"\begin{aligned}x &= \pm 1.3504 \times 10^{-4} \\"
        r" y &= \pm 3.5721 \times 10^{-4}\end{aligned}",
        ex_px=12.5,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    draw_tv_overlay(
        im,
        title="The Origin Diamond",
        kicker="Q8 = (0, 0)  ·  18,000× MICROSCOPE",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("CROSSINGS", f"{int(info['unique_pts']):,}", EXPLORER_WHITE),  # type: ignore[arg-type]
            ("GOLDEN", f"{int(info['golden_pts'])}", EXPLORER_GOLD),  # type: ignore[arg-type]
        ],
        math_extra=("INNERMOST RAYS", eq_cuts),
    )
    return im, info


# ---------------------------------------------------------------------------
# KF 11: 38,049 Exact Kisses & Top Hubs (C5/C6, C2/C9, Max-4 Annulus)
# ---------------------------------------------------------------------------
def _kf11_tangency_hubs(fc: FabricContext) -> Image.Image:
    tsum = json.loads(TANGENCY_JSON.read_text(encoding="utf-8"))
    cx, cy, hx = -0.95, 0.30, 4.75
    base = _draw_circle_backdrop(fc, cx, cy, hx, dim=0.36)

    cv = ExplorerCanvas(W, H, ss=2, transparent=True)
    hub_specs = [
        (5, EXPLORER_GOLD, "C5 · 164", (18, 22)),
        (6, EXPLORER_GOLD, "C6 · 164", (18, -22)),
        (2, EXPLORER_TEAL, "C2 · 160", (-30, 18)),
        (9, EXPLORER_TEAL, "C9 · 160", (30, 18)),
    ]
    for cid, col, _, _ in hub_specs:
        ccx, ccy, ccr = float(fc.ccx[cid]), float(fc.ccy[cid]), float(fc.ccr[cid])
        cv.draw_circle_static(
            (ccx, ccy), ccr, cx, cy, hx, color=col, alpha=238, width_px=2.3
        )
        cv.draw_highlight_point(ccx, ccy, cx, cy, hx, color=col, outer_radius_px=6.2)
    for cid, col, lbl, off in hub_specs:
        ccx, ccy = float(fc.ccx[cid]), float(fc.ccy[cid])
        cv.draw_point(ccx, ccy, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
        cv.draw_label(ccx, ccy, lbl, cx, cy, hx, offset_px=off, size_px=15, color=col)

    ann = tsum["best_annulus"]
    for cid in (ann["outer"], ann["inner"]):
        _draw_dashed_circle(
            cv,
            (float(fc.ccx[cid]), float(fc.ccy[cid])),
            float(fc.ccr[cid]),
            cx,
            cy,
            hx,
            color=EXPLORER_CORAL,
            alpha=210,
            width_px=1.6,
            n_dashes=32,
        )
    for bid in ann["beads"]:
        cv.draw_circle_static(
            (float(fc.ccx[bid]), float(fc.ccy[bid])),
            float(fc.ccr[bid]),
            cx,
            cy,
            hx,
            color=EXPLORER_CORAL,
            alpha=205,
            width_px=1.6,
        )

    cv.draw_point(
        -0.5,
        0.0,
        cx,
        cy,
        hx,
        radius_px=SEED_R_720,
        ring_px=SEED_RING_720,
        is_seed=True,
    )
    cv.draw_point(
        0.5,
        0.0,
        cx,
        cy,
        hx,
        radius_px=SEED_R_720,
        ring_px=SEED_RING_720,
        is_seed=True,
    )

    im = composite_explorer_over_rgb(base, cv.finish())
    draw_tv_overlay(
        im,
        title="The Tangency Web",
        kicker="ALL 32,719 CIRCLES  ·  LEVEL 3",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("EXACT KISSES", f"{tsum['n_total_edges']:,}", EXPLORER_GOLD),
            ("CONNECTED", f"{tsum['n_connected_circles']:,}", EXPLORER_WHITE),
            ("MAX BEADS", f"{tsum['max_annulus_beads']}", EXPLORER_CORAL),
        ],
        extras=[("STEINER RINGS", f"{tsum['n_closed_steiner_rings']}", EXPLORER_CORAL)],
    )
    return im


# ---------------------------------------------------------------------------
# KF 12: All 8 External Descartes K4 Quads + 36 Mixed Apollonian K4 Quads
# ---------------------------------------------------------------------------
def _kf12_descartes_quads(
    fc: FabricContext, mctx: dict[str, object]
) -> Image.Image:
    tsum = json.loads(TANGENCY_JSON.read_text(encoding="utf-8"))
    ext_quads: list[list[int]] = tsum["sample_ext_k4"]
    apoll_quads: list[list[int]] = tsum["sample_apoll_k4"]
    cx, cy, hx = -1.15, 0.0, 5.15
    base = _draw_circle_backdrop(fc, cx, cy, hx, dim=0.26)

    cv = ExplorerCanvas(W, H, ss=2, transparent=True)
    outer_mixed: set[int] = set()
    for q in apoll_quads:
        big = max(q, key=lambda c: float(fc.ccr[c]))
        if float(fc.ccr[big]) < 4.9:
            outer_mixed.add(big)
    for cid in sorted(outer_mixed):
        _draw_dashed_circle(
            cv,
            (float(fc.ccx[cid]), float(fc.ccy[cid])),
            float(fc.ccr[cid]),
            cx,
            cy,
            hx,
            color=VIOLET_DAG,
            alpha=155,
            width_px=1.35,
            n_dashes=36,
        )

    seen_big: set[int] = set()
    soddy_ids: set[int] = set()
    for q in ext_quads:
        for cid in q:
            if float(fc.ccr[cid]) < 0.5:
                soddy_ids.add(cid)
            elif cid not in seen_big:
                seen_big.add(cid)
                cv.draw_circle_static(
                    (float(fc.ccx[cid]), float(fc.ccy[cid])),
                    float(fc.ccr[cid]),
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_LINE,
                    alpha=190,
                    width_px=1.55,
                )

    _draw_l1_vesica_ghost(cv, cx, cy, hx, alpha=165, width_px=1.6)

    lbl_offs = {
        "A": (-22, -20),
        "B": (22, -20),
        "I": (-22, -22),
        "R": (22, -22),
        "H": (-22, 22),
        "P": (22, 22),
    }
    for sid in sorted(soddy_ids):
        sx, sy, sr = float(fc.ccx[sid]), float(fc.ccy[sid]), float(fc.ccr[sid])
        pid = _match_l2_id(mctx, sx, sy) or f"C{sid}"
        col = EXPLORER_GOLD if pid in ("A", "B") else EXPLORER_TEAL
        cv.draw_circle_static(
            (sx, sy), sr, cx, cy, hx, color=col, alpha=245, width_px=2.3
        )
        cv.draw_highlight_point(
            sx,
            sy,
            cx,
            cy,
            hx,
            color=col,
            outer_radius_px=7.2 if pid in ("A", "B") else 6.4,
        )
    for sid in sorted(soddy_ids):
        sx, sy = float(fc.ccx[sid]), float(fc.ccy[sid])
        pid = _match_l2_id(mctx, sx, sy) or f"C{sid}"
        is_seed = pid in ("A", "B")
        col = EXPLORER_GOLD if is_seed else EXPLORER_TEAL
        cv.draw_point(
            sx,
            sy,
            cx,
            cy,
            hx,
            radius_px=SEED_R_720 if is_seed else PT_R_720,
            ring_px=SEED_RING_720 if is_seed else PT_RING_720,
            is_seed=is_seed,
        )
        cv.draw_label(
            sx,
            sy,
            pid,
            cx,
            cy,
            hx,
            offset_px=lbl_offs.get(pid, (18, -18)),
            size_px=17,
            color=col,
        )

    im = composite_explorer_over_rgb(base, cv.finish())
    eq_r = render_mathjax_rgba(
        r"r_{\mathrm{in}} = 2 - \sqrt{3} = \tan 15^\circ",
        ex_px=13.5,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    draw_tv_overlay(
        im,
        title="Descartes–Soddy Quads",
        kicker="FOUR-CIRCLE KISSING CLUSTERS",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("EXTERNAL QUADS", f"{tsum['n_descartes_ext_k4']}", EXPLORER_GOLD),
            ("MIXED QUADS", f"{tsum['n_apollonian_mixed_k4']}", VIOLET_DAG),
        ],
        math_extra=("SODDY CORE", eq_r),
    )
    return im


# ---------------------------------------------------------------------------
# KF 13: Seed B Quad [C12, C404, C816, C821] — 4-Layer Recursive DAG
# ---------------------------------------------------------------------------
def _kf13_seed_b_dag(fc: FabricContext, mctx: dict[str, object]) -> Image.Image:
    circles_s = json.loads(STRUCT_JSON.read_text(encoding="utf-8"))["circles"]
    target_quad = [12, 404, 816, 821]
    l2_seeds: set[str] = set()
    for cid in target_quad:
        pid = _match_l2_id(mctx, float(fc.ccx[cid]), float(fc.ccy[cid]))
        if pid:
            l2_seeds.add(pid)
        c_sym = sp.sympify(circles_s[cid])
        cp = c_sym.center
        cp_id = _match_l2_id(mctx, float(cp.x.evalf()), float(cp.y.evalf()))
        if cp_id:
            l2_seeds.add(cp_id)

    anc_pts, anc_lines, anc_circs = _trace_l2_ancestors(mctx, l2_seeds)
    l2_xy: dict[str, tuple[float, float]] = mctx["l2_xy"]  # type: ignore[assignment]
    l2_lines_xy: L2LinesMap = mctx["l2_lines_xy"]  # type: ignore[assignment]
    l2_circs_xy: L2CircsMap = mctx["l2_circs_xy"]  # type: ignore[assignment]

    cx, cy, hx = -1.18, 0.0, 5.35
    cv = ExplorerCanvas(W, H, ss=2)

    for lid in sorted(anc_lines):
        p1, p2 = l2_lines_xy[lid]
        cv.draw_ray_line(
            p1,
            p2,
            1.0,
            cx,
            cy,
            hx,
            color=VIOLET_DAG,
            alpha=82,
            width_px=1.0,
            tip_glow=False,
        )
    for cid_l2 in sorted(anc_circs):
        if cid_l2 in {"( A B )", "( B A )"}:
            continue
        ccx, ccy, ccr = l2_circs_xy[cid_l2]
        cv.draw_circle_static(
            (ccx, ccy), ccr, cx, cy, hx, color=VIOLET_DAG, alpha=82, width_px=1.0
        )

    _draw_l1_vesica_ghost(cv, cx, cy, hx, alpha=185, width_px=1.7)

    for cid, col, wd in (
        (12, EXPLORER_LINE, 2.2),
        (816, EXPLORER_LINE, 2.2),
        (821, EXPLORER_LINE, 2.2),
        (404, EXPLORER_GOLD, 2.45),
    ):
        cv.draw_circle_static(
            (float(fc.ccx[cid]), float(fc.ccy[cid])),
            float(fc.ccr[cid]),
            cx,
            cy,
            hx,
            color=col,
            alpha=245,
            width_px=wd,
        )

    tri_pts = [(float(fc.ccx[c]), float(fc.ccy[c])) for c in (12, 816, 821)]
    _draw_dashed_polygon(cv, tri_pts, cx, cy, hx, color=VIOLET_DAG, alpha=215, width_px=1.5)

    center_offs = {"C": (-20, -18), "B": (18, 18), "W2": (22, -16), "B3": (24, -16)}
    # Layer 2 back-rings before Layer 4 canonical dark-moated points
    for pid in sorted(anc_pts):
        if pid in l2_seeds or pid in ("A", "B"):
            continue
        px, py = l2_xy[pid]
        cv.draw_highlight_point(
            px, py, cx, cy, hx, color=VIOLET_DAG, alpha=165, outer_radius_px=3.6
        )
    for pid in center_offs:
        if pid in l2_xy:
            is_seed = pid == "B"
            cv.draw_highlight_point(
                *l2_xy[pid],
                cx,
                cy,
                hx,
                color=EXPLORER_GOLD if is_seed else EXPLORER_TEAL,
                outer_radius_px=7.4 if is_seed else 6.4,
            )

    for pid in sorted(anc_pts):
        if pid in l2_seeds or pid in ("A", "B"):
            continue
        px, py = l2_xy[pid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=1.9, ring_px=0.9, alpha=230)

    cv.draw_point(
        *l2_xy["A"],
        cx,
        cy,
        hx,
        radius_px=SEED_R_720,
        ring_px=SEED_RING_720,
        is_seed=True,
    )
    cv.draw_label(
        *l2_xy["A"],
        "A",
        cx,
        cy,
        hx,
        offset_px=(-16, 18),
        size_px=17,
        color=EXPLORER_SEED,
    )

    for pid, off in center_offs.items():
        if pid in l2_xy:
            is_seed = pid == "B"
            cv.draw_point(
                *l2_xy[pid],
                cx,
                cy,
                hx,
                radius_px=SEED_R_720 if is_seed else PT_R_720,
                ring_px=SEED_RING_720 if is_seed else PT_RING_720,
                is_seed=is_seed,
            )
            cv.draw_label(
                *l2_xy[pid],
                pid,
                cx,
                cy,
                hx,
                offset_px=off,
                size_px=18,
                color=EXPLORER_SEED if is_seed else EXPLORER_TEAL,
            )

    t_offs = [(-18, -14), (0, -18), (0, 18), (18, -10), (18, 14), (18, 0)]
    t_idx = 0
    for i in range(4):
        for j in range(i + 1, 4):
            c1, c2 = target_quad[i], target_quad[j]
            x1, y1, r1 = float(fc.ccx[c1]), float(fc.ccy[c1]), float(fc.ccr[c1])
            x2, y2 = float(fc.ccx[c2]), float(fc.ccy[c2])
            d = math.hypot(x2 - x1, y2 - y1)
            kx = x1 + (x2 - x1) * (r1 / d)
            ky = y1 + (y2 - y1) * (r1 / d)
            t_idx += 1
            cv.draw_point(
                kx, ky, cx, cy, hx, radius_px=PT_R_720 + 0.3, ring_px=PT_RING_720
            )
            cv.draw_label(
                kx,
                ky,
                f"T{t_idx}",
                cx,
                cy,
                hx,
                offset_px=t_offs[t_idx - 1],
                size_px=15,
                color=EXPLORER_GOLD,
            )

    im = cv.finish()
    eq_k = render_mathjax_rgba(
        r"k = \left(\tfrac{1}{\sqrt{3}},\,\tfrac{1}{\sqrt{3}},"
        r"\,\tfrac{1}{\sqrt{3}},\,2+\sqrt{3}\right)",
        ex_px=11.0,
        color=EXPLORER_WHITE,
        halo_px=2,
    )
    eq_desc = render_mathjax_rgba(
        r"2\sum k^2 = \left(\sum k\right)^2 = 16 + 8\sqrt{3}",
        ex_px=12.0,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    anc_summary = f"{len(anc_pts)}p · {len(anc_lines)}l · {len(anc_circs)}c"
    draw_left_element_panel(
        im,
        [
            {
                "label": "[ C12, C404, C816, C821 ]",
                "sub": "SEED B QUAD",
                "accent": EXPLORER_GOLD,
                "math_imgs": [eq_k, eq_desc],
                "facts": [
                    ("CENTERS", "C · B · W2 · B3", EXPLORER_TEAL),
                    ("L2 ANCESTORS", anc_summary, VIOLET_DAG),
                ],
            }
        ],
        y_top_720=44,
    )
    return im


# ---------------------------------------------------------------------------
# KF 14: 73x X4 <-> B Wave Corridor Interferometer
# ---------------------------------------------------------------------------
def _kf14_corridor_73x(fc: FabricContext) -> Image.Image:
    x4 = SQRT3 - 1.5
    cx, cy, hx = 0.28, 0.0, 0.23
    all_l = np.ones(len(fc.la), dtype=bool)
    all_c = np.ones(len(fc.ccx), dtype=bool)
    base = render_strata_frame(
        cx,
        cy,
        hx,
        W,
        H,
        ctx=fc,
        line_mask_a=all_l,
        circle_mask_b=all_c,
        rgb_a=(68.0, 198.0, 240.0),
        rgb_b=(228.0, 96.0, 248.0),
        gamma_a=1.74,
        gamma_b=1.76,
        floor_pct=14.0,
        show_seeds=False,
    )
    ov = ExplorerCanvas(W, H, ss=2, transparent=True)
    ov.draw_highlight_point(x4, 0.0, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=5.2)
    ov.draw_point(x4, 0.0, cx, cy, hx, radius_px=2.3, ring_px=1.1)
    ov.draw_label(
        x4, 0.0, "X4", cx, cy, hx, offset_px=(-16, -26), size_px=20, color=EXPLORER_GOLD
    )
    ov.draw_point(0.5, 0.0, cx, cy, hx, radius_px=2.3, ring_px=1.2, is_seed=True)
    ov.draw_label(
        0.5, 0.0, "B", cx, cy, hx, offset_px=(18, -24), size_px=20, color=EXPLORER_SEED
    )
    im = composite_explorer_over_rgb(base, ov.finish())

    eq_x4 = render_mathjax_rgba(
        r"\left(\sqrt{3} - \tfrac{3}{2},\,0\right)",
        ex_px=13.5,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    draw_tv_overlay(
        im,
        title="The Wave Corridor",
        kicker="73× INTERFEROMETER  ·  X4 ↔ B",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("X4 CURVES", "369", EXPLORER_GOLD),
            ("B CURVES", "331", EXPLORER_SEED),
        ],
        math_extra=("EXACT KISS AT X4", eq_x4),
    )
    return im


def main() -> None:
    """Render all 14 Episode 5 Gate A storyboard keyframes + contact sheet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fc = get_fabric_context()
    mctx = _load_model_context()

    im01, i01 = _kf01_hook_x4_6100x(fc)
    print(f"[KF01] X4 6100x: {i01}")
    im07, i07 = _kf07_rosette_f_600x(fc)
    print(f"[KF07] F 600x: {i07}")
    im10, i10 = _kf10_q8_diamond_18000x(fc)
    print(f"[KF10] Q8 18000x: {i10}")

    shots: list[tuple[str, str, Image.Image]] = [
        ("kf_01_hook_x4_6100x.png", "KF 01 · X4 6,100x (Zero Text)", im01),
        ("kf_02_l1_vesica_2_7.png", "KF 02 · L1 Vesica (2/7)", _kf02_l1_vesica(mctx)),
        (
            "kf_03_l2_seed_5_7.png",
            "KF 03 · L2 Seed (5/7, 0 kisses)",
            _kf03_l2_seed_5_7(mctx),
        ),
        (
            "kf_04_l3_flower_17_19.png",
            "KF 04 · L3 Flower (17/19)",
            _kf04_l3_flower_17_19(fc),
        ),
        (
            "kf_05_l3_missing_petals.png",
            "KF 05 · Missing Petals & Corners",
            _kf05_l3_missing_petals(fc, mctx),
        ),
        (
            "kf_06_l3_dual_flower.png",
            "KF 06 · r=√3 Dual Flower (16/19)",
            _kf06_l3_dual_flower(fc),
        ),
        ("kf_07_rosette_F_600x.png", "KF 07 · 202-Circle Rosette (F)", im07),
        (
            "kf_08_coaxial_weave_66.png",
            "KF 08 · Coaxial Weave + 66 Arches",
            _kf08_coaxial_weave_66(fc),
        ),
        (
            "kf_09_q8_horns_123x.png",
            "KF 09 · Q8 Horn Angles (123x)",
            _kf09_q8_horns_123x(fc),
        ),
        ("kf_10_q8_diamond_18000x.png", "KF 10 · Q8 Diamond (18,000x)", im10),
        (
            "kf_11_tangency_hubs.png",
            "KF 11 · 38,049 Kisses & Hubs",
            _kf11_tangency_hubs(fc),
        ),
        (
            "kf_12_descartes_quads.png",
            "KF 12 · 8 Ext + 36 Mixed K4",
            _kf12_descartes_quads(fc, mctx),
        ),
        (
            "kf_13_seed_b_dag.png",
            "KF 13 · Seed B Quad DAG",
            _kf13_seed_b_dag(fc, mctx),
        ),
        (
            "kf_14_corridor_73x.png",
            "KF 14 · 73x X4↔B Corridor",
            _kf14_corridor_73x(fc),
        ),
    ]

    contact_frames: list[tuple[str, Image.Image]] = []
    for fname, label, im in shots:
        out_p = OUT_DIR / fname
        im.save(out_p, optimize=False, compress_level=3)
        contact_frames.append((label, im))
        print(f"  saved {out_p.name} ({im.size[0]}x{im.size[1]})")

    contact_png = OUT_DIR / "storyboard_contact.png"
    save_contact_sheet_from_frames(
        contact_frames,
        contact_png,
        cols=4,
        tile_size=(640, 360),
        header_bar=True,
    )
    print(f"DONE: {len(shots)} keyframes + {contact_png}")


if __name__ == "__main__":
    main()
