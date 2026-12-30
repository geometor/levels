"""Shared 2D Golden Range -> Klein D2 Mandala -> 3D Unfilled-Arch & 13.655° Roofline engine.

Distilled from the visually verified ``exp_range_2d_v4.py`` and ``exp_mandala_to_3d_v5.py``
studies so every series episode shares exact Explorer proportions, zero-slosh 2D range
choreography (NO arches in 2D), two-stage Klein D2 reflection blooms, pixel-exact
90° -> 24° perspective tilts, strictly unfilled wireframe arches, and universal
``alpha = arcsin(phi^-3) ≈ 13.6546°`` white straight tangent rooflines.

All render functions return clean ``PIL.Image.Image`` canvases with ZERO burned-in HUD
text so callers apply the consistent flush-left overlay grammar.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_SERIES_DIR = _HERE.parent
_REPO_ROOT = _SERIES_DIR.parents[1]
for _p in (str(_HERE), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from explorer_render import (  # noqa: E402
    BG_RGB,
    EXPLORER_AMBER,
    EXPLORER_CIRCLE,
    EXPLORER_GOLD,
    EXPLORER_LINE,
    EXPLORER_SEED,
    EXPLORER_TEAL,
    EXPLORER_WHITE,
    GRAY_CIRC,
    GRAY_LINE,
    PHI,
    PT_R_720,
    PT_RING_720,
    RUNS_DIR,
    SEED_R_720,
    SEED_RING_720,
    SPARK_DUR_DEFAULT,
    SPARK_SCALE_DEFAULT,
    VESICA_GHOST,
    WAVE_DIR,
    ExplorerCanvas,
    clamp01,
    smoothstep,
)

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

ALPHA_ROOF_RAD = math.asin(PHI ** (-3))  # 13.6546°
SIN_ALPHA_ROOF = math.sin(ALPHA_ROOF_RAD)
COS_ALPHA_ROOF = math.cos(ALPHA_ROOF_RAD)

# Verified outer L2 rim points for orbit_0000's k=6 canonical example
_RIM_L2_BY_SID: dict[int, tuple[float, float]] = {
    14979: (-0.166667, 1.105542),
    449: (0.5, 0.0),
    9578: (-1.0, -1.936492),
}


@dataclass(frozen=True)
class ReflectedWing:
    """One distinct Klein D2 reflection of a monotonic golden range."""

    pts_xy: list[tuple[float, float]]
    u_hat: tuple[float, float]
    stage: int  # 0=original, 1=y-mirror, 2=x-mirror


@dataclass
class OrbitRangeBundle:
    """Complete pre-resolved 2D/D2/3D geometry for a single monotonic golden range."""

    orbit_id: int
    k_segments: int
    pts_xy: list[tuple[float, float]]
    u_hat: tuple[float, float]
    cutters: list[dict[str, object]]
    l2_lines: list[tuple[float, float, float]]
    l2_line_pts: list[tuple[tuple[float, float], tuple[float, float]]]
    l2_circs: list[tuple[float, float, float]]
    bg_lines: list[tuple[float, float, float]]
    bg_line_pts: list[tuple[tuple[float, float], tuple[float, float]]]
    bg_circs: list[tuple[float, float, float]]
    mandala_lines: list[dict[str, object]]
    mandala_circs: list[dict[str, object]]
    mandala_anchors: list[dict[str, object]]
    wings: list[ReflectedWing]


def _blend_rgb(
    c0: tuple[int, int, int], c1: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    u = clamp01(t)
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * u)),
        int(round(c0[1] + (c1[1] - c0[1]) * u)),
        int(round(c0[2] + (c1[2] - c0[2]) * u)),
    )


def _line_endpoints_from_abc(
    a: float, b: float, c: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    n2 = a * a + b * b
    if n2 < 1e-18:
        return ((0.0, 0.0), (1.0, 0.0))
    p0 = (-a * c / n2, -b * c / n2)
    inv_n = 1.0 / math.sqrt(n2)
    p1 = (p0[0] - b * inv_n, p0[1] + a * inv_n)
    return p0, p1


def _canon_line_key(a: float, b: float, c: float) -> tuple[float, float, float]:
    n = math.hypot(a, b)
    if n < 1e-18:
        return (0.0, 0.0, 0.0)
    a, b, c = a / n, b / n, c / n
    if a < -1e-7 or (abs(a) <= 1e-7 and b < -1e-7):
        a, b, c = -a, -b, -c
    return (round(a, 5), round(b, 5), round(c, 5))


def _clip_line_to_rect(
    a: float, b: float, c: float, hx: float, hy: float
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    pts: list[tuple[float, float]] = []
    if abs(b) > 1e-9:
        for xx in (-hx, hx):
            yy = -(a * xx + c) / b
            if -hy - 1e-6 <= yy <= hy + 1e-6:
                pts.append((xx, yy))
    if abs(a) > 1e-9:
        for yy in (-hy, hy):
            xx = -(b * yy + c) / a
            if -hx - 1e-6 <= xx <= hx + 1e-6:
                pts.append((xx, yy))
    uniq: list[tuple[float, float]] = []
    for p in pts:
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 1e-4 for q in uniq):
            uniq.append(p)
    if len(uniq) < 2:
        return None
    return (uniq[0], uniq[-1])


def _match_line_l2_pts(
    a: float, b: float, c: float, l2_pts: np.ndarray
) -> list[tuple[float, float]]:
    d = np.abs(a * l2_pts[:, 0] + b * l2_pts[:, 1] + c)
    idxs = np.flatnonzero(d < 1e-6)
    if len(idxs) == 0:
        return []
    if len(idxs) <= 2:
        return [(float(l2_pts[i, 0]), float(l2_pts[i, 1])) for i in idxs]
    proj = -b * l2_pts[idxs, 0] + a * l2_pts[idxs, 1]
    order = np.argsort(proj)
    return [
        (float(l2_pts[idxs[order[0]], 0]), float(l2_pts[idxs[order[0]], 1])),
        (float(l2_pts[idxs[order[-1]], 0]), float(l2_pts[idxs[order[-1]], 1])),
    ]


def _match_rim_l2_pt(
    cx_c: float, cy_c: float, r_c: float, sid: int, l2_pts: np.ndarray
) -> tuple[float, float] | None:
    if sid in _RIM_L2_BY_SID:
        tx, ty = _RIM_L2_BY_SID[sid]
        idx = int(np.argmin(np.hypot(l2_pts[:, 0] - tx, l2_pts[:, 1] - ty)))
        if math.hypot(float(l2_pts[idx, 0]) - tx, float(l2_pts[idx, 1]) - ty) < 0.05:
            return (float(l2_pts[idx, 0]), float(l2_pts[idx, 1]))
    d_r = np.abs(np.hypot(l2_pts[:, 0] - cx_c, l2_pts[:, 1] - cy_c) - r_c)
    idxs = np.flatnonzero(d_r < 1e-5)
    if len(idxs) == 0:
        return None
    return (float(l2_pts[idxs[0], 0]), float(l2_pts[idxs[0], 1]))


def load_orbit_range_bundle(
    orbit_id: int = 0,
    min_segments: int = 6,
    target_k: int | None = None,
    pick_index: int = 0,
) -> OrbitRangeBundle:
    """Load exact L2/L3 geometry and Klein D2 reflection stages for a golden range."""
    sigs = np.load(RUNS_DIR / "l3_structures_sigs.npz")
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)

    m2 = build_level(2)
    l2_pts = np.array(
        [(float(p.x.evalf()), float(p.y.evalf())) for p in m2.points], dtype=np.float64
    )
    l2_lines: list[tuple[float, float, float]] = []
    l2_line_pts: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for el in m2.lines:
        p1_s, p2_s = list(m2[el].parents.keys())[:2]
        x1, y1 = float(p1_s.x.evalf()), float(p1_s.y.evalf())
        x2, y2 = float(p2_s.x.evalf()), float(p2_s.y.evalf())
        a, b = -(y2 - y1), (x2 - x1)
        n = math.hypot(a, b)
        a, b = a / n, b / n
        c = -(a * x1 + b * y1)
        l2_lines.append((a, b, c))
        l2_line_pts.append(((x1, y1), (x2, y2)))

    l2_circs: list[tuple[float, float, float]] = []
    for el in m2.circles:
        c_s, r_s = list(m2[el].parents.keys())[:2]
        cx_c, cy_c = float(c_s.x.evalf()), float(c_s.y.evalf())
        rr = math.hypot(float(r_s.x.evalf()) - cx_c, float(r_s.y.evalf()) - cy_c)
        l2_circs.append((cx_c, cy_c, rr))

    orb_path = WAVE_DIR / "sections" / f"orbit_{orbit_id:04d}.npz"
    with np.load(orb_path) as d:
        tri = np.asarray(d["triples"], dtype=np.int32)
        pt_s = np.asarray(d["pt_s"], dtype=np.float64)
        pt_x = np.asarray(d["pt_x"], dtype=np.float64)
        pt_y = np.asarray(d["pt_y"], dtype=np.float64)
        pt_kind = np.asarray(d["pt_kind"], dtype=np.int8)
        pt_sid = np.asarray(d["pt_struct_id"], dtype=np.int32)

    _, _, longs, _ = extract_progressive_ranges_from_triples(
        tri, pt_s, min_segments=min_segments, top_min_segments=min_segments
    )
    exp_items = [it for it in longs if it["direction"] == "expanding"]
    if target_k is not None:
        filtered = [it for it in exp_items if len(it["point_indices"]) - 1 == target_k]
        if filtered:
            exp_items = filtered
    if not exp_items:
        exp_items = list(longs)
    if not exp_items:
        raise ValueError(f"No progressive ranges >= {min_segments} in orbit_{orbit_id:04d}")

    # Prefer ranges rich in circle cutters (visual clarity matching Study v4/v5)
    exp_items.sort(
        key=lambda it: (
            len(it["point_indices"]),
            sum(int(pt_kind[p]) > 0 for p in it["point_indices"]),
        ),
        reverse=True,
    )
    target = exp_items[min(max(0, pick_index), len(exp_items) - 1)]
    pts_idx = [int(p) for p in target["point_indices"]]

    # Ensure strictly smallest step -> largest step ordering
    d_first = math.hypot(
        float(pt_x[pts_idx[1]] - pt_x[pts_idx[0]]),
        float(pt_y[pts_idx[1]] - pt_y[pts_idx[0]]),
    )
    d_last = math.hypot(
        float(pt_x[pts_idx[-1]] - pt_x[pts_idx[-2]]),
        float(pt_y[pts_idx[-1]] - pt_y[pts_idx[-2]]),
    )
    if d_first > d_last:
        pts_idx.reverse()

    pts_xy = [(float(pt_x[p]), float(pt_y[p])) for p in pts_idx]
    span_dx = pts_xy[-1][0] - pts_xy[0][0]
    span_dy = pts_xy[-1][1] - pts_xy[0][1]
    span_len = max(1e-12, math.hypot(span_dx, span_dy))
    u_hat = (span_dx / span_len, span_dy / span_len)

    cutters: list[dict[str, object]] = []
    range_sids: set[tuple[str, int]] = set()
    orig_lines: list[tuple[float, float, float, list[tuple[float, float]]]] = []
    orig_circs: list[tuple[float, float, float, list[tuple[float, float]]]] = []

    for pi in pts_idx:
        kind = int(pt_kind[pi])
        sid = int(pt_sid[pi])
        px, py = float(pt_x[pi]), float(pt_y[pi])
        if kind == 0:
            a, b, c = (float(v) for v in lsigs[sid])
            p0, p1 = _line_endpoints_from_abc(a, b, c)
            anchors = _match_line_l2_pts(a, b, c, l2_pts)
            ray_p1, ray_p2 = (anchors[0], anchors[1]) if len(anchors) >= 2 else (p0, p1)
            cutters.append(
                {
                    "kind": "line",
                    "sid": sid,
                    "p0": ray_p1,
                    "p1": ray_p2,
                    "px": px,
                    "py": py,
                    "anchors": anchors,
                }
            )
            orig_lines.append((a, b, c, anchors))
            range_sids.add(("line", sid))
        else:
            cx_c, cy_c, r_c = (float(v) for v in csigs[sid])
            rim_pt = _match_rim_l2_pt(cx_c, cy_c, r_c, sid, l2_pts)
            anchors = [(cx_c, cy_c)]
            if rim_pt is not None:
                anchors.append(rim_pt)
            cutters.append(
                {
                    "kind": "circle",
                    "sid": sid,
                    "cx": cx_c,
                    "cy": cy_c,
                    "r": r_c,
                    "px": px,
                    "py": py,
                    "rim": rim_pt if rim_pt is not None else (px, py),
                    "anchors": anchors,
                }
            )
            orig_circs.append((cx_c, cy_c, r_c, anchors))
            range_sids.add(("circle", sid))

    # Build Klein D2 reflection stages (0=orig, 1=y->-y, 2=x->-x)
    mandala_lines: list[dict[str, object]] = []
    line_seen: dict[tuple[float, float, float], int] = {}
    mandala_circs: list[dict[str, object]] = []
    circ_seen: dict[tuple[float, float, float], int] = {}
    anchor_seen: dict[tuple[float, float], int] = {}
    wings: list[ReflectedWing] = []
    wing_seen: set[tuple[float, float, float, float]] = set()

    def _add_anchor(ax: float, ay: float, stage: int) -> None:
        key = (round(ax, 4), round(ay, 4))
        if key not in anchor_seen or stage < anchor_seen[key]:
            anchor_seen[key] = stage

    for stage, sx, sy in ((0, 1.0, 1.0), (1, 1.0, -1.0), (2, -1.0, 1.0), (2, -1.0, -1.0)):
        for a, b, c, ancs in orig_lines:
            na, nb, nc = a * sx, b * sy, c
            key = _canon_line_key(na, nb, nc)
            if key not in line_seen:
                line_seen[key] = stage
                mandala_lines.append({"abc": (na, nb, nc), "stage": stage})
            for ax, ay in ancs:
                _add_anchor(ax * sx, ay * sy, stage)
        for cx_c, cy_c, r_c, ancs in orig_circs:
            key = (round(cx_c * sx, 4), round(cy_c * sy, 4), round(r_c, 4))
            if key not in circ_seen:
                circ_seen[key] = stage
                mandala_circs.append({"cx": cx_c * sx, "cy": cy_c * sy, "r": r_c, "stage": stage})
            for ax, ay in ancs:
                _add_anchor(ax * sx, ay * sy, stage)

        w_pts = [(x * sx, y * sy) for x, y in pts_xy]
        w_key = (
            round(w_pts[0][0], 3),
            round(w_pts[0][1], 3),
            round(w_pts[-1][0], 3),
            round(w_pts[-1][1], 3),
        )
        if w_key not in wing_seen:
            wing_seen.add(w_key)
            wings.append(
                ReflectedWing(
                    pts_xy=w_pts,
                    u_hat=(u_hat[0] * sx, u_hat[1] * sy),
                    stage=stage,
                )
            )

    mandala_anchors = [{"xy": k, "stage": v} for k, v in anchor_seen.items()]

    # Quiet dark-gray background ghost curves around the carrier line
    bg_x_lo = min(-7.5, min(p[0] for p in pts_xy) - 2.0)
    bg_x_hi = max(7.5, max(p[0] for p in pts_xy) + 2.0)
    ok_bg = (pt_x >= bg_x_lo) & (pt_x <= bg_x_hi)
    bg_pis = np.flatnonzero(ok_bg)
    bg_lines: list[tuple[float, float, float]] = []
    bg_line_pts: list[tuple[tuple[float, float], tuple[float, float]]] = []
    bg_circs: list[tuple[float, float, float]] = []
    seen_bg = set(range_sids)
    stride = max(1, len(bg_pis) // 100)
    for pi in bg_pis[::stride]:
        k = int(pt_kind[pi])
        sid = int(pt_sid[pi])
        key = ("line" if k == 0 else "circle", sid)
        if key in seen_bg:
            continue
        seen_bg.add(key)
        if k == 0:
            a, b, c = (float(v) for v in lsigs[sid])
            bg_lines.append((a, b, c))
            bg_line_pts.append(_line_endpoints_from_abc(a, b, c))
        else:
            cx_c, cy_c, r_c = (float(v) for v in csigs[sid])
            if r_c <= 6.8:
                bg_circs.append((cx_c, cy_c, r_c))

    return OrbitRangeBundle(
        orbit_id=orbit_id,
        k_segments=len(pts_xy) - 1,
        pts_xy=pts_xy,
        u_hat=u_hat,
        cutters=cutters,
        l2_lines=l2_lines,
        l2_line_pts=l2_line_pts,
        l2_circs=l2_circs,
        bg_lines=bg_lines,
        bg_line_pts=bg_line_pts,
        bg_circs=bg_circs,
        mandala_lines=mandala_lines,
        mandala_circs=mandala_circs,
        mandala_anchors=mandala_anchors,
        wings=wings,
    )


def _draw_bg_2d(ec: ExplorerCanvas, b: OrbitRangeBundle, cx: float, cy: float, hx: float) -> None:
    for p1, p2 in b.l2_line_pts:
        ec.draw_ray_line(p1, p2, 1.0, cx, cy, hx, GRAY_LINE, alpha=34, width_px=0.9, tip_glow=False)
    for cxc, cyc, rr in b.l2_circs:
        ec.draw_circle_static((cxc, cyc), rr, cx, cy, hx, GRAY_CIRC, alpha=30, width_px=0.9)
    for p1, p2 in b.bg_line_pts:
        ec.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, GRAY_LINE, alpha=20, width_px=0.75, tip_glow=False
        )
    for cxc, cyc, rr in b.bg_circs:
        ec.draw_circle_static((cxc, cyc), rr, cx, cy, hx, GRAY_CIRC, alpha=19, width_px=0.75)
    ec.draw_circle_static((-0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=68, width_px=1.35)
    ec.draw_circle_static((0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=68, width_px=1.35)
    ec.draw_ray_line(
        (-0.5, 0.0),
        (0.5, 0.0),
        1.0,
        cx,
        cy,
        hx,
        EXPLORER_LINE,
        alpha=142,
        width_px=1.5,
        tip_glow=False,
    )


def _draw_cutter_2d(
    ec: ExplorerCanvas,
    cu: dict[str, object],
    cx: float,
    cy: float,
    hx: float,
    strength: float,
    stroke_prog: float = 1.0,
    anchor_alpha: float = 1.0,
) -> None:
    s = clamp01(strength)
    if s <= 0.01:
        return
    if cu["kind"] == "line":
        col = _blend_rgb(GRAY_LINE, EXPLORER_LINE, s)
        alp = int(round(36 + 206 * s))
        wd = 1.0 + 1.5 * s
        ec.draw_ray_line(
            cu["p0"],  # type: ignore[arg-type]
            cu["p1"],  # type: ignore[arg-type]
            stroke_prog,
            cx,
            cy,
            hx,
            col,
            alpha=alp,
            width_px=wd,
            tip_glow=stroke_prog < 0.99,
        )
        if anchor_alpha > 0.02 and s > 0.35:
            aa = int(round(255 * clamp01(anchor_alpha) * s))
            for ax_p, ay_p in cu["anchors"]:  # type: ignore[attr-defined]
                ec.draw_point(
                    ax_p, ay_p, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720, alpha=aa
                )
    else:
        col = _blend_rgb(GRAY_CIRC, EXPLORER_CIRCLE, s)
        alp = int(round(34 + 208 * s))
        wd = 1.0 + 1.7 * s
        cxy = (float(cu["cx"]), float(cu["cy"]))  # type: ignore[arg-type]
        rr = float(cu["r"])  # type: ignore[arg-type]
        rim_pt = cu["rim"]  # type: ignore[assignment]
        if stroke_prog < 0.995:
            ec.draw_ccw_circle(
                cxy,
                rim_pt,  # type: ignore[arg-type]
                stroke_prog,
                cx,
                cy,
                hx,
                col,
                alpha=alp,
                width_px=wd,
                tip_glow=True,
                steps_n=240,
            )
        else:
            ec.draw_circle_static(cxy, rr, cx, cy, hx, col, alpha=alp, width_px=wd)
        if anchor_alpha > 0.02 and s > 0.35:
            aa = clamp01(anchor_alpha) * s
            ec.draw_segment(
                cxy,
                rim_pt,  # type: ignore[arg-type]
                cx,
                cy,
                hx,
                color=EXPLORER_CIRCLE,
                alpha=int(120 * aa),
                width_px=1.15,
            )
            for ax_p, ay_p in cu["anchors"]:  # type: ignore[attr-defined]
                ec.draw_point(
                    ax_p,
                    ay_p,
                    cx,
                    cy,
                    hx,
                    radius_px=PT_R_720,
                    ring_px=PT_RING_720,
                    alpha=int(255 * aa),
                )


def _draw_seeds_2d(ec: ExplorerCanvas, cx: float, cy: float, hx: float) -> None:
    for sx, lbl, ox in ((-0.5, "A", -18.0), (0.5, "B", 18.0)):
        if abs(sx - cx) < hx * 0.98:
            ec.draw_point(
                sx, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
            )
            ec.draw_label(
                sx, 0.0, lbl, cx, cy, hx, offset_px=(ox, 20.0), size_px=19.0, color=EXPLORER_SEED
            )


def render_range_2d_frame(
    bundle: OrbitRangeBundle,
    *,
    phase: Literal["build", "spotlight", "zoom_out"],
    u: float,
    close_cam: tuple[float, float, float],
    finale_cam: tuple[float, float, float],
    w: int,
    h: int,
    start_cam: tuple[float, float, float] | None = None,
) -> Image.Image:
    """Render pure 2D non-sloshing golden range frame (zero arches in 2D, no HUD text)."""
    u = clamp01(u)
    n_pts = len(bundle.pts_xy)
    k_seg = bundle.k_segments
    ec = ExplorerCanvas(w, h, ss=2)

    if phase == "build":
        sc0 = start_cam or (bundle.pts_xy[0][0] + 0.15, close_cam[1], min(0.95, close_cam[2]))
        pos_f = u * n_pts
        active_m = min(n_pts - 1, int(pos_f))
        local_p = pos_f - active_m
        u_cam = smoothstep((pos_f - 0.6) / max(1.0, n_pts - 1.4))
        cx = sc0[0] + (close_cam[0] - sc0[0]) * u_cam
        cy = close_cam[1]
        hx = sc0[2] + (close_cam[2] - sc0[2]) * u_cam
        _draw_bg_2d(ec, bundle, cx, cy, hx)

        for m in range(active_m):
            _draw_cutter_2d(
                ec, bundle.cutters[m], cx, cy, hx, strength=0.22, stroke_prog=1.0, anchor_alpha=0.0
            )
        _draw_cutter_2d(
            ec,
            bundle.cutters[active_m],
            cx,
            cy,
            hx,
            strength=1.0,
            stroke_prog=clamp01(local_p / 0.44),
            anchor_alpha=1.0,
        )
        for m in range(1, active_m):
            col = EXPLORER_GOLD if (m - 1) % 2 == 0 else EXPLORER_AMBER
            ec.draw_segment(
                bundle.pts_xy[m - 1], bundle.pts_xy[m], cx, cy, hx, color=col, width_px=3.6
            )
        if active_m >= 1 and local_p > 0.36:
            col = EXPLORER_GOLD if (active_m - 1) % 2 == 0 else EXPLORER_AMBER
            ec.draw_segment(
                bundle.pts_xy[active_m - 1],
                bundle.pts_xy[active_m],
                cx,
                cy,
                hx,
                color=col,
                width_px=4.4,
                progress=clamp01((local_p - 0.36) / 0.38),
            )
        for m in range(active_m):
            px, py = bundle.pts_xy[m]
            ec.draw_point(px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
        if local_p >= 0.32:
            px, py = bundle.pts_xy[active_m]
            hit_age = clamp01((local_p - 0.32) / 0.68) * SPARK_DUR_DEFAULT * 1.6
            ec.draw_spark_or_point(
                px,
                py,
                hit_age,
                cx,
                cy,
                hx,
                radius_px=PT_R_720,
                ring_px=PT_RING_720,
                spark_scale=SPARK_SCALE_DEFAULT,
                dur_sec=SPARK_DUR_DEFAULT,
            )
        _draw_seeds_2d(ec, cx, cy, hx)
        n_lbl = active_m + (1 if local_p >= 0.40 else 0)
        for m in range(n_lbl):
            dy = -20.0 if m % 2 == 0 else -35.0
            ec.draw_label(
                bundle.pts_xy[m][0],
                bundle.pts_xy[m][1],
                f"P{m}",
                cx,
                cy,
                hx,
                offset_px=(0.0, dy),
                size_px=16.0,
            )
        return ec.finish()

    if phase == "spotlight":
        cx, cy, hx = close_cam
        _draw_bg_2d(ec, bundle, cx, cy, hx)
        n_triples = max(1, k_seg - 1)
        ti = min(n_triples - 1, int(u * n_triples))
        active_set = {ti, ti + 1, ti + 2}
        for m in range(n_pts):
            if m not in active_set:
                _draw_cutter_2d(ec, bundle.cutters[m], cx, cy, hx, strength=0.14, anchor_alpha=0.0)
        for m in range(k_seg):
            if m not in (ti, ti + 1):
                ec.draw_segment(
                    bundle.pts_xy[m],
                    bundle.pts_xy[m + 1],
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_GOLD,
                    alpha=68,
                    width_px=1.9,
                )
        for m in (ti, ti + 1, ti + 2):
            _draw_cutter_2d(ec, bundle.cutters[m], cx, cy, hx, strength=1.0, anchor_alpha=1.0)
        ec.draw_segment(
            bundle.pts_xy[ti], bundle.pts_xy[ti + 1], cx, cy, hx, color=EXPLORER_GOLD, width_px=4.8
        )
        ec.draw_segment(
            bundle.pts_xy[ti + 1],
            bundle.pts_xy[ti + 2],
            cx,
            cy,
            hx,
            color=EXPLORER_AMBER,
            width_px=4.8,
        )
        for m in range(n_pts):
            ec.draw_point(
                bundle.pts_xy[m][0],
                bundle.pts_xy[m][1],
                cx,
                cy,
                hx,
                radius_px=PT_R_720 if m in active_set else PT_R_720 * 0.82,
                ring_px=PT_RING_720,
                alpha=255 if m in active_set else 155,
            )
        _draw_seeds_2d(ec, cx, cy, hx)
        for m in sorted(active_set):
            dy = -20.0 if m % 2 == 0 else -35.0
            ec.draw_label(
                bundle.pts_xy[m][0],
                bundle.pts_xy[m][1],
                f"P{m}",
                cx,
                cy,
                hx,
                offset_px=(0.0, dy),
                size_px=16.0,
            )
        return ec.finish()

    # Phase "zoom_out": single logarithmic zoom-out to full participating bounds
    t_z = smoothstep(u)
    cx = close_cam[0] + (finale_cam[0] - close_cam[0]) * t_z
    cy = close_cam[1] + (finale_cam[1] - close_cam[1]) * t_z
    hx = close_cam[2] * ((finale_cam[2] / close_cam[2]) ** t_z)
    _draw_bg_2d(ec, bundle, cx, cy, hx)

    cut_strength = 0.28 + 0.56 * smoothstep(t_z / 0.70)
    anc_alpha = smoothstep((t_z - 0.15) / 0.65)
    for m in range(n_pts):
        _draw_cutter_2d(
            ec, bundle.cutters[m], cx, cy, hx, strength=cut_strength, anchor_alpha=anc_alpha
        )
    for m in range(k_seg):
        col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
        ec.draw_segment(bundle.pts_xy[m], bundle.pts_xy[m + 1], cx, cy, hx, color=col, width_px=4.4)
    for m in range(n_pts):
        ec.draw_point(
            bundle.pts_xy[m][0],
            bundle.pts_xy[m][1],
            cx,
            cy,
            hx,
            radius_px=PT_R_720,
            ring_px=PT_RING_720,
        )
    _draw_seeds_2d(ec, cx, cy, hx)

    inner_a = int(round(255 * (1.0 - smoothstep((hx - 2.6) / 0.9))))
    if inner_a > 6:
        for m in range(1, n_pts - 1):
            dy = -20.0 if m % 2 == 0 else -35.0
            ec.draw_label(
                bundle.pts_xy[m][0],
                bundle.pts_xy[m][1],
                f"P{m}",
                cx,
                cy,
                hx,
                offset_px=(0.0, dy),
                size_px=15.5,
                alpha=inner_a,
            )
    ec.draw_label(
        bundle.pts_xy[0][0],
        bundle.pts_xy[0][1],
        "P0",
        cx,
        cy,
        hx,
        offset_px=(-10.0, -22.0),
        size_px=15.5,
    )
    ec.draw_label(
        bundle.pts_xy[-1][0],
        bundle.pts_xy[-1][1],
        f"P{k_seg}",
        cx,
        cy,
        hx,
        offset_px=(14.0, -22.0),
        size_px=16.5,
    )
    return ec.finish()


def render_mandala_2d_frame(
    bundle: OrbitRangeBundle,
    *,
    y_mirror_u: float,
    x_mirror_u: float,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    y_axis_flash: float = 0.0,
    x_axis_flash: float = 0.0,
) -> Image.Image:
    """Render two-stage Klein D2 reflection bloom in pure 2D (no HUD text)."""
    ec = ExplorerCanvas(w, h, ss=2)
    stage_a = (1.0, smoothstep(y_mirror_u), smoothstep(x_mirror_u))
    clip_hx = max(11.0, half_x * 1.6)
    clip_hy = max(8.0, half_x * 1.15)

    for a, b, c in bundle.l2_lines:
        seg = _clip_line_to_rect(a, b, c, clip_hx, clip_hy)
        if seg:
            ec.draw_segment(seg[0], seg[1], cx, cy, half_x, GRAY_LINE, alpha=32, width_px=0.85)
    for cxc, cyc, rr in bundle.l2_circs:
        ec.draw_circle_static((cxc, cyc), rr, cx, cy, half_x, GRAY_CIRC, alpha=28, width_px=0.85)
    for a, b, c in bundle.bg_lines:
        seg = _clip_line_to_rect(a, b, c, clip_hx, clip_hy)
        if seg:
            ec.draw_segment(seg[0], seg[1], cx, cy, half_x, GRAY_LINE, alpha=18, width_px=0.7)
    for cxc, cyc, rr in bundle.bg_circs:
        ec.draw_circle_static((cxc, cyc), rr, cx, cy, half_x, GRAY_CIRC, alpha=17, width_px=0.7)

    ec.draw_circle_static((-0.5, 0.0), 1.0, cx, cy, half_x, VESICA_GHOST, alpha=72, width_px=1.35)
    ec.draw_circle_static((0.5, 0.0), 1.0, cx, cy, half_x, VESICA_GHOST, alpha=72, width_px=1.35)
    ec.draw_ray_line(
        (-0.5, 0.0),
        (0.5, 0.0),
        1.0,
        cx,
        cy,
        half_x,
        EXPLORER_LINE,
        alpha=145,
        width_px=1.5,
        tip_glow=False,
    )

    if y_axis_flash > 0.02:
        ec.draw_ray_line(
            (-1.0, 0.0),
            (1.0, 0.0),
            1.0,
            cx,
            cy,
            half_x,
            EXPLORER_GOLD,
            alpha=int(180 * clamp01(y_axis_flash)),
            width_px=2.6,
            tip_glow=False,
        )
    if x_axis_flash > 0.02:
        ec.draw_ray_line(
            (0.0, -1.0),
            (0.0, 1.0),
            1.0,
            cx,
            cy,
            half_x,
            EXPLORER_GOLD,
            alpha=int(180 * clamp01(x_axis_flash)),
            width_px=2.6,
            tip_glow=False,
        )

    for rec in bundle.mandala_lines:
        st = int(rec["stage"])
        al = int(round(205 * stage_a[st]))
        if al > 4:
            abc: tuple[float, float, float] = rec["abc"]  # type: ignore[assignment]
            seg = _clip_line_to_rect(*abc, clip_hx, clip_hy)
            if seg:
                ec.draw_segment(
                    seg[0],
                    seg[1],
                    cx,
                    cy,
                    half_x,
                    EXPLORER_LINE,
                    alpha=al,
                    width_px=1.75 if st == 0 else 1.55,
                )
    for rec in bundle.mandala_circs:
        st = int(rec["stage"])
        al = int(round(215 * stage_a[st]))
        if al > 4:
            ec.draw_circle_static(
                (float(rec["cx"]), float(rec["cy"])),  # type: ignore[arg-type]
                float(rec["r"]),  # type: ignore[arg-type]
                cx,
                cy,
                half_x,
                EXPLORER_CIRCLE,
                alpha=al,
                width_px=1.9 if st == 0 else 1.65,
            )

    for wing in bundle.wings:
        al_w = int(round(255 * stage_a[wing.stage]))
        if al_w <= 4:
            continue
        for m in range(len(wing.pts_xy) - 1):
            col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
            ec.draw_segment(
                wing.pts_xy[m], wing.pts_xy[m + 1], cx, cy, half_x, col, alpha=al_w, width_px=4.2
            )
            ec.draw_point(
                wing.pts_xy[m][0],
                wing.pts_xy[m][1],
                cx,
                cy,
                half_x,
                radius_px=PT_R_720,
                ring_px=PT_RING_720,
                alpha=al_w,
            )
        ec.draw_point(
            wing.pts_xy[-1][0],
            wing.pts_xy[-1][1],
            cx,
            cy,
            half_x,
            radius_px=PT_R_720,
            ring_px=PT_RING_720,
            alpha=al_w,
        )

    for rec in bundle.mandala_anchors:
        al = int(round(255 * stage_a[int(rec["stage"])]))
        if al > 8:
            ax, ay = rec["xy"]  # type: ignore[misc]
            ec.draw_point(ax, ay, cx, cy, half_x, radius_px=PT_R_720, ring_px=PT_RING_720, alpha=al)
    _draw_seeds_2d(ec, cx, cy, half_x)
    return ec.finish()


def _cam_basis(
    az_rad: float, el_rad: float, dist: float, target: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ca, sa = math.cos(az_rad), math.sin(az_rad)
    ce, se = math.cos(el_rad), math.sin(el_rad)
    tgt = np.array(target, dtype=np.float64)
    cam = tgt + dist * np.array([ca * ce, sa * ce, se], dtype=np.float64)
    fwd = np.array([-ca * ce, -sa * ce, -se], dtype=np.float64)
    right = np.array([-sa, ca, 0.0], dtype=np.float64)
    up = np.cross(right, fwd)
    return cam, fwd, right, up


def _proj_pts(
    pts_xyz: np.ndarray,
    cam: np.ndarray,
    fwd: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    sw: int,
    sh: int,
    fov_ss: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = pts_xyz - cam[None, :]
    depth = d @ fwd
    ok = depth > 0.35
    inv = fov_ss / np.where(ok, depth, 1.0)
    sx = (d @ right) * inv + sw * 0.5
    sy = sh * 0.5 - (d @ up) * inv
    return sx, sy, ok


def _draw_polyline_3d(
    ec: ExplorerCanvas,
    pts_xyz: np.ndarray,
    cam: np.ndarray,
    fwd: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fov_ss: float,
    color: tuple[int, int, int],
    alpha: int,
    width_px: float,
    closed: bool = False,
) -> None:
    if alpha <= 2 or len(pts_xyz) < 2:
        return
    sx, sy, ok = _proj_pts(pts_xyz, cam, fwd, right, up, ec.sw, ec.sh, fov_ss)
    wd = max(1, int(round(width_px * ec.scale)))
    col = (*color, alpha)
    run: list[tuple[float, float]] = []
    for i in range(len(pts_xyz)):
        if ok[i]:
            run.append((float(sx[i]), float(sy[i])))
        else:
            if len(run) >= 2:
                ec.d.line(run, fill=col, width=wd, joint="curve")
            run = []
    if closed and ok[0] and ok[-1]:
        run.append((float(sx[0]), float(sy[0])))
    if len(run) >= 2:
        ec.d.line(run, fill=col, width=wd, joint="curve")


def _draw_pt_3d(
    ec: ExplorerCanvas,
    xyz: tuple[float, float, float],
    cam: np.ndarray,
    fwd: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fov_ss: float,
    radius_px: float = PT_R_720,
    ring_px: float = PT_RING_720,
    color: tuple[int, int, int] = EXPLORER_WHITE,
    alpha: int = 255,
) -> None:
    if alpha <= 2:
        return
    sx, sy, ok = _proj_pts(
        np.array([xyz], dtype=np.float64), cam, fwd, right, up, ec.sw, ec.sh, fov_ss
    )
    if not ok[0]:
        return
    px, py = float(sx[0]), float(sy[0])
    if px < -30 or px > ec.sw + 30 or py < -30 or py > ec.sh + 30:
        return
    r_c = max(1.4, radius_px * ec.scale)
    r_o = r_c + max(0.8, ring_px * ec.scale)
    ec.d.ellipse([px - r_o, py - r_o, px + r_o, py + r_o], fill=(*BG_RGB, alpha))
    ec.d.ellipse([px - r_c, py - r_c, px + r_c, py + r_c], fill=(*color, alpha))


def _circle_pts_xy(cx_c: float, cy_c: float, r_c: float, n: int = 160) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    out = np.zeros((n, 3), dtype=np.float64)
    out[:, 0] = cx_c + r_c * np.cos(th)
    out[:, 1] = cy_c + r_c * np.sin(th)
    return out


def render_mandala_3d_frame(
    bundle: OrbitRangeBundle,
    *,
    tilt_u: float,
    arch_hop_u: float,
    roof_ray_u: float,
    orbit_deg: float,
    mandala_hx: float,
    w: int,
    h: int,
    el_target_deg: float = 24.0,
    az_target_deg: float = -62.0,
    dist_target: float | None = None,
) -> Image.Image:
    """Render pixel-exact 2D -> 3D tilt, strictly UNFILLED arches, and 13.655° rooflines."""
    u_tilt = smoothstep(tilt_u)
    fov_px = w * 1.15
    dist_overhead = mandala_hx * (fov_px / (w * 0.5))
    dist_end = (mandala_hx * 1.18) if dist_target is None else dist_target
    el_deg = 90.0 + (el_target_deg - 90.0) * u_tilt
    az_deg = -90.0 + (az_target_deg - (-90.0)) * u_tilt + orbit_deg
    dist = dist_overhead * ((dist_end / dist_overhead) ** u_tilt)
    target = (0.0, 0.0, 0.42 * u_tilt)

    ec = ExplorerCanvas(w, h, ss=2)
    fov_ss = fov_px * ec.ss
    cam, fwd, right, up = _cam_basis(math.radians(az_deg), math.radians(el_deg), dist, target)
    clip_hx = max(11.0, mandala_hx * 1.6)
    clip_hy = max(8.0, mandala_hx * 1.15)

    for a, b, c in bundle.l2_lines:
        seg = _clip_line_to_rect(a, b, c, clip_hx * 0.9, clip_hy * 0.9)
        if seg:
            arr = np.array([[seg[0][0], seg[0][1], 0.0], [seg[1][0], seg[1][1], 0.0]])
            _draw_polyline_3d(ec, arr, cam, fwd, right, up, fov_ss, GRAY_LINE, 34, 0.85)
    for cxc, cyc, rr in bundle.l2_circs:
        _draw_polyline_3d(
            ec,
            _circle_pts_xy(cxc, cyc, rr, 96),
            cam,
            fwd,
            right,
            up,
            fov_ss,
            GRAY_CIRC,
            28,
            0.85,
            True,
        )

    _draw_polyline_3d(
        ec,
        _circle_pts_xy(-0.5, 0.0, 1.0, 120),
        cam,
        fwd,
        right,
        up,
        fov_ss,
        VESICA_GHOST,
        82,
        1.35,
        True,
    )
    _draw_polyline_3d(
        ec,
        _circle_pts_xy(0.5, 0.0, 1.0, 120),
        cam,
        fwd,
        right,
        up,
        fov_ss,
        VESICA_GHOST,
        82,
        1.35,
        True,
    )
    ab_line = np.array([[-clip_hx, 0.0, 0.0], [clip_hx, 0.0, 0.0]])
    _draw_polyline_3d(ec, ab_line, cam, fwd, right, up, fov_ss, EXPLORER_LINE, 155, 1.55)

    floor_fade = 1.0 - 0.25 * smoothstep(arch_hop_u / 0.45)
    for rec in bundle.mandala_lines:
        abc: tuple[float, float, float] = rec["abc"]  # type: ignore[assignment]
        seg = _clip_line_to_rect(*abc, clip_hx, clip_hy)
        if seg:
            arr = np.array([[seg[0][0], seg[0][1], 0.0], [seg[1][0], seg[1][1], 0.0]])
            _draw_polyline_3d(
                ec, arr, cam, fwd, right, up, fov_ss, EXPLORER_LINE, int(190 * floor_fade), 1.55
            )
    for rec in bundle.mandala_circs:
        _draw_polyline_3d(
            ec,
            _circle_pts_xy(float(rec["cx"]), float(rec["cy"]), float(rec["r"]), 180),  # type: ignore[arg-type]
            cam,
            fwd,
            right,
            up,
            fov_ss,
            EXPLORER_CIRCLE,
            int(200 * floor_fade),
            1.65,
            closed=True,
        )

    # Golden floor segments across all reflected wings
    for wing in bundle.wings:
        for m in range(len(wing.pts_xy) - 1):
            col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
            p0, p1 = wing.pts_xy[m], wing.pts_xy[m + 1]
            arr = np.array([[p0[0], p0[1], 0.0], [p1[0], p1[1], 0.0]])
            _draw_polyline_3d(ec, arr, cam, fwd, right, up, fov_ss, col, 250, 3.8)

    for rec in bundle.mandala_anchors:
        ax, ay = rec["xy"]  # type: ignore[misc]
        _draw_pt_3d(
            ec,
            (ax, ay, 0.0),
            cam,
            fwd,
            right,
            up,
            fov_ss,
            PT_R_720,
            PT_RING_720,
            EXPLORER_WHITE,
            215,
        )
    for wing in bundle.wings:
        for xp, yp in wing.pts_xy:
            _draw_pt_3d(ec, (xp, yp, 0.0), cam, fwd, right, up, fov_ss, PT_R_720, PT_RING_720)
    _draw_pt_3d(
        ec, (-0.5, 0.0, 0.0), cam, fwd, right, up, fov_ss, SEED_R_720, SEED_RING_720, EXPLORER_SEED
    )
    _draw_pt_3d(
        ec, (0.5, 0.0, 0.0), cam, fwd, right, up, fov_ss, SEED_R_720, SEED_RING_720, EXPLORER_SEED
    )

    # Strictly UNFILLED perpendicular wireframe arches (fill=None) hopping P0 -> Pk
    k_seg = bundle.k_segments
    if arch_hop_u > 0.002:
        hop_f = smoothstep(arch_hop_u) * k_seg
        for wing in bundle.wings:
            ux, uy = wing.u_hat
            for m in range(k_seg):
                mp = clamp01(hop_f - m)
                if mp <= 0.005:
                    continue
                p0, p1 = wing.pts_xy[m], wing.pts_xy[m + 1]
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                rad = 0.5 * math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                n_seg = max(10, int(math.ceil(48 * mp)))
                th = np.linspace(math.pi, math.pi * (1.0 - mp), n_seg)
                arch = np.zeros((n_seg, 3), dtype=np.float64)
                arch[:, 0] = mx + rad * np.cos(th) * ux
                arch[:, 1] = my + rad * np.cos(th) * uy
                arch[:, 2] = rad * np.sin(th)
                col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
                _draw_polyline_3d(ec, arch, cam, fwd, right, up, fov_ss, col, 248, 2.7)

    # Exact universal 13.655° white straight tangent rooflines & kiss pearls
    if roof_ray_u > 0.002:
        t_ray = smoothstep(roof_ray_u)
        for wing in bundle.wings:
            ux, uy = wing.u_hat
            d0 = math.hypot(
                wing.pts_xy[1][0] - wing.pts_xy[0][0], wing.pts_xy[1][1] - wing.pts_xy[0][1]
            )
            p_inf = (wing.pts_xy[0][0] - d0 * PHI * ux, wing.pts_xy[0][1] - d0 * PHI * uy)
            pl0, pl1 = wing.pts_xy[-2], wing.pts_xy[-1]
            ml_x, ml_y = 0.5 * (pl0[0] + pl1[0]), 0.5 * (pl0[1] + pl1[1])
            r_last = 0.5 * math.hypot(pl1[0] - pl0[0], pl1[1] - pl0[1])
            tx_last = ml_x - r_last * SIN_ALPHA_ROOF * ux
            ty_last = ml_y - r_last * SIN_ALPHA_ROOF * uy
            tz_last = r_last * COS_ALPHA_ROOF
            cur_x = p_inf[0] + (tx_last - p_inf[0]) * t_ray
            cur_y = p_inf[1] + (ty_last - p_inf[1]) * t_ray
            cur_z = tz_last * t_ray
            ray = np.array([[p_inf[0], p_inf[1], 0.0], [cur_x, cur_y, cur_z]])
            _draw_polyline_3d(ec, ray, cam, fwd, right, up, fov_ss, EXPLORER_WHITE, 245, 2.8)
            _draw_pt_3d(
                ec, (p_inf[0], p_inf[1], 0.0), cam, fwd, right, up, fov_ss, 3.0, 1.5, EXPLORER_TEAL
            )
            max_s = (cur_x - p_inf[0]) * ux + (cur_y - p_inf[1]) * uy
            for m in range(k_seg):
                p0, p1 = wing.pts_xy[m], wing.pts_xy[m + 1]
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                rm = 0.5 * math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                tx_m = mx - rm * SIN_ALPHA_ROOF * ux
                ty_m = my - rm * SIN_ALPHA_ROOF * uy
                tz_m = rm * COS_ALPHA_ROOF
                sm = (tx_m - p_inf[0]) * ux + (ty_m - p_inf[1]) * uy
                if sm <= max_s + 1e-4:
                    _draw_pt_3d(ec, (tx_m, ty_m, tz_m), cam, fwd, right, up, fov_ss, 2.5, 1.3)

    return ec.finish()


def _run_self_test(out_png: Path) -> None:
    bundle = load_orbit_range_bundle(orbit_id=0, min_segments=6, target_k=6)
    print(
        f"Loaded orbit_0000 k={bundle.k_segments}: "
        f"{len(bundle.mandala_lines)} lines, {len(bundle.mandala_circs)} circles, "
        f"{len(bundle.mandala_anchors)} anchors, {len(bundle.wings)} wings"
    )
    im_2d = render_range_2d_frame(
        bundle,
        phase="zoom_out",
        u=1.0,
        close_cam=(1.02, 0.12, 2.30),
        finale_cam=(-0.95, 0.72, 6.15),
        w=1280,
        h=720,
    )
    im_m2d = render_mandala_2d_frame(
        bundle, y_mirror_u=1.0, x_mirror_u=1.0, cx=0.0, cy=0.0, half_x=6.95, w=1280, h=720
    )
    im_3d = render_mandala_3d_frame(
        bundle,
        tilt_u=1.0,
        arch_hop_u=1.0,
        roof_ray_u=1.0,
        orbit_deg=14.0,
        mandala_hx=6.95,
        w=1280,
        h=720,
    )
    tw, th = 640, 360
    sheet = Image.new("RGB", (3 * tw, th), BG_RGB)
    draw = ImageDraw.Draw(sheet)
    fnt = _load_font(18, bold=True)
    for idx, (lbl, panel) in enumerate(
        (
            ("1. 2D ALL ANCHORS (NO ARCHES)", im_2d),
            (
                f"2. D2 MANDALA ({len(bundle.mandala_lines)}L · {len(bundle.mandala_circs)}C)",
                im_m2d,
            ),
            ("3. 3D UNFILLED ARCHES + 13.655° ROOFS", im_3d),
        )
    ):
        x0 = idx * tw
        sheet.paste(panel.resize((tw, th), Image.Resampling.LANCZOS), (x0, 0))
        draw.rectangle([x0 + 8, 8, x0 + 360, 36], fill=BG_RGB)
        draw.text((x0 + 16, 12), lbl, fill=EXPLORER_GOLD, font=fnt)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    print(f"Saved self-test strip: {out_png}")


def main() -> None:
    """CLI entry point for quick 3-panel visual self-testing."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", type=Path, required=True)
    args = ap.parse_args()
    _run_self_test(args.self_test)


if __name__ == "__main__":
    main()
