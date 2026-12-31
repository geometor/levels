"""Unified frame-by-frame Episode 1 renderer (720p look-dev & 1440p canonical master).

Reads exact cue timings from ``timeline.json`` produced by ``studio speak`` +
``common/run_audio.py``. Zero static PNG zooming, zero Gaussian point blur, zero
synthetic cartoons, canonical Explorer grammar (green seeds, white constructed points
with ``#05070c`` ring, cyan bidirectional rays, magenta CCW circles from ``R``, Layer-2
cyan/magenta/gold defining collars, upright sans-serif point labels, MathJax algebra).

Enforces the consistent pair-first rhythm at every level:
  - L0 -> L1: 1 unordered pair {A, B} -> Vesica Piscis (6 pts, 1 line, 2 circles)
  - L1 -> L2: 15 unordered pairs C(6,2) -> L2 cascade (203 pts, 10 lines, 16 circles)
  - L2 -> L3: 20,503 unordered pairs C(203,2) -> symmetric D2 Big Bang -> 50,281 curves
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sympy as sp
import sympy.geometry as spg
from PIL import Image, ImageDraw

_EP_DIR = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
_SERIES_DIR = _EP_DIR.parent
_COMMON_DIR = _SERIES_DIR / "common"
_REPO_ROOT = _SERIES_DIR.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_COMMON_DIR), str(_SCRIPTS_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from explorer_render import (  # noqa: E402
    BG_RGB,
    EXPLORER_CIRCLE,
    EXPLORER_GOLD,
    EXPLORER_LINE,
    EXPLORER_SEED,
    EXPLORER_SELECT,
    EXPLORER_TEAL,
    EXPLORER_WHITE,
    ExplorerCanvas,
    clamp01,
    composite_explorer_over_rgb,
    draw_left_element_panel,
    draw_left_tally,
    draw_tv_overlay,
    norm_line,
    render_l3_structures_native,
    smoothstep,
)
from fabric_render import (  # noqa: E402
    FabricContext,
    _draw_halo_label_ss,
    apply_c99_separated_dots,
    clip_line_to_rect,
    draw_exact_circle_arcs_ss,
    ensure_oort_cloud_cache,
    ensure_point_cloud_cache,
    get_fabric_context,
    load_opening_discovery_bundle,
    project_intersections_xy_ss,
    render_c99_dual_fabric,
    render_c99_elemental_hx18,
    render_deep_space_and_log_universe_frame,
    render_oort_cloud_frame,
    render_open_kf01_archipelago,
    render_open_kf02_caverns,
    render_open_kf03_crown,
    render_open_kf04_soddy_b,
    render_open_kf05_crown_8,
    render_open_kf06_polygons,
    render_open_kf07_pentagons,
    render_open_kf08_galaxy,
    solve_intersections_xy_in_box,
    tone_map_white_points,
)
from geometor.model import intersect_2d  # noqa: E402
from mathjax_render import render_mathjax_rgba  # noqa: E402
from render_storyboard import (  # noqa: E402
    _draw_l2_backdrop,
    _draw_line_eq_ray,
    _extract_l2_data,
    _group_d2_circle_orbits,
    _group_d2_line_orbits,
)
from series_common import (  # noqa: E402
    build_episode_master_contact_sheet,
    build_episode_youtube_description,
    compute_act_beat_frames,
    save_contact_sheet_from_frames,
    worker_count,
)

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font, accum_segments  # noqa: E402

FPS = 30
SLUG = "ep01_from_two_points"
TL_PATH = _EP_DIR / "timeline.json"
WAV_PATH = _EP_DIR / f"{SLUG}.wav"
M4A_PATH = _EP_DIR / f"{SLUG}.m4a"
SEG_DIR = _EP_DIR / "segments"


@dataclass(frozen=True)
class _StepElem:
    kind: str  # "line" or "circle"
    el_id: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    r: float = 0.0
    level: int = 1


@dataclass(frozen=True)
class _SparkEvent:
    x: float
    y: float
    step_idx: int
    s_hit: float
    label: str = ""


def _intersect_pair(e1: _StepElem, e2: _StepElem) -> list[tuple[float, float]]:
    if e1.kind == "line" and e2.kind == "line":
        det = e1.a * e2.b - e2.a * e1.b
        if abs(det) < 1e-10:
            return []
        return [((e1.b * e2.c - e2.b * e1.c) / det, (e2.a * e1.c - e1.a * e2.c) / det)]
    if e1.kind == "circle" and e2.kind == "line":
        e1, e2 = e2, e1
    if e1.kind == "line" and e2.kind == "circle":
        cx, cy, r = e2.p1[0], e2.p1[1], e2.r
        d = e1.a * cx + e1.b * cy + e1.c
        if abs(d) > r + 1e-9:
            return []
        fx, fy = cx - e1.a * d, cy - e1.b * d
        h = math.sqrt(max(0.0, r * r - d * d))
        if h < 1e-8:
            return [(fx, fy)]
        tx, ty = -e1.b, e1.a
        return [(fx + tx * h, fy + ty * h), (fx - tx * h, fy - ty * h)]
    x0, y0, r0 = e1.p1[0], e1.p1[1], e1.r
    x1, y1, r1 = e2.p1[0], e2.p1[1], e2.r
    d = math.hypot(x1 - x0, y1 - y0)
    if d < 1e-9 or d > r0 + r1 + 1e-9 or d < abs(r0 - r1) - 1e-9:
        return []
    a = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, r0 * r0 - a * a))
    mx = x0 + a * (x1 - x0) / d
    my = y0 + a * (y1 - y0) / d
    rx, ry = -(y1 - y0) * (h / d), (x1 - x0) * (h / d)
    if h < 1e-8:
        return [(mx, my)]
    return [(mx + rx, my + ry), (mx - rx, my - ry)]


def _ray_s_hit(
    p1: tuple[float, float],
    p2: tuple[float, float],
    qx: float,
    qy: float,
    half_x_world: float,
    half_y_world: float,
) -> float:
    x1, y1 = p1
    x2, y2 = p2
    vx, vy = x2 - x1, y2 - y1
    seg_len = math.hypot(vx, vy)
    if seg_len < 1e-9:
        return 0.25
    ux, uy = vx / seg_len, vy / seg_len
    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    t_mid = (qx - mx) * ux + (qy - my) * uy
    half_seg = 0.5 * seg_len
    if abs(t_mid) <= half_seg + 1e-7:
        return clamp01(0.25 * (abs(t_mid) / max(half_seg, 1e-9)))
    if t_mid > 0:
        dist_out = t_mid - half_seg
        t_b = []
        if abs(ux) > 1e-9:
            t_b.append(((half_x_world if ux > 0 else -half_x_world) - x2) / ux)
        if abs(uy) > 1e-9:
            t_b.append(((half_y_world if uy > 0 else -half_y_world) - y2) / uy)
        t_max = max(0.25, min(t_b)) if t_b else 4.0
    else:
        dist_out = -t_mid - half_seg
        t_b = []
        if abs(ux) > 1e-9:
            t_b.append(((-half_x_world if ux > 0 else half_x_world) - x1) / (-ux))
        if abs(uy) > 1e-9:
            t_b.append(((-half_y_world if uy > 0 else half_y_world) - y1) / (-uy))
        t_max = max(0.25, min(t_b)) if t_b else 4.0
    return clamp01(0.25 + 0.75 * clamp01(dist_out / max(t_max, 1e-9)))


def _ccw_s_hit(
    center: tuple[float, float], r_pt: tuple[float, float], qx: float, qy: float
) -> float:
    th0 = math.atan2(r_pt[1] - center[1], r_pt[0] - center[0])
    thq = math.atan2(qy - center[1], qx - center[0])
    diff = (thq - th0) % (2.0 * math.pi)
    return 0.01 if diff < 1e-4 else clamp01(diff / (2.0 * math.pi))


def _build_l1_l2_schedule() -> tuple[list[_StepElem], list[_StepElem], list[_SparkEvent]]:
    m1 = build_level(1)
    m2 = build_level(2)
    l1_ids = {m1[el].ID for el in list(m1.lines) + list(m1.circles)}
    seeds = [(-0.5, 0.0), (0.5, 0.0)]

    def _to_step(model: object, el: object, kind: str, lvl: int) -> _StepElem:
        info = model[el]  # type: ignore[index]
        p1_s, p2_s = list(info.parents.keys())[:2]
        p1 = (float(p1_s.x.evalf()), float(p1_s.y.evalf()))
        p2 = (float(p2_s.x.evalf()), float(p2_s.y.evalf()))
        if kind == "line":
            a, b, c = norm_line(p1, p2)
            return _StepElem("line", info.ID, p1, p2, a=a, b=b, c=c, level=lvl)
        return _StepElem(
            "circle", info.ID, p1, p2, r=math.hypot(p2[0] - p1[0], p2[1] - p1[1]), level=lvl
        )

    l1_lines = [_to_step(m1, el, "line", 1) for el in m1.lines]
    l1_circs = [_to_step(m1, el, "circle", 1) for el in m1.circles]
    l1_steps = l1_lines + l1_circs

    l2_new_lines = [_to_step(m2, el, "line", 2) for el in m2.lines if m2[el].ID not in l1_ids]
    l2_new_circs = [_to_step(m2, el, "circle", 2) for el in m2.circles if m2[el].ID not in l1_ids]
    l2_steps: list[_StepElem] = []
    li, ci = 0, 0
    while li < len(l2_new_lines) or ci < len(l2_new_circs):
        if li < len(l2_new_lines):
            l2_steps.append(l2_new_lines[li])
            li += 1
        if ci < len(l2_new_circs):
            l2_steps.append(l2_new_circs[ci])
            ci += 1
        if ci < len(l2_new_circs) and (ci % 2 == 1):
            l2_steps.append(l2_new_circs[ci])
            ci += 1

    all_steps = l1_steps + l2_steps
    l1_names = {m1[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m1.points}
    known: list[tuple[float, float]] = list(seeds)
    sparks: list[_SparkEvent] = []
    for k, ek in enumerate(all_steps):
        if k == 0:
            continue
        new_pts: list[tuple[float, float]] = []
        for prev in all_steps[:k]:
            for qx, qy in _intersect_pair(ek, prev):
                if not all(math.isfinite(v) for v in (qx, qy)):
                    continue
                if any(math.hypot(qx - ex, qy - ey) < 1e-5 for ex, ey in known):
                    continue
                if any(math.hypot(qx - nx, qy - ny) < 1e-5 for nx, ny in new_pts):
                    continue
                new_pts.append((qx, qy))
                known.append((qx, qy))
                if ek.kind == "line":
                    hx = 2.3 if ek.level == 1 else 5.2
                    s_hit = _ray_s_hit(ek.p1, ek.p2, qx, qy, hx, hx * 9.0 / 16.0)
                else:
                    s_hit = _ccw_s_hit(ek.p1, ek.p2, qx, qy)
                lbl = ""
                if ek.level == 1:
                    for nm, (lx, ly) in l1_names.items():
                        if math.hypot(qx - lx, qy - ly) < 1e-4:
                            lbl = nm
                            break
                sparks.append(_SparkEvent(qx, qy, k, s_hit, lbl))
    return l1_steps, l2_steps, sparks


def _precache_mathjax(data: dict[str, object], scale: float) -> dict[str, list[Image.Image]]:
    """Pre-render all MathJax RGBA rows on main process before ``mp.Pool`` fork."""
    pts_latex: dict[str, tuple[str, str]] = data["pts_latex"]  # type: ignore[assignment]
    ln_abc: list[str] = data["lines"]["[ C E ]"]["latex_abc"]  # type: ignore[index]
    ci_hkr: list[str] = data["circles"]["( E C )"]["latex_hkr"]  # type: ignore[index]

    def _rj(tex: str, ex_720: float, color: tuple[int, int, int] = EXPLORER_WHITE) -> Image.Image:
        return render_mathjax_rgba(
            tex, ex_px=ex_720 * scale, color=color, halo_px=max(1, int(round(2 * scale)))
        )

    tx_p3 = (
        r"x = -\frac{3}{4} - "
        r"\frac{(\sqrt{10} - \sqrt{2})\,\sqrt{45 + 15\sqrt{5} - 6\sqrt{33} - 2\sqrt{165}}}{16}"
    )
    ty_p3 = (
        r"y = -\frac{\sqrt{3}}{4} + "
        r"\frac{(\sqrt{30} - \sqrt{6})\,\sqrt{45 + 15\sqrt{5} - 6\sqrt{33} - 2\sqrt{165}}}{48}"
    )
    return {
        "C": [_rj(rf"x = {pts_latex['C'][0]}", 13.0), _rj(rf"y = {pts_latex['C'][1]}", 13.0)],
        "E": [_rj(rf"x = {pts_latex['E'][0]}", 13.0), _rj(rf"y = {pts_latex['E'][1]}", 13.0)],
        "CE": [_rj(rf"{s} = {t}", 13.0) for s, t in zip(("a", "b", "c"), ln_abc, strict=True)],
        "EC": [
            _rj(rf"{s} = {t}", 13.0, EXPLORER_CIRCLE if s == "r" else EXPLORER_WHITE)
            for s, t in zip(("h", "k", "r"), ci_hkr, strict=True)
        ],
        "L4": [_rj(rf"x = {pts_latex['L4'][0]}", 11.5), _rj(rf"y = {pts_latex['L4'][1]}", 11.5)],
        "D5": [_rj(rf"x = {pts_latex['D5'][0]}", 11.5), _rj(rf"y = {pts_latex['D5'][1]}", 11.5)],
        "P3": [_rj(tx_p3, 9.8), _rj(ty_p3, 9.8)],
    }


def _find_cue(act: dict[str, object], action_name: str) -> tuple[float, float]:
    for c in act["cues"]:  # type: ignore[union-attr]
        if c["action"] == action_name:
            return float(c["local_start"]), float(c["local_end"])
    raise KeyError(f"Cue {action_name!r} missing in act {act['id']!r}")


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def _log_lerp(a: float, b: float, u: float) -> float:
    return a * ((b / a) ** u)


def _cue_u(t_sec: float, c_span: tuple[float, float]) -> float:
    return clamp01((t_sec - c_span[0]) / max(1e-4, c_span[1] - c_span[0]))


def _fade_in_out(u: float, fi: float = 0.12, fo: float = 0.12) -> float:
    return min(smoothstep(u / max(1e-4, fi)), smoothstep((1.0 - u) / max(1e-4, fo)))


def _render_cached_microscope(
    fc: FabricContext,
    l_idx: np.ndarray,
    c_idx: np.ndarray,
    pts_data: dict[str, object] | None,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    line_rgba: tuple[int, int, int, int],
    circle_rgba: tuple[int, int, int, int],
    line_w_720: float,
    circle_w_720: float,
    hi_circles: list[tuple[int, tuple[int, int, int, int], float]] | None = None,
    dot_radii_720: tuple[float, float, float] = (1.5, 2.3, 3.1),
    beacons: list[tuple[float, float, str, tuple[int, int, int], tuple[float, float]]]
    | None = None,
    beacon_r_720: float = 3.6,
    beacon_font_720: float = 22.0,
    axis_guides: tuple[bool, bool] = (False, False),
) -> tuple[Image.Image, int]:
    """Render exact float64 microscope frame from pre-solved outer-union curves & points."""
    ss = 2
    sw, sh = w * ss, h * ss
    scale_ss = (w / 1280.0) * ss
    hy = half_x * h / w
    xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    wd_l = max(1, int(round(line_w_720 * scale_ss)))
    wd_c = max(1, int(round(circle_w_720 * scale_ss)))

    im = Image.new("RGBA", (sw, sh), (*BG_RGB, 255))
    draw = ImageDraw.Draw(im, "RGBA")

    if axis_guides[0] and ymin <= 0.0 <= ymax:
        py0 = (ymax - 0.0) * sc_y
        draw.line([(0.0, py0), (float(sw), py0)], fill=(255, 255, 255, 62), width=max(1, wd_l))
    if axis_guides[1] and xmin <= 0.0 <= xmax:
        px0 = (0.0 - xmin) * sc_x
        draw.line([(px0, 0.0), (px0, float(sh))], fill=(255, 255, 255, 62), width=max(1, wd_l))

    for cid in c_idx:
        draw_exact_circle_arcs_ss(
            draw,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            circle_rgba,
            wd_c,
        )
    for lid in l_idx:
        seg = clip_line_to_rect(
            float(fc.la[lid]), float(fc.lb[lid]), float(fc.lc[lid]), xmin, xmax, ymin, ymax
        )
        if seg is not None:
            (x0, y0), (x1, y1) = seg
            draw.line(
                [
                    ((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                    ((x1 - xmin) * sc_x, (ymax - y1) * sc_y),
                ],
                fill=line_rgba,
                width=wd_l,
            )
    if hi_circles:
        for cid, rgba, w720 in hi_circles:
            draw_exact_circle_arcs_ss(
                draw,
                float(fc.ccx[cid]),
                float(fc.ccy[cid]),
                float(fc.ccr[cid]),
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                rgba,
                max(1, int(round(w720 * scale_ss))),
            )

    n_visible = 0
    if pts_data is not None:
        pts: np.ndarray = pts_data["pts"]  # type: ignore[assignment]
        deg: np.ndarray = pts_data["deg"]  # type: ignore[assignment]
        is_g: np.ndarray = pts_data["is_golden"]  # type: ignore[assignment]
        in_box = (
            (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
        )
        n_visible = int(in_box.sum())
        r_ord = max(1.1, dot_radii_720[0] * scale_ss)
        r_hub = max(1.5, dot_radii_720[1] * scale_ss)
        r_gld = max(1.9, dot_radii_720[2] * scale_ss)
        ring_o = max(0.8, 0.85 * scale_ss)
        ring_h = max(1.0, 1.05 * scale_ss)
        ring_g = max(1.2, 1.25 * scale_ss)
        for k in np.where(in_box & (~is_g) & (deg <= 2))[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_ord + ring_o
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
            draw.ellipse(
                [px - r_ord, py - r_ord, px + r_ord, py + r_ord], fill=(*EXPLORER_WHITE, 228)
            )
        for k in np.where(in_box & (~is_g) & (deg >= 3))[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_hub + ring_h
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
            draw.ellipse(
                [px - r_hub, py - r_hub, px + r_hub, py + r_hub], fill=(*EXPLORER_TEAL, 255)
            )
        for k in np.where(in_box & is_g)[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_gld + ring_g
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
            draw.ellipse(
                [px - r_gld, py - r_gld, px + r_gld, py + r_gld], fill=(*EXPLORER_GOLD, 255)
            )

    if beacons:
        rr = max(2.2, beacon_r_720 * scale_ss)
        rr_ring = rr + max(1.4, 1.9 * scale_ss)
        fnt_sz = max(14, int(round(beacon_font_720 * scale_ss)))
        sw_h = max(2, int(round(3.6 * scale_ss)))
        for bx, by, lbl, col, off in beacons:
            px = (bx - xmin) * sc_x
            py = (ymax - by) * sc_y
            draw.ellipse(
                [px - rr_ring, py - rr_ring, px + rr_ring, py + rr_ring], fill=(*BG_RGB, 255)
            )
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(*col, 255))
            if lbl:
                _draw_halo_label_ss(
                    draw,
                    bx,
                    by,
                    lbl,
                    xmin,
                    xmax,
                    ymin,
                    ymax,
                    sw,
                    sh,
                    col,
                    offset_px=(off[0] * scale_ss, off[1] * scale_ss),
                    font_size=fnt_sz,
                    stroke_w=sw_h,
                )

    out = im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    return out, n_visible


# ---------------------------------------------------------------------------
# Worker State (initialized once per pool process)
# ---------------------------------------------------------------------------

_W: dict[str, object] = {}


def _group_d2_pair_orbits(
    pts_xy: dict[str, tuple[float, float]],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[list[tuple[tuple[float, float], tuple[float, float]]]],
]:
    """Partition all C(203,2)=20,503 unordered L2 pairs into Klein D2 orbits.

    Sorted radially outward by ``(round(rmid, 4), round(abs(ang), 4))``, with each
    orbit's segments ordered cyclically around quadrants ``(+x,+y)->(-x,+y)->(-x,-y)->(+x,-y)``.
    """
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
            canon = min(variants)
            orbits.setdefault(canon, []).append((p0, p1))

    def _orb_sort_key(
        item: tuple[
            tuple[tuple[float, float], tuple[float, float]],
            list[tuple[tuple[float, float], tuple[float, float]]],
        ],
    ) -> tuple[float, float, float]:
        segs = item[1]
        pa, pb = segs[0]
        mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
        rmid = math.hypot(mx, my)
        ang = abs(math.atan2(abs(my), abs(mx)))
        slen = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        return (round(rmid, 4), round(ang, 4), round(slen, 4))

    def _quad_order(seg: tuple[tuple[float, float], tuple[float, float]]) -> int:
        mx = 0.5 * (seg[0][0] + seg[1][0])
        my = 0.5 * (seg[0][1] + seg[1][1])
        if mx >= -1e-6 and my >= -1e-6:
            return 0
        if mx < -1e-6 and my >= -1e-6:
            return 1
        if mx < -1e-6 and my < -1e-6:
            return 2
        return 3

    pair_orbs: list[list[tuple[tuple[float, float], tuple[float, float]]]] = []
    px0: list[float] = []
    py0: list[float] = []
    px1: list[float] = []
    py1: list[float] = []
    orb_offsets: list[int] = []
    for _, segs in sorted(orbits.items(), key=_orb_sort_key):
        s_ord = sorted(segs, key=_quad_order)
        pair_orbs.append(s_ord)
        for pa, pb in s_ord:
            px0.append(pa[0])
            py0.append(pa[1])
            px1.append(pb[0])
            py1.append(pb[1])
        orb_offsets.append(len(px0))

    return (
        np.ascontiguousarray(px0, dtype=np.float64),
        np.ascontiguousarray(py0, dtype=np.float64),
        np.ascontiguousarray(px1, dtype=np.float64),
        np.ascontiguousarray(py1, dtype=np.float64),
        np.ascontiguousarray(orb_offsets, dtype=np.int32),
        pair_orbs,
    )


def _init_worker(
    w: int,
    h: int,
    mj_cache: dict[str, list[Image.Image]],
    act5_tot148: Image.Image | None = None,
    act6_base150: Image.Image | None = None,
    open_bundle: dict[str, object] | None = None,
    star_clouds: tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ]
    | None = None,
    oort_cloud: dict[str, np.ndarray] | None = None,
    pc_cache: dict[str, np.ndarray] | None = None,
    elem_hx18: dict[str, np.ndarray] | None = None,
) -> None:
    if _W:
        return
    fc = get_fabric_context()
    data = _extract_l2_data()
    l1_steps, l2_steps, sparks = _build_l1_l2_schedule()

    # Exact SymPy P3 crossing for Act 4
    m2 = data["m2"]
    by_id = {m2[el].ID: el for el in m2}  # type: ignore[attr-defined]
    ln_l3 = spg.Line(by_id["C"], by_id["L4"])
    ci_l3 = spg.Circle(by_id["A"], by_id["A"].distance(by_id["D5"]))
    p3 = intersect_2d(ln_l3, ci_l3)[0]
    rad_inner = sp.sqrt(45 + 15 * sp.sqrt(5) - 6 * sp.sqrt(33) - 2 * sp.sqrt(165))
    ex_x = -sp.Rational(3, 4) - (sp.sqrt(10) - sp.sqrt(2)) * rad_inner / 16
    ex_y = -sp.sqrt(3) / 4 + (sp.sqrt(30) - sp.sqrt(6)) * rad_inner / 48
    if sp.simplify(ex_x - p3.x) != 0 or sp.simplify(ex_y - p3.y) != 0:
        raise ValueError("P3 nested-radical identity check failed")
    p3_xy = (float(p3.x.evalf()), float(p3.y.evalf()))
    p3_r = float(by_id["A"].distance(by_id["D5"]).evalf())

    # Pre-sort all 20,503 unordered L2 point pairs into exact Klein D2 reflection orbits
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]
    px0, py0, px1, py1, pair_orb_offsets, pair_orbs = _group_d2_pair_orbits(pts_xy)

    # D2-sorted L3 orbits for Act 5 symmetric Big Bang
    l_orbs = _group_d2_line_orbits(fc.lsigs)
    c_orbs = _group_d2_circle_orbits(fc.csigs)
    c_beyond = [
        idxs
        for idxs in c_orbs
        if 4.55
        <= math.hypot(float(fc.csigs[idxs[0], 0]), float(fc.csigs[idxs[0], 1]))
        + float(fc.csigs[idxs[0], 2])
        <= 13.6
    ]
    l_sym_order = np.asarray([idx for idxs in l_orbs for idx in idxs], dtype=np.int32)
    c_sym_order = np.asarray([idx for idxs in c_orbs for idx in idxs], dtype=np.int32)

    _W.update(
        {
            "w": w,
            "h": h,
            "fc": fc,
            "data": data,
            "mj": mj_cache,
            "l1_steps": l1_steps,
            "l2_steps": l2_steps,
            "sparks": sparks,
            "l1_sparks": [s for s in sparks if s.step_idx < len(l1_steps)],
            "p3_xy": p3_xy,
            "p3_r": p3_r,
            "pairs_x0": px0,
            "pairs_y0": py0,
            "pairs_x1": px1,
            "pairs_y1": py1,
            "pair_orb_offsets": pair_orb_offsets,
            "pair_orbs": pair_orbs,
            "l_orbs": l_orbs,
            "c_beyond": c_beyond,
            "l_sym_order": l_sym_order,
            "c_sym_order": c_sym_order,
            "act5_tot148": act5_tot148,
            "act6_base150": act6_base150,
            "open_bundle": open_bundle,
            "star_clouds": star_clouds,
            "oort_cloud": oort_cloud,
            "pc_cache": pc_cache,
            "elem_hx18": elem_hx18,
        }
    )


def _act1_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 1: 100% zero-text 9-beat alien-world overture + snappy 1.75 s eased collapse."""
    fi, nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    data: dict[str, object] = _W["data"]  # type: ignore[assignment]
    l1_pts: dict[str, tuple[float, float]] = data["l1_pts"]  # type: ignore[assignment]
    bundle: dict[str, object] | None = _W.get("open_bundle")  # type: ignore[assignment]
    clouds = _W.get("star_clouds")

    c_k2 = _find_cue(act, "OVERTURE_KF02_CAVERNS")
    c_k3 = _find_cue(act, "OVERTURE_KF03_CROWN")
    c_k4 = _find_cue(act, "OVERTURE_KF04_SODDY_B")
    c_k5 = _find_cue(act, "OVERTURE_KF05_CROWN_8")
    c_k6 = _find_cue(act, "OVERTURE_KF06_POLYGONS_15_24")
    c_k7 = _find_cue(act, "OVERTURE_KF07_96_PENTAGONS")
    c_k8 = _find_cue(act, "OVERTURE_KF08_GALAXY")
    c_k9 = _find_cue(act, "OVERTURE_KF09_COLLAPSE_AB")

    if t < c_k2[0]:
        eu = smoothstep(_cue_u(t, (0.0, c_k2[0])))
        cx = _lerp(0.186, 0.208, eu)
        cy = _lerp(1.060, 1.045, eu)
        hx = _log_lerp(0.110, 0.125, eu)
        sc = clouds[0] if clouds is not None else None  # type: ignore[index]
        return render_open_kf01_archipelago(fc, cx, cy, hx, w, h, star_cloud=sc).tobytes()

    if t < c_k3[0]:
        eu = smoothstep(_cue_u(t, (c_k2[0], c_k3[0])))
        cx = _lerp(0.462, 0.504, eu)
        cy = _lerp(0.142, 0.166, eu)
        hx = _log_lerp(0.268, 0.300, eu)
        sc = clouds[1] if clouds is not None else None  # type: ignore[index]
        return render_open_kf02_caverns(fc, cx, cy, hx, w, h, star_cloud=sc).tobytes()

    if t < c_k4[0]:
        u = _cue_u(t, (c_k3[0], c_k4[0]))
        eu = smoothstep(u)
        cy = _lerp(1.022, 1.064, eu)
        hx = _log_lerp(0.324, 0.365, eu)
        sc = clouds[2] if clouds is not None else None  # type: ignore[index]
        if sc is not None:
            curves_im = render_c99_dual_fabric(
                fc, 0.0, cy, hx, w, h, gamma_l=1.42, gamma_c=1.38, floor_pct=14.0, weight_l=0.92
            )
            hy = hx * h / w
            xmin, xmax, ymin, ymax = -hx, hx, cy - hy, cy + hy
            stars_ss = project_intersections_xy_ss(
                sc[0], sc[1], sc[2], xmin, xmax, ymin, ymax, w * 2, h * 2
            )
            dots_rgb, _ = apply_c99_separated_dots(
                np.asarray(curves_im, dtype=np.float32),
                stars_ss,
                min_hits=14.0,
                r_base=1.08,
                r_gain=0.48,
                w_moat=1.06,
                nms_r=3,
                moat_strength=0.95,
            )
            w_pts = min(smoothstep((u - 0.36) / 0.14), smoothstep((0.84 - u) / 0.14))
            if w_pts > 0.01:
                pts_1x = stars_ss.reshape(h, 2, w, 2).sum(axis=(1, 3))
                just_pts_rgb = tone_map_white_points(
                    pts_1x, scale_hi=160.0, gamma=1.12, min_alpha=0.10
                )
                out_rgb = dots_rgb * (1.0 - w_pts) + just_pts_rgb * w_pts
            else:
                out_rgb = dots_rgb
            return Image.fromarray(
                np.clip(out_rgb, 0.0, 255.0).astype(np.uint8), mode="RGB"
            ).tobytes()
        return render_open_kf03_crown(fc, 0.0, cy, hx, w, h, star_cloud=sc).tobytes()

    if t < c_k5[0]:
        u = _cue_u(t, (c_k4[0], c_k5[0]))
        eu = smoothstep(u)
        hx = _log_lerp(0.690, 0.850, eu)
        assert bundle is not None
        return render_open_kf04_soddy_b(
            fc, bundle, 0.50, 0.0, hx, w, h, reveal_u=smoothstep(u / 0.42)
        ).tobytes()

    if t < c_k6[0]:
        u = _cue_u(t, (c_k5[0], c_k6[0]))
        eu = smoothstep(u)
        hx = _log_lerp(2.280, 2.560, eu)
        assert bundle is not None
        return render_open_kf05_crown_8(
            fc, bundle, 0.0, 0.0, hx, w, h, reveal_u=smoothstep(u / 0.38)
        ).tobytes()

    if t < c_k7[0]:
        u = _cue_u(t, (c_k6[0], c_k7[0]))
        eu = smoothstep(u)
        cx = _lerp(-0.280, -0.220, eu)
        hx = _log_lerp(4.240, 4.680, eu)
        assert bundle is not None
        return render_open_kf06_polygons(
            fc, bundle, cx, -0.433, hx, w, h, reveal_u=smoothstep(u / 0.42)
        ).tobytes()

    if t < c_k8[0]:
        u = _cue_u(t, (c_k7[0], c_k8[0]))
        eu = smoothstep(u)
        hx = _log_lerp(10.500, 11.650, eu)
        assert bundle is not None
        return render_open_kf07_pentagons(
            fc, bundle, 0.0, 0.0, hx, w, h, reveal_u=smoothstep(u / 0.45)
        ).tobytes()

    if t < c_k9[0]:
        eu = smoothstep(_cue_u(t, (c_k8[0], c_k9[0])))
        hx = _log_lerp(8.450, 7.450, eu)
        return render_open_kf08_galaxy(fc, 0.0, 0.0, hx, w, h).tobytes()

    # KF 09: snappy 1.75 s eased collapse (L3 implodes in 0.90 s; L2+L1 pop off in 0.85 s)
    dt = max(0.0, t - c_k9[0])
    l1_steps: list[_StepElem] = _W["l1_steps"]  # type: ignore[assignment]
    l2_steps: list[_StepElem] = _W["l2_steps"]  # type: ignore[assignment]
    sparks: list[_SparkEvent] = _W["sparks"]  # type: ignore[assignment]
    all_steps = l1_steps + l2_steps
    n_total_steps = len(all_steps)

    if dt < 0.90:
        p1 = clamp01(dt / 0.90)
        hx = _log_lerp(7.45, 3.30, smoothstep(p1))
        frac_keep = max(0.0, 1.0 - p1) ** 2.2
        nl = int(round(len(fc.la) * frac_keep))
        nc = int(round(len(fc.ccx) * frac_keep))
        l_ord: np.ndarray = _W["l_sym_order"]  # type: ignore[assignment]
        c_ord: np.ndarray = _W["c_sym_order"]  # type: ignore[assignment]
        if nl == 0 and nc == 0:
            im = Image.new("RGB", (w, h), BG_RGB)
        else:
            im = render_l3_structures_native(
                fc.la[l_ord[:nl]],
                fc.lb[l_ord[:nl]],
                fc.lc[l_ord[:nl]],
                fc.ccx[c_ord[:nc]],
                fc.ccy[c_ord[:nc]],
                fc.ccr[c_ord[:nc]],
                cx=0.0,
                cy=0.0,
                half_x=hx,
                w=w,
                h=h,
                mode="combined",
                l_gain=1.05,
                c_gain=1.12,
                gamma=1.78,
            )
        cv = ExplorerCanvas(w, h, ss=2, transparent=True)
        l2_fade = smoothstep((p1 - 0.50) / 0.50)
        l2_alpha = int(round(215 * l2_fade))
        if l2_alpha > 4:
            for e in all_steps:
                if e.kind == "line":
                    cv.draw_ray_line(
                        e.p1,
                        e.p2,
                        1.0,
                        0.0,
                        0.0,
                        hx,
                        EXPLORER_LINE,
                        alpha=l2_alpha,
                        width_px=1.9,
                        tip_glow=False,
                    )
                else:
                    cv.draw_ccw_circle(
                        e.p1,
                        e.p2,
                        1.0,
                        0.0,
                        0.0,
                        hx,
                        EXPLORER_CIRCLE,
                        alpha=l2_alpha,
                        width_px=2.0,
                        tip_glow=False,
                    )
            pt_alpha = int(round(255 * l2_fade))
            for sp_ev in sparks:
                cv.draw_point(
                    sp_ev.x, sp_ev.y, 0.0, 0.0, hx, radius_px=3.0, ring_px=1.4, alpha=pt_alpha
                )
        for sid in ("A", "B"):
            px, py = l1_pts[sid]
            cv.draw_point(
                px, py, 0.0, 0.0, hx, radius_px=2.0 + 1.4 * p1, ring_px=0.9 + 0.7 * p1, is_seed=True
            )
        return composite_explorer_over_rgb(im, cv.finish()).tobytes()

    if dt < 1.75:
        p2 = clamp01((dt - 0.90) / 0.85)
        hx = _log_lerp(3.30, 2.30, smoothstep(p2))
        rev_pos = ((1.0 - p2) ** 2.3) * n_total_steps
        cv = ExplorerCanvas(w, h, ss=2)
        for k, e in enumerate(all_steps):
            rem = clamp01(rev_pos - k)
            if rem <= 0.004:
                continue
            is_active = rem < 0.996
            if e.kind == "line":
                cv.draw_ray_line(
                    e.p1,
                    e.p2,
                    rem,
                    0.0,
                    0.0,
                    hx,
                    EXPLORER_LINE,
                    alpha=235 if is_active else 215,
                    width_px=2.4 if is_active else 1.9,
                    tip_glow=is_active,
                )
            else:
                cv.draw_ccw_circle(
                    e.p1,
                    e.p2,
                    rem,
                    0.0,
                    0.0,
                    hx,
                    EXPLORER_CIRCLE,
                    alpha=235 if is_active else 215,
                    width_px=2.5 if is_active else 2.0,
                    tip_glow=is_active,
                )
        pt_r = 3.0 + 1.8 * smoothstep(p2)
        pt_ring = 1.4 + 0.8 * smoothstep(p2)
        for sp_ev in sparks:
            if rev_pos >= sp_ev.step_idx + sp_ev.s_hit:
                cv.draw_point(sp_ev.x, sp_ev.y, 0.0, 0.0, hx, radius_px=pt_r, ring_px=pt_ring)

        seed_r = 3.4 + 2.8 * smoothstep(p2)
        seed_ring = 1.6 + 1.2 * smoothstep(p2)
        lbl_alpha = int(round(255 * smoothstep((dt - 1.45) / 0.50)))
        for sid, off in (("A", (-20, 26)), ("B", (20, 26))):
            px, py = l1_pts[sid]
            cv.draw_point(px, py, 0.0, 0.0, hx, radius_px=seed_r, ring_px=seed_ring, is_seed=True)
            if lbl_alpha > 4:
                cv.draw_label(
                    px,
                    py,
                    sid,
                    0.0,
                    0.0,
                    hx,
                    offset_px=off,
                    size_px=26,
                    color=EXPLORER_SEED,
                    alpha=lbl_alpha,
                )
        return cv.finish().tobytes()

    # Pure Level 0 hold — strictly lone green seeds A and B (zero title/tally)
    hx = 2.30
    lbl_alpha = int(round(255 * smoothstep((dt - 1.45) / 0.50)))
    cv = ExplorerCanvas(w, h, ss=2)
    for sid, off in (("A", (-20, 26)), ("B", (20, 26))):
        px, py = l1_pts[sid]
        cv.draw_point(px, py, 0.0, 0.0, hx, radius_px=6.2, ring_px=2.8, is_seed=True)
        if lbl_alpha > 4:
            cv.draw_label(
                px,
                py,
                sid,
                0.0,
                0.0,
                hx,
                offset_px=off,
                size_px=26,
                color=EXPLORER_SEED,
                alpha=lbl_alpha,
            )
    return cv.finish().tobytes()


def _act2_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 2: Pair-first L0 -> L1 ({A, B} = 1 pair -> Vesica Piscis)."""
    fi, nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    data: dict[str, object] = _W["data"]  # type: ignore[assignment]
    l1_pts: dict[str, tuple[float, float]] = data["l1_pts"]  # type: ignore[assignment]
    l1_steps: list[_StepElem] = _W["l1_steps"]  # type: ignore[assignment]
    l1_sparks: list[_SparkEvent] = _W["l1_sparks"]  # type: ignore[assignment]

    c_pair = _find_cue(act, "L1_PAIR_FIRST")
    c_ves = _find_cue(act, "L1_VESICA_BUILD")
    hx = 2.3
    a_pt, b_pt = l1_pts["A"], l1_pts["B"]

    cv = ExplorerCanvas(w, h, ss=2)
    if t < c_ves[0]:
        u = _cue_u(t, c_pair)
        p_draw = smoothstep((u - 0.12) / 0.35)
        if p_draw > 0.01:
            cv.draw_highlight_segment(
                a_pt,
                b_pt,
                0.0,
                0.0,
                hx,
                color=EXPLORER_GOLD,
                width_px=8.4,
                marker_radius_px=11.8,
                progress=p_draw,
            )
            cv.draw_segment(
                a_pt, b_pt, 0.0, 0.0, hx, color=EXPLORER_GOLD, width_px=2.8, progress=p_draw
            )
        for sid, off in (("A", (-20, 26)), ("B", (20, 26))):
            cv.draw_point(*l1_pts[sid], 0.0, 0.0, hx, radius_px=6.2, ring_px=2.8, is_seed=True)
            cv.draw_label(
                *l1_pts[sid], sid, 0.0, 0.0, hx, offset_px=off, size_px=26, color=EXPLORER_SEED
            )
        im = cv.finish()
        draw_tv_overlay(
            im, title="One Pair to Traverse", kicker="LEVEL 0 → LEVEL 1", title_alpha=1.0
        )
        draw_left_tally(
            im,
            points=2,
            lines=0,
            circles=0,
            points_is_seed=True,
            extras=[("PAIRS", "1" if u >= 0.25 else "0", EXPLORER_GOLD)],
        )
        return im.tobytes()

    # L1_VESICA_BUILD: sequential line [A B] -> CCW (A B) -> CCW (B A)
    u = _cue_u(t, (c_ves[0], nf / FPS))
    timings = ((0.06, 0.22), (0.27, 0.50), (0.54, 0.77))
    # Layer 2 active defining highlight under the currently drawing element
    for k, e in enumerate(l1_steps):
        t0, t1 = timings[k]
        if t0 <= u <= t1 + 0.06:
            col = EXPLORER_SELECT if e.kind == "line" else EXPLORER_CIRCLE
            cv.draw_highlight_segment(
                e.p1, e.p2, 0.0, 0.0, hx, color=col, width_px=8.4, marker_radius_px=11.4
            )

    n_lines, n_circs = 0, 0
    for k, e in enumerate(l1_steps):
        t0, t1 = timings[k]
        if u < t0:
            continue
        p_raw = clamp01((u - t0) / (t1 - t0))
        if e.kind == "line":
            n_lines += 1
            cv.draw_ray_line(e.p1, e.p2, p_raw, 0.0, 0.0, hx, EXPLORER_LINE, width_px=3.0)
        else:
            n_circs += 1
            cv.draw_ccw_circle(e.p1, e.p2, p_raw, 0.0, 0.0, hx, EXPLORER_CIRCLE, width_px=3.2)

    born_cnt = 2
    born_now: list[_SparkEvent] = []
    for sp_ev in l1_sparks:
        t0, t1 = timings[sp_ev.step_idx]
        p_raw = clamp01((u - t0) / (t1 - t0))
        if smoothstep(p_raw) >= sp_ev.s_hit:
            born_cnt += 1
            born_now.append(sp_ev)
            hit_t = c_ves[0] + (t0 + (t1 - t0) * sp_ev.s_hit) * (nf / FPS - c_ves[0])
            age = max(0.0, t - hit_t)
            cv.draw_spark_or_point(sp_ev.x, sp_ev.y, age, 0.0, 0.0, hx, radius_px=5.2, ring_px=2.6)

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
    for sid in ("A", "B"):
        cv.draw_label(
            *l1_pts[sid], sid, 0.0, 0.0, hx, offset_px=offsets[sid], size_px=26, color=EXPLORER_SEED
        )
    for sp_ev in born_now:
        if sp_ev.label:
            cv.draw_label(
                sp_ev.x,
                sp_ev.y,
                sp_ev.label,
                0.0,
                0.0,
                hx,
                offset_px=offsets.get(sp_ev.label),
                size_px=26,
                color=EXPLORER_WHITE,
            )

    im = cv.finish()
    draw_tv_overlay(im, title="The Vesica Piscis", kicker="LEVEL 0 → LEVEL 1", title_alpha=1.0)
    draw_left_tally(
        im,
        points=born_cnt,
        lines=n_lines,
        circles=n_circs,
        extras=[("PAIRS", "1", EXPLORER_GOLD)],
    )
    return im.tobytes()


def _act3_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 3: Pair-first L1 -> L2 (15 pairs -> 203 points cascade)."""
    fi, nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    data: dict[str, object] = _W["data"]  # type: ignore[assignment]
    l1_pts: dict[str, tuple[float, float]] = data["l1_pts"]  # type: ignore[assignment]
    l1_steps: list[_StepElem] = _W["l1_steps"]  # type: ignore[assignment]
    l2_steps: list[_StepElem] = _W["l2_steps"]  # type: ignore[assignment]
    sparks: list[_SparkEvent] = _W["sparks"]  # type: ignore[assignment]

    c_pairs = _find_cue(act, "L2_PAIRS_FIRST")
    c_cas = _find_cue(act, "L2_CASCADE_BUILD")
    ids = ("A", "B", "C", "D", "E", "F")
    pair_list = [(ids[i], ids[j]) for i in range(6) for j in range(i + 1, 6)]
    offsets = {
        "A": (-24, 24),
        "B": (24, 24),
        "C": (-26, -24),
        "D": (26, -24),
        "E": (0, 32),
        "F": (0, -32),
    }

    cv = ExplorerCanvas(w, h, ss=2)
    if t < c_cas[0]:
        u = _cue_u(t, c_pairs)
        hx = 2.3
        a_pt, b_pt = l1_pts["A"], l1_pts["B"]
        cv.draw_ray_line(
            a_pt, b_pt, 1.0, 0.0, 0.0, hx, EXPLORER_LINE, alpha=52, width_px=1.8, tip_glow=False
        )
        cv.draw_circle_static(a_pt, 1.0, 0.0, 0.0, hx, EXPLORER_CIRCLE, alpha=52, width_px=1.9)
        cv.draw_circle_static(b_pt, 1.0, 0.0, 0.0, hx, EXPLORER_CIRCLE, alpha=52, width_px=1.9)

        n_show = min(15, max(1, int(math.ceil(clamp01(u / 0.65) * 15.0))))
        active_idx = n_show - 1
        cv.draw_highlight_segment(
            l1_pts[pair_list[active_idx][0]],
            l1_pts[pair_list[active_idx][1]],
            0.0,
            0.0,
            hx,
            color=EXPLORER_GOLD,
            width_px=7.2,
            marker_radius_px=10.6,
        )
        for pi in range(n_show):
            i1, i2 = pair_list[pi]
            is_act = pi == active_idx
            cv.draw_segment(
                l1_pts[i1],
                l1_pts[i2],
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
        for pid in ids:
            cv.draw_label(
                *l1_pts[pid],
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
            im, title="Fifteen Pairs to Traverse", kicker="LEVEL 1 → LEVEL 2", title_alpha=1.0
        )
        draw_left_tally(
            im,
            points=6,
            lines=1,
            circles=2,
            extras=[("PAIRS", str(n_show), EXPLORER_GOLD)],
        )
        return im.tobytes()

    # L2_CASCADE_BUILD: zoom 2.3 -> 5.2 while constructing every new L2 line & circle
    u = _cue_u(t, (c_cas[0], nf / FPS))
    hx = _lerp(2.3, 5.2, smoothstep(u / 0.62))
    n_l2 = len(l2_steps)
    beat_span = 0.58 / max(1, n_l2)

    for e in l1_steps:
        if e.kind == "line":
            cv.draw_ray_line(
                e.p1,
                e.p2,
                1.0,
                0.0,
                0.0,
                hx,
                EXPLORER_LINE,
                alpha=210,
                width_px=2.0,
                tip_glow=False,
            )
        else:
            cv.draw_ccw_circle(
                e.p1,
                e.p2,
                1.0,
                0.0,
                0.0,
                hx,
                EXPLORER_CIRCLE,
                alpha=205,
                width_px=2.0,
                tip_glow=False,
            )

    n_lines, n_circs = 1, 2
    l2_windows: dict[int, tuple[float, float]] = {}
    for idx_2, e in enumerate(l2_steps):
        k = len(l1_steps) + idx_2
        t0 = 0.04 + idx_2 * beat_span
        t1 = min(0.70, t0 + beat_span * 1.55)
        l2_windows[k] = (t0, t1)
        if u < t0:
            continue
        p_raw = clamp01((u - t0) / max(1e-4, t1 - t0))
        if e.kind == "line":
            n_lines += 1
            cv.draw_ray_line(
                e.p1,
                e.p2,
                p_raw,
                0.0,
                0.0,
                hx,
                EXPLORER_LINE,
                alpha=220,
                width_px=1.9,
                tip_glow=p_raw < 1.0,
            )
        else:
            n_circs += 1
            cv.draw_ccw_circle(
                e.p1,
                e.p2,
                p_raw,
                0.0,
                0.0,
                hx,
                EXPLORER_CIRCLE,
                alpha=210,
                width_px=2.0,
                tip_glow=p_raw < 1.0,
            )

    born_cnt = 2
    for sp_ev in sparks:
        if sp_ev.step_idx < len(l1_steps):
            born_cnt += 1
            cv.draw_point(sp_ev.x, sp_ev.y, 0.0, 0.0, hx, radius_px=3.6, ring_px=1.6)
            continue
        t0, t1 = l2_windows[sp_ev.step_idx]
        if u < t0:
            continue
        p_raw = clamp01((u - t0) / max(1e-4, t1 - t0))
        if smoothstep(p_raw) >= sp_ev.s_hit:
            born_cnt += 1
            hit_t = c_cas[0] + (t0 + (t1 - t0) * sp_ev.s_hit) * (nf / FPS - c_cas[0])
            age = max(0.0, t - hit_t)
            cv.draw_spark_or_point(
                sp_ev.x, sp_ev.y, age, 0.0, 0.0, hx, radius_px=3.4, ring_px=1.5, spark_scale=0.68
            )
    for sid in ("A", "B"):
        cv.draw_point(*l1_pts[sid], 0.0, 0.0, hx, radius_px=4.8, ring_px=2.1, is_seed=True)

    im = cv.finish()
    draw_tv_overlay(im, title="All Point Pairs", kicker="LEVEL 1 → LEVEL 2", title_alpha=1.0)
    draw_left_tally(
        im,
        points=born_cnt,
        lines=n_lines,
        circles=n_circs,
        extras=[("PAIRS", "15", EXPLORER_GOLD)],
    )
    return im.tobytes()


def _act4_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 4: Exact Deduplication & Single-Element Symbolic Inspection (MathJax left panel)."""
    fi, nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    data: dict[str, object] = _W["data"]  # type: ignore[assignment]
    mj: dict[str, list[Image.Image]] = _W["mj"]  # type: ignore[assignment]
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]
    lines: dict[str, dict[str, object]] = data["lines"]  # type: ignore[assignment]
    circs: dict[str, dict[str, object]] = data["circles"]  # type: ignore[assignment]

    c_ded = _find_cue(act, "L2_DEDUP")
    c_ce = _find_cue(act, "INSPECT_POINTS_CE")
    c_ln = _find_cue(act, "INSPECT_LINE_CE")
    c_ci = _find_cue(act, "INSPECT_CIRCLE_EC")
    c_cp = _find_cue(act, "L2_COMPLEX_PTS")
    c_p3 = _find_cue(act, "L3_NESTED_RADICALS")

    if t < c_ce[0]:
        u = _cue_u(t, c_ded)
        hx = _lerp(5.2, 4.2, smoothstep(u / 0.25))
        cv = ExplorerCanvas(w, h, ss=2)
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
        p_hl = smoothstep((u - 0.12) / 0.25)
        cv.draw_highlight_segment(
            pts_xy["A"],
            pts_xy["B"],
            0.0,
            0.0,
            hx,
            width_px=8.4,
            marker_radius_px=11.8,
            progress=p_hl,
        )
        cv.draw_highlight_point(
            *pts_xy["C"], 0.0, 0.0, hx, color=EXPLORER_GOLD, outer_radius_px=11.8
        )
        cv.draw_highlight_point(
            *pts_xy["D"], 0.0, 0.0, hx, color=EXPLORER_GOLD, outer_radius_px=11.8
        )
        cv.draw_ray_line(
            pts_xy["A"], pts_xy["B"], 1.0, 0.0, 0.0, hx, EXPLORER_LINE, width_px=2.8, tip_glow=False
        )
        for pid, lbl_col, off in (
            ("C", EXPLORER_GOLD, (0, -34)),
            ("A", EXPLORER_SEED, (0, 34)),
            ("B", EXPLORER_SEED, (0, -34)),
            ("D", EXPLORER_GOLD, (0, 34)),
        ):
            cv.draw_point(
                *pts_xy[pid], 0.0, 0.0, hx, radius_px=5.8, ring_px=2.6, is_seed=pid in ("A", "B")
            )
            cv.draw_label(*pts_xy[pid], pid, 0.0, 0.0, hx, offset_px=off, size_px=26, color=lbl_col)
        im = cv.finish()
        draw_tv_overlay(im, title="Exact Deduplication", kicker="LEVEL 2", title_alpha=1.0)
        draw_left_tally(
            im,
            points=203,
            lines=10,
            circles=16,
            extras=[("PAIRS ON [ A B ]", "6 → 1", EXPLORER_GOLD)],
        )
        return im.tobytes()

    if t < c_ln[0]:
        u = _cue_u(t, c_ce)
        s_cam = smoothstep(u / 0.25)
        cx, cy, hx = _lerp(0.0, -0.75, s_cam), 0.0, _lerp(4.2, 4.5, s_cam)
        cv = ExplorerCanvas(w, h, ss=2)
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
        ab = lines["[ A B ]"]
        cv.draw_ray_line(
            ab["p1"],
            ab["p2"],
            1.0,
            cx,
            cy,
            hx,
            EXPLORER_LINE,
            alpha=110,
            width_px=1.9,
            tip_glow=False,
        )  # type: ignore[arg-type]
        for cid in ("( A B )", "( B A )"):
            ci = circs[cid]
            cv.draw_circle_static(
                ci["center"], float(ci["r"]), cx, cy, hx, EXPLORER_CIRCLE, alpha=105, width_px=1.9
            )  # type: ignore[arg-type]
        cv.draw_highlight_point(
            *pts_xy["C"], cx, cy, hx, color=EXPLORER_SELECT, outer_radius_px=10.8
        )
        cv.draw_highlight_point(
            *pts_xy["E"], cx, cy, hx, color=EXPLORER_SELECT, outer_radius_px=10.8
        )
        for sid in ("A", "B"):
            cv.draw_point(*pts_xy[sid], cx, cy, hx, radius_px=4.4, ring_px=2.0, is_seed=True)
            cv.draw_label(
                *pts_xy[sid], sid, cx, cy, hx, offset_px=(0, -22), size_px=20, color=EXPLORER_SEED
            )
        for pid, off in (("C", (-24, -26)), ("E", (24, 18))):
            cv.draw_point(*pts_xy[pid], cx, cy, hx, radius_px=5.2, ring_px=2.4)
            cv.draw_label(
                *pts_xy[pid], pid, cx, cy, hx, offset_px=off, size_px=26, color=EXPLORER_SELECT
            )
        im = cv.finish()
        draw_left_element_panel(
            im,
            [
                {"label": "C", "accent": EXPLORER_SELECT, "math_imgs": mj["C"]},
                {"label": "E", "accent": EXPLORER_SELECT, "math_imgs": mj["E"]},
            ],
            alpha=smoothstep(u / 0.14),
        )
        return im.tobytes()

    if t < c_ci[0]:
        u = _cue_u(t, c_ln)
        cx, cy, hx = -0.75, 0.0, 4.5
        li = lines["[ C E ]"]
        on_pts: list[str] = li["pts"]  # type: ignore[assignment]
        cv = ExplorerCanvas(w, h, ss=2)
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
        p_seg = smoothstep(u / 0.25)
        cv.draw_highlight_segment(
            pts_xy["C"],
            pts_xy["E"],
            cx,
            cy,
            hx,
            width_px=8.4,
            marker_radius_px=10.5,
            progress=p_seg,
        )
        cv.draw_ray_line(
            li["p1"],
            li["p2"],
            p_seg,
            cx,
            cy,
            hx,
            EXPLORER_LINE,
            width_px=2.6,
            tip_glow=p_seg < 0.99,
        )  # type: ignore[arg-type]
        for pid in on_pts:
            cv.draw_point(*pts_xy[pid], cx, cy, hx, radius_px=5.0, ring_px=2.3)
        cv.draw_label(
            *pts_xy["C"], "C", cx, cy, hx, offset_px=(-24, -28), size_px=26, color=EXPLORER_SELECT
        )
        cv.draw_label(
            *pts_xy["E"], "E", cx, cy, hx, offset_px=(24, -26), size_px=26, color=EXPLORER_SELECT
        )
        im = cv.finish()
        draw_left_element_panel(
            im,
            [
                {
                    "label": "[ C E ]",
                    "accent": EXPLORER_LINE,
                    "math_imgs": mj["CE"],
                    "facts": [("POINTS", str(len(on_pts)), EXPLORER_WHITE)],
                }
            ],
            alpha=smoothstep(u / 0.14),
        )
        return im.tobytes()

    if t < c_cp[0]:
        u = _cue_u(t, c_ci)
        cx, cy, hx = -0.75, 0.0, 4.5
        ci = circs["( E C )"]
        on_pts = ci["pts"]  # type: ignore[assignment]
        cv = ExplorerCanvas(w, h, ss=2)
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
        p_rad = smoothstep(u / 0.30)
        cv.draw_highlight_segment(
            pts_xy["E"],
            pts_xy["C"],
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            width_px=8.4,
            marker_radius_px=10.5,
            progress=min(1.0, p_rad * 2.0),
        )
        cv.draw_ccw_circle(
            pts_xy["E"],
            pts_xy["C"],
            p_rad,
            cx,
            cy,
            hx,
            EXPLORER_CIRCLE,
            width_px=3.0,
            tip_glow=p_rad < 0.99,
        )
        for pid in on_pts:
            cv.draw_point(*pts_xy[pid], cx, cy, hx, radius_px=5.0, ring_px=2.3)
        cv.draw_point(*pts_xy["E"], cx, cy, hx, radius_px=5.0, ring_px=2.3)
        cv.draw_label(
            *pts_xy["E"], "E", cx, cy, hx, offset_px=(24, 18), size_px=26, color=EXPLORER_CIRCLE
        )
        cv.draw_label(
            *pts_xy["C"], "C", cx, cy, hx, offset_px=(-26, -24), size_px=26, color=EXPLORER_CIRCLE
        )
        im = cv.finish()
        draw_left_element_panel(
            im,
            [
                {
                    "label": "( E C )",
                    "accent": EXPLORER_CIRCLE,
                    "math_imgs": mj["EC"],
                    "facts": [("POINTS", str(len(on_pts)), EXPLORER_WHITE)],
                }
            ],
            alpha=smoothstep(u / 0.14),
        )
        return im.tobytes()

    if t < c_p3[0]:
        u = _cue_u(t, c_cp)
        sc = smoothstep(u / 0.28)
        cx, cy, hx = -0.75, _lerp(0.0, -0.55, sc), _lerp(4.5, 3.10, sc)
        cv = ExplorerCanvas(w, h, ss=2)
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
            skip_lines={"[ C E ]"},
            skip_circs={"( A D )", "( F A )", "( C E )"},
        )
        li = lines["[ C E ]"]
        cv.draw_ray_line(
            li["p1"], li["p2"], 1.0, cx, cy, hx, EXPLORER_LINE, width_px=2.8, tip_glow=False
        )  # type: ignore[arg-type]
        for cid in ("( A D )", "( F A )", "( C E )"):
            ci = circs[cid]
            cv.draw_circle_static(
                ci["center"], float(ci["r"]), cx, cy, hx, EXPLORER_CIRCLE, width_px=2.8
            )  # type: ignore[arg-type]
        cv.draw_highlight_point(
            *pts_xy["L4"], cx, cy, hx, color=EXPLORER_TEAL, outer_radius_px=11.4
        )
        cv.draw_highlight_point(
            *pts_xy["D5"], cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=11.4
        )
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
        draw_left_element_panel(
            im,
            [
                {
                    "label": "L4",
                    "accent": EXPLORER_TEAL,
                    "sub": "[ C E ] ∩ ( A D )",
                    "math_imgs": mj["L4"],
                },
                {
                    "label": "D5",
                    "accent": EXPLORER_GOLD,
                    "sub": "( F A ) ∩ ( C E )",
                    "math_imgs": mj["D5"],
                },
            ],
            alpha=smoothstep(u / 0.16),
        )
        return im.tobytes()

    # L3_NESTED_RADICALS: construct P3 = [ C L4 ] ∩ ( A D5 )
    u = _cue_u(t, (c_p3[0], nf / FPS))
    sc = smoothstep(u / 0.24)
    cx, cy, hx = _lerp(-0.75, -1.85, sc), _lerp(-0.55, -0.52, sc), 3.10
    p3_xy: tuple[float, float] = _W["p3_xy"]  # type: ignore[assignment]
    p3_r = float(_W["p3_r"])  # type: ignore[arg-type]
    cv = ExplorerCanvas(w, h, ss=2)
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
    p_l3 = smoothstep((u - 0.10) / 0.24)
    p_c3 = smoothstep((u - 0.26) / 0.26)
    if p_l3 > 0.01:
        cv.draw_highlight_segment(
            pts_xy["C"],
            pts_xy["L4"],
            cx,
            cy,
            hx,
            color=EXPLORER_SELECT,
            width_px=8.4,
            marker_radius_px=10.5,
            progress=p_l3,
        )
    if p_c3 > 0.01:
        cv.draw_highlight_segment(
            pts_xy["A"],
            pts_xy["D5"],
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            width_px=8.4,
            marker_radius_px=10.5,
            progress=min(1.0, p_c3 * 2.0),
        )
    if u >= 0.44:
        cv.draw_highlight_point(
            p3_xy[0], p3_xy[1], cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=12.0
        )
    if p_l3 > 0.01:
        cv.draw_ray_line(
            pts_xy["C"],
            pts_xy["L4"],
            p_l3,
            cx,
            cy,
            hx,
            EXPLORER_LINE,
            width_px=2.8,
            tip_glow=p_l3 < 0.99,
        )
    if p_c3 > 0.01:
        cv.draw_ccw_circle(
            pts_xy["A"],
            pts_xy["D5"],
            p_c3,
            cx,
            cy,
            hx,
            EXPLORER_CIRCLE,
            width_px=3.0,
            tip_glow=p_c3 < 0.99,
        )
    cv.draw_point(*pts_xy["A"], cx, cy, hx, radius_px=5.2, ring_px=2.4, is_seed=True)
    for pid in ("C", "L4", "D5"):
        cv.draw_point(*pts_xy[pid], cx, cy, hx, radius_px=5.2, ring_px=2.4)
    if u >= 0.44:
        age = max(0.0, (u - 0.44) * (nf / FPS - c_p3[0]))
        cv.draw_spark_or_point(p3_xy[0], p3_xy[1], age, cx, cy, hx, radius_px=5.6, ring_px=2.6)
        cv.draw_label(
            p3_xy[0],
            p3_xy[1],
            "P3",
            cx,
            cy,
            hx,
            offset_px=(-20, 26),
            size_px=25,
            color=EXPLORER_GOLD,
        )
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
    _ = p3_r
    im = cv.finish()
    draw_left_element_panel(
        im,
        [
            {
                "label": "P3",
                "accent": EXPLORER_GOLD,
                "sub": "[ C L4 ] ∩ ( A D5 )  ·  LEVEL 3",
                "math_imgs": mj["P3"],
                "facts": [("LEVEL 3 CROSSINGS", "~1.72B", EXPLORER_GOLD)],
            }
        ],
        alpha=smoothstep((u - 0.14) / 0.18),
    )
    return im.tobytes()


def _act5_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 5: Pair-first L2 -> L3 (20,503 pairs -> symmetric D2 Big Bang -> elemental split)."""
    fi, nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    data: dict[str, object] = _W["data"]  # type: ignore[assignment]
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]

    c_pairs = _find_cue(act, "L3_PAIRS_FIRST")
    c_bang = _find_cue(act, "L3_SYMMETRIC_BANG")
    c_elem = _find_cue(act, "L3_ELEMENTAL_SPLIT")

    if t < c_bang[0]:
        u = _cue_u(t, c_pairs)
        hx = _lerp(4.4, 5.2, smoothstep(u / 0.25))
        hy = hx * h / w
        px0: np.ndarray = _W["pairs_x0"]  # type: ignore[assignment]
        py0: np.ndarray = _W["pairs_y0"]  # type: ignore[assignment]
        px1: np.ndarray = _W["pairs_x1"]  # type: ignore[assignment]
        py1: np.ndarray = _W["pairs_y1"]  # type: ignore[assignment]
        orb_offsets: np.ndarray = _W["pair_orb_offsets"]  # type: ignore[assignment]
        pair_orbs: list[list[tuple[tuple[float, float], tuple[float, float]]]] = _W["pair_orbs"]  # type: ignore[assignment]
        n_total = len(px0)
        prog = clamp01(u / 0.80)
        target_show = int(round(n_total * (smoothstep(prog) ** 1.35)))
        if prog >= 0.999 or target_show >= n_total:
            orb_idx = len(pair_orbs) - 1
            n_show = n_total
        elif target_show <= 0:
            orb_idx = 0
            n_show = 0
        else:
            orb_idx = int(np.searchsorted(orb_offsets, target_show, side="left"))
            orb_idx = min(orb_idx, len(pair_orbs) - 1)
            n_show = int(orb_offsets[orb_idx])
        buf = np.zeros((h, w), dtype=np.float32)
        if n_show > 0:
            wt = np.ones(n_show, dtype=np.float32)
            accum_segments(
                buf,
                px0[:n_show],
                py0[:n_show],
                px1[:n_show],
                py1[:n_show],
                wt,
                xmin=-hx,
                xmax=hx,
                ymin=-hy,
                ymax=hy,
                reflect_d2=False,
            )
        nz = buf[buf > 0]
        p_hi = max(1.0, float(np.percentile(nz, 99.6))) if nz.size > 0 else 1.0
        val = np.clip(np.log1p(buf * (9.0 / p_hi)) / math.log1p(12.0), 0.0, 1.0) ** 1.25
        rgb = np.empty((h, w, 3), dtype=np.float32)
        rgb[:, :, 0] = BG_RGB[0] + (val**0.82) * 246.0
        rgb[:, :, 1] = BG_RGB[1] + (val**1.08) * 194.0
        rgb[:, :, 2] = BG_RGB[2] + (val**1.85) * 92.0
        base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

        ov = ExplorerCanvas(w, h, ss=2, transparent=True)
        _draw_l2_backdrop(
            ov, data, 0.0, 0.0, hx, line_alpha=44, circ_alpha=40, pt_alpha=0, line_w=1.3, circ_w=1.3
        )
        # Rapid single-segment progression inside the advancing Klein D2 orbit (zero frozen X)
        if 0.01 <= u < 0.80 and n_show < n_total:
            orb = pair_orbs[orb_idx]
            act_k = fi % len(orb)
            for si, (pa, pb) in enumerate(orb):
                if si != act_k:
                    ov.draw_segment(
                        pa, pb, 0.0, 0.0, hx, color=EXPLORER_GOLD, alpha=135, width_px=1.5
                    )
            pa, pb = orb[act_k]
            ov.draw_highlight_segment(
                pa, pb, 0.0, 0.0, hx, color=EXPLORER_GOLD, width_px=4.8, marker_radius_px=6.8
            )
            ov.draw_segment(pa, pb, 0.0, 0.0, hx, color=EXPLORER_GOLD, alpha=245, width_px=2.2)
        for pid, (px, py) in pts_xy.items():
            if pid not in ("A", "B"):
                ov.draw_point(px, py, 0.0, 0.0, hx, radius_px=2.8, ring_px=1.3)
        for sid in ("A", "B"):
            ov.draw_point(*pts_xy[sid], 0.0, 0.0, hx, radius_px=4.2, ring_px=1.9, is_seed=True)
        im = composite_explorer_over_rgb(base, ov.finish())
        draw_tv_overlay(
            im, title="20,503 Pairs to Traverse", kicker="LEVEL 2 → LEVEL 3", title_alpha=1.0
        )
        draw_left_tally(
            im, points=203, lines=10, circles=16, extras=[("PAIRS", f"{n_show:,}", EXPLORER_GOLD)]
        )
        return im.tobytes()

    # L3_ELEMENTAL_SPLIT: registered 1:1 split at half_x = 18.0
    if t >= c_elem[0]:
        eu = _cue_u(t, (c_elem[0], nf / FPS))
        elem: dict[str, np.ndarray] = _W["elem_hx18"]  # type: ignore[assignment]
        r_l = elem["lines_only"]
        r_c = elem["circles_only"]
        r_p = elem["points_only"]
        r_a = elem["combined"]
        # 4 smooth steps: Lines (0.00-0.25) -> Circles (0.25-0.50) -> Points (0.50-0.78) -> Together
        if eu < 0.25:
            lu = clamp01(eu / 0.05)
            rgb = r_a * (1.0 - lu) + r_l * lu if eu < 0.05 else r_l
            title_t, kick_t = "Just Lines", "LEVEL 3  ·  HALF-WIDTH 18.0"
            pt_lbl, l_lbl, c_lbl = "—", f"{len(fc.la):,}", "0"
            extras = [("EXTENT", "INFINITE", EXPLORER_LINE)]
        elif eu < 0.50:
            tu = smoothstep(clamp01((eu - 0.25) / 0.06))
            rgb = r_l * (1.0 - tu) + r_c * tu
            title_t, kick_t = "Just Circles", "LEVEL 3  ·  HALF-WIDTH 18.0"
            pt_lbl, l_lbl, c_lbl = "—", "0", f"{len(fc.ccx):,}"
            extras = [("WALL", "r = 13.5", EXPLORER_CIRCLE)]
        elif eu < 0.78:
            tu = smoothstep(clamp01((eu - 0.50) / 0.06))
            rgb = r_c * (1.0 - tu) + r_p * tu
            title_t, kick_t = "Just Points", "LEVEL 3  ·  HALF-WIDTH 18.0"
            pt_lbl, l_lbl, c_lbl = "~1.72B", "0", "0"
            extras = [("BEYOND 13.5", "8,875,562", EXPLORER_WHITE)]
        else:
            tu = smoothstep(clamp01((eu - 0.78) / 0.06))
            rgb = r_p * (1.0 - tu) + r_a * tu
            title_t, kick_t = "All Layers Together", "LEVEL 3  ·  HALF-WIDTH 18.0"
            pt_lbl, l_lbl, c_lbl = "~1.72B", f"{len(fc.la):,}", f"{len(fc.ccx):,}"
            extras = [("BEYOND 13.5", "8,875,562", EXPLORER_GOLD)]
        im = Image.fromarray(np.clip(rgb, 0.0, 255.0).astype(np.uint8), mode="RGB")
        ov = ExplorerCanvas(w, h, ss=2, transparent=True)
        if 0.25 <= eu < 0.78:
            al_w = int(round(170 * smoothstep(clamp01((eu - 0.27) / 0.05))))
            ov.draw_circle_static(
                (0.0, 0.0), 13.5, 0.0, 0.0, 18.0, color=EXPLORER_GOLD, alpha=al_w, width_px=1.6
            )
        ov.draw_point(-0.5, 0.0, 0.0, 0.0, 18.0, radius_px=1.8, ring_px=0.8, is_seed=True)
        ov.draw_point(0.5, 0.0, 0.0, 0.0, 18.0, radius_px=1.8, ring_px=0.8, is_seed=True)
        im = composite_explorer_over_rgb(im, ov.finish())
        draw_tv_overlay(im, title=title_t, kicker=kick_t, title_alpha=1.0)
        draw_left_tally(im, points=pt_lbl, lines=l_lbl, circles=c_lbl, extras=extras)
        return im.tobytes()

    # L3_SYMMETRIC_BANG: first 40% 2x Explorer D2 quartets -> remaining 60% native C99 bloom + dwell
    u = _cue_u(t, (c_bang[0], c_elem[0]))
    if u < 0.40:
        vu = u / 0.40
        hx = _lerp(5.2, 8.2, smoothstep(vu))
        l_orbs: list[list[int]] = _W["l_orbs"]  # type: ignore[assignment]
        c_beyond: list[list[int]] = _W["c_beyond"]  # type: ignore[assignment]
        n_lo = max(1, int(round(38 * smoothstep(vu))))
        n_co = max(1, int(round(38 * smoothstep(vu))))
        l_sel = l_orbs[:: max(1, len(l_orbs) // 38)][:n_lo]
        c_sel = c_beyond[:: max(1, len(c_beyond) // 38)][:n_co]
        cv = ExplorerCanvas(w, h, ss=2)
        for gi, idxs in enumerate(l_sel):
            is_fr = gi >= n_lo - 2
            for idx in idxs:
                a, b, c = float(fc.lsigs[idx, 0]), float(fc.lsigs[idx, 1]), float(fc.lsigs[idx, 2])
                _draw_line_eq_ray(
                    cv,
                    a,
                    b,
                    c,
                    hx,
                    alpha=235 if is_fr else 102,
                    width_px=2.1 if is_fr else 1.25,
                    tip_glow=is_fr,
                )
        for gi, idxs in enumerate(c_sel):
            is_fr = gi >= n_co - 2
            for idx in idxs:
                cx_i, cy_i, r_i = (
                    float(fc.csigs[idx, 0]),
                    float(fc.csigs[idx, 1]),
                    float(fc.csigs[idx, 2]),
                )
                if is_fr:
                    cv.draw_ccw_circle(
                        (cx_i, cy_i),
                        (cx_i + r_i, cy_i),
                        0.85,
                        0.0,
                        0.0,
                        hx,
                        EXPLORER_CIRCLE,
                        235,
                        2.2,
                    )
                else:
                    cv.draw_circle_static(
                        (cx_i, cy_i), r_i, 0.0, 0.0, hx, EXPLORER_CIRCLE, 100, 1.25
                    )
        _draw_l2_backdrop(
            cv, data, 0.0, 0.0, hx, line_alpha=225, circ_alpha=220, pt_alpha=255, pt_r=3.0
        )
        im = cv.finish()
        n_l_est = 10 + sum(len(x) for x in l_sel)
        n_c_est = 16 + sum(len(x) for x in c_sel)
        draw_tv_overlay(
            im, title="Symmetric Big Bang", kicker="203 POINTS → LEVEL 3", title_alpha=1.0
        )
        draw_left_tally(
            im,
            points=f"{int(round(203 + 53542 * vu)):,}",
            lines=n_l_est,
            circles=n_c_est,
            extras=[("PAIRS", "20,503", EXPLORER_GOLD)],
        )
        return im.tobytes()

    hu = (u - 0.40) / 0.60
    hx = _log_lerp(8.2, 14.8, smoothstep(hu / 0.66))
    l_ord: np.ndarray = _W["l_sym_order"]  # type: ignore[assignment]
    c_ord: np.ndarray = _W["c_sym_order"]  # type: ignore[assignment]
    frac_all = 0.04 + 0.96 * (smoothstep(hu / 0.66) ** 1.4)
    nl = min(len(fc.la), max(160, int(round(len(fc.la) * frac_all))))
    nc = min(len(fc.ccx), max(160, int(round(len(fc.ccx) * frac_all))))
    if hu >= 0.66:
        im = _W["act5_tot148"].copy()  # type: ignore[union-attr]
    else:
        im = render_l3_structures_native(
            fc.la[l_ord[:nl]],
            fc.lb[l_ord[:nl]],
            fc.lc[l_ord[:nl]],
            fc.ccx[c_ord[:nc]],
            fc.ccy[c_ord[:nc]],
            fc.ccr[c_ord[:nc]],
            cx=0.0,
            cy=0.0,
            half_x=hx,
            w=w,
            h=h,
            mode="combined",
            l_gain=1.05,
            c_gain=1.12,
            gamma=1.82,
        )
    ov = ExplorerCanvas(w, h, ss=2, transparent=True)
    ov.draw_point(-0.5, 0.0, 0.0, 0.0, hx, radius_px=2.0, ring_px=0.9, is_seed=True)
    ov.draw_point(0.5, 0.0, 0.0, 0.0, hx, radius_px=2.0, ring_px=0.9, is_seed=True)
    im = composite_explorer_over_rgb(im, ov.finish())
    draw_tv_overlay(im, title="Symmetric Big Bang", kicker="LEVEL 3  ·  EXPLOSION", title_alpha=1.0)
    draw_left_tally(
        im,
        points="~1.72B" if hu >= 0.66 else f"{int(round(53745 + 1.72e9 * ((hu / 0.66) ** 3))):,}",
        lines=nl,
        circles=nc,
        extras=[("PAIRS", "20,503", EXPLORER_GOLD)],
    )
    return im.tobytes()


def _act6_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 6: Bounds (13.5) -> Linear Oort pullback -> Log 30.36M Full-Universe Sky-Map."""
    fi, nf, _act = task
    u = fi / max(1, nf - 1)
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    pc_cache: dict[str, np.ndarray] | None = _W.get("pc_cache")  # type: ignore[assignment]
    oort: dict[str, np.ndarray] = _W["oort_cloud"]  # type: ignore[assignment]

    if u < 0.34:
        hx = 15.0
        im = _W["act6_base150"].copy()  # type: ignore[union-attr]
        ov = ExplorerCanvas(w, h, ss=2, transparent=True)
        rings = ((0.5, 0.04), (1.5, 0.10), (4.5, 0.16), (13.5, 0.22))
        for r_val, t0 in rings:
            if u >= t0:
                al = int(round(210 * smoothstep((u - t0) / 0.05)))
                ov.draw_circle_static(
                    (0.0, 0.0), r_val, 0.0, 0.0, hx, color=EXPLORER_GOLD, alpha=al, width_px=1.8
                )
        for r0, r1, ang_deg, lbl, off_xy, sz, t0 in (
            (0.5, 2.85, 138.0, "L0 · 0.5", (-44, -14), 19, 0.06),
            (1.5, 2.95, 52.5, "L1 · 1.5", (16, -14), 19, 0.12),
        ):
            if u >= t0:
                al = int(round(220 * smoothstep((u - t0) / 0.05)))
                ang = math.radians(ang_deg)
                p0 = (r0 * math.cos(ang), r0 * math.sin(ang))
                p1 = (r1 * math.cos(ang), r1 * math.sin(ang))
                ov.draw_segment(p0, p1, 0.0, 0.0, hx, color=EXPLORER_GOLD, alpha=al, width_px=1.4)
                ov.draw_label(
                    *p1,
                    lbl,
                    0.0,
                    0.0,
                    hx,
                    offset_px=off_xy,
                    size_px=sz,
                    color=EXPLORER_GOLD,
                    alpha=al,
                )
        for r_val, lbl, ang_deg, off_xy, t0 in (
            (4.5, "L2 · 4.5", -10.0, (54, 0), 0.19),
            (13.5, "L3 · 13.5", -8.0, (-64, 0), 0.25),
        ):
            if u >= t0:
                al = int(round(230 * smoothstep((u - t0) / 0.05)))
                ang = math.radians(ang_deg)
                ov.draw_label(
                    r_val * math.cos(ang),
                    r_val * math.sin(ang),
                    lbl,
                    0.0,
                    0.0,
                    hx,
                    offset_px=off_xy,
                    size_px=20,
                    color=EXPLORER_GOLD,
                    alpha=al,
                )
        im = composite_explorer_over_rgb(im, ov.finish())
        extras: list[tuple[str, str, tuple[int, int, int]]] = []
        if u >= 0.22:
            extras.append(("CIRCLE REACH", "13.5", EXPLORER_CIRCLE))
        title_t, kick_t = "Circle Bounds", "50,281 UNIQUE CURVES"
    elif u < 0.66 and pc_cache is not None:
        # Stage 1: Linear deep-space pullback (hx: 18 -> 95 -> 2,500) revealing Oort cloud
        p_lin = smoothstep(clamp01((u - 0.34) / 0.28))
        hx_lin = _log_lerp(18.0, 2500.0, p_lin)
        im = render_deep_space_and_log_universe_frame(
            fc, pc_cache, hx_lin=hx_lin, u_log_morph=0.0, w=w, h=h, show_frontier=False
        )
        extras = [
            ("CIRCLE REACH", "13.5", EXPLORER_CIRCLE),
            ("EXTERIOR LL", "8,875,562", EXPLORER_WHITE),
            ("HALF-WIDTH", f"{int(round(hx_lin)):,}", EXPLORER_GOLD),
        ]
        title_t, kick_t = "Oort Cloud", "DEEP SPACE  ·  LINEAR SCALE"
    elif pc_cache is not None:
        # Stage 2: Smooth radial morph -> Angle-preserving Log 30.36M Full-Universe Sky-Map
        p_m = smoothstep(clamp01((u - 0.66) / 0.16))
        im = render_deep_space_and_log_universe_frame(
            fc, pc_cache, hx_lin=2500.0, u_log_morph=p_m, w=w, h=h, show_frontier=True
        )
        extras = [
            ("CIRCLE REACH", "13.5", EXPLORER_CIRCLE),
            ("TOTAL REACH", "30.36M", EXPLORER_LINE),
            ("FRONTIER STARS", "4", EXPLORER_GOLD),
        ]
        title_t, kick_t = "Log Universe Map", "8 ORDERS OF MAGNITUDE"
    else:
        z_u = smoothstep(clamp01((u - 0.34) / 0.52))
        hx = _log_lerp(15.0, 56_000_000.0, z_u)
        im = render_oort_cloud_frame(
            fc, oort, hx, w, h, show_stars=True, show_rings=True, show_frontier=True
        )
        extras = [
            ("CIRCLE REACH", "13.5", EXPLORER_CIRCLE),
            ("TOTAL REACH", "30.36M", EXPLORER_LINE),
        ]
        title_t, kick_t = "Bounds & Total Reach", "50,281 UNIQUE CURVES"

    draw_tv_overlay(im, title=title_t, kicker=kick_t, title_alpha=1.0)
    draw_left_tally(
        im,
        points="~1.72B",
        lines=len(fc.lsigs),
        circles=len(fc.csigs),
        y_top_720=126,
        extras=extras or None,
    )
    return im.tobytes()


def _open_act_video_writer(out_mp4: Path, w: int, h: int) -> tuple[subprocess.Popen[bytes], object]:
    """Open canonical closed-GOP video-only FFmpeg writer for one cacheable act segment."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    level = "5.1" if (w >= 2560 or h >= 1440) else "4.1"
    maxrate = "16M" if level == "5.1" else "10M"
    bufsize = "32M" if level == "5.1" else "20M"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-vf",
        "setsar=1:1,format=yuv420p",
        "-vsync",
        "cfr",
        "-r",
        "30",
        "-video_track_timescale",
        "15360",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-profile:v",
        "high",
        "-level:v",
        level,
        "-crf",
        "18",
        "-maxrate",
        maxrate,
        "-bufsize",
        bufsize,
        "-g",
        "60",
        "-keyint_min",
        "60",
        "-sc_threshold",
        "0",
        "-bf",
        "2",
        "-flags",
        "+cgop",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-an",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    return proc, proc.stdin


def _concat_acts_and_mux(seg_mp4s: list[Path], out_mp4: Path) -> None:
    """Losslessly concatenate closed-GOP act segments and mux episode AAC audio."""
    missing = [p for p in seg_mp4s if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing act segment(s) for mux: {missing}")
    concat_txt = SEG_DIR / "concat_list_series.txt"
    concat_txt.write_text(
        "".join(f"file '{p.resolve()}'\n" for p in seg_mp4s),
        encoding="utf-8",
    )
    if WAV_PATH.is_file() and (
        not M4A_PATH.is_file() or WAV_PATH.stat().st_mtime >= M4A_PATH.stat().st_mtime
    ):
        audio_path = WAV_PATH
        audio_args = ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"]
    elif M4A_PATH.is_file():
        audio_path = M4A_PATH
        audio_args = ["-c:a", "copy"]
    else:
        raise FileNotFoundError(f"Missing episode audio: neither {WAV_PATH} nor {M4A_PATH} found.")
    tmp_mp4 = out_mp4.with_name(f".{out_mp4.stem}.tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_txt),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        *audio_args,
        "-shortest",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tmp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg concat/mux failed: {res.stderr[-800:]}")
    tmp_mp4.replace(out_mp4)


def _open_mux_writer(out_mp4: Path, w: int, h: int) -> tuple[subprocess.Popen[bytes], object]:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    level = "5.1" if (w >= 2560 or h >= 1440) else "4.1"
    maxrate = "16M" if level == "5.1" else "10M"
    bufsize = "32M" if level == "5.1" else "20M"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(WAV_PATH),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        "setsar=1:1,format=yuv420p",
        "-vsync",
        "cfr",
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-profile:v",
        "high",
        "-level:v",
        level,
        "-crf",
        "18",
        "-maxrate",
        maxrate,
        "-bufsize",
        bufsize,
        "-g",
        "60",
        "-keyint_min",
        "60",
        "-sc_threshold",
        "0",
        "-bf",
        "2",
        "-flags",
        "+cgop",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    return proc, proc.stdin


def _fmt_mmss(sec: float) -> str:
    total = int(round(sec))
    mm, ss = divmod(total, 60)
    return f"{mm}:{ss:02d}"


def _promote_thumbnail_and_youtube_json(
    fc: FabricContext, data: dict[str, object], tl: dict[str, object]
) -> None:
    """Build clean 2D galaxy thumbnail (< 2 MiB) and update youtube.json in place."""
    tw_hi, th_hi = 2560, 1440
    tw, th = 1280, 720
    hx_thumb = 3.8
    base_hi = render_l3_structures_native(
        fc.la,
        fc.lb,
        fc.lc,
        fc.ccx,
        fc.ccy,
        fc.ccr,
        cx=0.0,
        cy=0.0,
        half_x=hx_thumb,
        w=tw_hi,
        h=th_hi,
        mode="combined",
        l_gain=1.12,
        c_gain=1.18,
        gamma=1.72,
    )
    l1_pts: dict[str, tuple[float, float]] = data["l1_pts"]  # type: ignore[assignment]
    ov_hi = ExplorerCanvas(tw_hi, th_hi, ss=2, transparent=True)
    for sid, off in (("A", (-22, 24)), ("B", (22, 24))):
        px, py = l1_pts[sid]
        ov_hi.draw_point(px, py, 0.0, 0.0, hx_thumb, radius_px=5.2, ring_px=2.4, is_seed=True)
        ov_hi.draw_label(
            px, py, sid, 0.0, 0.0, hx_thumb, offset_px=off, size_px=26, color=EXPLORER_SEED
        )
    comp_hi = composite_explorer_over_rgb(base_hi, ov_hi.finish())
    base = comp_hi.resize((tw, th), Image.Resampling.LANCZOS).convert("RGBA")

    # Subtle top-left obsidian scrim fading cleanly so center seeds & bottom stay unobstructed
    scrim = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(235):
        fy = (1.0 - y / 235.0) ** 1.45
        al = int(round(205 * fy))
        sd.line([(0, y), (tw, y)], fill=(*BG_RGB, al))
    tx_ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx_ov)
    f_kick = _load_font(22, bold=True)
    f_title = _load_font(58, bold=True)
    f_sub = _load_font(24, bold=True)
    td.text((56, 38), "GEOMETOR LEVELS  ·  EPISODE 1", fill=(*EXPLORER_LINE, 250), font=f_kick)
    td.text((56, 70), "FROM TWO POINTS", fill=(*EXPLORER_WHITE, 255), font=f_title)
    td.text((56, 142), "2 → 6 → 203 → 1.72B Crossings", fill=(*EXPLORER_GOLD, 250), font=f_sub)

    thumb_img = Image.alpha_composite(Image.alpha_composite(base, scrim), tx_ov).convert("RGB")
    thumb_png = _EP_DIR / f"{SLUG}_thumb.png"
    thumb_img.save(thumb_png, optimize=True)
    if thumb_png.stat().st_size >= 2 * 1024 * 1024:
        thumb_img.save(thumb_png, optimize=True, compress_level=9)
    if thumb_png.stat().st_size >= 2 * 1024 * 1024:
        thumb_img.quantize(colors=256).convert("RGB").save(
            thumb_png, optimize=True, compress_level=9
        )
    if thumb_png.stat().st_size >= 2 * 1024 * 1024:
        raise RuntimeError(f"Thumbnail exceeds 2 MiB: {thumb_png.stat().st_size} bytes")

    stale_jpg = _EP_DIR / f"{SLUG}_thumb.jpg"
    if stale_jpg.exists():
        stale_jpg.unlink()
    print(f"Wrote thumbnail: {thumb_png.name} ({thumb_png.stat().st_size / 1024:.1f} KB)")

    # Update youtube.json IN PLACE so uploads, history, and version are preserved
    yt_path = _EP_DIR / "youtube.json"
    yt = json.loads(yt_path.read_text(encoding="utf-8")) if yt_path.exists() else {}
    acts_by_id = {str(a["id"]): a for a in tl["acts"]}  # type: ignore[union-attr]
    l0_start = (
        float(acts_by_id["act1_overture_unbuild"]["start_sec"])
        + _find_cue(acts_by_id["act1_overture_unbuild"], "OVERTURE_KF09_COLLAPSE_AB")[0]
    )
    chapters = [
        "0:00 Inside Level 3 — 50,281 Curves & 1.72B Crossings",
        f"{_fmt_mmss(l0_start)} Level 0 — It Starts With Two Points",
        f"{_fmt_mmss(float(acts_by_id['act2_l0_to_l1']['start_sec']))}"
        " Level 1 — One Pair & The Vesica Piscis",
        f"{_fmt_mmss(float(acts_by_id['act3_l1_to_l2']['start_sec']))}"
        " Level 2 — 15 Pairs & 203 Points",
        f"{_fmt_mmss(float(acts_by_id['act4_symbolic_model']['start_sec']))}"
        " Exact Symbolic Model & Nested Radicals",
        f"{_fmt_mmss(float(acts_by_id['act5_l2_to_l3']['start_sec']))}"
        " Level 3 — 20,503 Pairs & Symmetric Big Bang",
        f"{_fmt_mmss(float(acts_by_id['act6_bounds_reach']['start_sec']))}"
        " Bounds (13.5) & Total Reach (30.36M)",
    ]
    yt["title"] = "GEOMETOR Levels — Ep 1: From Two Points to Level 3"
    yt["channel"] = "@geometor"
    yt["categoryId"] = "27"
    yt["privacyStatus"] = "unlisted"
    yt["episode"] = 1
    yt["video_file"] = f"{SLUG}_1440p.mp4"
    yt["thumbnail_file"] = thumb_png.name
    yt["files"] = {
        "wide_1080p_mp4": f"{SLUG}_1440p.mp4",
        "thumbnail": thumb_png.name,
        "thumbnail_16x9_png": thumb_png.name,
    }
    yt["duration_sec"] = round(float(tl["total_duration_sec"]), 3)  # type: ignore[arg-type]
    yt["resolution"] = "2560x1440"
    yt["fps"] = 30
    yt["chapters"] = chapters
    yt["tags"] = [
        "GEOMETOR",
        "Euclidean geometry",
        "Vesica Piscis",
        "universal construction",
        "Level 3",
        "symbolic geometry",
        "straightedge and compass",
    ]
    yt["description"] = build_episode_youtube_description(
        ep_num=1,
        description_intro=(
            "Start with two green seed points, A and B. Apply one unchanging rule — the line "
            "and two circles on every unordered pair of points — and watch 2 points become 6, "
            "then 203, then 50,281 curves weaving over 1.72 billion exact crossings, with all "
            "32,719 circles bounded inside 13.5 while nearly-parallel lines reach past 30.36 "
            "million units."
        ),
        chapters=chapters,
        playlist_id="PLfJeqyhODE3s",
    )
    yt["playlist_id"] = "PLfJeqyhODE3s"
    yt["status"] = "master_ready"
    yt_path.write_text(json.dumps(yt, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {yt_path.name} in place (preserved version={yt.get('version')})")


def main() -> None:
    """Render unified frame-by-frame Episode 1 synced to ``timeline.json``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", choices=("720p", "1440p"), default="720p")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--preview-unbuild", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="Worker count (0 = sched_getaffinity)")
    ap.add_argument(
        "--only-acts",
        type=str,
        default="",
        help="Optional comma-separated 1-based act numbers (e.g. '5,6') for cached act renders",
    )
    ap.add_argument(
        "--mux-only",
        action="store_true",
        help="Losslessly concatenate cached act_01..06_<res>.mp4 with audio + master contact",
    )
    args = ap.parse_args()

    w, h = (1280, 720) if args.res == "720p" else (2560, 1440)
    nw = args.workers if args.workers > 0 else worker_count(64)
    selected_acts: set[int] | None = None
    if args.only_acts.strip():
        selected_acts = {int(tok.strip()) for tok in args.only_acts.split(",") if tok.strip()}
    tl = json.loads(TL_PATH.read_text(encoding="utf-8"))
    acts = {str(a["id"]): a for a in tl["acts"]}
    SEG_DIR.mkdir(parents=True, exist_ok=True)

    if args.preview_unbuild:
        act1 = acts["act1_overture_unbuild"]
        nf1 = int(act1["n_frames"])
        t_k9 = _find_cue(act1, "OVERTURE_KF09_COLLAPSE_AB")[0]
        f_start = max(0, int(round((t_k9 - 0.25) * FPS)))
        f_end = min(nf1 - 1, int(round((t_k9 + 2.40) * FPS)))
        snap_idxs = tuple(
            min(nf1 - 1, max(f_start, int(round((t_k9 + dt_s) * FPS))))
            for dt_s in (-0.10, 0.45, 0.92, 1.25, 1.58, 2.10)
        )
        snap_set = set(snap_idxs)
        prev_mp4 = SEG_DIR / f"preview_act1_unbuild_{args.res}.mp4"
        prev_png = SEG_DIR / f"preview_act1_unbuild_contact_{args.res}.png"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(prev_mp4),
        ]
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        snaps: dict[int, Image.Image] = {}
        tasks = [(fi, nf1, act1) for fi in range(f_start, f_end + 1)]
        with mp.Pool(
            processes=nw,
            initializer=_init_worker,
            initargs=(w, h, {}, None, None, None, None),
        ) as pool:
            for offset, raw in enumerate(pool.imap(_act1_frame, tasks, chunksize=4)):
                fi = f_start + offset
                proc.stdin.write(raw)
                if fi in snap_set:
                    snaps[fi] = Image.frombytes("RGB", (w, h), raw)
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"FFmpeg preview failed: {err[-800:]}")
        save_contact_sheet_from_frames(
            [(f"dt={idx / FPS - t_k9:+.2f}s", snaps[idx]) for idx in snap_idxs if idx in snaps],
            prev_png,
        )
        mb = prev_mp4.stat().st_size / (1024 * 1024)
        print(
            f"PREVIEW DONE {prev_mp4.name} ({mb:.2f} MB) -> {prev_png.name} "
            f"in {time.perf_counter() - t0:.1f}s"
        )
        return

    out_mp4 = (
        _EP_DIR / f"{SLUG}_1440p.mp4"
        if args.promote and args.res == "1440p"
        else _EP_DIR / f"{SLUG}_{args.res}.mp4"
    )
    act_mp4s = [SEG_DIR / f"act_{ai:02d}_{args.res}.mp4" for ai in range(1, 7)]
    contact_master = _EP_DIR / f"{SLUG}_contact.png"

    if args.mux_only:
        t_mx = time.perf_counter()
        _concat_acts_and_mux(act_mp4s, out_mp4)
        build_episode_master_contact_sheet(out_mp4, TL_PATH, contact_master)
        print(f"Wrote master beat contact sheet: {contact_master.name}")
        if args.promote and args.res == "1440p":
            fc_main = get_fabric_context()
            data_main = _extract_l2_data()
            _promote_thumbnail_and_youtube_json(fc_main, data_main, tl)
        mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"MUX DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_mx:.1f}s")
        return

    # Pre-cache MathJax, discovery bundles, outer-union star clouds & C99 bases before Pool fork
    t_pre = time.perf_counter()
    data_main = _extract_l2_data()
    mj_cache = _precache_mathjax(data_main, w / 1280.0)
    fc_main = get_fabric_context()
    need_act1 = selected_acts is None or (1 in selected_acts)
    need_act5 = selected_acts is None or (5 in selected_acts)
    need_act6 = selected_acts is None or (6 in selected_acts)

    open_bundle = load_opening_discovery_bundle(fc_main) if need_act1 else None
    oort_cloud = ensure_oort_cloud_cache(fc_main) if need_act6 else None
    pc_cache = None
    elem_hx18 = None
    if need_act5 or need_act6:
        t_pc = time.perf_counter()
        pc_cache = ensure_point_cloud_cache(fc_main, w, h)
        print(
            f"Loaded/built OpenMP point-cloud cache ({w}x{h}) "
            f"in {time.perf_counter() - t_pc:.1f}s"
        )
    if need_act5 and pc_cache is not None:
        elem_hx18 = {
            m: render_c99_elemental_hx18(fc_main, pc_cache, m, w, h)  # type: ignore[arg-type]
            for m in ("lines_only", "circles_only", "points_only", "combined")
        }
    star_clouds = None
    if need_act1:
        asp = h / w
        u1_x, u1_y = solve_intersections_xy_in_box(
            fc_main,
            0.186 - 0.125 * 1.03,
            0.208 + 0.125 * 1.03,
            1.045 - 0.125 * asp * 1.03,
            1.060 + 0.125 * asp * 1.03,
        )
        u2_x, u2_y = solve_intersections_xy_in_box(
            fc_main,
            0.462 - 0.300 * 1.03,
            0.504 + 0.300 * 1.03,
            0.142 - 0.300 * asp * 1.03,
            0.166 + 0.300 * asp * 1.03,
        )
        u3_x, u3_y = solve_intersections_xy_in_box(
            fc_main,
            -0.365 * 1.03,
            0.365 * 1.03,
            1.022 - 0.365 * asp * 1.03,
            1.064 + 0.365 * asp * 1.03,
        )
        max_pts = max(len(u1_x), len(u2_x), len(u3_x), 1)
        wt_ones = np.ones(max_pts, dtype=np.float32)
        star_clouds = (
            (u1_x, u1_y, wt_ones),
            (u2_x, u2_y, wt_ones),
            (u3_x, u3_y, wt_ones),
        )
        print(
            f"Pre-solved Act 1 star clouds: KF01={len(u1_x):,}, KF02={len(u2_x):,}, "
            f"KF03={len(u3_x):,} in {time.perf_counter() - t_pre:.1f}s"
        )
    act5_tot148 = None
    if need_act5:
        l_orbs_main = _group_d2_line_orbits(fc_main.lsigs)
        c_orbs_main = _group_d2_circle_orbits(fc_main.csigs)
        l_sym_main = np.asarray([idx for idxs in l_orbs_main for idx in idxs], dtype=np.int32)
        c_sym_main = np.asarray([idx for idxs in c_orbs_main for idx in idxs], dtype=np.int32)
        act5_tot148 = render_l3_structures_native(
            fc_main.la[l_sym_main],
            fc_main.lb[l_sym_main],
            fc_main.lc[l_sym_main],
            fc_main.ccx[c_sym_main],
            fc_main.ccy[c_sym_main],
            fc_main.ccr[c_sym_main],
            cx=0.0,
            cy=0.0,
            half_x=14.8,
            w=w,
            h=h,
            mode="combined",
            l_gain=1.05,
            c_gain=1.12,
            gamma=1.82,
        )
    act6_base150 = None
    if need_act6:
        act6_base150 = render_l3_structures_native(
            fc_main.la,
            fc_main.lb,
            fc_main.lc,
            fc_main.ccx,
            fc_main.ccy,
            fc_main.ccr,
            cx=0.0,
            cy=0.0,
            half_x=15.0,
            w=w,
            h=h,
            mode="combined",
            l_gain=1.05,
            c_gain=1.15,
            gamma=1.82,
        )
    target_label = f"acts={sorted(selected_acts)}" if selected_acts is not None else out_mp4.name
    print(f"Pre-cached assets for {w}x{h}; rendering with {nw} workers -> {target_label}")

    act_plan = [
        ("act1_overture_unbuild", _act1_frame),
        ("act2_l0_to_l1", _act2_frame),
        ("act3_l1_to_l2", _act3_frame),
        ("act4_symbolic_model", _act4_frame),
        ("act5_l2_to_l3", _act5_frame),
        ("act6_bounds_reach", _act6_frame),
    ]

    t_all = time.perf_counter()
    target_acts = sorted(selected_acts) if selected_acts is not None else list(range(1, 7))
    with mp.Pool(
        processes=nw,
        initializer=_init_worker,
        initargs=(
            w,
            h,
            mj_cache,
            act5_tot148,
            act6_base150,
            open_bundle,
            star_clouds,
            oort_cloud,
            pc_cache,
            elem_hx18,
        ),
    ) as pool:
        for ai in target_acts:
            aid, fn = act_plan[ai - 1]
            act = acts[aid]
            nf = int(act["n_frames"])
            t0 = time.perf_counter()
            seg_mp4 = SEG_DIR / f"act_{ai:02d}_{args.res}.mp4"
            tmp_seg = seg_mp4.with_name(f".{seg_mp4.stem}.tmp.mp4")
            proc, stdin = _open_act_video_writer(tmp_seg, w, h)
            beats = compute_act_beat_frames(act, fps=FPS)
            c_idxs = [fi for fi, _ in beats]
            c_labels = {fi: lbl for fi, lbl in beats}
            c_set = set(c_idxs)
            snaps: dict[int, Image.Image] = {}
            tasks = [(fi, nf, act) for fi in range(nf)]
            try:
                for fi, raw in enumerate(pool.imap(fn, tasks, chunksize=4)):
                    stdin.write(raw)
                    if fi in c_set and fi not in snaps:
                        snaps[fi] = Image.frombytes("RGB", (w, h), raw)
            except BaseException:
                stdin.close()
                proc.wait()
                tmp_seg.unlink(missing_ok=True)
                raise
            stdin.close()
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                tmp_seg.unlink(missing_ok=True)
                raise RuntimeError(f"FFmpeg failed for act {ai} (rc={rc}): {err[-800:]}")
            tmp_seg.replace(seg_mp4)
            c_png = SEG_DIR / f"act_{ai:02d}_contact_{args.res}.png"
            save_contact_sheet_from_frames(
                [(c_labels[idx], snaps[idx]) for idx in c_idxs if idx in snaps],
                c_png,
                header_bar=True,
            )
            seg_mb = seg_mp4.stat().st_size / (1024 * 1024)
            print(
                f"  Act {ai} {aid} ({nf}f, {seg_mb:.2f} MB, {len(c_idxs)} beats): "
                f"{time.perf_counter() - t0:.1f}s -> {seg_mp4.name}, {c_png.name}"
            )

    if selected_acts is not None:
        print(f"ACTS {target_acts} DONE in {time.perf_counter() - t_all:.1f}s")
        return

    _concat_acts_and_mux(act_mp4s, out_mp4)
    build_episode_master_contact_sheet(out_mp4, TL_PATH, contact_master)
    print(f"Wrote master beat contact sheet: {contact_master.name}")
    if args.promote and args.res == "1440p":
        _promote_thumbnail_and_youtube_json(fc_main, data_main, tl)

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
