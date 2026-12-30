"""Render Episode 4 ('The Regulars') — 13 native 1280x720 storyboard keyframes.

Single-process deterministic renderer using ONLY real Euclidean geometry from
``build_level(1..2)``, ``runs/l3_structures_sigs.npz``,
``demos/export_l3_discoveries_svgs.py``, and ``common/fabric_render.py``.
ZERO synthetic ``cos/sin`` polygons: every polygon vertex is computed strictly
from real model points, real line-circle intersections, or real tangent-line
intersections. Zero Gaussian point blur, zero TTS/MP4.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_SERIES_ROOT = Path(__file__).resolve().parents[2]
_COMMON_DIR = _SERIES_ROOT / "common"
_REPO_ROOT = _SERIES_ROOT.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_DEMOS_DIR = _REPO_ROOT / "demos"
for _p in (_COMMON_DIR, _SRC_DIR, _DEMOS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from explorer_render import (  # noqa: E402
    EXPLORER_AMBER,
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
    get_fabric_context,
    render_c99_dual_fabric,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from series_common import save_contact_sheet_from_frames  # noqa: E402

from export_l3_discoveries_svgs import (  # type: ignore[import-not-found]  # noqa: E402
    _load_context,
    _trace_l2_ancestors,
)
from geometor.levels import build_level  # noqa: E402

W, H = 1280, 720
OUT_DIR = Path(__file__).resolve().parents[1] / "storyboard"
WAVE_DIR = _REPO_ROOT / "runs" / "runpod_l3_waves"
PHI = (1.0 + math.sqrt(5.0)) / 2.0
C36 = PHI / 2.0
C72 = 1.0 / (2.0 * PHI)


# ---------------------------------------------------------------------------
# Exact real-intersection polygon helpers (ZERO synthetic cos/sin polygons!)
# ---------------------------------------------------------------------------


def _norm_lsigs(lsigs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit-normal ``(a, b, c)`` arrays for all Level-3 lines."""
    nm = np.hypot(lsigs[:, 0], lsigs[:, 1])
    nm = np.where(nm > 1e-15, nm, 1.0)
    return lsigs[:, 0] / nm, lsigs[:, 1] / nm, lsigs[:, 2] / nm


def _line_from_abc(a: float, b: float, c: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return two distinct points on normalized line ``ax + by + c = 0``."""
    p0 = (-a * c, -b * c)
    return p0, (p0[0] - b, p0[1] + a)


def _intersect_two_lines(
    l1: tuple[float, float, float],
    l2: tuple[float, float, float],
) -> tuple[float, float] | None:
    """Intersect two lines ``a1*x + b1*y + c1 = 0`` and ``a2*x + b2*y + c2 = 0``."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-12:
        return None
    return ((b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det)


def _angle_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _real_inscribed_ngon(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    n: int,
    *,
    preferred_phase_deg: float | None = None,
    tol_deg: float = 1e-4,
) -> tuple[list[tuple[float, float]], list[int]]:
    """Extract an exact inscribed regular n-gon strictly from L3 line-circle crossings."""
    ds = la * cx + lb * cy + lc
    sec = np.flatnonzero(np.abs(ds) < r - 1e-9)
    a_s, b_s, d_s = la[sec], lb[sec], ds[sec]
    h = np.sqrt(np.maximum(0.0, r * r - d_s * d_s))
    px = cx - a_s * d_s
    py = cy - b_s * d_s

    cand_ang: list[float] = []
    cand_xy: list[tuple[float, float]] = []
    cand_lid: list[int] = []
    for sgn in (1.0, -1.0):
        vx = px - sgn * h * b_s
        vy = py + sgn * h * a_s
        angs = np.degrees(np.arctan2(vy - cy, vx - cx)) % 360.0
        for i in range(len(sec)):
            cand_ang.append(float(angs[i]))
            cand_xy.append((float(vx[i]), float(vy[i])))
            cand_lid.append(int(sec[i]))

    arr_a = np.asarray(cand_ang, dtype=np.float64)
    step = 360.0 / n
    order = np.argsort(arr_a)
    starts: list[float] = []
    if preferred_phase_deg is not None:
        starts.append(preferred_phase_deg % step)
    for idx in order:
        ang = float(arr_a[idx]) % step
        if all(_angle_diff_deg(ang, s) > 1e-3 for s in starts):
            starts.append(ang)

    for start in starts:
        verts: list[tuple[float, float]] = []
        used_lids: list[int] = []
        seen_lids: set[int] = set()
        ok = True
        for k in range(n):
            tgt = (start + k * step) % 360.0
            diffs = np.abs(((arr_a - tgt + 180.0) % 360.0) - 180.0)
            bi = int(np.argmin(diffs))
            if float(diffs[bi]) > tol_deg:
                ok = False
                break
            verts.append(cand_xy[bi])
            lid = cand_lid[bi]
            if lid not in seen_lids:
                seen_lids.add(lid)
                used_lids.append(lid)
        if ok:
            # Verify vertices actually lie on circle to floating precision
            max_err = max(abs(math.hypot(x - cx, y - cy) - r) for x, y in verts)
            if max_err < 1e-9:
                return verts, used_lids
    raise RuntimeError(f"Could not find real inscribed {n}-gon on ({cx:.4f}, {cy:.4f}, r={r:.4f})")


def _minimal_cutting_lines_for_verts(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    verts: list[tuple[float, float]],
) -> list[int]:
    """Select the minimal greedy set of real L3 lines covering all ``verts``."""
    v_arr = np.asarray(verts, dtype=np.float64)
    # Distance matrix (n_lines, n_verts) — restrict to lines hitting >= 1 vertex
    hits_any = np.zeros(len(la), dtype=bool)
    for vx, vy in verts:
        hits_any |= np.abs(la * vx + lb * vy + lc) < 1e-9
    cand = np.flatnonzero(hits_any)
    cover = (
        np.abs(
            la[cand, None] * v_arr[None, :, 0] + lb[cand, None] * v_arr[None, :, 1] + lc[cand, None]
        )
        < 1e-9
    )

    uncovered = np.ones(len(verts), dtype=bool)
    chosen: list[int] = []
    while np.any(uncovered):
        counts = (cover & uncovered[None, :]).sum(axis=1)
        best = int(np.argmax(counts))
        if counts[best] == 0:
            break
        chosen.append(int(cand[best]))
        uncovered &= ~cover[best]
    return chosen


def _real_circumscribed_ngon(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    n: int,
    *,
    preferred_phase_deg: float | None = 0.0,
    tol_deg: float = 1e-4,
) -> tuple[list[tuple[float, float]], list[int], list[int]]:
    """Extract an exact circumscribed regular n-gon strictly from real L3 tangent lines."""
    dists = np.abs(la * cx + lb * cy + lc)
    thits = np.flatnonzero(np.abs(dists - r) < 1e-9)
    cs = la[thits] * cx + lb[thits] * cy + lc[thits]
    tangs = np.degrees(np.arctan2(-lb[thits] * cs, -la[thits] * cs)) % 360.0
    step = 360.0 / n

    starts: list[float] = []
    if preferred_phase_deg is not None:
        starts.append(preferred_phase_deg % step)
    for ang in sorted(float(t) % step for t in tangs):
        if all(_angle_diff_deg(ang, s) > 1e-3 for s in starts):
            starts.append(ang)

    for start in starts:
        chosen_lids: list[int] = []
        ok = True
        for k in range(n):
            tgt = (start + k * step) % 360.0
            diffs = np.abs(((tangs - tgt + 180.0) % 360.0) - 180.0)
            bi = int(np.argmin(diffs))
            if float(diffs[bi]) > tol_deg:
                ok = False
                break
            chosen_lids.append(int(thits[bi]))
        if not ok:
            continue
        verts: list[tuple[float, float]] = []
        for k in range(n):
            l1 = chosen_lids[k]
            l2 = chosen_lids[(k + 1) % n]
            pt = _intersect_two_lines(
                (float(la[l1]), float(lb[l1]), float(lc[l1])),
                (float(la[l2]), float(lb[l2]), float(lc[l2])),
            )
            if pt is None:
                ok = False
                break
            verts.append(pt)
        if ok and len(verts) == n:
            return verts, chosen_lids, [int(t) for t in thits]
    raise RuntimeError(
        f"Could not find real circumscribed {n}-gon on ({cx:.4f}, {cy:.4f}, r={r:.4f})"
    )


def _real_axial_pentagons_and_decagons(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> tuple[
    list[tuple[int, list[tuple[float, float]]]], list[tuple[int, list[tuple[float, float]]]]
]:
    """Find all 96 axial pentagons & 4 decagons strictly via real axial line-circle cuts."""
    vert_mask = np.abs(lb) < 1e-10
    horiz_mask = np.abs(la) < 1e-10
    vert_x = np.sort(-lc[vert_mask] / la[vert_mask])
    horiz_y = np.sort(-lc[horiz_mask] / lb[horiz_mask])

    def _snap_vx(target: float) -> float | None:
        idx = int(np.searchsorted(vert_x, target))
        best = None
        best_d = 1e-9
        for j in (idx - 1, idx):
            if 0 <= j < len(vert_x):
                d = abs(float(vert_x[j]) - target)
                if d < best_d:
                    best_d = d
                    best = float(vert_x[j])
        return best

    def _snap_hy(target: float) -> float | None:
        idx = int(np.searchsorted(horiz_y, target))
        best = None
        best_d = 1e-9
        for j in (idx - 1, idx):
            if 0 <= j < len(horiz_y):
                d = abs(float(horiz_y[j]) - target)
                if d < best_d:
                    best_d = d
                    best = float(horiz_y[j])
        return best

    def _verts_from_vertical_lines(
        cx: float, cy: float, r: float, xs: list[float]
    ) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for x in xs:
            dy2 = max(0.0, r * r - (x - cx) ** 2)
            dy = math.sqrt(dy2)
            if dy < 1e-9:
                pts.append((x, cy))
            else:
                pts.append((x, cy + dy))
                pts.append((x, cy - dy))
        pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
        return pts

    def _verts_from_horizontal_lines(
        cx: float, cy: float, r: float, ys: list[float]
    ) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for y in ys:
            dx2 = max(0.0, r * r - (y - cy) ** 2)
            dx = math.sqrt(dx2)
            if dx < 1e-9:
                pts.append((cx, y))
            else:
                pts.append((cx + dx, y))
                pts.append((cx - dx, y))
        pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
        return pts

    pentagons: list[tuple[int, list[tuple[float, float]]]] = []
    decagons: list[tuple[int, list[tuple[float, float]]]] = []
    for cid in range(len(csigs)):
        cx_i, cy_i, r_i = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
        hy0 = _snap_hy(cy_i)
        vx0 = _snap_vx(cx_i)
        for sgn in (1.0, -1.0):
            vx1 = _snap_vx(cx_i + sgn * r_i * C72)
            vx2 = _snap_vx(cx_i - sgn * r_i * C36)
            if vx1 is not None and vx2 is not None and hy0 is not None:
                # Vertices from real vertical lines x=vx1, x=vx2 + real horizontal y=hy0
                verts = _verts_from_vertical_lines(cx_i, hy0, r_i, [vx1, vx2])
                verts.append((cx_i + sgn * r_i, hy0))
                verts.sort(key=lambda p: math.atan2(p[1] - cy_i, p[0] - cx_i))
                pentagons.append((cid, verts))
            hy1 = _snap_hy(cy_i + sgn * r_i * C72)
            hy2 = _snap_hy(cy_i - sgn * r_i * C36)
            if hy1 is not None and hy2 is not None and vx0 is not None:
                verts = _verts_from_horizontal_lines(vx0, cy_i, r_i, [hy1, hy2])
                verts.append((vx0, cy_i + sgn * r_i))
                verts.sort(key=lambda p: math.atan2(p[1] - cy_i, p[0] - cx_i))
                pentagons.append((cid, verts))

        vp1 = _snap_vx(cx_i + r_i * C72)
        vm1 = _snap_vx(cx_i - r_i * C72)
        vp2 = _snap_vx(cx_i + r_i * C36)
        vm2 = _snap_vx(cx_i - r_i * C36)
        if None not in (vp1, vm1, vp2, vm2, hy0):
            assert vp1 is not None and vm1 is not None and vp2 is not None and vm2 is not None
            assert hy0 is not None
            dverts = _verts_from_vertical_lines(cx_i, hy0, r_i, [vp1, vm1, vp2, vm2])
            dverts.extend([(cx_i + r_i, hy0), (cx_i - r_i, hy0)])
            dverts.sort(key=lambda p: math.atan2(p[1] - cy_i, p[0] - cx_i))
            decagons.append((cid, dverts))
    return pentagons, decagons


# ---------------------------------------------------------------------------
# Shared drawing primitives (canonical Explorer style, zero blur)
# ---------------------------------------------------------------------------


def _draw_poly_ss(
    cv: ExplorerCanvas,
    verts: list[tuple[float, float]],
    cx: float,
    cy: float,
    half_x: float,
    *,
    stroke: tuple[int, int, int],
    stroke_alpha: int = 240,
    width_px: float = 2.0,
    fill_alpha: int = 0,
    order: list[int] | None = None,
) -> None:
    """Draw a closed polygon/star on ``ExplorerCanvas`` with optional subtle fill."""
    idxs = order if order is not None else list(range(len(verts)))
    pts = [cv.to_px(verts[i][0], verts[i][1], cx, cy, half_x) for i in idxs]
    if len(pts) < 3:
        return
    if fill_alpha > 0:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0, int(math.floor(min(xs))) - 2)
        y0 = max(0, int(math.floor(min(ys))) - 2)
        x1 = min(cv.sw, int(math.ceil(max(xs))) + 2)
        y1 = min(cv.sh, int(math.ceil(max(ys))) + 2)
        if x1 > x0 and y1 > y0:
            ov = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
            ImageDraw.Draw(ov).polygon(
                [(px - x0, py - y0) for px, py in pts], fill=(*stroke, fill_alpha)
            )
            patch = cv.img.crop((x0, y0, x1, y1))
            cv.img.paste(Image.alpha_composite(patch, ov), (x0, y0))
    w_ss = max(1, int(round(width_px * cv.scale)))
    cv.d.line([*pts, pts[0]], fill=(*stroke, stroke_alpha), width=w_ss, joint="curve")


def _draw_l2_ancestor_dag(
    cv: ExplorerCanvas,
    ctx: dict[str, object],
    l2_seeds: set[str],
    l3_lids: list[int],
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    cx: float,
    cy: float,
    half_x: float,
    *,
    show_indirect_pts: bool = True,
    line_alpha: int = 80,
    circ_alpha: int = 72,
    l3_alpha: int = 165,
    l3_width: float = 1.45,
) -> tuple[int, int, int, set[str]]:
    """Draw Layers 1–3 of the recursive ancestor DAG onto ``cv``."""
    l2_xy: dict[str, tuple[float, float]] = ctx["l2_xy"]  # type: ignore[assignment]
    l2_lines: dict[str, tuple[tuple[float, float], tuple[float, float]]] = ctx["l2_lines_xy"]  # type: ignore[assignment]
    l2_circs: dict[str, tuple[float, float, float]] = ctx["l2_circs_xy"]  # type: ignore[assignment]
    anc_pts, anc_lines, anc_circs = _trace_l2_ancestors(ctx, l2_seeds)

    # Layer 2: violet ancestor circles & lines
    for cid_l2 in sorted(anc_circs):
        if cid_l2 in {"( A B )", "( B A )"}:
            continue
        ccx, ccy, cr = l2_circs[cid_l2]
        cv.draw_circle_static(
            (ccx, ccy), cr, cx, cy, half_x, color=(139, 92, 246), alpha=circ_alpha, width_px=1.0
        )
    for lid_l2 in sorted(anc_lines):
        p1, p2 = l2_lines[lid_l2]
        cv.draw_ray_line(
            p1,
            p2,
            1.0,
            cx,
            cy,
            half_x,
            color=(167, 139, 250),
            alpha=line_alpha,
            width_px=1.0,
            tip_glow=False,
        )

    # Layer 1: magenta Vesica
    for gx in (-0.5, 0.5):
        cv.draw_circle_static(
            (gx, 0.0), 1.0, cx, cy, half_x, color=EXPLORER_CIRCLE, alpha=165, width_px=1.5
        )

    # Layer 3: minimal exact L3 cutting lines (cyan)
    for lid in l3_lids:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1,
            p2,
            1.0,
            cx,
            cy,
            half_x,
            color=EXPLORER_LINE,
            alpha=l3_alpha,
            width_px=l3_width,
            tip_glow=False,
        )

    # Indirect L2 ancestor points
    if show_indirect_pts:
        for pid in sorted(anc_pts):
            if pid in l2_seeds or pid in {"A", "B"}:
                continue
            cv.draw_point(
                *l2_xy[pid],
                cx,
                cy,
                half_x,
                radius_px=1.9,
                ring_px=0.9,
                alpha=145,
            )
    return len(anc_pts), len(anc_lines), len(anc_circs), anc_pts


def _draw_seed_and_direct_pts(
    cv: ExplorerCanvas,
    ctx: dict[str, object],
    l2_seeds: set[str],
    cx: float,
    cy: float,
    half_x: float,
    *,
    label_offsets: dict[str, tuple[float, float]] | None = None,
    label_size: int = 15,
) -> None:
    """Draw direct L2 defining points (white) and seeds A, B (green) with crisp labels."""
    l2_xy: dict[str, tuple[float, float]] = ctx["l2_xy"]  # type: ignore[assignment]
    offsets = label_offsets or {}
    for pid in sorted(l2_seeds):
        if pid in {"A", "B"}:
            continue
        cv.draw_point(
            *l2_xy[pid],
            cx,
            cy,
            half_x,
            radius_px=PT_R_720,
            ring_px=PT_RING_720,
            alpha=245,
        )
        if pid in offsets:
            cv.draw_label(
                *l2_xy[pid],
                pid,
                cx,
                cy,
                half_x,
                offset_px=offsets[pid],
                size_px=label_size,
                color=EXPLORER_WHITE,
            )
    for sid, off in (("A", offsets.get("A", (-16, 18))), ("B", offsets.get("B", (16, 18)))):
        cv.draw_point(
            *l2_xy[sid],
            cx,
            cy,
            half_x,
            radius_px=SEED_R_720,
            ring_px=SEED_RING_720,
            is_seed=True,
        )
        if sid in offsets or sid in l2_seeds:
            cv.draw_label(
                *l2_xy[sid],
                sid,
                cx,
                cy,
                half_x,
                offset_px=off,
                size_px=label_size + 1,
                color=EXPLORER_SEED,
            )


def _mj(tex: str, ex_px: float = 13.5, color: tuple[int, int, int] = EXPLORER_WHITE) -> Image.Image:
    """Render an offline MathJax expression image with crisp dark halo."""
    return render_mathjax_rgba(tex, ex_px=ex_px, color=color, halo_px=2)


def _draw_left_header(im: Image.Image, kicker: str, title: str, *, alpha: float = 1.0) -> None:
    """Wrapper ensuring consistent flush-left title with zero right-hand cards."""
    draw_tv_overlay(im, title=title, kicker=kicker, title_alpha=alpha)


def _draw_data_rows(
    im: Image.Image,
    rows: list[tuple[str, str, tuple[int, int, int]]],
    *,
    y_top_720: int = 128,
    math_extra: tuple[str, Image.Image] | None = None,
) -> None:
    """Consistent flush-left stack at x=48 strictly above bottom 18% safe zone."""
    draw_left_tally(
        im,
        custom_rows=rows,
        y_top_720=y_top_720,
        math_extra=math_extra,
    )


# ---------------------------------------------------------------------------
# 13 Real-Geometry Keyframes (KF 01 – KF 13)
# ---------------------------------------------------------------------------


def _kf01_hook(
    fc: FabricContext,
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    """KF 01: 100% ZERO-TEXT Archimedes trap + C0 24-gon + C26 golden pentagram."""
    cx, cy, hx = -0.80, 0.0, 3.85
    base = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        hx,
        W,
        H,
        gamma_l=1.55,
        gamma_c=1.55,
        floor_pct=15.0,
        weight_l=0.34,
        weight_c=0.32,
    )
    cv = ExplorerCanvas(W, H, ss=2, transparent=True)

    # Real C12 Archimedes inner/outer {3,4,6,12} trap (all 36 tangent lines subtle)
    c12x, c12y, c12r = (float(v) for v in csigs[12])
    v_out12, _, all_t12 = _real_circumscribed_ngon(
        la, lb, lc, c12x, c12y, c12r, 12, preferred_phase_deg=0.0
    )
    v_out6, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c12x, c12y, c12r, 6, preferred_phase_deg=0.0
    )
    v_out4, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c12x, c12y, c12r, 4, preferred_phase_deg=0.0
    )
    v_in12, _ = _real_inscribed_ngon(la, lb, lc, c12x, c12y, c12r, 12, preferred_phase_deg=0.0)
    v_in6, _ = _real_inscribed_ngon(la, lb, lc, c12x, c12y, c12r, 6, preferred_phase_deg=0.0)

    for lid in all_t12:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=58, width_px=0.9, tip_glow=False
        )

    cv.draw_circle_static(
        (c12x, c12y), c12r, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=210, width_px=2.1
    )
    _draw_poly_ss(cv, v_out4, cx, cy, hx, stroke=EXPLORER_TEAL, stroke_alpha=180, width_px=1.6)
    _draw_poly_ss(cv, v_out6, cx, cy, hx, stroke=EXPLORER_LINE, stroke_alpha=200, width_px=1.7)
    _draw_poly_ss(
        cv, v_out12, cx, cy, hx, stroke=EXPLORER_TEAL, stroke_alpha=235, width_px=2.1, fill_alpha=10
    )
    _draw_poly_ss(cv, v_in12, cx, cy, hx, stroke=EXPLORER_GOLD, stroke_alpha=190, width_px=1.6)
    _draw_poly_ss(cv, v_in6, cx, cy, hx, stroke=EXPLORER_AMBER, stroke_alpha=175, width_px=1.4)

    # Real C0 & Soddy C239 concentric 24-gons
    c0x, c0y, c0r = (float(v) for v in csigs[0])
    v24_0, _ = _real_inscribed_ngon(la, lb, lc, c0x, c0y, c0r, 24, preferred_phase_deg=0.0)
    c239x, c239y, c239r = (float(v) for v in csigs[239])
    v24_s, _ = _real_inscribed_ngon(la, lb, lc, c239x, c239y, c239r, 24, preferred_phase_deg=0.0)
    cv.draw_circle_static(
        (c0x, c0y), c0r, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=190, width_px=1.8
    )
    cv.draw_circle_static(
        (c239x, c239y), c239r, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=215, width_px=1.6
    )
    _draw_poly_ss(
        cv, v24_0, cx, cy, hx, stroke=EXPLORER_CIRCLE, stroke_alpha=225, width_px=1.7, fill_alpha=12
    )
    _draw_poly_ss(cv, v24_s, cx, cy, hx, stroke=EXPLORER_TEAL, stroke_alpha=235, width_px=1.4)

    # Real C26 golden pentagon + pentagram
    c26x, c26y, c26r = (float(v) for v in csigs[26])
    v5_26, _ = _real_inscribed_ngon(la, lb, lc, c26x, c26y, c26r, 5, preferred_phase_deg=90.0)
    cv.draw_circle_static(
        (c26x, c26y), c26r, cx, cy, hx, color=EXPLORER_GOLD, alpha=155, width_px=1.5
    )
    _draw_poly_ss(
        cv, v5_26, cx, cy, hx, stroke=EXPLORER_GOLD, stroke_alpha=250, width_px=2.5, fill_alpha=14
    )
    _draw_poly_ss(
        cv,
        v5_26,
        cx,
        cy,
        hx,
        stroke=EXPLORER_AMBER,
        stroke_alpha=235,
        width_px=2.0,
        order=[0, 2, 4, 1, 3],
    )

    # Crisp dark-moated vertices & jewel seeds
    for vx, vy in (*v_out12, *v5_26, *v24_0):
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=2.4, ring_px=1.2, alpha=240)
    cv.draw_point(-0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_point(0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)

    return composite_explorer_over_rgb(base, cv.finish())


def _kf02_l1_equilaterals(m1: object) -> Image.Image:
    """KF 02: Real build_level(1) highlighting all 4 equilaterals (side 1 & √3)."""
    cx, cy, hx = -0.82, -0.15, 3.05
    cv = ExplorerCanvas(W, H, ss=2)
    pts = {m1[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m1.points}  # type: ignore[attr-defined]

    # Real L1 line & two circles
    cv.draw_ray_line(
        pts["A"],
        pts["B"],
        1.0,
        cx,
        cy,
        hx,
        color=EXPLORER_LINE,
        alpha=130,
        width_px=1.4,
        tip_glow=False,
    )
    for gx in (-0.5, 0.5):
        cv.draw_circle_static(
            (gx, 0.0), 1.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=185, width_px=1.8
        )

    # Side sqrt(3) equilaterals: CEF in (A B), DFE in (B A)
    for tri in (("C", "E", "F"), ("D", "F", "E")):
        _draw_poly_ss(
            cv,
            [pts[k] for k in tri],
            cx,
            cy,
            hx,
            stroke=EXPLORER_TEAL,
            stroke_alpha=235,
            width_px=2.3,
            fill_alpha=18,
        )
    # Side 1 equilaterals: ABF, AEB
    for tri in (("A", "B", "F"), ("A", "E", "B")):
        _draw_poly_ss(
            cv,
            [pts[k] for k in tri],
            cx,
            cy,
            hx,
            stroke=EXPLORER_GOLD,
            stroke_alpha=250,
            width_px=2.6,
            fill_alpha=24,
        )

    for pid, xy in pts.items():
        is_seed = pid in {"A", "B"}
        cv.draw_point(
            *xy,
            cx,
            cy,
            hx,
            radius_px=SEED_R_720 if is_seed else PT_R_720 + 0.5,
            ring_px=SEED_RING_720 if is_seed else PT_RING_720 + 0.2,
            is_seed=is_seed,
        )
    lbl_offsets = {
        "A": (-16, 20),
        "B": (16, 20),
        "C": (-18, -16),
        "D": (18, -16),
        "E": (0, 22),
        "F": (0, -22),
    }
    for pid, off in lbl_offsets.items():
        cv.draw_label(
            *pts[pid],
            pid,
            cx,
            cy,
            hx,
            offset_px=off,
            size_px=18,
            color=EXPLORER_SEED if pid in {"A", "B"} else EXPLORER_WHITE,
        )

    im = cv.finish()
    _draw_left_header(im, "LEVEL 1 ORIENTATION", "Four Equilateral Triangles")
    draw_left_element_panel(
        im,
        [
            {
                "label": "ABF, AEB",
                "accent": EXPLORER_GOLD,
                "math_imgs": [_mj(r"s = 1", ex_px=14.0, color=EXPLORER_GOLD)],
            },
            {
                "label": "CEF, DFE",
                "accent": EXPLORER_TEAL,
                "math_imgs": [_mj(r"s = \sqrt{3}", ex_px=14.0, color=EXPLORER_TEAL)],
                "facts": [
                    ("TRIANGLES", "4", EXPLORER_WHITE),
                    ("HIGHER ORDERS", "0", EXPLORER_CORAL),
                ],
            },
        ],
        y_top_720=128,
    )
    return im


def _kf03_l2_hex_ceiling(m2: object) -> Image.Image:
    """KF 03: Real build_level(2) — {3,4,6,12} inscribed, 0 pentagons, 0 circumscribed."""
    cx, cy, hx = -1.15, 0.0, 3.85
    cv = ExplorerCanvas(W, H, ss=2)

    # Quiet architectural L2 backdrop
    for ln in m2.lines:  # type: ignore[attr-defined]
        p1 = (float(ln.p1.x.evalf()), float(ln.p1.y.evalf()))
        p2 = (float(ln.p2.x.evalf()), float(ln.p2.y.evalf()))
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=GRAY_LINE, alpha=115, width_px=1.0, tip_glow=False
        )
    host_12_objs = []
    for c in m2.circles:  # type: ignore[attr-defined]
        cid = m2[c].ID  # type: ignore[attr-defined]
        cc = (float(c.center.x.evalf()), float(c.center.y.evalf()))
        rr = float(c.radius.evalf())
        if cid in {"( E A )", "( F A )"}:
            host_12_objs.append((cid, c, cc, rr))
        else:
            cv.draw_circle_static(cc, rr, cx, cy, hx, color=GRAY_CIRC, alpha=110, width_px=1.0)

    # Highlight (E A) and (F A) real inscribed 12-gons from actual m2 rim points!
    for cid, cobj, cc, rr in host_12_objs:
        cv.draw_circle_static(cc, rr, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=215, width_px=1.9)
        cpts = [
            p
            for p in (m2[cobj].pts or [])  # type: ignore[attr-defined]
            if abs(math.hypot(float(p.x.evalf()) - cc[0], float(p.y.evalf()) - cc[1]) - rr) < 1e-6
        ]
        ang_xy = sorted(
            (
                (
                    math.degrees(math.atan2(float(p.y.evalf()) - cc[1], float(p.x.evalf()) - cc[0]))
                    % 360.0
                ),
                (float(p.x.evalf()), float(p.y.evalf())),
            )
            for p in cpts
        )
        # Find exact 12-gon subset from actual L2 point coordinates
        chosen12: list[tuple[float, float]] = []
        for s_ang, _ in ang_xy:
            tmp: list[tuple[float, float]] = []
            ok = True
            for k in range(12):
                tgt = (s_ang + k * 30.0) % 360.0
                best_d = 999.0
                best_xy = (0.0, 0.0)
                for a, xy in ang_xy:
                    d = _angle_diff_deg(a, tgt)
                    if d < best_d:
                        best_d = d
                        best_xy = xy
                if best_d > 1e-4:
                    ok = False
                    break
                tmp.append(best_xy)
            if ok:
                chosen12 = tmp
                break
        if chosen12:
            _draw_poly_ss(
                cv,
                chosen12,
                cx,
                cy,
                hx,
                stroke=EXPLORER_GOLD,
                stroke_alpha=245,
                width_px=2.3,
                fill_alpha=18,
            )
            # Also draw inscribed 6-gon on same real vertices
            _draw_poly_ss(
                cv,
                [chosen12[i] for i in range(0, 12, 2)],
                cx,
                cy,
                hx,
                stroke=EXPLORER_TEAL,
                stroke_alpha=185,
                width_px=1.4,
            )
            for vx, vy in chosen12:
                cv.draw_point(vx, vy, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
        off_y = 26 if cid == "( E A )" else -26
        cv.draw_label(
            cc[0], cc[1], cid, cx, cy, hx, offset_px=(92, off_y), size_px=15, color=EXPLORER_CIRCLE
        )

    # All other L2 points faint, seeds A, B green
    for p in m2.points:  # type: ignore[attr-defined]
        pid = m2[p].ID  # type: ignore[attr-defined]
        px, py = float(p.x.evalf()), float(p.y.evalf())
        if pid in {"A", "B"}:
            cv.draw_point(
                px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
            )
        else:
            cv.draw_point(px, py, cx, cy, hx, radius_px=1.5, ring_px=0.5, alpha=95)
    cv.draw_label(-0.5, 0.0, "A", cx, cy, hx, offset_px=(-16, 18), size_px=16, color=EXPLORER_SEED)
    cv.draw_label(0.5, 0.0, "B", cx, cy, hx, offset_px=(16, 18), size_px=16, color=EXPLORER_SEED)

    im = cv.finish()
    _draw_left_header(im, "LEVEL 2 ORIENTATION", "The Hexagonal Ceiling")
    _draw_data_rows(
        im,
        [
            ("INSCRIBED HOSTS", "3:36 · 4:16", EXPLORER_LINE),
            ("HEX · DODECAGON", "6:14 · 12:2", EXPLORER_GOLD),
            ("POINT-SET TOTALS", "564 · 26 · 15 · 2", EXPLORER_WHITE),
            ("5 · 8 · 10 · 15 · 24", "0", EXPLORER_CORAL),
            ("CIRCUMSCRIBED (3..24)", "0", EXPLORER_CORAL),
        ],
        y_top_720=126,
    )
    return im


def _kf04_96_pentagons_4_decagons(
    fc: FabricContext,
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    """KF 04: All 96 exact axial pentagons (gold) & 4 giant r=3 decagons (cyan)."""
    cx, cy, hx = -2.30, 0.0, 10.6
    base = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        hx,
        W,
        H,
        gamma_l=1.50,
        gamma_c=1.50,
        floor_pct=16.0,
        weight_l=0.30,
        weight_c=0.30,
    )
    pentagons, decagons = _real_axial_pentagons_and_decagons(la, lb, lc, csigs)
    cv = ExplorerCanvas(W, H, ss=2, transparent=True)

    # 96 real axial pentagons (gold)
    for _cid, verts in pentagons:
        _draw_poly_ss(cv, verts, cx, cy, hx, stroke=EXPLORER_GOLD, stroke_alpha=128, width_px=1.05)

    # 4 giant r=3 decagons (cyan)
    dec_labels = {619: (148, -6), 620: (145, -18), 1013: (155, 8), 1242: (155, -8)}
    for cid, dverts in decagons:
        dcx, dcy, dr = (float(v) for v in csigs[cid])
        cv.draw_circle_static(
            (dcx, dcy), dr, cx, cy, hx, color=EXPLORER_LINE, alpha=160, width_px=1.4
        )
        _draw_poly_ss(
            cv,
            dverts,
            cx,
            cy,
            hx,
            stroke=EXPLORER_LINE,
            stroke_alpha=245,
            width_px=2.1,
            fill_alpha=14,
        )
        for vx, vy in dverts:
            cv.draw_point(vx, vy, cx, cy, hx, radius_px=2.0, ring_px=0.9, alpha=230)
        if cid in dec_labels:
            off = dec_labels[cid]
            anchor_y = dcy + (dr * 0.35 if dcy >= 0 else dr * 0.12)
            cv.draw_label(
                dcx + dr * 0.62,
                anchor_y,
                f"C{cid}",
                cx,
                cy,
                hx,
                offset_px=off,
                size_px=14,
                color=EXPLORER_LINE,
            )

    # Level-1 Vesica core
    for gx in (-0.5, 0.5):
        cv.draw_circle_static(
            (gx, 0.0), 1.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=220, width_px=1.8
        )
        cv.draw_point(
            gx, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
        )

    im = composite_explorer_over_rgb(base, cv.finish())
    _draw_left_header(im, "LEVEL 3 AWAKENING", "Pentagons & Decagons")
    _draw_data_rows(
        im,
        [
            ("AXIAL PENTAGONS", str(len(pentagons)), EXPLORER_GOLD),
            ("GIANT DECAGONS", str(len(decagons)), EXPLORER_LINE),
        ],
        y_top_720=132,
        math_extra=(
            "DEPTH-2 RADICAL",
            _mj(
                r"\sin 36^\circ = \frac{\sqrt{10 - 2\sqrt{5}}}{4}", ex_px=12.0, color=EXPLORER_GOLD
            ),
        ),
    )
    return im


def _kf05_c26_pentagon_dag(
    ctx: dict[str, object],
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    """KF 05: Real 4-layer ancestor DAG for Seed A pentagon on C26 (R = √3)."""
    c26x, c26y, c26r = (float(v) for v in csigs[26])
    cx, cy, hx = c26x - 1.45, -0.16, 4.55
    verts, _ = _real_inscribed_ngon(la, lb, lc, c26x, c26y, c26r, 5, preferred_phase_deg=90.0)
    cut_lids = _minimal_cutting_lines_for_verts(la, lb, lc, verts)

    # Identify exact L2 seed points defining those 3 cutting lines + center A
    l2_xy: dict[str, tuple[float, float]] = ctx["l2_xy"]  # type: ignore[assignment]
    lines_s: list[str] = ctx["lines_s"]  # type: ignore[assignment]
    import sympy as sp

    l2_seeds: set[str] = {"A"}
    for lid in cut_lids:
        ln = sp.sympify(lines_s[lid])
        for pt in (ln.p1, ln.p2):
            px, py = float(pt.x.evalf()), float(pt.y.evalf())
            for pid, (qx, qy) in l2_xy.items():
                if math.hypot(px - qx, py - qy) < 1e-8:
                    l2_seeds.add(pid)
                    break

    cv = ExplorerCanvas(W, H, ss=2)
    n_ap, n_al, n_ac, _ = _draw_l2_ancestor_dag(
        cv,
        ctx,
        l2_seeds,
        cut_lids,
        la,
        lb,
        lc,
        cx,
        cy,
        hx,
        line_alpha=68,
        circ_alpha=58,
        l3_alpha=185,
        l3_width=1.6,
    )
    cv.draw_circle_static(
        (c26x, c26y), c26r, cx, cy, hx, color=EXPLORER_TEAL, alpha=235, width_px=2.2
    )
    _draw_poly_ss(
        cv,
        verts,
        cx,
        cy,
        hx,
        stroke=EXPLORER_GOLD,
        stroke_alpha=250,
        width_px=2.7,
        fill_alpha=18,
    )
    _draw_poly_ss(
        cv,
        verts,
        cx,
        cy,
        hx,
        stroke=EXPLORER_AMBER,
        stroke_alpha=240,
        width_px=2.0,
        order=[0, 2, 4, 1, 3],
    )
    for vx, vy in verts:
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720 + 0.2)

    lbl_offs = {
        "A": (-16, 18),
        "B": (14, 18),
        "F": (14, -14),
        "K4": (-24, -10),
        "L4": (24, -10),
        "E7": (-24, -16),
        "F7": (-24, -16),
    }
    _draw_seed_and_direct_pts(cv, ctx, l2_seeds, cx, cy, hx, label_offsets=lbl_offs, label_size=14)

    im = cv.finish()
    draw_left_element_panel(
        im,
        [
            {
                "label": "C26  ·  5-gon",
                "sub": "CENTER A",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    _mj(r"\left(-\tfrac{1}{2},\, 0\right)", ex_px=13.0),
                    _mj(r"R = \sqrt{3}", ex_px=13.5, color=EXPLORER_TEAL),
                ],
                "facts": [
                    ("L3 CUTTING LINES", str(len(cut_lids)), EXPLORER_LINE),
                    ("L2 DEFINING PTS", str(len(l2_seeds - {"A"})), EXPLORER_WHITE),
                    ("ANCESTOR TREE", f"{n_ap}p · {n_al}l · {n_ac}c", (167, 139, 250)),
                ],
            }
        ],
        y_top_720=44,
    )
    return im


def _kf06_c13_pentadecagon(
    ctx: dict[str, object],
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    """KF 06: C13 Euclid IV.16 15-gon with inscribed 3-gon & 5-gon (4-layer DAG)."""
    c13x, c13y, c13r = (float(v) for v in csigs[13])
    cx, cy, hx = c13x - 1.15, c13y, 4.20
    verts, _ = _real_inscribed_ngon(la, lb, lc, c13x, c13y, c13r, 15, preferred_phase_deg=78.0)
    cut_lids = _minimal_cutting_lines_for_verts(la, lb, lc, verts)

    l2_xy: dict[str, tuple[float, float]] = ctx["l2_xy"]  # type: ignore[assignment]
    lines_s: list[str] = ctx["lines_s"]  # type: ignore[assignment]
    import sympy as sp

    l2_seeds: set[str] = {"E"}
    for lid in cut_lids:
        ln = sp.sympify(lines_s[lid])
        for pt in (ln.p1, ln.p2):
            px, py = float(pt.x.evalf()), float(pt.y.evalf())
            for pid, (qx, qy) in l2_xy.items():
                if math.hypot(px - qx, py - qy) < 1e-8:
                    l2_seeds.add(pid)
                    break

    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_ancestor_dag(
        cv,
        ctx,
        l2_seeds,
        cut_lids,
        la,
        lb,
        lc,
        cx,
        cy,
        hx,
        line_alpha=52,
        circ_alpha=44,
        l3_alpha=155,
        l3_width=1.35,
    )
    cv.draw_circle_static(
        (c13x, c13y), c13r, cx, cy, hx, color=EXPLORER_TEAL, alpha=230, width_px=2.1
    )
    # Inscribed 3-gon (magenta) & 5-gon (amber) on exact subsets of real 15-gon vertices
    _draw_poly_ss(
        cv,
        [verts[i] for i in range(0, 15, 5)],
        cx,
        cy,
        hx,
        stroke=EXPLORER_CIRCLE,
        stroke_alpha=215,
        width_px=1.7,
    )
    _draw_poly_ss(
        cv,
        [verts[i] for i in range(0, 15, 3)],
        cx,
        cy,
        hx,
        stroke=EXPLORER_AMBER,
        stroke_alpha=235,
        width_px=2.0,
    )
    _draw_poly_ss(
        cv,
        verts,
        cx,
        cy,
        hx,
        stroke=EXPLORER_TEAL,
        stroke_alpha=250,
        width_px=2.6,
        fill_alpha=14,
    )
    for vx, vy in verts:
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    _draw_seed_and_direct_pts(
        cv,
        ctx,
        {"A", "B", "E"},
        cx,
        cy,
        hx,
        label_offsets={"A": (-16, 18), "B": (16, 18), "E": (16, 16)},
        label_size=14,
    )

    im = cv.finish()
    draw_left_element_panel(
        im,
        [
            {
                "label": "C13  ·  15-gon",
                "sub": "EUCLID IV.16 · CENTER E",
                "accent": EXPLORER_TEAL,
                "math_imgs": [
                    _mj(r"\left(0,\,-\tfrac{\sqrt{3}}{2}\right)", ex_px=13.0),
                    _mj(r"R = \sqrt{3}", ex_px=13.5, color=EXPLORER_TEAL),
                    _mj(r"3 \times 5 = 15", ex_px=13.0, color=EXPLORER_GOLD),
                ],
                "facts": [
                    ("L3 CUTTING LINES", str(len(cut_lids)), EXPLORER_LINE),
                    ("L2 DEFINING PTS", str(len(l2_seeds)), EXPLORER_WHITE),
                ],
            }
        ],
        y_top_720=44,
    )
    return im


def _kf07_c0_c239_24gons(
    ctx: dict[str, object],
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    """KF 07: Concentric 24-gons on C0 (R=1) & Soddy C239 (r = 2 − √3)."""
    c0x, c0y, c0r = (float(v) for v in csigs[0])
    c239x, c239y, c239r = (float(v) for v in csigs[239])
    cx, cy, hx = c0x - 0.88, c0y, 2.52

    v24_0, _ = _real_inscribed_ngon(la, lb, lc, c0x, c0y, c0r, 24, preferred_phase_deg=0.0)
    cut_lids = _minimal_cutting_lines_for_verts(la, lb, lc, v24_0)
    v24_s, _ = _real_inscribed_ngon(la, lb, lc, c239x, c239y, c239r, 24, preferred_phase_deg=0.0)

    cv = ExplorerCanvas(W, H, ss=2)
    # 12 real shared L3 diameters through A
    for lid in cut_lids:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1,
            p2,
            1.0,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=145,
            width_px=1.2,
            tip_glow=False,
        )
    # Vesica partner (B A) dim ghost
    cv.draw_circle_static((0.5, 0.0), 1.0, cx, cy, hx, color=VESICA_GHOST, alpha=145, width_px=1.4)
    # C0 & C239 host circles
    cv.draw_circle_static(
        (c0x, c0y), c0r, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=235, width_px=2.1
    )
    cv.draw_circle_static(
        (c239x, c239y), c239r, cx, cy, hx, color=EXPLORER_TEAL, alpha=235, width_px=2.0
    )
    _draw_poly_ss(
        cv,
        v24_0,
        cx,
        cy,
        hx,
        stroke=EXPLORER_GOLD,
        stroke_alpha=245,
        width_px=2.3,
        fill_alpha=12,
    )
    _draw_poly_ss(
        cv,
        v24_s,
        cx,
        cy,
        hx,
        stroke=EXPLORER_TEAL,
        stroke_alpha=245,
        width_px=2.0,
        fill_alpha=22,
    )
    for vx, vy in v24_0:
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    for vx, vy in v24_s:
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=1.8, ring_px=0.9, alpha=235)
    cv.draw_point(c0x, c0y, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_label(c0x, c0y, "A", cx, cy, hx, offset_px=(-16, 18), size_px=16, color=EXPLORER_SEED)
    cv.draw_label(
        c0x + c0r * 0.72,
        c0y + c0r * 0.72,
        "C0",
        cx,
        cy,
        hx,
        offset_px=(20, -14),
        size_px=15,
        color=EXPLORER_CIRCLE,
    )
    cv.draw_label(
        c239x + c239r,
        c239y,
        "C239",
        cx,
        cy,
        hx,
        offset_px=(30, -18),
        size_px=14,
        color=EXPLORER_TEAL,
    )

    im = cv.finish()
    draw_left_element_panel(
        im,
        [
            {
                "label": "C0  ·  24-gon",
                "accent": EXPLORER_GOLD,
                "math_imgs": [_mj(r"R = 1", ex_px=13.5, color=EXPLORER_GOLD)],
            },
            {
                "label": "C239  ·  24-gon",
                "sub": "SODDY CORE",
                "accent": EXPLORER_TEAL,
                "math_imgs": [_mj(r"r = 2 - \sqrt{3}", ex_px=13.5, color=EXPLORER_TEAL)],
                "facts": [
                    ("SHARED L3 DIAMETERS", str(len(cut_lids)), EXPLORER_LINE),
                    ("L2 DEFINING PTS", "13", EXPLORER_WHITE),
                ],
            },
        ],
        y_top_720=44,
    )
    return im


def _kf08_c26_decagon_octagons(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    """KF 08: Real C26 10-gon/5-gon alongside real C1 inscribed 8-gon (58 hosts)."""
    cx, cy, hx = -1.08, 0.0, 4.25
    c26x, c26y, c26r = (float(v) for v in csigs[26])
    c1x, c1y, c1r = (float(v) for v in csigs[1])

    v10, _ = _real_inscribed_ngon(la, lb, lc, c26x, c26y, c26r, 10, preferred_phase_deg=90.0)
    cut10 = _minimal_cutting_lines_for_verts(la, lb, lc, v10)
    v8, _ = _real_inscribed_ngon(la, lb, lc, c1x, c1y, c1r, 8, preferred_phase_deg=0.0)
    cut8 = _minimal_cutting_lines_for_verts(la, lb, lc, v8)

    cv = ExplorerCanvas(W, H, ss=2)
    for lid in cut10:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=110, width_px=1.1, tip_glow=False
        )
    for lid in cut8:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=(0, 245, 212), alpha=85, width_px=1.0, tip_glow=False
        )

    cv.draw_circle_static(
        (c26x, c26y), c26r, cx, cy, hx, color=EXPLORER_GOLD, alpha=215, width_px=1.9
    )
    _draw_poly_ss(
        cv,
        v10,
        cx,
        cy,
        hx,
        stroke=EXPLORER_GOLD,
        stroke_alpha=245,
        width_px=2.3,
        fill_alpha=12,
    )
    _draw_poly_ss(
        cv,
        [v10[i] for i in range(0, 10, 2)],
        cx,
        cy,
        hx,
        stroke=EXPLORER_AMBER,
        stroke_alpha=235,
        width_px=2.0,
    )

    cv.draw_circle_static((c1x, c1y), c1r, cx, cy, hx, color=EXPLORER_TEAL, alpha=225, width_px=2.0)
    _draw_poly_ss(
        cv,
        v8,
        cx,
        cy,
        hx,
        stroke=EXPLORER_TEAL,
        stroke_alpha=250,
        width_px=2.4,
        fill_alpha=22,
    )

    for vx, vy in (*v10, *v8):
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    cv.draw_point(-0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_point(0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_label(-0.5, 0.0, "A", cx, cy, hx, offset_px=(-16, 18), size_px=15, color=EXPLORER_SEED)
    cv.draw_label(0.5, 0.0, "B", cx, cy, hx, offset_px=(14, 18), size_px=15, color=EXPLORER_SEED)
    cv.draw_label(
        c26x - c26r * 0.72,
        c26y + c26r * 0.72,
        "C26",
        cx,
        cy,
        hx,
        offset_px=(-24, -14),
        size_px=15,
        color=EXPLORER_GOLD,
    )
    cv.draw_label(
        c1x + c1r * 0.78,
        c1y + c1r * 0.70,
        "C1",
        cx,
        cy,
        hx,
        offset_px=(18, -12),
        size_px=15,
        color=EXPLORER_TEAL,
    )

    im = cv.finish()
    _draw_left_header(im, "INSCRIBED ORDERS", "Decagon & Octagons")
    _draw_data_rows(
        im,
        [
            ("C26 DECAGON", f"{len(cut10)} L3 lines", EXPLORER_GOLD),
            ("OCTAGON HOSTS", "58 circles", EXPLORER_TEAL),
            ("CORE 240 · 15-GONS", "10 circles", EXPLORER_WHITE),
            ("CORE 240 · 24-GONS", "8 circles", EXPLORER_CIRCLE),
        ],
        y_top_720=132,
    )
    return im


def _kf09_lag_theorem(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    """KF 09: Circumscribed One-Level Lag Theorem beside C26 (5-gon in vs 0 out)."""
    c26x, c26y, c26r = (float(v) for v in csigs[26])
    cx, cy, hx = c26x - 1.38, c26y, 4.25
    v5, _ = _real_inscribed_ngon(la, lb, lc, c26x, c26y, c26r, 5, preferred_phase_deg=90.0)
    # Also grab all 14 real tangent lines on C26 (circumscribes only {3, 6}, NOT 5!)
    dists = np.abs(la * c26x + lb * c26y + lc)
    t26 = np.flatnonzero(np.abs(dists - c26r) < 1e-9)

    cv = ExplorerCanvas(W, H, ss=2)
    for lid in t26:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1,
            p2,
            1.0,
            cx,
            cy,
            hx,
            color=EXPLORER_CORAL,
            alpha=110,
            width_px=1.2,
            tip_glow=False,
        )
    # Real circumscribed 6-gon on C26 to contrast with the missing 5-gon tangent cage!
    v_out6, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c26x, c26y, c26r, 6, preferred_phase_deg=0.0
    )
    _draw_poly_ss(cv, v_out6, cx, cy, hx, stroke=EXPLORER_LINE, stroke_alpha=185, width_px=1.8)
    cv.draw_circle_static(
        (c26x, c26y), c26r, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=225, width_px=2.0
    )
    _draw_poly_ss(
        cv,
        v5,
        cx,
        cy,
        hx,
        stroke=EXPLORER_GOLD,
        stroke_alpha=250,
        width_px=2.7,
        fill_alpha=22,
    )
    for vx, vy in v5:
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720 + 0.2)
    cv.draw_point(c26x, c26y, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_label(c26x, c26y, "A", cx, cy, hx, offset_px=(-16, 18), size_px=15, color=EXPLORER_SEED)
    cv.draw_label(
        c26x + c26r * 0.72,
        c26y + c26r * 0.72,
        "C26",
        cx,
        cy,
        hx,
        offset_px=(20, -14),
        size_px=15,
        color=EXPLORER_GOLD,
    )

    im = cv.finish()
    _draw_left_header(im, "THEOREM", "One-Level Lag")
    _draw_data_rows(
        im,
        [
            ("CIRCUMSCRIBED (L2)", "0", EXPLORER_CORAL),
            ("CIRCUMSCRIBED (L3)", "3:210 · 4:66", EXPLORER_LINE),
            ("HEX · DODECAGON", "6:36 · 12:14", EXPLORER_TEAL),
            ("5 · 8 · 10 · 15 · 24", "0", EXPLORER_CORAL),
        ],
        y_top_720=126,
        math_extra=(
            "L3 INHERITS L2 ORDERS",
            _mj(
                r"\mathrm{Circ}(\mathrm{L3}) \subseteq \mathrm{Inscr}(\mathrm{L2}) = \{3,4,6,12\}",
                ex_px=11.0,
                color=EXPLORER_GOLD,
            ),
        ),
    )
    return im


def _kf10_origin_envelopes(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
) -> Image.Image:
    """KF 10: Real unconstructed origin tangent envelopes (R = √3/4, 1/4, 3/4)."""
    cx, cy, hx = -0.52, 0.0, 1.72
    cv = ExplorerCanvas(W, H, ss=2)

    # Gather real lines at distance R = sqrt(3)/4 (18 lines), 3/4 (14), 1/4 (14)
    orig_d = np.abs(lc)
    r_top = math.sqrt(3.0) / 4.0
    t_top = np.flatnonzero(np.abs(orig_d - r_top) < 1e-9)
    t_34 = np.flatnonzero(np.abs(orig_d - 0.75) < 1e-9)
    t_14 = np.flatnonzero(np.abs(orig_d - 0.25) < 1e-9)

    for lid in t_34:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=95, width_px=1.1, tip_glow=False
        )
    for lid in t_14:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_TEAL, alpha=110, width_px=1.1, tip_glow=False
        )
    for lid in t_top:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_GOLD, alpha=145, width_px=1.35, tip_glow=False
        )

    # Real circumscribed 6-gon & 3-gon tangent polygons on origin envelope R = √3/4
    v_hex, _, _ = _real_circumscribed_ngon(la, lb, lc, 0.0, 0.0, r_top, 6, preferred_phase_deg=None)
    v_tri, _, _ = _real_circumscribed_ngon(la, lb, lc, 0.0, 0.0, r_top, 3, preferred_phase_deg=None)
    _draw_poly_ss(
        cv, v_hex, cx, cy, hx, stroke=EXPLORER_GOLD, stroke_alpha=245, width_px=2.4, fill_alpha=18
    )
    _draw_poly_ss(cv, v_tri, cx, cy, hx, stroke=EXPLORER_AMBER, stroke_alpha=225, width_px=2.0)
    for vx, vy in v_hex:
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    # Faint magenta ring marking the unconstructed origin envelope (no L3 circle)
    cv.draw_circle_static(
        (0.0, 0.0), r_top, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=190, width_px=1.5
    )
    cv.draw_point(0.0, 0.0, cx, cy, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720)
    cv.draw_label(0.0, 0.0, "O", cx, cy, hx, offset_px=(14, -14), size_px=15, color=EXPLORER_WHITE)

    im = cv.finish()
    _draw_left_header(im, "UNCONSTRUCTED ENVELOPES", "Origin Tangent Cages")
    _draw_data_rows(
        im,
        [
            ("ENVELOPE COUNTS", "3:5 · 4:27 · 6:5", EXPLORER_GOLD),
            ("5 · 8 · 10 · 12 · 15 · 24", "0", EXPLORER_CORAL),
            ("TOP ENVELOPE", f"{len(t_top)} lines", EXPLORER_LINE),
        ],
        y_top_720=130,
        math_extra=(
            "LINE DISTANCE FROM O",
            _mj(
                r"R = \frac{|c|}{\sqrt{a^2 + b^2}} = \frac{\sqrt{3}}{4}",
                ex_px=12.5,
                color=EXPLORER_GOLD,
            ),
        ),
    )
    return im


def _kf11_archimedes_c12(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    """KF 11: Archimedes inner & outer {3,4,6,12} trap on C12 (36 exact tangents)."""
    c12x, c12y, c12r = (float(v) for v in csigs[12])
    cx, cy, hx = c12x - 1.95, c12y, 4.95

    v_out12, _, all_t = _real_circumscribed_ngon(
        la, lb, lc, c12x, c12y, c12r, 12, preferred_phase_deg=0.0
    )
    v_out6, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c12x, c12y, c12r, 6, preferred_phase_deg=0.0
    )
    v_out4, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c12x, c12y, c12r, 4, preferred_phase_deg=0.0
    )
    v_out3, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c12x, c12y, c12r, 3, preferred_phase_deg=0.0
    )
    v_in12, _ = _real_inscribed_ngon(la, lb, lc, c12x, c12y, c12r, 12, preferred_phase_deg=0.0)
    v_in6, _ = _real_inscribed_ngon(la, lb, lc, c12x, c12y, c12r, 6, preferred_phase_deg=0.0)
    v_in4, _ = _real_inscribed_ngon(la, lb, lc, c12x, c12y, c12r, 4, preferred_phase_deg=0.0)

    cv = ExplorerCanvas(W, H, ss=2)
    for lid in all_t:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=82, width_px=1.0, tip_glow=False
        )
    _draw_poly_ss(cv, v_out3, cx, cy, hx, stroke=EXPLORER_LINE, stroke_alpha=150, width_px=1.3)
    _draw_poly_ss(cv, v_out4, cx, cy, hx, stroke=EXPLORER_TEAL, stroke_alpha=185, width_px=1.6)
    _draw_poly_ss(cv, v_out6, cx, cy, hx, stroke=EXPLORER_LINE, stroke_alpha=215, width_px=1.9)
    _draw_poly_ss(
        cv, v_out12, cx, cy, hx, stroke=EXPLORER_TEAL, stroke_alpha=250, width_px=2.5, fill_alpha=12
    )

    cv.draw_circle_static(
        (c12x, c12y), c12r, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=240, width_px=2.3
    )
    _draw_poly_ss(
        cv, v_in12, cx, cy, hx, stroke=EXPLORER_GOLD, stroke_alpha=250, width_px=2.2, fill_alpha=14
    )
    _draw_poly_ss(cv, v_in6, cx, cy, hx, stroke=EXPLORER_AMBER, stroke_alpha=210, width_px=1.7)
    _draw_poly_ss(cv, v_in4, cx, cy, hx, stroke=EXPLORER_GOLD, stroke_alpha=170, width_px=1.4)

    for vx, vy in (*v_out12, *v_in12):
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    cv.draw_point(c12x, c12y, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720)
    cv.draw_label(
        c12x, c12y, "C", cx, cy, hx, offset_px=(-16, 18), size_px=15, color=EXPLORER_WHITE
    )
    cv.draw_label(
        c12x + c12r * 0.72,
        c12y + c12r * 0.72,
        "C12",
        cx,
        cy,
        hx,
        offset_px=(24, -16),
        size_px=15,
        color=EXPLORER_TEAL,
    )

    im = cv.finish()
    draw_left_element_panel(
        im,
        [
            {
                "label": "C12  ·  C15",
                "sub": "ARCHIMEDES TRAP",
                "accent": EXPLORER_TEAL,
                "math_imgs": [
                    _mj(r"\left(\pm\tfrac{3}{2},\, 0\right),\quad R = \sqrt{3}", ex_px=12.5),
                    _mj(r"\{3, 4, 6, 12\}\ \text{in \& out}", ex_px=12.5, color=EXPLORER_GOLD),
                ],
                "facts": [
                    ("EXACT TANGENTS", f"{len(all_t)} each", EXPLORER_LINE),
                    ("C635 · C969", "36 tangents", EXPLORER_WHITE),
                    ("C764 · C1001", "32 tangents", EXPLORER_WHITE),
                    ("C1103 · C1381", "30 tangents", EXPLORER_WHITE),
                ],
            }
        ],
        y_top_720=44,
    )
    return im


def _kf12_archimedes_c0(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    csigs: np.ndarray,
) -> Image.Image:
    """KF 12: Vesica C0 inner & outer {3,4,6} trap (16 exact tangent lines)."""
    c0x, c0y, c0r = (float(v) for v in csigs[0])
    cx, cy, hx = c0x - 0.98, c0y, 3.00

    v_out6, _, all_t = _real_circumscribed_ngon(
        la, lb, lc, c0x, c0y, c0r, 6, preferred_phase_deg=0.0
    )
    v_out4, _, _ = _real_circumscribed_ngon(la, lb, lc, c0x, c0y, c0r, 4, preferred_phase_deg=0.0)
    v_out3, _, _ = _real_circumscribed_ngon(la, lb, lc, c0x, c0y, c0r, 3, preferred_phase_deg=0.0)
    v_in6, _ = _real_inscribed_ngon(la, lb, lc, c0x, c0y, c0r, 6, preferred_phase_deg=0.0)
    v_in4, _ = _real_inscribed_ngon(la, lb, lc, c0x, c0y, c0r, 4, preferred_phase_deg=0.0)
    v_in3, _ = _real_inscribed_ngon(la, lb, lc, c0x, c0y, c0r, 3, preferred_phase_deg=0.0)

    cv = ExplorerCanvas(W, H, ss=2)
    for lid in all_t:
        p1, p2 = _line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid]))
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=110, width_px=1.1, tip_glow=False
        )
    # Faint partner Vesica circle (B A)
    cv.draw_circle_static((0.5, 0.0), 1.0, cx, cy, hx, color=VESICA_GHOST, alpha=140, width_px=1.3)

    _draw_poly_ss(cv, v_out3, cx, cy, hx, stroke=EXPLORER_LINE, stroke_alpha=185, width_px=1.6)
    _draw_poly_ss(
        cv, v_out4, cx, cy, hx, stroke=EXPLORER_TEAL, stroke_alpha=240, width_px=2.3, fill_alpha=10
    )
    _draw_poly_ss(
        cv, v_out6, cx, cy, hx, stroke=EXPLORER_LINE, stroke_alpha=245, width_px=2.4, fill_alpha=12
    )

    cv.draw_circle_static(
        (c0x, c0y), c0r, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=245, width_px=2.4
    )
    _draw_poly_ss(
        cv, v_in6, cx, cy, hx, stroke=EXPLORER_GOLD, stroke_alpha=245, width_px=2.2, fill_alpha=14
    )
    _draw_poly_ss(cv, v_in4, cx, cy, hx, stroke=EXPLORER_AMBER, stroke_alpha=225, width_px=1.9)
    _draw_poly_ss(cv, v_in3, cx, cy, hx, stroke=EXPLORER_GOLD, stroke_alpha=200, width_px=1.6)

    for vx, vy in (*v_out6, *v_out4, *v_in6):
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    cv.draw_point(c0x, c0y, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_label(c0x, c0y, "A", cx, cy, hx, offset_px=(-16, 18), size_px=16, color=EXPLORER_SEED)
    cv.draw_label(
        c0x + c0r * 0.72,
        c0y + c0r * 0.72,
        "C0",
        cx,
        cy,
        hx,
        offset_px=(20, -14),
        size_px=15,
        color=EXPLORER_CIRCLE,
    )

    im = cv.finish()
    draw_left_element_panel(
        im,
        [
            {
                "label": "C0  ·  Vesica",
                "sub": "CENTER A · INNER & OUTER",
                "accent": EXPLORER_CIRCLE,
                "math_imgs": [
                    _mj(r"\left(-\tfrac{1}{2},\, 0\right),\quad R = 1", ex_px=12.5),
                    _mj(r"\{3, 4, 6\}\ \text{in \& out}", ex_px=12.5, color=EXPLORER_GOLD),
                ],
                "facts": [("EXACT TANGENTS", str(len(all_t)), EXPLORER_LINE)],
            }
        ],
        y_top_720=44,
    )
    return im


def _kf13_concentric_towers(
    fc: FabricContext,
    csigs: np.ndarray,
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
) -> Image.Image:
    """KF 13: 37 real concentric magenta host circles on Seeds A & B (8 orders)."""
    cx, cy, hx = -1.08, 0.0, 4.35
    base = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        hx,
        W,
        H,
        gamma_l=1.60,
        gamma_c=1.60,
        floor_pct=18.0,
        weight_l=0.22,
        weight_c=0.20,
    )
    rp = json.loads((WAVE_DIR / "regular_polygons_all_levels_summary.json").read_text("utf-8"))
    a_hosts = [h for h in rp["l3_hosts"] if abs(h["cx"] + 0.5) < 1e-4 and abs(h["cy"]) < 1e-4]
    b_hosts = [h for h in rp["l3_hosts"] if abs(h["cx"] - 0.5) < 1e-4 and abs(h["cy"]) < 1e-4]

    cv = ExplorerCanvas(W, H, ss=2, transparent=True)
    # 37 concentric circles around A and 37 around B
    for h_list, col in ((a_hosts, EXPLORER_CIRCLE), (b_hosts, (186, 120, 255))):
        for h_entry in h_list:
            cid = int(h_entry["cid"])
            ccx, ccy, cr = (float(v) for v in csigs[cid])
            orders = h_entry["ngons"]
            al = 185 if (15 in orders or 24 in orders or 12 in orders) else 92
            wd = 1.5 if al > 120 else 1.0
            cv.draw_circle_static((ccx, ccy), cr, cx, cy, hx, color=col, alpha=al, width_px=wd)

    # Signature real inscribed polygons: Seed A (C0 24-gon, C26 5-gon) & Seed B (C1 8-gon)
    v24, _ = _real_inscribed_ngon(la, lb, lc, -0.5, 0.0, 1.0, 24, preferred_phase_deg=0.0)
    v5, _ = _real_inscribed_ngon(la, lb, lc, -0.5, 0.0, math.sqrt(3.0), 5, preferred_phase_deg=90.0)
    v8, _ = _real_inscribed_ngon(la, lb, lc, 0.5, 0.0, 1.0, 8, preferred_phase_deg=0.0)
    _draw_poly_ss(cv, v24, cx, cy, hx, stroke=EXPLORER_TEAL, stroke_alpha=225, width_px=1.6)
    _draw_poly_ss(cv, v5, cx, cy, hx, stroke=EXPLORER_GOLD, stroke_alpha=245, width_px=2.3)
    _draw_poly_ss(cv, v8, cx, cy, hx, stroke=EXPLORER_LINE, stroke_alpha=235, width_px=1.9)

    cv.draw_point(
        -0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720 + 0.4, ring_px=SEED_RING_720, is_seed=True
    )
    cv.draw_point(
        0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720 + 0.4, ring_px=SEED_RING_720, is_seed=True
    )
    cv.draw_label(-0.5, 0.0, "A", cx, cy, hx, offset_px=(-16, 20), size_px=16, color=EXPLORER_SEED)
    cv.draw_label(0.5, 0.0, "B", cx, cy, hx, offset_px=(16, 20), size_px=16, color=EXPLORER_SEED)

    im = composite_explorer_over_rgb(base, cv.finish())
    _draw_left_header(im, "CONCENTRIC HIERARCHY", "Polygon Towers")
    _draw_data_rows(
        im,
        [
            ("SEEDS A & B", f"{len(a_hosts)} each", EXPLORER_CIRCLE),
            ("VERTICES E & F", "33 each", EXPLORER_LINE),
            ("TOTAL CENTERS", "13", EXPLORER_WHITE),
        ],
        y_top_720=132,
        math_extra=(
            "ALL 8 ORDERS ON A, B",
            _mj(r"\{3, 4, 5, 6, 8, 12, 15, 24\}", ex_px=12.0, color=EXPLORER_GOLD),
        ),
    )
    return im


def main() -> None:
    """Render all 13 Gate A storyboard keyframes and contact sheet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("kf_*.png"):
        old.unlink()

    print("Loading Level 1, Level 2, Level 3 context & fabric...")
    m1 = build_level(1)
    ctx = _load_context()
    m2 = ctx["m2"]
    fc = get_fabric_context()
    lsigs = np.asarray(ctx["lsigs"], dtype=np.float64)  # type: ignore[arg-type]
    csigs = np.asarray(ctx["csigs"], dtype=np.float64)  # type: ignore[arg-type]
    la, lb, lc = _norm_lsigs(lsigs)

    specs: list[tuple[str, str, Image.Image]] = [
        (
            "kf_01_archimedes_pentagram_hook.png",
            "KF 01 · ZERO-TEXT Hook (Archimedes Trap + 24-gons + Pentagram)",
            _kf01_hook(fc, la, lb, lc, csigs),
        ),
        (
            "kf_02_l1_four_equilaterals.png",
            "KF 02 · L1 Orientation — 4 Equilaterals (s=1, √3)",
            _kf02_l1_equilaterals(m1),
        ),
        (
            "kf_03_l2_hex_ceiling_zero_circ.png",
            "KF 03 · L2 Orientation — Hex Ceiling & 0 Circumscribed",
            _kf03_l2_hex_ceiling(m2),
        ),
        (
            "kf_04_96_pentagons_4_decagons.png",
            "KF 04 · 96 Axial Pentagons & 4 Giant Decagons",
            _kf04_96_pentagons_4_decagons(fc, la, lb, lc, csigs),
        ),
        (
            "kf_05_c26_pentagon_dag.png",
            "KF 05 · C26 Pentagon & Pentagram 4-Layer DAG",
            _kf05_c26_pentagon_dag(ctx, la, lb, lc, csigs),
        ),
        (
            "kf_06_c13_pentadecagon_iv16.png",
            "KF 06 · C13 Euclid IV.16 15-gon (+ 3, 5)",
            _kf06_c13_pentadecagon(ctx, la, lb, lc, csigs),
        ),
        (
            "kf_07_c0_c239_24gons.png",
            "KF 07 · C0 & Soddy C239 Concentric 24-gons",
            _kf07_c0_c239_24gons(ctx, la, lb, lc, csigs),
        ),
        (
            "kf_08_c26_decagon_58_octagons.png",
            "KF 08 · C26 10-gon & C1 8-gon (58 Octagon Hosts)",
            _kf08_c26_decagon_octagons(la, lb, lc, csigs),
        ),
        (
            "kf_09_lag_theorem_matrix.png",
            "KF 09 · Circumscribed One-Level Lag Theorem",
            _kf09_lag_theorem(la, lb, lc, csigs),
        ),
        (
            "kf_10_origin_envelopes.png",
            "KF 10 · Unconstructed Origin Envelopes ({3:5, 4:27, 6:5})",
            _kf10_origin_envelopes(la, lb, lc),
        ),
        (
            "kf_11_archimedes_c12_c15.png",
            "KF 11 · Archimedes C12/C15 Trap (36 Tangents)",
            _kf11_archimedes_c12(la, lb, lc, csigs),
        ),
        (
            "kf_12_archimedes_vesica_c0.png",
            "KF 12 · Vesica C0 Trap (16 Tangents, {3,4,6})",
            _kf12_archimedes_c0(la, lb, lc, csigs),
        ),
        (
            "kf_13_37_circle_towers.png",
            "KF 13 · 37-Circle Concentric Towers on A & B",
            _kf13_concentric_towers(fc, csigs, la, lb, lc),
        ),
    ]

    for fname, label, im in specs:
        dest = OUT_DIR / fname
        im.save(dest)
        print(f"Wrote {dest.name} ({label})")

    contact_path = OUT_DIR / "storyboard_contact.png"
    save_contact_sheet_from_frames(
        [(lbl, im) for _, lbl, im in specs],
        contact_path,
        cols=4,
        tile_size=(640, 360),
        header_bar=True,
    )
    print(f"Wrote {contact_path}")


if __name__ == "__main__":
    main()
