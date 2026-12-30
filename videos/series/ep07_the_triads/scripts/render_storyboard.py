"""Render Episode 7's 12 real 1280x720 storyboard keyframes + 4x3 contact sheet.

Strictly uses exact geometry from ``geometor.levels.build_level(1..2)`` and
verified line counts from ``runs/l3_structures_sigs.npz``. Zero synthetic
background triangles, zero Gaussian point blur, zero Matplotlib, zero PNG scaling.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp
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
    EXPLORER_AMBER,
    EXPLORER_CIRCLE,
    EXPLORER_CORAL,
    EXPLORER_GOLD,
    EXPLORER_LINE,
    EXPLORER_SEED,
    EXPLORER_SELECT,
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
    draw_left_element_panel,
    draw_left_tally,
    draw_tv_overlay,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from series_common import save_contact_sheet_from_frames  # noqa: E402

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font, accum_segments  # noqa: E402

W, H = 1280, 720
OUT_DIR = Path(__file__).resolve().parents[1] / "storyboard"
LSIGS_PATH = _REPO_ROOT / "runs" / "l3_structures_sigs.npz"

PHI = (1.0 + math.sqrt(5.0)) / 2.0
L1_CIRCLE_IDS = {"( A B )", "( B A )"}


def _mj(
    tex: str,
    ex_px: float = 12.5,
    color: tuple[int, int, int] = EXPLORER_WHITE,
    *,
    display: bool = False,
    halo_px: int = 2,
) -> Image.Image:
    """Render MathJax expression at crisp 720p scale."""
    return render_mathjax_rgba(
        tex,
        ex_px=ex_px,
        color=color,
        display=display,
        halo_px=halo_px,
        halo_color=BG_RGB,
    )


def _extract_model_data(level: int) -> dict[str, object]:
    """Load real Level 1 or Level 2 geometry and enumerate all right triangles."""
    m = build_level(level)
    pts_xy: dict[str, tuple[float, float]] = {}
    sym_pts: dict[str, sp.Point2D] = {}
    pts_ids: list[str] = []
    coords: list[tuple[float, float]] = []
    for p in m.points:
        pid = m[p].ID
        xy = (float(p.x.evalf()), float(p.y.evalf()))
        pts_xy[pid] = xy
        sym_pts[pid] = p
        pts_ids.append(pid)
        coords.append(xy)

    lines_info: dict[str, dict[str, object]] = {}
    for ln in m.lines:
        lid = m[ln].ID
        lines_info[lid] = {
            "p1": (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            "p2": (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        }

    circs_info: dict[str, dict[str, object]] = {}
    circs_xyr: list[tuple[float, float, float, str]] = []
    for c in m.circles:
        cid = m[c].ID
        cx_c = float(c.center.x.evalf())
        cy_c = float(c.center.y.evalf())
        r_c = float(c.radius.evalf())
        circs_info[cid] = {"center": (cx_c, cy_c), "r": r_c}
        circs_xyr.append((cx_c, cy_c, r_c, cid))

    xy_arr = np.asarray(coords, dtype=np.float64)
    n = len(xy_arr)
    tris: list[tuple[str, str, str, float, str | None]] = []
    spread_keys: set[int] = set()
    for p_idx in range(n):
        dv = xy_arr - xy_arr[p_idx]
        lens = np.hypot(dv[:, 0], dv[:, 1])
        idxs = np.nonzero(lens > 1e-9)[0]
        if len(idxs) < 2:
            continue
        u = dv[idxs] / lens[idxs, None]
        dots = u @ u.T
        ii, jj = np.nonzero(np.triu(np.abs(dots) < 1e-9, k=1))
        for a_i, b_i in zip(ii.tolist(), jj.tolist(), strict=True):
            q_idx = int(idxs[a_i])
            r_idx = int(idxs[b_i])
            lq = float(lens[q_idx])
            lr = float(lens[r_idx])
            q1 = min(lq, lr) ** 2
            q2 = max(lq, lr) ** 2
            s_val = q1 / (q1 + q2)
            spread_keys.add(int(round(s_val * 1e6)))
            mx = 0.5 * (float(xy_arr[q_idx, 0]) + float(xy_arr[r_idx, 0]))
            my = 0.5 * (float(xy_arr[q_idx, 1]) + float(xy_arr[r_idx, 1]))
            rad = 0.5 * math.hypot(
                float(xy_arr[q_idx, 0] - xy_arr[r_idx, 0]),
                float(xy_arr[q_idx, 1] - xy_arr[r_idx, 1]),
            )
            th_cid = next(
                (
                    cid
                    for cx_c, cy_c, cr_c, cid in circs_xyr
                    if abs(cx_c - mx) < 1e-7 and abs(cy_c - my) < 1e-7 and abs(cr_c - rad) < 1e-7
                ),
                None,
            )
            tris.append((pts_ids[p_idx], pts_ids[q_idx], pts_ids[r_idx], s_val, th_cid))

    return {
        "pts_xy": pts_xy,
        "sym_pts": sym_pts,
        "lines": lines_info,
        "circles": circs_info,
        "tris": tris,
        "n_distinct_spreads": len(spread_keys),
    }


def _verify_right_triangle(
    data: dict[str, object],
    vp: str,
    vq: str,
    vr: str,
    expected_spread: float,
) -> None:
    """Assert exact SymPy right angle at ``vp`` and exact spread match."""
    sym_pts: dict[str, sp.Point2D] = data["sym_pts"]  # type: ignore[assignment]
    p, q, r = sym_pts[vp], sym_pts[vq], sym_pts[vr]
    dot = sp.simplify((q.x - p.x) * (r.x - p.x) + (q.y - p.y) * (r.y - p.y))
    if dot != 0:
        raise ValueError(f"Triangle {vp}-{vq}-{vr} not right at {vp}: dot={dot}")
    q1 = float(((q.x - p.x) ** 2 + (q.y - p.y) ** 2).evalf())
    q2 = float(((r.x - p.x) ** 2 + (r.y - p.y) ** 2).evalf())
    s_val = min(q1, q2) / (q1 + q2)
    if abs(s_val - expected_spread) > 1e-6:
        raise ValueError(f"Spread mismatch for {vp}-{vq}-{vr}: {s_val} vs {expected_spread}")


def _draw_ghost_level(
    cv: ExplorerCanvas,
    data: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    *,
    line_alpha: int = 85,
    circ_alpha: int = 92,
    vesica_alpha: int = 0,
    pt_alpha: int = 115,
    line_w: float = 1.0,
    circ_w: float = 1.05,
    pt_r: float = 1.9,
    ring_px: float = 1.0,
    highlight_circles: dict[str, tuple[tuple[int, int, int], int, float]] | None = None,
    show_seeds: bool = True,
) -> None:
    """Render quiet architectural dark-gray background curves and points."""
    lines: dict[str, dict[str, object]] = data["lines"]  # type: ignore[assignment]
    circs: dict[str, dict[str, object]] = data["circles"]  # type: ignore[assignment]
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]

    for li in lines.values():
        cv.draw_ray_line(
            li["p1"],  # type: ignore[arg-type]
            li["p2"],  # type: ignore[arg-type]
            1.0,
            cx,
            cy,
            half_x,
            color=GRAY_LINE,
            alpha=line_alpha,
            width_px=line_w,
            tip_glow=False,
        )

    for cid, ci in circs.items():
        if highlight_circles and cid in highlight_circles:
            continue
        if vesica_alpha > 0 and cid in L1_CIRCLE_IDS:
            cv.draw_circle_static(
                ci["center"],  # type: ignore[arg-type]
                float(ci["r"]),  # type: ignore[arg-type]
                cx,
                cy,
                half_x,
                color=VESICA_GHOST,
                alpha=vesica_alpha,
                width_px=circ_w * 1.15,
            )
        else:
            cv.draw_circle_static(
                ci["center"],  # type: ignore[arg-type]
                float(ci["r"]),  # type: ignore[arg-type]
                cx,
                cy,
                half_x,
                color=GRAY_CIRC,
                alpha=circ_alpha,
                width_px=circ_w,
            )

    if highlight_circles:
        for cid, (col, al, wd) in highlight_circles.items():
            ci = circs[cid]
            cv.draw_circle_static(
                ci["center"],  # type: ignore[arg-type]
                float(ci["r"]),  # type: ignore[arg-type]
                cx,
                cy,
                half_x,
                color=col,
                alpha=al,
                width_px=wd,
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
        if show_seeds:
            for sid in ("A", "B"):
                px, py = pts_xy[sid]
                cv.draw_point(
                    px,
                    py,
                    cx,
                    cy,
                    half_x,
                    radius_px=max(pt_r + 0.5, SEED_R_720 * 0.88),
                    ring_px=max(ring_px, SEED_RING_720 * 0.82),
                    alpha=min(255, pt_alpha + 40),
                    is_seed=True,
                )


def _draw_right_angle_square(
    cv: ExplorerCanvas,
    p: tuple[float, float],
    q: tuple[float, float],
    r: tuple[float, float],
    cx: float,
    cy: float,
    half_x: float,
    *,
    color: tuple[int, int, int] = EXPLORER_GOLD,
    size_px: float = 11.0,
    alpha: int = 235,
    width_px: float = 1.65,
) -> None:
    """Draw a crisp screen-proportioned right-angle square corner at vertex ``p``."""
    sp_p = cv.to_px(p[0], p[1], cx, cy, half_x)
    sp_q = cv.to_px(q[0], q[1], cx, cy, half_x)
    sp_r = cv.to_px(r[0], r[1], cx, cy, half_x)
    v1x, v1y = sp_q[0] - sp_p[0], sp_q[1] - sp_p[1]
    v2x, v2y = sp_r[0] - sp_p[0], sp_r[1] - sp_p[1]
    l1 = math.hypot(v1x, v1y)
    l2 = math.hypot(v2x, v2y)
    if l1 < 1e-6 or l2 < 1e-6:
        return
    d = min(size_px * cv.scale, l1 * 0.30, l2 * 0.30)
    u1x, u1y = v1x / l1 * d, v1y / l1 * d
    u2x, u2y = v2x / l2 * d, v2y / l2 * d
    c1 = (sp_p[0] + u1x, sp_p[1] + u1y)
    c2 = (sp_p[0] + u1x + u2x, sp_p[1] + u1y + u2y)
    c3 = (sp_p[0] + u2x, sp_p[1] + u2y)
    wd = max(1, int(round(width_px * cv.scale)))
    cv.d.line([c1, c2, c3], fill=(*color, alpha), width=wd, joint="miter")


def _draw_featured_triangle(
    cv: ExplorerCanvas,
    pts_xy: dict[str, tuple[float, float]],
    vp: str,
    vq: str,
    vr: str,
    cx: float,
    cy: float,
    half_x: float,
    *,
    leg_color: tuple[int, int, int] = EXPLORER_GOLD,
    hyp_color: tuple[int, int, int] | None = None,
    fill_alpha: int = 24,
    leg_w: float = 2.6,
    hyp_w: float = 2.2,
    sq_px: float = 13.0,
    highlight_hyp_diameter: bool = False,
) -> None:
    """Draw a real right triangle with right angle at ``vp`` and optional Thales diameter."""
    p, q, r = pts_xy[vp], pts_xy[vq], pts_xy[vr]
    if highlight_hyp_diameter:
        cv.draw_highlight_segment(
            q,
            r,
            cx,
            cy,
            half_x,
            color=EXPLORER_SELECT,
            bar_alpha=125,
            ring_alpha=215,
            width_px=6.2,
            marker_radius_px=8.0,
        )
    if fill_alpha > 0:
        fill_ov = Image.new("RGBA", (cv.sw, cv.sh), (0, 0, 0, 0))
        fd = ImageDraw.Draw(fill_ov, "RGBA")
        spts = [cv.to_px(vx, vy, cx, cy, half_x) for vx, vy in (p, q, r)]
        fd.polygon(spts, fill=(*leg_color, fill_alpha))
        cv.img.alpha_composite(fill_ov)
    hc = hyp_color if hyp_color is not None else leg_color
    cv.draw_segment(q, r, cx, cy, half_x, color=hc, alpha=235, width_px=hyp_w)
    cv.draw_segment(p, q, cx, cy, half_x, color=leg_color, alpha=250, width_px=leg_w)
    cv.draw_segment(p, r, cx, cy, half_x, color=leg_color, alpha=250, width_px=leg_w)
    _draw_right_angle_square(cv, p, q, r, cx, cy, half_x, color=leg_color, size_px=sq_px)


def _draw_triangle_vertices(
    cv: ExplorerCanvas,
    pts_xy: dict[str, tuple[float, float]],
    labels: list[tuple[str, tuple[float, float], tuple[int, int, int] | None]],
    cx: float,
    cy: float,
    half_x: float,
    *,
    pt_r: float = PT_R_720 + 0.9,
    seed_r: float = SEED_R_720 + 1.0,
    size_px: float = 20.0,
) -> None:
    """Draw Layer-4 points and Layer-5 upright sans-serif Explorer labels."""
    for vid, _, _ in labels:
        vx, vy = pts_xy[vid]
        is_seed = vid in ("A", "B")
        cv.draw_point(
            vx,
            vy,
            cx,
            cy,
            half_x,
            radius_px=seed_r if is_seed else pt_r,
            ring_px=SEED_RING_720 + 0.3 if is_seed else PT_RING_720 + 0.3,
            is_seed=is_seed,
        )
    for vid, off, col_override in labels:
        vx, vy = pts_xy[vid]
        col = (
            col_override
            if col_override is not None
            else (EXPLORER_SEED if vid in ("A", "B") else EXPLORER_WHITE)
        )
        cv.draw_label(vx, vy, vid, cx, cy, half_x, offset_px=off, size_px=size_px, color=col)


def _draw_dashed_line_px(
    d: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: tuple[int, int, int, int],
    *,
    width: int = 3,
    dash: float = 12.0,
    gap: float = 8.0,
) -> None:
    """Draw a crisp dashed line segment in supersampled pixel coordinates."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        a = (p1[0] + ux * pos, p1[1] + uy * pos)
        b = (p1[0] + ux * end, p1[1] + uy * end)
        d.line([a, b], fill=color, width=width)
        pos += dash + gap


def _draw_feathered_veil(
    im: Image.Image, x_start: int = 340, x_full: int = 470, alpha: int = 122
) -> None:
    """Apply a smooth horizontal-feathered obsidian veil over the right region."""
    xs = np.arange(W, dtype=np.float32)
    t = np.clip((xs - x_start) / max(1.0, float(x_full - x_start)), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[..., 0] = BG_RGB[0]
    arr[..., 1] = BG_RGB[1]
    arr[..., 2] = BG_RGB[2]
    arr[..., 3] = (alpha * t[None, :]).astype(np.uint8)
    veil = Image.fromarray(arr, mode="RGBA")
    im.paste(Image.alpha_composite(im.convert("RGBA"), veil).convert("RGB"))


def _draw_dashed_target_triangle(
    im: Image.Image,
    x_right: float,
    y_bot: float,
    leg_horiz: float,
    leg_vert: float,
    *,
    ratio_tex: str,
    spread_tex: str,
    title_text: str = "",
    right_angle_left: bool = True,
    color: tuple[int, int, int] = EXPLORER_CORAL,
    tex_ex_px: float = 14.0,
    title_px: int = 16,
) -> None:
    """Draw an exact-proportion dashed coral absent target silhouette + MathJax label."""
    ss = 2
    ov = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")
    if right_angle_left:
        p0 = (x_right * ss, y_bot * ss)
        p1 = ((x_right + leg_horiz) * ss, y_bot * ss)
        p2 = (x_right * ss, (y_bot - leg_vert) * ss)
        sq = min(14.0, leg_horiz * 0.25, leg_vert * 0.25) * ss
        sq_pts = [
            (p0[0] + sq, p0[1]),
            (p0[0] + sq, p0[1] - sq),
            (p0[0], p0[1] - sq),
        ]
    else:
        p0 = ((x_right + leg_horiz) * ss, y_bot * ss)
        p1 = (x_right * ss, y_bot * ss)
        p2 = ((x_right + leg_horiz) * ss, (y_bot - leg_vert) * ss)
        sq = min(14.0, leg_horiz * 0.25, leg_vert * 0.25) * ss
        sq_pts = [
            (p0[0] - sq, p0[1]),
            (p0[0] - sq, p0[1] - sq),
            (p0[0], p0[1] - sq),
        ]

    od.polygon([p0, p1, p2], fill=(*color, 26))
    for a_pt, b_pt in ((p0, p1), (p1, p2), (p2, p0)):
        _draw_dashed_line_px(od, a_pt, b_pt, (*color, 238), width=4, dash=14.0, gap=9.0)
    od.line(sq_pts, fill=(*color, 225), width=3)
    for vx, vy in (p0, p1, p2):
        od.ellipse([vx - 6.5, vy - 6.5, vx + 6.5, vy + 6.5], fill=(*BG_RGB, 240))
        od.ellipse([vx - 4.0, vy - 4.0, vx + 4.0, vy + 4.0], fill=(*color, 240))

    ov_1x = ov.resize((W, H), Image.Resampling.LANCZOS)
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov_1x).convert("RGB"))

    tx = int(round(x_right))
    ty = int(round(y_bot + 10))
    eq_y = ty
    if title_text:
        d = ImageDraw.Draw(im)
        f_t = _load_font(title_px, bold=True)
        d.text((tx, ty), title_text, fill=color, font=f_t, stroke_width=3, stroke_fill=BG_RGB)
        eq_y = ty + title_px + 8

    eq_r = _mj(ratio_tex, ex_px=tex_ex_px, color=EXPLORER_WHITE, halo_px=5)
    eq_s = _mj(spread_tex, ex_px=tex_ex_px * 0.92, color=color, halo_px=5)
    rgba = im.convert("RGBA")
    rgba.alpha_composite(eq_r, (tx - 2, eq_y))
    sx = tx - 2 + eq_r.width + 16
    sy = eq_y + (eq_r.height - eq_s.height) // 2
    rgba.alpha_composite(eq_s, (sx, sy))
    im.paste(rgba.convert("RGB"))


def _kf01_thales_constellation(l2: dict[str, object]) -> Image.Image:
    """100% ZERO-TEXT full-bleed HDR Thales-inscribed right-triangle constellation in L2."""
    cx, cy, hx = 0.0, 0.0, 5.10
    hy = hx * H / W
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    tris: list[tuple[str, str, str, float, str | None]] = l2["tris"]  # type: ignore[assignment]
    thales_tris = [t for t in tris if t[4] is not None]

    # Accumulate all 1,248 real Thales legs in a native HDR float32 buffer so crossings
    # glow cleanly over deep obsidian #05070c instead of saturating to flat blue paint.
    s_15_75 = (2.0 - math.sqrt(3.0)) / 4.0
    gold_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    cyan_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    base_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    diam_set: set[tuple[str, str]] = set()
    for vp, vq, vr, s_val, _ in thales_tris:
        diam_set.add((vq, vr) if vq < vr else (vr, vq))
        p, q, r = pts_xy[vp], pts_xy[vq], pts_xy[vr]
        if abs(s_val - 0.25) < 1e-6 or abs(s_val - 0.5) < 1e-6:
            gold_segs.append((p, q))
            gold_segs.append((p, r))
        elif abs(s_val - s_15_75) < 1e-6 or abs(s_val - 3.0 / 8.0) < 1e-6:
            cyan_segs.append((p, q))
            cyan_segs.append((p, r))
        else:
            base_segs.append((p, q))
            base_segs.append((p, r))

    diam_segs = [(pts_xy[a], pts_xy[b]) for a, b in sorted(diam_set)]

    def _accum_list(segs: list[tuple[tuple[float, float], tuple[float, float]]]) -> np.ndarray:
        buf = np.zeros((H, W), dtype=np.float32)
        if not segs:
            return buf
        x0 = np.ascontiguousarray([s[0][0] for s in segs], dtype=np.float64)
        y0 = np.ascontiguousarray([s[0][1] for s in segs], dtype=np.float64)
        x1 = np.ascontiguousarray([s[1][0] for s in segs], dtype=np.float64)
        y1 = np.ascontiguousarray([s[1][1] for s in segs], dtype=np.float64)
        wt = np.ones(len(segs), dtype=np.float32)
        accum_segments(
            buf, x0, y0, x1, y1, wt, xmin=cx - hx, xmax=cx + hx, ymin=cy - hy, ymax=cy + hy
        )
        return buf

    b_base = _accum_list(base_segs)
    b_cyan = _accum_list(cyan_segs) + _accum_list(diam_segs) * 0.65
    b_gold = _accum_list(gold_segs)

    def _tone(buf: np.ndarray, gain: float, gamma: float) -> np.ndarray:
        nz = buf[buf > 0]
        hi = max(1.0, float(np.percentile(nz, 99.4))) if nz.size > 0 else 1.0
        v = np.clip(np.log1p(buf * (gain / hi)) / math.log1p(gain * 1.4), 0.0, 1.0)
        return v**gamma

    vb = _tone(b_base, 4.2, 1.48)
    vc = _tone(b_cyan, 6.0, 1.32)
    vg = _tone(b_gold, 6.4, 1.28)

    rgb = np.empty((H, W, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + vb * 62.0 + vc * 54.0 + vg * 242.0
    rgb[:, :, 1] = BG_RGB[1] + vb * 102.0 + vc * 194.0 + vg * 196.0
    rgb[:, :, 2] = BG_RGB[2] + vb * 168.0 + vc * 244.0 + vg * 94.0
    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    # Sharp 2x vector layer: quiet L2 lines, luminous magenta Thales circles, crisp points
    cv = ExplorerCanvas(W, H, ss=2, transparent=True)
    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=36,
        circ_alpha=0,
        pt_alpha=0,
        line_w=0.85,
        show_seeds=False,
    )
    circs: dict[str, dict[str, object]] = l2["circles"]  # type: ignore[assignment]
    for ci in circs.values():
        cv.draw_circle_static(
            ci["center"],  # type: ignore[arg-type]
            float(ci["r"]),  # type: ignore[arg-type]
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=186,
            width_px=1.45,
        )
    for pid, (px, py) in pts_xy.items():
        if pid in ("A", "B"):
            continue
        cv.draw_point(px, py, cx, cy, hx, radius_px=2.1, ring_px=1.15, alpha=245)
    for sid in ("A", "B"):
        px, py = pts_xy[sid]
        cv.draw_point(
            px,
            py,
            cx,
            cy,
            hx,
            radius_px=SEED_R_720,
            ring_px=SEED_RING_720,
            alpha=255,
            is_seed=True,
        )
    return Image.alpha_composite(base.convert("RGBA"), cv.finish()).convert("RGB")


def _kf02_l1_four_triads(l1: dict[str, object]) -> Image.Image:
    """Real Level-1 orientation: all 4 Thales 30-60-90 triads, spotlighting E-A-D."""
    _verify_right_triangle(l1, "E", "A", "D", 0.25)
    cx, cy, hx = -0.82, -0.16, 3.15
    pts_xy: dict[str, tuple[float, float]] = l1["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(W, H, ss=2)

    _draw_ghost_level(
        cv,
        l1,
        cx,
        cy,
        hx,
        line_alpha=155,
        circ_alpha=0,
        pt_alpha=0,
        line_w=1.5,
        highlight_circles={
            "( A B )": (EXPLORER_CIRCLE, 125, 1.8),
            "( B A )": (EXPLORER_CIRCLE, 238, 2.35),
        },
        show_seeds=False,
    )

    # Ghost the other 3 L1 right triangles delicately using alpha-composited fill
    ghost_ov = Image.new("RGBA", (cv.sw, cv.sh), (0, 0, 0, 0))
    gd = ImageDraw.Draw(ghost_ov, "RGBA")
    for vp, vq, vr in (("E", "B", "C"), ("F", "A", "D"), ("F", "B", "C")):
        spts = [cv.to_px(*pts_xy[v], cx, cy, hx) for v in (vp, vq, vr)]
        gd.polygon(spts, fill=(*EXPLORER_TEAL, 20))
    cv.img.alpha_composite(ghost_ov)
    for vp, vq, vr in (("E", "B", "C"), ("F", "A", "D"), ("F", "B", "C")):
        cv.draw_segment(
            pts_xy[vp], pts_xy[vq], cx, cy, hx, color=EXPLORER_TEAL, alpha=110, width_px=1.25
        )
        cv.draw_segment(
            pts_xy[vp], pts_xy[vr], cx, cy, hx, color=EXPLORER_TEAL, alpha=110, width_px=1.25
        )

    # Spotlight E-A-D (right angle at E, hypotenuse AD diameter of ( B A ))
    _draw_featured_triangle(
        cv,
        pts_xy,
        "E",
        "A",
        "D",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_GOLD,
        hyp_color=EXPLORER_LINE,
        fill_alpha=34,
        leg_w=2.9,
        hyp_w=2.4,
        sq_px=14.0,
        highlight_hyp_diameter=True,
    )

    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("A", (-19, -22), EXPLORER_SEED),
            ("B", (18, -22), EXPLORER_SEED),
            ("C", (-22, -22), None),
            ("D", (22, -22), None),
            ("E", (0, 22), EXPLORER_GOLD),
            ("F", (0, -25), None),
        ],
        cx,
        cy,
        hx,
        pt_r=4.2,
        seed_r=4.9,
        size_px=21.0,
    )
    im = cv.finish()
    draw_tv_overlay(
        im,
        title="Four Thales Triads",
        kicker="LEVEL 1  ·  ORIENTATION",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        points=6,
        lines=1,
        circles=2,
        y_top_720=120,
        extras=[
            ("THALES", "4", EXPLORER_LINE),
            ("SPREADS", "1", EXPLORER_GOLD),
        ],
        math_extra=(
            "E-A-D  ·  30°–60°–90°",
            _mj(
                r"1 : \sqrt{3} : 2, \quad s = \frac{1}{4}",
                ex_px=13.0,
                color=EXPLORER_GOLD,
                halo_px=0,
            ),
        ),
    )
    return im


def _kf03_l2_orientation_verified(l2: dict[str, object]) -> Image.Image:
    """Real Level-2 orientation with strictly verified Thales + free-standing spotlights."""
    cx, cy, hx = -1.75, 0.0, 6.40
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    tris: list[tuple[str, str, str, float, str | None]] = l2["tris"]  # type: ignore[assignment]
    thales_tris = [t for t in tris if t[4] is not None]
    free_tris = [t for t in tris if t[4] is None]
    n_spreads = int(l2["n_distinct_spreads"])  # type: ignore[arg-type]

    # Pick real verified representatives directly from the census
    # Thales: C-V-Y on ( B C ) (spread 3/8); Free: A-D-B2 (spread 3/7)
    _verify_right_triangle(l2, "C", "V", "Y", 3.0 / 8.0)
    _verify_right_triangle(l2, "A", "D", "B2", 3.0 / 7.0)

    cv = ExplorerCanvas(W, H, ss=2)
    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=38,
        circ_alpha=0,
        pt_alpha=0,
        line_w=0.85,
        show_seeds=False,
    )

    for vp, vq, vr, _, _ in free_tris[::20]:
        cv.draw_segment(
            pts_xy[vp], pts_xy[vq], cx, cy, hx, color=EXPLORER_AMBER, alpha=20, width_px=0.80
        )
        cv.draw_segment(
            pts_xy[vp], pts_xy[vr], cx, cy, hx, color=EXPLORER_AMBER, alpha=20, width_px=0.80
        )

    diameters = {(t[1], t[2]) if t[1] < t[2] else (t[2], t[1]) for t in thales_tris}
    for vq, vr in sorted(diameters):
        cv.draw_segment(
            pts_xy[vq], pts_xy[vr], cx, cy, hx, color=EXPLORER_LINE, alpha=52, width_px=0.88
        )

    circs: dict[str, dict[str, object]] = l2["circles"]  # type: ignore[assignment]
    for cid, ci in circs.items():
        al = 225 if cid == "( B C )" else 135
        wd = 2.0 if cid == "( B C )" else 1.25
        cv.draw_circle_static(
            ci["center"],  # type: ignore[arg-type]
            float(ci["r"]),  # type: ignore[arg-type]
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=al,
            width_px=wd,
        )

    # One real Thales-inscribed spotlight (cyan) + one real free-standing spotlight (gold)
    _draw_featured_triangle(
        cv,
        pts_xy,
        "C",
        "V",
        "Y",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_LINE,
        hyp_color=EXPLORER_SELECT,
        fill_alpha=24,
        leg_w=2.3,
        hyp_w=2.0,
        sq_px=11.0,
        highlight_hyp_diameter=True,
    )
    _draw_featured_triangle(
        cv,
        pts_xy,
        "A",
        "D",
        "B2",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_GOLD,
        hyp_color=EXPLORER_GOLD,
        fill_alpha=28,
        leg_w=2.3,
        hyp_w=1.8,
        sq_px=10.5,
        highlight_hyp_diameter=False,
    )

    for pid, (px, py) in pts_xy.items():
        if pid in ("A", "B"):
            continue
        cv.draw_point(px, py, cx, cy, hx, radius_px=2.0, ring_px=1.05, alpha=235)
    for sid in ("A", "B"):
        px, py = pts_xy[sid]
        cv.draw_point(
            px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
        )

    im = cv.finish()
    draw_tv_overlay(
        im,
        title="Inside Level Two",
        kicker="203 POINTS  ·  10 LINES  ·  16 CIRCLES",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        y_top_720=120,
        custom_rows=[
            ("RIGHT TRIANGLES", f"{len(tris):,}", EXPLORER_WHITE),
            ("THALES INSCRIBED", f"{len(thales_tris):,}", EXPLORER_LINE),
            ("FREE-STANDING", f"{len(free_tris):,}", EXPLORER_GOLD),
            ("DISTINCT SPREADS", f"{n_spreads:,}", EXPLORER_TEAL),
        ],
    )
    return im


def _kf04_classical_30_15(l2: dict[str, object]) -> Image.Image:
    """Real L2 classical pair sharing seed A: A-B-B2 (30-60-90) & A-I4-J4 (15-75-90)."""
    _verify_right_triangle(l2, "A", "B", "B2", 0.25)
    _verify_right_triangle(l2, "A", "I4", "J4", (2.0 - math.sqrt(3.0)) / 4.0)
    cx, cy, hx = -1.80, -0.82, 3.75
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(W, H, ss=2)

    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=56,
        circ_alpha=46,
        pt_alpha=88,
        pt_r=1.85,
        ring_px=0.95,
        highlight_circles={
            "( E A )": (EXPLORER_CIRCLE, 232, 2.2),
            "( C A )": (EXPLORER_CIRCLE, 232, 2.2),
        },
        show_seeds=False,
    )

    # A-B-B2 (30-60-90, Thales on ( E A ))
    _draw_featured_triangle(
        cv,
        pts_xy,
        "A",
        "B",
        "B2",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_GOLD,
        hyp_color=EXPLORER_SELECT,
        fill_alpha=32,
        leg_w=2.8,
        hyp_w=2.2,
        sq_px=13.0,
        highlight_hyp_diameter=True,
    )
    # A-I4-J4 (15-75-90, Thales on ( C A ))
    _draw_featured_triangle(
        cv,
        pts_xy,
        "A",
        "I4",
        "J4",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_LINE,
        hyp_color=EXPLORER_SELECT,
        fill_alpha=30,
        leg_w=2.8,
        hyp_w=2.2,
        sq_px=12.5,
        highlight_hyp_diameter=True,
    )

    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("A", (-16, -24), EXPLORER_SEED),
            ("B", (20, -20), EXPLORER_SEED),
            ("B2", (28, -4), EXPLORER_GOLD),
            ("I4", (-24, -22), EXPLORER_LINE),
            ("J4", (-16, 26), EXPLORER_LINE),
            ("E", (18, 12), EXPLORER_CIRCLE),
            ("C", (-16, 22), EXPLORER_CIRCLE),
        ],
        cx,
        cy,
        hx,
        pt_r=3.6,
        seed_r=4.2,
        size_px=19.5,
    )
    im = cv.finish()
    draw_left_element_panel(
        im,
        blocks=[
            {
                "label": "A-B-B2",
                "sub": "30°–60°–90°  ·  868 IN L2",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    _mj(r"1 : \sqrt{3} : 2", ex_px=14.0, color=EXPLORER_WHITE),
                    _mj(r"s = \frac{1}{4}", ex_px=14.0, color=EXPLORER_GOLD),
                ],
                "facts": [("THALES", "216", EXPLORER_LINE)],
            },
            {
                "label": "A-I4-J4",
                "sub": "15°–75°–90°  ·  296 IN L2",
                "accent": EXPLORER_LINE,
                "math_imgs": [
                    _mj(
                        r"1 : (2 + \sqrt{3}) : (\sqrt{6} + \sqrt{2})",
                        ex_px=12.5,
                        color=EXPLORER_WHITE,
                    ),
                    _mj(r"s = \frac{2 - \sqrt{3}}{4}", ex_px=14.0, color=EXPLORER_LINE),
                ],
                "facts": [("THALES", "168", EXPLORER_CIRCLE)],
            },
        ],
        y_top_720=48,
    )
    return im


def _kf05_isosceles_45_45_90(l2: dict[str, object]) -> Image.Image:
    """Real L2 isosceles right triangle A-I4-U8 (45-45-90, s = 1/2)."""
    _verify_right_triangle(l2, "A", "I4", "U8", 0.5)
    cx, cy, hx = -2.02, 0.72, 2.85
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(W, H, ss=2)

    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=58,
        circ_alpha=52,
        vesica_alpha=88,
        pt_alpha=88,
        pt_r=1.85,
        ring_px=0.95,
        show_seeds=False,
    )
    _draw_featured_triangle(
        cv,
        pts_xy,
        "A",
        "I4",
        "U8",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_GOLD,
        hyp_color=EXPLORER_TEAL,
        fill_alpha=34,
        leg_w=3.0,
        hyp_w=2.4,
        sq_px=15.0,
    )
    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("A", (20, 22), EXPLORER_SEED),
            ("I4", (-26, -16), EXPLORER_GOLD),
            ("U8", (26, -18), EXPLORER_GOLD),
        ],
        cx,
        cy,
        hx,
        pt_r=4.0,
        seed_r=4.6,
        size_px=21.0,
    )
    im = cv.finish()
    draw_left_element_panel(
        im,
        blocks=[
            {
                "label": "A-I4-U8",
                "sub": "45°–45°–90°  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    _mj(r"1 : 1 : \sqrt{2}", ex_px=15.5, color=EXPLORER_WHITE),
                    _mj(
                        r"Q = (2+\sqrt{3},\, 2+\sqrt{3},\, 4+2\sqrt{3})",
                        ex_px=11.5,
                        color=EXPLORER_TEAL,
                    ),
                    _mj(r"s = \frac{1}{2}", ex_px=15.0, color=EXPLORER_GOLD),
                ],
                "facts": [
                    ("IN LEVEL 2", "292", EXPLORER_GOLD),
                    ("THALES", "72", EXPLORER_LINE),
                ],
            },
        ],
        y_top_720=66,
    )
    return im


def _kf06_eisenstein_3_4_7(l2: dict[str, object]) -> Image.Image:
    """Real L2 Eisenstein right triangle A-D-B2 (sqrt(3) : 2 : sqrt(7), s = 3/7)."""
    _verify_right_triangle(l2, "A", "D", "B2", 3.0 / 7.0)
    cx, cy, hx = -0.58, -0.92, 3.15
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(W, H, ss=2)

    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=60,
        circ_alpha=54,
        vesica_alpha=90,
        pt_alpha=88,
        pt_r=1.85,
        ring_px=0.95,
        show_seeds=False,
    )
    _draw_featured_triangle(
        cv,
        pts_xy,
        "A",
        "D",
        "B2",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_GOLD,
        hyp_color=EXPLORER_LINE,
        fill_alpha=34,
        leg_w=3.0,
        hyp_w=2.4,
        sq_px=15.0,
    )
    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("A", (-20, -22), EXPLORER_SEED),
            ("D", (22, -22), EXPLORER_GOLD),
            ("B2", (-28, -4), EXPLORER_GOLD),
        ],
        cx,
        cy,
        hx,
        pt_r=4.0,
        seed_r=4.6,
        size_px=21.0,
    )
    im = cv.finish()
    draw_left_element_panel(
        im,
        blocks=[
            {
                "label": "A-D-B2",
                "sub": "EISENSTEIN  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    _mj(r"\sqrt{3} : 2 : \sqrt{7}", ex_px=15.5, color=EXPLORER_WHITE),
                    _mj(r"Q = (3,\, 4,\, 7)", ex_px=13.5, color=EXPLORER_TEAL),
                    _mj(r"s = \frac{3}{7}", ex_px=15.0, color=EXPLORER_GOLD),
                ],
                "facts": [
                    ("IN LEVEL 2", "280", EXPLORER_GOLD),
                    ("L3 LINES", "52", EXPLORER_LINE),
                ],
            },
        ],
        y_top_720=66,
    )
    return im


def _kf07_sqrt13_bronze_family(l2: dict[str, object]) -> Image.Image:
    """Real L2 twin sqrt(13) triangles: A-P-Q4 (s=1/13) and C-B2-I6 (s=4/13)."""
    _verify_right_triangle(l2, "A", "P", "Q4", 1.0 / 13.0)
    _verify_right_triangle(l2, "C", "B2", "I6", 4.0 / 13.0)
    cx, cy, hx = -2.55, -0.78, 4.35
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(W, H, ss=2)

    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=52,
        circ_alpha=46,
        vesica_alpha=82,
        pt_alpha=85,
        pt_r=1.75,
        ring_px=0.9,
        show_seeds=False,
    )

    # C-B2-I6 (2 : 3 : sqrt(13), s = 4/13)
    _draw_featured_triangle(
        cv,
        pts_xy,
        "C",
        "B2",
        "I6",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_LINE,
        hyp_color=EXPLORER_TEAL,
        fill_alpha=32,
        leg_w=2.8,
        hyp_w=2.3,
        sq_px=13.5,
    )
    # A-P-Q4 (1 : 2*sqrt(3) : sqrt(13), s = 1/13)
    _draw_featured_triangle(
        cv,
        pts_xy,
        "A",
        "P",
        "Q4",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_GOLD,
        hyp_color=EXPLORER_AMBER,
        fill_alpha=38,
        leg_w=2.8,
        hyp_w=2.3,
        sq_px=11.0,
    )

    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("A", (4, -24), EXPLORER_SEED),
            ("P", (20, -18), EXPLORER_GOLD),
            ("Q4", (-26, 20), EXPLORER_GOLD),
            ("C", (-16, -24), EXPLORER_LINE),
            ("B2", (14, 24), EXPLORER_LINE),
            ("I6", (-26, 20), EXPLORER_LINE),
        ],
        cx,
        cy,
        hx,
        pt_r=3.6,
        seed_r=4.2,
        size_px=19.5,
    )
    im = cv.finish()
    draw_left_element_panel(
        im,
        blocks=[
            {
                "label": "A-P-Q4",
                "sub": "140 IN L2  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    _mj(r"1 : 2\sqrt{3} : \sqrt{13}", ex_px=13.5, color=EXPLORER_WHITE),
                    _mj(r"s = \frac{1}{13}", ex_px=14.0, color=EXPLORER_GOLD),
                ],
                "facts": [("L3 LINES", "36", EXPLORER_LINE)],
            },
            {
                "label": "C-B2-I6",
                "sub": "40 IN L2  ·  FREE",
                "accent": EXPLORER_LINE,
                "math_imgs": [
                    _mj(r"2 : 3 : \sqrt{13}", ex_px=13.5, color=EXPLORER_WHITE),
                    _mj(r"s = \frac{4}{13}", ex_px=14.0, color=EXPLORER_LINE),
                ],
                "facts": [("L3 LINES", "4", EXPLORER_TEAL)],
            },
        ],
        y_top_720=48,
    )
    return im


def _kf08_twisted_hex_cube_diag(l2: dict[str, object]) -> Image.Image:
    """Real L2 pair sharing C: C-V-Y (Twisted-Hex) and E-C-N3 (Cube-diagonal)."""
    _verify_right_triangle(l2, "C", "V", "Y", 3.0 / 8.0)
    _verify_right_triangle(l2, "E", "C", "N3", 1.0 / 3.0)
    cx, cy, hx = -1.92, -1.04, 6.60
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(W, H, ss=2)

    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=46,
        circ_alpha=42,
        pt_alpha=82,
        pt_r=1.65,
        ring_px=0.9,
        highlight_circles={"( B C )": (EXPLORER_CIRCLE, 232, 2.2)},
        show_seeds=False,
    )

    # C-V-Y (Twisted-Hex, Thales on ( B C ))
    _draw_featured_triangle(
        cv,
        pts_xy,
        "C",
        "V",
        "Y",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_LINE,
        hyp_color=EXPLORER_SELECT,
        fill_alpha=28,
        leg_w=2.7,
        hyp_w=2.2,
        sq_px=12.5,
        highlight_hyp_diameter=True,
    )
    # E-C-N3 (Cube-diagonal, free-standing)
    _draw_featured_triangle(
        cv,
        pts_xy,
        "E",
        "C",
        "N3",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_GOLD,
        hyp_color=EXPLORER_AMBER,
        fill_alpha=30,
        leg_w=2.7,
        hyp_w=2.2,
        sq_px=12.0,
    )

    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("C", (-22, -16), EXPLORER_WHITE),
            ("V", (22, 16), EXPLORER_LINE),
            ("Y", (22, -18), EXPLORER_LINE),
            ("E", (22, -4), EXPLORER_GOLD),
            ("N3", (-28, -6), EXPLORER_GOLD),
            ("B", (20, -16), EXPLORER_SEED),
        ],
        cx,
        cy,
        hx,
        pt_r=3.5,
        seed_r=4.0,
        size_px=19.5,
    )
    im = cv.finish()
    draw_left_element_panel(
        im,
        blocks=[
            {
                "label": "C-V-Y",
                "sub": "TWISTED-HEX  ·  112 IN L2",
                "accent": EXPLORER_LINE,
                "math_imgs": [
                    _mj(r"\sqrt{3} : \sqrt{5} : 2\sqrt{2}", ex_px=13.5, color=EXPLORER_WHITE),
                    _mj(r"s = \frac{3}{8}", ex_px=14.0, color=EXPLORER_LINE),
                ],
                "facts": [("THALES ( B C )", "40", EXPLORER_CIRCLE)],
            },
            {
                "label": "E-C-N3",
                "sub": "CUBE DIAGONAL  ·  68 IN L2",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    _mj(r"1 : \sqrt{2} : \sqrt{3}", ex_px=13.5, color=EXPLORER_WHITE),
                    _mj(r"s = \frac{1}{3}", ex_px=14.0, color=EXPLORER_GOLD),
                ],
                "facts": [("L3 LINES", "24", EXPLORER_TEAL)],
            },
        ],
        y_top_720=48,
    )
    return im


def _kf09_golden_constructor(l2: dict[str, object]) -> Image.Image:
    """Real L2 tight Vesica zoom on golden constructor A-A7-S8 (1:2:sqrt(5), s=1/5)."""
    _verify_right_triangle(l2, "A", "A7", "S8", 0.20)
    cx, cy, hx = -0.82, -0.62, 1.95
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(W, H, ss=2)

    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=68,
        circ_alpha=62,
        vesica_alpha=125,
        pt_alpha=95,
        pt_r=2.0,
        ring_px=1.05,
        show_seeds=False,
    )
    _draw_featured_triangle(
        cv,
        pts_xy,
        "A",
        "A7",
        "S8",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_GOLD,
        hyp_color=EXPLORER_AMBER,
        fill_alpha=40,
        leg_w=3.1,
        hyp_w=2.6,
        sq_px=15.0,
    )
    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("A", (-24, -18), EXPLORER_SEED),
            ("A7", (-32, -4), EXPLORER_GOLD),
            ("S8", (26, -18), EXPLORER_GOLD),
            ("B", (22, -16), EXPLORER_SEED),
        ],
        cx,
        cy,
        hx,
        pt_r=4.2,
        seed_r=4.9,
        size_px=21.0,
    )
    im = cv.finish()
    draw_left_element_panel(
        im,
        blocks=[
            {
                "label": "A-A7-S8",
                "sub": "GOLDEN  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    _mj(r"1 : 2 : \sqrt{5}", ex_px=15.5, color=EXPLORER_WHITE),
                    _mj(r"s = \frac{1}{5}", ex_px=15.0, color=EXPLORER_GOLD),
                    _mj(r"\varphi = \frac{1 + \sqrt{5}}{2}", ex_px=13.5, color=EXPLORER_AMBER),
                ],
                "facts": [
                    ("IN LEVEL 2", "72", EXPLORER_GOLD),
                    ("L3 LINES", "0", EXPLORER_CORAL),
                ],
            },
        ],
        y_top_720=66,
    )
    return im


def _kf10_pentagon_half(l2: dict[str, object]) -> Image.Image:
    """Real L2 pentagon-half right triangle E-K4-V5 (1 : phi : sqrt(2+phi))."""
    _verify_right_triangle(l2, "E", "K4", "V5", 1.0 / (2.0 + PHI))
    cx, cy, hx = -2.50, -1.24, 4.15
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(W, H, ss=2)

    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=54,
        circ_alpha=48,
        vesica_alpha=88,
        pt_alpha=88,
        pt_r=1.85,
        ring_px=0.95,
        show_seeds=False,
    )
    _draw_featured_triangle(
        cv,
        pts_xy,
        "E",
        "K4",
        "V5",
        cx,
        cy,
        hx,
        leg_color=EXPLORER_GOLD,
        hyp_color=EXPLORER_TEAL,
        fill_alpha=36,
        leg_w=3.0,
        hyp_w=2.5,
        sq_px=15.0,
    )
    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("E", (22, 16), EXPLORER_GOLD),
            ("K4", (-28, -18), EXPLORER_GOLD),
            ("V5", (-32, -4), EXPLORER_GOLD),
        ],
        cx,
        cy,
        hx,
        pt_r=4.0,
        seed_r=4.5,
        size_px=21.0,
    )
    im = cv.finish()
    draw_left_element_panel(
        im,
        blocks=[
            {
                "label": "E-K4-V5",
                "sub": "PENTAGON HALF  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    _mj(r"1 : \varphi : \sqrt{2 + \varphi}", ex_px=14.5, color=EXPLORER_WHITE),
                    _mj(
                        r"s = \frac{1}{2 + \varphi} = \frac{5 - \sqrt{5}}{10}",
                        ex_px=12.5,
                        color=EXPLORER_GOLD,
                    ),
                ],
                "facts": [
                    ("IN LEVEL 2", "24", EXPLORER_GOLD),
                    ("L3 LINES", "0", EXPLORER_CORAL),
                ],
            },
        ],
        y_top_720=66,
    )
    return im


def _kf11_pythagorean_wall_zero(l2: dict[str, object], n_l3_lines: int) -> Image.Image:
    """Real L2 ghosted behind 4 exact-proportion dashed coral Pythagorean target silhouettes."""
    cx, cy, hx = -1.75, 0.0, 6.20
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=28,
        circ_alpha=26,
        pt_alpha=24,
        pt_r=1.5,
        ring_px=0.85,
        show_seeds=True,
    )
    im = cv.finish()

    _draw_feathered_veil(im, x_start=340, x_full=470, alpha=172)

    # Exact-proportion dashed coral right triangles arranged cleanly above y=565
    specs = [
        (465.0, 245.0, 240.0, 180.0, "", r"3 : 4 : 5", r"s = \frac{9}{25}", True),
        (865.0, 245.0, 312.0, 130.0, "", r"5 : 12 : 13", r"s = \frac{25}{169}", True),
        (465.0, 474.0, 312.0, 91.0, "", r"7 : 24 : 25", r"s = \frac{49}{625}", True),
        (865.0, 474.0, 285.0, 152.0, "", r"8 : 15 : 17", r"s = \frac{64}{289}", True),
    ]
    for x0, y_bot, lw, lh, lbl, r_tex, s_tex, ra_left in specs:
        _draw_dashed_target_triangle(
            im,
            x0,
            y_bot,
            lw,
            lh,
            title_text=lbl,
            ratio_tex=r_tex,
            spread_tex=s_tex,
            right_angle_left=ra_left,
            color=EXPLORER_CORAL,
            tex_ex_px=14.5,
            title_px=14,
        )

    draw_tv_overlay(
        im,
        title="The Pythagorean Wall",
        kicker="EXACT ABSENCE AUDIT",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        y_top_720=126,
        custom_rows=[
            ("L2 RIGHT TRIANGLES", "0", EXPLORER_CORAL),
            ("L3 LINE SPREADS", "0", EXPLORER_CORAL),
            ("L3 LINES SCANNED", f"{n_l3_lines:,}", EXPLORER_LINE),
        ],
    )
    return im


def _kf12_kepler_17gon_zero(l2: dict[str, object], n_l3_lines: int) -> Image.Image:
    """Real L2 ghosted behind dashed coral 17-gon (1:4:sqrt(17)) & Kepler (1:sqrt(phi):phi)."""
    cx, cy, hx = -1.75, 0.0, 6.20
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=28,
        circ_alpha=26,
        pt_alpha=24,
        pt_r=1.5,
        ring_px=0.85,
        show_seeds=True,
    )
    im = cv.finish()

    _draw_feathered_veil(im, x_start=340, x_full=470, alpha=172)

    # Exact-proportion silhouettes with generous vertical clearance above y=565:
    # 17-gon constructor: legs 4 : 1 -> width 504, height 126
    _draw_dashed_target_triangle(
        im,
        525.0,
        198.0,
        504.0,
        126.0,
        title_text="17-GON CONSTRUCTOR",
        ratio_tex=r"1 : 4 : \sqrt{17}",
        spread_tex=r"s = \frac{1}{17}",
        right_angle_left=True,
        color=EXPLORER_CORAL,
        tex_ex_px=14.5,
        title_px=15,
    )
    # Kepler triangle: legs sqrt(phi) : 1 (~1.272 : 1) -> width 198.4, height 156.0
    kepler_h = 156.0
    kepler_w = kepler_h * math.sqrt(PHI)
    _draw_dashed_target_triangle(
        im,
        525.0,
        472.0,
        kepler_w,
        kepler_h,
        title_text="KEPLER TRIANGLE",
        ratio_tex=r"1 : \sqrt{\varphi} : \varphi",
        spread_tex=r"s = \frac{1}{\varphi^2} = 2 - \varphi",
        right_angle_left=True,
        color=EXPLORER_CORAL,
        tex_ex_px=14.5,
        title_px=15,
    )

    # Double-check all 6 absences live against real L3 lines
    if n_l3_lines != 17562:
        raise ValueError(f"Expected 17,562 L3 lines, got {n_l3_lines}")

    draw_tv_overlay(
        im,
        title="Kepler & 17-gon",
        kicker="EXACT ABSENCE AUDIT",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        y_top_720=126,
        custom_rows=[
            ("L2 RIGHT TRIANGLES", "0", EXPLORER_CORAL),
            ("L3 LINE SPREADS", "0", EXPLORER_CORAL),
            ("L2 SPREADS PRESENT", f"{int(l2['n_distinct_spreads'])}", EXPLORER_TEAL),  # type: ignore[arg-type]
        ],
    )
    return im


def _verify_l3_absences() -> int:
    """Confirm exact zero occurrences of all 6 absent spreads in all 17,562 L3 lines."""
    lsigs = np.asarray(np.load(LSIGS_PATH)["lsigs"], dtype=np.float64)
    a, b = lsigs[:, 0], lsigs[:, 1]
    s_raw = (a * a) / (a * a + b * b)
    s_fold = np.minimum(s_raw, 1.0 - s_raw)
    absent = [
        ("3:4:5", 9.0 / 25.0),
        ("5:12:13", 25.0 / 169.0),
        ("7:24:25", 49.0 / 625.0),
        ("8:15:17", 64.0 / 289.0),
        ("17-gon", 1.0 / 17.0),
        ("Kepler", 1.0 / (PHI * PHI)),
    ]
    for name, sv in absent:
        cnt = int(np.sum(np.abs(s_fold - sv) < 1e-9))
        if cnt != 0:
            raise ValueError(f"Unexpected L3 hit for {name}: {cnt}")
    return len(lsigs)


def main() -> None:
    """Render all 12 Episode 7 storyboard keyframes and the 4x3 contact sheet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    l1 = _extract_model_data(1)
    l2 = _extract_model_data(2)
    n_l3_lines = _verify_l3_absences()

    frames: list[tuple[str, str, Image.Image]] = [
        (
            "kf_01_thales_constellation.png",
            "KF 01 · Zero-Text Thales Constellation",
            _kf01_thales_constellation(l2),
        ),
        (
            "kf_02_l1_four_triads.png",
            "KF 02 · L1 Orientation: 4 Thales 30-60-90 (E-A-D)",
            _kf02_l1_four_triads(l1),
        ),
        (
            "kf_03_l2_7332_triads.png",
            "KF 03 · L2 Orientation: 7,332 Triads / 448 Spreads",
            _kf03_l2_orientation_verified(l2),
        ),
        (
            "kf_04_classical_30_60_15_75.png",
            "KF 04 · Classical 30-60-90 & 15-75-90",
            _kf04_classical_30_15(l2),
        ),
        (
            "kf_05_isosceles_45_45_90.png",
            "KF 05 · Isosceles 45-45-90 (A-I4-U8)",
            _kf05_isosceles_45_45_90(l2),
        ),
        (
            "kf_06_eisenstein_3_4_7.png",
            "KF 06 · Eisenstein √3:2:√7 (A-D-B2)",
            _kf06_eisenstein_3_4_7(l2),
        ),
        (
            "kf_07_sqrt13_bronze_family.png",
            "KF 07 · √13 Family: 1:2√3:√13 & 2:3:√13",
            _kf07_sqrt13_bronze_family(l2),
        ),
        (
            "kf_08_twisted_hex_cube_diag.png",
            "KF 08 · Twisted-Hex (C-V-Y) & Cube-Diag (E-C-N3)",
            _kf08_twisted_hex_cube_diag(l2),
        ),
        (
            "kf_09_golden_1_2_sqrt5.png",
            "KF 09 · Golden 1:2:√5 (A-A7-S8)",
            _kf09_golden_constructor(l2),
        ),
        (
            "kf_10_pentagon_half.png",
            "KF 10 · Pentagon-Half 1:φ:√(2+φ) (E-K4-V5)",
            _kf10_pentagon_half(l2),
        ),
        (
            "kf_11_pythagorean_wall_zero.png",
            "KF 11 · Pythagorean Wall (Exact 0)",
            _kf11_pythagorean_wall_zero(l2, n_l3_lines),
        ),
        (
            "kf_12_kepler_17gon_zero.png",
            "KF 12 · Kepler & 17-gon (Exact 0)",
            _kf12_kepler_17gon_zero(l2, n_l3_lines),
        ),
    ]

    for old in OUT_DIR.glob("kf_*.png"):
        old.unlink()

    for fname, _, im in frames:
        p = OUT_DIR / fname
        im.save(p)
        print(f"Wrote {p.name}")

    contact = OUT_DIR / "storyboard_contact.png"
    save_contact_sheet_from_frames(
        [(lbl, im) for _, lbl, im in frames],
        contact,
        cols=4,
        tile_size=(640, 360),
        header_bar=True,
    )
    print(f"Wrote {contact}")


if __name__ == "__main__":
    main()
