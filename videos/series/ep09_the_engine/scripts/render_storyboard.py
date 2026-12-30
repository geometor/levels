"""Render Episode 9's 12 real 1280x720 storyboard keyframes + 4x3 contact sheet.

Strictly single-process (no multiprocessing.Pool), native Explorer 2x supersampled
vectors and native exact-viewport C99 HDR fields. Zero cartoon funnels, zero code dumps,
zero CLI flags, zero Gaussian point blur, zero Matplotlib.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import math
import sys
from pathlib import Path

import numpy as np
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
    accum_circles_fast,
    clamp01,
    composite_explorer_over_rgb,
    draw_left_tally,
    draw_tv_overlay,
    render_l3_structures_native,
    smoothstep,
)
from fabric_render import (  # noqa: E402
    OORT_FRONTIER_LIDS,
    OORT_PRIMARY_LIDS,
    FabricContext,
    _composite_stars,
    get_fabric_context,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from series_common import save_contact_sheet_from_frames  # noqa: E402

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font, accum_lines, accum_points  # noqa: E402

W, H = 1280, 720
PHI = (1.0 + math.sqrt(5.0)) / 2.0
Y_ORBIT_3265 = math.sqrt(3.0) / (2.0 * PHI)  # exact horizontal L3 line L12288

OUT_DIR = Path(__file__).resolve().parents[1] / "storyboard"
SIGS_PATH = _REPO_ROOT / "runs" / "l3_structures_sigs.npz"
SECTIONS_DIR = _REPO_ROOT / "runs" / "runpod_l3_waves" / "sections"
OORT_CACHE_PATH = _COMMON_DIR / "cache_l3_oort_cloud.npz"
L3_JSON_PATH = _REPO_ROOT / "runs" / "l3_structures.json"

# Verified real 4-line D2 orbit (orbit_2001): L6112, L6439, L7083, L7796
D2_ORBIT_MEMBERS = (6112, 6439, 7083, 7796)
D2_REP_LINE = 6112

# Verified real golden triple (3671, 5299, 6346) on orbit_3265 (y = sqrt(3) / (2 phi))
TRIPLE_C27_ID = 27
TRIPLE_L388_ID = 388
TRIPLE_C15_ID = 15
TRIPLE_X1 = 1.0 - math.sqrt(30.0 - 6.0 * math.sqrt(5.0)) / 4.0  # -0.018073920910
TRIPLE_X2 = 1.75 - math.sqrt(5.0) / 4.0  # 1.190983005625
TRIPLE_X3 = 1.5 + math.sqrt(30.0 + 6.0 * math.sqrt(5.0)) / 4.0  # 3.147278207093

SLATE_RGB = (168, 182, 202)
DIM_WHITE = (214, 224, 238)


def _load_l2_geometry() -> dict[str, object]:
    """Build real Level 2 and extract drawable lines, circles, and points."""
    m2 = build_level(2)
    pts: list[tuple[str, float, float]] = []
    for p in m2.points:
        pts.append((m2[p].ID, float(p.x.evalf()), float(p.y.evalf())))

    lines: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    for ln in m2.lines:
        lines.append(
            (
                (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
                (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
                m2[ln].ID,
            )
        )

    circles: list[tuple[float, float, float, str]] = []
    for c in m2.circles:
        circles.append(
            (
                float(c.center.x.evalf()),
                float(c.center.y.evalf()),
                float(c.radius.evalf()),
                m2[c].ID,
            )
        )
    return {"pts": pts, "lines": lines, "circles": circles}


def _line_endpoints_from_abc(
    a: float,
    b: float,
    c: float,
    cx: float,
    cy: float,
    half_x: float,
    half_y: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Intersect ``a*x + b*y + c = 0`` with padded viewport bounds."""
    pad = half_x * 0.25
    xmin, xmax = cx - half_x - pad, cx + half_x + pad
    ymin, ymax = cy - half_y - pad, cy + half_y + pad
    hits: list[tuple[float, float]] = []
    if abs(b) > 1e-12:
        for xv in (xmin, xmax):
            yv = -(a * xv + c) / b
            if ymin - 1e-6 <= yv <= ymax + 1e-6:
                hits.append((xv, yv))
    if abs(a) > 1e-12:
        for yv in (ymin, ymax):
            xv = -(b * yv + c) / a
            if xmin - 1e-6 <= xv <= xmax + 1e-6:
                hits.append((xv, yv))
    uniq: list[tuple[float, float]] = []
    for px, py in hits:
        if all(math.hypot(px - qx, py - qy) > 1e-6 * max(1.0, half_x) for qx, qy in uniq):
            uniq.append((px, py))
    if len(uniq) < 2:
        return None
    return uniq[0], uniq[1]


def _draw_l2_layer(
    cv: ExplorerCanvas,
    l2: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    *,
    ghost: bool = False,
    line_alpha: int = 185,
    circ_alpha: int = 165,
    show_pts: bool = True,
    show_seed_labels: bool = False,
) -> None:
    """Draw real Level-2 lines, circles, points, and seeds."""
    lines = l2["lines"]  # type: ignore[assignment]
    circles = l2["circles"]  # type: ignore[assignment]
    pts = l2["pts"]  # type: ignore[assignment]

    l_col = GRAY_LINE if ghost else EXPLORER_LINE
    c_col = GRAY_CIRC if ghost else EXPLORER_CIRCLE
    lw = 1.05 if ghost else 1.30
    cw = 1.05 if ghost else 1.25

    for p1, p2, _lid in lines:
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, half_x, color=l_col, alpha=line_alpha, width_px=lw, tip_glow=False
        )
    for ccx, ccy, ccr, cid in circles:
        col = VESICA_GHOST if (ghost and cid in ("( A B )", "( B A )")) else c_col
        al = min(255, circ_alpha + 25) if (ghost and cid in ("( A B )", "( B A )")) else circ_alpha
        cv.draw_circle_static((ccx, ccy), ccr, cx, cy, half_x, color=col, alpha=al, width_px=cw)

    if show_pts:
        for pid, px, py in pts:
            if pid in ("A", "B"):
                continue
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                half_x,
                radius_px=1.9 if ghost else PT_R_720,
                ring_px=0.9 if ghost else PT_RING_720,
                fill_color=(150, 160, 178) if ghost else EXPLORER_WHITE,
                alpha=145 if ghost else 255,
            )
    for pid, px, py in pts:
        if pid in ("A", "B"):
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                half_x,
                radius_px=SEED_R_720,
                ring_px=SEED_RING_720,
                fill_color=EXPLORER_SEED,
                alpha=210 if ghost else 255,
            )
            if show_seed_labels:
                cv.draw_label(
                    px,
                    py,
                    pid,
                    cx,
                    cy,
                    half_x,
                    offset_px=(-22, 10) if pid == "A" else (12, 10),
                    size_px=16,
                    color=EXPLORER_SEED,
                    alpha=255,
                )


def _draw_left_scrim_and_column(
    im: Image.Image,
    *,
    kicker: str = "",
    title: str = "",
    y_rows_720: int = 128,
    rows: list[tuple[str, str, tuple[int, int, int]]] | None = None,
    extras: list[tuple[str, str, tuple[int, int, int]]] | None = None,
    math_blocks: list[tuple[str, Image.Image, int]] | None = None,
    extra_note_rows: list[tuple[str, str, tuple[int, int, int]]] | None = None,
    scrim_width_720: int = 440,
) -> None:
    """Single flush-left column (x=48) strictly above bottom 18% safe zone (y <= 582)."""
    w, h = im.size
    sc = w / 1280.0
    max_y = int(round(582 * sc))
    sw = int(round(scrim_width_720 * sc))

    # Feathered obsidian left scrim (zero hard card borders)
    ov = Image.new("RGBA", (sw, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for xx in range(sw):
        t = xx / max(1, sw - 1)
        fade = 1.0 - smoothstep(max(0.0, (t - 0.56) / 0.44))
        od.line([(xx, 0), (xx, h)], fill=(5, 7, 12, int(218 * fade)))
    patch = im.crop((0, 0, sw, h)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, 0))

    draw = ImageDraw.Draw(im)
    x_l = int(round(48 * sc))

    # Kicker & title in top-left of the same column
    if kicker:
        draw.text(
            (x_l, int(round(32 * sc))),
            kicker,
            fill=EXPLORER_LINE,
            font=_load_font(max(11, int(round(14 * sc))), bold=True),
        )
    if title:
        draw.text(
            (x_l, int(round(54 * sc))),
            title,
            fill=EXPLORER_WHITE,
            font=_load_font(max(18, int(round(30 * sc))), bold=True),
        )

    f_lbl = _load_font(max(10, int(round(13 * sc))), bold=True)
    f_val = _load_font(max(18, int(round(33 * sc))), bold=True)
    f_val_sm = _load_font(max(14, int(round(21 * sc))), bold=True)

    cur_y = int(round(y_rows_720 * sc))

    def _draw_row(lbl: str, val: str, col: tuple[int, int, int], *, compact: bool = False) -> None:
        nonlocal cur_y
        if cur_y + int(round((38 if compact else 54) * sc)) > max_y:
            return
        draw.text((x_l, cur_y), lbl, fill=SLATE_RGB, font=f_lbl)
        draw.text(
            (x_l, cur_y + int(round(16 * sc))),
            val,
            fill=col,
            font=f_val_sm if compact else f_val,
        )
        cur_y += int(round((46 if compact else 60) * sc))

    def _divider() -> None:
        nonlocal cur_y
        if cur_y + 10 > max_y:
            return
        draw.line(
            [
                (x_l, cur_y + int(round(2 * sc))),
                (x_l + int(round(230 * sc)), cur_y + int(round(2 * sc))),
            ],
            fill=(56, 70, 96),
            width=max(1, int(round(sc))),
        )
        cur_y += int(round(12 * sc))

    if rows:
        for lbl, val, col in rows:
            _draw_row(lbl, val, col, compact=False)

    if extras:
        if rows:
            _divider()
        for lbl, val, col in extras:
            _draw_row(lbl, val, col, compact=True)

    if math_blocks:
        if rows or extras:
            _divider()
        for lbl, m_img, gap_after in math_blocks:
            mh = m_img.height
            needed = (int(round(18 * sc)) if lbl else 0) + mh
            if cur_y + needed > max_y:
                break
            if lbl:
                draw.text((x_l, cur_y), lbl, fill=SLATE_RGB, font=f_lbl)
                cur_y += int(round(18 * sc))
            p_m = im.crop((x_l, cur_y, min(w, x_l + m_img.width), min(h, cur_y + mh))).convert(
                "RGBA"
            )
            sub = m_img.crop((0, 0, p_m.width, p_m.height))
            im.paste(Image.alpha_composite(p_m, sub).convert("RGB"), (x_l, cur_y))
            cur_y += mh + int(round(gap_after * sc))

    if extra_note_rows:
        _divider()
        for lbl, val, col in extra_note_rows:
            _draw_row(lbl, val, col, compact=True)


def _compute_orbit_3265_crossings(lsigs: np.ndarray, csigs: np.ndarray) -> np.ndarray:
    """Compute sorted exact float64 1D x-crossings along ``y = sqrt(3) / (2 phi)``."""
    y0 = Y_ORBIT_3265
    la, lb, lc = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]
    ml = np.abs(la) > 1e-10
    xl = -(lb[ml] * y0 + lc[ml]) / la[ml]

    ccx, ccy, ccr = csigs[:, 0], csigs[:, 1], csigs[:, 2]
    disc = ccr * ccr - (y0 - ccy) ** 2
    mc = disc >= -1e-11
    d_pos = np.sqrt(np.maximum(0.0, disc[mc]))
    xc1 = ccx[mc] - d_pos
    xc2 = ccx[mc] + d_pos
    tan = d_pos < 1e-8
    all_x = np.concatenate([xl, xc1, xc2[~tan]])
    all_x.sort()
    keep = np.empty(len(all_x), dtype=bool)
    keep[0] = True
    keep[1:] = np.diff(all_x) > 1e-8
    return all_x[keep]


def _render_dark_gray_l3_bg(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    cx: float,
    cy: float,
    half_x: float,
    *,
    line_weight: float = 0.55,
    circ_weight: float = 0.42,
) -> Image.Image:
    """Native C99 dark-gray architectural Level-3 context field (zero blur)."""
    hy = half_x * H / W
    xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
    l_buf = np.zeros((H, W), dtype=np.float32)
    c_buf = np.zeros((H, W), dtype=np.float32)
    accum_lines(
        l_buf, lsigs[:, 0], lsigs[:, 1], lsigs[:, 2], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax
    )
    accum_circles_fast(
        c_buf, csigs[:, 0], csigs[:, 1], csigs[:, 2], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax
    )

    def _norm(buf: np.ndarray) -> np.ndarray:
        nz = buf[buf > 0]
        if nz.size == 0:
            return buf
        lo = float(np.percentile(nz, 30.0)) if half_x < 4.5 else 0.0
        hi = max(lo + 1.0, float(np.percentile(nz, 99.6)))
        v = np.maximum(0.0, buf - lo) * (5.0 / (hi - lo))
        return (np.clip(np.log1p(v) / math.log1p(6.0), 0.0, 1.0)) ** 1.75

    lv = _norm(l_buf) * line_weight
    cv = _norm(c_buf) * circ_weight
    rgb = np.empty((H, W, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + lv * 50.0 + cv * 44.0
    rgb[:, :, 1] = BG_RGB[1] + lv * 60.0 + cv * 50.0
    rgb[:, :, 2] = BG_RGB[2] + lv * 78.0 + cv * 68.0
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def _draw_spark(
    cv: ExplorerCanvas,
    x: float,
    y: float,
    cx: float,
    cy: float,
    half_x: float,
    intensity: float,
    *,
    color: tuple[int, int, int] = EXPLORER_WHITE,
    arm_px: float = 11.0,
) -> None:
    """Crisp geometric crosshair spark with zero Gaussian blur."""
    a = clamp01(intensity)
    if a <= 0.03:
        return
    px, py = cv.to_px(x, y, cx, cy, half_x)
    s = cv.scale
    r_core = max(2.2, (1.8 + 1.6 * a) * s)
    al_core = int(round(255 * a))
    # Subtle outer halo ring matching Explorer style
    r_ring = max(3.6, (arm_px * 0.52 * a) * s)
    cv.d.ellipse(
        [px - r_ring, py - r_ring, px + r_ring, py + r_ring],
        outline=(*color, int(round(130 * a))),
        width=max(1, int(round(1.1 * s))),
    )
    # Razor 4-ray diamond flare (zero blur!)
    L = arm_px * (0.65 + 0.7 * a) * s
    cv.d.line(
        [(px - L, py), (px + L, py)],
        fill=(*color, int(round(220 * a))),
        width=max(1, int(round(1.15 * s))),
    )
    cv.d.line(
        [(px, py - L * 0.78), (px, py + L * 0.78)],
        fill=(*color, int(round(190 * a))),
        width=max(1, int(round(1.1 * s))),
    )
    cv.d.ellipse([px - r_core, py - r_core, px + r_core, py + r_core], fill=(*color, al_core))


def _load_real_orbit_3265_crossing_curves(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    x_min: float,
    x_max: float,
    max_lines: int = 18,
    max_circs: int = 14,
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float, float, float]]]:
    """Select well-spaced real L3 lines & circles crossing ``y = sqrt(3)/(2 phi)``."""
    y0 = Y_ORBIT_3265
    # Lines crossing at moderate slope (30-80 deg) so geometry reads crisply
    l_cands: list[tuple[float, int, float]] = []
    for i in range(0, len(lsigs), 7):
        a, b, c = float(lsigs[i, 0]), float(lsigs[i, 1]), float(lsigs[i, 2])
        if abs(a) < 0.35 or abs(a) > 0.92:
            continue
        x_hit = -(b * y0 + c) / a
        if x_min <= x_hit <= x_max:
            l_cands.append((x_hit, i, abs(a)))
    l_cands.sort()
    chosen_l: list[tuple[int, float, float]] = []
    last_x = -1e9
    step_l = (x_max - x_min) / max(1, max_lines)
    for xh, idx, _sa in l_cands:
        if xh - last_x >= step_l * 0.78:
            chosen_l.append((idx, xh, y0))
            last_x = xh
            if len(chosen_l) >= max_lines:
                break

    # Circles crossing y0 cleanly with visually distinct radii
    c_cands: list[tuple[float, int, float, float, float]] = []
    for j in range(0, len(csigs), 19):
        cx_c, cy_c, r_c = float(csigs[j, 0]), float(csigs[j, 1]), float(csigs[j, 2])
        if not (0.85 <= r_c <= 3.6):
            continue
        disc = r_c * r_c - (y0 - cy_c) ** 2
        if disc < 0.12:
            continue
        xh = cx_c - math.sqrt(disc)
        if x_min <= xh <= x_max:
            c_cands.append((xh, j, cx_c, cy_c, r_c))
    c_cands.sort()
    chosen_c: list[tuple[int, float, float, float, float]] = []
    last_x = -1e9
    step_c = (x_max - x_min) / max(1, max_circs)
    for xh, j, cx_c, cy_c, r_c in c_cands:
        if xh - last_x >= step_c * 0.80:
            chosen_c.append((j, cx_c, cy_c, r_c, xh))
            last_x = xh
            if len(chosen_c) >= max_circs:
                break
    return chosen_l, chosen_c


# ---------------------------------------------------------------------------
# KF 01 — 100% Zero-Text Full-Bleed Live 1D Carrier-Line Crossing Sweep
# ---------------------------------------------------------------------------
def _kf01_hook_carrier_sweep(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    all_x: np.ndarray,
) -> Image.Image:
    cx, cy, half_x = 0.0, Y_ORBIT_3265, 4.10
    hy = half_x * H / W
    base = _render_dark_gray_l3_bg(lsigs, csigs, cx, cy, half_x, line_weight=0.52, circ_weight=0.40)

    cv = ExplorerCanvas(W, H, ss=2, transparent=True)
    # Sweeping vertical scanline cursor mid-way across the carrier line
    x_scan = 0.72

    # Crisp subset of real L3 lines & circles crossing y = sqrt(3)/(2 phi) around the scan cursor
    l_hits, c_hits = _load_real_orbit_3265_crossing_curves(lsigs, csigs, -3.7, 3.7, 22, 14)
    for idx, xh, _yh in l_hits:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        ep = _line_endpoints_from_abc(a, b, c, cx, cy, half_x, hy)
        if ep is None:
            continue
        prox = math.exp(-(((xh - x_scan) / 0.85) ** 2))
        if xh <= x_scan + 0.08:
            al = int(round(48 + 135 * prox))
            col = EXPLORER_LINE if prox > 0.35 else (62, 118, 152)
        else:
            al = 34
            col = (58, 70, 90)
        cv.draw_segment(
            ep[0], ep[1], cx, cy, half_x, color=col, alpha=al, width_px=1.05 + 0.75 * prox
        )

    for _j, ccx, ccy, ccr, xh in c_hits:
        prox = math.exp(-(((xh - x_scan) / 0.90) ** 2))
        if xh <= x_scan + 0.08:
            al = int(round(44 + 130 * prox))
            col = EXPLORER_CIRCLE if prox > 0.35 else (112, 62, 128)
        else:
            al = 28
            col = (60, 56, 78)
        cv.draw_circle_static(
            (ccx, ccy), ccr, cx, cy, half_x, color=col, alpha=al, width_px=1.05 + 0.65 * prox
        )

    # Subtle glowing horizontal carrier line (bright cyan left of cursor, cool slate right)
    cv.draw_segment(
        (-half_x * 1.05, Y_ORBIT_3265),
        (x_scan, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=EXPLORER_SELECT,
        alpha=90,
        width_px=6.5,
    )
    cv.draw_segment(
        (-half_x * 1.05, Y_ORBIT_3265),
        (x_scan, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=EXPLORER_LINE,
        alpha=250,
        width_px=2.3,
    )
    cv.draw_segment(
        (x_scan, Y_ORBIT_3265),
        (half_x * 1.05, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=(86, 124, 152),
        alpha=155,
        width_px=1.45,
    )

    # Vertical razor scan cursor
    cv.draw_segment(
        (x_scan, cy - hy * 1.02),
        (x_scan, cy + hy * 1.02),
        cx,
        cy,
        half_x,
        color=EXPLORER_GOLD,
        alpha=58,
        width_px=4.8,
    )
    cv.draw_segment(
        (x_scan, cy - hy * 1.02),
        (x_scan, cy + hy * 1.02),
        cx,
        cy,
        half_x,
        color=EXPLORER_GOLD,
        alpha=220,
        width_px=1.4,
    )

    # Ignited real crossings from all_x (67,901 exact points) with true spatial clustering
    vis = all_x[(all_x >= cx - half_x) & (all_x <= cx + half_x)]
    # Pick real crossings via non-uniform spacing proportional to real density
    rng = np.random.default_rng(3265)
    pick_pool = vis if len(vis) <= 220 else np.sort(rng.choice(vis, size=220, replace=False))
    # Always include the exact l_hits & triple points so sparks anchor strictly to drawn curves
    extra_x = np.array([xh for _i, xh, _y in l_hits] + [TRIPLE_X1, TRIPLE_X2, TRIPLE_X3])
    spark_xs = np.sort(np.concatenate([pick_pool, extra_x]))
    for xvf in spark_xs:
        xvf = float(xvf)
        if xvf > x_scan + 0.04:
            cv.draw_point(
                xvf,
                Y_ORBIT_3265,
                cx,
                cy,
                half_x,
                radius_px=1.15,
                ring_px=0.45,
                fill_color=(118, 138, 168),
                alpha=115,
            )
        elif x_scan - 0.65 <= xvf <= x_scan + 0.04:
            p = math.exp(-(((xvf - x_scan) / 0.30) ** 2))
            _draw_spark(
                cv,
                xvf,
                Y_ORBIT_3265,
                cx,
                cy,
                half_x,
                0.45 + 0.55 * p,
                color=EXPLORER_WHITE,
                arm_px=7.5 + 8.0 * p,
            )
        else:
            cv.draw_point(
                xvf,
                Y_ORBIT_3265,
                cx,
                cy,
                half_x,
                radius_px=1.65 + 0.85 * math.exp(-(((xvf - x_scan) / 2.2) ** 2)),
                ring_px=0.95,
                fill_color=EXPLORER_WHITE,
                alpha=235,
            )

    # Highlight the 3 brightest live sparks directly intersecting the sweep line
    for _idx, xh, yh in l_hits:
        if x_scan - 1.1 <= xh <= x_scan + 0.05:
            p = math.exp(-(((xh - x_scan) / 0.45) ** 2))
            _draw_spark(
                cv,
                xh,
                yh,
                cx,
                cy,
                half_x,
                0.5 + 0.5 * p,
                color=EXPLORER_GOLD if p > 0.72 else EXPLORER_WHITE,
                arm_px=13.0,
            )

    # Real triple highlight shimmer (subtle golden tick hints, zero text!)
    for tx in (TRIPLE_X1, TRIPLE_X2, TRIPLE_X3):
        if tx <= x_scan:
            _draw_spark(
                cv, tx, Y_ORBIT_3265, cx, cy, half_x, 0.85, color=EXPLORER_GOLD, arm_px=11.0
            )

    return composite_explorer_over_rgb(base, cv.finish())


# ---------------------------------------------------------------------------
# KF 02 — Mandatory L2 Orientation: Solves Directly in < 2 s
# ---------------------------------------------------------------------------
def _kf02_l2_solves_directly(l2: dict[str, object]) -> Image.Image:
    cx, cy, half_x = -2.05, -0.25, 7.60
    cv = ExplorerCanvas(W, H, ss=2, transparent=False)
    _draw_l2_layer(
        cv,
        l2,
        cx,
        cy,
        half_x,
        ghost=False,
        line_alpha=215,
        circ_alpha=185,
        show_pts=True,
        show_seed_labels=True,
    )
    im = cv.finish().convert("RGB")
    draw_left_tally(
        im,
        points=203,
        lines=10,
        circles=16,
        y_top_720=128,
        extras=[
            ("PAIRS", "15", EXPLORER_WHITE),
            ("DIRECT SOLVE", "< 2 s", EXPLORER_GOLD),
        ],
    )
    draw_tv_overlay(
        im,
        kicker="LEVEL 2  ·  ORIENTATION",
        title="Solves Directly",
        title_alpha=1.0,
    )
    return im


# ---------------------------------------------------------------------------
# KF 03 — The Naive Level-3 Wall
# ---------------------------------------------------------------------------
def _kf03_l3_naive_wall(l2: dict[str, object], lsigs: np.ndarray, csigs: np.ndarray) -> Image.Image:
    cx, cy, half_x = -2.65, -0.20, 12.2
    im = render_l3_structures_native(
        lsigs[:, 0],
        lsigs[:, 1],
        lsigs[:, 2],
        csigs[:, 0],
        csigs[:, 1],
        csigs[:, 2],
        cx,
        cy,
        half_x,
        W,
        H,
        mode="combined",
        l_gain=1.02,
        c_gain=0.95,
        gamma=1.78,
    )
    cv = ExplorerCanvas(W, H, ss=2, transparent=True)
    _draw_l2_layer(
        cv,
        l2,
        cx,
        cy,
        half_x,
        ghost=True,
        line_alpha=70,
        circ_alpha=55,
        show_pts=False,
        show_seed_labels=False,
    )
    im = composite_explorer_over_rgb(im, cv.finish())

    _draw_left_scrim_and_column(
        im,
        kicker="LEVEL 3  ·  BRUTE-FORCE CLIFF",
        title="The Naive Wall",
        y_rows_720=118,
        rows=[
            ("POINT PAIRS", "20,503", EXPLORER_WHITE),
            ("UNIQUE CURVES", "50,281", EXPLORER_LINE),
            ("CROSSING SLOTS", "~2.37 B", EXPLORER_GOLD),
        ],
        extras=[
            ("NAIVE TIME", "~8,180 CPU-h", EXPLORER_CORAL),
            ("NAIVE STORAGE", "2 TB", EXPLORER_CORAL),
        ],
        scrim_width_720=430,
    )
    return im


# ---------------------------------------------------------------------------
# KF 04 — Real 4-Line L3 Orbit (orbit_2001) + Klein D2 Mirror Axes
# ---------------------------------------------------------------------------
def _kf04_d2_four_line_orbit(l2: dict[str, object], lsigs: np.ndarray) -> Image.Image:
    cx, cy, half_x = -1.65, -0.15, 6.20
    hy = half_x * H / W
    cv = ExplorerCanvas(W, H, ss=2, transparent=False)

    # Quiet dimmed Level-2 backdrop for spatial orientation
    _draw_l2_layer(
        cv,
        l2,
        cx,
        cy,
        half_x,
        ghost=True,
        line_alpha=72,
        circ_alpha=68,
        show_pts=False,
        show_seed_labels=True,
    )

    # Horizontal & vertical mirror axes (x = 0, y = 0)
    for p1, p2 in [((-10.0, 0.0), (10.0, 0.0)), ((0.0, -8.0), (0.0, 8.0))]:
        a_px = cv.to_px(*p1, cx, cy, half_x)
        b_px = cv.to_px(*p2, cx, cy, half_x)
        dx, dy = b_px[0] - a_px[0], b_px[1] - a_px[1]
        n = max(1, int(math.hypot(dx, dy) / (18 * cv.scale)))
        for k in range(0, n, 2):
            t0, t1 = k / n, min(1.0, (k + 1) / n)
            cv.d.line(
                [(a_px[0] + dx * t0, a_px[1] + dy * t0), (a_px[0] + dx * t1, a_px[1] + dy * t1)],
                fill=(*EXPLORER_TEAL, 155),
                width=max(1, int(round(1.5 * cv.scale))),
            )

    # Real 4-member L3 orbit (orbit_2001: L6112, L6439, L7083, L7796)
    for idx in D2_ORBIT_MEMBERS:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        ep = _line_endpoints_from_abc(a, b, c, cx, cy, half_x, hy)
        if ep is None:
            continue
        is_rep = idx == D2_REP_LINE
        if is_rep:
            cv.draw_segment(
                ep[0], ep[1], cx, cy, half_x, color=EXPLORER_GOLD, alpha=95, width_px=6.8
            )
            cv.draw_segment(
                ep[0], ep[1], cx, cy, half_x, color=EXPLORER_GOLD, alpha=255, width_px=2.6
            )
        else:
            cv.draw_segment(
                ep[0], ep[1], cx, cy, half_x, color=EXPLORER_LINE, alpha=235, width_px=2.1
            )

    # Upright sans-serif Explorer labels placed cleanly inside open sectors
    label_specs = [
        (6112, 2.35, EXPLORER_GOLD, (-22, -26)),
        (6439, 2.35, EXPLORER_LINE, (-22, 12)),
        (7083, -2.35, EXPLORER_LINE, (-24, -26)),
        (7796, -2.35, EXPLORER_LINE, (-24, 12)),
    ]
    for idx, x_lbl, col, off in label_specs:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        y_lbl = -(a * x_lbl + c) / b
        cv.draw_label(
            x_lbl, y_lbl, f"L{idx}", cx, cy, half_x, offset_px=off, size_px=15, color=col, alpha=255
        )

    # Mark the 4 symmetric foot points (exact Klein D2 rectangle)
    for idx in D2_ORBIT_MEMBERS:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        fx, fy = -a * c, -b * c
        if idx == D2_REP_LINE:
            cv.draw_highlight_point(
                fx, fy, cx, cy, half_x, color=EXPLORER_GOLD, alpha=210, outer_radius_px=9.0
            )
        cv.draw_point(
            fx,
            fy,
            cx,
            cy,
            half_x,
            radius_px=PT_R_720 * 1.15,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
            alpha=255,
        )

    im = cv.finish().convert("RGB")
    mj_mirrors = render_mathjax_rgba(
        r"x = 0,\quad y = 0", ex_px=13.5, color=EXPLORER_TEAL, display=False, halo_px=0
    )
    _draw_left_scrim_and_column(
        im,
        kicker="LEVEL 3  ·  SYMMETRY FOLDING",
        title="One Line Certifies Four",
        y_rows_720=124,
        rows=[
            ("ONE ORBIT", "4 LINES", EXPLORER_GOLD),
        ],
        math_blocks=[
            ("MIRROR AXES", mj_mirrors, 12),
        ],
        scrim_width_720=410,
    )
    return im


# ---------------------------------------------------------------------------
# KF 05 — Klein D2 Fold Reduction (17,562 → 4,449, 3.95x)
# ---------------------------------------------------------------------------
def _kf05_d2_fold_reduction(l2: dict[str, object], lsigs: np.ndarray) -> Image.Image:
    cx, cy, half_x = -1.65, -0.15, 6.20
    hy = half_x * H / W
    cv = ExplorerCanvas(W, H, ss=2, transparent=False)

    # Background sample of real L3 lines across ALL four quadrants (continuous, no hard clip!)
    for i in range(0, len(lsigs), 75):
        a, b, c = float(lsigs[i, 0]), float(lsigs[i, 1]), float(lsigs[i, 2])
        ep = _line_endpoints_from_abc(a, b, c, cx, cy, half_x, hy)
        if ep is not None:
            cv.draw_segment(ep[0], ep[1], cx, cy, half_x, color=GRAY_LINE, alpha=58, width_px=0.9)

    _draw_l2_layer(cv, l2, cx, cy, half_x, ghost=True, line_alpha=46, circ_alpha=42, show_pts=False)

    # Gently veil the 3 redundant quadrants while keeping L3 lines continuous beneath
    ox, oy = cv.to_px(0.0, 0.0, cx, cy, half_x)
    for q_rect in ([0, 0, ox, oy], [ox, 0, cv.sw, oy], [0, oy, ox, cv.sh]):
        cv.d.rectangle(q_rect, fill=(5, 7, 12, 108))

    # Crisp dashed teal mirror axes (x = 0, y = 0) drawn cleanly ON TOP of the veil
    for p1, p2 in [((-10.0, 0.0), (10.0, 0.0)), ((0.0, -8.0), (0.0, 8.0))]:
        a_px = cv.to_px(*p1, cx, cy, half_x)
        b_px = cv.to_px(*p2, cx, cy, half_x)
        dx, dy = b_px[0] - a_px[0], b_px[1] - a_px[1]
        n = max(1, int(math.hypot(dx, dy) / (18 * cv.scale)))
        for k in range(0, n, 2):
            t0, t1 = k / n, min(1.0, (k + 1) / n)
            cv.d.line(
                [(a_px[0] + dx * t0, a_px[1] + dy * t0), (a_px[0] + dx * t1, a_px[1] + dy * t1)],
                fill=(*EXPLORER_TEAL, 165),
                width=max(1, int(round(1.45 * cv.scale))),
            )

    # Draw the 3 folded mirror twins as quiet dashed ghosts, representative glowing bright gold
    for idx in D2_ORBIT_MEMBERS:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        ep = _line_endpoints_from_abc(a, b, c, cx, cy, half_x, hy)
        if ep is None:
            continue
        if idx == D2_REP_LINE:
            cv.draw_segment(
                ep[0], ep[1], cx, cy, half_x, color=EXPLORER_GOLD, alpha=105, width_px=7.2
            )
            cv.draw_segment(
                ep[0], ep[1], cx, cy, half_x, color=EXPLORER_GOLD, alpha=255, width_px=2.9
            )
        else:
            p0, p1 = cv.to_px(*ep[0], cx, cy, half_x), cv.to_px(*ep[1], cx, cy, half_x)
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            n = max(1, int(math.hypot(dx, dy) / (15 * cv.scale)))
            for k in range(0, n, 2):
                t0, t1 = k / n, min(1.0, (k + 1) / n)
                cv.d.line(
                    [(p0[0] + dx * t0, p0[1] + dy * t0), (p0[0] + dx * t1, p0[1] + dy * t1)],
                    fill=(*EXPLORER_LINE, 118),
                    width=max(1, int(round(1.5 * cv.scale))),
                )

    # Fold foot-point rectangle + delicate arrows pointing toward L6112's canonical foot point
    ra, rb, rc = (
        float(lsigs[D2_REP_LINE, 0]),
        float(lsigs[D2_REP_LINE, 1]),
        float(lsigs[D2_REP_LINE, 2]),
    )
    rx, ry = -ra * rc, -rb * rc
    for idx in D2_ORBIT_MEMBERS:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        fx, fy = -a * c, -b * c
        if idx == D2_REP_LINE:
            cv.draw_highlight_point(
                fx, fy, cx, cy, half_x, color=EXPLORER_GOLD, alpha=235, outer_radius_px=10.5
            )
            cv.draw_point(
                fx,
                fy,
                cx,
                cy,
                half_x,
                radius_px=PT_R_720 * 1.25,
                ring_px=PT_RING_720,
                fill_color=EXPLORER_WHITE,
                alpha=255,
            )
        else:
            cv.draw_highlight_point(
                fx,
                fy,
                cx,
                cy,
                half_x,
                color=EXPLORER_LINE,
                alpha=165,
                outer_radius_px=5.8,
            )
            cv.draw_point(
                fx,
                fy,
                cx,
                cy,
                half_x,
                radius_px=2.3,
                ring_px=1.0,
                fill_color=EXPLORER_WHITE,
                alpha=225,
            )
            # Subtle dashed guide arrow toward (rx, ry)
            a_p = cv.to_px(fx, fy, cx, cy, half_x)
            b_p = cv.to_px(rx, ry, cx, cy, half_x)
            ux, uy = b_p[0] - a_p[0], b_p[1] - a_p[1]
            ln = math.hypot(ux, uy)
            if ln > 12:
                ux, uy = ux / ln, uy / ln
                st = (a_p[0] + ux * 16 * cv.scale, a_p[1] + uy * 16 * cv.scale)
                en = (b_p[0] - ux * 20 * cv.scale, b_p[1] - uy * 20 * cv.scale)
                cv.d.line(
                    [st, en], fill=(*EXPLORER_TEAL, 185), width=max(1, int(round(1.6 * cv.scale)))
                )
                # Arrowhead
                ah = 8.5 * cv.scale
                px_n, py_n = -uy, ux
                cv.d.polygon(
                    [
                        en,
                        (en[0] - ux * ah + px_n * ah * 0.45, en[1] - uy * ah + py_n * ah * 0.45),
                        (en[0] - ux * ah - px_n * ah * 0.45, en[1] - uy * ah - py_n * ah * 0.45),
                    ],
                    fill=(*EXPLORER_TEAL, 210),
                )

    cv.draw_label(
        2.25,
        -(ra * 2.25 + rc) / rb,
        f"L{D2_REP_LINE}",
        cx,
        cy,
        half_x,
        offset_px=(-18, -28),
        size_px=16,
        color=EXPLORER_GOLD,
        alpha=255,
    )

    im = cv.finish().convert("RGB")
    _draw_left_scrim_and_column(
        im,
        kicker="KLEIN SYMMETRY  ·  MIRROR FOLD",
        title="Folded Four Into One",
        y_rows_720=120,
        rows=[
            ("ALL L3 LINES", "17,562", EXPLORER_WHITE),
            ("UNIQUE ORBITS", "4,449", EXPLORER_GOLD),
            ("REDUCTION", "3.95×", EXPLORER_TEAL),
        ],
        scrim_width_720=415,
    )
    return im


# ---------------------------------------------------------------------------
# KF 06 — 1D Carrier-Line Pivot: Collapse 2D to One Axis
# ---------------------------------------------------------------------------
def _kf06_pivot_one_carrier_line(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    all_x: np.ndarray,
) -> Image.Image:
    cx, cy, half_x = -1.15, Y_ORBIT_3265, 4.70
    hy = half_x * H / W
    base = _render_dark_gray_l3_bg(lsigs, csigs, cx, cy, half_x, line_weight=0.45, circ_weight=0.36)
    cv = ExplorerCanvas(W, H, ss=2, transparent=True)

    # Highlighted real L3 lines & circles crossing our carrier line cleanly
    l_hits, c_hits = _load_real_orbit_3265_crossing_curves(lsigs, csigs, -2.5, 3.4, 18, 12)
    for idx, _xh, _yh in l_hits:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        ep = _line_endpoints_from_abc(a, b, c, cx, cy, half_x, hy)
        if ep is not None:
            cv.draw_segment(
                ep[0], ep[1], cx, cy, half_x, color=EXPLORER_LINE, alpha=118, width_px=1.2
            )
    for _j, ccx, ccy, ccr, _xh in c_hits:
        cv.draw_circle_static(
            (ccx, ccy), ccr, cx, cy, half_x, color=EXPLORER_CIRCLE, alpha=105, width_px=1.2
        )

    # Blazing fixed horizontal carrier line
    cv.draw_segment(
        (-half_x * 1.2 + cx, Y_ORBIT_3265),
        (half_x * 1.2 + cx, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=EXPLORER_SELECT,
        alpha=88,
        width_px=7.2,
    )
    cv.draw_segment(
        (-half_x * 1.2 + cx, Y_ORBIT_3265),
        (half_x * 1.2 + cx, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=EXPLORER_LINE,
        alpha=255,
        width_px=2.5,
    )

    # Exact crossing dots strictly seated along the carrier line
    vis = all_x[(all_x >= cx - half_x) & (all_x <= cx + half_x)]
    stride = max(1, len(vis) // 180)
    for xv in vis[::stride]:
        cv.draw_point(
            float(xv),
            Y_ORBIT_3265,
            cx,
            cy,
            half_x,
            radius_px=2.1,
            ring_px=0.9,
            fill_color=EXPLORER_WHITE,
            alpha=230,
        )
    for _idx, xh, yh in l_hits:
        cv.draw_point(
            xh,
            yh,
            cx,
            cy,
            half_x,
            radius_px=PT_R_720,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
            alpha=255,
        )
    for _j, _ccx, _ccy, _ccr, xh in c_hits:
        cv.draw_highlight_point(
            xh,
            Y_ORBIT_3265,
            cx,
            cy,
            half_x,
            color=EXPLORER_GOLD,
            alpha=205,
            outer_radius_px=6.4,
        )
        cv.draw_point(
            xh,
            Y_ORBIT_3265,
            cx,
            cy,
            half_x,
            radius_px=PT_R_720,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
            alpha=255,
        )

    im = composite_explorer_over_rgb(base, cv.finish())
    mj_y = render_mathjax_rgba(
        r"y = \frac{\sqrt{3}}{2\varphi}", ex_px=15.5, color=EXPLORER_LINE, display=True, halo_px=0
    )
    _draw_left_scrim_and_column(
        im,
        kicker="1D PIVOT  ·  CARRIER AXIS",
        title="Collapse 2D to One Axis",
        y_rows_720=126,
        rows=[
            ("CROSSINGS ON LINE", "67,901", EXPLORER_WHITE),
        ],
        math_blocks=[
            ("CARRIER LINE", mj_y, 12),
        ],
        scrim_width_720=420,
    )
    return im


# ---------------------------------------------------------------------------
# KF 07 — Sorted 1D Crossings & Golden Sections (zero arches!)
# ---------------------------------------------------------------------------
def _kf07_pivot_sorted_sections(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    all_x: np.ndarray,
    o3265: dict[str, np.ndarray],
) -> Image.Image:
    cx, cy, half_x = 0.65, Y_ORBIT_3265, 3.85
    hy = half_x * H / W
    base = _render_dark_gray_l3_bg(lsigs, csigs, cx, cy, half_x, line_weight=0.30, circ_weight=0.25)
    cv = ExplorerCanvas(W, H, ss=2, transparent=True)

    # Subtle cyan carrier axis
    cv.draw_segment(
        (-half_x * 1.15 + cx, Y_ORBIT_3265),
        (half_x * 1.15 + cx, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=EXPLORER_LINE,
        alpha=215,
        width_px=2.0,
    )

    # True sorted crossing density tick barcode strictly along the axis (zero cartoons!)
    x0_vis, x1_vis = -0.35, 3.85
    vis = all_x[(all_x >= x0_vis) & (all_x <= x1_vis)]
    # Fine vertical white tick marks showing real crossing density along the 1D sorted array
    stride = max(1, len(vis) // 460)
    for xv in vis[::stride]:
        px, py = cv.to_px(float(xv), Y_ORBIT_3265, cx, cy, half_x)
        cv.d.line(
            [(px, py - 15 * cv.scale), (px, py + 15 * cv.scale)],
            fill=(*EXPLORER_WHITE, 122),
            width=max(1, int(round(0.95 * cv.scale))),
        )

    # Display 8 real golden triples as horizontal Gold/Amber bars (ZERO arches!)
    triples = o3265["triples"]
    pt_x = o3265["pt_x"]
    selected: list[tuple[float, float, float]] = []
    for t_idx in range(0, len(triples), 41):
        i, j, k = int(triples[t_idx, 0]), int(triples[t_idx, 1]), int(triples[t_idx, 2])
        xi, xj, xk = float(pt_x[i]), float(pt_x[j]), float(pt_x[k])
        if 0.0 <= xi and xk <= 3.70 and 0.95 <= (xk - xi) <= 3.35:
            if all(abs(xi - a) > 0.14 or abs(xk - c) > 0.18 for a, _, c in selected):
                selected.append((xi, xj, xk))
                if len(selected) >= 8:
                    break

    # Hero triple sits ON the carrier line; others step cleanly in 1D tracks
    offsets = [0.0, 0.34, -0.34, 0.62, -0.62, 0.90, -0.90, 1.18]
    rows_t = [(TRIPLE_X1, TRIPLE_X2, TRIPLE_X3)] + selected[:7]
    for (xi, xj, xk), dy in zip(rows_t, offsets):
        yt = Y_ORBIT_3265 + dy
        is_hero = abs(dy) < 1e-6
        w_bar = 4.6 if is_hero else 2.5
        al = 255 if is_hero else 205
        # Faint vertical drop ticks connecting endpoints back to the carrier line
        if not is_hero:
            for xv in (xi, xj, xk):
                cv.draw_segment(
                    (xv, yt),
                    (xv, Y_ORBIT_3265),
                    cx,
                    cy,
                    half_x,
                    color=(150, 168, 194),
                    alpha=68,
                    width_px=0.9,
                )
        cv.draw_segment(
            (xi, yt), (xj, yt), cx, cy, half_x, color=EXPLORER_GOLD, alpha=al, width_px=w_bar
        )
        cv.draw_segment(
            (xj, yt), (xk, yt), cx, cy, half_x, color=EXPLORER_AMBER, alpha=al, width_px=w_bar
        )
        for xv in (xi, xj, xk):
            cv.draw_point(
                xv,
                yt,
                cx,
                cy,
                half_x,
                radius_px=PT_R_720 if is_hero else 2.1,
                ring_px=PT_RING_720 if is_hero else 1.0,
                fill_color=EXPLORER_WHITE,
                alpha=255,
            )

    # Subtle axis direction label
    cv.draw_label(
        3.62,
        Y_ORBIT_3265,
        "x →",
        cx,
        cy,
        half_x,
        offset_px=(6, -24),
        size_px=15,
        color=EXPLORER_LINE,
        alpha=230,
    )

    # Suppress unused hy lint
    _ = hy

    im = composite_explorer_over_rgb(base, cv.finish())
    _draw_left_scrim_and_column(
        im,
        kicker="1D PIVOT  ·  SORTED CROSSINGS",
        title="Scan Along One Line",
        y_rows_720=122,
        rows=[
            ("SORTED POINTS", "67,901", EXPLORER_WHITE),
            ("GOLDEN SECTIONS", "139,814", EXPLORER_GOLD),
            ("INTERSECT TIME", "3.3 s", EXPLORER_TEAL),
        ],
        scrim_width_720=415,
    )
    return im


def _draw_real_triple_scene(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    *,
    cx: float,
    cy: float,
    half_x: float,
    show_coords: bool = False,
    show_recipe_leaders: bool = False,
    highlight_intensity: float = 1.0,
) -> tuple[Image.Image, ExplorerCanvas]:
    """Shared real-geometry scene for KF 08, KF 09, KF 10 (C27, L388, C15 on y=sqrt(3)/(2 phi))."""
    hy = half_x * H / W
    base = _render_dark_gray_l3_bg(lsigs, csigs, cx, cy, half_x, line_weight=0.34, circ_weight=0.28)
    cv = ExplorerCanvas(W, H, ss=2, transparent=True)

    # Carrier line L12288
    cv.draw_segment(
        (-half_x * 1.2 + cx, Y_ORBIT_3265),
        (half_x * 1.2 + cx, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=EXPLORER_SELECT,
        alpha=70,
        width_px=5.5,
    )
    cv.draw_segment(
        (-half_x * 1.2 + cx, Y_ORBIT_3265),
        (half_x * 1.2 + cx, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=EXPLORER_LINE,
        alpha=215,
        width_px=1.9,
    )

    # Real Parent 1: C27 centered (1, -sqrt(3)/2), r = sqrt(3)
    c27 = csigs[TRIPLE_C27_ID]
    cv.draw_circle_static(
        (float(c27[0]), float(c27[1])),
        float(c27[2]),
        cx,
        cy,
        half_x,
        color=EXPLORER_CIRCLE,
        alpha=238,
        width_px=2.3,
    )

    # Real Parent 2: L388 [(3/2, 0), (1/2, sqrt(3))]
    l388 = lsigs[TRIPLE_L388_ID]
    ep = _line_endpoints_from_abc(
        float(l388[0]), float(l388[1]), float(l388[2]), cx, cy, half_x, hy
    )
    if ep is not None:
        cv.draw_segment(ep[0], ep[1], cx, cy, half_x, color=EXPLORER_LINE, alpha=242, width_px=2.3)

    # Real Parent 3: C15 centered (3/2, 0), r = sqrt(3)
    c15 = csigs[TRIPLE_C15_ID]
    cv.draw_circle_static(
        (float(c15[0]), float(c15[1])),
        float(c15[2]),
        cx,
        cy,
        half_x,
        color=EXPLORER_CIRCLE,
        alpha=238,
        width_px=2.3,
    )

    # Alternating Gold / Amber golden section strictly along the carrier line (ZERO arches!)
    cv.draw_segment(
        (TRIPLE_X1, Y_ORBIT_3265),
        (TRIPLE_X2, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=EXPLORER_GOLD,
        alpha=255,
        width_px=4.8,
    )
    cv.draw_segment(
        (TRIPLE_X2, Y_ORBIT_3265),
        (TRIPLE_X3, Y_ORBIT_3265),
        cx,
        cy,
        half_x,
        color=EXPLORER_AMBER,
        alpha=255,
        width_px=4.8,
    )

    # Layer-2 highlight rings behind the 3 exact points
    hl_al = int(round(220 * clamp01(highlight_intensity)))
    for xv, col in [
        (TRIPLE_X1, EXPLORER_GOLD),
        (TRIPLE_X2, EXPLORER_SELECT),
        (TRIPLE_X3, EXPLORER_GOLD),
    ]:
        cv.draw_highlight_point(
            xv, Y_ORBIT_3265, cx, cy, half_x, color=col, alpha=hl_al, outer_radius_px=9.8
        )
        cv.draw_point(
            xv,
            Y_ORBIT_3265,
            cx,
            cy,
            half_x,
            radius_px=PT_R_720 * 1.18,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
            alpha=255,
        )

    # Upright sans-serif Explorer labels (Rule 9!)
    cv.draw_label(
        TRIPLE_X1,
        Y_ORBIT_3265,
        "P1",
        cx,
        cy,
        half_x,
        offset_px=(-28, -28),
        size_px=16,
        color=EXPLORER_WHITE,
        alpha=255,
    )
    cv.draw_label(
        TRIPLE_X2,
        Y_ORBIT_3265,
        "P2",
        cx,
        cy,
        half_x,
        offset_px=(-10, -30),
        size_px=16,
        color=EXPLORER_WHITE,
        alpha=255,
    )
    cv.draw_label(
        TRIPLE_X3,
        Y_ORBIT_3265,
        "P3",
        cx,
        cy,
        half_x,
        offset_px=(8, -28),
        size_px=16,
        color=EXPLORER_WHITE,
        alpha=255,
    )

    # Clean parent labels on uncluttered arcs (clear of y > 590 safe zone)
    cv.draw_label(
        float(c27[0]) - float(c27[2]) * 0.94,
        float(c27[1]) + float(c27[2]) * 0.34,
        "C27",
        cx,
        cy,
        half_x,
        offset_px=(-42, -8),
        size_px=15,
        color=EXPLORER_CIRCLE,
        alpha=255,
    )
    cv.draw_label(
        0.26,
        2.14,
        "L388",
        cx,
        cy,
        half_x,
        offset_px=(14, -8),
        size_px=15,
        color=EXPLORER_LINE,
        alpha=255,
    )
    cv.draw_label(
        float(c15[0]) + float(c15[2]) * 0.74,
        float(c15[1]) + float(c15[2]) * 0.67,
        "C15",
        cx,
        cy,
        half_x,
        offset_px=(8, -14),
        size_px=15,
        color=EXPLORER_CIRCLE,
        alpha=255,
    )

    if show_coords:
        cv.draw_label(
            0.56,
            Y_ORBIT_3265,
            "d1",
            cx,
            cy,
            half_x,
            offset_px=(-10, 12),
            size_px=15,
            color=EXPLORER_GOLD,
            alpha=245,
        )
        cv.draw_label(
            2.46,
            Y_ORBIT_3265,
            "d2",
            cx,
            cy,
            half_x,
            offset_px=(-10, 12),
            size_px=15,
            color=EXPLORER_AMBER,
            alpha=245,
        )

    if show_recipe_leaders:
        # Three crisp leader lines from left recipe rows straight into P1, P2, P3
        targets_world = [
            (TRIPLE_X1, Y_ORBIT_3265, 344, 342, EXPLORER_CIRCLE, True),
            (TRIPLE_X2, Y_ORBIT_3265, 344, 412, EXPLORER_LINE, False),
            (TRIPLE_X3, Y_ORBIT_3265, 344, 482, EXPLORER_CIRCLE, False),
        ]
        for tx, ty, lx720, ly720, col, arch_above in targets_world:
            tx_p, ty_p = cv.to_px(tx, ty, cx, cy, half_x)
            sx_p, sy_p = lx720 * cv.scale, ly720 * cv.scale
            elbow_x = (lx720 + 62) * cv.scale
            if arch_above:
                pts = [
                    (sx_p, sy_p),
                    (elbow_x, sy_p - 40 * cv.scale),
                    (tx_p - 26 * cv.scale, sy_p - 40 * cv.scale),
                    (tx_p, ty_p),
                ]
            else:
                pts = [(sx_p, sy_p), (elbow_x, sy_p), (tx_p, ty_p)]
            cv.d.line(pts, fill=(*col, 175), width=max(1, int(round(1.35 * cv.scale))))
            cv.d.ellipse(
                [
                    sx_p - 3.5 * cv.scale,
                    sy_p - 3.5 * cv.scale,
                    sx_p + 3.5 * cv.scale,
                    sy_p + 3.5 * cv.scale,
                ],
                fill=(*col, 240),
            )

    return base, cv


# ---------------------------------------------------------------------------
# KF 08 — Fast Screen -> 60-Digit Check (One Real Triple)
# ---------------------------------------------------------------------------
def _kf08_verify_one_triple_parents(lsigs: np.ndarray, csigs: np.ndarray) -> Image.Image:
    base, cv = _draw_real_triple_scene(
        lsigs, csigs, cx=0.05, cy=0.18, half_x=4.55, show_coords=True, highlight_intensity=0.85
    )
    im = composite_explorer_over_rgb(base, cv.finish())
    mj_ratio = render_mathjax_rgba(
        r"\frac{d_2}{d_1} \approx 1.6180339887\ldots",
        ex_px=13.5,
        color=EXPLORER_GOLD,
        display=True,
        halo_px=0,
    )
    mj_d1 = render_mathjax_rgba(
        r"d_1 = 1.2090569265\ldots", ex_px=11.5, color=EXPLORER_WHITE, display=False, halo_px=0
    )
    mj_d2 = render_mathjax_rgba(
        r"d_2 = 1.9562952014\ldots", ex_px=11.5, color=EXPLORER_AMBER, display=False, halo_px=0
    )
    _draw_left_scrim_and_column(
        im,
        kicker="THREE-STAGE VERIFICATION",
        title="Trace One Golden Triple",
        y_rows_720=120,
        extras=[
            ("STAGE 1", "Fast screen · pass", EXPLORER_LINE),
            ("STAGE 2", "60-digit check · pass", EXPLORER_TEAL),
        ],
        math_blocks=[
            ("SPAN RATIO", mj_ratio, 8),
            ("", mj_d1, 5),
            ("", mj_d2, 10),
        ],
        scrim_width_720=430,
    )
    return im


# ---------------------------------------------------------------------------
# KF 09 — Exact Symbolic Zero Test (Real MathJax Nested Radicals!)
# ---------------------------------------------------------------------------
def _kf09_verify_exact_zero_test(lsigs: np.ndarray, csigs: np.ndarray) -> Image.Image:
    base, cv = _draw_real_triple_scene(
        lsigs, csigs, cx=-0.05, cy=0.22, half_x=4.45, show_coords=True, highlight_intensity=1.0
    )
    im = composite_explorer_over_rgb(base, cv.finish())

    mj_x1 = render_mathjax_rgba(
        r"x_1 = 1 - \frac{\sqrt{30 - 6\sqrt{5}}}{4}",
        ex_px=10.6,
        color=EXPLORER_WHITE,
        display=False,
        halo_px=0,
    )
    mj_x2 = render_mathjax_rgba(
        r"x_2 = \frac{7 - \sqrt{5}}{4}", ex_px=10.6, color=EXPLORER_WHITE, display=False, halo_px=0
    )
    mj_x3 = render_mathjax_rgba(
        r"x_3 = \frac{3}{2} + \frac{\sqrt{30 + 6\sqrt{5}}}{4}",
        ex_px=10.6,
        color=EXPLORER_WHITE,
        display=False,
        halo_px=0,
    )
    mj_zero = render_mathjax_rgba(
        r"d_2 - \varphi\,d_1 = 0", ex_px=14.4, color=EXPLORER_TEAL, display=True, halo_px=0
    )

    _draw_left_scrim_and_column(
        im,
        kicker="EXACT SYMBOLIC PROOF",
        title="Zero False Positives",
        y_rows_720=100,
        math_blocks=[
            ("P1", mj_x1, 5),
            ("P2", mj_x2, 5),
            ("P3", mj_x3, 12),
            ("STAGE 3 · EXACT ZERO TEST", mj_zero, 10),
        ],
        extra_note_rows=[
            ("CERTIFIED SECTIONS", "46,534,968", EXPLORER_GOLD),
            ("FALSE POSITIVES", "0  (240.7 CPU-h)", EXPLORER_TEAL),
        ],
        scrim_width_720=448,
    )
    return im


# ---------------------------------------------------------------------------
# KF 10 — 148 MB Compact Parent Recipe Reconstructing Live
# ---------------------------------------------------------------------------
def _kf10_archive_live_reconstruct(lsigs: np.ndarray, csigs: np.ndarray) -> Image.Image:
    base, cv = _draw_real_triple_scene(
        lsigs,
        csigs,
        cx=-0.10,
        cy=0.22,
        half_x=4.55,
        show_coords=False,
        show_recipe_leaders=True,
        highlight_intensity=1.0,
    )
    im = composite_explorer_over_rgb(base, cv.finish())

    # Compact parent recipe tuples aligned with leader starts (y=342,412,482)
    _draw_left_scrim_and_column(
        im,
        kicker="COMPACT PROVENANCE",
        title="Rebuilt On Demand",
        y_rows_720=112,
        rows=[
            ("ARCHIVE SIZE", "148 MB", EXPLORER_GOLD),
            ("COMPRESSION", "13,500×", EXPLORER_TEAL),
            ("UNIQUE POINTS", "10,694,683", EXPLORER_WHITE),
        ],
        scrim_width_720=420,
    )
    draw = ImageDraw.Draw(im)
    f_hdr = _load_font(12, bold=True)
    f_tup = _load_font(20, bold=True)
    f_sub = _load_font(12, bold=False)
    draw.line([(48, 304), (318, 304)], fill=(56, 70, 96), width=1)
    draw.text((48, 311), "PARENT RECIPE  (curve 1, curve 2, branch)", fill=SLATE_RGB, font=f_hdr)
    recipes = [
        (332, "P1  ←  (L12288, C27, −)", "Circle left branch", EXPLORER_CIRCLE),
        (402, "P2  ←  (L12288, L388, 0)", "Unique line crossing", EXPLORER_LINE),
        (472, "P3  ←  (L12288, C15, +)", "Circle right branch", EXPLORER_CIRCLE),
    ]
    for ry, tup, sub, col in recipes:
        draw.text((48, ry), tup, fill=col, font=f_tup)
        draw.text((48, ry + 26), sub, fill=DIM_WHITE, font=f_sub)
    return im


def _render_oort_offset(
    fc: FabricContext,
    oort: dict[str, np.ndarray],
    cx_w: float,
    hx: float,
    *,
    show_stars: bool = True,
    show_rings: bool = True,
    show_frontier: bool = True,
) -> Image.Image:
    """Native C99 HDR Oort-cloud renderer shifted cleanly for left-column composition."""
    hy = hx * H / W
    xmin, xmax, ymin, ymax = cx_w - hx, cx_w + hx, -hy, hy

    lbuf = np.zeros((H, W), dtype=np.float32)
    accum_lines(lbuf, fc.la, fc.lb, fc.lc, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    cbuf: np.ndarray | None = None
    if hx <= 600.0:
        cbuf = np.zeros((H, W), dtype=np.float32)
        accum_circles_fast(cbuf, fc.ccx, fc.ccy, fc.ccr, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)

    dec = max(0.0, math.log10(max(hx, 15.0) / 15.0))
    l_nz = lbuf[lbuf > 0]
    p_l = max(1.0, float(np.percentile(l_nz, 99.6))) if l_nz.size > 0 else 1.0
    l_scale = 0.85 * (1.0 - 0.10 * min(dec, 6.5))
    l_val = (np.clip(np.log1p(lbuf * (8.0 / p_l)) / math.log1p(12.0), 0.0, 1.0) ** 1.65) * l_scale

    arr = np.empty((H, W, 3), dtype=np.float32)
    arr[:, :, 0] = BG_RGB[0] + l_val * 56.0
    arr[:, :, 1] = BG_RGB[1] + l_val * 196.0
    arr[:, :, 2] = BG_RGB[2] + l_val * 246.0

    if cbuf is not None:
        c_nz = cbuf[cbuf > 0]
        p_c = max(1.0, float(np.percentile(c_nz, 99.6))) if c_nz.size > 0 else 1.0
        c_val = (np.clip(np.log1p(cbuf * (8.5 / p_c)) / math.log1p(12.0), 0.0, 1.0) ** 1.55) * 1.05
        arr[:, :, 0] += c_val * 236.0
        arr[:, :, 1] += c_val * 86.0
        arr[:, :, 2] += c_val * 252.0

    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if show_stars and hx >= 900.0:
        xs_o, ys_o, rs_o = oort["xs"], oort["ys"], oort["rs"]
        n_vis = int(np.searchsorted(-rs_o, -(max(100.0, hx * 0.002)), side="right"))
        if n_vis > 0:
            ss_o = 2
            sbuf = np.zeros((H * ss_o, W * ss_o), dtype=np.float32)
            wt_o = np.ones(n_vis, dtype=np.float32)
            accum_points(
                sbuf,
                xs_o[:n_vis],
                ys_o[:n_vis],
                wt_o,
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
                reflect_d2=False,
            )
            star_fade = smoothstep((math.log10(hx) - math.log10(900.0)) / 0.65)
            base = _composite_stars(
                base,
                sbuf,
                ss=ss_o,
                min_hits=2.0,
                single_alpha=0.72 * star_fade,
                hub_boost=0.95,
                gamma=1.22,
            )

    ov = ExplorerCanvas(W, H, ss=2, transparent=True)

    if show_rings:
        scale_specs = (
            (13.5, "13.5", EXPLORER_CIRCLE, 22.0),
            (1_000.0, "1,000", EXPLORER_GOLD, -16.0),
            (100_000.0, "100,000", EXPLORER_GOLD, 16.0),
            (1_000_000.0, "1M", EXPLORER_GOLD, -14.0),
            (10_000_000.0, "10M", EXPLORER_GOLD, 14.0),
            (30_358_813.68, "30.36M", EXPLORER_LINE, 18.0),
        )
        for r_val, lbl, col, ang_deg in scale_specs:
            r_px = (r_val / hx) * (W * 0.5)
            if r_px < 4.0 or r_px > W * 0.68:
                continue
            ov.draw_circle_static(
                (0.0, 0.0), r_val, cx_w, 0.0, hx, color=col, alpha=190, width_px=1.35
            )
            if 55.0 <= r_px <= H * 0.44:
                ang = math.radians(ang_deg)
                ov.draw_label(
                    r_val * math.cos(ang),
                    r_val * math.sin(ang),
                    lbl,
                    cx_w,
                    0.0,
                    hx,
                    offset_px=(8, -10),
                    size_px=15,
                    color=col,
                    alpha=235,
                )

    if show_frontier:
        ray_lids = OORT_PRIMARY_LIDS if hx < 4_000_000.0 else OORT_FRONTIER_LIDS
        for lid in ray_lids:
            idx = int(lid)
            la_i, lb_i, lc_i = float(fc.la[idx]), float(fc.lb[idx]), float(fc.lc[idx])
            is_pri = idx in OORT_PRIMARY_LIDS
            if abs(lb_i) >= abs(la_i):
                p1 = (xmin - hx * 0.1, -(la_i * (xmin - hx * 0.1) + lc_i) / lb_i)
                p2 = (xmax + hx * 0.1, -(la_i * (xmax + hx * 0.1) + lc_i) / lb_i)
            else:
                p1 = (-(lb_i * (ymin - hy * 0.1) + lc_i) / la_i, ymin - hy * 0.1)
                p2 = (-(lb_i * (ymax + hy * 0.1) + lc_i) / la_i, ymax + hy * 0.1)
            ov.draw_segment(
                p1,
                p2,
                cx_w,
                0.0,
                hx,
                color=EXPLORER_LINE,
                alpha=155 if is_pri else 88,
                width_px=1.5 if is_pri else 1.0,
            )

    if hx >= 400_000.0:
        for px_w, py_w in oort["pts_gt_1m"]:
            ov.draw_point(
                float(px_w), float(py_w), cx_w, 0.0, hx, radius_px=2.0, ring_px=1.0, alpha=230
            )
    if hx >= 8_000_000.0:
        for px_w, py_w in oort["pts_21m"]:
            ov.draw_point(
                float(px_w), float(py_w), cx_w, 0.0, hx, radius_px=3.0, ring_px=1.3, alpha=245
            )
        for px_w, py_w in oort["pts_30m"]:
            ov.draw_highlight_point(
                float(px_w),
                float(py_w),
                cx_w,
                0.0,
                hx,
                color=EXPLORER_GOLD,
                alpha=220,
                outer_radius_px=11.0,
            )
            ov.draw_point(
                float(px_w),
                float(py_w),
                cx_w,
                0.0,
                hx,
                radius_px=3.5,
                ring_px=1.5,
                fill_color=EXPLORER_WHITE,
                alpha=255,
            )

    # Luminous core dot representing the 13.5 circle universe from afar
    if hx > 180.0:
        ov.draw_highlight_point(
            0.0, 0.0, cx_w, 0.0, hx, color=EXPLORER_CIRCLE, alpha=205, outer_radius_px=6.5
        )
        ov.draw_point(
            0.0,
            0.0,
            cx_w,
            0.0,
            hx,
            radius_px=2.6,
            ring_px=1.0,
            fill_color=EXPLORER_WHITE,
            alpha=255,
        )

    return composite_explorer_over_rgb(base, ov.finish())


# ---------------------------------------------------------------------------
# KF 11 — Oort Cloud Pullback Past the 13.5 Circle Bound
# ---------------------------------------------------------------------------
def _kf11_oort_pullback_l3_bound(fc: FabricContext, oort: dict[str, np.ndarray]) -> Image.Image:
    # Mid-pullback past r = 1,000 showing outer starfield waking around the glowing L3 core
    im = _render_oort_offset(
        fc, oort, cx_w=-1_150.0, hx=3_900.0, show_stars=True, show_rings=True, show_frontier=True
    )
    _draw_left_scrim_and_column(
        im,
        kicker="OUTER CLOUD  ·  BEYOND ARCS",
        title="Leaving the Circle Bound",
        y_rows_720=124,
        rows=[
            ("CIRCLE BOUND", "13.5", EXPLORER_CIRCLE),
            ("OUTER CROSSINGS", "1,180,450", EXPLORER_WHITE),
        ],
        extras=[
            ("OUTER CLOUD", "> 100 units", EXPLORER_LINE),
        ],
        scrim_width_720=430,
    )
    return im


# ---------------------------------------------------------------------------
# KF 12 — Full 30.36M Reach & The Level-4 Cliff
# ---------------------------------------------------------------------------
def _kf12_level4_cliff_frontier(fc: FabricContext, oort: dict[str, np.ndarray]) -> Image.Image:
    im = _render_oort_offset(
        fc,
        oort,
        cx_w=-15_500_000.0,
        hx=60_000_000.0,
        show_stars=True,
        show_rings=True,
        show_frontier=True,
    )
    mj_l4 = render_mathjax_rgba(
        r"\sim 10^{18}", ex_px=24.0, color=EXPLORER_CORAL, display=True, halo_px=0
    )
    _draw_left_scrim_and_column(
        im,
        kicker="NEXT FRONTIER  ·  SCALE JUMP",
        title="The Edge of Level Four",
        y_rows_720=122,
        rows=[
            ("L3 OUTER REACH", "30,358,813.68", EXPLORER_LINE),
        ],
        math_blocks=[
            ("L4 CROSSINGS", mj_l4, 12),
        ],
        extra_note_rows=[
            ("L4 CIRCLES", "> 91 million", EXPLORER_GOLD),
            ("FRONTIER STARS", "4", EXPLORER_WHITE),
        ],
        scrim_width_720=430,
    )
    return im


def main() -> None:
    """Render all 12 Episode 9 storyboard keyframes and the 4x3 contact sheet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading L2, L3 signatures, orbit_3265, and Oort cloud cache...")
    l2 = _load_l2_geometry()
    sigs = np.load(SIGS_PATH)
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)
    o3265_npz = np.load(SECTIONS_DIR / "orbit_3265.npz")
    o3265 = {k: o3265_npz[k] for k in o3265_npz.files}
    all_x = _compute_orbit_3265_crossings(lsigs, csigs)
    print(f"Verified orbit_3265 sorted crossings: {len(all_x):,}")

    fc = get_fabric_context()
    oort_npz = np.load(OORT_CACHE_PATH)
    oort = {k: oort_npz[k] for k in oort_npz.files}

    frames: list[tuple[str, str, Image.Image]] = [
        (
            "kf_01_hook_carrier_sweep.png",
            "KF 01 · Zero-Text 1D Carrier-Line Sweep",
            _kf01_hook_carrier_sweep(lsigs, csigs, all_x),
        ),
        (
            "kf_02_l2_solves_directly.png",
            "KF 02 · Level 2 — Solves Directly (< 2 s)",
            _kf02_l2_solves_directly(l2),
        ),
        (
            "kf_03_l3_naive_wall.png",
            "KF 03 · Level 3 — The Naive Wall (~2.37B Slots)",
            _kf03_l3_naive_wall(l2, lsigs, csigs),
        ),
        (
            "kf_04_d2_four_line_orbit.png",
            "KF 04 · Real 4-Line Orbit & D2 Mirrors",
            _kf04_d2_four_line_orbit(l2, lsigs),
        ),
        (
            "kf_05_d2_fold_reduction.png",
            "KF 05 · Klein D2 Fold (17,562 → 4,449, 3.95×)",
            _kf05_d2_fold_reduction(l2, lsigs),
        ),
        (
            "kf_06_pivot_one_carrier_line.png",
            "KF 06 · 1D Carrier-Line Pivot (67,901 Crossings)",
            _kf06_pivot_one_carrier_line(lsigs, csigs, all_x),
        ),
        (
            "kf_07_pivot_sorted_sections.png",
            "KF 07 · Sorted Axis & 139,814 Golden Sections",
            _kf07_pivot_sorted_sections(lsigs, csigs, all_x, o3265),
        ),
        (
            "kf_08_verify_one_triple_parents.png",
            "KF 08 · Fast Screen → 60-Digit Check (C27, L388, C15)",
            _kf08_verify_one_triple_parents(lsigs, csigs),
        ),
        (
            "kf_09_verify_exact_zero_test.png",
            "KF 09 · Exact Symbolic Zero Test (0 False Positives)",
            _kf09_verify_exact_zero_test(lsigs, csigs),
        ),
        (
            "kf_10_archive_live_reconstruct.png",
            "KF 10 · 148 MB Parent Recipe Live Rebuild",
            _kf10_archive_live_reconstruct(lsigs, csigs),
        ),
        (
            "kf_11_oort_pullback_l3_bound.png",
            "KF 11 · Pullback Past 13.5 Circle Bound",
            _kf11_oort_pullback_l3_bound(fc, oort),
        ),
        (
            "kf_12_level4_cliff_frontier.png",
            "KF 12 · 30.36M Reach & Level-4 Cliff (~10¹⁸)",
            _kf12_level4_cliff_frontier(fc, oort),
        ),
    ]

    for old in OUT_DIR.glob("kf_*.png"):
        old.unlink()

    for fname, _lbl, im in frames:
        p = OUT_DIR / fname
        im.save(p)
        print(f"Wrote {p.name} ({im.size[0]}x{im.size[1]})")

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
