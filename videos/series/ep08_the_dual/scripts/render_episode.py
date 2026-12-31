"""Unified frame-by-frame Episode 8 renderer ("The Dual" — 720p look-dev & 1440p master).

Reads exact locked cue timings from ``timeline.json``. Zero static PNG zooming,
zero Gaussian blur (analytical subpixel disc/Lorentzian HDR splatting only), canonical
Explorer grammar (green seeds, dark-moated white points, cyan bidirectional rays, magenta
CCW circles, Layer-2 gold collars, upright sans-serif point/element IDs, MathJax algebra).

Includes the side-thread ``1.747B`` ``Just Points`` cloud (``hx = 18.0``) juxtaposition
hook against the ``17,474``-point Polar Dual mandala when ``cache_point_cloud_<w>x<h>.npz``
is present (or builds it in a separate subprocess before ``mp.Pool`` fork in non-smoke mode).

Every custom HUD offset, font size, scrim width, line width, point radius, and MathJax
``ex_px`` scales cleanly by ``s = w / 1280.0`` (``2.0`` at ``2560x1440``), keeping the
bottom 18% (``y > int(1180 * w / 2560)``) completely free of text.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

_EP_DIR = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
_SERIES_DIR = _EP_DIR.parent
_COMMON_DIR = _SERIES_DIR / "common"
_REPO_ROOT = _SERIES_DIR.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_COMMON_DIR), str(_SCRIPTS_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from explorer_render import (  # noqa: E402
    BG_RGB,
    EXPLORER_CIRCLE,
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
    ExplorerCanvas,
    clamp01,
    composite_explorer_over_rgb,
    draw_left_tally,
    draw_tv_overlay,
    smoothstep,
)
from fabric_render import (  # noqa: E402
    get_fabric_context,
    render_c99_elemental_hx18,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from series_common import (  # noqa: E402
    build_episode_master_contact_sheet,
    compute_act_beat_frames,
    concat_acts_and_mux_audio,
    open_act_video_writer,
    promote_series_package,
    save_contact_sheet_from_frames,
    worker_count,
)

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font, accum_lines  # noqa: E402

FPS = 30
SLUG = "ep08_the_dual"
TL_PATH = _EP_DIR / "timeline.json"
WAV_PATH = _EP_DIR / f"{SLUG}.wav"
M4A_PATH = _EP_DIR / f"{SLUG}.m4a"
SEG_DIR = _EP_DIR / "segments"
POLAR_CACHE = _COMMON_DIR / "cache_polar_dual.npz"
SIGS_PATH = _REPO_ROOT / "runs" / "l3_structures_sigs.npz"

PHI = (1.0 + math.sqrt(5.0)) * 0.5
SQRT3 = math.sqrt(3.0)
SQRT15 = math.sqrt(15.0)
THETA_STAR_DEG = math.degrees(math.atan(1.0 / (SQRT3 * (PHI**3))))

VIOLET = (167, 139, 250)
SLATE_BLUE = (108, 138, 178)
CORAL = (255, 107, 107)

_ACT_PLAN_IDS = (
    "act1_hook_and_l2",
    "act2_twisted_star",
    "act3_spread_stars_and_ring",
    "act4_primal_dual_morph",
    "act5_mandala_and_living_forms",
)


# ---------------------------------------------------------------------------
# Timing, Easing & Resolution-Scaled HUD Helpers
# ---------------------------------------------------------------------------


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def _log_lerp(a: float, b: float, u: float) -> float:
    return a * ((b / a) ** u)


def _find_cue(act: dict[str, object], action_name: str) -> tuple[float, float]:
    for c in act["cues"]:  # type: ignore[union-attr]
        if c["action"] == action_name:
            return float(c["local_start"]), float(c["local_end"])
    raise KeyError(f"Cue {action_name!r} missing in act {act['id']!r}")


def _cue_u(t_sec: float, c_span: tuple[float, float]) -> float:
    return clamp01((t_sec - c_span[0]) / max(1e-4, c_span[1] - c_span[0]))


def _safe_bot_y(w: int) -> int:
    """Bottom 18% safe-zone ceiling: 590 at 720p, 1180 at 1440p."""
    return int(1180 * w / 2560)


def _fmt_mmss(sec: float) -> str:
    total = int(round(max(0.0, sec)))
    mm, ss = divmod(total, 60)
    return f"{mm}:{ss:02d}"


def _draw_top_left_scrim_scaled(
    im: Image.Image,
    *,
    w_sc_720: float = 620.0,
    h_sc_720: float = 128.0,
    alpha: float = 218.0,
    fade: float = 1.0,
) -> None:
    """Soft feathered obsidian scrim behind the top-left title scaled by ``w / 1280.0``."""
    fa = clamp01(fade)
    if fa <= 0.01:
        return
    w, h = im.size
    s = w / 1280.0
    sw = min(w, max(16, int(round(w_sc_720 * s))))
    sh = min(h, max(16, int(round(h_sc_720 * s))))
    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.45, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = np.clip((1.0 - ys) / 0.48, 0.0, 1.0)
    fy = fy * fy * (3.0 - 2.0 * fy)
    arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    arr[..., 0] = BG_RGB[0]
    arr[..., 1] = BG_RGB[1]
    arr[..., 2] = BG_RGB[2]
    arr[..., 3] = (alpha * fa * (fy[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(arr, mode="RGBA")
    patch = im.crop((0, 0, sw, sh)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, 0))


def _paste_rgba(im: Image.Image, ov: Image.Image, x0: int, y0: int, alpha: float = 1.0) -> None:
    a = clamp01(alpha)
    if a <= 0.01:
        return
    if a < 0.995:
        ov = ov.copy()
        r, g, b, al = ov.split()
        al = al.point(lambda p: int(p * a))
        ov = Image.merge("RGBA", (r, g, b, al))
    w, h = im.size
    ew, eh = ov.size
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(w, x0 + ew), min(h, y0 + eh)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub = ov.crop((cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0))
    patch = im.crop((cx0, cy0, cx1, cy1)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, sub).convert("RGB"), (cx0, cy0))


def _draw_compact_left_stack_scaled(
    im: Image.Image,
    rows: list[tuple[str, str, tuple[int, int, int]]],
    *,
    y_top_720: float = 128.0,
    row_step_720: float = 58.0,
    val_size_720: float = 30.0,
    lbl_size_720: float = 13.0,
    divider_after: int | None = None,
    math_block: tuple[str, Image.Image] | None = None,
    extra_math: Image.Image | None = None,
    scrim_alpha: float = 232.0,
    row_alphas: list[float] | None = None,
    math_alpha: float = 1.0,
    fade: float = 1.0,
) -> None:
    """Frameless flush-left HUD stack scaled cleanly by ``s = w / 1280.0``."""
    fa = clamp01(fade)
    if fa <= 0.01:
        return
    w, _h = im.size
    s = w / 1280.0
    safe_y = _safe_bot_y(w) - max(2, int(round(2 * s)))

    x_left = int(round(48 * s))
    y_top = int(round(y_top_720 * s))
    row_step = int(round(row_step_720 * s))
    lbl_sz = max(10, int(round(lbl_size_720 * s)))
    val_sz = max(14, int(round(val_size_720 * s)))
    div_w = int(round(72 * s))
    div_h = max(1, int(round(s)))

    f_lbl = _load_font(lbl_sz, bold=True)
    f_val = _load_font(val_sz, bold=True)
    probe = ImageDraw.Draw(im)

    max_w = max(
        max(probe.textlength(lbl, font=f_lbl), probe.textlength(val, font=f_val))
        for lbl, val, _ in rows
    )
    if math_block is not None:
        max_w = max(max_w, probe.textlength(math_block[0], font=f_lbl), float(math_block[1].width))
    if extra_math is not None:
        max_w = max(max_w, float(extra_math.width))

    tot_h = len(rows) * row_step
    if divider_after is not None:
        tot_h += int(round(18 * s))
    if math_block is not None:
        tot_h += int(round(24 * s)) + lbl_sz + int(round(6 * s)) + math_block[1].height
    if extra_math is not None:
        tot_h += int(round(14 * s)) + extra_math.height

    sc_w = min(w, int(round(x_left + max_w + 96 * s)))
    sy0 = max(0, y_top - int(round(22 * s)))
    sy1 = min(safe_y, y_top + tot_h + int(round(22 * s)))
    sh = max(1, sy1 - sy0)

    xs = np.linspace(0.0, 1.0, sc_w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.28, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy_t = np.clip(ys / 0.12, 0.0, 1.0)
    fy_t = fy_t * fy_t * (3.0 - 2.0 * fy_t)
    fy_b = np.clip((1.0 - ys) / 0.16, 0.0, 1.0)
    fy_b = fy_b * fy_b * (3.0 - 2.0 * fy_b)
    fy = np.minimum(fy_t, fy_b)

    sc_arr = np.zeros((sh, sc_w, 4), dtype=np.uint8)
    sc_arr[..., 0] = BG_RGB[0]
    sc_arr[..., 1] = BG_RGB[1]
    sc_arr[..., 2] = BG_RGB[2]
    sc_arr[..., 3] = (scrim_alpha * fa * (fy[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(sc_arr, mode="RGBA")
    od = ImageDraw.Draw(ov)

    cy = y_top - sy0
    for idx, (lbl, val, col) in enumerate(rows):
        if cy + lbl_sz + val_sz > sh + int(round(2 * s)):
            break
        ra = fa * (
            clamp01(row_alphas[idx]) if (row_alphas is not None and idx < len(row_alphas)) else 1.0
        )
        if ra > 0.01:
            od.text((x_left, cy), lbl, fill=(182, 196, 218, int(238 * ra)), font=f_lbl)
            od.text(
                (x_left, cy + lbl_sz + int(round(4 * s))),
                val,
                fill=(*col, int(255 * ra)),
                font=f_val,
            )
        cy += row_step
        if divider_after is not None and idx == divider_after:
            od.line(
                [(x_left, cy - int(round(5 * s))), (x_left + div_w, cy - int(round(5 * s)))],
                fill=(94, 114, 144, int(175 * fa)),
                width=div_h,
            )
            cy += int(round(14 * s))

    ma = fa * clamp01(math_alpha)
    if math_block is not None and cy + int(round(16 * s)) + math_block[1].height <= sh + int(
        round(8 * s)
    ):
        if ma > 0.01:
            od.line(
                [(x_left, cy - int(round(2 * s))), (x_left + div_w, cy - int(round(2 * s)))],
                fill=(94, 114, 144, int(175 * ma)),
                width=div_h,
            )
            cy += int(round(12 * s))
            od.text((x_left, cy), math_block[0], fill=(182, 196, 218, int(238 * ma)), font=f_lbl)
            cy += lbl_sz + int(round(6 * s))
            if cy + math_block[1].height <= sh:
                m_src = math_block[1]
                if ma < 0.995:
                    m_src = m_src.copy()
                    r, g, b, al = m_src.split()
                    al = al.point(lambda p: int(p * ma))
                    m_src = Image.merge("RGBA", (r, g, b, al))
                ov.alpha_composite(m_src, (x_left, cy))
                cy += math_block[1].height + int(round(10 * s))
        else:
            cy += (
                int(round(12 * s))
                + lbl_sz
                + int(round(6 * s))
                + math_block[1].height
                + int(round(10 * s))
            )

    if extra_math is not None and cy + extra_math.height <= sh and ma > 0.01:
        m_src = extra_math
        if ma < 0.995:
            m_src = m_src.copy()
            r, g, b, al = m_src.split()
            al = al.point(lambda p: int(p * ma))
            m_src = Image.merge("RGBA", (r, g, b, al))
        ov.alpha_composite(m_src, (x_left, cy))

    patch = im.crop((0, sy0, sc_w, sy1)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, sy0))


def _draw_panel_kicker(
    im: Image.Image,
    text: str,
    x_center_px: int,
    y_top_720: float,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Small centered upright sans-serif label at top of a split sub-panel."""
    a = clamp01(alpha)
    if a <= 0.02:
        return
    w, _h = im.size
    s = w / 1280.0
    fnt = _load_font(max(11, int(round(13.5 * s))), bold=True)
    ov = Image.new("RGBA", (w, int(round(80 * s))), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    tw = od.textlength(text, font=fnt)
    yt = int(round(y_top_720 * s))
    od.text(
        (x_center_px - tw * 0.5, yt),
        text,
        fill=(*color, int(245 * a)),
        font=fnt,
        stroke_width=max(2, int(round(3.0 * s))),
        stroke_fill=(*BG_RGB, int(235 * a)),
    )
    _paste_rgba(im, ov, 0, 0)


# ---------------------------------------------------------------------------
# Pre-Caching & Data Loading (Main Process Before Pool Fork)
# ---------------------------------------------------------------------------


def _spread_masks(lsigs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute exact boolean masks for the 5 D6 spread families."""
    a, b = lsigs[:, 0], lsigs[:, 1]
    s = (a * a) / (a * a + b * b)
    families: dict[str, list[float]] = {
        "hex": [0.0, 0.25, 0.75, 1.0],
        "star": [
            3.0 / 8.0,
            5.0 / 8.0,
            (7.0 - 3.0 * math.sqrt(5.0)) / 16.0,
            (7.0 + 3.0 * math.sqrt(5.0)) / 16.0,
            (9.0 - 3.0 * math.sqrt(5.0)) / 16.0,
            (9.0 + 3.0 * math.sqrt(5.0)) / 16.0,
        ],
        "split12": [
            1.0 / 16.0,
            15.0 / 16.0,
            (9.0 - 3.0 * math.sqrt(5.0)) / 32.0,
            (9.0 + 3.0 * math.sqrt(5.0)) / 32.0,
            (23.0 - 3.0 * math.sqrt(5.0)) / 32.0,
            (23.0 + 3.0 * math.sqrt(5.0)) / 32.0,
        ],
        "dodec": [(2.0 - SQRT3) / 4.0, 0.5, (2.0 + SQRT3) / 4.0],
        "rat28": [1.0 / 28.0, 3.0 / 28.0, 3.0 / 7.0, 4.0 / 7.0, 25.0 / 28.0, 27.0 / 28.0],
    }
    masks: dict[str, np.ndarray] = {}
    for key, vals in families.items():
        m = np.zeros(len(lsigs), dtype=bool)
        for v in vals:
            m |= np.abs(s - v) < 1e-7
        masks[key] = m
    return masks


def _load_bundle() -> dict[str, object]:
    """Load exact L2 model, L3 line signatures, and Polar Dual cache once before fork."""
    m2 = build_level(2)
    pts_xy: dict[str, tuple[float, float]] = {
        m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points
    }
    l2_lines: list[dict[str, object]] = []
    for ln in m2.lines:
        a_s, b_s, c_s = [float(v.evalf()) for v in ln.coefficients]
        nrm = math.hypot(a_s, b_s)
        a_n, b_n, c_n = a_s / nrm, b_s / nrm, c_s / nrm
        ang = (math.degrees(math.atan2(-a_n, b_n)) + 180.0) % 180.0
        lid = m2[ln].ID
        dual = None if abs(c_n) < 1e-9 else (-a_n / c_n, -b_n / c_n)
        l2_lines.append(
            {
                "id": lid,
                "p1": (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
                "p2": (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
                "a": a_n,
                "b": b_n,
                "c": c_n,
                "ang": ang,
                "dual": dual,
            }
        )
    l2_circs: list[dict[str, object]] = [
        {
            "id": m2[c].ID,
            "center": (float(c.center.x.evalf()), float(c.center.y.evalf())),
            "r": float(c.radius.evalf()),
        }
        for c in m2.circles
    ]

    with np.load(SIGS_PATH) as sd:
        lsigs = np.asarray(sd["lsigs"], dtype=np.float64)
    with np.load(POLAR_CACHE) as pd:
        dual_data = {k: np.asarray(pd[k]) for k in pd.files}

    # Ensure unit-normal lsigs for exact radial/dual math
    lnorm = np.hypot(lsigs[:, 0], lsigs[:, 1])
    lsigs = np.ascontiguousarray(lsigs / lnorm[:, None], dtype=np.float64)

    # Precompute Twisted Star +75 / -75 masks
    is_star = np.asarray(dual_data["is_star"], dtype=bool)
    a, b, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]
    ang = (np.degrees(np.arctan2(-a, b)) + 180.0) % 30.0
    is_plus = is_star & (np.abs(((ang - THETA_STAR_DEG) + 15.0) % 30.0 - 15.0) < 1e-4)
    is_minus = is_star & (~is_plus)

    # Precompute L2 star-line incidence counts (51 anchors)
    sa, sb, sc = a[is_star], b[is_star], c[is_star]
    star_counts: dict[str, int] = {}
    for pid, (px, py) in pts_xy.items():
        cnt = int((np.abs(sa * px + sb * py + sc) < 1e-6).sum())
        if cnt > 0:
            star_counts[pid] = cnt

    # Precompute 5 D6 spread masks
    spread_masks = _spread_masks(lsigs)

    # Precompute super-pencil hub line masks (V,W / Golden-Hex 4 / Lucas-29 4)
    vw_ids = ("V", "W")
    hex_ids = ("A6", "E7", "F8", "L4")
    luc_ids = ("F7", "G8", "K4", "Z5")
    m_vw = np.zeros(len(lsigs), dtype=bool)
    for pid in vw_ids:
        px, py = pts_xy[pid]
        m_vw |= np.abs(a * px + b * py + c) < 1e-6
    m_hex = np.zeros(len(lsigs), dtype=bool)
    for pid in hex_ids:
        px, py = pts_xy[pid]
        m_hex |= np.abs(a * px + b * py + c) < 1e-6
    m_luc = np.zeros(len(lsigs), dtype=bool)
    for pid in luc_ids:
        px, py = pts_xy[pid]
        m_luc |= np.abs(a * px + b * py + c) < 1e-6

    # Precompute morph pencil dual beads for A, B, E, F, V, W
    pencil_sets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid in ("A", "B", "E", "F", "V", "W"):
        px, py = pts_xy[pid]
        m = (np.abs(a * px + b * py + c) < 1e-6) & (np.abs(c) > 1e-6)
        am, bm, cm = a[m], b[m], c[m]
        fx_v, fy_v = -am * cm, -bm * cm
        ux_v, uy_v = -am / cm, -bm / cm
        pencil_sets[pid] = (fx_v, fy_v, ux_v, uy_v)

    # Precompute envelope masks & parallel Thales angles
    r_primal = SQRT3 / 4.0
    m_ring = (np.abs(np.abs(c) - r_primal) < 1e-6) & (np.abs(c) > 1e-6)
    m_ell = (np.abs(a * a + 0.75 * b * b - c * c) < 1e-6) & (np.abs(c) > 1e-6)
    ang180 = (np.degrees(np.arctan2(-a, b)) + 180.0) % 180.0
    parallel_bundles: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for target_ang in (0.0, 30.0, 60.0, 90.0, 120.0, 150.0):
        mp_m = (np.abs(((ang180 - target_ang) + 90.0) % 180.0 - 90.0) < 1e-4) & (np.abs(c) > 1e-6)
        am, bm, cm = a[mp_m], b[mp_m], c[mp_m]
        parallel_bundles.append((target_ang, -am * cm, -bm * cm, -am / cm, -bm / cm))

    # Unit circle / inside / outside counts on dual["ok"]
    ok = np.asarray(dual_data["ok"], dtype=bool)
    rr_ok = np.hypot(dual_data["ux"][ok], dual_data["uy"][ok])
    p92_nsec = float(np.percentile(np.log1p(np.maximum(0.0, dual_data["nsec"][ok]) / 140.0), 92.0))
    p95_nsec = float(np.percentile(np.log1p(np.maximum(0.0, dual_data["nsec"][ok]) / 140.0), 95.0))
    p98_nsec = float(np.percentile(np.log1p(np.maximum(0.0, dual_data["nsec"][ok]) / 140.0), 98.0))

    # Origin lines (departing to inf)
    is_origin_line = np.abs(c) < 1e-6
    orig_angs = ang180[is_origin_line]

    # W* track beads for Act 5 Golden Ray Fans
    wx, wy = pts_xy["W"]
    mw = (np.abs(a * wx + b * wy + c) < 1e-6) & (np.abs(c) > 1e-6)
    ux_w, uy_w = -a[mw] / c[mw], -b[mw] / c[mw]
    w_ord = np.argsort(ux_w)
    w_rail_pts = np.column_stack([ux_w[w_ord], uy_w[w_ord]])

    return {
        "pts_xy": pts_xy,
        "l2_lines": l2_lines,
        "l2_circs": l2_circs,
        "lsigs": lsigs,
        "dual": dual_data,
        "is_star": is_star,
        "is_plus": is_plus,
        "is_minus": is_minus,
        "star_counts": star_counts,
        "spread_masks": spread_masks,
        "m_vw": m_vw,
        "m_hex": m_hex,
        "m_luc": m_luc,
        "pencil_sets": pencil_sets,
        "m_ring": m_ring,
        "m_ell": m_ell,
        "parallel_bundles": parallel_bundles,
        "rr_ok": rr_ok,
        "p_nsec": (max(1.0, p92_nsec), max(1.0, p95_nsec), max(1.0, p98_nsec)),
        "orig_angs": orig_angs,
        "w_rail_pts": w_rail_pts,
    }


def _precache_mathjax(scale: float) -> dict[str, Image.Image]:
    """Pre-render all MathJax RGBA formulas cleanly at target scale ``s = w / 1280.0``."""
    halo = max(1, int(round(2 * scale)))

    def _rj(tex: str, ex_720: float, color: tuple[int, int, int]) -> Image.Image:
        return render_mathjax_rgba(tex, ex_px=ex_720 * scale, color=color, halo_px=halo)

    return {
        "inv_law": _rj(r"P^* = \left(-\frac{a}{c},\,-\frac{b}{c}\right)", 13.5, EXPLORER_GOLD),
        "l2_rails": _rj(r"X = \pm 2,\quad Y = \pm\frac{2}{\sqrt{3}}", 11.5, EXPLORER_TEAL),
        "theta_star": _rj(
            r"\theta^* = \arctan\!\left(\frac{1}{\sqrt{3}\,\varphi^3}\right)"
            r" \approx \pm 7.761^\circ",
            11.0,
            EXPLORER_GOLD,
        ),
        "l3_hubs": _rj(
            r"\left(\pm\frac{3}{2},\,\pm\sqrt{3}\,\varphi^{\pm 1}\right)",
            11.0,
            EXPLORER_CIRCLE,
        ),
        "all_rails": _rj(
            r"X = \pm 2,\;\; Y = \pm\frac{2}{\sqrt{3}},\;\; Y = \pm\frac{2}{\sqrt{15}}",
            10.5,
            EXPLORER_GOLD,
        ),
        "recip_r": _rj(
            r"R = \frac{\sqrt{3}}{4} \;\mapsto\; r^* = \frac{4}{\sqrt{3}} \approx 2.309",
            10.5,
            EXPLORER_TEAL,
        ),
        "star_tilt": _rj(r"\theta^* \approx \pm 7.761^\circ", 12.0, EXPLORER_GOLD),
    }


def _maybe_load_pc_pts_hx18(w: int, h: int, *, smoke_mode: bool) -> np.ndarray | None:
    """Load cached ``1.747B`` ``Just Points`` ``hx=18`` RGB uint8 image.

    Never runs the full ``1.747B`` sweep during ``--smoke-test``. In non-smoke mode,
    if the cache file is missing, invokes ``ensure_point_cloud_cache`` in a clean
    separate subprocess BEFORE ``mp.Pool`` fork so OpenMP threads never poison workers.
    """
    cache_path = _COMMON_DIR / f"cache_point_cloud_{w}x{h}.npz"
    if not (cache_path.is_file() and cache_path.stat().st_size > 10_000):
        if smoke_mode:
            return None
        print(f"Building {cache_path.name} in isolated subprocess before Pool fork...")
        code = (
            f"import sys; sys.path.insert(0, {str(_COMMON_DIR)!r}); "
            f"sys.path.insert(0, {str(_SRC_DIR)!r}); "
            "from fabric_render import ensure_point_cloud_cache; "
            f"ensure_point_cloud_cache(w={w}, h={h})"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
    if not cache_path.is_file():
        return None
    fc = get_fabric_context()
    with np.load(cache_path) as data:
        pc_cache = {k: np.asarray(data[k]) for k in data.files}
    pts_f = render_c99_elemental_hx18(fc, pc_cache, "points_only", w, h)
    return np.clip(pts_f, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Zero-Blur Analytical HDR Polar Dual Mandala Renderer
# ---------------------------------------------------------------------------


def _render_mandala_sharp(
    dx: np.ndarray,
    dy: np.ndarray,
    nsec: np.ndarray,
    *,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    mode: str = "radiolarian",
    star_mask: np.ndarray | None = None,
    dot_r_720: float = 1.45,
    point_mask: np.ndarray | None = None,
    point_gain: float = 1.0,
    star_gain: float = 1.0,
    p_nsec: tuple[float, float, float] = (3.5, 4.0, 4.5),
    unit_circle_alpha: int = 0,
    show_seed_a: bool = False,
    seed_pos: tuple[float, float] = (-0.5, 0.0),
) -> Image.Image:
    """Subpixel analytical HDR Polar Dual renderer with ZERO Gaussian blur post-pass.

    Uses crisp disc cores + compact inverse-square Lorentzian radiance kernels scaled
    by ``s = w / 1280.0`` so points gleam cleanly at both 720p and 2560x1440.
    """
    s_ref = w / 1280.0 if mode != "panel" else max(0.8, h / 720.0)
    if mode in ("star_split", "comet_panel"):
        s_ref = h / 720.0
    dot_r = max(1.05, dot_r_720 * s_ref)

    half_y = half_x * h / w
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    ok = (
        np.isfinite(dx)
        & np.isfinite(dy)
        & (dx >= xmin)
        & (dx <= xmax)
        & (dy >= ymin)
        & (dy <= ymax)
    )
    if point_mask is not None:
        ok &= point_mask

    rgb = np.zeros((h, w, 3), dtype=np.float32)
    star_rgb = np.zeros((h, w, 3), dtype=np.float32) if mode == "star_split" else None

    if np.any(ok):
        xv = dx[ok]
        yv = dy[ok]
        ns = nsec[ok].astype(np.float32)
        rr_world = np.hypot(xv, yv)
        fpx = ((xv - xmin) / (xmax - xmin)) * (w - 1)
        fpy = ((ymax - yv) / (ymax - ymin)) * (h - 1)
        ix = np.floor(fpx).astype(np.int32)
        iy = np.floor(fpy).astype(np.int32)
        frac_x = (fpx - ix).astype(np.float32)
        frac_y = (fpy - iy).astype(np.float32)

        wt_gold = np.log1p(np.maximum(0.0, ns) / 140.0).astype(np.float32)
        p92, p95, p98 = p_nsec
        g_norm = wt_gold / p98
        wt = ((0.42 + 0.58 * np.clip(g_norm, 0.0, 1.3)) * point_gain).astype(np.float32)

        colors = np.empty((len(xv), 3), dtype=np.float32)
        sm = star_mask[ok] if (mode == "star_split" and star_mask is not None) else None
        if mode == "star_split" and sm is not None:
            colors[:, 0] = 0.10
            colors[:, 1] = 0.42
            colors[:, 2] = 0.78
            wt = np.where(sm, 0.0, wt * 0.48).astype(np.float32)
        elif mode in ("comet", "comet_panel"):
            g_t = np.clip(wt_gold / p95, 0.0, 1.0)
            colors[:, 0] = 0.10 + 0.90 * (g_t**1.28)
            colors[:, 1] = 0.80 + 0.16 * g_t
            colors[:, 2] = 0.94 - 0.56 * (g_t**1.15)
            wt = np.where(ns > 2000, wt * 1.45, wt * 0.85).astype(np.float32)
        else:
            g_t = np.clip(wt_gold / p92, 0.0, 1.0)
            in_ring = np.exp(-((rr_world - 2.3094) ** 2) / 0.10).astype(np.float32)
            r_in = np.clip(1.0 - (rr_world / 1.45), 0.0, 1.0).astype(np.float32)
            gold_mix = np.clip(0.76 * (g_t**1.02) + 0.48 * r_in * (0.4 + 0.6 * g_t), 0.0, 1.0)
            b_r = 0.04 + 0.06 * in_ring
            b_g = 0.70 + 0.25 * in_ring
            b_b = 0.92 + 0.06 * in_ring
            colors[:, 0] = b_r * (1.0 - gold_mix) + 1.00 * gold_mix
            colors[:, 1] = b_g * (1.0 - gold_mix) + 0.80 * gold_mix
            colors[:, 2] = b_b * (1.0 - gold_mix) + 0.24 * gold_mix

        # Analytical zero-blur splat: crisp disc core + soft compact Lorentzian rim
        rad = max(2, int(math.ceil(dot_r * 1.45)))
        core_r = dot_r * 0.58
        edge_w = max(0.55, dot_r * 0.34)
        lor_s2 = max(0.45, (dot_r * 0.68) ** 2)
        max_r2 = (dot_r * 1.45) ** 2

        for dy_o in range(-rad, rad + 1):
            dd_y = float(dy_o) - frac_y
            py_o = np.clip(iy + dy_o, 0, h - 1)
            for dx_o in range(-rad, rad + 1):
                dd_x = float(dx_o) - frac_x
                r2 = dd_x * dd_x + dd_y * dd_y
                in_k = r2 <= max_r2
                if not np.any(in_k):
                    continue
                px_o = np.clip(ix[in_k] + dx_o, 0, w - 1)
                py_k = py_o[in_k]
                rr = np.sqrt(r2[in_k])
                disc = np.clip((core_r + edge_w - rr) / edge_w, 0.0, 1.0)
                aura = 0.26 / (1.0 + r2[in_k] / lor_s2)
                kw = (disc * 0.82 + aura).astype(np.float32)
                wk = wt[in_k] * kw
                for ci in range(3):
                    np.add.at(rgb[:, :, ci], (py_k, px_o), wk * colors[in_k, ci])

        # Blazing golden twisted-star ribs in star_split mode (crisp Lorentzian core, zero blur)
        if star_rgb is not None and sm is not None and np.any(sm) and star_gain > 0.01:
            s_ix, s_iy = ix[sm], iy[sm]
            s_fx, s_fy = frac_x[sm], frac_y[sm]
            sr_dot = max(2.2, 2.55 * s_ref)
            s_rad = max(3, int(math.ceil(sr_dot * 1.7)))
            s_core = sr_dot * 0.62
            s_edge = max(0.7, sr_dot * 0.35)
            s_lor = max(1.0, (sr_dot * 0.72) ** 2)
            for dy_o in range(-s_rad, s_rad + 1):
                dd_y = float(dy_o) - s_fy
                py_o = np.clip(s_iy + dy_o, 0, h - 1)
                for dx_o in range(-s_rad, s_rad + 1):
                    dd_x = float(dx_o) - s_fx
                    r2 = dd_x * dd_x + dd_y * dd_y
                    rr = np.sqrt(r2)
                    disc = np.clip((s_core + s_edge - rr) / s_edge, 0.0, 1.0)
                    aura = 0.38 / (1.0 + r2 / s_lor)
                    kw = ((disc * 0.90 + aura) * star_gain).astype(np.float32)
                    px_o = np.clip(s_ix + dx_o, 0, w - 1)
                    np.add.at(star_rgb[:, :, 0], (py_o, px_o), kw * 1.00)
                    np.add.at(star_rgb[:, :, 1], (py_o, px_o), kw * 0.81)
                    np.add.at(star_rgb[:, :, 2], (py_o, px_o), kw * 0.24)

    lum = np.max(rgb, axis=2)
    nz = lum[lum > 0.03]
    p92_l = float(np.percentile(nz, 92.0)) if nz.size > 0 else 1.0
    sc_base = 1.25 if mode == "star_split" else 1.75
    norm_lum = np.clip(lum * (sc_base / max(p92_l, 1e-6)), 0.0, 14.0)
    disp_lum = np.clip((norm_lum / (1.0 + norm_lum * 0.40)) ** 0.56, 0.0, 1.0)
    hue = rgb / np.maximum(lum[:, :, None], 1e-6)
    bg = np.array(BG_RGB, dtype=np.float32)[None, None, :]
    out_f = bg + hue * disp_lum[:, :, None] * 255.0

    if star_rgb is not None:
        s_lum = np.max(star_rgb, axis=2)
        s_disp = np.clip((s_lum * 1.15) ** 0.60, 0.0, 1.0)
        s_hue = star_rgb / np.maximum(s_lum[:, :, None], 1e-6)
        s_core = np.clip(s_hue * s_disp[:, :, None] * 255.0, 0.0, 255.0)
        out_f = bg + (out_f - bg) * 0.66 + s_core * 1.08

    im = Image.fromarray(np.clip(out_f, 0, 255).astype(np.uint8), mode="RGB")

    if unit_circle_alpha > 0 or show_seed_a:
        ec = ExplorerCanvas(w, h, ss=2, transparent=True)
        if unit_circle_alpha > 0:
            ec.draw_circle_static(
                (0.0, 0.0),
                1.0,
                cx,
                cy,
                half_x,
                EXPLORER_CIRCLE,
                alpha=unit_circle_alpha,
                width_px=1.7,
            )
        if show_seed_a:
            sx_a, sy_a = seed_pos
            ec.draw_highlight_point(
                sx_a, sy_a, cx, cy, half_x, color=EXPLORER_SEED, alpha=220, outer_radius_px=6.5
            )
            ec.draw_point(sx_a, sy_a, cx, cy, half_x, radius_px=3.0, ring_px=1.3, is_seed=True)
        im = composite_explorer_over_rgb(im, ec.finish())
    return im


def _accum_lines_thick_qhd(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    w: int,
    h: int,
) -> np.ndarray:
    """Native C99 line accumulation at target ``(w, h)`` with clean QHD brightness parity."""
    buf = np.zeros((h, w), dtype=np.float32)
    if len(a) == 0:
        return buf
    accum_lines(buf, a, b, c, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    if w > 1600:
        # 1-pixel integer dilation max keeps thin 1-px C99 lines crisp at 2560x1440 (zero blur)
        pad = np.pad(buf, 1, mode="constant")
        buf = np.maximum(
            buf,
            0.55
            * np.maximum(
                np.maximum(pad[:-2, 1:-1], pad[2:, 1:-1]),
                np.maximum(pad[1:-1, :-2], pad[1:-1, 2:]),
            ),
        )
    return buf


# ---------------------------------------------------------------------------
# Worker State
# ---------------------------------------------------------------------------

_W: dict[str, object] = {}


def _init_worker(
    w: int,
    h: int,
    bundle: dict[str, object],
    mj_cache: dict[str, Image.Image],
    pc_pts_hx18: np.ndarray | None,
) -> None:
    if _W:
        return
    _W.update(
        {
            "w": w,
            "h": h,
            "s": w / 1280.0,
            "b": bundle,
            "mj": mj_cache,
            "pc_pts_hx18": pc_pts_hx18,
        }
    )


# ---------------------------------------------------------------------------
# Per-Act Frame Renderers (5 Acts · 12 Cues · Continuous Motion)
# ---------------------------------------------------------------------------


def _act1_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 1: Zero-Text Radiolarian Hook (KF01) & L2 Orientation (KF02–03)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    b: dict[str, object] = _W["b"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    dual: dict[str, np.ndarray] = b["dual"]  # type: ignore[assignment]

    c_k1 = _find_cue(act, "HOOK_MANDALA")
    c_k2 = _find_cue(act, "L2_HEX_ANGLES")
    c_k3 = _find_cue(act, "L2_POLAR_DUAL")

    # KF 01: 100% ZERO-TEXT full-bleed 17,474-pt Polar Dual Radiolarian Mandala
    #        (+ optional side-thread primal 1.747B Just Points crossfade when cached)
    if t < c_k2[0]:
        u = _cue_u(t, c_k1)
        eu = smoothstep(u)
        ok = dual["ok"]
        rr_ok: np.ndarray = b["rr_ok"]  # type: ignore[assignment]
        hx = _log_lerp(3.45, 2.86, eu)
        r_reveal = _lerp(0.65, 6.0, smoothstep(u / 0.34))
        pm = rr_ok <= r_reveal
        im = _render_mandala_sharp(
            dual["ux"][ok],
            dual["uy"][ok],
            dual["nsec"][ok],
            cx=0.0,
            cy=0.0,
            half_x=hx,
            w=w,
            h=h,
            mode="radiolarian",
            dot_r_720=1.50,
            point_mask=pm if r_reveal < 5.5 else None,
            point_gain=0.92 + 0.14 * math.sin(u * math.pi),
            p_nsec=b["p_nsec"],  # type: ignore[arg-type]
            unit_circle_alpha=0,
        )
        pc_pts: np.ndarray | None = _W.get("pc_pts_hx18")  # type: ignore[assignment]
        if pc_pts is not None and u < 0.34:
            # Smooth primal-to-dual crossfade/wipe between 1.747B Just Points and Polar Dual
            wipe_w = 1.0 - smoothstep((u - 0.08) / 0.24)
            d_arr = np.asarray(im, dtype=np.float32)
            p_arr = pc_pts.astype(np.float32)
            mix = p_arr * wipe_w + d_arr * (1.0 - wipe_w * 0.86)
            im = Image.fromarray(np.clip(mix, 0.0, 255.0).astype(np.uint8), mode="RGB")
        return im.tobytes()

    # KF 02: L2 Hex Angles — real build_level(2) (203 pts, 10 lines, 16 circles)
    if t < c_k3[0]:
        u = _cue_u(t, c_k2)
        eu = smoothstep(u)
        cx = _lerp(-1.72, -1.58, eu)
        cy = _lerp(-0.32, -0.38, eu)
        hx = _log_lerp(5.88, 5.25, eu)

        pts_xy: dict[str, tuple[float, float]] = b["pts_xy"]  # type: ignore[assignment]
        l2_lines: list[dict[str, object]] = b["l2_lines"]  # type: ignore[assignment]
        l2_circs: list[dict[str, object]] = b["l2_circs"]  # type: ignore[assignment]

        cv = ExplorerCanvas(w, h, ss=2)

        # Circles sweep CCW progressively
        n_c = len(l2_circs)
        for idx, ci in enumerate(l2_circs):
            cu = smoothstep((u - 0.04 - 0.24 * (idx / max(1, n_c))) / 0.20)
            if cu <= 0.005:
                continue
            cc_pt = ci["center"]  # type: ignore[assignment]
            rr = float(ci["r"])
            ref = (cc_pt[0] + rr, cc_pt[1])
            cv.draw_ccw_circle(
                cc_pt,
                ref,
                cu,
                cx,
                cy,
                hx,
                color=GRAY_CIRC,
                alpha=150,
                width_px=1.25,
                tip_glow=False,
            )

        # All 10 L2 lines draw bidirectionally onto the 6 hex angles
        n_l = len(l2_lines)
        for idx, li in enumerate(l2_lines):
            lu = smoothstep((u - 0.14 - 0.28 * (idx / max(1, n_l))) / 0.18)
            if lu <= 0.005:
                continue
            cv.draw_ray_line(
                li["p1"],  # type: ignore[arg-type]
                li["p2"],  # type: ignore[arg-type]
                lu,
                cx,
                cy,
                hx,
                color=EXPLORER_LINE,
                alpha=225,
                width_px=1.9,
                tip_glow=(lu < 0.99),
            )

        # Gold collars on future twin launch apexes V, W
        vw_a = smoothstep((u - 0.42) / 0.22)
        if vw_a > 0.02:
            for hid in ("V", "W"):
                px, py = pts_xy[hid]
                cv.draw_highlight_point(
                    px,
                    py,
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_GOLD,
                    alpha=int(225 * vw_a),
                    outer_radius_px=8.8,
                )

        # 203 refined points pop in
        pt_in = smoothstep((u - 0.20) / 0.28)
        if pt_in > 0.02:
            pa = int(round(245 * pt_in))
            for pid, (px, py) in pts_xy.items():
                if pid in ("A", "B"):
                    continue
                cv.draw_point(px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720, alpha=pa)
        for sid in ("A", "B"):
            px, py = pts_xy[sid]
            cv.draw_point(
                px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
            )

        lbl_a = int(round(255 * smoothstep((u - 0.30) / 0.20)))
        if lbl_a > 4:
            lbl_spec = {
                "A": (-22, 22, EXPLORER_SEED),
                "B": (22, 22, EXPLORER_SEED),
                "C": (-24, -22, EXPLORER_WHITE),
                "D": (24, -22, EXPLORER_WHITE),
                "E": (24, 18, EXPLORER_WHITE),
                "F": (24, -18, EXPLORER_WHITE),
                "V": (26, -14, EXPLORER_GOLD),
                "W": (26, 4, EXPLORER_GOLD),
            }
            for pid, (ox, oy, col) in lbl_spec.items():
                if pid in pts_xy:
                    px, py = pts_xy[pid]
                    cv.draw_label(
                        px,
                        py,
                        pid,
                        cx,
                        cy,
                        hx,
                        offset_px=(ox, oy),
                        size_px=21,
                        color=col,
                        alpha=lbl_a,
                    )

        im = cv.finish()
        hud_a = smoothstep(u / 0.14)
        draw_tv_overlay(
            im,
            title="Six Hex Angles Only",
            kicker="LEVEL 2  ·  ORIENTATION",
            title_alpha=hud_a,
        )
        draw_left_tally(
            im,
            points=203,
            lines=10,
            circles=16,
            alpha=hud_a,
            extras=[
                ("TWISTED STAR LINES", "0", CORAL),
                ("HARMONIC QUADRUPLES", "84", EXPLORER_TEAL),
                ("FUTURE STAR ANCHORS", "51", EXPLORER_GOLD),
            ],
        )
        return im.tobytes()

    # KF 03: L2 Polar Dual — live morph of 10 L2 lines into 8 lone dots + 2 axes -> inf
    u = _cue_u(t, c_k3)
    eu = smoothstep(u)
    morph = smoothstep((u - 0.18) / 0.44)
    cx = _lerp(-1.46, -1.36, eu)
    cy = _lerp(-0.22, -0.26, eu)
    hx = _log_lerp(4.60, 4.18, eu)

    l2_lines = b["l2_lines"]  # type: ignore[assignment]
    cv = ExplorerCanvas(w, h, ss=2)

    # Guide rails X = ±2 and Y = ±2/sqrt(3) fade in as dots arrive
    rail_a = int(round(148 * smoothstep((u - 0.42) / 0.25)))
    if rail_a > 4:
        y_ef = 2.0 / SQRT3
        for gx in (-2.0, 2.0):
            cv.draw_segment(
                (gx, -2.5), (gx, 2.5), cx, cy, hx, color=GRAY_LINE, alpha=rail_a, width_px=1.2
            )
        for gy in (-y_ef, y_ef):
            cv.draw_segment(
                (-3.1, gy), (3.1, gy), cx, cy, hx, color=GRAY_LINE, alpha=rail_a, width_px=1.2
            )

    # Primal origin axes [ A B ] and [ E F ] glide/fade toward infinity
    ax_alpha = int(round(185 - 70 * morph))
    cv.draw_ray_line(
        (-0.5, 0.0),
        (0.5, 0.0),
        1.0,
        cx,
        cy,
        hx,
        color=EXPLORER_LINE,
        alpha=ax_alpha,
        width_px=1.6,
        tip_glow=(0.1 < morph < 0.85),
    )
    cv.draw_ray_line(
        (0.0, -0.866),
        (0.0, 0.866),
        1.0,
        cx,
        cy,
        hx,
        color=EXPLORER_LINE,
        alpha=ax_alpha,
        width_px=1.6,
        tip_glow=(0.1 < morph < 0.85),
    )

    # Magenta unit circle draws CCW cleanly
    uc_u = smoothstep(u / 0.22)
    cv.draw_ccw_circle(
        (0.0, 0.0),
        (1.0, 0.0),
        uc_u,
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=235,
        width_px=2.2,
        tip_glow=(uc_u < 0.99),
    )
    cv.draw_highlight_point(
        0.0, 0.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=230, outer_radius_px=6.6
    )
    cv.draw_point(0.0, 0.0, cx, cy, hx, radius_px=2.8, ring_px=1.3, fill_color=EXPLORER_WHITE)

    # Live morph: each of the 8 non-origin lines contracts along its foot normal to dual dot P*
    lbl_offsets = {
        "[ A E ]": (-42, 22),
        "[ A F ]": (-42, -22),
        "[ B E ]": (42, 22),
        "[ B F ]": (42, -22),
        "[ C E ]": (0, 26),
        "[ C F ]": (0, -26),
        "[ D E ]": (0, 26),
        "[ D F ]": (0, -26),
    }
    lbl_a = int(round(255 * smoothstep((u - 0.56) / 0.22)))
    for li in l2_lines:
        dual = li["dual"]
        if dual is None:
            continue
        an, bn, cn = float(li["a"]), float(li["b"]), float(li["c"])
        fx_v, fy_v = -an * cn, -bn * cn
        dx, dy = dual  # type: ignore[misc]
        mx = _lerp(fx_v, dx, morph)
        my = _lerp(fy_v, dy, morph)

        # Shrinking primal tangent segment fading out as it turns into a point
        if morph < 0.96:
            seg_half = 4.2 * (1.0 - morph) ** 1.35
            tx, ty = -bn * seg_half, an * seg_half
            cv.draw_segment(
                (mx - tx, my - ty),
                (mx + tx, my + ty),
                cx,
                cy,
                hx,
                color=EXPLORER_LINE,
                alpha=int(round(215 * (1.0 - morph * 0.85))),
                width_px=1.7,
            )
        # Inversion projection ray
        if 0.02 < morph < 0.99:
            cv.draw_segment(
                (fx_v, fy_v),
                (mx, my),
                cx,
                cy,
                hx,
                color=EXPLORER_GOLD,
                alpha=int(round(125 * math.sin(morph * math.pi))),
                width_px=1.1,
            )
        dot_a = int(round(255 * smoothstep((morph - 0.12) / 0.60)))
        if dot_a > 4:
            cv.draw_highlight_point(
                mx,
                my,
                cx,
                cy,
                hx,
                color=EXPLORER_GOLD,
                alpha=int(dot_a * 0.78),
                outer_radius_px=8.0,
            )
            cv.draw_point(
                mx,
                my,
                cx,
                cy,
                hx,
                radius_px=3.6,
                ring_px=1.6,
                fill_color=EXPLORER_WHITE,
                alpha=dot_a,
            )
        if lbl_a > 4:
            lid = str(li["id"])
            ox, oy = lbl_offsets.get(lid, (0, -22))
            cv.draw_label(
                dx,
                dy,
                lid,
                cx,
                cy,
                hx,
                offset_px=(ox, oy),
                size_px=16,
                color=EXPLORER_WHITE,
                alpha=lbl_a,
            )

    inf_a = int(round(255 * smoothstep((u - 0.25) / 0.25)))
    if inf_a > 4:
        cv.draw_label(
            2.32,
            0.0,
            "[ A B ] → ∞",
            cx,
            cy,
            hx,
            offset_px=(0, -20),
            size_px=15,
            color=EXPLORER_LINE,
            alpha=inf_a,
        )
        cv.draw_label(
            0.0,
            1.48,
            "[ E F ] → ∞",
            cx,
            cy,
            hx,
            offset_px=(68, 0),
            size_px=15,
            color=EXPLORER_LINE,
            alpha=inf_a,
        )

    im = cv.finish()
    hud_a = smoothstep(u / 0.14)
    draw_tv_overlay(
        im, title="Eight Lone Dual Dots", kicker="LEVEL 2  ·  POLAR DUAL", title_alpha=hud_a
    )
    _draw_compact_left_stack_scaled(
        im,
        [
            ("FINITE DUAL DOTS", "8", EXPLORER_GOLD),
            ("ORIGIN AXES → ∞", "2", EXPLORER_LINE),
        ],
        y_top_720=132,
        row_step_720=62,
        val_size_720=36,
        math_block=("INVERSION LAW", mj["inv_law"]),
        extra_math=mj["l2_rails"],
        scrim_alpha=248.0,
        row_alphas=[smoothstep((u - 0.26) / 0.20), smoothstep((u - 0.14) / 0.18)],
        math_alpha=smoothstep((u - 0.34) / 0.20),
        fade=hud_a,
    )
    return im.tobytes()


def _act2_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 2: 150-line 12-Fold Twisted Golden Star (KF04) & 51 Launch Anchors (KF05)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    b: dict[str, object] = _W["b"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    lsigs: np.ndarray = b["lsigs"]  # type: ignore[assignment]
    a, bb, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]

    c_k4 = _find_cue(act, "TWISTED_STAR")
    c_k5 = _find_cue(act, "STAR_ANCHORS")

    # KF 04: 150-line chiral starfield (+75 gold / -75 cyan) with crisp vector lines
    if t < c_k5[0]:
        u = _cue_u(t, c_k4)
        eu = smoothstep(u)
        is_plus: np.ndarray = b["is_plus"]  # type: ignore[assignment]
        is_minus: np.ndarray = b["is_minus"]  # type: ignore[assignment]

        cx = _lerp(-1.32, -1.18, eu)
        cy = 0.0
        hx = _log_lerp(4.12, 3.56, eu)
        hy = hx * h / w
        xmin, xmax = cx - hx, cx + hx
        ymin, ymax = cy - hy, cy + hy

        # Subtle zero-blur C99 HDR weave base
        p_m = smoothstep((u - 0.06) / 0.30)
        p_p = smoothstep((u - 0.18) / 0.30)
        b_p = _accum_lines_thick_qhd(
            a[is_plus],
            bb[is_plus],
            c[is_plus],
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            w=w,
            h=h,
        )
        b_m = _accum_lines_thick_qhd(
            a[is_minus],
            bb[is_minus],
            c[is_minus],
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            w=w,
            h=h,
        )
        vp = (np.clip(b_p * 0.85, 0.0, 2.0) ** 0.72) * p_p
        vm = (np.clip(b_m * 0.85, 0.0, 2.0) ** 0.72) * p_m
        rgb = np.empty((h, w, 3), dtype=np.float32)
        rgb[:, :, 0] = BG_RGB[0] + vp * 246.0 + vm * 46.0
        rgb[:, :, 1] = BG_RGB[1] + vp * 194.0 + vm * 204.0
        rgb[:, :, 2] = BG_RGB[2] + vp * 66.0 + vm * 244.0
        base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

        # Crisp 2x supersampled vector overlay for chiral lines + outer bound r = 2.477099
        cv = ExplorerCanvas(w, h, ss=2, transparent=True)
        # Quiet 6-fold hex reference rays pulsing softly
        hex_a = int(round(62 * smoothstep(u / 0.16) * (1.0 - 0.45 * eu)))
        if hex_a > 4:
            for deg_h in (0.0, 30.0, 60.0, 90.0, 120.0, 150.0):
                rad = math.radians(deg_h)
                cv.draw_segment(
                    (-4.0 * math.cos(rad), -4.0 * math.sin(rad)),
                    (4.0 * math.cos(rad), 4.0 * math.sin(rad)),
                    cx,
                    cy,
                    hx,
                    color=GRAY_LINE,
                    alpha=hex_a,
                    width_px=1.0,
                )

        if p_m > 0.01:
            al_m = int(round(125 * p_m))
            idx_m = np.nonzero(is_minus)[0]
            for k, li in enumerate(idx_m):
                lu = smoothstep(p_m * 1.4 - 0.4 * (k / max(1, len(idx_m))))
                if lu > 0.02:
                    p0 = (-float(a[li] * c[li]), -float(bb[li] * c[li]))
                    p1 = (p0[0] - float(bb[li]), p0[1] + float(a[li]))
                    cv.draw_ray_line(
                        p0,
                        p1,
                        lu,
                        cx,
                        cy,
                        hx,
                        color=EXPLORER_LINE,
                        alpha=al_m,
                        width_px=1.0,
                        tip_glow=False,
                    )
        if p_p > 0.01:
            al_p = int(round(135 * p_p))
            idx_p = np.nonzero(is_plus)[0]
            for k, li in enumerate(idx_p):
                lu = smoothstep(p_p * 1.4 - 0.4 * (k / max(1, len(idx_p))))
                if lu > 0.02:
                    p0 = (-float(a[li] * c[li]), -float(bb[li] * c[li]))
                    p1 = (p0[0] - float(bb[li]), p0[1] + float(a[li]))
                    cv.draw_ray_line(
                        p0,
                        p1,
                        lu,
                        cx,
                        cy,
                        hx,
                        color=EXPLORER_GOLD,
                        alpha=al_p,
                        width_px=1.0,
                        tip_glow=False,
                    )

        cv.draw_circle_static(
            (0.0, 0.0), 2.477099, cx, cy, hx, color=GRAY_LINE, alpha=185, width_px=1.35
        )
        # Subtle protractor wedge showing ±7.761° off horizontal
        wedge_a = smoothstep((u - 0.25) / 0.25)
        if wedge_a > 0.02:
            rad_t = math.radians(THETA_STAR_DEG)
            for sgn, col in ((1.0, EXPLORER_GOLD), (-1.0, EXPLORER_LINE)):
                cv.draw_segment(
                    (0.0, 0.0),
                    (2.477 * math.cos(sgn * rad_t), 2.477 * math.sin(sgn * rad_t)),
                    cx,
                    cy,
                    hx,
                    color=col,
                    alpha=int(215 * wedge_a),
                    width_px=1.9,
                )
        cv.draw_point(0.0, 0.0, cx, cy, hx, radius_px=2.6, ring_px=1.1, fill_color=EXPLORER_WHITE)

        im = composite_explorer_over_rgb(base, cv.finish())
        hud_a = smoothstep(u / 0.14)
        _draw_top_left_scrim_scaled(im, w_sc_720=620, h_sc_720=132, alpha=232.0, fade=hud_a)
        draw_tv_overlay(
            im,
            title="Twisted Golden Star",
            kicker="LEVEL 3  ·  CHIRAL STARFIELD",
            title_alpha=hud_a,
        )
        _draw_compact_left_stack_scaled(
            im,
            [
                ("STAR LINES (+75 / −75)", "150", EXPLORER_GOLD),
                ("SHARE OF L3 LINES", "0.85%", EXPLORER_LINE),
                ("GOLDEN SECTIONS", "7,405,244", EXPLORER_GOLD),
                ("CONCENTRATION", "15.9% · 18.7×", EXPLORER_TEAL),
            ],
            y_top_720=126,
            row_step_720=58,
            val_size_720=30,
            math_block=("EXACT TILT ANGLE", mj["theta_star"]),
            scrim_alpha=248.0,
            row_alphas=[
                smoothstep((u - 0.08) / 0.18),
                smoothstep((u - 0.42) / 0.18),
                smoothstep((u - 0.30) / 0.18),
                smoothstep((u - 0.50) / 0.18),
            ],
            math_alpha=smoothstep((u - 0.18) / 0.22),
            fade=hud_a,
        )
        return im.tobytes()

    # KF 05: 51 real L2 anchor points launching the Twisted Star
    u = _cue_u(t, c_k5)
    eu = smoothstep(u)
    cx = _lerp(-1.72, -1.56, eu)
    cy = _lerp(-0.32, -0.38, eu)
    hx = _log_lerp(5.82, 5.18, eu)

    pts_xy: dict[str, tuple[float, float]] = b["pts_xy"]  # type: ignore[assignment]
    l2_lines: list[dict[str, object]] = b["l2_lines"]  # type: ignore[assignment]
    l2_circs: list[dict[str, object]] = b["l2_circs"]  # type: ignore[assignment]
    is_star: np.ndarray = b["is_star"]  # type: ignore[assignment]
    star_counts: dict[str, int] = b["star_counts"]  # type: ignore[assignment]
    sa, sb, sc = a[is_star], bb[is_star], c[is_star]

    cv = ExplorerCanvas(w, h, ss=2)
    for ci in l2_circs:
        cv.draw_circle_static(
            ci["center"], float(ci["r"]), cx, cy, hx, color=GRAY_CIRC, alpha=92, width_px=1.0
        )  # type: ignore[arg-type]
    for li in l2_lines:
        cv.draw_ray_line(
            li["p1"],
            li["p2"],
            1.0,
            cx,
            cy,
            hx,
            color=GRAY_LINE,
            alpha=108,
            width_px=1.0,
            tip_glow=False,
        )  # type: ignore[arg-type]

    # Animate rays launching sequentially from V, W -> deca-hubs -> C, D -> rest
    ray_p = smoothstep(u / 0.42)
    ray_a = int(round(58 * smoothstep(u / 0.25)))
    if ray_a > 2:
        n_s = len(sa)
        for k, (ai, bi, ci) in enumerate(zip(sa, sb, sc, strict=True)):
            lu = smoothstep(ray_p * 1.5 - 0.5 * (k / max(1, n_s)))
            if lu <= 0.01:
                continue
            p0 = (-float(ai * ci), -float(bi * ci))
            p1 = (p0[0] - float(bi), p0[1] + float(ai))
            cv.draw_ray_line(
                p0,
                p1,
                lu,
                cx,
                cy,
                hx,
                color=EXPLORER_GOLD,
                alpha=ray_a,
                width_px=0.95,
                tip_glow=False,
            )

    for pid, (px, py) in pts_xy.items():
        if pid in star_counts or pid in ("A", "B"):
            continue
        cv.draw_point(px, py, cx, cy, hx, radius_px=1.7, ring_px=0.8, alpha=125)

    t_12 = smoothstep((u - 0.14) / 0.18)
    t_10 = smoothstep((u - 0.34) / 0.18)
    t_8 = smoothstep((u - 0.52) / 0.18)
    t_rest = smoothstep((u - 0.06) / 0.20)

    for pid, cnt in star_counts.items():
        px, py = pts_xy[pid]
        if cnt == 12 and t_12 > 0.02:
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_GOLD, alpha=int(240 * t_12), outer_radius_px=10.2
            )
        elif cnt == 10 and t_10 > 0.02:
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_LINE, alpha=int(220 * t_10), outer_radius_px=7.5
            )
        elif cnt == 8 and t_8 > 0.02:
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_TEAL, alpha=int(195 * t_8), outer_radius_px=6.0
            )
        pa = int(
            round(255 * (t_12 if cnt == 12 else t_10 if cnt == 10 else t_8 if cnt == 8 else t_rest))
        )
        if pa > 4:
            r_pt = 3.5 if cnt == 12 else (2.9 if cnt == 10 else PT_R_720)
            cv.draw_point(px, py, cx, cy, hx, radius_px=r_pt, ring_px=PT_RING_720, alpha=pa)

    for sid in ("A", "B"):
        px, py = pts_xy[sid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)

    labels = [
        ("V", (24, -14), EXPLORER_GOLD, t_12),
        ("W", (24, 4), EXPLORER_GOLD, t_12),
        ("C", (-24, -18), EXPLORER_TEAL, t_8),
        ("D", (24, -18), EXPLORER_TEAL, t_8),
        ("A6", (-26, -16), EXPLORER_LINE, t_10),
        ("L4", (26, -16), EXPLORER_LINE, t_10),
        ("E7", (-26, 16), EXPLORER_LINE, t_10),
        ("F8", (26, 16), EXPLORER_LINE, t_10),
        ("F7", (-26, -14), EXPLORER_LINE, t_10),
        ("K4", (26, -14), EXPLORER_LINE, t_10),
        ("G8", (-26, 14), EXPLORER_LINE, t_10),
        ("Z5", (26, 14), EXPLORER_LINE, t_10),
    ]
    for pid, off, col, la in labels:
        if pid in pts_xy and la > 0.04:
            px, py = pts_xy[pid]
            cv.draw_label(
                px, py, pid, cx, cy, hx, offset_px=off, size_px=18, color=col, alpha=int(255 * la)
            )

    im = cv.finish()
    hud_a = smoothstep(u / 0.14)
    _draw_top_left_scrim_scaled(im, w_sc_720=620, h_sc_720=132, alpha=232.0, fade=hud_a)
    draw_tv_overlay(
        im,
        title="Fifty-One Launch Anchors",
        kicker="LEVEL 2 → LEVEL 3  ·  TWISTED STAR",
        title_alpha=hud_a,
    )
    _draw_compact_left_stack_scaled(
        im,
        [
            ("L2 STAR ANCHORS", str(len(star_counts)), EXPLORER_WHITE),
            ("V, W", "12 rays ea.", EXPLORER_GOLD),
            ("12 DECA-HUBS", "10 rays ea.", EXPLORER_LINE),
            ("C, D", "8 rays ea.", EXPLORER_TEAL),
        ],
        y_top_720=132,
        row_step_720=62,
        val_size_720=30,
        divider_after=0,
        scrim_alpha=244.0,
        row_alphas=[hud_a, t_12, t_10, t_8],
        fade=hud_a,
    )
    return im.tobytes()


def _act3_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 3: 5 D6 Spread Stars (KF06) & 10-hub Super-Pencil Ring (KF07)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    b: dict[str, object] = _W["b"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    lsigs: np.ndarray = b["lsigs"]  # type: ignore[assignment]
    a, bb, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]

    c_k6 = _find_cue(act, "SPREAD_STARS")
    c_k7 = _find_cue(act, "SUPER_PENCIL_RING")

    # KF 06: 5 D6 Spread Stars (850 lines = 4.84%, 21,997,480 = 47.27%)
    if t < c_k7[0]:
        u = _cue_u(t, c_k6)
        eu = smoothstep(u)
        masks: dict[str, np.ndarray] = b["spread_masks"]  # type: ignore[assignment]

        cx = _lerp(-1.52, -1.38, eu)
        cy = 0.0
        hx = _log_lerp(4.08, 3.55, eu)
        hy = hx * h / w
        xmin, xmax = cx - hx, cx + hx
        ymin, ymax = cy - hy, cy + hy

        palette = [
            ("hex", EXPLORER_LINE, 0.68, 0.02),
            ("star", EXPLORER_GOLD, 1.24, 0.14),
            ("split12", EXPLORER_CIRCLE, 0.88, 0.28),
            ("dodec", EXPLORER_TEAL, 0.74, 0.42),
            ("rat28", VIOLET, 0.64, 0.56),
        ]
        acc_r = np.zeros((h, w), dtype=np.float32)
        acc_g = np.zeros((h, w), dtype=np.float32)
        acc_b = np.zeros((h, w), dtype=np.float32)
        max_val = np.zeros((h, w), dtype=np.float32)
        fam_alphas: list[float] = []

        for key, col, gain, t0 in palette:
            fa = smoothstep((u - t0) / 0.16)
            fam_alphas.append(fa)
            if fa <= 0.01:
                continue
            m = masks[key]
            buf = _accum_lines_thick_qhd(
                a[m], bb[m], c[m], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, w=w, h=h
            )
            v = (np.clip(buf * gain * 0.66, 0.0, 1.55) ** 0.78) * fa
            is_dom = v > max_val
            max_val = np.maximum(max_val, v)
            cr, cg, cb = col[0] / 255.0, col[1] / 255.0, col[2] / 255.0
            acc_r = np.where(is_dom, v * cr, acc_r * 0.90 + v * cr * 0.26)
            acc_g = np.where(is_dom, v * cg, acc_g * 0.90 + v * cg * 0.26)
            acc_b = np.where(is_dom, v * cb, acc_b * 0.90 + v * cb * 0.26)

        rgb = np.empty((h, w, 3), dtype=np.float32)
        rgb[:, :, 0] = BG_RGB[0] + np.clip(acc_r, 0.0, 1.0) * 248.0
        rgb[:, :, 1] = BG_RGB[1] + np.clip(acc_g, 0.0, 1.0) * 248.0
        rgb[:, :, 2] = BG_RGB[2] + np.clip(acc_b, 0.0, 1.0) * 248.0
        im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

        # Subtle center marker
        cv = ExplorerCanvas(w, h, ss=2, transparent=True)
        cv.draw_point(0.0, 0.0, cx, cy, hx, radius_px=2.5, ring_px=1.0, fill_color=EXPLORER_WHITE)
        im = composite_explorer_over_rgb(im, cv.finish())

        hud_a = smoothstep(u / 0.14)
        _draw_top_left_scrim_scaled(im, w_sc_720=620, h_sc_720=132, alpha=232.0, fade=hud_a)
        draw_tv_overlay(
            im, title="Five Spread Stars", kicker="LEVEL 3  ·  DIHEDRAL SYMMETRY", title_alpha=hud_a
        )
        _draw_compact_left_stack_scaled(
            im,
            [
                ("HEX LATTICE · 278", "20.48%", EXPLORER_LINE),
                ("TWISTED STAR · 150", "15.91%", EXPLORER_GOLD),
                ("SPLIT-12 · 94", "4.82%", EXPLORER_CIRCLE),
                ("DODECAGONAL · 156", "4.14%", EXPLORER_TEAL),
                ("RATIONAL-28 · 172", "1.92%", VIOLET),
                ("850 LINES (4.84%)", "47.27%", EXPLORER_WHITE),
            ],
            y_top_720=124,
            row_step_720=58,
            val_size_720=28,
            divider_after=4,
            scrim_alpha=246.0,
            row_alphas=[*fam_alphas, smoothstep((u - 0.66) / 0.18)],
            fade=hud_a,
        )
        return im.tobytes()

    # KF 07: 10-hub Super-Pencil Ring + 8 emergent L3 hubs
    u = _cue_u(t, c_k7)
    eu = smoothstep(u)
    pts_xy: dict[str, tuple[float, float]] = b["pts_xy"]  # type: ignore[assignment]
    m_vw: np.ndarray = b["m_vw"]  # type: ignore[assignment]
    m_hex: np.ndarray = b["m_hex"]  # type: ignore[assignment]
    m_luc: np.ndarray = b["m_luc"]  # type: ignore[assignment]

    cx = _lerp(-1.72, -1.56, eu)
    cy = _lerp(-0.32, -0.38, eu)
    hx = _log_lerp(5.80, 5.15, eu)
    hy = hx * h / w
    xmin, xmax = cx - hx, cx + hx
    ymin, ymax = cy - hy, cy + hy

    a_vw = smoothstep((u - 0.04) / 0.22)
    a_hex = smoothstep((u - 0.22) / 0.22)
    a_luc = smoothstep((u - 0.36) / 0.22)
    a_l3 = smoothstep((u - 0.50) / 0.22)

    def _norm(arr: np.ndarray) -> np.ndarray:
        nz = arr[arr > 0]
        hi = max(1.0, float(np.percentile(nz, 99.0))) if nz.size > 0 else 1.0
        return np.clip(np.log1p(arr * (4.2 / hi)) / math.log1p(6.0), 0.0, 1.0) ** 1.25

    vg = (
        _norm(
            _accum_lines_thick_qhd(
                a[m_vw], bb[m_vw], c[m_vw], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, w=w, h=h
            )
        )
        * a_vw
    )
    vc = (
        _norm(
            _accum_lines_thick_qhd(
                a[m_hex], bb[m_hex], c[m_hex], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, w=w, h=h
            )
        )
        * a_hex
    )
    vt = (
        _norm(
            _accum_lines_thick_qhd(
                a[m_luc], bb[m_luc], c[m_luc], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, w=w, h=h
            )
        )
        * a_luc
    )
    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + vg * 224.0 + vc * 42.0 + vt * 16.0
    rgb[:, :, 1] = BG_RGB[1] + vg * 178.0 + vc * 176.0 + vt * 204.0
    rgb[:, :, 2] = BG_RGB[2] + vg * 62.0 + vc * 235.0 + vt * 184.0
    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    cv = ExplorerCanvas(w, h, ss=2, transparent=True)
    # 8 emergent L3 hubs as crisp magenta diamonds
    if a_l3 > 0.02:
        for sx in (-1.5, 1.5):
            for sy in (-1.0, 1.0):
                for pw in (PHI, 1.0 / PHI):
                    hx_p, hy_p = sx, sy * SQRT3 * pw
                    d_r = 0.088 * (0.65 + 0.35 * a_l3)
                    cv.draw_polygon(
                        [
                            (hx_p, hy_p + d_r),
                            (hx_p + d_r, hy_p),
                            (hx_p, hy_p - d_r),
                            (hx_p - d_r, hy_p),
                        ],
                        cx,
                        cy,
                        hx,
                        outline=EXPLORER_CIRCLE,
                        outline_alpha=int(248 * a_l3),
                        width_px=1.8,
                        fill_rgba=(*EXPLORER_CIRCLE, int(115 * a_l3)),
                    )

    hub_groups = [
        (("V", "W"), EXPLORER_GOLD, 9.8, 3.6, a_vw),
        (("A6", "E7", "F8", "L4"), EXPLORER_LINE, 8.2, 3.2, a_hex),
        (("F7", "G8", "K4", "Z5"), EXPLORER_TEAL, 8.2, 3.2, a_luc),
    ]
    for grp, col, r_hl, r_pt, ga in hub_groups:
        if ga <= 0.02:
            continue
        for pid in grp:
            px, py = pts_xy[pid]
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=col, alpha=int(235 * ga), outer_radius_px=r_hl
            )
            cv.draw_point(
                px, py, cx, cy, hx, radius_px=r_pt, ring_px=PT_RING_720, alpha=int(255 * ga)
            )

    lbl_off = {
        "V": (24, 12, EXPLORER_GOLD, a_vw),
        "W": (24, -12, EXPLORER_GOLD, a_vw),
        "A6": (-26, -18, EXPLORER_LINE, a_hex),
        "L4": (26, -18, EXPLORER_LINE, a_hex),
        "E7": (-26, 18, EXPLORER_LINE, a_hex),
        "F8": (26, 18, EXPLORER_LINE, a_hex),
        "F7": (-28, -16, EXPLORER_TEAL, a_luc),
        "K4": (28, -16, EXPLORER_TEAL, a_luc),
        "G8": (-28, 16, EXPLORER_TEAL, a_luc),
        "Z5": (28, 16, EXPLORER_TEAL, a_luc),
    }
    for pid, (ox, oy, col, la) in lbl_off.items():
        if la > 0.04:
            px, py = pts_xy[pid]
            cv.draw_label(
                px,
                py,
                pid,
                cx,
                cy,
                hx,
                offset_px=(ox, oy),
                size_px=16,
                color=col,
                alpha=int(255 * la),
            )

    im = composite_explorer_over_rgb(base, cv.finish())
    hud_a = smoothstep(u / 0.14)
    _draw_top_left_scrim_scaled(im, w_sc_720=620, h_sc_720=132, alpha=236.0, fade=hud_a)
    draw_tv_overlay(
        im, title="Super-Pencil Ring", kicker="LEVEL 3  ·  CONCURRENCY HUBS", title_alpha=hud_a
    )
    _draw_compact_left_stack_scaled(
        im,
        [
            ("V, W  (182 LINES EA.)", "2,171,228", EXPLORER_GOLD),
            ("GOLDEN-HEX 4  (180 EA.)", "2,166,112", EXPLORER_LINE),
            ("LUCAS-29 4  (180 EA.)", "2,165,573", EXPLORER_TEAL),
            ("EMERGENT L3 HUBS", "8", EXPLORER_CIRCLE),
        ],
        y_top_720=128,
        row_step_720=60,
        val_size_720=28,
        math_block=("L3 HUB COORDINATES", mj["l3_hubs"]),
        scrim_alpha=246.0,
        row_alphas=[a_vw, a_hex, a_luc, a_l3],
        math_alpha=a_l3,
        fade=hud_a,
    )
    return im.tobytes()


def _act4_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 4: Live Primal -> Dual Morph of Pencils (KF08) & Envelopes/Spokes (KF09)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    b: dict[str, object] = _W["b"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    c_k8 = _find_cue(act, "MORPH_PENCILS")
    c_k9 = _find_cue(act, "MORPH_ENVELOPES")

    # KF 08: Live Primal -> Dual morph of concurrent pencils A,B / E,F / V,W -> beaded rails
    if t < c_k9[0]:
        u = _cue_u(t, c_k8)
        eu = smoothstep(u)
        pts_xy: dict[str, tuple[float, float]] = b["pts_xy"]  # type: ignore[assignment]
        pencil_sets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = b[
            "pencil_sets"
        ]  # type: ignore[assignment]

        cx = _lerp(-1.72, -1.58, eu)
        cy = _lerp(-0.32, -0.36, eu)
        hx = _log_lerp(5.72, 5.18, eu)
        cv = ExplorerCanvas(w, h, ss=2)

        cv.draw_circle_static(
            (0.0, 0.0), 1.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=215, width_px=2.0
        )

        y_ef = 2.0 / SQRT3
        y_vw = 2.0 / SQRT15
        m_ab = smoothstep((u - 0.14) / 0.24)
        m_ef = smoothstep((u - 0.34) / 0.24)
        m_vw = smoothstep((u - 0.50) / 0.24)

        rail_defs = [
            ("A", EXPLORER_SEED, "v", -2.0, m_ab),
            ("B", EXPLORER_SEED, "v", 2.0, m_ab),
            ("E", EXPLORER_LINE, "h", -y_ef, m_ef),
            ("F", EXPLORER_LINE, "h", y_ef, m_ef),
            ("V", EXPLORER_GOLD, "h", -y_vw, m_vw),
            ("W", EXPLORER_GOLD, "h", y_vw, m_vw),
        ]

        # Guide rails fade in as each pencil snaps onto its dual track
        for _pid, col, orient, val, mp_u in rail_defs:
            ra = int(round(135 * mp_u))
            if ra <= 4:
                continue
            if orient == "v":
                cv.draw_segment(
                    (val, -1.90), (val, 2.55), cx, cy, hx, color=col, alpha=ra, width_px=1.4
                )
            else:
                cv.draw_segment(
                    (-3.4, val), (3.4, val), cx, cy, hx, color=col, alpha=ra, width_px=1.4
                )

        # Projection spokes for B, F, W during morph
        for pid, col, mp_u in (
            ("B", EXPLORER_SEED, m_ab),
            ("F", EXPLORER_LINE, m_ef),
            ("W", EXPLORER_GOLD, m_vw),
        ):
            if mp_u <= 0.02:
                continue
            fx_v, fy_v, ux_v, uy_v = pencil_sets[pid]
            vis = (np.abs(ux_v) <= 3.35) & (uy_v >= -1.88) & (uy_v <= 2.45)
            fx_s, fy_s, ux_s, uy_s = fx_v[vis], fy_v[vis], ux_v[vis], uy_v[vis]
            step = max(1, len(ux_s) // 14)
            spoke_a = int(round(46 + 52 * math.sin(mp_u * math.pi)))
            for f0x, f0y, qx, qy in zip(
                fx_s[::step], fy_s[::step], ux_s[::step], uy_s[::step], strict=False
            ):
                mx = _lerp(float(f0x), float(qx), mp_u)
                my = _lerp(float(f0y), float(qy), mp_u)
                cv.draw_segment(
                    (0.0, 0.0), (mx, my), cx, cy, hx, color=col, alpha=spoke_a, width_px=0.9
                )

        # Live morphing beads sliding from foot point (primal) -> dual rail point!
        for pid, col, _orient, _val, mp_u in rail_defs:
            if mp_u <= 0.01:
                continue
            fx_v, fy_v, ux_v, uy_v = pencil_sets[pid]
            vis = (np.abs(ux_v) <= 3.45) & (uy_v >= -1.90) & (uy_v <= 2.50)
            for f0x, f0y, qx, qy in zip(fx_v[vis], fy_v[vis], ux_v[vis], uy_v[vis], strict=True):
                mx = _lerp(float(f0x), float(qx), mp_u)
                my = _lerp(float(f0y), float(qy), mp_u)
                cv.draw_point(
                    mx,
                    my,
                    cx,
                    cy,
                    hx,
                    radius_px=2.3,
                    ring_px=0.95,
                    fill_color=col,
                    alpha=int(round(255 * smoothstep(mp_u / 0.25))),
                )

        # Mark primal hubs A, B, E, F, V, W
        for pid, col in (
            ("A", EXPLORER_SEED),
            ("B", EXPLORER_SEED),
            ("E", EXPLORER_LINE),
            ("F", EXPLORER_LINE),
            ("V", EXPLORER_GOLD),
            ("W", EXPLORER_GOLD),
        ):
            px, py = pts_xy[pid]
            cv.draw_highlight_point(px, py, cx, cy, hx, color=col, alpha=215, outer_radius_px=7.2)
            cv.draw_point(px, py, cx, cy, hx, radius_px=3.0, ring_px=1.3, is_seed=pid in ("A", "B"))

        # Rail labels appear once each rail completes
        for lx, ly, txt, off, col, mp_u in (
            (-2.0, -1.35, "A*", (-22, 0), EXPLORER_SEED, m_ab),
            (2.0, -1.35, "B*", (22, 0), EXPLORER_SEED, m_ab),
            (2.65, y_ef, "F*", (0, -18), EXPLORER_LINE, m_ef),
            (2.65, -y_ef, "E*", (0, 18), EXPLORER_LINE, m_ef),
            (2.65, y_vw, "W*", (0, -18), EXPLORER_GOLD, m_vw),
            (2.65, -y_vw, "V*", (0, 18), EXPLORER_GOLD, m_vw),
        ):
            if mp_u > 0.45:
                cv.draw_label(
                    lx,
                    ly,
                    txt,
                    cx,
                    cy,
                    hx,
                    offset_px=off,
                    size_px=17,
                    color=col,
                    alpha=int(255 * smoothstep((mp_u - 0.45) / 0.45)),
                )
        for pid, off in (
            ("A", (-16, 18)),
            ("B", (16, 18)),
            ("V", (22, -16)),
            ("W", (22, 4)),
            ("E", (18, 0)),
            ("F", (18, 0)),
        ):
            px, py = pts_xy[pid]
            cv.draw_label(px, py, pid, cx, cy, hx, offset_px=off, size_px=14, color=EXPLORER_WHITE)

        im = cv.finish()
        hud_a = smoothstep(u / 0.14)
        _draw_top_left_scrim_scaled(im, w_sc_720=620, h_sc_720=132, alpha=232.0, fade=hud_a)
        draw_tv_overlay(
            im, title="Pencils Become Rails", kicker="PRIMAL → DUAL MORPH", title_alpha=hud_a
        )
        _draw_compact_left_stack_scaled(
            im,
            [
                ("A, B RAILS", "129 pts ea.", EXPLORER_SEED),
                ("E, F RAILS", "109 pts ea.", EXPLORER_LINE),
                ("V, W RAILS", "181 pts ea.", EXPLORER_GOLD),
            ],
            y_top_720=132,
            row_step_720=62,
            val_size_720=30,
            math_block=("EXACT DUAL RAILS", mj["all_rails"]),
            scrim_alpha=248.0,
            row_alphas=[
                smoothstep((u - 0.12) / 0.18),
                smoothstep((u - 0.30) / 0.18),
                smoothstep((u - 0.46) / 0.18),
            ],
            math_alpha=smoothstep((u - 0.18) / 0.22),
            fade=hud_a,
        )
        return im.tobytes()

    # KF 09: Reciprocity envelopes & parallel Thales triples -> radial spokes
    u = _cue_u(t, c_k9)
    eu = smoothstep(u)
    lsigs: np.ndarray = b["lsigs"]  # type: ignore[assignment]
    a, bb, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]
    m_ring: np.ndarray = b["m_ring"]  # type: ignore[assignment]
    m_ell: np.ndarray = b["m_ell"]  # type: ignore[assignment]
    parallel_bundles: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = b[
        "parallel_bundles"
    ]  # type: ignore[assignment]

    cx = _lerp(-1.22, -1.10, eu)
    cy = 0.0
    hx = _log_lerp(4.32, 3.85, eu)
    cv = ExplorerCanvas(w, h, ss=2)

    p_ring = smoothstep((u - 0.08) / 0.28)
    p_ell = smoothstep((u - 0.30) / 0.28)
    p_spoke = smoothstep((u - 0.50) / 0.28)

    r_primal = SQRT3 / 4.0
    r_dual = 1.0 / r_primal

    # Faint primal tangent lines of R = sqrt(3)/4 fading softly as beads march outward
    tl_a = int(round(48 * (1.0 - 0.25 * p_ring)))
    if tl_a > 4:
        for ai, bi, ci in zip(a[m_ring], bb[m_ring], c[m_ring], strict=True):
            p0 = (-float(ai * ci), -float(bi * ci))
            p1 = (p0[0] - float(bi), p0[1] + float(ai))
            cv.draw_ray_line(
                p0,
                p1,
                1.0,
                cx,
                cy,
                hx,
                color=EXPLORER_TEAL,
                alpha=tl_a,
                width_px=0.9,
                tip_glow=False,
            )

    # Parallel Thales bundles collapsing into radial spokes
    if p_spoke > 0.02:
        for target_ang, fx_v, fy_v, ux_v, uy_v in parallel_bundles:
            rad = math.radians(target_ang + 90.0)
            ux_d, uy_d = math.cos(rad), math.sin(rad)
            cv.draw_segment(
                (-3.2 * ux_d, -3.2 * uy_d),
                (3.2 * ux_d, 3.2 * uy_d),
                cx,
                cy,
                hx,
                color=SLATE_BLUE,
                alpha=int(round(105 * p_spoke)),
                width_px=1.05,
            )
            for f0x, f0y, qx, qy in zip(fx_v, fy_v, ux_v, uy_v, strict=True):
                if math.hypot(qx, qy) <= 3.15:
                    mx = _lerp(float(f0x), float(qx), p_spoke)
                    my = _lerp(float(f0y), float(qy), p_spoke)
                    cv.draw_point(
                        mx,
                        my,
                        cx,
                        cy,
                        hx,
                        radius_px=1.8,
                        ring_px=0.7,
                        fill_color=SLATE_BLUE,
                        alpha=int(round(235 * p_spoke)),
                    )

    # Primal circle R = sqrt(3)/4, unit circle, dual ring r* = 4/sqrt(3)
    cv.draw_circle_static(
        (0.0, 0.0), r_primal, cx, cy, hx, color=EXPLORER_TEAL, alpha=155, width_px=1.5
    )
    cv.draw_circle_static(
        (0.0, 0.0), 1.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=215, width_px=1.9
    )
    if p_ring > 0.02:
        cv.draw_ccw_circle(
            (0.0, 0.0),
            (r_dual, 0.0),
            p_ring,
            cx,
            cy,
            hx,
            color=EXPLORER_TEAL,
            alpha=225,
            width_px=2.0,
            tip_glow=(p_ring < 0.99),
        )

    # Smooth dual Vesica oval (1, 2/sqrt(3))
    if p_ell > 0.02:
        n_e = 180
        lim_e = max(2, int(round(n_e * p_ell)))
        ell_pts = [
            (
                math.cos(2.0 * math.pi * i / n_e),
                (2.0 / SQRT3) * math.sin(2.0 * math.pi * i / n_e),
            )
            for i in range(lim_e + (1 if p_ell >= 0.99 else 0))
        ]
        if p_ell >= 0.99:
            cv.draw_polygon(
                ell_pts[:-1], cx, cy, hx, outline=EXPLORER_GOLD, outline_alpha=215, width_px=1.8
            )
        else:
            for j in range(len(ell_pts) - 1):
                cv.draw_segment(
                    ell_pts[j],
                    ell_pts[j + 1],
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_GOLD,
                    alpha=215,
                    width_px=1.8,
                )

    # 18 teal beads marching from r_primal -> r_dual
    for ai, bi, ci in zip(a[m_ring], bb[m_ring], c[m_ring], strict=True):
        f0x, f0y = -float(ai * ci), -float(bi * ci)
        qx, qy = -float(ai / ci), -float(bi / ci)
        mx = _lerp(f0x, qx, p_ring)
        my = _lerp(f0y, qy, p_ring)
        cv.draw_highlight_point(
            mx, my, cx, cy, hx, color=EXPLORER_TEAL, alpha=195, outer_radius_px=6.6
        )
        cv.draw_point(mx, my, cx, cy, hx, radius_px=3.0, ring_px=1.2, fill_color=EXPLORER_WHITE)

    # 24 gold beads marching onto the dual Vesica oval
    if p_ell > 0.02:
        for ai, bi, ci in zip(a[m_ell], bb[m_ell], c[m_ell], strict=True):
            f0x, f0y = -float(ai * ci), -float(bi * ci)
            qx, qy = -float(ai / ci), -float(bi / ci)
            mx = _lerp(f0x, qx, p_ell)
            my = _lerp(f0y, qy, p_ell)
            ga = int(round(255 * smoothstep(p_ell / 0.28)))
            cv.draw_highlight_point(
                mx, my, cx, cy, hx, color=EXPLORER_GOLD, alpha=int(ga * 0.78), outer_radius_px=6.2
            )
            cv.draw_point(
                mx, my, cx, cy, hx, radius_px=2.8, ring_px=1.1, fill_color=EXPLORER_WHITE, alpha=ga
            )

    im = cv.finish()
    hud_a = smoothstep(u / 0.14)
    draw_tv_overlay(
        im, title="Envelopes & Radial Spokes", kicker="DUAL RECIPROCITY", title_alpha=hud_a
    )
    _draw_compact_left_stack_scaled(
        im,
        [
            ("OUTER DUAL RING", "18 tangents", EXPLORER_TEAL),
            ("VESICA DUAL OVAL", "24 tangents", EXPLORER_GOLD),
            ("THALES PARALLEL TRIPLES", "352 → spokes", SLATE_BLUE),
        ],
        y_top_720=132,
        row_step_720=62,
        val_size_720=28,
        math_block=("RECIPROCAL RADIUS", mj["recip_r"]),
        row_alphas=[p_ring, p_ell, p_spoke],
        math_alpha=smoothstep((u - 0.10) / 0.22),
        fade=hud_a,
    )
    return im.tobytes()


def _act5_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 5: Full 17,474-pt Mandala (KF10), Live Variants Diptych (KF11), Living Forms (KF12)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    s = float(_W["s"])  # type: ignore[arg-type]
    b: dict[str, object] = _W["b"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    dual: dict[str, np.ndarray] = b["dual"]  # type: ignore[assignment]

    c_k10 = _find_cue(act, "FULL_ORIGIN_DUAL")
    c_k11 = _find_cue(act, "DUAL_VARIANTS")
    c_k12 = _find_cue(act, "LIVING_FORMS")

    # KF 10: Full 17,474-pt Origin Polar Dual Mandala with radial reveal
    if t < c_k11[0]:
        u = _cue_u(t, c_k10)
        eu = smoothstep(u)
        ok = dual["ok"]
        rr_ok: np.ndarray = b["rr_ok"]  # type: ignore[assignment]
        orig_angs: np.ndarray = b["orig_angs"]  # type: ignore[assignment]

        cx = _lerp(-1.26, -1.14, eu)
        hx = _log_lerp(4.42, 3.92, eu)

        # Reveal: inside unit circle (r < 1) -> on (r = 1) -> outside (r > 1)
        if u < 0.22:
            r_lim = _lerp(0.25, 1.01, smoothstep(u / 0.22))
            pm = rr_ok <= r_lim
        elif u < 0.56:
            r_lim = _lerp(1.01, 6.2, smoothstep((u - 0.22) / 0.34))
            pm = rr_ok <= r_lim
        else:
            pm = None

        im = _render_mandala_sharp(
            dual["ux"][ok],
            dual["uy"][ok],
            dual["nsec"][ok],
            cx=cx,
            cy=0.0,
            half_x=hx,
            w=w,
            h=h,
            mode="radiolarian",
            dot_r_720=1.42,
            point_mask=pm,
            p_nsec=b["p_nsec"],  # type: ignore[arg-type]
            unit_circle_alpha=205,
        )

        # Highlight the 4 exact dual points on r = 1 & subtle ticks for 88 origin lines -> inf
        ec = ExplorerCanvas(w, h, ss=2, transparent=True)
        on_u = smoothstep((u - 0.18) / 0.16)
        if on_u > 0.02:
            on_m = np.abs(rr_ok - 1.0) < 1e-4
            for qx, qy in zip(dual["ux"][ok][on_m], dual["uy"][ok][on_m], strict=True):
                ec.draw_highlight_point(
                    float(qx),
                    float(qy),
                    cx,
                    0.0,
                    hx,
                    color=EXPLORER_CIRCLE,
                    alpha=int(240 * on_u),
                    outer_radius_px=8.0,
                )
                ec.draw_point(
                    float(qx),
                    float(qy),
                    cx,
                    0.0,
                    hx,
                    radius_px=3.0,
                    ring_px=1.2,
                    fill_color=EXPLORER_WHITE,
                    alpha=int(255 * on_u),
                )
        inf_u = smoothstep((u - 0.56) / 0.20)
        if inf_u > 0.02:
            for ang_d in orig_angs[::2]:
                rad = math.radians(float(ang_d) + 90.0)
                ec.draw_segment(
                    (2.85 * math.cos(rad), 2.85 * math.sin(rad)),
                    (3.35 * math.cos(rad), 3.35 * math.sin(rad)),
                    cx,
                    0.0,
                    hx,
                    color=EXPLORER_LINE,
                    alpha=int(88 * inf_u),
                    width_px=0.9,
                )
        im = composite_explorer_over_rgb(im, ec.finish())

        hud_a = smoothstep(u / 0.14)
        _draw_top_left_scrim_scaled(im, w_sc_720=620, h_sc_720=122, alpha=224.0, fade=hud_a)
        draw_tv_overlay(
            im,
            title="The Radiolarian Mandala",
            kicker="LEVEL 3  ·  17,474 DUAL POINTS",
            title_alpha=hud_a,
        )
        _draw_compact_left_stack_scaled(
            im,
            [
                ("INSIDE UNIT (r < 1)", "6,510", EXPLORER_GOLD),
                ("ON UNIT CIRCLE (r = 1)", "4", EXPLORER_CIRCLE),
                ("OUTSIDE UNIT (r > 1)", "10,960", EXPLORER_TEAL),
                ("UNIQUE RADII", "4,278", EXPLORER_WHITE),
                ("ORIGIN LINES → ∞", "88", EXPLORER_LINE),
            ],
            y_top_720=124,
            row_step_720=52,
            val_size_720=26,
            divider_after=2,
            scrim_alpha=240.0,
            row_alphas=[
                smoothstep((u - 0.06) / 0.16),
                smoothstep((u - 0.18) / 0.16),
                smoothstep((u - 0.28) / 0.16),
                smoothstep((u - 0.44) / 0.16),
                smoothstep((u - 0.56) / 0.16),
            ],
            fade=hud_a,
        )
        return im.tobytes()

    # KF 11: Split diptych — Spread-Star Colored Dual vs LIVE morphing Seed-A Comet Dual
    if t < c_k12[0]:
        u = _cue_u(t, c_k11)
        eu = smoothstep(u)
        ok = dual["ok"]
        lsigs: np.ndarray = b["lsigs"]  # type: ignore[assignment]
        a_l, b_l, c_l = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]

        hud_x = int(round(360 * s))
        split_x = int(round(820 * s))
        pw_left = split_x - hud_x
        pw_right = w - split_x

        star_gain = smoothstep((u - 0.05) / 0.26)
        left = _render_mandala_sharp(
            dual["ux"][ok],
            dual["uy"][ok],
            dual["nsec"][ok],
            cx=0.0,
            cy=0.0,
            half_x=_log_lerp(2.96, 2.58, eu),
            w=pw_left,
            h=h,
            mode="star_split",
            star_mask=dual["is_star"][ok],
            dot_r_720=1.35,
            star_gain=star_gain,
            p_nsec=b["p_nsec"],  # type: ignore[arg-type]
            unit_circle_alpha=165,
        )

        # LIVE inversion-center sweep from origin (0, 0) -> Seed A (-0.5, 0)
        shift_u = smoothstep((u - 0.28) / 0.44)
        inv_x = _lerp(0.0, -0.5, shift_u)
        c_shifted = c_l + a_l * inv_x
        ok_s = np.abs(c_shifted) > 1e-4
        sx_pts = inv_x - a_l[ok_s] / c_shifted[ok_s]
        sy_pts = -b_l[ok_s] / c_shifted[ok_s]
        right = _render_mandala_sharp(
            sx_pts,
            sy_pts,
            dual["nsec"][ok_s],
            cx=_lerp(0.0, 0.78, shift_u),
            cy=0.0,
            half_x=_log_lerp(3.45, 3.85, shift_u),
            w=pw_right,
            h=h,
            mode="comet_panel",
            dot_r_720=1.35,
            p_nsec=b["p_nsec"],  # type: ignore[arg-type]
            unit_circle_alpha=155,
            show_seed_a=True,
            seed_pos=(-0.5, 0.0),
        )

        canvas = Image.new("RGB", (w, h), BG_RGB)
        canvas.paste(left, (hud_x, 0))
        canvas.paste(right, (split_x, 0))

        d = ImageDraw.Draw(canvas)
        lw_div = max(1, int(round(s)))
        d.line([(hud_x, 0), (hud_x, h)], fill=(38, 52, 74), width=lw_div)
        d.line([(split_x, 0), (split_x, h)], fill=(58, 76, 104), width=lw_div)

        hud_a = smoothstep(u / 0.14)
        _draw_top_left_scrim_scaled(canvas, w_sc_720=420, h_sc_720=122, alpha=232.0, fade=hud_a)
        draw_tv_overlay(
            canvas,
            title="Dual Variants",
            kicker="STAR  ·  SEED-A COMET",
            title_alpha=hud_a,
        )
        _draw_panel_kicker(
            canvas, "SPREAD-STAR DUAL", hud_x + pw_left // 2, 34, EXPLORER_GOLD, hud_a
        )
        _draw_panel_kicker(
            canvas,
            "SEED-A COMET DUAL",
            split_x + pw_right // 2,
            34,
            EXPLORER_TEAL,
            smoothstep((u - 0.18) / 0.20),
        )
        _draw_compact_left_stack_scaled(
            canvas,
            [
                ("SPREAD-STAR DUAL", "150 pts", EXPLORER_GOLD),
                ("SEED-A COMET DUAL", "17,432 pts", EXPLORER_TEAL),
                ("LINES THROUGH A → ∞", "130", EXPLORER_SEED),
            ],
            y_top_720=132,
            row_step_720=62,
            val_size_720=28,
            divider_after=0,
            math_block=("STAR TILT", mj["star_tilt"]),
            scrim_alpha=242.0,
            row_alphas=[
                smoothstep((u - 0.06) / 0.18),
                smoothstep((u - 0.34) / 0.18),
                smoothstep((u - 0.46) / 0.18),
            ],
            math_alpha=smoothstep((u - 0.16) / 0.20),
            fade=hud_a,
        )
        return canvas.tobytes()

    # KF 12: Central cavity, 4 organic morphology mechanisms, and sweeping Dual Golden Ray Fans
    u = _cue_u(t, c_k12)
    eu = smoothstep(u)
    ok = dual["ok"]
    w_rail_pts: np.ndarray = b["w_rail_pts"]  # type: ignore[assignment]

    cx = _lerp(-1.14, -0.96, eu)
    hx = _log_lerp(2.86, 2.34, eu)
    base = _render_mandala_sharp(
        dual["ux"][ok],
        dual["uy"][ok],
        dual["nsec"][ok],
        cx=cx,
        cy=0.0,
        half_x=hx,
        w=w,
        h=h,
        mode="radiolarian",
        dot_r_720=1.52,
        p_nsec=b["p_nsec"],  # type: ignore[arg-type]
        unit_circle_alpha=165,
    )

    m1 = smoothstep((u - 0.06) / 0.18)
    m2 = smoothstep((u - 0.22) / 0.18)
    m3 = smoothstep((u - 0.38) / 0.18)
    m4 = smoothstep((u - 0.54) / 0.20)

    cv = ExplorerCanvas(w, h, ss=2, transparent=True)

    # Mechanism 1: subtle concentric harmonic rings pulsing inward
    if m1 > 0.02:
        for r_ring, al_r in ((2.3094, 88), (1.1547, 72), (0.5164, 68)):
            cv.draw_circle_static(
                (0.0, 0.0),
                r_ring,
                cx,
                0.0,
                hx,
                color=EXPLORER_TEAL,
                alpha=int(al_r * m1),
                width_px=1.0,
            )
    # Mechanism 2: subtle Klein D2 reflection axes
    if m2 > 0.02:
        ax_a = int(round(92 * m2))
        cv.draw_segment(
            (-2.8, 0.0), (2.8, 0.0), cx, 0.0, hx, color=EXPLORER_LINE, alpha=ax_a, width_px=1.0
        )
        cv.draw_segment(
            (0.0, -2.0), (0.0, 2.0), cx, 0.0, hx, color=EXPLORER_LINE, alpha=ax_a, width_px=1.0
        )
    # Mechanism 3: whisper-thin straight dual rail along W* carving curved negative space
    if m3 > 0.02:
        y_vw = 2.0 / SQRT15
        cv.draw_segment(
            (-2.6, y_vw),
            (2.6, y_vw),
            cx,
            0.0,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=int(115 * m3),
            width_px=1.1,
        )
        cv.draw_segment(
            (-2.6, -y_vw),
            (2.6, -y_vw),
            cx,
            0.0,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=int(115 * m3),
            width_px=1.1,
        )
    # Mechanism 4: sweeping Dual Golden Ray Fan radiating from origin through W* beads
    if m4 > 0.02:
        in_view = np.abs(w_rail_pts[:, 0]) <= 2.6
        fan_pts = w_rail_pts[in_view][::3]
        n_f = len(fan_pts)
        for idx, (qx, qy) in enumerate(fan_pts):
            ru = smoothstep(m4 * 1.45 - 0.45 * (idx / max(1, n_f)))
            if ru <= 0.02:
                continue
            cv.draw_segment(
                (0.0, 0.0),
                (float(qx) * ru, float(qy) * ru),
                cx,
                0.0,
                hx,
                color=EXPLORER_GOLD,
                alpha=int(88 * m4),
                width_px=1.05,
            )
            if ru > 0.85:
                cv.draw_point(
                    float(qx),
                    float(qy),
                    cx,
                    0.0,
                    hx,
                    radius_px=2.0,
                    ring_px=0.65,
                    fill_color=EXPLORER_GOLD,
                    alpha=int(255 * m4),
                )

    im = composite_explorer_over_rgb(base, cv.finish())
    hud_a = smoothstep(u / 0.14)
    # Gentle closing fade-to-obsidian over final 2.5%
    end_fade = 1.0 - smoothstep((u - 0.965) / 0.035)
    _draw_top_left_scrim_scaled(im, w_sc_720=620, h_sc_720=122, alpha=224.0, fade=hud_a)
    draw_tv_overlay(
        im, title="Why It Looks Alive", kicker="MORPHOLOGICAL GRAMMAR", title_alpha=hud_a
    )
    _draw_compact_left_stack_scaled(
        im,
        [
            ("MECHANISM 1", "Harmonic Tapering", EXPLORER_TEAL),
            ("MECHANISM 2", "Klein Symmetry + Radicals", EXPLORER_LINE),
            ("MECHANISM 3", "Curved Negative Space", EXPLORER_CIRCLE),
            ("MECHANISM 4", "Golden Nucleus & Ray Fans", EXPLORER_GOLD),
        ],
        y_top_720=144,
        row_step_720=68,
        val_size_720=26,
        row_alphas=[m1, m2, m3, m4],
        fade=hud_a,
    )
    if end_fade < 0.995:
        arr = np.asarray(im, dtype=np.float32)
        bg = np.array(BG_RGB, dtype=np.float32)
        im = Image.fromarray(
            np.clip(bg + (arr - bg) * end_fade, 0, 255).astype(np.uint8), mode="RGB"
        )
    return im.tobytes()


_ACT_FUNCS = (
    _act1_frame,
    _act2_frame,
    _act3_frame,
    _act4_frame,
    _act5_frame,
)


def _smoke_render_one(
    task: tuple[int, int, int, dict[str, object], str],
) -> tuple[str, bytes]:
    ai, fi, nf, act, label = task
    raw = _ACT_FUNCS[ai - 1]((fi, nf, act))
    return label, raw


# ---------------------------------------------------------------------------
# Promotion Helper (1280x720 Thumbnail < 2 MiB + youtube.json)
# ---------------------------------------------------------------------------


def _build_ep08_thumbnail(bundle: dict[str, object]) -> Image.Image:
    """Render clean 1280x720 Episode 8 thumbnail from native Polar Dual Mandala."""
    tw, th = 1280, 720
    dual: dict[str, np.ndarray] = bundle["dual"]  # type: ignore[assignment]
    ok = dual["ok"]
    base = _render_mandala_sharp(
        dual["ux"][ok],
        dual["uy"][ok],
        dual["nsec"][ok],
        cx=-0.95,
        cy=0.0,
        half_x=3.55,
        w=tw,
        h=th,
        mode="radiolarian",
        dot_r_720=1.55,
        p_nsec=bundle["p_nsec"],  # type: ignore[arg-type]
        unit_circle_alpha=150,
    ).convert("RGBA")

    scrim = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(250):
        fy = max(0.0, 1.0 - y / 250.0) ** 1.35
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(232 * fy)))
    for y in range(th - 110, th):
        fy = max(0.0, (y - (th - 110)) / 110.0) ** 1.4
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(205 * fy)))

    tx_ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx_ov)
    td.rectangle([38, 42, 46, 178], fill=(*EXPLORER_GOLD, 255))
    td.text(
        (60, 40),
        "GEOMETOR LEVELS  ·  EPISODE 8",
        fill=(*EXPLORER_LINE, 250),
        font=_load_font(22, bold=True),
    )
    td.text(
        (60, 72),
        "THE DUAL",
        fill=(*EXPLORER_WHITE, 255),
        font=_load_font(62, bold=True),
    )
    td.text(
        (60, 146),
        "17,474 Inverted Lines  ·  Radiolarian Mandala",
        fill=(*EXPLORER_GOLD, 250),
        font=_load_font(24, bold=True),
    )
    return Image.alpha_composite(Image.alpha_composite(base, scrim), tx_ov).convert("RGB")


def _promote_ep08(tl: dict[str, object], bundle: dict[str, object]) -> None:
    acts_by_id = {str(a["id"]): a for a in tl["acts"]}  # type: ignore[union-attr]
    chapters = [
        "0:00 Zero-Text Mandala Hook & Level-2 Orientation",
        f"{_fmt_mmss(float(acts_by_id['act2_twisted_star']['start_sec']))}"
        " 150-Line Twisted Golden Star & 51 Launch Anchors",
        f"{_fmt_mmss(float(acts_by_id['act3_spread_stars_and_ring']['start_sec']))}"
        " Five D6 Spread Stars & Super-Pencil Ring",
        f"{_fmt_mmss(float(acts_by_id['act4_primal_dual_morph']['start_sec']))}"
        " Live Primal-to-Dual Morph & Reciprocity Envelopes",
        f"{_fmt_mmss(float(acts_by_id['act5_mandala_and_living_forms']['start_sec']))}"
        " Radiolarian Mandala, Comet Dual & Living Forms",
    ]
    thumb = _build_ep08_thumbnail(bundle)
    promote_series_package(
        _EP_DIR,
        SLUG,
        ep_num=8,
        title="GEOMETOR Levels — Ep 8: The Dual",
        description_intro=(
            "Less than 1% of Level 3's lines (150 lines tilted ±7.761244°) carry 15.913% "
            "of all golden sections. Invert every non-origin line across the unit circle "
            "P* = (-a/c, -b/c), and pure straightedge-and-compass geometry unfolds into "
            "a 17,474-point Radiolarian Mandala where concurrent pencils become dead-straight "
            "beaded rails and Euclidean logic speaks the grammar of living forms."
        ),
        chapters=chapters,
        tags=[
            "GEOMETOR",
            "polar duality",
            "golden ratio",
            "golden section",
            "Euclidean geometry",
            "Level 3",
            "Radiolarian Mandala",
            "rational trigonometry",
            "straightedge and compass",
        ],
        thumb_img=thumb,
        tl=tl,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Render unified frame-by-frame Episode 8 synced to ``timeline.json``."""
    ap = argparse.ArgumentParser(description="Episode 8: The Dual renderer")
    ap.add_argument("--res", choices=("720p", "1440p"), default="720p")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="Worker count (0 = sched_getaffinity)")
    ap.add_argument(
        "--only-acts",
        type=str,
        default="",
        help="Optional comma-separated 1-based act numbers (e.g. '1,3')",
    )
    ap.add_argument(
        "--mux-only",
        action="store_true",
        help="Losslessly concatenate cached act_01..05_<res>.mp4 with audio + master contact",
    )
    ap.add_argument(
        "--smoke-test",
        type=str,
        default="",
        help="Render 1 representative frame per cue at --res into contact sheet PATH",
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

    out_mp4 = (
        _EP_DIR / f"{SLUG}_1440p.mp4"
        if args.promote and args.res == "1440p"
        else _EP_DIR / f"{SLUG}_{args.res}.mp4"
    )
    act_mp4s = [SEG_DIR / f"act_{ai:02d}_{args.res}.mp4" for ai in range(1, len(_ACT_PLAN_IDS) + 1)]
    contact_master = _EP_DIR / f"{SLUG}_contact.png"

    if args.mux_only:
        t_mx = time.perf_counter()
        concat_acts_and_mux_audio(act_mp4s, out_mp4, WAV_PATH, M4A_PATH)
        build_episode_master_contact_sheet(out_mp4, TL_PATH, contact_master)
        print(f"Wrote master beat contact sheet: {contact_master.name}")
        if args.promote and args.res == "1440p":
            bundle = _load_bundle()
            _promote_ep08(tl, bundle)
        mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"MUX DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_mx:.1f}s")
        return

    t_pre = time.perf_counter()
    smoke_mode = bool(args.smoke_test.strip())
    target_acts = (
        list(range(1, len(_ACT_PLAN_IDS) + 1))
        if (smoke_mode or selected_acts is None)
        else sorted(selected_acts)
    )
    bundle = _load_bundle()
    mj_cache = _precache_mathjax(w / 1280.0)
    pc_pts_hx18: np.ndarray | None = None
    if 1 in target_acts:
        pc_pts_hx18 = _maybe_load_pc_pts_hx18(w, h, smoke_mode=smoke_mode)

    print(
        f"Pre-cached EP08 assets for {w}x{h} in {time.perf_counter() - t_pre:.1f}s "
        f"(pc_hx18={'loaded' if pc_pts_hx18 is not None else 'skipped'})"
    )

    initargs = (w, h, bundle, mj_cache, pc_pts_hx18)

    if smoke_mode:
        t_sm = time.perf_counter()
        smoke_tasks: list[tuple[int, int, int, dict[str, object], str]] = []
        for ai, aid in enumerate(_ACT_PLAN_IDS, start=1):
            act = acts[aid]
            nf = int(act["n_frames"])
            for cue in act["cues"]:  # type: ignore[union-attr]
                action = str(cue["action"])
                c0 = float(cue["local_start"])
                c1 = float(cue["local_end"])
                t_rep = c0 + 0.78 * max(0.05, c1 - c0)
                fi = min(nf - 1, max(0, int(round(t_rep * FPS))))
                lbl = f"A{ai} {action} ({w}x{h})"
                smoke_tasks.append((ai, fi, nf, act, lbl))

        frames_out: list[tuple[str, Image.Image]] = []
        with mp.Pool(processes=nw, initializer=_init_worker, initargs=initargs) as pool:
            for lbl, raw in pool.map(_smoke_render_one, smoke_tasks):
                frames_out.append((lbl, Image.frombytes("RGB", (w, h), raw)))

        out_png = Path(args.smoke_test)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        save_contact_sheet_from_frames(
            frames_out, out_png, cols=4, tile_size=(640, 360), header_bar=True
        )
        print(
            f"SMOKE DONE: {len(frames_out)} cues @ {w}x{h} -> {out_png} "
            f"in {time.perf_counter() - t_sm:.1f}s"
        )
        return

    t_all = time.perf_counter()
    target_label = f"acts={target_acts}" if selected_acts is not None else out_mp4.name
    print(f"Rendering EP08 {w}x{h} with {nw} workers -> {target_label}")

    with mp.Pool(processes=nw, initializer=_init_worker, initargs=initargs) as pool:
        for ai in target_acts:
            aid = _ACT_PLAN_IDS[ai - 1]
            fn = _ACT_FUNCS[ai - 1]
            act = acts[aid]
            nf = int(act["n_frames"])
            t0 = time.perf_counter()
            seg_mp4 = SEG_DIR / f"act_{ai:02d}_{args.res}.mp4"
            tmp_seg = seg_mp4.with_name(f".{seg_mp4.stem}.tmp.mp4")
            proc, stdin = open_act_video_writer(tmp_seg, w, h, fps=FPS)
            beats = compute_act_beat_frames(act, fps=FPS)
            c_idxs = [fi for fi, _ in beats]
            c_labels = {fi: lbl for fi, lbl in beats}
            c_set = set(c_idxs)
            snaps: dict[int, Image.Image] = {}
            tasks = [(fi, nf, act) for fi in range(nf)]
            try:
                for fi, raw in enumerate(pool.imap(fn, tasks, chunksize=4)):
                    stdin.write(raw)  # type: ignore[union-attr]
                    if fi in c_set and fi not in snaps:
                        snaps[fi] = Image.frombytes("RGB", (w, h), raw)
            except BaseException:
                stdin.close()  # type: ignore[union-attr]
                proc.wait()
                tmp_seg.unlink(missing_ok=True)
                raise
            stdin.close()  # type: ignore[union-attr]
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

    concat_acts_and_mux_audio(act_mp4s, out_mp4, WAV_PATH, M4A_PATH)
    build_episode_master_contact_sheet(out_mp4, TL_PATH, contact_master)
    print(f"Wrote master beat contact sheet: {contact_master.name}")
    if args.promote and args.res == "1440p":
        _promote_ep08(tl, bundle)

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
