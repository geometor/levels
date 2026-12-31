"""Unified frame-by-frame Episode 5 renderer (720p look-dev & 1440p canonical master).

Reads exact locked cue timings from ``timeline.json`` produced by ``studio speak`` +
``common/run_audio.py``. Zero static PNG zooming, zero Gaussian point blur, zero clunky
Pillow ellipses on dense C99 fields. Every custom HUD offset, font size, scrim width,
line width, point radius, and MathJax ``ex_px`` scales cleanly by ``s = w / 1280.0``
(``2.0`` at ``2560x1440``), keeping the bottom 18% (``y <= int(1180 * w / 2560)``) clear.

Side-thread C99 point-cloud visual hooks:
  - 1:1 ``Just Circles`` (``r = 13.5`` hard cliff) vs ``Just Lines`` (``hx = 18.0``
    full horizon) animated wipe in Act 3 via ``render_c99_elemental_hx18``.
  - Native C99 moat-separated white intersection dots (``accum_box_intersections_ss`` +
    ``apply_c99_separated_dots``) on mesoscopic circle caustics (Act 4 coaxial weave
    and Act 5 ``X4 <-> B`` wave corridor).
"""

from __future__ import annotations

import os

# Keep BLAS & OpenMP strictly single-threaded inside forked worker pools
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
import sympy as sp  # noqa: E402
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
    ExplorerCanvas,
    accum_circles_fast,
    accum_lines,
    clamp01,
    composite_explorer_over_rgb,
    draw_left_element_panel,
    draw_left_tally,
    draw_tv_overlay,
    smoothstep,
)
from fabric_render import (  # noqa: E402
    FabricContext,
    _tone_map_dual_hue,
    _tone_map_single,
    accum_box_intersections_ss,
    apply_c99_separated_dots,
    clip_line_to_rect,
    draw_exact_circle_arcs_ss,
    get_fabric_context,
    render_c99_elemental_hx18,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from render_storyboard import (  # noqa: E402
    SQRT3,
    STRUCT_JSON,
    TANGENCY_JSON,
    VIOLET_DAG,
    L2CircsMap,
    L2LinesMap,
    _draw_dashed_circle,
    _draw_dashed_polygon,
    _draw_diamond_marker,
    _draw_hollow_ring_marker,
    _draw_l1_vesica_ghost,
    _hex_dist,
    _load_model_context,
    _match_l2_id,
    _to_dual_mn,
    _to_eisen_mn,
    _trace_l2_ancestors,
)
from series_common import (  # noqa: E402
    build_episode_master_contact_sheet,
    compute_act_beat_frames,
    concat_acts_and_mux_audio,
    open_act_video_writer,
    promote_series_package,
    save_contact_sheet_from_frames,
    worker_count,
)

from geometor.levels.field_render import _load_font  # noqa: E402

FPS = 30
SLUG = "ep05_the_circles"
TL_PATH = _EP_DIR / "timeline.json"
WAV_PATH = _EP_DIR / f"{SLUG}.wav"
M4A_PATH = _EP_DIR / f"{SLUG}.m4a"
SEG_DIR = _EP_DIR / "segments"
_mj._CACHE_DIR = _COMMON_DIR / ".mathjax_cache"

_X4 = SQRT3 - 1.5
_FY = SQRT3 * 0.5
_ACT_PLAN_IDS = (
    "act1_hook_and_orientation",
    "act2_flower_of_life",
    "act3_rosette_law",
    "act4_coaxial_and_origin",
    "act5_tangencies_and_descartes",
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


def _paste_rgba(im: Image.Image, ov: Image.Image, x0: int, y0: int, alpha: float = 1.0) -> None:
    a = clamp01(alpha)
    if a <= 0.01:
        return
    w, h = im.size
    if a < 0.995:
        ov = ov.copy()
        r, g, b, al = ov.split()
        al = al.point(lambda p: int(p * a))
        ov = Image.merge("RGBA", (r, g, b, al))
    ew, eh = ov.size
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(w, x0 + ew), min(h, y0 + eh)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub = ov.crop((cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0))
    patch = im.crop((cx0, cy0, cx1, cy1)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, sub).convert("RGB"), (cx0, cy0))


def _draw_callout_bottom_right(im: Image.Image, text: str, kicker: str, alpha: float) -> None:
    """Subtle frameless end-card handoff caption above the bottom 18% safe zone."""
    a = clamp01(alpha)
    if a <= 0.02:
        return
    w, _h = im.size
    s = w / 1280.0
    f_k = _load_font(max(10, int(round(13 * s))), bold=True)
    f_t = _load_font(max(14, int(round(22 * s))), bold=True)
    probe = ImageDraw.Draw(im)
    tw = max(probe.textlength(kicker, font=f_k), probe.textlength(text, font=f_t))
    pad_x = int(round(28 * s))
    pad_y = int(round(16 * s))
    bw = int(tw + pad_x * 2)
    bh = int(round(68 * s))
    x0 = w - bw - int(round(48 * s))
    y0 = _safe_bot_y(w) - bh - int(round(22 * s))
    ov = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [0, 0, bw - 1, bh - 1],
        radius=int(round(8 * s)),
        fill=(8, 12, 20, int(222 * a)),
        outline=(*EXPLORER_GOLD, int(190 * a)),
        width=max(1, int(round(1.5 * s))),
    )
    od.rectangle(
        [0, int(round(10 * s)), max(2, int(round(4 * s))), bh - int(round(10 * s))],
        fill=(*EXPLORER_GOLD, int(255 * a)),
    )
    od.text(
        (pad_x, pad_y - int(round(2 * s))), kicker, fill=(*EXPLORER_LINE, int(240 * a)), font=f_k
    )
    od.text(
        (pad_x, pad_y + int(round(18 * s))), text, fill=(*EXPLORER_WHITE, int(255 * a)), font=f_t
    )
    _paste_rgba(im, ov, x0, y0)


def _draw_circle_sweep_partial(
    cv: ExplorerCanvas,
    center: tuple[float, float],
    r_world: float,
    progress: float,
    cx: float,
    cy: float,
    half_x: float,
    *,
    color: tuple[int, int, int] = EXPLORER_CIRCLE,
    alpha: int = 235,
    width_px: float = 2.0,
    start_angle_rad: float = 0.0,
    tip_glow: bool = False,
) -> None:
    """Draw a smooth CCW partial circle arc starting from ``start_angle_rad``."""
    p = smoothstep(progress)
    if p <= 0.005 or alpha <= 2:
        return
    r_pt = (
        center[0] + r_world * math.cos(start_angle_rad),
        center[1] + r_world * math.sin(start_angle_rad),
    )
    cv.draw_ccw_circle(
        center,
        r_pt,
        p,
        cx,
        cy,
        half_x,
        color=color,
        alpha=alpha,
        width_px=width_px,
        tip_glow=tip_glow,
    )


def _draw_axis_guides_ss(
    draw: ImageDraw.ImageDraw,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
    wd_l: int,
    axis_guides: tuple[bool, bool],
) -> None:
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    if axis_guides[0] and ymin <= 0.0 <= ymax:
        py0 = (ymax - 0.0) * sc_y
        draw.line([(0.0, py0), (float(sw), py0)], fill=(255, 255, 255, 62), width=max(1, wd_l))
    if axis_guides[1] and xmin <= 0.0 <= xmax:
        px0 = (0.0 - xmin) * sc_x
        draw.line([(px0, 0.0), (px0, float(sh))], fill=(255, 255, 255, 62), width=max(1, wd_l))


def _render_cached_microscope(
    fc: FabricContext,
    cache: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    ss: int = 2,
    line_rgba: tuple[int, int, int, int] = (76, 201, 240, 122),
    circle_rgba: tuple[int, int, int, int] = (232, 121, 249, 132),
    line_w_720: float = 1.25,
    circle_w_720: float = 1.35,
    hi_lines: list[tuple[int, tuple[int, int, int, int], float]] | None = None,
    hi_circles: list[tuple[int, tuple[int, int, int, int], float]] | None = None,
    line_progress: float = 1.0,
    circle_progress: float = 1.0,
    point_alpha: float = 1.0,
    dot_radii_720: tuple[float, float, float] = (1.6, 2.5, 3.4),
    axis_guides: tuple[bool, bool] = (False, False),
    beacons: list[tuple[float, float, str, tuple[int, int, int], tuple[float, float]]]
    | None = None,
    beacon_r_720: float = 3.5,
    beacon_font_720: float = 20.0,
) -> Image.Image:
    """Fast exact microscope using pre-solved outer-union curves + crossings (zero blur)."""
    hy = half_x * h / w
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - hy, cy + hy
    sw, sh = w * ss, h * ss
    scale_ss = (w / 1280.0) * ss
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    wd_l = max(1, int(round(line_w_720 * scale_ss)))
    wd_c = max(1, int(round(circle_w_720 * scale_ss)))

    im = Image.new("RGBA", (sw, sh), (*BG_RGB, 255))
    draw = ImageDraw.Draw(im, "RGBA")
    _draw_axis_guides_ss(draw, xmin, xmax, ymin, ymax, sw, sh, wd_l, axis_guides)

    c_idx: np.ndarray = cache["c_idx"]  # type: ignore[assignment]
    l_idx: np.ndarray = cache["l_idx"]  # type: ignore[assignment]
    c_al = int(round(circle_rgba[3] * clamp01(circle_progress)))
    l_al = int(round(line_rgba[3] * clamp01(line_progress)))
    if c_al > 2:
        c_col = (circle_rgba[0], circle_rgba[1], circle_rgba[2], c_al)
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
                c_col,
                wd_c,
            )
    if l_al > 2:
        l_col = (line_rgba[0], line_rgba[1], line_rgba[2], l_al)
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
                    fill=l_col,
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
    if hi_lines:
        for lid, rgba, w720 in hi_lines:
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
                    fill=rgba,
                    width=max(1, int(round(w720 * scale_ss))),
                )

    pa = clamp01(point_alpha)
    if pa > 0.02 and "pts" in cache:
        pts: np.ndarray = cache["pts"]  # type: ignore[assignment]
        deg: np.ndarray = cache["deg"]  # type: ignore[assignment]
        is_g: np.ndarray = cache["is_golden"]  # type: ignore[assignment]
        in_box = (
            (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
        )
        r_ord = max(1.1, dot_radii_720[0] * scale_ss)
        r_hub = max(1.5, dot_radii_720[1] * scale_ss)
        r_gld = max(1.9, dot_radii_720[2] * scale_ss)
        ring_o = max(0.8, 0.85 * scale_ss)
        ring_h = max(1.0, 1.05 * scale_ss)
        ring_g = max(1.2, 1.25 * scale_ss)
        a_bg = int(round(255 * pa))
        a_o = int(round(228 * pa))

        for k in np.where(in_box & (~is_g) & (deg <= 2))[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_ord + ring_o
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, a_bg))
            draw.ellipse(
                [px - r_ord, py - r_ord, px + r_ord, py + r_ord], fill=(*EXPLORER_WHITE, a_o)
            )
        for k in np.where(in_box & (~is_g) & (deg >= 3))[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_hub + ring_h
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, a_bg))
            draw.ellipse(
                [px - r_hub, py - r_hub, px + r_hub, py + r_hub], fill=(*EXPLORER_TEAL, a_bg)
            )
        for k in np.where(in_box & is_g)[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_gld + ring_g
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, a_bg))
            draw.ellipse(
                [px - r_gld, py - r_gld, px + r_gld, py + r_gld], fill=(*EXPLORER_GOLD, a_bg)
            )

    if beacons:
        rr = max(2.2, beacon_r_720 * scale_ss)
        rr_ring = rr + max(1.4, 1.9 * scale_ss)
        fnt_sz = max(14, int(round(beacon_font_720 * scale_ss)))
        sw_h = max(2, int(round(3.6 * scale_ss)))
        fnt = _load_font(fnt_sz, bold=True)
        for bx, by, lbl, col, off in beacons:
            px = (bx - xmin) * sc_x
            py = (ymax - by) * sc_y
            draw.ellipse(
                [px - rr_ring, py - rr_ring, px + rr_ring, py + rr_ring], fill=(*BG_RGB, 255)
            )
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(*col, 255))
            if lbl:
                draw.text(
                    (px + off[0] * scale_ss, py + off[1] * scale_ss),
                    lbl,
                    fill=(*col, 255),
                    font=fnt,
                    stroke_width=sw_h,
                    stroke_fill=(*BG_RGB, 250),
                )

    out = im.convert("RGB")
    if ss > 1:
        out = out.resize((w, h), Image.Resampling.LANCZOS)
    return out


# ---------------------------------------------------------------------------
# Pre-Caching Helpers (Main Process Before mp.Pool Fork; Zero OpenMP in Parent)
# ---------------------------------------------------------------------------


def _precache_mathjax(scale: float) -> dict[str, Image.Image]:
    halo = max(1, int(round(2 * scale)))

    def _rj(tex: str, ex_720: float, color: tuple[int, int, int]) -> Image.Image:
        return render_mathjax_rgba(tex, ex_px=ex_720 * scale, color=color, halo_px=halo)

    return {
        "eisen": _rj(
            r"P_{m,n} = \left(-\tfrac{1}{2}+m+\tfrac{n}{2},\,\tfrac{n\sqrt{3}}{2}\right)",
            12.8,
            EXPLORER_WHITE,
        ),
        "gap": _rj(r"(\pm 2,\,\pm\tfrac{\sqrt{3}}{2})", 13.5, EXPLORER_CORAL),
        "r3": _rj(r"r = \sqrt{3}", 15.5, EXPLORER_TEAL),
        "vac": _rj(r"0 < |d - r| < 3\times 10^{-4}", 12.2, EXPLORER_CORAL),
        "cuts": _rj(
            r"\begin{aligned}x &= \pm 1.3504 \times 10^{-4} \\"
            r" y &= \pm 3.5721 \times 10^{-4}\end{aligned}",
            12.0,
            EXPLORER_GOLD,
        ),
        "r_in": _rj(r"r_{\mathrm{in}} = 2 - \sqrt{3} = \tan 15^\circ", 13.0, EXPLORER_GOLD),
        "k_vec": _rj(
            r"k = \left(\tfrac{1}{\sqrt{3}},\,\tfrac{1}{\sqrt{3}},"
            r"\,\tfrac{1}{\sqrt{3}},\,2+\sqrt{3}\right)",
            10.8,
            EXPLORER_WHITE,
        ),
        "desc": _rj(r"2\sum k^2 = \left(\sum k\right)^2 = 16 + 8\sqrt{3}", 11.8, EXPLORER_GOLD),
        "x4": _rj(r"\left(\sqrt{3} - \tfrac{3}{2},\,0\right)", 13.2, EXPLORER_GOLD),
    }


def _build_microscope_cache(
    fc: FabricContext, cx: float, cy: float, hx_out: float, hx_can: float, w: int, h: int
) -> dict[str, object]:
    l_out, c_out, (xmin, xmax, ymin, ymax) = fc.active_in_box(cx, cy, hx_out, w, h)
    sol = fc.solve_box_intersections(
        l_out, c_out, xmin, xmax, ymin, ymax, w, compute_incidences=True
    )
    l_can, c_can, (x0, x1, y0, y1) = fc.active_in_box(cx, cy, hx_can, w, h)
    pts: np.ndarray = np.asarray(sol["pts"], dtype=np.float64)
    is_g: np.ndarray = np.asarray(sol["is_golden"], dtype=bool)
    in_can = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    return {
        "l_idx": l_out,
        "c_idx": c_out,
        "pts": pts,
        "deg": np.asarray(sol["deg"], dtype=np.int32),
        "is_golden": is_g,
        "stats": {
            "active_lines": int(len(l_can)),
            "active_circles": int(len(c_can)),
            "unique_pts": int(in_can.sum()),
            "golden_pts": int((in_can & is_g).sum()),
        },
    }


def _build_rosette_cache(fc: FabricContext, w: int, h: int) -> dict[str, object]:
    l_out, c_out, _ = fc.active_in_box(-0.0058, _FY, 0.068, w, h)
    # Mark exact 202 circles passing through F = (0, sqrt(3)/2)
    d_f = np.abs(np.hypot(fc.ccx - 0.0, fc.ccy - _FY) - fc.ccr)
    f_202 = d_f < 1e-8
    return {"l_idx": l_out, "c_idx": c_out, "f_202_mask": f_202, "n_f202": int(f_202.sum())}


def _build_flower_data(fc: FabricContext) -> dict[str, object]:
    r1_idx = np.where(np.abs(fc.ccr - 1.0) < 1e-8)[0]
    double_seed_mn = {
        (m, n)
        for cm, cn in ((0, 0), (1, 0))
        for m in range(cm - 1, cm + 2)
        for n in range(cn - 1, cn + 2)
        if _hex_dist(m, n, cm, cn) <= 1
    }
    r1_non_lat: list[tuple[float, float]] = []
    r1_ds: list[tuple[float, float]] = []
    r1_outer: list[tuple[float, float]] = []
    for cid in r1_idx:
        ccx, ccy = float(fc.ccx[cid]), float(fc.ccy[cid])
        mn = _to_eisen_mn(ccx, ccy)
        if mn is None:
            r1_non_lat.append((ccx, ccy))
        elif mn in double_seed_mn:
            r1_ds.append((ccx, ccy))
        else:
            r1_outer.append((ccx, ccy))

    r3_idx = np.where(np.abs(fc.ccr - SQRT3) < 1e-8)[0]
    dual_seed_f = {(m, n) for m in range(-1, 2) for n in range(-1, 2) if _hex_dist(m, n, 0, 0) <= 1}
    dual_seed_e = {
        (m, n) for m in range(-1, 2) for n in range(-2, 1) if _hex_dist(m, n, 0, -1) <= 1
    }
    r3_non_lat: list[tuple[float, float]] = []
    r3_seed: list[tuple[float, float]] = []
    r3_outer: list[tuple[float, float]] = []
    for cid in r3_idx:
        ccx, ccy = float(fc.ccx[cid]), float(fc.ccy[cid])
        mn = _to_dual_mn(ccx, ccy, _FY)
        if mn is None:
            r3_non_lat.append((ccx, ccy))
        elif mn in dual_seed_f or mn in dual_seed_e:
            r3_seed.append((ccx, ccy))
        else:
            r3_outer.append((ccx, ccy))

    return {
        "n_r1_total": int(len(r1_idx)),
        "r1_non_lat": r1_non_lat,
        "r1_ds": r1_ds,
        "r1_outer": r1_outer,
        "n_r3_total": int(len(r3_idx)),
        "r3_non_lat": r3_non_lat,
        "r3_seed": r3_seed,
        "r3_outer": r3_outer,
    }


def _build_seed_b_dag_data(fc: FabricContext, mctx: dict[str, object]) -> dict[str, object]:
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
    kisses: list[tuple[float, float]] = []
    for i in range(4):
        for j in range(i + 1, 4):
            c1, c2 = target_quad[i], target_quad[j]
            x1, y1, r1 = float(fc.ccx[c1]), float(fc.ccy[c1]), float(fc.ccr[c1])
            x2, y2 = float(fc.ccx[c2]), float(fc.ccy[c2])
            d = math.hypot(x2 - x1, y2 - y1)
            kisses.append((x1 + (x2 - x1) * (r1 / d), y1 + (y2 - y1) * (r1 / d)))
    return {
        "quad": target_quad,
        "l2_seeds": sorted(l2_seeds),
        "anc_pts": sorted(anc_pts),
        "anc_lines": sorted(anc_lines),
        "anc_circs": sorted(anc_circs),
        "kisses": kisses,
    }


def _build_hx18_split_buffers(fc: FabricContext, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Precompute registered ``half_x = 18.0`` Just-Lines & Just-Circles RGB buffers (< 1s)."""
    hy18 = 18.0 * h / w
    l_buf = np.zeros((h, w), dtype=np.float32)
    c_buf = np.zeros((h, w), dtype=np.float32)
    accum_lines(l_buf, fc.la, fc.lb, fc.lc, xmin=-18.0, xmax=18.0, ymin=-hy18, ymax=hy18)
    accum_circles_fast(c_buf, fc.ccx, fc.ccy, fc.ccr, xmin=-18.0, xmax=18.0, ymin=-hy18, ymax=hy18)
    # Boost contrast slightly on registered hx=18.0 elemental split buffers
    rgb_l = render_c99_elemental_hx18(fc, {}, "lines_only", w, h, l_buf=l_buf)
    rgb_c = render_c99_elemental_hx18(fc, {}, "circles_only", w, h, c_buf=c_buf)
    rgb_l = np.clip((rgb_l - 5.0) * 1.18 + 5.0, 0.0, 255.0)
    rgb_c = np.clip((rgb_c - 5.0) * 1.18 + 5.0, 0.0, 255.0)
    return rgb_l.astype(np.uint8), rgb_c.astype(np.uint8)


def _load_or_build_pc_points_rgb(w: int, h: int, *, allow_build: bool) -> np.ndarray | None:
    """Optionally load cached 1.747B point cloud ``buf_hx18`` without running in smoke mode."""
    pc_path = _COMMON_DIR / f"cache_point_cloud_{w}x{h}.npz"
    if not pc_path.is_file():
        if not allow_build:
            return None
        # Build in a clean multi-core subprocess to avoid libgomp-after-fork deadlock
        code = (
            f"import sys; sys.path.insert(0, {str(_COMMON_DIR)!r}); "
            f"from fabric_render import ensure_point_cloud_cache; "
            f"ensure_point_cloud_cache(w={w}, h={h})"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
    if not pc_path.is_file():
        return None
    with np.load(pc_path) as z:
        buf_hx18 = np.asarray(z["buf_hx18"], dtype=np.float32)
    pts_rgb = render_c99_elemental_hx18(
        get_fabric_context(), {"buf_hx18": buf_hx18}, "points_only", w, h
    )
    return pts_rgb.astype(np.uint8)


# ---------------------------------------------------------------------------
# Worker State
# ---------------------------------------------------------------------------

_W: dict[str, object] = {}


def _init_worker(
    w: int,
    h: int,
    mj_cache: dict[str, Image.Image],
    mctx_plain: dict[str, object],
    flower_data: dict[str, object],
    x4_cache: dict[str, object] | None,
    rosette_cache: dict[str, object] | None,
    q8_cache: dict[str, object] | None,
    tsum: dict[str, object],
    dag_data: dict[str, object],
    hx18_lines_rgb: np.ndarray | None,
    hx18_circs_rgb: np.ndarray | None,
    hx18_pts_rgb: np.ndarray | None,
) -> None:
    if _W:
        return
    fc = get_fabric_context()
    _W.update(
        {
            "w": w,
            "h": h,
            "s": w / 1280.0,
            "fc": fc,
            "mj": mj_cache,
            "mctx": mctx_plain,
            "flower": flower_data,
            "x4": x4_cache,
            "rosette": rosette_cache,
            "q8": q8_cache,
            "tsum": tsum,
            "dag": dag_data,
            "hx18_l": hx18_lines_rgb,
            "hx18_c": hx18_circs_rgb,
            "hx18_p": hx18_pts_rgb,
        }
    )


def _strip_sympy_mctx(mctx: dict[str, object]) -> dict[str, object]:
    """Return picklable numeric-only slice of L1/L2 model context."""
    return {
        "l1_pts": mctx["l1_pts"],
        "l1_lines": mctx["l1_lines"],
        "l1_circs": mctx["l1_circs"],
        "l2_xy": mctx["l2_xy"],
        "l2_lines_xy": mctx["l2_lines_xy"],
        "l2_circs_xy": mctx["l2_circs_xy"],
    }


def _apply_caustic_dots(
    base_rgb_img: Image.Image,
    fc: FabricContext,
    cx: float,
    cy: float,
    hx: float,
    w: int,
    h: int,
    *,
    line_mask: np.ndarray | None = None,
    circle_mask: np.ndarray | None = None,
    min_hits: float = 4.0,
    dot_strength: float = 1.0,
) -> Image.Image:
    """Apply native C99 moat-separated white intersection dots over a C99 RGB image."""
    if dot_strength <= 0.02:
        return base_rgb_img
    star_ss, _hits = accum_box_intersections_ss(
        fc, cx, cy, hx, w, h, ss=2, line_mask=line_mask, circle_mask=circle_mask
    )
    arr = np.asarray(base_rgb_img, dtype=np.float32)
    s = w / 1280.0
    out_rgb, _kept = apply_c99_separated_dots(
        arr,
        star_ss,
        min_hits=min_hits,
        r_base=0.95 + 0.35 * (s - 1.0),
        r_gain=0.35 + 0.12 * (s - 1.0),
        w_moat=0.95 + 0.25 * (s - 1.0),
        nms_r=max(3, int(round(3 * s))),
        moat_strength=0.90,
    )
    if dot_strength < 0.995:
        out_rgb = arr * (1.0 - dot_strength) + out_rgb * dot_strength
    return Image.fromarray(np.clip(out_rgb, 0.0, 255.0).astype(np.uint8), mode="RGB")


def _render_c99_buf_rgb(
    fc: FabricContext,
    cx: float,
    cy: float,
    hx: float,
    w: int,
    h: int,
    *,
    line_mask_a: np.ndarray | None = None,
    circle_mask_a: np.ndarray | None = None,
    line_mask_b: np.ndarray | None = None,
    circle_mask_b: np.ndarray | None = None,
    rgb_a: tuple[float, float, float] = (56.0, 206.0, 248.0),
    rgb_b: tuple[float, float, float] = (236.0, 86.0, 252.0),
    single_hue: str | None = None,
    gamma_a: float = 1.55,
    gamma_b: float = 1.58,
    floor_pct: float = 14.0,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
) -> Image.Image:
    """Native C99 dual-hue/single-hue HDR raster with zero Pillow overlay overhead."""
    hy = hx * h / w
    xmin, xmax = cx - hx, cx + hx
    ymin, ymax = cy - hy, cy + hy
    buf_a = np.zeros((h, w), dtype=np.float32)
    if line_mask_a is not None and np.any(line_mask_a):
        accum_lines(
            buf_a,
            fc.la[line_mask_a],
            fc.lb[line_mask_a],
            fc.lc[line_mask_a],
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
        )
    if circle_mask_a is not None and np.any(circle_mask_a):
        accum_circles_fast(
            buf_a,
            fc.ccx[circle_mask_a],
            fc.ccy[circle_mask_a],
            fc.ccr[circle_mask_a],
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
        )
    has_b = (line_mask_b is not None and np.any(line_mask_b)) or (
        circle_mask_b is not None and np.any(circle_mask_b)
    )
    if has_b:
        buf_b = np.zeros((h, w), dtype=np.float32)
        if line_mask_b is not None and np.any(line_mask_b):
            accum_lines(
                buf_b,
                fc.la[line_mask_b],
                fc.lb[line_mask_b],
                fc.lc[line_mask_b],
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
            )
        if circle_mask_b is not None and np.any(circle_mask_b):
            accum_circles_fast(
                buf_b,
                fc.ccx[circle_mask_b],
                fc.ccy[circle_mask_b],
                fc.ccr[circle_mask_b],
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
            )
        return _tone_map_dual_hue(
            buf_a,
            buf_b,
            rgb_a,
            rgb_b,
            gamma_a=gamma_a,
            gamma_b=gamma_b,
            floor_pct=floor_pct,
            weight_a=weight_a,
            weight_b=weight_b,
        )
    hue = "magenta" if single_hue == "magenta" else "cyan"
    return _tone_map_single(buf_a, hue, gamma=gamma_a, floor_pct=floor_pct, weight=weight_a)


def _dim_rgb(im: Image.Image, factor: float) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32) * factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


# ---------------------------------------------------------------------------
# Act 1: Zero-Text X4 6,100x Hook, L1 Vesica (2/7), L2 Seed (5/7)
# ---------------------------------------------------------------------------


def _act1_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    mctx: dict[str, object] = _W["mctx"]  # type: ignore[assignment]
    x4_cache: dict[str, object] = _W["x4"]  # type: ignore[assignment]

    t = fi / FPS
    c1 = _find_cue(act, "HOOK_X4_SODDY_6100X")
    c2 = _find_cue(act, "L1_VESICA_TWO_SEVENTH")
    c3 = _find_cue(act, "L2_SEED_FIVE_SEVENTH")

    # Cue 1: 100% Zero-Text 6,100x Soddy Kiss X4 microscope
    if t < c2[0]:
        u = _cue_u(t, c1)
        if u < 0.72:
            hx = _log_lerp(0.0036, 0.0022, smoothstep(u / 0.72))
        else:
            hx = _log_lerp(0.0022, 0.00192, smoothstep((u - 0.72) / 0.28))
        l_p = smoothstep(u / 0.22)
        c_p = smoothstep((u - 0.04) / 0.24)
        pt_a = smoothstep((u - 0.26) / 0.22)
        hi_a = int(round(248 * smoothstep((u - 0.34) / 0.20)))
        hi_c = (
            [
                (12, (*EXPLORER_TEAL, min(240, hi_a)), 2.2),
                (404, (*EXPLORER_GOLD, hi_a), 2.2),
            ]
            if hi_a > 4
            else None
        )
        im = _render_cached_microscope(
            fc,
            x4_cache,
            _X4,
            0.0,
            hx,
            w,
            h,
            ss=2,
            line_rgba=(76, 201, 240, 122),
            circle_rgba=(232, 121, 249, 132),
            line_w_720=1.25,
            circle_w_720=1.35,
            hi_circles=hi_c,
            line_progress=l_p,
            circle_progress=c_p,
            point_alpha=pt_a,
            dot_radii_720=(1.65, 2.55, 3.45),
            axis_guides=(True, False),
            beacons=[(_X4, 0.0, "", EXPLORER_GOLD, (0.0, 0.0))],
            beacon_r_720=3.5,
        )
        return im.tobytes()

    # Cue 2: Real Level-1 Vesica Piscis (2/7 Seed of Life)
    if t < c3[0]:
        u = _cue_u(t, c2)
        l1_pts: dict[str, tuple[float, float]] = mctx["l1_pts"]  # type: ignore[assignment]
        l1_lines: list[tuple[tuple[float, float], tuple[float, float]]] = mctx["l1_lines"]  # type: ignore[assignment]
        l1_circs: list[tuple[float, float, float]] = mctx["l1_circs"]  # type: ignore[assignment]
        cx = _lerp(-0.25, -0.80, smoothstep(u / 0.65))
        hx = _log_lerp(2.55, 3.25, smoothstep(u))
        cv = ExplorerCanvas(w, h, ss=2)

        slot_a = int(round(170 * smoothstep((u - 0.42) / 0.25)))
        if slot_a > 4:
            for k in range(1, 6):
                tx = -0.5 + math.cos(k * math.pi / 3.0)
                ty = math.sin(k * math.pi / 3.0)
                _draw_dashed_circle(
                    cv,
                    (tx, ty),
                    1.0,
                    cx,
                    0.0,
                    hx,
                    color=GRAY_CIRC,
                    alpha=slot_a,
                    width_px=1.5,
                    n_dashes=24,
                )

        lp = smoothstep(u / 0.22)
        for p1, p2 in l1_lines:
            cv.draw_ray_line(
                p1,
                p2,
                lp,
                cx,
                0.0,
                hx,
                color=EXPLORER_LINE,
                alpha=218,
                width_px=1.8,
                tip_glow=lp < 0.99,
            )

        for idx, (ccx, ccy, cr) in enumerate(l1_circs):
            cp = smoothstep((u - 0.14 - idx * 0.12) / 0.24)
            r_pt = (ccx + cr, ccy) if ccx < 0.0 else (ccx - cr, ccy)
            cv.draw_ccw_circle(
                (ccx, ccy),
                r_pt,
                cp,
                cx,
                0.0,
                hx,
                color=EXPLORER_CIRCLE,
                alpha=245,
                width_px=2.3,
                tip_glow=cp < 0.99,
            )

        pt_a = int(round(255 * smoothstep((u - 0.34) / 0.18)))
        offs = {
            "A": (-16, 20),
            "B": (16, 20),
            "C": (-18, -18),
            "D": (18, -18),
            "E": (0, 26),
            "F": (0, -26),
        }
        if pt_a > 4:
            for pid in ("C", "D", "E", "F"):
                px, py = l1_pts[pid]
                cv.draw_point(
                    px, py, cx, 0.0, hx, radius_px=PT_R_720, ring_px=PT_RING_720, alpha=pt_a
                )
                cv.draw_label(
                    px,
                    py,
                    pid,
                    cx,
                    0.0,
                    hx,
                    offset_px=offs[pid],
                    size_px=19,
                    color=EXPLORER_WHITE,
                    alpha=pt_a,
                )
        for sid in ("A", "B"):
            px, py = l1_pts[sid]
            cv.draw_point(
                px, py, cx, 0.0, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
            )
            cv.draw_label(
                px, py, sid, cx, 0.0, hx, offset_px=offs[sid], size_px=19, color=EXPLORER_SEED
            )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.14)
        draw_tv_overlay(
            im, title="The Vesica Seed", kicker="LEVEL 1  ·  ORIENTATION", title_alpha=hud_a
        )
        draw_left_tally(
            im,
            points=len(l1_pts),
            lines=len(l1_lines),
            circles=len(l1_circs),
            alpha=hud_a,
            extras=[("SEED OF LIFE", "2 / 7", EXPLORER_GOLD)],
        )
        return im.tobytes()

    # Cue 3: Real Level-2 Orientation — 5/7 Incomplete Seed, 18 Tangencies, 0 3-/4-Kisses
    u = _cue_u(t, c3)
    l2_xy: dict[str, tuple[float, float]] = mctx["l2_xy"]  # type: ignore[assignment]
    l2_lines: L2LinesMap = mctx["l2_lines_xy"]  # type: ignore[assignment]
    l2_circs: L2CircsMap = mctx["l2_circs_xy"]  # type: ignore[assignment]
    cx = _lerp(-0.80, -1.28, smoothstep(u / 0.42))
    hx = _log_lerp(3.25, 5.25, smoothstep(u / 0.55)) * _lerp(
        1.0, 0.96, smoothstep((u - 0.55) / 0.45)
    )
    cv = ExplorerCanvas(w, h, ss=2)

    bg_a = int(round(140 * smoothstep(u / 0.25)))
    if bg_a > 4:
        for p1, p2 in l2_lines.values():
            cv.draw_ray_line(
                p1,
                p2,
                smoothstep(u / 0.30),
                cx,
                0.0,
                hx,
                color=GRAY_LINE,
                alpha=bg_a,
                width_px=1.0,
                tip_glow=False,
            )
        ca_bg = int(round(130 * smoothstep((u - 0.06) / 0.26)))
        for ccx, ccy, cr in l2_circs.values():
            if abs(cr - 1.0) >= 1e-8:
                cv.draw_circle_static(
                    (ccx, ccy), cr, cx, 0.0, hx, color=GRAY_CIRC, alpha=ca_bg, width_px=1.15
                )

    unit_list = [(ccx, ccy, cr) for ccx, ccy, cr in l2_circs.values() if abs(cr - 1.0) < 1e-8]
    for idx, (ccx, ccy, cr) in enumerate(unit_list):
        cp = smoothstep((u - 0.14 - idx * 0.05) / 0.18)
        _draw_circle_sweep_partial(
            cv, (ccx, ccy), cr, cp, cx, 0.0, hx, color=EXPLORER_CIRCLE, alpha=238, width_px=2.1
        )

    missing_slots = [
        ("I", (-1.0, _FY), (-20, -20)),
        ("H", (-1.0, -_FY), (-20, 20)),
        ("R", (1.0, _FY), (20, -20)),
        ("P", (1.0, -_FY), (20, 20)),
    ]
    pulse = 0.78 + 0.22 * math.sin(2.0 * math.pi * (t - c3[0]) * 0.9)
    for idx, (pid, pt, off) in enumerate(missing_slots):
        sa = smoothstep((u - 0.42 - idx * 0.06) / 0.14)
        if sa > 0.02:
            _draw_dashed_circle(
                cv,
                pt,
                1.0,
                cx,
                0.0,
                hx,
                color=EXPLORER_CORAL,
                alpha=int(round(230 * sa * pulse)),
                width_px=1.9,
                n_dashes=26,
            )
            cv.draw_highlight_point(
                pt[0],
                pt[1],
                cx,
                0.0,
                hx,
                color=EXPLORER_CORAL,
                outer_radius_px=6.2,
                alpha=int(255 * sa),
            )
            cv.draw_point(
                pt[0],
                pt[1],
                cx,
                0.0,
                hx,
                radius_px=PT_R_720,
                ring_px=PT_RING_720,
                alpha=int(255 * sa),
            )
            cv.draw_label(
                pt[0],
                pt[1],
                pid,
                cx,
                0.0,
                hx,
                offset_px=off,
                size_px=19,
                color=EXPLORER_CORAL,
                alpha=int(255 * sa),
            )

    pa_l2 = int(round(205 * smoothstep((u - 0.16) / 0.20)))
    if pa_l2 > 4:
        for pid, (px, py) in l2_xy.items():
            if pid in ("A", "B"):
                continue
            cv.draw_point(px, py, cx, 0.0, hx, radius_px=1.9, ring_px=0.9, alpha=pa_l2)
    for sid, off in (("A", (-16, 22)), ("B", (16, 22))):
        px, py = l2_xy[sid]
        cv.draw_point(
            px, py, cx, 0.0, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
        )
        cv.draw_label(px, py, sid, cx, 0.0, hx, offset_px=off, size_px=19, color=EXPLORER_SEED)

    im = cv.finish().convert("RGB")
    hud_a = smoothstep(u / 0.12)
    draw_tv_overlay(
        im, title="Five of Seven Petals", kicker="LEVEL 2  ·  INCOMPLETE SEED", title_alpha=hud_a
    )
    extras: list[tuple[str, str, tuple[int, int, int]]] = []
    if u > 0.45:
        extras.append(("TANGENCIES", "18", EXPLORER_GOLD))
    if u > 0.68:
        extras.append(("3- / 4-KISSES", "0", EXPLORER_CORAL))
    draw_left_tally(
        im,
        points=len(l2_xy),
        lines=len(l2_lines),
        circles=len(l2_circs),
        alpha=hud_a,
        extras=extras or None,
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 2: Exact Flower of Life Reach (17/19 Unit, Missing 2 Petals, 16/19 Dual)
# ---------------------------------------------------------------------------


def _act2_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    mctx: dict[str, object] = _W["mctx"]  # type: ignore[assignment]
    fl: dict[str, object] = _W["flower"]  # type: ignore[assignment]

    t = fi / FPS
    c1 = _find_cue(act, "L3_FLOWER_OF_LIFE_17_19")
    c2 = _find_cue(act, "L3_MISSING_TWO_PETALS")
    c3 = _find_cue(act, "L3_DUAL_FLOWER_SQRT3")

    r1_non: list[tuple[float, float]] = fl["r1_non_lat"]  # type: ignore[assignment]
    r1_ds: list[tuple[float, float]] = fl["r1_ds"]  # type: ignore[assignment]
    r1_out: list[tuple[float, float]] = fl["r1_outer"]  # type: ignore[assignment]

    # Cue 1: 30/167 Unit Lattice -> 7/7 Double Seed -> 17/19 Flower of Life
    if t < c2[0]:
        u = _cue_u(t, c1)
        cx = _lerp(-1.45, -1.85, smoothstep(u))
        hx = _log_lerp(5.60, 6.32, smoothstep(u))
        cv = ExplorerCanvas(w, h, ss=2)

        non_a = int(round(68 * smoothstep(u / 0.25)))
        if non_a > 3:
            for ccx, ccy in r1_non:
                cv.draw_circle_static(
                    (ccx, ccy), 1.0, cx, 0.0, hx, color=GRAY_CIRC, alpha=non_a, width_px=0.9
                )

        n_out = len(r1_out)
        for idx, (ccx, ccy) in enumerate(r1_out):
            cp = smoothstep((u - 0.34 - 0.42 * (idx / max(1, n_out))) / 0.14)
            _draw_circle_sweep_partial(
                cv, (ccx, ccy), 1.0, cp, cx, 0.0, hx, color=EXPLORER_CIRCLE, alpha=198, width_px=1.6
            )

        n_ds = len(r1_ds)
        for idx, (ccx, ccy) in enumerate(r1_ds):
            cp = smoothstep((u - 0.08 - 0.28 * (idx / max(1, n_ds))) / 0.14)
            _draw_circle_sweep_partial(
                cv, (ccx, ccy), 1.0, cp, cx, 0.0, hx, color=EXPLORER_GOLD, alpha=238, width_px=2.05
            )

        pt_a = int(round(235 * smoothstep((u - 0.38) / 0.22)))
        if pt_a > 4:
            for ccx, ccy in r1_ds + r1_out:
                if abs(ccy) < 1e-8 and abs(abs(ccx) - 0.5) < 1e-8:
                    continue
                cv.draw_point(ccx, ccy, cx, 0.0, hx, radius_px=2.1, ring_px=1.0, alpha=pt_a)
        for sx, lbl, off in ((-0.5, "A", (-15, 20)), (0.5, "B", (15, 20))):
            cv.draw_point(
                sx, 0.0, cx, 0.0, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
            )
            cv.draw_label(sx, 0.0, lbl, cx, 0.0, hx, offset_px=off, size_px=18, color=EXPLORER_SEED)

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.12)
        draw_tv_overlay(
            im, title="Flower of Life Reach", kicker="LEVEL 3  ·  UNIT LATTICE", title_alpha=hud_a
        )
        n_unit_shown = min(30, int(round(30 * smoothstep((u - 0.06) / 0.72))))
        draw_left_tally(
            im,
            alpha=hud_a,
            custom_rows=[
                ("UNIT CIRCLES", f"{n_unit_shown} / {fl['n_r1_total']}", EXPLORER_CIRCLE),
                ("DOUBLE SEED", f"{len(r1_ds)} / 10", EXPLORER_GOLD),
                ("FLOWER REACH", "17 / 19", EXPLORER_TEAL),
            ],
            extras=[("SHELL 3 · SHELL 4", "25/37 · 29/61", EXPLORER_WHITE)],
            math_extra=("HEX LATTICE", mj["eisen"]),
        )
        return im.tobytes()

    # Cue 2: Two Missing Outer Petals & Four Isolated L2 Corners (M8, L7, K6, V4)
    if t < c3[0]:
        u = _cue_u(t, c2)
        l2_xy: dict[str, tuple[float, float]] = mctx["l2_xy"]  # type: ignore[assignment]
        cx = _lerp(-1.85, -1.45, smoothstep(u / 0.40))
        cy = _lerp(0.0, -0.22, smoothstep(u / 0.40))
        hx = _log_lerp(6.42, 6.85, smoothstep(u / 0.45)) * _lerp(
            1.0, 0.97, smoothstep((u - 0.45) / 0.55)
        )
        cv = ExplorerCanvas(w, h, ss=2)

        for ccx, ccy in r1_out:
            cv.draw_circle_static(
                (ccx, ccy), 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=102, width_px=1.25
            )
        for ccx, ccy in r1_ds:
            cv.draw_circle_static(
                (ccx, ccy), 1.0, cx, cy, hx, color=EXPLORER_GOLD, alpha=158, width_px=1.65
            )

        missing_petals = [(-2.0, _FY), (-2.0, -_FY), (2.0, _FY), (2.0, -_FY)]
        pulse = 0.78 + 0.22 * math.sin(2.0 * math.pi * (t - c2[0]) * 0.95)
        for idx, (mx, my) in enumerate(missing_petals):
            ma = smoothstep((u - 0.12 - idx * 0.06) / 0.16)
            if ma > 0.02:
                _draw_dashed_circle(
                    cv,
                    (mx, my),
                    1.0,
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_CORAL,
                    alpha=int(round(240 * ma * pulse)),
                    width_px=2.15,
                    n_dashes=26,
                )
                _draw_hollow_ring_marker(
                    cv, mx, my, cx, cy, hx, r_px=5.2, color=EXPLORER_CORAL, alpha=int(245 * ma)
                )

        corner_specs = [
            ("M8", (-28, 6)),
            ("L7", (-28, -14)),
            ("K6", (28, 6)),
            ("V4", (28, -14)),
        ]
        for idx, (pid, off) in enumerate(corner_specs):
            ka = smoothstep((u - 0.44 - idx * 0.07) / 0.14)
            if ka > 0.02:
                px, py = l2_xy[pid]
                _draw_diamond_marker(
                    cv, px, py, cx, cy, hx, r_px=7.2, color=EXPLORER_CORAL, alpha=int(245 * ka)
                )
                cv.draw_point(px, py, cx, cy, hx, radius_px=2.2, ring_px=1.0, alpha=int(255 * ka))
                cv.draw_label(
                    px,
                    py,
                    pid,
                    cx,
                    cy,
                    hx,
                    offset_px=off,
                    size_px=17,
                    color=EXPLORER_CORAL,
                    alpha=int(255 * ka),
                )

        for sx, lbl, off in ((-0.5, "A", (-15, 20)), (0.5, "B", (15, 20))):
            cv.draw_point(
                sx, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
            )
            cv.draw_label(sx, 0.0, lbl, cx, cy, hx, offset_px=off, size_px=17, color=EXPLORER_SEED)

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.12)
        draw_tv_overlay(
            im,
            title="Two Missing Petals",
            kicker="EXACT GAP  ·  LEVEL-2 BOUNDARY",
            title_alpha=hud_a,
        )
        draw_left_tally(
            im,
            alpha=hud_a,
            custom_rows=[
                ("MISSING / SEED", "2", EXPLORER_CORAL),
                ("ISOLATED L2", "4", EXPLORER_CORAL),
                ("L2 LATTICE", "34 − 4 = 30", EXPLORER_GOLD),
            ],
            math_extra=("ABSENT CENTERS", mj["gap"]),
        )
        return im.tobytes()

    # Cue 3: 30-deg Rotated r = sqrt(3) Dual Flower (16/19, 20 of 157)
    u = _cue_u(t, c3)
    r3_non: list[tuple[float, float]] = fl["r3_non_lat"]  # type: ignore[assignment]
    r3_seed: list[tuple[float, float]] = fl["r3_seed"]  # type: ignore[assignment]
    r3_out: list[tuple[float, float]] = fl["r3_outer"]  # type: ignore[assignment]
    cx = _lerp(-1.55, -2.20, smoothstep(u / 0.50))
    cy = _lerp(-0.35, 0.0, smoothstep(u / 0.45))
    hx = _log_lerp(6.40, 8.48, smoothstep(u / 0.65))
    cv = ExplorerCanvas(w, h, ss=2)

    non_a = int(round(62 * smoothstep(u / 0.25)))
    if non_a > 3:
        for ccx, ccy in r3_non:
            cv.draw_circle_static(
                (ccx, ccy), SQRT3, cx, cy, hx, color=GRAY_CIRC, alpha=non_a, width_px=0.85
            )

    for idx, (ccx, ccy) in enumerate(r3_out):
        cp = smoothstep((u - 0.30 - 0.34 * (idx / max(1, len(r3_out)))) / 0.14)
        _draw_circle_sweep_partial(
            cv, (ccx, ccy), SQRT3, cp, cx, cy, hx, color=EXPLORER_TEAL, alpha=168, width_px=1.45
        )
    for idx, (ccx, ccy) in enumerate(r3_seed):
        cp = smoothstep((u - 0.08 - 0.28 * (idx / max(1, len(r3_seed)))) / 0.14)
        _draw_circle_sweep_partial(
            cv, (ccx, ccy), SQRT3, cp, cx, cy, hx, color=EXPLORER_GOLD, alpha=218, width_px=1.8
        )

    dual_missing = [
        (-1.5, 2.0 * SQRT3),
        (0.0, 2.5 * SQRT3),
        (1.5, 2.0 * SQRT3),
        (-1.5, -2.0 * SQRT3),
        (0.0, -2.5 * SQRT3),
        (1.5, -2.0 * SQRT3),
    ]
    ma_d = smoothstep((u - 0.56) / 0.20)
    if ma_d > 0.02:
        pulse = 0.80 + 0.20 * math.sin(2.0 * math.pi * (t - c3[0]) * 0.9)
        for mx, my in dual_missing:
            _draw_dashed_circle(
                cv,
                (mx, my),
                SQRT3,
                cx,
                cy,
                hx,
                color=EXPLORER_CORAL,
                alpha=int(round(180 * ma_d * pulse)),
                width_px=1.5,
                n_dashes=28,
            )

    pt_a = int(round(215 * smoothstep((u - 0.36) / 0.20)))
    if pt_a > 4:
        for ccx, ccy in r3_seed + r3_out:
            cv.draw_point(ccx, ccy, cx, cy, hx, radius_px=2.0, ring_px=0.9, alpha=pt_a)
    for py_pk, lbl, off in ((_FY, "F", (14, -14)), (-_FY, "E", (14, 16))):
        cv.draw_highlight_point(0.0, py_pk, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=6.4)
        cv.draw_point(0.0, py_pk, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
        cv.draw_label(0.0, py_pk, lbl, cx, cy, hx, offset_px=off, size_px=17, color=EXPLORER_GOLD)
    for sx in (-0.5, 0.5):
        cv.draw_point(
            sx, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
        )

    im = cv.finish().convert("RGB")
    hud_a = smoothstep(u / 0.12)
    draw_tv_overlay(
        im,
        title="The Dual Flower",
        kicker="30° ROTATED  ·  VESICA PEAKS E, F",
        title_alpha=hud_a,
    )
    draw_left_tally(
        im,
        alpha=hud_a,
        custom_rows=[
            ("DUAL LATTICE", f"{len(r3_seed) + len(r3_out)} / {fl['n_r3_total']}", EXPLORER_TEAL),
            ("DUAL REACH", "16 / 19", EXPLORER_GOLD),
            ("MISSING / PEAK", "3", EXPLORER_CORAL),
        ],
        math_extra=("DUAL RADIUS", mj["r3"]),
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 3: Universal 202-Circle Rosette Law (600x F) + 1:1 Circles vs Lines Split
# ---------------------------------------------------------------------------


def _render_rosette_f_subframe(
    fc: FabricContext, rc: dict[str, object], u_r: float, w: int, h: int
) -> Image.Image:
    hx = _log_lerp(0.062, 0.0225, smoothstep(u_r / 0.72)) * _lerp(
        1.0, 0.88, smoothstep((u_r - 0.72) / 0.28)
    )
    l_p = smoothstep((u_r - 0.10) / 0.35)
    c_p = smoothstep(u_r / 0.30)
    im = _render_cached_microscope(
        fc,
        rc,
        -0.0058,
        _FY,
        hx,
        w,
        h,
        ss=2,
        line_rgba=(76, 201, 240, 122),
        circle_rgba=(232, 121, 249, 144),
        line_w_720=0.95,
        circle_w_720=1.22,
        line_progress=l_p,
        circle_progress=c_p,
        point_alpha=0.0,
        beacons=[(0.0, _FY, "F", EXPLORER_WHITE, (20.0, -26.0))],
        beacon_r_720=3.8,
        beacon_font_720=21.0,
    )
    draw_tv_overlay(
        im,
        title="Universal Rosette Law",
        kicker="600× MICROSCOPE  ·  ALL 203 L2 HUBS",
        title_alpha=smoothstep(u_r / 0.16),
    )
    draw_left_tally(
        im,
        alpha=smoothstep(u_r / 0.18),
        custom_rows=[
            ("CIRCLES / HUB", f"{rc['n_f202']}", EXPLORER_CIRCLE),
            ("MIN TO MAX SPREAD", "0", EXPLORER_GOLD),
        ],
        extras=[
            ("LINES: Q8 · F · B", "87 · 109 · 129", EXPLORER_LINE),
            ("LINES: W · L2", "181 · 186", EXPLORER_TEAL),
        ],
    )
    return im


def _render_hx18_split_frame(
    rgb_l: np.ndarray,
    rgb_c: np.ndarray,
    rgb_p: np.ndarray | None,
    u_s: float,
    w: int,
    h: int,
) -> Image.Image:
    """1:1 Just Circles (r=13.5 hard cliff) vs Just Lines (full hx=18.0 horizon) wipe."""
    s = w / 1280.0
    # Smoothly sweep the split divider across the horizon so viewer inspects both fields
    if u_s < 0.35:
        split_frac = _lerp(0.28, 0.62, smoothstep(u_s / 0.35))
    elif u_s < 0.72:
        split_frac = _lerp(0.62, 0.44, smoothstep((u_s - 0.35) / 0.37))
    else:
        split_frac = _lerp(0.44, 0.50, smoothstep((u_s - 0.72) / 0.28))

    sx = int(round(w * split_frac))
    sx = max(2, min(w - 2, sx))
    comp = np.empty_like(rgb_c)
    comp[:, :sx, :] = rgb_c[:, :sx, :]
    comp[:, sx:, :] = rgb_l[:, sx:, :]
    # Optional subtle white point-cloud dusting if precomputed 1.747B cache is available
    if rgb_p is not None:
        comp = np.maximum(comp, (rgb_p.astype(np.float32) * 0.28).astype(np.uint8))

    im = Image.fromarray(comp, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")

    # Crisp gold r = 13.5 hard-cliff ring (exact circle outer bound in hx = 18.0 viewport)
    r_px = (13.5 / 36.0) * w
    cx_p, cy_p = w * 0.5, h * 0.5
    n_dash = 72
    step = (2.0 * math.pi) / n_dash
    wd_r = max(2, int(round(2.4 * s)))
    for i in range(n_dash):
        t0 = i * step
        t1 = t0 + step * 0.58
        pts = [
            (
                cx_p + r_px * math.cos(t0 + (t1 - t0) * k / 4.0),
                cy_p + r_px * math.sin(t0 + (t1 - t0) * k / 4.0),
            )
            for k in range(5)
        ]
        od.line(pts, fill=(*EXPLORER_GOLD, 240), width=wd_r, joint="curve")

    # Razor-thin vertical split hairline
    wd_div = max(2, int(round(2.0 * s)))
    od.line([(sx, 0), (sx, h)], fill=(*BG_RGB, 240), width=wd_div + max(2, int(round(3 * s))))
    od.line([(sx, 0), (sx, h)], fill=(*EXPLORER_GOLD, 245), width=wd_div)

    # Clean floating side labels strictly above bottom 18% safe zone
    f_lbl = _load_font(max(12, int(round(16 * s))), bold=True)
    f_sub = _load_font(max(11, int(round(13 * s))), bold=True)
    y_lbl = _safe_bot_y(w) - int(round(58 * s))
    sw_h = max(2, int(round(3.0 * s)))
    od.text(
        (int(round(48 * s)), y_lbl),
        "JUST CIRCLES  ·  32,719",
        fill=(*EXPLORER_CIRCLE, 255),
        font=f_lbl,
        stroke_width=sw_h,
        stroke_fill=(*BG_RGB, 245),
    )
    od.text(
        (int(round(48 * s)), y_lbl + int(round(22 * s))),
        "HARD CLIFF AT r = 13.5",
        fill=(*EXPLORER_GOLD, 245),
        font=f_sub,
        stroke_width=sw_h,
        stroke_fill=(*BG_RGB, 245),
    )

    rt_main = "JUST LINES  ·  17,562"
    rt_sub = "FULL HORIZON (hx = 18.0)"
    wm = od.textlength(rt_main, font=f_lbl)
    ws = od.textlength(rt_sub, font=f_sub)
    od.text(
        (w - int(round(48 * s)) - wm, y_lbl),
        rt_main,
        fill=(*EXPLORER_LINE, 255),
        font=f_lbl,
        stroke_width=sw_h,
        stroke_fill=(*BG_RGB, 245),
    )
    od.text(
        (w - int(round(48 * s)) - ws, y_lbl + int(round(22 * s))),
        rt_sub,
        fill=(*EXPLORER_WHITE, 235),
        font=f_sub,
        stroke_width=sw_h,
        stroke_fill=(*BG_RGB, 245),
    )

    out = Image.alpha_composite(im, ov).convert("RGB")
    draw_tv_overlay(
        out,
        title="Bounded Circles vs. Infinite Lines",
        kicker="1:1 FULL HORIZON  ·  hx = 18.0",
        title_alpha=smoothstep(u_s / 0.16),
    )
    return out


def _act3_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    rc: dict[str, object] = _W["rosette"]  # type: ignore[assignment]
    rgb_l: np.ndarray = _W["hx18_l"]  # type: ignore[assignment]
    rgb_c: np.ndarray = _W["hx18_c"]  # type: ignore[assignment]
    rgb_p: np.ndarray | None = _W["hx18_p"]  # type: ignore[assignment]

    t = fi / FPS
    c1 = _find_cue(act, "ROSETTE_F_600X")
    u = _cue_u(t, c1)

    # First 54%: 600x Rosette at F; then cross-fade into 1:1 Circles vs Lines split
    fade_start, fade_end = 0.54, 0.62
    if u <= fade_start:
        return _render_rosette_f_subframe(fc, rc, u / fade_end, w, h).tobytes()
    if u >= fade_end:
        return _render_hx18_split_frame(
            rgb_l, rgb_c, rgb_p, (u - fade_start) / (1.0 - fade_start), w, h
        ).tobytes()
    a_r = _render_rosette_f_subframe(fc, rc, u / fade_end, w, h)
    a_s = _render_hx18_split_frame(rgb_l, rgb_c, rgb_p, (u - fade_start) / (1.0 - fade_start), w, h)
    alpha = smoothstep((u - fade_start) / (fade_end - fade_start))
    return Image.blend(a_r, a_s, alpha).tobytes()


# ---------------------------------------------------------------------------
# Act 4: Coaxial Weave (+ C99 Moat-Separated Dots), Q8 123x, Q8 18,000x
# ---------------------------------------------------------------------------


def _act4_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    q8_cache: dict[str, object] = _W["q8"]  # type: ignore[assignment]

    t = fi / FPS
    c1 = _find_cue(act, "COAXIAL_WEAVE_66_ARCHES")
    c2 = _find_cue(act, "Q8_HORN_ANGLES_123X")
    c3 = _find_cue(act, "Q8_INNER_DIAMOND_18000X")

    # Cue 1: Coaxial Weave (1,277 x-centered cyan, 1,163 y-centered magenta, 66 gold arches)
    # Enhanced with native C99 moat-separated white intersection dots!
    if t < c2[0]:
        u = _cue_u(t, c1)
        mx_c = fc.masks["x_centered_c"]
        my_c = fc.masks["y_centered_c"]
        tx_c = fc.masks["axis_tangent_c"]
        tang_ids = np.where(tx_c)[0]
        cx = _lerp(-0.22, -0.16, smoothstep(u))
        cy = SQRT3 * 0.25
        hx = _log_lerp(1.16, 0.96, smoothstep(u))
        wa = smoothstep(u / 0.26)
        wb = smoothstep((u - 0.14) / 0.28)
        base = _render_c99_buf_rgb(
            fc,
            cx,
            cy,
            hx,
            w,
            h,
            circle_mask_a=mx_c,
            circle_mask_b=my_c,
            rgb_a=(56.0, 206.0, 248.0),
            rgb_b=(236.0, 86.0, 252.0),
            gamma_a=1.12,
            gamma_b=1.14,
            floor_pct=5.0,
            weight_a=wa,
            weight_b=wb,
        )
        # Native C99 moat-separated white intersection dots on coaxial circle caustics
        dot_s = smoothstep((u - 0.34) / 0.22)
        if dot_s > 0.02:
            zero_l = np.zeros(len(fc.la), dtype=bool)
            base = _apply_caustic_dots(
                base,
                fc,
                cx,
                cy,
                hx,
                w,
                h,
                line_mask=zero_l,
                circle_mask=(mx_c | my_c),
                min_hits=2.5,
                dot_strength=dot_s,
            )

        gold_a = int(round(182 * smoothstep((u - 0.42) / 0.26)))
        ss = 2
        sw, sh = w * ss, h * ss
        scale_ss = (w / 1280.0) * ss
        hy = hx * h / w
        xmin, xmax, ymin, ymax = cx - hx, cx + hx, cy - hy, cy + hy
        ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov, "RGBA")
        if gold_a > 4:
            wd_g = max(1, int(round(1.05 * scale_ss)))
            for cid in tang_ids:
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
                    (*EXPLORER_GOLD, gold_a),
                    wd_g,
                )
        im = composite_explorer_over_rgb(base, ov.resize((w, h), Image.Resampling.LANCZOS))
        b_ov = ExplorerCanvas(w, h, ss=2, transparent=True)
        for bx, by, lbl, col, off in (
            (-0.5, 0.0, "A", EXPLORER_SEED, (-20, -24)),
            (0.5, 0.0, "B", EXPLORER_SEED, (12, -24)),
            (0.0, _FY, "F", EXPLORER_WHITE, (12, -24)),
        ):
            b_ov.draw_point(bx, by, cx, cy, hx, radius_px=2.2, ring_px=1.0, fill_color=col)
            b_ov.draw_label(bx, by, lbl, cx, cy, hx, offset_px=off, size_px=18, color=col)
        im = composite_explorer_over_rgb(im, b_ov.finish())

        hud_a = smoothstep(u / 0.14)
        draw_tv_overlay(
            im,
            title="Coaxial Arch Lattice",
            kicker="ORTHOGONAL AXES  ·  LEVEL 3",
            title_alpha=hud_a,
        )
        draw_left_tally(
            im,
            alpha=hud_a,
            custom_rows=[
                ("X-CENTERED", f"{int(mx_c.sum()):,}", EXPLORER_LINE),
                ("Y-CENTERED", f"{int(my_c.sum()):,}", EXPLORER_CIRCLE),
                ("TANGENT ARCHES", f"{len(tang_ids)}", EXPLORER_GOLD),
            ],
            extras=[("X-TAN  ·  Y-TAN", "28  ·  38", EXPLORER_GOLD)],
        )
        return im.tobytes()

    # Cue 2: Origin Q8 123x Horn-Angle Wings
    if t < c3[0]:
        u = _cue_u(t, c2)
        cx = _lerp(-0.028, -0.020, smoothstep(u))
        hx = _log_lerp(0.165, 0.108, smoothstep(u))
        hy = hx * h / w
        xmin, xmax, ymin, ymax = cx - hx, cx + hx, -hy, hy
        all_l = np.ones(len(fc.la), dtype=bool)
        all_c = np.ones(len(fc.ccx), dtype=bool)
        base = _dim_rgb(
            _render_c99_buf_rgb(
                fc,
                cx,
                0.0,
                hx,
                w,
                h,
                line_mask_a=all_l,
                circle_mask_b=all_c,
                rgb_a=(68.0, 198.0, 240.0),
                rgb_b=(228.0, 96.0, 248.0),
                gamma_a=1.78,
                gamma_b=1.80,
                floor_pct=14.0,
            ),
            0.52,
        )

        tx_orig = np.where((np.abs(np.abs(fc.ccy) - fc.ccr) < 1e-8) & (np.abs(fc.ccx) < 1e-8))[0]
        ty_orig = np.where((np.abs(np.abs(fc.ccx) - fc.ccr) < 1e-8) & (np.abs(fc.ccy) < 1e-8))[0]
        ox_orig = np.where((np.abs(fc.ccy) < 1e-8) & (np.abs(np.abs(fc.ccx) - fc.ccr) < 1e-8))[0]
        oy_orig = np.where((np.abs(fc.ccx) < 1e-8) & (np.abs(np.abs(fc.ccy) - fc.ccr) < 1e-8))[0]

        ss = 2
        sw, sh = w * ss, h * ss
        scale_ss = (w / 1280.0) * ss
        ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov, "RGBA")
        co_a = int(round(178 * smoothstep((u - 0.16) / 0.25)))
        tx_a = int(round(230 * smoothstep((u - 0.08) / 0.22)))
        ty_a = int(round(230 * smoothstep((u - 0.24) / 0.22)))
        if co_a > 4:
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
                    (*EXPLORER_CIRCLE, co_a),
                    max(1, int(round(1.0 * scale_ss))),
                )
        if tx_a > 4:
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
                    (*EXPLORER_GOLD, tx_a),
                    max(1, int(round(1.55 * scale_ss))),
                )
        if ty_a > 4:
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
                    (*EXPLORER_TEAL, ty_a),
                    max(1, int(round(1.55 * scale_ss))),
                )
        im = composite_explorer_over_rgb(base, ov.resize((w, h), Image.Resampling.LANCZOS))
        lbl_ov = ExplorerCanvas(w, h, ss=2, transparent=True)
        # Subtle coral clearance indicator around Q8
        cl_a = smoothstep((u - 0.50) / 0.20)
        if cl_a > 0.02:
            pulse = 0.8 + 0.2 * math.sin(2.0 * math.pi * (t - c2[0]) * 1.1)
            _draw_dashed_circle(
                lbl_ov,
                (0.0, 0.0),
                0.0085,
                cx,
                0.0,
                hx,
                color=EXPLORER_CORAL,
                alpha=int(round(210 * cl_a * pulse)),
                width_px=1.6,
                n_dashes=18,
            )
        lbl_ov.draw_point(0.0, 0.0, cx, 0.0, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720)
        lbl_ov.draw_label(
            0.0, 0.0, "Q8", cx, 0.0, hx, offset_px=(28, -28), size_px=19, color=EXPLORER_WHITE
        )
        im = composite_explorer_over_rgb(im, lbl_ov.finish())

        hud_a = smoothstep(u / 0.14)
        draw_tv_overlay(
            im,
            title="Origin Horn-Angle Wings",
            kicker="Q8 = (0, 0)  ·  123× VIEW",
            title_alpha=hud_a,
        )
        draw_left_tally(
            im,
            alpha=hud_a,
            custom_rows=[
                ("X-TAN · Y-CEN", f"{len(tx_orig)} · {len(oy_orig)}", EXPLORER_GOLD),
                ("Y-TAN · X-CEN", f"{len(ty_orig)} · {len(ox_orig)}", EXPLORER_TEAL),
                ("STRAY CIRCLES", "0", EXPLORER_CORAL),
            ],
            math_extra=("CLEARANCE ZONE", mj["vac"]),
        )
        return im.tobytes()

    # Cue 3: Origin Q8 18,000x Inner Diamond (L9104, L9266, L10509, L10658)
    u = _cue_u(t, c3)
    cx = -0.00018
    hx = _log_lerp(0.00145, 0.00075, smoothstep(u / 0.65)) * _lerp(
        1.0, 0.90, smoothstep((u - 0.65) / 0.35)
    )
    diamond_ids = [9104, 9266, 10509, 10658]
    hi_a = int(round(244 * smoothstep((u - 0.24) / 0.22)))
    hi_lines = [(lid, (*EXPLORER_GOLD, hi_a), 2.3) for lid in diamond_ids] if hi_a > 4 else None
    im = _render_cached_microscope(
        fc,
        q8_cache,
        cx,
        0.0,
        hx,
        w,
        h,
        ss=2,
        line_rgba=(76, 201, 240, 122),
        circle_rgba=(232, 121, 249, 134),
        line_w_720=1.25,
        circle_w_720=1.35,
        hi_lines=hi_lines,
        line_progress=smoothstep(u / 0.22),
        circle_progress=smoothstep((u - 0.04) / 0.22),
        point_alpha=smoothstep((u - 0.16) / 0.22),
        dot_radii_720=(1.6, 2.55, 3.45),
        axis_guides=(True, True),
        beacons=[(0.0, 0.0, "Q8", EXPLORER_WHITE, (18.0, -24.0))],
        beacon_r_720=3.5,
        beacon_font_720=20.0,
    )
    la = int(round(255 * smoothstep((u - 0.42) / 0.20)))
    if la > 4:
        lov = ExplorerCanvas(w, h, ss=2, transparent=True)
        x_int, y_int = 0.00013504, 0.00035721
        for lx, ly, txt, off in (
            (-x_int * 0.55, -y_int * 0.55, "L9104", (-48, 22)),
            (-x_int * 0.55, y_int * 0.55, "L9266", (-48, -22)),
            (x_int * 0.55, -y_int * 0.55, "L10509", (50, 22)),
            (x_int * 0.55, y_int * 0.55, "L10658", (50, -22)),
        ):
            lov.draw_label(
                lx, ly, txt, cx, 0.0, hx, offset_px=off, size_px=17, color=EXPLORER_GOLD, alpha=la
            )
        im = composite_explorer_over_rgb(im, lov.finish())

    stats: dict[str, int] = q8_cache["stats"]  # type: ignore[assignment]
    hud_a = smoothstep(u / 0.14)
    draw_tv_overlay(
        im,
        title="The Origin Diamond",
        kicker="Q8 = (0, 0)  ·  18,000× MICROSCOPE",
        title_alpha=hud_a,
    )
    draw_left_tally(
        im,
        alpha=hud_a,
        custom_rows=[
            ("CROSSINGS", f"{stats['unique_pts']:,}", EXPLORER_WHITE),
            ("GOLDEN", f"{stats['golden_pts']}", EXPLORER_GOLD),
        ],
        math_extra=("INNERMOST RAYS", mj["cuts"]),
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 5: 38,049 Kisses, Descartes K4 Quads, Seed B 4-Layer DAG, 73x Corridor
# ---------------------------------------------------------------------------


def _act5_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    mctx: dict[str, object] = _W["mctx"]  # type: ignore[assignment]
    tsum: dict[str, object] = _W["tsum"]  # type: ignore[assignment]
    dag: dict[str, object] = _W["dag"]  # type: ignore[assignment]

    t = fi / FPS
    c1 = _find_cue(act, "TANGENCY_HUBS_NETWORK")
    c2 = _find_cue(act, "DESCARTES_8_EXT_36_MIXED")
    c3 = _find_cue(act, "SEED_B_QUAD_DAG")
    c4 = _find_cue(act, "CORRIDOR_X4_TO_B_73X")

    all_c = np.ones(len(fc.ccx), dtype=bool)
    all_l = np.ones(len(fc.la), dtype=bool)

    # Cue 1: 38,049 Exact Kisses & Top Hubs (C5/C6: 164, C2/C9: 160, Max-4 Annulus)
    if t < c2[0]:
        u = _cue_u(t, c1)
        cx = _lerp(-1.15, -0.92, smoothstep(u))
        cy = _lerp(0.24, 0.32, smoothstep(u))
        hx = _log_lerp(5.20, 4.60, smoothstep(u))
        base = _dim_rgb(
            _render_c99_buf_rgb(
                fc,
                cx,
                cy,
                hx,
                w,
                h,
                circle_mask_a=all_c,
                single_hue="magenta",
                gamma_a=1.82,
                floor_pct=18.0,
            ),
            0.36,
        )
        cv = ExplorerCanvas(w, h, ss=2, transparent=True)
        hub_specs = [
            (5, EXPLORER_GOLD, "C5 · 164", (18, 22), 0.14),
            (6, EXPLORER_GOLD, "C6 · 164", (18, -22), 0.22),
            (2, EXPLORER_TEAL, "C2 · 160", (-30, 18), 0.34),
            (9, EXPLORER_TEAL, "C9 · 160", (30, 18), 0.42),
        ]
        for cid, col, lbl, off, t0 in hub_specs:
            ha = smoothstep((u - t0) / 0.16)
            if ha > 0.02:
                ccx, ccy, ccr = float(fc.ccx[cid]), float(fc.ccy[cid]), float(fc.ccr[cid])
                _draw_circle_sweep_partial(
                    cv,
                    (ccx, ccy),
                    ccr,
                    ha,
                    cx,
                    cy,
                    hx,
                    color=col,
                    alpha=int(240 * ha),
                    width_px=2.3,
                )
                cv.draw_highlight_point(
                    ccx, ccy, cx, cy, hx, color=col, outer_radius_px=6.2, alpha=int(255 * ha)
                )
                cv.draw_point(
                    ccx,
                    ccy,
                    cx,
                    cy,
                    hx,
                    radius_px=PT_R_720,
                    ring_px=PT_RING_720,
                    alpha=int(255 * ha),
                )
                cv.draw_label(
                    ccx,
                    ccy,
                    lbl,
                    cx,
                    cy,
                    hx,
                    offset_px=off,
                    size_px=15,
                    color=col,
                    alpha=int(255 * ha),
                )

        ann_a = smoothstep((u - 0.56) / 0.20)
        if ann_a > 0.02:
            ann: dict[str, object] = tsum["best_annulus"]  # type: ignore[assignment]
            for cid in (ann["outer"], ann["inner"]):
                _draw_dashed_circle(
                    cv,
                    (float(fc.ccx[int(cid)]), float(fc.ccy[int(cid)])),  # type: ignore[arg-type]
                    float(fc.ccr[int(cid)]),  # type: ignore[arg-type]
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_CORAL,
                    alpha=int(215 * ann_a),
                    width_px=1.6,
                    n_dashes=32,
                )
            for bid in ann["beads"]:  # type: ignore[union-attr]
                cv.draw_circle_static(
                    (float(fc.ccx[int(bid)]), float(fc.ccy[int(bid)])),
                    float(fc.ccr[int(bid)]),
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_CORAL,
                    alpha=int(208 * ann_a),
                    width_px=1.6,
                )

        for sx in (-0.5, 0.5):
            cv.draw_point(
                sx, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
            )
        im = composite_explorer_over_rgb(base, cv.finish())
        hud_a = smoothstep(u / 0.14)
        draw_tv_overlay(
            im,
            title="The Tangency Web",
            kicker="ALL 32,719 CIRCLES  ·  LEVEL 3",
            title_alpha=hud_a,
        )
        draw_left_tally(
            im,
            alpha=hud_a,
            custom_rows=[
                ("EXACT KISSES", f"{int(tsum['n_total_edges']):,}", EXPLORER_GOLD),  # type: ignore[arg-type]
                ("CONNECTED", f"{int(tsum['n_connected_circles']):,}", EXPLORER_WHITE),  # type: ignore[arg-type]
                ("MAX BEADS", f"{tsum['max_annulus_beads']}", EXPLORER_CORAL),
            ],
            extras=[("STEINER RINGS", f"{tsum['n_closed_steiner_rings']}", EXPLORER_CORAL)],
        )
        return im.tobytes()

    # Cue 2: All 8 External Descartes K4 Quads + 36 Mixed Apollonian K4 Quads
    if t < c3[0]:
        u = _cue_u(t, c2)
        ext_quads: list[list[int]] = tsum["sample_ext_k4"]  # type: ignore[assignment]
        apoll_quads: list[list[int]] = tsum["sample_apoll_k4"]  # type: ignore[assignment]
        cx = _lerp(-1.26, -1.10, smoothstep(u))
        hx = _log_lerp(5.45, 5.02, smoothstep(u))
        base = _dim_rgb(
            _render_c99_buf_rgb(
                fc,
                cx,
                0.0,
                hx,
                w,
                h,
                circle_mask_a=all_c,
                single_hue="magenta",
                gamma_a=1.82,
                floor_pct=18.0,
            ),
            0.26,
        )
        cv = ExplorerCanvas(w, h, ss=2, transparent=True)
        mix_a = smoothstep((u - 0.52) / 0.24)
        if mix_a > 0.02:
            outer_mixed = {
                max(q, key=lambda c: float(fc.ccr[c]))
                for q in apoll_quads
                if float(fc.ccr[max(q, key=lambda c: float(fc.ccr[c]))]) < 4.9
            }
            for cid in sorted(outer_mixed):
                _draw_dashed_circle(
                    cv,
                    (float(fc.ccx[cid]), float(fc.ccy[cid])),
                    float(fc.ccr[cid]),
                    cx,
                    0.0,
                    hx,
                    color=VIOLET_DAG,
                    alpha=int(158 * mix_a),
                    width_px=1.35,
                    n_dashes=36,
                )

        seen_big: set[int] = set()
        soddy_ids: set[int] = set()
        for q in ext_quads:
            for cid in q:
                if float(fc.ccr[cid]) < 0.5:
                    soddy_ids.add(cid)
                else:
                    seen_big.add(cid)
        big_list = sorted(seen_big)
        for idx, cid in enumerate(big_list):
            ba = smoothstep((u - 0.08 - 0.26 * (idx / max(1, len(big_list)))) / 0.14)
            _draw_circle_sweep_partial(
                cv,
                (float(fc.ccx[cid]), float(fc.ccy[cid])),
                float(fc.ccr[cid]),
                ba,
                cx,
                0.0,
                hx,
                color=EXPLORER_LINE,
                alpha=int(192 * ba),
                width_px=1.55,
            )
        _draw_l1_vesica_ghost(cv, cx, 0.0, hx, alpha=165, width_px=1.6)

        lbl_offs = {
            "A": (-22, -20),
            "B": (22, -20),
            "I": (-22, -22),
            "R": (22, -22),
            "H": (-22, 22),
            "P": (22, 22),
        }
        sod_a = smoothstep((u - 0.28) / 0.20)
        if sod_a > 0.02:
            for sid in sorted(soddy_ids):
                sx, sy, sr = float(fc.ccx[sid]), float(fc.ccy[sid]), float(fc.ccr[sid])
                pid = _match_l2_id(mctx, sx, sy) or f"C{sid}"
                is_seed = pid in ("A", "B")
                col = EXPLORER_GOLD if is_seed else EXPLORER_TEAL
                cv.draw_circle_static(
                    (sx, sy), sr, cx, 0.0, hx, color=col, alpha=int(245 * sod_a), width_px=2.3
                )
                cv.draw_highlight_point(
                    sx,
                    sy,
                    cx,
                    0.0,
                    hx,
                    color=col,
                    outer_radius_px=7.2 if is_seed else 6.4,
                    alpha=int(255 * sod_a),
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
                    0.0,
                    hx,
                    radius_px=SEED_R_720 if is_seed else PT_R_720,
                    ring_px=SEED_RING_720 if is_seed else PT_RING_720,
                    is_seed=is_seed,
                    alpha=int(255 * sod_a),
                )
                cv.draw_label(
                    sx,
                    sy,
                    pid,
                    cx,
                    0.0,
                    hx,
                    offset_px=lbl_offs.get(pid, (18, -18)),
                    size_px=17,
                    color=col,
                    alpha=int(255 * sod_a),
                )

        im = composite_explorer_over_rgb(base, cv.finish())
        hud_a = smoothstep(u / 0.14)
        draw_tv_overlay(
            im,
            title="Descartes–Soddy Quads",
            kicker="FOUR-CIRCLE KISSING CLUSTERS",
            title_alpha=hud_a,
        )
        draw_left_tally(
            im,
            alpha=hud_a,
            custom_rows=[
                ("EXTERNAL QUADS", f"{tsum['n_descartes_ext_k4']}", EXPLORER_GOLD),
                ("MIXED QUADS", f"{tsum['n_apollonian_mixed_k4']}", VIOLET_DAG),
            ],
            math_extra=("SODDY CORE", mj["r_in"]),
        )
        return im.tobytes()

    # Cue 3: Seed B Quad [C12, C404, C816, C821] — 4-Layer Recursive DAG
    if t < c4[0]:
        u = _cue_u(t, c3)
        l2_xy: dict[str, tuple[float, float]] = mctx["l2_xy"]  # type: ignore[assignment]
        l2_lines_xy: L2LinesMap = mctx["l2_lines_xy"]  # type: ignore[assignment]
        l2_circs_xy: L2CircsMap = mctx["l2_circs_xy"]  # type: ignore[assignment]
        anc_pts: list[str] = dag["anc_pts"]  # type: ignore[assignment]
        anc_lines: list[str] = dag["anc_lines"]  # type: ignore[assignment]
        anc_circs: list[str] = dag["anc_circs"]  # type: ignore[assignment]
        l2_seeds = set(dag["l2_seeds"])  # type: ignore[arg-type]
        kisses: list[tuple[float, float]] = dag["kisses"]  # type: ignore[assignment]

        cx = _lerp(-1.32, -1.16, smoothstep(u))
        hx = _log_lerp(5.60, 5.25, smoothstep(u))
        cv = ExplorerCanvas(w, h, ss=2)

        dag_a = int(round(88 * smoothstep(u / 0.24)))
        if dag_a > 3:
            for lid in anc_lines:
                p1, p2 = l2_lines_xy[lid]
                cv.draw_ray_line(
                    p1,
                    p2,
                    1.0,
                    cx,
                    0.0,
                    hx,
                    color=VIOLET_DAG,
                    alpha=dag_a,
                    width_px=1.0,
                    tip_glow=False,
                )
            for cid_l2 in anc_circs:
                if cid_l2 in {"( A B )", "( B A )"}:
                    continue
                ccx, ccy, ccr = l2_circs_xy[cid_l2]
                cv.draw_circle_static(
                    (ccx, ccy), ccr, cx, 0.0, hx, color=VIOLET_DAG, alpha=dag_a, width_px=1.0
                )

        _draw_l1_vesica_ghost(cv, cx, 0.0, hx, alpha=int(185 * smoothstep(u / 0.16)), width_px=1.7)

        for idx, (cid, col, wd, t0) in enumerate(
            (
                (12, EXPLORER_LINE, 2.2, 0.18),
                (816, EXPLORER_LINE, 2.2, 0.24),
                (821, EXPLORER_LINE, 2.2, 0.30),
                (404, EXPLORER_GOLD, 2.45, 0.40),
            )
        ):
            qa = smoothstep((u - t0) / 0.16)
            _draw_circle_sweep_partial(
                cv,
                (float(fc.ccx[cid]), float(fc.ccy[cid])),
                float(fc.ccr[cid]),
                qa,
                cx,
                0.0,
                hx,
                color=col,
                alpha=int(245 * qa),
                width_px=wd,
            )

        tri_a = smoothstep((u - 0.36) / 0.16)
        if tri_a > 0.02:
            tri_pts = [(float(fc.ccx[c]), float(fc.ccy[c])) for c in (12, 816, 821)]
            _draw_dashed_polygon(
                cv, tri_pts, cx, 0.0, hx, color=VIOLET_DAG, alpha=int(215 * tri_a), width_px=1.5
            )

        center_offs = {"C": (-20, -18), "B": (18, 18), "W2": (22, -16), "B3": (24, -16)}
        for pid in anc_pts:
            if pid in l2_seeds or pid in ("A", "B"):
                continue
            px, py = l2_xy[pid]
            cv.draw_highlight_point(
                px,
                py,
                cx,
                0.0,
                hx,
                color=VIOLET_DAG,
                alpha=int(165 * smoothstep(u / 0.24)),
                outer_radius_px=3.6,
            )
        for pid in center_offs:
            if pid in l2_xy:
                is_seed = pid == "B"
                cv.draw_highlight_point(
                    *l2_xy[pid],
                    cx,
                    0.0,
                    hx,
                    color=EXPLORER_GOLD if is_seed else EXPLORER_TEAL,
                    outer_radius_px=7.4 if is_seed else 6.4,
                )
        for pid in anc_pts:
            if pid in l2_seeds or pid in ("A", "B"):
                continue
            px, py = l2_xy[pid]
            cv.draw_point(
                px,
                py,
                cx,
                0.0,
                hx,
                radius_px=1.9,
                ring_px=0.9,
                alpha=int(230 * smoothstep(u / 0.24)),
            )

        cv.draw_point(
            *l2_xy["A"], cx, 0.0, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
        )
        cv.draw_label(
            *l2_xy["A"], "A", cx, 0.0, hx, offset_px=(-16, 18), size_px=17, color=EXPLORER_SEED
        )
        for pid, off in center_offs.items():
            if pid in l2_xy:
                is_seed = pid == "B"
                cv.draw_point(
                    *l2_xy[pid],
                    cx,
                    0.0,
                    hx,
                    radius_px=SEED_R_720 if is_seed else PT_R_720,
                    ring_px=SEED_RING_720 if is_seed else PT_RING_720,
                    is_seed=is_seed,
                )
                cv.draw_label(
                    *l2_xy[pid],
                    pid,
                    cx,
                    0.0,
                    hx,
                    offset_px=off,
                    size_px=18,
                    color=EXPLORER_SEED if is_seed else EXPLORER_TEAL,
                )

        t_offs = [(-18, -14), (0, -18), (0, 22), (18, -10), (18, 14), (24, 0)]
        for i, (kx, ky) in enumerate(kisses):
            ka = smoothstep((u - 0.50 - i * 0.04) / 0.12)
            if ka > 0.02:
                cv.draw_point(
                    kx,
                    ky,
                    cx,
                    0.0,
                    hx,
                    radius_px=PT_R_720 + 0.3,
                    ring_px=PT_RING_720,
                    alpha=int(255 * ka),
                )
                cv.draw_label(
                    kx,
                    ky,
                    f"T{i + 1}",
                    cx,
                    0.0,
                    hx,
                    offset_px=t_offs[i],
                    size_px=15,
                    color=EXPLORER_GOLD,
                    alpha=int(255 * ka),
                )

        im = cv.finish().convert("RGB")
        anc_summary = f"{len(anc_pts)}p · {len(anc_lines)}l · {len(anc_circs)}c"
        draw_left_element_panel(
            im,
            [
                {
                    "label": "[ C12, C404, C816, C821 ]",
                    "sub": "SEED B QUAD",
                    "accent": EXPLORER_GOLD,
                    "math_imgs": [mj["k_vec"], mj["desc"]],
                    "facts": [
                        ("CENTERS", "C · B · W2 · B3", EXPLORER_TEAL),
                        ("L2 ANCESTORS", anc_summary, VIOLET_DAG),
                    ],
                }
            ],
            alpha=smoothstep(u / 0.16),
            y_top_720=44,
        )
        return im.tobytes()

    # Cue 4: 73x X4 <-> B Wave Corridor Interferometer + Native C99 Moat-Separated Dots
    u = _cue_u(t, c4)
    cx = _lerp(0.24, 0.295, smoothstep(u / 0.68))
    hx = _log_lerp(0.175, 0.238, smoothstep(u / 0.72)) * _lerp(
        1.0, 0.96, smoothstep((u - 0.72) / 0.28)
    )
    base = _render_c99_buf_rgb(
        fc,
        cx,
        0.0,
        hx,
        w,
        h,
        line_mask_a=all_l,
        circle_mask_b=all_c,
        rgb_a=(68.0, 198.0, 240.0),
        rgb_b=(228.0, 96.0, 248.0),
        gamma_a=1.56,
        gamma_b=1.58,
        floor_pct=12.0,
    )
    # Native C99 moat-separated white intersection dots along the mesoscopic wave corridor
    dot_s = smoothstep((u - 0.12) / 0.24)
    base = _apply_caustic_dots(
        base,
        fc,
        cx,
        0.0,
        hx,
        w,
        h,
        line_mask=all_l,
        circle_mask=all_c,
        min_hits=22.0,
        dot_strength=dot_s,
    )

    ov = ExplorerCanvas(w, h, ss=2, transparent=True)
    ov.draw_highlight_point(_X4, 0.0, cx, 0.0, hx, color=EXPLORER_GOLD, outer_radius_px=5.4)
    ov.draw_point(_X4, 0.0, cx, 0.0, hx, radius_px=2.3, ring_px=1.1)
    ov.draw_label(
        _X4, 0.0, "X4", cx, 0.0, hx, offset_px=(-16, -26), size_px=20, color=EXPLORER_GOLD
    )
    ov.draw_point(0.5, 0.0, cx, 0.0, hx, radius_px=2.3, ring_px=1.2, is_seed=True)
    ov.draw_label(0.5, 0.0, "B", cx, 0.0, hx, offset_px=(18, -24), size_px=20, color=EXPLORER_SEED)
    im = composite_explorer_over_rgb(base, ov.finish())

    hud_a = smoothstep(u / 0.14)
    draw_tv_overlay(
        im,
        title="The Wave Corridor",
        kicker="73× INTERFEROMETER  ·  X4 ↔ B",
        title_alpha=hud_a,
    )
    draw_left_tally(
        im,
        alpha=hud_a,
        custom_rows=[
            ("X4 CURVES", "369", EXPLORER_GOLD),
            ("B CURVES", "331", EXPLORER_SEED),
        ],
        math_extra=("EXACT KISS AT X4", mj["x4"]),
    )
    handoff_a = smoothstep((u - 0.78) / 0.12)
    if handoff_a > 0.02:
        _draw_callout_bottom_right(
            im,
            "The Prime Zoo  (Compass-Only Primes & 17-gon)",
            "NEXT  ·  EPISODE 6",
            handoff_a,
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
# Promotion Helper (1280x720 < 2 MiB Thumbnail + youtube.json)
# ---------------------------------------------------------------------------


def _build_ep05_thumbnail(fc: FabricContext) -> Image.Image:
    """Render crisp 1280x720 Episode 5 thumbnail from native Flower / Coaxial weave."""
    tw, th = 1280, 720
    mx_c = fc.masks["x_centered_c"]
    my_c = fc.masks["y_centered_c"]
    tx_c = fc.masks["axis_tangent_c"]
    base = _render_c99_buf_rgb(
        fc,
        -0.18,
        SQRT3 * 0.25,
        1.02,
        tw,
        th,
        circle_mask_a=mx_c,
        circle_mask_b=my_c,
        rgb_a=(56.0, 206.0, 248.0),
        rgb_b=(236.0, 86.0, 252.0),
        gamma_a=1.28,
        gamma_b=1.30,
        floor_pct=8.0,
    )
    zero_l = np.zeros(len(fc.la), dtype=bool)
    base = _apply_caustic_dots(
        base,
        fc,
        -0.18,
        SQRT3 * 0.25,
        1.02,
        tw,
        th,
        line_mask=zero_l,
        circle_mask=(mx_c | my_c),
        min_hits=5.0,
    )
    cv = ExplorerCanvas(tw, th, ss=2, transparent=True)
    for cid in np.where(tx_c)[0]:
        cv.draw_circle_static(
            (float(fc.ccx[cid]), float(fc.ccy[cid])),
            float(fc.ccr[cid]),
            -0.18,
            SQRT3 * 0.25,
            1.02,
            color=EXPLORER_GOLD,
            alpha=190,
            width_px=1.15,
        )
    base_rgba = composite_explorer_over_rgb(base, cv.finish()).convert("RGBA")

    scrim = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(270):
        fy = max(0.0, 1.0 - y / 270.0) ** 1.35
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(232 * fy)))
    for y in range(th - 110, th):
        fy = max(0.0, (y - (th - 110)) / 110.0) ** 1.4
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(205 * fy)))

    tx_ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx_ov)
    td.rectangle([38, 42, 46, 178], fill=(*EXPLORER_GOLD, 255))
    td.text(
        (60, 40),
        "GEOMETOR LEVELS  ·  EPISODE 5",
        fill=(*EXPLORER_LINE, 250),
        font=_load_font(22, bold=True),
    )
    td.text(
        (60, 72),
        "THE CIRCLES",
        fill=(*EXPLORER_WHITE, 255),
        font=_load_font(62, bold=True),
    )
    td.text(
        (60, 146),
        "17/19 Flower of Life  ·  202 Rosette  ·  Descartes K4",
        fill=(*EXPLORER_GOLD, 250),
        font=_load_font(24, bold=True),
    )
    return Image.alpha_composite(Image.alpha_composite(base_rgba, scrim), tx_ov).convert("RGB")


def _promote_ep05(tl: dict[str, object], fc: FabricContext) -> None:
    acts_by_id = {str(a["id"]): a for a in tl["acts"]}  # type: ignore[union-attr]
    chapters = [
        "0:00 Zero-Text 6,100x X4 Hook & L1/L2 Seed Orientation",
        f"{_fmt_mmss(float(acts_by_id['act2_flower_of_life']['start_sec']))}"
        " Exact Flower of Life Reach (17/19 Unit & 16/19 Dual)",
        f"{_fmt_mmss(float(acts_by_id['act3_rosette_law']['start_sec']))}"
        " Universal 202-Circle Rosette Law & Horizon Split",
        f"{_fmt_mmss(float(acts_by_id['act4_coaxial_and_origin']['start_sec']))}"
        " Coaxial Weave, 66 Arches & 18,000x Origin Diamond",
        f"{_fmt_mmss(float(acts_by_id['act5_tangencies_and_descartes']['start_sec']))}"
        " 38,049 Kisses, Descartes–Soddy Quads & 73x Corridor",
    ]
    thumb = _build_ep05_thumbnail(fc)
    promote_series_package(
        _EP_DIR,
        SLUG,
        ep_num=5,
        title="GEOMETOR Levels — Ep 5: The Circles",
        description_intro=(
            "Follow Level 3's 32,719 compass circles from the Vesica Piscis to the exact "
            "17/19 Flower of Life reach and 16/19 root-three Dual Flower, prove the universal "
            "202-circle rosette law across all 203 Level-2 hubs, compare bounded circles "
            "(r = 13.5 cliff) against infinite lines, dive into the 18,000x origin diamond, "
            "and resolve 38,049 exact kisses crowned by 8 external Descartes–Soddy K4 quads."
        ),
        chapters=chapters,
        tags=[
            "GEOMETOR",
            "Flower of Life",
            "Descartes circle theorem",
            "Soddy circles",
            "Euclidean geometry",
            "Level 3",
            "tangency",
            "straightedge and compass",
        ],
        thumb_img=thumb,
        tl=tl,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Render unified frame-by-frame Episode 5 synced to ``timeline.json``."""
    ap = argparse.ArgumentParser(description="Episode 5: The Circles renderer")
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
        help="Render 1 representative frame per cue (+ Act 3 split) at --res into PATH",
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
            _promote_ep05(tl, get_fabric_context())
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
    need_a1 = 1 in target_acts
    need_a3 = 3 in target_acts
    need_a4 = 4 in target_acts

    fc = get_fabric_context()
    mctx_full = _load_model_context()
    mctx_plain = _strip_sympy_mctx(mctx_full)
    mj_cache = _precache_mathjax(w / 1280.0)
    flower_data = _build_flower_data(fc)
    tsum = json.loads(TANGENCY_JSON.read_text(encoding="utf-8"))
    dag_data = _build_seed_b_dag_data(fc, mctx_full)

    x4_cache = _build_microscope_cache(fc, _X4, 0.0, 0.0036, 0.0022, w, h) if need_a1 else None
    rosette_cache = _build_rosette_cache(fc, w, h) if need_a3 else None
    q8_cache = (
        _build_microscope_cache(fc, -0.00018, 0.0, 0.00148, 0.00075, w, h) if need_a4 else None
    )

    hx18_l: np.ndarray | None = None
    hx18_c: np.ndarray | None = None
    hx18_p: np.ndarray | None = None
    if need_a3:
        hx18_l, hx18_c = _build_hx18_split_buffers(fc, w, h)
        # Never trigger the 1.747B sweep inside --smoke-test if cache is absent
        hx18_p = _load_or_build_pc_points_rgb(w, h, allow_build=not smoke_mode)

    print(f"Pre-cached EP05 assets for {w}x{h} in {time.perf_counter() - t_pre:.1f}s")

    initargs = (
        w,
        h,
        mj_cache,
        mctx_plain,
        flower_data,
        x4_cache,
        rosette_cache,
        q8_cache,
        tsum,
        dag_data,
        hx18_l,
        hx18_c,
        hx18_p,
    )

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
                if action == "ROSETTE_F_600X":
                    # Capture both the 600x F Rosette and the 1:1 Circles vs Lines hx=18 split
                    fi_r = min(nf - 1, max(0, int(round((c0 + 0.42 * (c1 - c0)) * FPS))))
                    fi_s = min(nf - 1, max(0, int(round((c0 + 0.80 * (c1 - c0)) * FPS))))
                    smoke_tasks.append((ai, fi_r, nf, act, f"A{ai} {action} ({w}x{h})"))
                    smoke_tasks.append(
                        (ai, fi_s, nf, act, f"A{ai} HX18_CIRCLES_VS_LINES ({w}x{h})")
                    )
                else:
                    t_rep = c0 + 0.68 * max(0.05, c1 - c0)
                    fi = min(nf - 1, max(0, int(round(t_rep * FPS))))
                    smoke_tasks.append((ai, fi, nf, act, f"A{ai} {action} ({w}x{h})"))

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
            f"SMOKE DONE: {len(frames_out)} tiles @ {w}x{h} -> {out_png} "
            f"in {time.perf_counter() - t_sm:.1f}s"
        )
        return

    t_all = time.perf_counter()
    target_label = f"acts={target_acts}" if selected_acts is not None else out_mp4.name
    print(f"Rendering EP05 {w}x{h} with {nw} workers -> {target_label}")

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
        _promote_ep05(tl, fc)

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
