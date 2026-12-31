"""Unified frame-by-frame Episode 2 renderer (720p look-dev & 1440p canonical master).

Strictly 2D — ZERO arches or semicircles anywhere. Reads exact locked cue timings from
``timeline.json`` produced by ``studio speak`` + ``common/run_audio.py``. Zero static PNG
zooming, zero Gaussian point blur, canonical Explorer grammar (green seeds, white points
with ``#05070c`` ring, cyan bidirectional rays, magenta CCW circles from ``R``, Layer-2
gold collars, upright sans-serif labels, MathJax algebra, alternating Gold/Amber 2D
golden carrier segments).

Every custom HUD offset, font size, scrim width, line width, point radius, and MathJax
``ex_px`` scales cleanly by ``s = w / 1280.0`` (``2.0`` at ``2560x1440``), keeping the
bottom 18% (``y <= int(1180 * w / 2560)``) completely free of text.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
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
    EXPLORER_CORAL,
    EXPLORER_GOLD,
    EXPLORER_LINE,
    EXPLORER_SEED,
    EXPLORER_TEAL,
    EXPLORER_WHITE,
    ExplorerCanvas,
    clamp01,
    composite_explorer_over_rgb,
    draw_left_tally,
    draw_tv_overlay,
    render_golden_field_native,
    render_l3_structures_native,
    smoothstep,
)
from fabric_render import (  # noqa: E402
    FabricContext,
    clip_line_to_rect,
    draw_exact_circle_arcs_ss,
    ensure_point_cloud_cache,
    get_fabric_context,
    render_c99_elemental_hx18,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from render_storyboard import (  # noqa: E402
    GOLDEN_CACHE,
    GRAY_CIRC,
    GRAY_LINE,
    PT_R_720,
    PT_RING_720,
    RUNS_DIR,
    SEC_DIR,
    SECTION_AMBER,
    SECTION_GOLD,
    SEED_R_720,
    SEED_RING_720,
    _extract_l2_model,
    _has_rad5_srepr,
    _intersect_two_lines,
    _line_endpoints_from_abc,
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

from geometor.levels.field_render import (  # noqa: E402
    SCALE_FAMILY_SPECS,
    _load_font,
    classify_scale_family,
)

FPS = 30
SLUG = "ep02_the_golden_galaxy"
TL_PATH = _EP_DIR / "timeline.json"
WAV_PATH = _EP_DIR / f"{SLUG}.wav"
M4A_PATH = _EP_DIR / f"{SLUG}.m4a"
SEG_DIR = _EP_DIR / "segments"

_PHI = (1.0 + math.sqrt(5.0)) * 0.5
_WY = math.sqrt(15.0) * 0.5
_THETA_STAR_DEG = math.degrees(math.atan(1.0 / (math.sqrt(3.0) * (_PHI**3))))

# Canonical verified exact intersection coordinates for Act 5 first-birth proofs
_CCC_PTS = [
    (-10.714080085347277, 0.0),
    (-6.578116022520109, 0.0),
    (0.11401440738235458, 0.0),
]
_CHORD_PTS = [
    (-2.1180339887498945, -1.618033988749895),
    (-0.7360679774997897, -0.23606797749978964),
    (0.11803398874989457, 0.6180339887498946),
]
_L2ONLY_PTS = [
    (-1.5, 0.0),
    (-0.3483616572915791, -0.7639104553901115),
    (1.5150283239582458, -1.9999435365727218),
]

_ACT_PLAN_IDS = (
    "act1_hook_and_l2_orientation",
    "act2_bijection_at_w",
    "act3_galaxy_and_scale_families",
    "act4_peeling_derivative_clones",
    "act5_lll_zero_first_births",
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


def _draw_left_scrim_scaled(
    im: Image.Image,
    width_720: float = 440.0,
    alpha_max: int = 228,
    fade_alpha: float = 1.0,
) -> None:
    """Soft left-column obsidian scrim keeping bottom 18% clear at any resolution."""
    a = clamp01(fade_alpha)
    if a <= 0.01:
        return
    w, h = im.size
    s = w / 1280.0
    sw = min(w, max(16, int(round(width_720 * s))))
    sh = min(h, _safe_bot_y(w))
    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.42, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = np.clip((1.0 - ys) / 0.16, 0.0, 1.0)
    fy = fy * fy * (3.0 - 2.0 * fy)
    arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    arr[..., 0] = BG_RGB[0]
    arr[..., 1] = BG_RGB[1]
    arr[..., 2] = BG_RGB[2]
    arr[..., 3] = (float(alpha_max) * a * (fy[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(arr, mode="RGBA")
    patch = im.crop((0, 0, sw, sh)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, 0))


def _paste_rgba_scaled(
    im: Image.Image, ov: Image.Image, x0: int, y0: int, alpha: float = 1.0
) -> None:
    """Alpha-composite RGBA overlay onto RGB image with optional opacity multiplier."""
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


def _draw_left_rows_scaled(
    im: Image.Image,
    rows: list[tuple[str, str, tuple[int, int, int]]],
    *,
    x_left_720: float = 48.0,
    y_top_720: float = 148.0,
    row_step_720: float = 64.0,
    val_size_720: float = 30.0,
    lbl_size_720: float = 12.0,
    math_block: Image.Image | None = None,
    math_label: str | None = None,
    math_gap_720: float = 14.0,
    divider_after: int | None = None,
    row_alphas: list[float] | None = None,
    math_alpha: float = 1.0,
) -> int:
    """Flush-left TV-legible stat rows scaled cleanly by ``w / 1280.0``."""
    w, h = im.size
    s = w / 1280.0
    safe_y = _safe_bot_y(w) - int(round(2 * s))
    x_left = int(round(x_left_720 * s))
    y = int(round(y_top_720 * s))
    row_step = int(round(row_step_720 * s))
    val_sz = max(12, int(round(val_size_720 * s)))
    lbl_sz = max(10, int(round(lbl_size_720 * s)))
    math_gap = int(round(math_gap_720 * s))
    div_w = int(round(216 * s))
    div_lh = max(1, int(round(s)))

    f_lbl = _load_font(lbl_sz, bold=True)
    f_val = _load_font(val_sz, bold=True)
    ov = Image.new("RGBA", (w, min(h, safe_y + int(round(8 * s)))), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    for i, (lbl, val, col) in enumerate(rows):
        ra = clamp01(row_alphas[i]) if (row_alphas is not None and i < len(row_alphas)) else 1.0
        if y + int(round(48 * s)) > safe_y:
            break
        if ra > 0.01:
            od.text((x_left, y), lbl, fill=(176, 190, 212, int(235 * ra)), font=f_lbl)
            od.text(
                (x_left, y + lbl_sz + int(round(5 * s))),
                val,
                fill=(*col, int(255 * ra)),
                font=f_val,
            )
        y += row_step
        if divider_after is not None and i == divider_after:
            od.line(
                [(x_left, y - int(round(4 * s))), (x_left + div_w, y - int(round(4 * s)))],
                fill=(86, 106, 134, int(175 * ra)),
                width=div_lh,
            )
            y += int(round(10 * s))

    ma = clamp01(math_alpha)
    gap_lbl = int(round(6 * s))
    if math_block is not None and math_label:
        if y + math_gap + lbl_sz + gap_lbl + math_block.height <= safe_y and ma > 0.01:
            od.text(
                (x_left, y + math_gap),
                math_label,
                fill=(176, 190, 212, int(235 * ma)),
                font=f_lbl,
            )
            _paste_rgba_scaled(im, ov, 0, 0)
            _paste_rgba_scaled(im, math_block, x_left, y + math_gap + lbl_sz + gap_lbl, alpha=ma)
            return y + math_gap + lbl_sz + gap_lbl + math_block.height

    _paste_rgba_scaled(im, ov, 0, 0)
    if math_block is not None and y + math_gap + math_block.height <= safe_y and ma > 0.01:
        _paste_rgba_scaled(im, math_block, x_left, y + math_gap, alpha=ma)
        y += math_gap + math_block.height
    return y


def _draw_2d_section_segments(
    cv: ExplorerCanvas,
    pts_xy: list[tuple[float, float]],
    cx: float,
    cy: float,
    half_x: float,
    *,
    width_px: float = 4.6,
    alpha: int = 245,
    progress: float = 1.0,
) -> None:
    """Draw strictly 2D progressive golden segments along carrier line (ZERO arches)."""
    n_seg = len(pts_xy) - 1
    if n_seg <= 0 or progress <= 0.005 or alpha <= 2:
        return
    for i in range(n_seg):
        seg_u = clamp01(progress * n_seg - i)
        if seg_u <= 0.004:
            continue
        col = SECTION_GOLD if (i % 2 == 0) else SECTION_AMBER
        cv.draw_segment(
            pts_xy[i],
            pts_xy[i + 1],
            cx,
            cy,
            half_x,
            color=col,
            alpha=alpha,
            width_px=width_px,
            progress=seg_u,
        )


def _draw_l2_ghost(
    cv: ExplorerCanvas,
    l2: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    *,
    line_alpha: int = 120,
    circ_alpha: int = 100,
    pt_alpha: int = 150,
    show_seeds: bool = True,
) -> None:
    lines: list[dict[str, object]] = l2["lines"]  # type: ignore[assignment]
    circles: list[dict[str, object]] = l2["circles"]  # type: ignore[assignment]
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]

    if line_alpha > 2:
        for li in lines:
            cv.draw_ray_line(
                li["p1"],  # type: ignore[arg-type]
                li["p2"],  # type: ignore[arg-type]
                1.0,
                cx,
                cy,
                half_x,
                color=GRAY_LINE,
                alpha=line_alpha,
                width_px=1.25,
                tip_glow=False,
            )
    if circ_alpha > 2:
        for ci in circles:
            cv.draw_circle_static(
                ci["center"],  # type: ignore[arg-type]
                float(ci["r"]),  # type: ignore[arg-type]
                cx,
                cy,
                half_x,
                color=GRAY_CIRC,
                alpha=circ_alpha,
                width_px=1.25,
            )
    if pt_alpha > 2:
        for pid, (px, py) in pts_xy.items():
            if pid in ("A", "B"):
                continue
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                half_x,
                radius_px=PT_R_720 * 0.78,
                ring_px=PT_RING_720 * 0.72,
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
                radius_px=SEED_R_720,
                ring_px=SEED_RING_720,
                is_seed=True,
            )


def _draw_callout_top_right(im: Image.Image, text: str, kicker: str, alpha: float) -> None:
    """Subtle frameless end-card handoff caption above safe bottom zone."""
    a = clamp01(alpha)
    if a <= 0.02:
        return
    w, h = im.size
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
        fill=(8, 12, 20, int(218 * a)),
        outline=(*EXPLORER_GOLD, int(185 * a)),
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
    _paste_rgba_scaled(im, ov, x0, y0)


# ---------------------------------------------------------------------------
# Pre-Caching Helpers (Executed Once on Main Process Before Pool Fork)
# ---------------------------------------------------------------------------


def _precache_mathjax(scale: float) -> dict[str, Image.Image | list[Image.Image]]:
    """Pre-render all MathJax RGBA assets at target resolution scale ``w / 1280.0``."""
    halo = max(1, int(round(2 * scale)))

    def _rj(
        tex: str,
        ex_720: float,
        color: tuple[int, int, int] = EXPLORER_WHITE,
        *,
        halo_px: int | None = halo,
    ) -> Image.Image:
        return render_mathjax_rgba(
            tex, ex_px=ex_720 * scale, color=color, halo_px=0 if halo_px is None else halo_px
        )

    fam_tex = [
        (r"\mathbb{Q}\cdot\varphi^n", (255, 209, 102)),
        (r"\sqrt{3}\cdot\mathbb{Q}\cdot\varphi^n", (46, 213, 155)),
        (r"\sqrt{2}\cdot\mathbb{Q}\cdot\varphi^n", (76, 201, 240)),
        (r"\sqrt{6}\cdot\mathbb{Q}\cdot\varphi^n", (192, 132, 252)),
        (r"\sqrt{5},\sqrt{15}\cdot\varphi^n", (251, 146, 60)),
        (r"\sqrt{7-3\varphi}\cdot\varphi^n", (255, 77, 255)),
    ]
    return {
        "l2_k": _rj(r"k = 2:\; 14 \quad k = 3:\; 10 \quad (k_{\max} = 3)", 11.5, EXPLORER_GOLD),
        "l2_ang": _rj(
            r"0^{\circ},\; 30^{\circ},\; 60^{\circ},\; 90^{\circ},\; 120^{\circ},\; 150^{\circ}",
            10.5,
            EXPLORER_LINE,
        ),
        "w_385": _rj(r"\left(0,\; +\frac{\sqrt{15}}{2}\right)", 13.5, EXPLORER_WHITE),
        "w_2250": _rj(r"\left(0,\; +\frac{\sqrt{15}}{2}\right)", 13.0, EXPLORER_WHITE),
        "z_122": _rj(r"\text{half-width } 0.11 \;\;(\approx 122\times)", 12.0, EXPLORER_GOLD),
        "scales": [_rj(tex, 11.0, col, halo_px=0) for tex, col in fam_tex],
        "thales": _rj(
            r"\frac{d_2}{d_1} = \varphi \quad (\theta = 46.9493^{\circ})", 12.0, EXPLORER_TEAL
        ),
        "pencil": _rj(r"5{,}519{,}106 + 4{,}270{,}511 = 9{,}789{,}617", 10.5, EXPLORER_GOLD),
        "ccc_x": _rj(r"x \in \{-10.7141,\;-6.5781,\;+0.1140\}", 10.0, EXPLORER_GOLD),
        "chord_p0": _rj(
            r"\left(-1-\tfrac{\sqrt{5}}{2},\,-\tfrac{1}{2}-\tfrac{\sqrt{5}}{2}\right)",
            10.8,
            EXPLORER_GOLD,
        ),
        "l2only_r": _rj(
            r"\frac{|\mathrm{P1}\,\mathrm{P2}|}{|\mathrm{P0}\,\mathrm{P1}|} = \varphi",
            13.5,
            EXPLORER_GOLD,
        ),
    }


def _build_w_385_cache(fc: FabricContext, w: int, h: int) -> dict[str, object]:
    """Pre-solve exact W=385x outer-union crossing array + canonical stats once before fork."""
    # Solve the outer-union box once (covers zoom drift hx <= 0.040 + slight pan around W)
    hx_out = 0.042
    l_out, c_out, (xmin, xmax, ymin, ymax) = fc.active_in_box(0.0, _WY, hx_out, w, h)
    sol_out = fc.solve_box_intersections(
        l_out, c_out, xmin, xmax, ymin, ymax, w, compute_incidences=False
    )
    pts_all: np.ndarray = np.asarray(sol_out["pts"], dtype=np.float64)
    is_g: np.ndarray = np.asarray(sol_out["is_golden"], dtype=bool)

    # Exact canonical stats at half_x = 0.035 match l3_fabric_summary.json 1:1
    l_can, c_can, (xmin0, xmax0, ymin0, ymax0) = fc.active_in_box(0.0, _WY, 0.035, w, h)
    in_can = (
        (pts_all[:, 0] >= xmin0)
        & (pts_all[:, 0] <= xmax0)
        & (pts_all[:, 1] >= ymin0)
        & (pts_all[:, 1] <= ymax0)
    )
    stats = {
        "active_lines": int(len(l_can)),
        "active_circles": int(len(c_can)),
        "unique_pts": int(in_can.sum()),
        "golden_pts": int((in_can & is_g).sum()),
    }

    line_ang = (np.degrees(np.arctan2(-fc.la, fc.lb)) + 180.0) % 30.0
    dp = np.abs(((line_ang - _THETA_STAR_DEG) + 15.0) % 30.0 - 15.0)
    dm = np.abs(((line_ang - (30.0 - _THETA_STAR_DEG)) + 15.0) % 30.0 - 15.0)
    star_w = np.where(((dp < 1e-4) | (dm < 1e-4)) & (np.abs(fc.lb * _WY + fc.lc) < 1e-5))[0]
    star_is_gold = np.asarray([dp[sid] < 1e-4 for sid in star_w], dtype=bool)

    return {
        "stats": stats,
        "ord_pts": pts_all[~is_g],
        "gold_pts": pts_all[is_g],
        "star_w": star_w,
        "star_is_gold": star_is_gold,
    }


def _build_w_2250_cache(fc: FabricContext, w: int, h: int) -> dict[str, object]:
    """Pre-solve exact W=2250x outer-union curves + crossings + incidences once before fork."""
    l_can, c_can, _ = fc.active_in_box(0.0, _WY, 0.006, w, h)
    hx_out = 0.0076
    l_out, c_out, (xmin, xmax, ymin, ymax) = fc.active_in_box(0.0, _WY, hx_out, w, h)
    sol_out = fc.solve_box_intersections(
        l_out, c_out, xmin, xmax, ymin, ymax, w, compute_incidences=True
    )
    return {
        "active_lines_can": int(len(l_can)),
        "active_circles_can": int(len(c_can)),
        "l_idx": l_out,
        "c_idx": c_out,
        "pts": np.asarray(sol_out["pts"], dtype=np.float64),
        "deg": np.asarray(sol_out["deg"], dtype=np.int32),
        "is_golden": np.asarray(sol_out["is_golden"], dtype=bool),
    }


def _build_scale_family_cache() -> dict[str, np.ndarray]:
    """Pre-sample real L3 golden segments by 6 radical scale families once before fork."""
    xs0: list[float] = []
    ys0: list[float] = []
    xs1: list[float] = []
    ys1: list[float] = []
    fams: list[int] = []
    orbit_files = sorted(SEC_DIR.glob("orbit_*.npz"))[::3]
    for path in orbit_files:
        with np.load(path) as z:
            tr = z["triples"]
            if len(tr) == 0:
                continue
            ps = z["pt_s"]
            px = z["pt_x"]
            py = z["pt_y"]
        step = max(1, len(tr) // 900)
        sub = tr[::step]
        d0 = np.abs(ps[sub[:, 1]] - ps[sub[:, 0]])
        d1 = np.abs(ps[sub[:, 2]] - ps[sub[:, 1]])
        g0 = np.minimum(d0, d1)
        x0_a, y0_a = px[sub[:, 0]], py[sub[:, 0]]
        x1_a, y1_a = px[sub[:, 1]], py[sub[:, 1]]
        x2_a, y2_a = px[sub[:, 2]], py[sub[:, 2]]
        for ii in range(len(sub)):
            fam = classify_scale_family(float(g0[ii]))
            if 0 <= fam < 6:
                xs0.append(float(x0_a[ii]))
                ys0.append(float(y0_a[ii]))
                xs1.append(float(x1_a[ii]))
                ys1.append(float(y1_a[ii]))
                fams.append(fam)
                xs0.append(float(x1_a[ii]))
                ys0.append(float(y1_a[ii]))
                xs1.append(float(x2_a[ii]))
                ys1.append(float(y2_a[ii]))
                fams.append(fam)
    return {
        "x0": np.asarray(xs0, dtype=np.float32),
        "y0": np.asarray(ys0, dtype=np.float32),
        "x1": np.asarray(xs1, dtype=np.float32),
        "y1": np.asarray(ys1, dtype=np.float32),
        "fam": np.asarray(fams, dtype=np.int8),
    }


def _build_thales_data(lsigs: np.ndarray) -> dict[str, object]:
    rep_id = 12
    par_ids = [1044, 617, 519]
    pts_ok = [p for p in (_intersect_two_lines(lsigs[rep_id], lsigs[lid]) for lid in par_ids) if p]
    a0, b0, _ = lsigs[par_ids[0]]
    extra_trans: list[int] = []
    for cand in range(0, 600):
        if cand in (rep_id, *par_ids):
            continue
        ac, bc, _ = lsigs[cand]
        if abs(ac * b0 - bc * a0) < 0.45:
            continue
        ips = [_intersect_two_lines(lsigs[cand], lsigs[lid]) for lid in par_ids]
        if any(p is None for p in ips):
            continue
        if all(-2.1 <= p[0] <= 2.4 and -1.8 <= p[1] <= 1.8 for p in ips if p is not None):
            assert ips[1] is not None
            if math.hypot(ips[1][0] - pts_ok[1][0], ips[1][1] - pts_ok[1][1]) < 0.55:
                continue
            ok_sep = True
            for e in extra_trans:
                ep = _intersect_two_lines(lsigs[e], lsigs[par_ids[1]])
                if ep is not None and math.hypot(ips[1][0] - ep[0], ips[1][1] - ep[1]) <= 0.65:
                    ok_sep = False
                    break
            if ok_sep:
                extra_trans.append(cand)
                if len(extra_trans) >= 2:
                    break
    return {"rep_id": rep_id, "par_ids": par_ids, "pts_ok": pts_ok, "extra_trans": extra_trans}


def _build_pencil_data(lsigs: np.ndarray) -> dict[str, object]:
    rep_id = 1
    ray_ids = [0, 137, 218]
    pts_ok = [p for p in (_intersect_two_lines(lsigs[rep_id], lsigs[lid]) for lid in ray_ids) if p]
    a1, b1, c1 = lsigs[rep_id]
    par_l1: list[int] = []
    for cand in range(len(lsigs)):
        if cand == rep_id:
            continue
        ac, bc, cc = lsigs[cand]
        if abs(ac * b1 - bc * a1) < 1e-8 and abs(abs(cc) - abs(c1)) > 0.25:
            ips = [_intersect_two_lines(lsigs[cand], lsigs[lid]) for lid in ray_ids]
            if any(p is None for p in ips):
                continue
            if all(-1.6 <= p[0] <= 2.8 and -2.1 <= p[1] <= 1.8 for p in ips if p is not None):
                par_l1.append(cand)
    par_l1.sort(key=lambda i: abs(float(lsigs[i, 2]) - float(c1)))
    chosen_par: list[int] = []
    for cand in par_l1:
        ip_mid = _intersect_two_lines(lsigs[cand], lsigs[ray_ids[1]])
        if ip_mid is None:
            continue
        if math.hypot(ip_mid[0] - pts_ok[1][0], ip_mid[1] - pts_ok[1][1]) < 0.42:
            continue
        ok_sep = True
        for e in chosen_par:
            ep = _intersect_two_lines(lsigs[e], lsigs[ray_ids[1]])
            if ep is not None and math.hypot(ip_mid[0] - ep[0], ip_mid[1] - ep[1]) <= 0.48:
                ok_sep = False
                break
        if ok_sep:
            chosen_par.append(cand)
            if len(chosen_par) >= 2:
                break
    return {"rep_id": rep_id, "ray_ids": ray_ids, "pts_ok": pts_ok, "chosen_par": chosen_par}


# ---------------------------------------------------------------------------
# Worker State
# ---------------------------------------------------------------------------

_W: dict[str, object] = {}


def _init_worker(
    w: int,
    h: int,
    mj_cache: dict[str, Image.Image | list[Image.Image]],
    l2: dict[str, object],
    w385_cache: dict[str, object] | None,
    w2250_cache: dict[str, object] | None,
    golden_xyz: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    scale_segs: dict[str, np.ndarray] | None,
    lsigs: np.ndarray,
    csigs: np.ndarray,
    l_free: np.ndarray,
    c_free: np.ndarray,
    thales_data: dict[str, object] | None,
    pencil_data: dict[str, object] | None,
    pc_pts_hx18: np.ndarray | None = None,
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
            "l2": l2,
            "w385": w385_cache,
            "w2250": w2250_cache,
            "golden": golden_xyz,
            "scale_segs": scale_segs,
            "lsigs": lsigs,
            "csigs": csigs,
            "l_free": l_free,
            "c_free": c_free,
            "thales": thales_data,
            "pencil": pencil_data,
            "pc_pts_hx18": pc_pts_hx18,
        }
    )


# ---------------------------------------------------------------------------
# Core Scene Renderers (All True Frame-by-Frame, Zero PNG Zoom, Strictly 2D)
# ---------------------------------------------------------------------------


def _render_w_385_frame(
    cx: float,
    cy: float,
    hx: float,
    w: int,
    h: int,
    *,
    star_progress: float = 1.0,
    star_alpha: int = 118,
    gold_alpha: int = 255,
    show_beacon: bool = False,
    beacon_alpha: float = 1.0,
) -> Image.Image:
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    cache: dict[str, object] = _W["w385"]  # type: ignore[assignment]
    ord_pts: np.ndarray = cache["ord_pts"]  # type: ignore[assignment]
    gold_pts: np.ndarray = cache["gold_pts"]  # type: ignore[assignment]
    star_w: np.ndarray = cache["star_w"]  # type: ignore[assignment]
    star_is_gold: np.ndarray = cache["star_is_gold"]  # type: ignore[assignment]

    hy = hx * h / w
    xmin, xmax = cx - hx, cx + hx
    ymin, ymax = cy - hy, cy + hy

    canvas = np.empty((h, w, 3), dtype=np.float32)
    canvas[:, :] = BG_RGB
    if len(ord_pts) > 0:
        m_o = (
            (ord_pts[:, 0] >= xmin)
            & (ord_pts[:, 0] <= xmax)
            & (ord_pts[:, 1] >= ymin)
            & (ord_pts[:, 1] <= ymax)
        )
        sub_o = ord_pts[m_o]
        if len(sub_o) > 0:
            px_o = np.clip(((sub_o[:, 0] - xmin) / (xmax - xmin)) * (w - 1), 0, w - 1).astype(
                np.int32
            )
            py_o = np.clip(((ymax - sub_o[:, 1]) / (ymax - ymin)) * (h - 1), 0, h - 1).astype(
                np.int32
            )
            hit = np.zeros((h, w), dtype=np.float32)
            np.add.at(hit, (py_o, px_o), 1.0)
            nz = hit > 0
            t = np.zeros_like(hit)
            t[nz] = np.clip(0.40 + 0.60 * np.log1p(hit[nz]) / math.log1p(5.0), 0.0, 1.0)
            canvas[:, :, 0] += t * (126.0 - BG_RGB[0])
            canvas[:, :, 1] += t * (206.0 - BG_RGB[1])
            canvas[:, :, 2] += t * (236.0 - BG_RGB[2])

    im = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    ec = ExplorerCanvas(w, h, ss=2, transparent=True)

    # Exact 12 Twisted-Star lines passing through W = (0, +sqrt(15)/2)
    if star_progress > 0.005 and star_alpha > 2:
        n_star = len(star_w)
        for idx, (sid, is_g_line) in enumerate(zip(star_w, star_is_gold, strict=True)):
            lu = clamp01(star_progress * max(1, n_star * 0.65) - idx * 0.35)
            if lu <= 0.005:
                continue
            seg = clip_line_to_rect(
                float(fc.la[sid]),
                float(fc.lb[sid]),
                float(fc.lc[sid]),
                xmin,
                xmax,
                ymin,
                ymax,
            )
            if seg:
                col = EXPLORER_GOLD if is_g_line else EXPLORER_LINE
                ec.draw_segment(
                    seg[0],
                    seg[1],
                    cx,
                    cy,
                    hx,
                    color=col,
                    alpha=star_alpha,
                    width_px=1.05,
                    progress=lu,
                )

    # Crisp ringed solid gold discs for every golden-participating point (ZERO blur)
    if gold_alpha > 2 and len(gold_pts) > 0:
        m_g = (
            (gold_pts[:, 0] >= xmin)
            & (gold_pts[:, 0] <= xmax)
            & (gold_pts[:, 1] >= ymin)
            & (gold_pts[:, 1] <= ymax)
        )
        for gx_p, gy_p in gold_pts[m_g]:
            ec.draw_point(
                float(gx_p),
                float(gy_p),
                cx,
                cy,
                hx,
                radius_px=2.1,
                ring_px=0.9,
                alpha=gold_alpha,
                fill_color=EXPLORER_GOLD,
            )

    if show_beacon and beacon_alpha > 0.02:
        ba = int(round(255 * clamp01(beacon_alpha)))
        ec.draw_point(
            0.0,
            _WY,
            cx,
            cy,
            hx,
            radius_px=4.2,
            ring_px=2.2,
            alpha=ba,
            fill_color=EXPLORER_WHITE,
        )
        ec.draw_label(
            0.0,
            _WY,
            "W",
            cx,
            cy,
            hx,
            offset_px=(20, -22),
            size_px=22,
            color=EXPLORER_WHITE,
            alpha=ba,
        )

    return composite_explorer_over_rgb(im, ec.finish())


def _render_w_2250_frame(
    cx: float,
    cy: float,
    hx: float,
    w: int,
    h: int,
    *,
    hub_alpha: float = 1.0,
    gold_alpha: float = 1.0,
    beacon_alpha: float = 1.0,
) -> Image.Image:
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    cache: dict[str, object] = _W["w2250"]  # type: ignore[assignment]
    l_idx: np.ndarray = cache["l_idx"]  # type: ignore[assignment]
    c_idx: np.ndarray = cache["c_idx"]  # type: ignore[assignment]
    pts: np.ndarray = cache["pts"]  # type: ignore[assignment]
    deg: np.ndarray = cache["deg"]  # type: ignore[assignment]
    is_g: np.ndarray = cache["is_golden"]  # type: ignore[assignment]

    ss = 2
    sw, sh = w * ss, h * ss
    scale_ss = (w / 1280.0) * ss
    hy = hx * h / w
    xmin, xmax, ymin, ymax = cx - hx, cx + hx, cy - hy, cy + hy
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    wd_l = max(1, int(round(1.05 * scale_ss)))
    wd_c = max(1, int(round(1.10 * scale_ss)))

    im = Image.new("RGBA", (sw, sh), (*BG_RGB, 255))
    draw = ImageDraw.Draw(im, "RGBA")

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
            (232, 121, 249, 118),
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
                fill=(76, 201, 240, 108),
                width=wd_l,
            )

    in_box = (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
    r_ord = max(1.1, 1.45 * scale_ss)
    r_hub = max(1.5, 2.25 * scale_ss)
    r_gld = max(1.9, 2.95 * scale_ss)
    ring_o = max(0.8, 0.85 * scale_ss)
    ring_h = max(1.0, 1.05 * scale_ss)
    ring_g = max(1.2, 1.25 * scale_ss)

    for k in np.where(in_box & (~is_g) & (deg <= 2))[0]:
        px = (float(pts[k, 0]) - xmin) * sc_x
        py = (ymax - float(pts[k, 1])) * sc_y
        ro = r_ord + ring_o
        draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
        draw.ellipse([px - r_ord, py - r_ord, px + r_ord, py + r_ord], fill=(*EXPLORER_WHITE, 228))

    ha = int(round(255 * clamp01(hub_alpha)))
    if ha > 4:
        for k in np.where(in_box & (~is_g) & (deg >= 3))[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_hub + ring_h
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, ha))
            draw.ellipse(
                [px - r_hub, py - r_hub, px + r_hub, py + r_hub], fill=(*EXPLORER_TEAL, ha)
            )

    ga = int(round(255 * clamp01(gold_alpha)))
    if ga > 4:
        for k in np.where(in_box & is_g)[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_gld + ring_g
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, ga))
            draw.ellipse(
                [px - r_gld, py - r_gld, px + r_gld, py + r_gld], fill=(*EXPLORER_GOLD, ga)
            )

    out = im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    if beacon_alpha > 0.02:
        ba = int(round(255 * clamp01(beacon_alpha)))
        ec = ExplorerCanvas(w, h, ss=2, transparent=True)
        ec.draw_point(
            0.0, _WY, cx, cy, hx, radius_px=3.6, ring_px=1.9, alpha=ba, fill_color=EXPLORER_WHITE
        )
        ec.draw_label(
            0.0,
            _WY,
            "W",
            cx,
            cy,
            hx,
            offset_px=(18.0, -24.0),
            size_px=21.0,
            color=EXPLORER_WHITE,
            alpha=ba,
        )
        out = composite_explorer_over_rgb(out, ec.finish())
    return out


def _render_scale_family_field_fast(
    cx: float,
    cy: float,
    hx: float,
    w: int,
    h: int,
    fam_weights: list[float],
) -> Image.Image:
    """Fast vectorized dominant-hue composite of pre-sampled real L3 scale-family segments."""
    segs: dict[str, np.ndarray] = _W["scale_segs"]  # type: ignore[assignment]
    x0_a, y0_a = segs["x0"], segs["y0"]
    x1_a, y1_a = segs["x1"], segs["y1"]
    fam_a = segs["fam"]

    hy = hx * h / w
    xmin, xmax = cx - hx, cx + hx
    ymin, ymax = cy - hy, cy + hy
    in_b = (
        (np.maximum(x0_a, x1_a) >= xmin)
        & (np.minimum(x0_a, x1_a) <= xmax)
        & (np.maximum(y0_a, y1_a) >= ymin)
        & (np.minimum(y0_a, y1_a) <= ymax)
    )
    x0_b = x0_a[in_b]
    y0_b = y0_a[in_b]
    x1_b = x1_a[in_b]
    y1_b = y1_a[in_b]
    fb = fam_a[in_b]

    # Sample along each segment vectorized with K=24 steps (scaled cleanly for QHD)
    u0 = ((x0_b - xmin) / (xmax - xmin)) * (w - 1)
    v0 = ((ymax - y0_b) / (ymax - ymin)) * (h - 1)
    u1 = ((x1_b - xmin) / (xmax - xmin)) * (w - 1)
    v1 = ((ymax - y1_b) / (ymax - ymin)) * (h - 1)
    n_st = 32 if w >= 2000 else 20
    ts = np.linspace(0.0, 1.0, n_st, dtype=np.float32)[None, :]

    rgb_acc = np.zeros((6, h, w), dtype=np.float32)
    for fi in range(6):
        wt = clamp01(fam_weights[fi])
        if wt <= 0.01:
            continue
        mf = fb == fi
        if not np.any(mf):
            continue
        us = np.rint(u0[mf, None] + (u1[mf, None] - u0[mf, None]) * ts).astype(np.int32).ravel()
        vs = np.rint(v0[mf, None] + (v1[mf, None] - v0[mf, None]) * ts).astype(np.int32).ravel()
        ok = (us >= 0) & (us < w) & (vs >= 0) & (vs < h)
        if np.any(ok):
            np.add.at(rgb_acc[fi], (vs[ok], us[ok]), 1.0)

    fam_rgb = np.empty((h, w, 3), dtype=np.float32)
    fam_rgb[:, :] = np.array(BG_RGB, dtype=np.float32)
    best = np.zeros((h, w), dtype=np.float32)
    for fi, spec in enumerate(SCALE_FAMILY_SPECS):
        wt = clamp01(fam_weights[fi])
        if wt <= 0.01:
            continue
        layer = rgb_acc[fi]
        nz = layer[layer > 0]
        if nz.size == 0:
            continue
        p_hi = max(1.0, float(np.percentile(nz, 98.2)))
        val = (np.clip(np.log1p(layer * (10.0 / p_hi)) / math.log1p(12.0), 0.0, 1.0) ** 0.65) * wt
        col = np.array(spec["rgb"], dtype=np.float32)
        win = val > best
        best = np.where(win, val, best)
        for ch in range(3):
            fam_rgb[:, :, ch] = np.where(
                win,
                BG_RGB[ch] + val * (col[ch] - BG_RGB[ch]),
                fam_rgb[:, :, ch],
            )
    return Image.fromarray(np.clip(fam_rgb, 0, 255).astype(np.uint8), mode="RGB")


# ---------------------------------------------------------------------------
# Per-Act Frame Renderers (5 Acts · 14 Cues · Continuous Motion)
# ---------------------------------------------------------------------------


def _act1_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 1: Zero-Text W 385x Hook (KF01) & L2 Orientation (KF02–03)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    c_k1 = _find_cue(act, "KF01_W_385X_ZERO_TEXT")
    c_k2 = _find_cue(act, "KF02_L2_GOLDENS")
    c_k3 = _find_cue(act, "KF03_L2_LINES_ONLY")

    # KF01: 100% ZERO-TEXT full-bleed 385x Super-Hub W hook
    if t < c_k2[0]:
        u = _cue_u(t, c_k1)
        eu = smoothstep(u)
        hx = _log_lerp(0.039, 0.0315, eu)
        cx = _lerp(-0.0022, 0.0018, eu)
        cy = _lerp(_WY + 0.0012, _WY - 0.0008, eu)
        star_p = smoothstep(u / 0.34)
        gold_a = int(round(255 * smoothstep((u - 0.14) / 0.32)))
        im = _render_w_385_frame(
            cx,
            cy,
            hx,
            w,
            h,
            star_progress=star_p,
            star_alpha=int(round(108 + 26 * math.sin(u * math.pi))),
            gold_alpha=gold_a,
            show_beacon=False,
        )
        return im.tobytes()

    # KF02: Real build_level(2) with 50 (34 explicit) alternating Gold/Amber segments (ZERO arches)
    if t < c_k3[0]:
        u = _cue_u(t, c_k2)
        eu = smoothstep(u)
        cx = _lerp(-1.38, -1.16, eu)
        cy = _lerp(0.08, 0.02, eu)
        hx = _log_lerp(5.55, 4.92, eu)

        pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
        rad5_ids: set[str] = l2["rad5_ids"]  # type: ignore[assignment]
        lines: list[dict[str, object]] = l2["lines"]  # type: ignore[assignment]
        golden_segs: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = (
            l2["golden_segs"]
        )  # type: ignore[assignment]
        golden_lines: set[str] = l2["golden_lines"]  # type: ignore[assignment]

        cv = ExplorerCanvas(w, h, ss=2)
        ghost_in = smoothstep(u / 0.16)
        _draw_l2_ghost(
            cv,
            l2,
            cx,
            cy,
            hx,
            line_alpha=int(110 * ghost_in),
            circ_alpha=int(95 * ghost_in),
            pt_alpha=int(110 * ghost_in),
            show_seeds=False,
        )

        # Sequential cyan bidirectional rays on the 5 golden carrier lines
        g_lines = [li for li in lines if str(li["id"]) in golden_lines]
        for idx, li in enumerate(g_lines):
            lp = smoothstep((u - 0.06 - idx * 0.05) / 0.22)
            if lp > 0.005:
                cv.draw_ray_line(
                    li["p1"],  # type: ignore[arg-type]
                    li["p2"],  # type: ignore[arg-type]
                    lp,
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_LINE,
                    alpha=145,
                    width_px=1.6,
                    tip_glow=(lp < 0.99),
                )

        # Strictly 2D alternating Gold/Amber segments drawing progressively
        n_gs = len(golden_segs)
        for idx, (p0, p1, p2) in enumerate(golden_segs):
            su = smoothstep((u - 0.18 - 0.36 * (idx / max(1, n_gs))) / 0.14)
            if su <= 0.005:
                continue
            c_a = SECTION_GOLD if (idx % 2 == 0) else SECTION_AMBER
            c_b = SECTION_AMBER if (idx % 2 == 0) else SECTION_GOLD
            cv.draw_segment(p0, p1, cx, cy, hx, color=c_a, alpha=210, width_px=3.6, progress=su)
            cv.draw_segment(
                p1,
                p2,
                cx,
                cy,
                hx,
                color=c_b,
                alpha=210,
                width_px=3.6,
                progress=clamp01((su - 0.35) / 0.65),
            )

        # 26 root-5-bearing points pop in with gold collar + white moated core
        rad_sorted = sorted(rad5_ids)
        for idx, pid in enumerate(rad_sorted):
            pu = smoothstep((u - 0.28 - 0.26 * (idx / max(1, len(rad_sorted)))) / 0.10)
            if pu <= 0.02:
                continue
            px, py = pts_xy[pid]
            pa = int(round(255 * pu))
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_GOLD, alpha=int(235 * pu), outer_radius_px=5.8
            )
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                hx,
                radius_px=PT_R_720,
                ring_px=PT_RING_720,
                alpha=pa,
                fill_color=EXPLORER_WHITE,
            )

        lbl_a = int(round(255 * smoothstep((u - 0.10) / 0.18)))
        for sid, off in (("A", (-16, 16)), ("B", (16, 16))):
            px, py = pts_xy[sid]
            cv.draw_point(
                px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
            )
            cv.draw_label(
                px, py, sid, cx, cy, hx, offset_px=off, size_px=19, color=EXPLORER_SEED, alpha=lbl_a
            )
        for vid, off in (("C", (-18, -12)), ("D", (18, -12)), ("E", (0, 22)), ("F", (0, -22))):
            px, py = pts_xy[vid]
            cv.draw_label(
                px,
                py,
                vid,
                cx,
                cy,
                hx,
                offset_px=off,
                size_px=18,
                color=EXPLORER_WHITE,
                alpha=lbl_a,
            )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.16)
        _draw_left_scrim_scaled(im, width_720=430.0, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="Golden Sections Begin Here",
            kicker="LEVEL 2  ·  ORIENTATION",
            title_alpha=hud_a,
        )
        draw_left_tally(
            im,
            points=203,
            lines=10,
            circles=16,
            alpha=hud_a,
            y_top_720=132,
            extras=[
                ("GOLDEN SECTIONS (EXPLICIT)", "50  (34)", EXPLORER_GOLD),
                ("ROOT-5 POINTS", f"{len(rad5_ids)}", SECTION_AMBER),
            ],
            math_extra=("PROGRESSIVE CHAINS", mj["l2_k"]),
        )
        return im.tobytes()

    # KF03: Hide all 16 circles -> 10 hex-angle lines alone give ZERO golden sections
    u = _cue_u(t, c_k3)
    eu = smoothstep(u)
    cx = _lerp(-1.16, -1.32, eu)
    cy = _lerp(0.02, 0.06, eu)
    hx = _log_lerp(4.92, 5.42, eu)

    pts_xy = l2["pts_xy"]  # type: ignore[assignment]
    pt_line_deg: dict[str, int] = l2["pt_line_deg"]  # type: ignore[assignment]
    lines = l2["lines"]  # type: ignore[assignment]
    circles: list[dict[str, object]] = l2["circles"]  # type: ignore[assignment]
    golden_segs = l2["golden_segs"]  # type: ignore[assignment]

    cv = ExplorerCanvas(w, h, ss=2)
    fade_away = 1.0 - smoothstep(u / 0.30)
    if fade_away > 0.02:
        for ci in circles:
            cv.draw_circle_static(
                ci["center"],  # type: ignore[arg-type]
                float(ci["r"]),  # type: ignore[arg-type]
                cx,
                cy,
                hx,
                color=EXPLORER_CIRCLE,
                alpha=int(130 * fade_away),
                width_px=1.45,
            )
        for idx, (p0, p1, p2) in enumerate(golden_segs):
            c_a = SECTION_GOLD if (idx % 2 == 0) else SECTION_AMBER
            c_b = SECTION_AMBER if (idx % 2 == 0) else SECTION_GOLD
            cv.draw_segment(p0, p1, cx, cy, hx, color=c_a, alpha=int(180 * fade_away), width_px=3.2)
            cv.draw_segment(p1, p2, cx, cy, hx, color=c_b, alpha=int(180 * fade_away), width_px=3.2)

    # 10 hex-angle cyan lines sweep subtly across the frame
    for idx, li in enumerate(lines):
        pulse = 1.0 + 0.35 * math.exp(-(((u - (0.32 + idx * 0.055)) / 0.08) ** 2))
        cv.draw_ray_line(
            li["p1"],  # type: ignore[arg-type]
            li["p2"],  # type: ignore[arg-type]
            1.0,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=min(255, int(195 * pulse)),
            width_px=2.0 + 0.6 * (pulse - 1.0),
            tip_glow=False,
        )

    n_ll = 0
    for pid, (px, py) in pts_xy.items():
        if pid in ("A", "B"):
            continue
        if pt_line_deg.get(pid, 0) >= 2:
            n_ll += 1
            cv.draw_point(px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    for sid, off in (("A", (-16, 16)), ("B", (16, 16))):
        px, py = pts_xy[sid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
        cv.draw_label(px, py, sid, cx, cy, hx, offset_px=off, size_px=19, color=EXPLORER_SEED)

    im = cv.finish().convert("RGB")
    hud_a = smoothstep(u / 0.14)
    circ_disp = int(round(16 * fade_away))
    _draw_left_scrim_scaled(im, width_720=450.0, fade_alpha=hud_a)
    draw_tv_overlay(
        im,
        title="No Circles, No Gold",
        kicker="LEVEL 2  ·  CIRCLES HIDDEN",
        title_alpha=hud_a,
    )
    draw_left_tally(
        im,
        points=n_ll,
        lines=10,
        circles=circ_disp,
        alpha=hud_a,
        y_top_720=132,
        extras=[
            ("LLL GOLDEN SECTIONS", "0", EXPLORER_CORAL),
        ],
        math_extra=("SIX HEX ANGLES", mj["l2_ang"]),
    )
    return im.tobytes()


def _act2_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 2: All Crossings vs. Golden (~1% Bijection) at Super-Hub W (KF04–05)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    w385: dict[str, object] = _W["w385"]  # type: ignore[assignment]
    w2250: dict[str, object] = _W["w2250"]  # type: ignore[assignment]

    c_k4 = _find_cue(act, "KF04_W_385X_BIJECTION")
    c_k5 = _find_cue(act, "KF05_W_2250X_MICROSCOPE")

    if t < c_k5[0]:
        u = _cue_u(t, c_k4)
        eu = smoothstep(u)
        hx = _log_lerp(0.0385, 0.0292, eu)
        cx = _lerp(-0.0024, 0.0010, eu)
        cy = _lerp(_WY - 0.0010, _WY + 0.0008, eu)
        im = _render_w_385_frame(
            cx,
            cy,
            hx,
            w,
            h,
            star_progress=smoothstep(u / 0.28),
            star_alpha=122,
            gold_alpha=int(round(255 * smoothstep((u - 0.12) / 0.24))),
            show_beacon=True,
            beacon_alpha=smoothstep(u / 0.18),
        )
        st: dict[str, int] = w385["stats"]  # type: ignore[assignment]
        g_pct = 100.0 * st["golden_pts"] / max(1, st["unique_pts"])
        hud_a = smoothstep(u / 0.16)
        _draw_left_scrim_scaled(im, width_720=465.0, alpha_max=242, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="One Percent in Gold",
            kicker="LEVEL 3  ·  385× AT HUB W",
            title_alpha=hud_a,
        )
        _draw_left_rows_scaled(
            im,
            [
                (
                    "ACTIVE CURVES",
                    f"{st['active_lines']} L  ·  {st['active_circles']} C",
                    EXPLORER_LINE,
                ),
                ("UNIQUE CROSSINGS", f"{st['unique_pts']:,}", EXPLORER_WHITE),
                ("GOLDEN POINTS", f"{st['golden_pts']:,}  ({g_pct:.2f}%)", EXPLORER_GOLD),
            ],
            y_top_720=146,
            row_step_720=66,
            math_block=mj["w_385"],
            math_label="SUPER-HUB W",
            math_gap_720=18,
            row_alphas=[
                smoothstep(u / 0.16),
                smoothstep((u - 0.08) / 0.18),
                smoothstep((u - 0.18) / 0.18),
            ],
            math_alpha=smoothstep((u - 0.12) / 0.18),
        )
        return im.tobytes()

    # KF05: Zero-blur 2,250x vector microscope at W
    u = _cue_u(t, c_k5)
    eu = smoothstep(u)
    hx = _log_lerp(0.0072, 0.0052, eu)
    cx = _lerp(-0.00045, 0.00028, eu)
    cy = _lerp(_WY + 0.00028, _WY - 0.00022, eu)
    im = _render_w_2250_frame(
        cx,
        cy,
        hx,
        w,
        h,
        hub_alpha=smoothstep((u - 0.12) / 0.22),
        gold_alpha=smoothstep((u - 0.26) / 0.24),
        beacon_alpha=smoothstep(u / 0.18),
    )
    hud_a = smoothstep(u / 0.15)
    _draw_left_scrim_scaled(im, width_720=465.0, alpha_max=240, fade_alpha=hud_a)
    draw_tv_overlay(
        im,
        title="Every Crossing Resolved",
        kicker="LEVEL 3  ·  2,250× MICROSCOPE",
        title_alpha=hud_a,
    )
    _draw_left_rows_scaled(
        im,
        [
            (
                "ACTIVE CURVES",
                f"{int(w2250['active_lines_can'])} L  ·  {int(w2250['active_circles_can'])} C",  # type: ignore[arg-type]
                EXPLORER_CIRCLE,
            ),
            ("UNIQUE CROSSINGS", "29,292", EXPLORER_WHITE),
            ("MULTI-CURVE HUBS", "6,430", EXPLORER_TEAL),
            ("GOLDEN POINTS", "313  (1.07%)", EXPLORER_GOLD),
        ],
        y_top_720=144,
        row_step_720=62,
        math_block=mj["w_2250"],
        math_label="SUPER-HUB W",
        math_gap_720=14,
        row_alphas=[
            smoothstep(u / 0.14),
            smoothstep((u - 0.08) / 0.16),
            smoothstep((u - 0.16) / 0.18),
            smoothstep((u - 0.26) / 0.18),
        ],
        math_alpha=smoothstep((u - 0.10) / 0.16),
    )
    return im.tobytes()


def _act3_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 3: The Golden Galaxy & 6 Radical Scale Families (KF06–08)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    s = float(_W["s"])  # type: ignore[arg-type]
    gx, gy, gw = _W["golden"]  # type: ignore[misc]
    mj: dict[str, object] = _W["mj"]  # type: ignore[assignment]

    c_k6 = _find_cue(act, "KF06_GOLDEN_GALAXY_FULL")
    c_k7 = _find_cue(act, "KF07_GOLDEN_GALAXY_122X")
    c_k8 = _find_cue(act, "KF08_PROVENANCE_SCALES")

    # KF06: Full 1.747B white Just Points cloud -> fade 99.38% to 0.62% Golden Galaxy
    if t < c_k7[0]:
        u = _cue_u(t, c_k6)
        eu = smoothstep(u)
        cx = _lerp(-2.05, -1.62, eu)
        cy = _lerp(0.10, -0.06, eu)
        hx = _log_lerp(9.4, 7.35, eu)
        im_gold = render_golden_field_native(gx, gy, gw, cx, cy, hx, w, h, palette="gold")
        pc_pts: np.ndarray | None = _W.get("pc_pts_hx18")  # type: ignore[assignment]
        if pc_pts is not None and u < 0.34:
            fade_w = 1.0 - smoothstep((u - 0.10) / 0.24)
            g_arr = np.asarray(im_gold, dtype=np.float32)
            mix = pc_pts * fade_w + g_arr * (1.0 - fade_w * 0.82)
            im = Image.fromarray(np.clip(mix, 0.0, 255.0).astype(np.uint8), mode="RGB")
        else:
            im = im_gold
        hud_a = smoothstep(u / 0.16)
        _draw_left_scrim_scaled(im, width_720=450.0, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="The Golden Galaxy",
            kicker="LEVEL 3  ·  FULL FIELD",
            title_alpha=hud_a,
        )
        _draw_left_rows_scaled(
            im,
            [
                ("CERTIFIED SECTIONS", "46,534,968", EXPLORER_GOLD),
                ("UNIQUE GOLDEN POINTS", "10,694,683", SECTION_AMBER),
                ("SHARE OF LEVEL 3", "0.62%", EXPLORER_WHITE),
                ("FALSE POSITIVES", "0", EXPLORER_TEAL),
            ],
            y_top_720=152,
            row_step_720=70,
            val_size_720=32,
            row_alphas=[
                smoothstep(u / 0.16),
                smoothstep((u - 0.10) / 0.16),
                smoothstep((u - 0.22) / 0.16),
                smoothstep((u - 0.34) / 0.16),
            ],
        )
        return im.tobytes()

    # KF07: Native exact-viewport zoom into 122x golden stars on carrier lines
    if t < c_k8[0]:
        u = _cue_u(t, c_k7)
        eu = smoothstep(u)
        hx = _log_lerp(0.154, 0.095, eu)
        cx = _lerp(-0.042, -0.018, eu)
        cy = _lerp(_WY + 0.008, _WY - 0.002, eu)
        mag = int(round(13.42 / hx))
        im = render_golden_field_native(
            gx, gy, gw, cx, cy, hx, w, h, palette="gold", star_radius_px=1.65 * s
        )
        ec = ExplorerCanvas(w, h, ss=2, transparent=True)
        ba = int(round(255 * smoothstep(u / 0.20)))
        ec.draw_point(
            0.0, _WY, cx, cy, hx, radius_px=3.6, ring_px=2.0, alpha=ba, fill_color=EXPLORER_WHITE
        )
        ec.draw_label(
            0.0,
            _WY,
            "W",
            cx,
            cy,
            hx,
            offset_px=(20, -26),
            size_px=20,
            color=EXPLORER_WHITE,
            alpha=ba,
        )
        im = composite_explorer_over_rgb(im, ec.finish())
        hud_a = smoothstep(u / 0.16)
        _draw_left_scrim_scaled(im, width_720=460.0, alpha_max=238, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="Stars on Carrier Lines",
            kicker="GOLDEN FIELD  ·  NATIVE ZOOM",
            title_alpha=hud_a,
        )
        _draw_left_rows_scaled(
            im,
            [
                ("MAGNIFICATION", f"{mag:,}×", EXPLORER_GOLD),
                ("RENDER", "Native exact viewport", EXPLORER_WHITE),
            ],
            y_top_720=152,
            row_step_720=68,
            math_block=mj["z_122"],  # type: ignore[arg-type]
            math_gap_720=18,
            math_alpha=smoothstep((u - 0.18) / 0.20),
        )
        return im.tobytes()

    # KF08: Provenance breakdown + 6 radical scale families colored directly from real L3 data
    u = _cue_u(t, c_k8)
    eu = smoothstep(u)
    cx = _lerp(-2.12, -1.72, eu)
    cy = _lerp(0.08, -0.05, eu)
    hx = _log_lerp(8.55, 6.85, eu)
    fam_weights = [smoothstep((u - 0.08 - fi * 0.065) / 0.22) for fi in range(6)]
    im = _render_scale_family_field_fast(cx, cy, hx, w, h, fam_weights)

    hud_a = smoothstep(u / 0.14)
    _draw_left_scrim_scaled(im, width_720=515.0, alpha_max=242, fade_alpha=hud_a)
    draw_tv_overlay(
        im,
        title="Six Radical Families",
        kicker="PROVENANCE & SCALES",
        title_alpha=hud_a,
    )

    f_hdr = _load_font(max(10, int(round(12 * s))), bold=True)
    f_num = _load_font(max(14, int(round(20 * s))), bold=True)
    f_sm = _load_font(max(14, int(round(20 * s))), bold=True)
    safe_y = _safe_bot_y(w) - int(round(6 * s))
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    x0 = int(round(48 * s))
    y = int(round(136 * s))
    od.text(
        (x0, y),
        "SECTION PROVENANCE (46,534,968)",
        fill=(176, 190, 212, int(235 * hud_a)),
        font=f_hdr,
    )
    y += int(round(20 * s))
    prov_rows = [
        ("LLL", "30,819,408", (247, 138, 18)),
        ("LLC", "6,234,850", EXPLORER_GOLD),
        ("LCC", "5,079,674", EXPLORER_LINE),
        ("CCC", "4,401,036", EXPLORER_CIRCLE),
    ]
    for i, (lbl, val, col) in enumerate(prov_rows):
        ra = smoothstep((u - i * 0.04) / 0.14)
        od.text((x0, y), lbl, fill=(*col, int(255 * ra)), font=f_num)
        od.text((x0 + int(round(68 * s)), y), val, fill=(242, 246, 252, int(255 * ra)), font=f_num)
        y += int(round(27 * s))

    y += int(round(8 * s))
    od.line(
        [(x0, y), (x0 + int(round(340 * s)), y)],
        fill=(86, 106, 134, int(185 * hud_a)),
        width=max(1, int(round(s))),
    )
    y += int(round(10 * s))
    od.text(
        (x0, y),
        "6 RADICAL SCALE FAMILIES (PROGRESSIVE)",
        fill=(176, 190, 212, int(235 * hud_a)),
        font=f_hdr,
    )
    y += int(round(22 * s))
    _paste_rgba_scaled(im, ov, 0, 0)

    fam_meta = [
        ("282,802", (255, 209, 102)),
        ("363,530  (6.44%)", (46, 213, 155)),
        ("229,498", (76, 201, 240)),
        ("212,996", (192, 132, 252)),
        ("239,932", (251, 146, 60)),
        ("41,160", (255, 77, 255)),
    ]
    scale_imgs: list[Image.Image] = mj["scales"]  # type: ignore[assignment]
    ov2 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od2 = ImageDraw.Draw(ov2)
    row_h_px = int(round(42 * s))
    sw_off = int(round(7 * s))
    sw_sz = int(round(12 * s))
    for idx, ((cnt, col), mj_img) in enumerate(zip(fam_meta, scale_imgs, strict=True)):
        if y + int(round(32 * s)) > safe_y:
            break
        fa = fam_weights[idx]
        if fa > 0.02:
            od2.rectangle(
                [(x0, y + sw_off), (x0 + sw_sz, y + sw_off + sw_sz)],
                fill=(*col, int(255 * fa)),
            )
            _paste_rgba_scaled(
                im,
                mj_img,
                x0 + int(round(22 * s)),
                y + (int(round(28 * s)) - mj_img.height) // 2,
                alpha=fa,
            )
            od2.text(
                (x0 + int(round(206 * s)), y + int(round(3 * s))),
                cnt,
                fill=(238, 244, 252, int(255 * fa)),
                font=f_sm,
            )
        y += row_h_px
    _paste_rgba_scaled(im, ov2, 0, 0)
    return im.tobytes()


def _act4_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 4: Peeling Derivative Clones (Thales Strips & Concurrent Pencil, KF09–10)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    lsigs: np.ndarray = _W["lsigs"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    c_k9 = _find_cue(act, "KF09_THALES_PARALLEL_STRIP")
    c_k10 = _find_cue(act, "KF10_CONCURRENT_PENCIL")

    # KF09: Real L3 3-parallel Thales strip (L12 cut by L1044 · L617 · L519) — ZERO arches
    if t < c_k10[0]:
        u = _cue_u(t, c_k9)
        eu = smoothstep(u)
        td: dict[str, object] = _W["thales"]  # type: ignore[assignment]
        rep_id: int = td["rep_id"]  # type: ignore[assignment]
        par_ids: list[int] = td["par_ids"]  # type: ignore[assignment]
        pts_ok: list[tuple[float, float]] = td["pts_ok"]  # type: ignore[assignment]
        extra_trans: list[int] = td["extra_trans"]  # type: ignore[assignment]

        cx = _lerp(-1.10, -0.84, eu)
        cy = _lerp(0.05, -0.04, eu)
        hx = _log_lerp(3.15, 2.58, eu)

        cv = ExplorerCanvas(w, h, ss=2)
        _draw_l2_ghost(
            cv, l2, cx, cy, hx, line_alpha=52, circ_alpha=36, pt_alpha=0, show_seeds=False
        )

        # Extra real transversals arrive sequentially after main L12 golden interval completes
        for idx, tid in enumerate(extra_trans):
            tu = smoothstep((u - 0.44 - idx * 0.14) / 0.16)
            if tu <= 0.005:
                continue
            p1, p2 = _line_endpoints_from_abc(*lsigs[tid])
            cv.draw_ray_line(
                p1,
                p2,
                tu,
                cx,
                cy,
                hx,
                color=EXPLORER_LINE,
                alpha=95,
                width_px=1.35,
                tip_glow=(tu < 0.99),
            )
            t_ok = [
                p for p in (_intersect_two_lines(lsigs[tid], lsigs[lid]) for lid in par_ids) if p
            ]
            if len(t_ok) == 3 and tu > 0.35:
                su = smoothstep((tu - 0.35) / 0.65)
                _draw_2d_section_segments(
                    cv, t_ok, cx, cy, hx, width_px=3.0, alpha=165, progress=su
                )
                for px, py in t_ok:
                    cv.draw_point(
                        px,
                        py,
                        cx,
                        cy,
                        hx,
                        radius_px=PT_R_720,
                        ring_px=PT_RING_720,
                        alpha=int(210 * su),
                    )

        # 3 exact parallel L3 lines (L1044, L617, L519 at 46.9493 deg) draw sequentially
        lbl_offsets = [(-18, -36), (34, -22), (48, 22)]
        for idx, (lid, off) in enumerate(zip(par_ids, lbl_offsets, strict=True)):
            lu = smoothstep((u - idx * 0.08) / 0.18)
            if lu <= 0.005:
                continue
            p1, p2 = _line_endpoints_from_abc(*lsigs[lid])
            cv.draw_ray_line(
                p1,
                p2,
                lu,
                cx,
                cy,
                hx,
                color=EXPLORER_TEAL,
                alpha=235,
                width_px=2.3,
                tip_glow=(lu < 0.99),
            )
            ip = _intersect_two_lines(lsigs[rep_id], lsigs[lid])
            if ip is not None and lu > 0.55:
                cv.draw_label(
                    ip[0],
                    ip[1],
                    f"L{lid}",
                    cx,
                    cy,
                    hx,
                    offset_px=off,
                    size_px=15,
                    color=EXPLORER_TEAL,
                    alpha=int(255 * smoothstep((lu - 0.55) / 0.45)),
                )

        # Primary carrier line L12 & alternating Gold/Amber golden segments (ZERO arches)
        ru = smoothstep((u - 0.16) / 0.18)
        if ru > 0.005:
            p1r, p2r = _line_endpoints_from_abc(*lsigs[rep_id])
            cv.draw_ray_line(
                p1r,
                p2r,
                ru,
                cx,
                cy,
                hx,
                color=EXPLORER_LINE,
                alpha=210,
                width_px=1.8,
                tip_glow=(ru < 0.99),
            )
        seg_u = smoothstep((u - 0.28) / 0.20)
        _draw_2d_section_segments(cv, pts_ok, cx, cy, hx, width_px=4.8, alpha=255, progress=seg_u)
        pt_u = smoothstep((u - 0.26) / 0.16)
        if pt_u > 0.02:
            for px, py in pts_ok:
                cv.draw_highlight_point(
                    px,
                    py,
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_GOLD,
                    alpha=int(235 * pt_u),
                    outer_radius_px=6.4,
                )
                cv.draw_point(
                    px,
                    py,
                    cx,
                    cy,
                    hx,
                    radius_px=PT_R_720 + 0.4,
                    ring_px=PT_RING_720,
                    alpha=int(255 * pt_u),
                    fill_color=EXPLORER_WHITE,
                )
            cv.draw_label(
                pts_ok[2][0] + 0.62,
                pts_ok[2][1] - 0.36,
                "L12",
                cx,
                cy,
                hx,
                offset_px=(12, -20),
                size_px=16,
                color=EXPLORER_LINE,
                alpha=int(255 * pt_u),
            )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.15)
        _draw_left_scrim_scaled(im, width_720=430.0, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="Parallel Strips Copy the Ratio",
            kicker="DERIVATIVE PEEL  ·  THALES",
            title_alpha=hud_a,
        )
        _draw_left_rows_scaled(
            im,
            [
                ("UNIQUE 3-PARALLEL STRIPS", "352", EXPLORER_TEAL),
                ("SECTIONS PEELED", "5,519,106", EXPLORER_GOLD),
                ("AMPLIFICATION", "15,679×", SECTION_AMBER),
            ],
            y_top_720=150,
            row_step_720=68,
            math_block=mj["thales"],
            math_gap_720=18,
            row_alphas=[
                smoothstep(u / 0.16),
                smoothstep((u - 0.12) / 0.18),
                smoothstep((u - 0.24) / 0.18),
            ],
            math_alpha=smoothstep((u - 0.18) / 0.18),
        )
        return im.tobytes()

    # KF10: Real L3 concurrent 3-ray pencil (L0 · L137 · L218 at Seed B) — ZERO arches
    u = _cue_u(t, c_k10)
    eu = smoothstep(u)
    pd: dict[str, object] = _W["pencil"]  # type: ignore[assignment]
    rep_id = pd["rep_id"]  # type: ignore[assignment]
    ray_ids: list[int] = pd["ray_ids"]  # type: ignore[assignment]
    pts_ok = pd["pts_ok"]  # type: ignore[assignment]
    chosen_par: list[int] = pd["chosen_par"]  # type: ignore[assignment]

    cx = _lerp(-0.78, -0.56, eu)
    cy = _lerp(-0.42, -0.28, eu)
    hx = _log_lerp(2.62, 2.15, eu)

    cv = ExplorerCanvas(w, h, ss=2)
    _draw_l2_ghost(cv, l2, cx, cy, hx, line_alpha=46, circ_alpha=32, pt_alpha=0, show_seeds=False)

    # Extra real parallel transversals cut by the same 3-ray pencil at Seed B
    for idx, tid in enumerate(chosen_par):
        tu = smoothstep((u - 0.44 - idx * 0.14) / 0.16)
        if tu <= 0.005:
            continue
        p1, p2 = _line_endpoints_from_abc(*lsigs[tid])
        cv.draw_ray_line(
            p1,
            p2,
            tu,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=95,
            width_px=1.35,
            tip_glow=(tu < 0.99),
        )
        t_ok = [p for p in (_intersect_two_lines(lsigs[tid], lsigs[lid]) for lid in ray_ids) if p]
        if len(t_ok) == 3 and tu > 0.35:
            su = smoothstep((tu - 0.35) / 0.65)
            _draw_2d_section_segments(cv, t_ok, cx, cy, hx, width_px=3.0, alpha=165, progress=su)
            for px, py in t_ok:
                cv.draw_point(
                    px,
                    py,
                    cx,
                    cy,
                    hx,
                    radius_px=PT_R_720,
                    ring_px=PT_RING_720,
                    alpha=int(210 * su),
                )

    # 3 concurrent rays through Seed B=(0.5, 0) draw sequentially in magenta
    ray_offs = [(6, -24), (-48, -22), (38, 10)]
    for idx, (lid, off) in enumerate(zip(ray_ids, ray_offs, strict=True)):
        lu = smoothstep((u - idx * 0.08) / 0.18)
        if lu <= 0.005:
            continue
        p1, p2 = _line_endpoints_from_abc(*lsigs[lid])
        cv.draw_ray_line(
            p1,
            p2,
            lu,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=230,
            width_px=2.2,
            tip_glow=(lu < 0.99),
        )
        ip = _intersect_two_lines(lsigs[rep_id], lsigs[lid])
        if ip is not None and lu > 0.55:
            lx = ip[0] + (0.65 if lid == 0 else (0.18 if lid == 218 else 0.0))
            ly = ip[1] + (0.58 if lid == 218 else 0.0)
            cv.draw_label(
                lx,
                ly,
                f"L{lid}",
                cx,
                cy,
                hx,
                offset_px=off,
                size_px=15,
                color=EXPLORER_CIRCLE,
                alpha=int(255 * smoothstep((lu - 0.55) / 0.45)),
            )

    ru = smoothstep((u - 0.18) / 0.18)
    if ru > 0.005:
        p1r, p2r = _line_endpoints_from_abc(*lsigs[rep_id])
        cv.draw_ray_line(
            p1r,
            p2r,
            ru,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=215,
            width_px=1.8,
            tip_glow=(ru < 0.99),
        )
    seg_u = smoothstep((u - 0.28) / 0.20)
    _draw_2d_section_segments(cv, pts_ok, cx, cy, hx, width_px=4.8, alpha=255, progress=seg_u)
    pt_u = smoothstep((u - 0.26) / 0.16)
    if pt_u > 0.02:
        for px, py in pts_ok:
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_GOLD, alpha=int(235 * pt_u), outer_radius_px=6.4
            )
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                hx,
                radius_px=PT_R_720 + 0.4,
                ring_px=PT_RING_720,
                alpha=int(255 * pt_u),
                fill_color=EXPLORER_WHITE,
            )

    # Vertex Seed B
    cv.draw_point(
        0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720 + 0.8, ring_px=SEED_RING_720, is_seed=True
    )
    cv.draw_label(0.5, 0.0, "B", cx, cy, hx, offset_px=(16, -22), size_px=19, color=EXPLORER_SEED)

    im = cv.finish().convert("RGB")
    hud_a = smoothstep(u / 0.15)
    _draw_left_scrim_scaled(im, width_720=440.0, fade_alpha=hud_a)
    draw_tv_overlay(
        im,
        title="Rays Multiply the Ratio",
        kicker="DERIVATIVE PEEL  ·  PENCILS",
        title_alpha=hud_a,
    )
    _draw_left_rows_scaled(
        im,
        [
            ("CONCURRENT 3-RAY PENCILS", "4,270,511", EXPLORER_CIRCLE),
            ("COMBINED PEELED", "9,789,617  (21.04%)", EXPLORER_GOLD),
        ],
        y_top_720=152,
        row_step_720=70,
        math_block=mj["pencil"],
        math_gap_720=18,
        row_alphas=[smoothstep(u / 0.16), smoothstep((u - 0.18) / 0.20)],
        math_alpha=smoothstep((u - 0.22) / 0.20),
    )
    return im.tobytes()


def _act5_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    """Act 5: LLL = 0 sqrt(5)-Free First-Birth Theorem (KF11–14, strictly 2D)."""
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    lsigs: np.ndarray = _W["lsigs"]  # type: ignore[assignment]
    csigs: np.ndarray = _W["csigs"]  # type: ignore[assignment]
    l_free: np.ndarray = _W["l_free"]  # type: ignore[assignment]
    c_free: np.ndarray = _W["c_free"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    c_k11 = _find_cue(act, "KF11_RAD5_FREE_POOL")
    c_k12 = _find_cue(act, "KF12_FIRST_BIRTH_CCC")
    c_k13 = _find_cue(act, "KF13_FIRST_BIRTH_CHORD")
    c_k14 = _find_cue(act, "KF14_FIRST_BIRTH_L2_ONLY")

    # KF11: Native C99 render of ONLY the 12,974 sqrt(5)-free lines & 24,033 sqrt(5)-free circles
    if t < c_k12[0]:
        u = _cue_u(t, c_k11)
        eu = smoothstep(u)
        cx = _lerp(-2.05, -1.62, eu)
        cy = _lerp(0.08, -0.05, eu)
        hx = _log_lerp(9.2, 7.35, eu)
        ls = lsigs[l_free]
        cs = csigs[c_free]
        c_ramp = smoothstep((u - 0.16) / 0.28)
        im = render_l3_structures_native(
            ls[:, 0],
            ls[:, 1],
            ls[:, 2],
            cs[:, 0],
            cs[:, 1],
            cs[:, 2],
            cx=cx,
            cy=cy,
            half_x=hx,
            w=w,
            h=h,
            mode="lines" if c_ramp < 0.02 else "combined",
            l_gain=1.02,
            c_gain=1.08 * c_ramp,
            gamma=1.80,
        )
        ov = ExplorerCanvas(w, h, ss=2, transparent=True)
        ov.draw_point(-0.5, 0.0, cx, cy, hx, radius_px=2.2, ring_px=1.0, is_seed=True)
        ov.draw_point(0.5, 0.0, cx, cy, hx, radius_px=2.2, ring_px=1.0, is_seed=True)
        im = composite_explorer_over_rgb(im, ov.finish())
        hud_a = smoothstep(u / 0.14)
        _draw_left_scrim_scaled(im, width_720=455.0, alpha_max=235, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="No Gold From Lines Alone",
            kicker="FIRST-BIRTH THEOREM",
            title_alpha=hud_a,
        )
        _draw_left_rows_scaled(
            im,
            [
                ("LLL FIRST BIRTHS", "0", EXPLORER_CORAL),
                ("CIRCLE-BORN BIRTHS", "576,830  (30,552 classes)", EXPLORER_GOLD),
                ("CCC  ·  LCC  ·  LLC", "281k · 183k · 112k", EXPLORER_CIRCLE),
                ("ROOT-5-FREE LINES", "12,974", EXPLORER_LINE),
                ("ROOT-5-FREE CIRCLES", "24,033", EXPLORER_CIRCLE),
            ],
            y_top_720=144,
            row_step_720=64,
            val_size_720=26,
            divider_after=0,
            row_alphas=[
                smoothstep(u / 0.14),
                smoothstep((u - 0.18) / 0.18),
                smoothstep((u - 0.26) / 0.18),
                smoothstep((u - 0.06) / 0.16),
                smoothstep((u - 0.20) / 0.18),
            ],
        )
        return im.tobytes()

    # KF12: Real orbit_0000 / L0 cut by C24670 · C1114 · C1114 (CCC first birth, ZERO arches)
    if t < c_k13[0]:
        u = _cue_u(t, c_k12)
        dur = max(0.01, c_k12[1] - c_k12[0])
        eu = smoothstep(u)
        c_big = csigs[24670]  # (-3.23205, 0, 7.48203)
        c_sml = csigs[1114]  # (-3.23205, 0, 3.34607)
        cx = _lerp(-9.55, -8.75, eu)
        cy = _lerp(0.18, -0.10, eu)
        hx = _log_lerp(12.6, 10.3, eu)

        cv = ExplorerCanvas(w, h, ss=2)
        _draw_l2_ghost(
            cv, l2, cx, cy, hx, line_alpha=56, circ_alpha=46, pt_alpha=0, show_seeds=True
        )

        # Carrier L0 (y = 0) bidirectional ray
        p1r, p2r = _line_endpoints_from_abc(*lsigs[0])
        ru = smoothstep(u / 0.18)
        cv.draw_ray_line(
            p1r,
            p2r,
            ru,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=210,
            width_px=1.9,
            tip_glow=(ru < 0.99),
        )

        # Circles sweep CCW from exact crossing anchors P0 and P2
        cb_u = smoothstep((u - 0.08) / 0.24)
        cv.draw_ccw_circle(
            (float(c_big[0]), float(c_big[1])),
            _CCC_PTS[0],
            cb_u,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=225,
            width_px=2.3,
            tip_glow=(cb_u < 0.99),
        )
        cs_u = smoothstep((u - 0.20) / 0.24)
        cv.draw_ccw_circle(
            (float(c_sml[0]), float(c_sml[1])),
            _CCC_PTS[2],
            cs_u,
            cx,
            cy,
            hx,
            color=EXPLORER_TEAL,
            alpha=225,
            width_px=2.3,
            tip_glow=(cs_u < 0.99),
        )

        # Center mark for both concentric circles
        if cb_u > 0.05:
            cv.draw_highlight_point(
                float(c_big[0]),
                float(c_big[1]),
                cx,
                cy,
                hx,
                color=EXPLORER_CIRCLE,
                alpha=int(235 * cb_u),
                outer_radius_px=5.2,
            )
            cv.draw_point(
                float(c_big[0]),
                float(c_big[1]),
                cx,
                cy,
                hx,
                radius_px=2.4,
                ring_px=1.2,
                alpha=int(255 * cb_u),
                fill_color=EXPLORER_WHITE,
            )
        if cb_u > 0.55:
            cv.draw_label(
                float(c_big[0]) + float(c_big[2]) * 0.22,
                float(c_big[2]) * 0.62,
                "C24670",
                cx,
                cy,
                hx,
                offset_px=(12, 8),
                size_px=16,
                color=EXPLORER_CIRCLE,
                alpha=int(255 * smoothstep((cb_u - 0.55) / 0.45)),
            )
        if cs_u > 0.55:
            cv.draw_label(
                float(c_sml[0]),
                float(c_sml[2]) * 0.96,
                "C1114",
                cx,
                cy,
                hx,
                offset_px=(8, -22),
                size_px=16,
                color=EXPLORER_TEAL,
                alpha=int(255 * smoothstep((cs_u - 0.55) / 0.45)),
            )

        # Strictly 2D alternating Gold & Amber segments along L0 (ZERO arches)
        seg_u = smoothstep((u - 0.42) / 0.22)
        _draw_2d_section_segments(cv, _CCC_PTS, cx, cy, hx, width_px=5.2, alpha=255, progress=seg_u)
        birth_u = (0.32, 0.38, 0.44)
        for pi, (px, py) in enumerate(_CCC_PTS):
            age = (u - birth_u[pi]) * dur
            if age < 0.0:
                continue
            ca = int(round(235 * smoothstep(age / 0.22)))
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_GOLD, alpha=ca, outer_radius_px=6.6
            )
            cv.draw_spark_or_point(
                px, py, age, cx, cy, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720
            )
            cv.draw_label(
                px,
                py,
                f"P{pi}",
                cx,
                cy,
                hx,
                offset_px=(0, 22 if pi != 1 else -24),
                size_px=15,
                color=EXPLORER_WHITE,
                alpha=ca,
            )
        if ru > 0.55:
            cv.draw_label(
                1.4,
                0.0,
                "L0",
                cx,
                cy,
                hx,
                offset_px=(0, -22),
                size_px=15,
                color=EXPLORER_LINE,
                alpha=int(255 * smoothstep((ru - 0.55) / 0.45)),
            )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.14)
        _draw_left_scrim_scaled(im, width_720=430.0, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="Born From Three Circles",
            kicker="FIRST BIRTH  ·  CCC",
            title_alpha=hud_a,
        )
        _draw_left_rows_scaled(
            im,
            [
                ("CARRIER  ·  CUTTERS", "L0  ·  C24670 · C1114 · C1114", EXPLORER_CIRCLE),
                ("CCC FIRST BIRTHS", "281,424", EXPLORER_GOLD),
            ],
            y_top_720=152,
            row_step_720=68,
            val_size_720=24,
            math_block=mj["ccc_x"],
            math_gap_720=18,
            row_alphas=[smoothstep(u / 0.16), smoothstep((u - 0.22) / 0.18)],
            math_alpha=smoothstep((u - 0.34) / 0.18),
        )
        return im.tobytes()

    # KF13: Real orbit_0032 / L59 cut by C12 · L13444 · C12 (internal chord cut, ZERO arches)
    if t < c_k14[0]:
        u = _cue_u(t, c_k13)
        dur = max(0.01, c_k13[1] - c_k13[0])
        eu = smoothstep(u)
        c12 = csigs[12]  # (-1.5, 0, sqrt(3))
        cx = _lerp(-2.55, -2.18, eu)
        cy = _lerp(-0.88, -0.72, eu)
        hx = _log_lerp(4.82, 3.92, eu)

        cv = ExplorerCanvas(w, h, ss=2)
        _draw_l2_ghost(
            cv, l2, cx, cy, hx, line_alpha=54, circ_alpha=40, pt_alpha=0, show_seeds=True
        )

        # Cutting circle C12 sweeps CCW from P0
        cc_u = smoothstep(u / 0.24)
        cv.draw_ccw_circle(
            (float(c12[0]), float(c12[1])),
            _CHORD_PTS[0],
            cc_u,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=235,
            width_px=2.4,
            tip_glow=(cc_u < 0.99),
        )
        if cc_u > 0.50:
            cv.draw_label(
                float(c12[0]) - float(c12[2]) * 0.72,
                float(c12[1]) + float(c12[2]) * 0.72,
                "C12",
                cx,
                cy,
                hx,
                offset_px=(-28, -16),
                size_px=16,
                color=EXPLORER_CIRCLE,
                alpha=int(255 * smoothstep((cc_u - 0.50) / 0.50)),
            )

        # Cutting line L13444
        cl_u = smoothstep((u - 0.16) / 0.20)
        if cl_u > 0.005:
            p1c, p2c = _line_endpoints_from_abc(*lsigs[13444])
            cv.draw_ray_line(
                p1c,
                p2c,
                cl_u,
                cx,
                cy,
                hx,
                color=EXPLORER_TEAL,
                alpha=225,
                width_px=2.1,
                tip_glow=(cl_u < 0.99),
            )
            if cl_u > 0.55:
                cv.draw_label(
                    _CHORD_PTS[1][0] + 1.15,
                    _CHORD_PTS[1][1] + 0.12,
                    "L13444",
                    cx,
                    cy,
                    hx,
                    offset_px=(12, 18),
                    size_px=15,
                    color=EXPLORER_TEAL,
                    alpha=int(255 * smoothstep((cl_u - 0.55) / 0.45)),
                )

        # Carrier line L59 + alternating Gold/Amber segments (ZERO arches)
        ru = smoothstep((u - 0.24) / 0.18)
        if ru > 0.005:
            p1r, p2r = _line_endpoints_from_abc(*lsigs[59])
            cv.draw_ray_line(
                p1r,
                p2r,
                ru,
                cx,
                cy,
                hx,
                color=EXPLORER_LINE,
                alpha=210,
                width_px=1.9,
                tip_glow=(ru < 0.99),
            )

        seg_u = smoothstep((u - 0.42) / 0.22)
        _draw_2d_section_segments(
            cv, _CHORD_PTS, cx, cy, hx, width_px=5.0, alpha=255, progress=seg_u
        )
        offs = [(-26, 20), (-28, -18), (18, -20)]
        birth_u = (0.34, 0.40, 0.46)
        for pi, ((px, py), off) in enumerate(zip(_CHORD_PTS, offs, strict=True)):
            age = (u - birth_u[pi]) * dur
            if age < 0.0:
                continue
            ca = int(round(235 * smoothstep(age / 0.22)))
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_GOLD, alpha=ca, outer_radius_px=6.6
            )
            cv.draw_spark_or_point(
                px, py, age, cx, cy, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720
            )
            cv.draw_label(
                px,
                py,
                f"P{pi}",
                cx,
                cy,
                hx,
                offset_px=off,
                size_px=15,
                color=EXPLORER_WHITE,
                alpha=ca,
            )
        if ru > 0.55:
            cv.draw_label(
                _CHORD_PTS[2][0] + 0.72,
                _CHORD_PTS[2][1] + 0.72,
                "L59",
                cx,
                cy,
                hx,
                offset_px=(10, -14),
                size_px=15,
                color=EXPLORER_LINE,
                alpha=int(255 * smoothstep((ru - 0.55) / 0.45)),
            )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.14)
        _draw_left_scrim_scaled(im, width_720=455.0, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="One Line Cuts a Chord",
            kicker="FIRST BIRTH  ·  INTERNAL CHORD",
            title_alpha=hud_a,
        )
        _draw_left_rows_scaled(
            im,
            [
                ("CARRIER  ·  CUTTERS", "L59  ·  C12 · L13444 · C12", EXPLORER_CIRCLE),
                ("INTERNAL CHORD BIRTHS", "17,674  (325 classes)", EXPLORER_GOLD),
                ("EXTERNAL (0–1 / 1–2)", "238,764", EXPLORER_WHITE),
            ],
            y_top_720=146,
            row_step_720=64,
            val_size_720=24,
            math_block=mj["chord_p0"],
            math_label="POINT P0",
            math_gap_720=16,
            row_alphas=[
                smoothstep(u / 0.16),
                smoothstep((u - 0.18) / 0.18),
                smoothstep((u - 0.28) / 0.18),
            ],
            math_alpha=smoothstep((u - 0.34) / 0.18),
        )
        return im.tobytes()

    # KF14: Real orbit_0125 / L366 cut strictly by L0 · C4 · C4 (all L1/L2 cutters, ZERO arches)
    u = _cue_u(t, c_k14)
    dur = max(0.01, c_k14[1] - c_k14[0])
    eu = smoothstep(u)
    c4 = csigs[4]  # (1.5, 0, 2.0) — Level-2 circle
    cx = _lerp(-1.42, -1.16, eu)
    cy = _lerp(-1.08, -0.92, eu)
    hx = _log_lerp(5.48, 4.45, eu)

    cv = ExplorerCanvas(w, h, ss=2)
    _draw_l2_ghost(cv, l2, cx, cy, hx, line_alpha=54, circ_alpha=40, pt_alpha=0, show_seeds=True)

    # Cutting L1 axis L0
    l0_u = smoothstep(u / 0.18)
    p1l, p2l = _line_endpoints_from_abc(*lsigs[0])
    cv.draw_ray_line(
        p1l,
        p2l,
        l0_u,
        cx,
        cy,
        hx,
        color=EXPLORER_TEAL,
        alpha=225,
        width_px=2.2,
        tip_glow=(l0_u < 0.99),
    )
    if l0_u > 0.50:
        cv.draw_label(
            2.75,
            0.0,
            "L0",
            cx,
            cy,
            hx,
            offset_px=(8, -18),
            size_px=15,
            color=EXPLORER_TEAL,
            alpha=int(255 * smoothstep((l0_u - 0.50) / 0.50)),
        )

    # Cutting L2 circle C4 sweeps CCW from P2
    c4_u = smoothstep((u - 0.12) / 0.24)
    cv.draw_ccw_circle(
        (float(c4[0]), float(c4[1])),
        _L2ONLY_PTS[2],
        c4_u,
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=235,
        width_px=2.4,
        tip_glow=(c4_u < 0.99),
    )
    if c4_u > 0.55:
        cv.draw_label(
            float(c4[0]) + float(c4[2]) * 0.62,
            float(c4[1]) + float(c4[2]) * 0.58,
            "C4",
            cx,
            cy,
            hx,
            offset_px=(-10, 8),
            size_px=16,
            color=EXPLORER_CIRCLE,
            alpha=int(255 * smoothstep((c4_u - 0.55) / 0.45)),
        )

    # Carrier L366 + alternating Gold/Amber segments (ZERO arches)
    ru = smoothstep((u - 0.24) / 0.18)
    if ru > 0.005:
        p1r, p2r = _line_endpoints_from_abc(*lsigs[366])
        cv.draw_ray_line(
            p1r,
            p2r,
            ru,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=215,
            width_px=1.9,
            tip_glow=(ru < 0.99),
        )
    seg_u = smoothstep((u - 0.40) / 0.22)
    _draw_2d_section_segments(cv, _L2ONLY_PTS, cx, cy, hx, width_px=5.0, alpha=255, progress=seg_u)
    offs = [(-22, -22), (-24, 22), (18, 18)]
    birth_u = (0.32, 0.38, 0.44)
    for pi, ((px, py), off) in enumerate(zip(_L2ONLY_PTS, offs, strict=True)):
        age = (u - birth_u[pi]) * dur
        if age < 0.0:
            continue
        ca = int(round(235 * smoothstep(age / 0.22)))
        cv.draw_highlight_point(
            px, py, cx, cy, hx, color=EXPLORER_GOLD, alpha=ca, outer_radius_px=6.6
        )
        cv.draw_spark_or_point(
            px, py, age, cx, cy, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720
        )
        cv.draw_label(
            px, py, f"P{pi}", cx, cy, hx, offset_px=off, size_px=15, color=EXPLORER_WHITE, alpha=ca
        )
    if ru > 0.55:
        cv.draw_label(
            -2.3,
            0.53,
            "L366",
            cx,
            cy,
            hx,
            offset_px=(-28, -18),
            size_px=15,
            color=EXPLORER_LINE,
            alpha=int(255 * smoothstep((ru - 0.55) / 0.45)),
        )

    im = cv.finish().convert("RGB")
    hud_a = smoothstep(u / 0.14)
    _draw_left_scrim_scaled(im, width_720=455.0, fade_alpha=hud_a)
    draw_tv_overlay(
        im,
        title="Old Curves, New Gold",
        kicker="FIRST BIRTH  ·  L1 & L2 CUTTERS",
        title_alpha=hud_a,
    )
    _draw_left_rows_scaled(
        im,
        [
            ("CARRIER  ·  CUTTERS", "L366  ·  L0 · C4 · C4", EXPLORER_CIRCLE),
            ("L1/L2-CUTTER BIRTHS", "3,974  (38 classes)", EXPLORER_GOLD),
        ],
        y_top_720=152,
        row_step_720=68,
        val_size_720=24,
        math_block=mj["l2only_r"],
        math_gap_720=20,
        row_alphas=[smoothstep(u / 0.16), smoothstep((u - 0.22) / 0.18)],
        math_alpha=smoothstep((u - 0.34) / 0.18),
    )
    handoff_a = smoothstep((u - 0.84) / 0.10)
    if handoff_a > 0.02:
        _draw_callout_top_right(
            im,
            "The Golden Cathedral  (3D Arches)",
            "NEXT  ·  EPISODE 3",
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
# Promotion Helper (Thumbnail + youtube.json via promote_series_package)
# ---------------------------------------------------------------------------


def _build_ep02_thumbnail(gx: np.ndarray, gy: np.ndarray, gw: np.ndarray) -> Image.Image:
    """Render crisp 1280x720 Episode 2 thumbnail from native Golden Galaxy field."""
    tw, th = 1280, 720
    base = render_golden_field_native(gx, gy, gw, -1.6, 0.0, 7.6, tw, th, palette="gold").convert(
        "RGBA"
    )
    scrim = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(260):
        fy = max(0.0, 1.0 - y / 260.0) ** 1.35
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(232 * fy)))
    for y in range(th - 120, th):
        fy = max(0.0, (y - (th - 120)) / 120.0) ** 1.4
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(205 * fy)))

    tx_ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx_ov)
    td.rectangle([38, 42, 46, 178], fill=(*EXPLORER_GOLD, 255))
    td.text(
        (60, 40),
        "GEOMETOR LEVELS  ·  EPISODE 2",
        fill=(*EXPLORER_LINE, 250),
        font=_load_font(22, bold=True),
    )
    td.text(
        (60, 72),
        "THE GOLDEN GALAXY",
        fill=(*EXPLORER_WHITE, 255),
        font=_load_font(60, bold=True),
    )
    td.text(
        (60, 146),
        "46.53M Golden Sections  ·  LLL = 0 First Births",
        fill=(*EXPLORER_GOLD, 250),
        font=_load_font(24, bold=True),
    )
    return Image.alpha_composite(Image.alpha_composite(base, scrim), tx_ov).convert("RGB")


def _promote_ep02(tl: dict[str, object], gx: np.ndarray, gy: np.ndarray, gw: np.ndarray) -> None:
    acts_by_id = {str(a["id"]): a for a in tl["acts"]}  # type: ignore[union-attr]
    chapters = [
        "0:00 Zero-Text Hook & Level-2 Orientation",
        f"{_fmt_mmss(float(acts_by_id['act2_bijection_at_w']['start_sec']))}"
        " All Crossings vs. Golden (~1% Bijection at W)",
        f"{_fmt_mmss(float(acts_by_id['act3_galaxy_and_scale_families']['start_sec']))}"
        " The Golden Galaxy & 6 Radical Scale Families",
        f"{_fmt_mmss(float(acts_by_id['act4_peeling_derivative_clones']['start_sec']))}"
        " Peeling Derivative Clones (21.04%)",
        f"{_fmt_mmss(float(acts_by_id['act5_lll_zero_first_births']['start_sec']))}"
        " LLL = 0 √5-Free First-Birth Theorem",
    ]
    thumb = _build_ep02_thumbnail(gx, gy, gw)
    promote_series_package(
        _EP_DIR,
        SLUG,
        ep_num=2,
        title="GEOMETOR Levels — Ep 2: The Golden Galaxy",
        description_intro=(
            "Strictly in 2D: Level 3 holds 46,534,968 exact golden sections across "
            "10,694,683 unique points (0 false positives). Watch the ~1% bijection at "
            "super-hub W, inspect the 6 radical scale families, peel away 9,789,617 "
            "derivative copies (21.04%), and prove the LLL = 0 √5-free first-birth "
            "theorem: every true first birth of φ requires a circle."
        ),
        chapters=chapters,
        tags=[
            "GEOMETOR",
            "golden ratio",
            "golden section",
            "Euclidean geometry",
            "Level 3",
            "symbolic geometry",
            "Thales strip",
            "straightedge and compass",
        ],
        thumb_img=thumb,
        tl=tl,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Render unified frame-by-frame Episode 2 synced to ``timeline.json``."""
    ap = argparse.ArgumentParser(description="Episode 2: The Golden Galaxy renderer")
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
            gz = np.load(GOLDEN_CACHE)
            _promote_ep02(tl, gz["x"], gz["y"], gz["w"])
        mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"MUX DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_mx:.1f}s")
        return

    # Pre-cache all shared data before multiprocessing Pool fork
    t_pre = time.perf_counter()
    smoke_mode = bool(args.smoke_test.strip())
    target_acts = (
        list(range(1, len(_ACT_PLAN_IDS) + 1))
        if (smoke_mode or selected_acts is None)
        else sorted(selected_acts)
    )
    need_a1 = 1 in target_acts
    need_a2 = 2 in target_acts
    need_a3 = 3 in target_acts
    need_a4 = 4 in target_acts

    l2 = _extract_l2_model()
    fc = get_fabric_context()
    mj_cache = _precache_mathjax(w / 1280.0)

    sigs = np.load(RUNS_DIR / "l3_structures_sigs.npz")
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)
    struct = json.loads((RUNS_DIR / "l3_structures.json").read_text(encoding="utf-8"))
    l_free = np.asarray([not _has_rad5_srepr(s) for s in struct["lines"]], dtype=bool)
    c_free = np.asarray([not _has_rad5_srepr(s) for s in struct["circles"]], dtype=bool)

    w385_cache = _build_w_385_cache(fc, w, h) if (need_a1 or need_a2) else None
    w2250_cache = _build_w_2250_cache(fc, w, h) if need_a2 else None

    golden_xyz: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if need_a3 or (args.promote and args.res == "1440p"):
        gz = np.load(GOLDEN_CACHE)
        golden_xyz = (
            np.asarray(gz["x"], dtype=np.float32),
            np.asarray(gz["y"], dtype=np.float32),
            np.asarray(gz["w"], dtype=np.float32),
        )
    scale_segs = _build_scale_family_cache() if need_a3 else None
    thales_data = _build_thales_data(lsigs) if need_a4 else None
    pencil_data = _build_pencil_data(lsigs) if need_a4 else None
    pc_pts_hx18: np.ndarray | None = None
    if need_a3 and not smoke_mode:
        pc_cache = ensure_point_cloud_cache(fc, w, h)
        pc_pts_hx18 = render_c99_elemental_hx18(fc, pc_cache, "points_only", w, h)

    print(f"Pre-cached EP02 assets for {w}x{h} in {time.perf_counter() - t_pre:.1f}s")

    initargs = (
        w,
        h,
        mj_cache,
        l2,
        w385_cache,
        w2250_cache,
        golden_xyz,
        scale_segs,
        lsigs,
        csigs,
        l_free,
        c_free,
        thales_data,
        pencil_data,
        pc_pts_hx18,
    )

    # Smoke-test mode: 1 representative frame per cue (14 frames total) -> contact sheet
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
                t_rep = c0 + 0.62 * max(0.05, c1 - c0)
                fi = min(nf - 1, max(0, int(round(t_rep * FPS))))
                lbl = f"A{ai} {action} ({w}x{h})"
                smoke_tasks.append((ai, fi, nf, act, lbl))

        frames_out: list[tuple[str, Image.Image]] = []
        with mp.Pool(processes=nw, initializer=_init_worker, initargs=initargs) as pool:
            for lbl, raw in pool.map(_smoke_render_one, smoke_tasks):
                frames_out.append((lbl, Image.frombytes("RGB", (w, h), raw)))

        out_png = Path(args.smoke_test)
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
    print(f"Rendering EP02 {w}x{h} with {nw} workers -> {target_label}")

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
        assert golden_xyz is not None
        _promote_ep02(tl, golden_xyz[0], golden_xyz[1], golden_xyz[2])

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
