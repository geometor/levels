"""Unified frame-by-frame Episode 4 renderer (720p look-dev & 1440p canonical master).

Strictly 2D — ZERO synthetic ``cos/sin`` polygons anywhere: every polygon vertex comes
strictly from real Euclidean intersections in ``build_level(1..2)``,
``runs/l3_structures_sigs.npz``, and ``demos/export_l3_discoveries_svgs.py``.
Reads exact locked cue timings from ``timeline.json`` produced by ``studio speak`` +
``common/run_audio.py``. Zero static PNG zooming, zero Gaussian point blur.

Every custom HUD offset, font size, scrim width, line width, point radius, and MathJax
``ex_px`` / ``halo_px`` scales cleanly by ``s = w / 1280.0`` (``2.0`` at ``2560x1440``),
keeping the bottom 18% (``y <= int(1180 * w / 2560)``) completely free of text.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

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
_DEMOS_DIR = _REPO_ROOT / "demos"
for _p in (str(_COMMON_DIR), str(_SCRIPTS_DIR), str(_SRC_DIR), str(_DEMOS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from explorer_render import (  # noqa: E402
    BG_RGB,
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
    clamp01,
    composite_explorer_over_rgb,
    draw_tv_overlay,
    smoothstep,
)
from fabric_render import (  # noqa: E402
    FabricContext,
    get_fabric_context,
    render_c99_dual_fabric,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from render_storyboard import (  # noqa: E402
    WAVE_DIR,
    _angle_diff_deg,
    _line_from_abc,
    _minimal_cutting_lines_for_verts,
    _norm_lsigs,
    _real_axial_pentagons_and_decagons,
    _real_circumscribed_ngon,
    _real_inscribed_ngon,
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

from export_l3_discoveries_svgs import (  # type: ignore[import-not-found]  # noqa: E402
    _load_context,
    _trace_l2_ancestors,
)
from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402

FPS = 30
SLUG = "ep04_the_regulars"
TL_PATH = _EP_DIR / "timeline.json"
WAV_PATH = _EP_DIR / f"{SLUG}.wav"
M4A_PATH = _EP_DIR / f"{SLUG}.m4a"
SEG_DIR = _EP_DIR / "segments"

_VIOLET = (167, 139, 250)
_VIOLET_CIRC = (139, 92, 246)
_TOWER_B_COL = (186, 120, 255)

_ACT_PLAN_IDS = (
    "act1_hook_orientation",
    "act2_inscribed_awakening",
    "act3_lag_theorem",
    "act4_archimedes_traps",
    "act5_concentric_towers",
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


def _draw_left_rows_scaled(
    im: Image.Image,
    rows: list[tuple[str, str, tuple[int, int, int]]],
    *,
    x_left_720: float = 48.0,
    y_top_720: float = 128.0,
    row_step_720: float = 64.0,
    val_size_720: float = 28.0,
    lbl_size_720: float = 12.0,
    math_block: Image.Image | None = None,
    math_label: str | None = None,
    math_gap_720: float = 14.0,
    row_alphas: list[float] | None = None,
    math_alpha: float = 1.0,
) -> int:
    """Flush-left TV-legible stat rows scaled by ``w / 1280.0`` above bottom 18%."""
    w, h = im.size
    s = w / 1280.0
    safe_y = _safe_bot_y(w) - int(round(4 * s))
    x_left = int(round(x_left_720 * s))
    y = int(round(y_top_720 * s))
    row_step = int(round(row_step_720 * s))
    val_sz = max(12, int(round(val_size_720 * s)))
    lbl_sz = max(10, int(round(lbl_size_720 * s)))
    math_gap = int(round(math_gap_720 * s))
    div_w = int(round(120 * s))
    div_lh = max(1, int(round(s)))

    f_lbl = _load_font(lbl_sz, bold=True)
    f_val = _load_font(val_sz, bold=True)
    ov = Image.new("RGBA", (w, min(h, safe_y + int(round(6 * s)))), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    for i, (lbl, val, col) in enumerate(rows):
        ra = clamp01(row_alphas[i]) if (row_alphas is not None and i < len(row_alphas)) else 1.0
        if y + lbl_sz + val_sz + int(round(8 * s)) > safe_y:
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

    ma = clamp01(math_alpha)
    gap_lbl = int(round(8 * s))
    if math_block is not None and ma > 0.01:
        y_rule = y + int(round(4 * s))
        need_h = math_gap + (lbl_sz + gap_lbl if math_label else 0) + math_block.height
        if y_rule + need_h <= safe_y:
            od.line(
                [(x_left, y_rule), (x_left + div_w, y_rule)],
                fill=(86, 106, 134, int(175 * ma)),
                width=div_lh,
            )
            y_cur = y_rule + math_gap
            if math_label:
                od.text(
                    (x_left, y_cur),
                    math_label,
                    fill=(176, 190, 212, int(235 * ma)),
                    font=f_lbl,
                )
                y_cur += lbl_sz + gap_lbl
            _paste_rgba(im, ov, 0, 0)
            _paste_rgba(im, math_block, x_left, y_cur, alpha=ma)
            return y_cur + math_block.height

    _paste_rgba(im, ov, 0, 0)
    return y


def _draw_element_panel_scaled(
    im: Image.Image,
    blocks: list[dict[str, object]],
    *,
    y_top_720: float = 44.0,
    fade_alpha: float = 1.0,
) -> None:
    """Frameless left-column canonical element inspector panel scaled by ``w / 1280.0``."""
    a = clamp01(fade_alpha)
    if a <= 0.01 or not blocks:
        return
    w, h = im.size
    s = w / 1280.0
    safe_y = _safe_bot_y(w) - int(round(4 * s))
    x_left = int(round(48 * s))
    f_hdr = _load_font(max(16, int(round(30 * s))), bold=True)
    f_sub = _load_font(max(10, int(round(13 * s))), bold=True)
    f_lbl = _load_font(max(10, int(round(13 * s))), bold=True)
    f_val = _load_font(max(16, int(round(30 * s))), bold=True)
    probe = ImageDraw.Draw(im)

    math_gap = int(round(10 * s))
    hdr_gap = int(round(12 * s))
    fact_row_h = int(round(52 * s))
    fact_gap = int(round(10 * s))
    div_gap = int(round(12 * s))
    block_gap = int(round(14 * s))
    div_w = int(round(88 * s))
    line_w = max(1, int(round(s)))

    max_w = 0.0
    tot_h = 0
    for bi, blk in enumerate(blocks):
        if bi > 0:
            tot_h += block_gap + line_w + block_gap
        lt = str(blk.get("label") or "")
        bb = probe.textbbox((0, 0), lt, font=f_hdr)
        hdr_h = max(0, bb[3] - bb[1] + int(round(6 * s)))
        hdr_w = float(bb[2] - bb[0])
        sub = str(blk.get("sub") or "")
        if sub:
            hdr_w += int(round(14 * s)) + float(probe.textlength(sub, font=f_sub))
        max_w = max(max_w, hdr_w)
        tot_h += hdr_h

        m_imgs: list[Image.Image] = list(blk.get("math_imgs") or [])  # type: ignore[arg-type]
        if m_imgs:
            tot_h += hdr_gap
            for mi, mimg in enumerate(m_imgs):
                max_w = max(max_w, float(mimg.width))
                tot_h += mimg.height + (math_gap if mi < len(m_imgs) - 1 else 0)

        facts: list[tuple[str, str, tuple[int, int, int], float]] = list(
            blk.get("facts") or []  # type: ignore[arg-type]
        )
        if facts:
            tot_h += div_gap + line_w + div_gap
            for fi, (fl, fv, _fc, _fa) in enumerate(facts):
                max_w = max(
                    max_w,
                    float(probe.textlength(fl, font=f_lbl)),
                    float(probe.textlength(fv, font=f_val)),
                )
                tot_h += fact_row_h + (fact_gap if fi < len(facts) - 1 else 0)

    y_top = int(round(y_top_720 * s))
    sc_w = min(w, int(round(x_left + max_w + 76 * s)))
    sy0 = max(0, y_top - int(round(20 * s)))
    sy1 = min(safe_y + int(round(4 * s)), y_top + tot_h + int(round(24 * s)))
    sh = max(1, sy1 - sy0)

    xs = np.linspace(0.0, 1.0, sc_w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.38, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy_bot = np.clip((1.0 - ys) / 0.18, 0.0, 1.0)
    fy_bot = fy_bot * fy_bot * (3.0 - 2.0 * fy_bot)
    sc_arr = np.zeros((sh, sc_w, 4), dtype=np.uint8)
    sc_arr[..., 0] = BG_RGB[0]
    sc_arr[..., 1] = BG_RGB[1]
    sc_arr[..., 2] = BG_RGB[2]
    sc_arr[..., 3] = (228.0 * a * (fy_bot[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(sc_arr, mode="RGBA")
    od = ImageDraw.Draw(ov)

    sub_col_rgb = (176, 190, 212)
    div_col_rgb = (86, 106, 134)
    cy = y_top - sy0

    for bi, blk in enumerate(blocks):
        ba = a * clamp01(float(blk.get("alpha", 1.0)))  # type: ignore[arg-type]
        if bi > 0:
            cy += block_gap
            od.line(
                [(x_left, cy), (x_left + div_w, cy)],
                fill=(*div_col_rgb, int(165 * ba)),
                width=line_w,
            )
            cy += line_w + block_gap

        accent: tuple[int, int, int] = blk.get("accent", EXPLORER_GOLD)  # type: ignore[assignment]
        lt = str(blk.get("label") or "")
        bb = od.textbbox((0, 0), lt, font=f_hdr)
        hdr_h = bb[3] - bb[1] + int(round(6 * s))
        if ba > 0.01:
            od.text(
                (x_left - bb[0], cy + int(round(2 * s)) - bb[1]),
                lt,
                fill=(*accent, int(255 * ba)),
                font=f_hdr,
            )
        sub_x = x_left + (bb[2] - bb[0]) + int(round(14 * s))
        sub = str(blk.get("sub") or "")
        if sub and ba > 0.01:
            sb = od.textbbox((0, 0), sub, font=f_sub)
            sh_sub = sb[3] - sb[1]
            od.text(
                (sub_x, cy + (hdr_h - sh_sub) // 2 - sb[1]),
                sub,
                fill=(*sub_col_rgb, int(235 * ba)),
                font=f_sub,
            )
        cy += hdr_h

        m_imgs = list(blk.get("math_imgs") or [])  # type: ignore[arg-type]
        if m_imgs:
            cy += hdr_gap
            for mi, mimg in enumerate(m_imgs):
                if cy + mimg.height <= sh and ba > 0.01:
                    if ba < 0.995:
                        cp = mimg.copy()
                        r, g, b, al = cp.split()
                        al = al.point(lambda p: int(p * ba))
                        cp = Image.merge("RGBA", (r, g, b, al))
                        ov.alpha_composite(cp, (x_left, cy))
                    else:
                        ov.alpha_composite(mimg, (x_left, cy))
                cy += mimg.height + (math_gap if mi < len(m_imgs) - 1 else 0)

        facts = list(blk.get("facts") or [])  # type: ignore[arg-type]
        if facts:
            cy += div_gap
            if ba > 0.01:
                od.line(
                    [(x_left, cy), (x_left + div_w, cy)],
                    fill=(*div_col_rgb, int(165 * ba)),
                    width=line_w,
                )
            cy += line_w + div_gap
            for fi, (fl, fv, fcol, fa_rel) in enumerate(facts):
                fa = ba * clamp01(fa_rel)
                if fa > 0.01 and cy + fact_row_h <= sh + int(round(6 * s)):
                    od.text(
                        (x_left, cy),
                        fl,
                        fill=(*sub_col_rgb, int(235 * fa)),
                        font=f_lbl,
                    )
                    od.text(
                        (x_left, cy + int(round(16 * s))),
                        fv,
                        fill=(*fcol, int(255 * fa)),
                        font=f_val,
                    )
                cy += fact_row_h + (fact_gap if fi < len(facts) - 1 else 0)

    patch = im.crop((0, sy0, sc_w, sy1)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, sy0))


def _draw_callout_bottom_right(im: Image.Image, text: str, kicker: str, alpha: float) -> None:
    """Subtle end-card handoff caption cleanly above the bottom 18% safe zone."""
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
    pad_y = int(round(14 * s))
    bw = int(tw + pad_x * 2)
    bh = int(round(66 * s))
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
        (pad_x, pad_y - int(round(1 * s))), kicker, fill=(*EXPLORER_LINE, int(240 * a)), font=f_k
    )
    od.text(
        (pad_x, pad_y + int(round(18 * s))), text, fill=(*EXPLORER_WHITE, int(255 * a)), font=f_t
    )
    _paste_rgba(im, ov, x0, y0)


# ---------------------------------------------------------------------------
# Progressive Vector Drawing Primitives (Full QHD Scaling via cv.scale)
# ---------------------------------------------------------------------------


def _draw_poly_prog(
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
    progress: float = 1.0,
    tip_glow: bool = False,
) -> None:
    """Draw a closed polygon/star progressively edge-by-edge with smooth fill fade-in."""
    p = clamp01(progress)
    if p <= 0.004 or stroke_alpha <= 2:
        return
    idxs = order if order is not None else list(range(len(verts)))
    n = len(idxs)
    if n < 3:
        return
    pts = [cv.to_px(verts[i][0], verts[i][1], cx, cy, half_x) for i in idxs]

    # Translucent fill fades in smoothly as polygon completes
    if fill_alpha > 0 and p > 0.55:
        fa = int(round(fill_alpha * smoothstep((p - 0.55) / 0.45)))
        if fa > 0:
            xs = [pt[0] for pt in pts]
            ys = [pt[1] for pt in pts]
            x0 = max(0, int(math.floor(min(xs))) - 2)
            y0 = max(0, int(math.floor(min(ys))) - 2)
            x1 = min(cv.sw, int(math.ceil(max(xs))) + 2)
            y1 = min(cv.sh, int(math.ceil(max(ys))) + 2)
            if x1 > x0 and y1 > y0:
                ov = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
                ImageDraw.Draw(ov).polygon(
                    [(px - x0, py - y0) for px, py in pts], fill=(*stroke, fa)
                )
                patch = cv.img.crop((x0, y0, x1, y1))
                cv.img.paste(Image.alpha_composite(patch, ov), (x0, y0))

    w_ss = max(1, int(round(width_px * cv.scale)))
    if p >= 0.996:
        cv.d.line([*pts, pts[0]], fill=(*stroke, stroke_alpha), width=w_ss, joint="curve")
        return

    exact_e = p * n
    full_e = int(math.floor(exact_e))
    frac = exact_e - full_e
    path = [pts[i] for i in range(min(full_e + 1, n))]
    if full_e < n:
        a = pts[full_e % n]
        b = pts[(full_e + 1) % n]
        tip = (a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac)
        if full_e == n - 1:
            path.append(tip)
        elif frac > 1e-3:
            path.append(tip)
    if len(path) >= 2:
        cv.d.line(path, fill=(*stroke, stroke_alpha), width=w_ss, joint="curve")
        if tip_glow:
            tx, ty = path[-1]
            tr = max(2.2, w_ss * 1.45)
            cv.d.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=(*EXPLORER_WHITE, stroke_alpha))


def _circle_rim_pt(ccx: float, ccy: float, r: float, ang_deg: float = 0.0) -> tuple[float, float]:
    rad = math.radians(ang_deg)
    return (ccx + r * math.cos(rad), ccy + r * math.sin(rad))


def _draw_l2_dag_animated(
    cv: ExplorerCanvas,
    data: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    *,
    u_vesica: float,
    u_l2: float,
    u_l3: float,
    line_alpha: int = 72,
    circ_alpha: int = 62,
    l3_alpha: int = 185,
    l3_width: float = 1.55,
) -> None:
    """Draw 4-layer causal ancestor DAG (L1 Vesica -> L2 violet -> L3 cyan cutting lines)."""
    anc_circs: list[tuple[float, float, float]] = data["anc_circs"]  # type: ignore[assignment]
    anc_lines: list[tuple[tuple[float, float], tuple[float, float]]] = data["anc_lines"]  # type: ignore[assignment]
    anc_pts: list[tuple[float, float]] = data["anc_pts"]  # type: ignore[assignment]
    l3_rays: list[tuple[tuple[float, float], tuple[float, float]]] = data["l3_rays"]  # type: ignore[assignment]

    # Layer 2: violet ancestor circles & lines
    if u_l2 > 0.004:
        nc = max(1, len(anc_circs))
        for idx, (ccx, ccy, cr) in enumerate(anc_circs):
            cu = clamp01(u_l2 * (1.0 + 0.35) - (idx / nc) * 0.35)
            if cu > 0.004:
                cv.draw_ccw_circle(
                    (ccx, ccy),
                    _circle_rim_pt(ccx, ccy, cr, 0.0),
                    cu,
                    cx,
                    cy,
                    half_x,
                    color=_VIOLET_CIRC,
                    alpha=circ_alpha,
                    width_px=1.0,
                    tip_glow=False,
                    steps_n=120,
                )
        nl = max(1, len(anc_lines))
        for idx, (p1, p2) in enumerate(anc_lines):
            lu = clamp01(u_l2 * (1.0 + 0.35) - (idx / nl) * 0.35)
            if lu > 0.004:
                cv.draw_ray_line(
                    p1,
                    p2,
                    lu,
                    cx,
                    cy,
                    half_x,
                    color=_VIOLET,
                    alpha=line_alpha,
                    width_px=1.0,
                    tip_glow=False,
                )
        pa = int(round(145 * smoothstep((u_l2 - 0.35) / 0.65)))
        if pa > 2:
            for px, py in anc_pts:
                cv.draw_point(px, py, cx, cy, half_x, radius_px=1.9, ring_px=0.9, alpha=pa)

    # Layer 1: magenta Vesica
    if u_vesica > 0.004:
        cv.draw_ccw_circle(
            (-0.5, 0.0),
            (0.5, 0.0),
            u_vesica,
            cx,
            cy,
            half_x,
            color=EXPLORER_CIRCLE,
            alpha=168,
            width_px=1.55,
            tip_glow=(u_vesica < 0.99),
        )
        cv.draw_ccw_circle(
            (0.5, 0.0),
            (-0.5, 0.0),
            u_vesica,
            cx,
            cy,
            half_x,
            color=EXPLORER_CIRCLE,
            alpha=168,
            width_px=1.55,
            tip_glow=(u_vesica < 0.99),
        )

    # Layer 3: minimal exact L3 cutting lines
    if u_l3 > 0.004:
        nr = max(1, len(l3_rays))
        for idx, (p1, p2) in enumerate(l3_rays):
            ru = clamp01(u_l3 * (1.0 + 0.45) - (idx / nr) * 0.45)
            if ru > 0.004:
                cv.draw_ray_line(
                    p1,
                    p2,
                    ru,
                    cx,
                    cy,
                    half_x,
                    color=EXPLORER_LINE,
                    alpha=l3_alpha,
                    width_px=l3_width,
                    tip_glow=(ru < 0.99),
                )


def _draw_vert_sparks(
    cv: ExplorerCanvas,
    verts: list[tuple[float, float]],
    u: float,
    start_u: float,
    end_u: float,
    dur_sec: float,
    cx: float,
    cy: float,
    half_x: float,
    *,
    radius_px: float = PT_R_720,
    ring_px: float = PT_RING_720,
) -> None:
    """Spawn crisp mini-supernova sparks settling to white dark-moated Explorer vertices."""
    n = len(verts)
    if n == 0 or u < start_u:
        return
    span = max(1e-4, end_u - start_u)
    for idx, (vx, vy) in enumerate(verts):
        bu = start_u + (idx / max(1, n)) * span
        age = (u - bu) * dur_sec
        if age >= 0.0:
            cv.draw_spark_or_point(
                vx,
                vy,
                age,
                cx,
                cy,
                half_x,
                radius_px=radius_px,
                ring_px=ring_px,
            )


# ---------------------------------------------------------------------------
# Pre-Caching Helpers (Executed ONCE on Main Process Before Pool Fork)
# ---------------------------------------------------------------------------


def _precache_mathjax(scale: float) -> dict[str, Image.Image]:
    """Pre-render all MathJax expressions at target resolution scale ``w / 1280.0``."""
    halo = max(1, int(round(2.0 * scale)))

    def _rj(
        tex: str,
        ex_720: float,
        color: tuple[int, int, int] = EXPLORER_WHITE,
    ) -> Image.Image:
        return render_mathjax_rgba(tex, ex_px=ex_720 * scale, color=color, halo_px=halo)

    return {
        "s1": _rj(r"s = 1", 14.0, EXPLORER_GOLD),
        "s_sqrt3": _rj(r"s = \sqrt{3}", 14.0, EXPLORER_TEAL),
        "sin36": _rj(r"\sin 36^\circ = \frac{\sqrt{10 - 2\sqrt{5}}}{4}", 12.0, EXPLORER_GOLD),
        "c26_center": _rj(r"\left(-\tfrac{1}{2},\, 0\right)", 13.0, EXPLORER_WHITE),
        "r_sqrt3": _rj(r"R = \sqrt{3}", 13.5, EXPLORER_TEAL),
        "c13_center": _rj(r"\left(0,\,-\tfrac{\sqrt{3}}{2}\right)", 13.0, EXPLORER_WHITE),
        "three_five": _rj(r"3 \times 5 = 15", 13.0, EXPLORER_GOLD),
        "r_one": _rj(r"R = 1", 13.5, EXPLORER_GOLD),
        "r_soddy": _rj(r"r = 2 - \sqrt{3}", 13.5, EXPLORER_TEAL),
        "lag_eq": _rj(
            r"\mathrm{Circ}(\mathrm{L3}) \subseteq \mathrm{Inscr}(\mathrm{L2}) = \{3,4,6,12\}",
            11.0,
            EXPLORER_GOLD,
        ),
        "env_r": _rj(
            r"R = \frac{|c|}{\sqrt{a^2 + b^2}} = \frac{\sqrt{3}}{4}",
            12.5,
            EXPLORER_GOLD,
        ),
        "c12_spec": _rj(r"\left(\pm\tfrac{3}{2},\, 0\right),\quad R = \sqrt{3}", 12.5),
        "set_34612": _rj(r"\{3, 4, 6, 12\}\ \text{in \& out}", 12.5, EXPLORER_GOLD),
        "c0_spec": _rj(r"\left(-\tfrac{1}{2},\, 0\right),\quad R = 1", 12.5),
        "set_346": _rj(r"\{3, 4, 6\}\ \text{in \& out}", 12.5, EXPLORER_GOLD),
        "all8": _rj(r"\{3, 4, 5, 6, 8, 12, 15, 24\}", 12.0, EXPLORER_GOLD),
    }


def _extract_dag_pure_float(
    ctx: dict[str, object],
    l2_seeds: set[str],
    cut_lids: list[int],
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
) -> dict[str, object]:
    """Convert ancestor DAG strictly into picklable float64 tuples (zero SymPy in workers)."""
    l2_xy: dict[str, tuple[float, float]] = ctx["l2_xy"]  # type: ignore[assignment]
    l2_lines: dict[str, tuple[tuple[float, float], tuple[float, float]]] = ctx["l2_lines_xy"]  # type: ignore[assignment]
    l2_circs: dict[str, tuple[float, float, float]] = ctx["l2_circs_xy"]  # type: ignore[assignment]
    anc_pts_ids, anc_lines_ids, anc_circs_ids = _trace_l2_ancestors(ctx, l2_seeds)

    anc_circs = [
        (float(l2_circs[cid][0]), float(l2_circs[cid][1]), float(l2_circs[cid][2]))
        for cid in sorted(anc_circs_ids)
        if cid not in {"( A B )", "( B A )"}
    ]
    anc_lines = [
        (
            (float(l2_lines[lid][0][0]), float(l2_lines[lid][0][1])),
            (float(l2_lines[lid][1][0]), float(l2_lines[lid][1][1])),
        )
        for lid in sorted(anc_lines_ids)
    ]
    anc_pts = [
        (float(l2_xy[pid][0]), float(l2_xy[pid][1]))
        for pid in sorted(anc_pts_ids)
        if pid not in l2_seeds and pid not in {"A", "B"}
    ]
    seed_pts = {
        pid: (float(l2_xy[pid][0]), float(l2_xy[pid][1])) for pid in sorted(l2_seeds | {"A", "B"})
    }
    l3_rays = [_line_from_abc(float(la[lid]), float(lb[lid]), float(lc[lid])) for lid in cut_lids]
    return {
        "anc_circs": anc_circs,
        "anc_lines": anc_lines,
        "anc_pts": anc_pts,
        "seed_pts": seed_pts,
        "l3_rays": l3_rays,
        "n_ap": len(anc_pts_ids),
        "n_al": len(anc_lines_ids),
        "n_ac": len(anc_circs_ids),
        "n_l2_direct": len(l2_seeds),
        "n_l3_cuts": len(cut_lids),
    }


def _find_l2_seeds_for_cuts(
    ctx: dict[str, object],
    base_seeds: set[str],
    cut_lids: list[int],
) -> set[str]:
    import sympy as sp

    l2_xy: dict[str, tuple[float, float]] = ctx["l2_xy"]  # type: ignore[assignment]
    lines_s: list[str] = ctx["lines_s"]  # type: ignore[assignment]
    seeds = set(base_seeds)
    for lid in cut_lids:
        ln = sp.sympify(lines_s[lid])
        for pt in (ln.p1, ln.p2):
            px, py = float(pt.x.evalf()), float(pt.y.evalf())
            for pid, (qx, qy) in l2_xy.items():
                if math.hypot(px - qx, py - qy) < 1e-8:
                    seeds.add(pid)
                    break
    return seeds


def _precompute_geometry() -> dict[str, object]:
    """Pre-compute ALL real Euclidean geometry once before multiprocessing fork."""
    print("Pre-computing L1, L2, and L3 exact geometry (zero SymPy in workers)...")
    m1 = build_level(1)
    l1_pts = {m1[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m1.points}

    ctx = _load_context()
    m2 = ctx["m2"]
    lsigs = np.asarray(ctx["lsigs"], dtype=np.float64)  # type: ignore[arg-type]
    csigs = np.asarray(ctx["csigs"], dtype=np.float64)  # type: ignore[arg-type]
    la, lb, lc = _norm_lsigs(lsigs)

    # Level 2 backdrop + real (E A) / (F A) inscribed 12-gons
    l2_lines = [
        (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        )
        for ln in m2.lines  # type: ignore[attr-defined]
    ]
    l2_other_circs: list[tuple[float, float, float]] = []
    l2_hosts_12: list[tuple[str, tuple[float, float], float, list[tuple[float, float]]]] = []
    for c in m2.circles:  # type: ignore[attr-defined]
        cid = m2[c].ID  # type: ignore[attr-defined]
        cc = (float(c.center.x.evalf()), float(c.center.y.evalf()))
        rr = float(c.radius.evalf())
        if cid in {"( E A )", "( F A )"}:
            cpts = [
                p
                for p in (m2[c].pts or [])  # type: ignore[attr-defined]
                if abs(math.hypot(float(p.x.evalf()) - cc[0], float(p.y.evalf()) - cc[1]) - rr)
                < 1e-6
            ]
            ang_xy = sorted(
                (
                    (
                        math.degrees(
                            math.atan2(float(p.y.evalf()) - cc[1], float(p.x.evalf()) - cc[0])
                        )
                        % 360.0
                    ),
                    (float(p.x.evalf()), float(p.y.evalf())),
                )
                for p in cpts
            )
            chosen12: list[tuple[float, float]] = []
            for s_ang, _ in ang_xy:
                tmp: list[tuple[float, float]] = []
                ok = True
                for k in range(12):
                    tgt = (s_ang + k * 30.0) % 360.0
                    best_d = 999.0
                    best_xy = (0.0, 0.0)
                    for a_val, xy in ang_xy:
                        d_val = _angle_diff_deg(a_val, tgt)
                        if d_val < best_d:
                            best_d = d_val
                            best_xy = xy
                    if best_d > 1e-4:
                        ok = False
                        break
                    tmp.append(best_xy)
                if ok:
                    chosen12 = tmp
                    break
            l2_hosts_12.append((cid, cc, rr, chosen12))
        else:
            l2_other_circs.append((cc[0], cc[1], rr))
    l2_pts = [
        (float(p.x.evalf()), float(p.y.evalf()))
        for p in m2.points  # type: ignore[attr-defined]
        if m2[p].ID not in {"A", "B"}  # type: ignore[attr-defined]
    ]

    # Key circles
    c0 = tuple(float(v) for v in csigs[0])
    c1 = tuple(float(v) for v in csigs[1])
    c12 = tuple(float(v) for v in csigs[12])
    c13 = tuple(float(v) for v in csigs[13])
    c26 = tuple(float(v) for v in csigs[26])
    c239 = tuple(float(v) for v in csigs[239])

    # C12 Archimedes inner/outer {3,4,6,12} (36 tangents)
    c12_out12, _, c12_t_lids = _real_circumscribed_ngon(
        la, lb, lc, c12[0], c12[1], c12[2], 12, preferred_phase_deg=0.0
    )
    c12_out6, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c12[0], c12[1], c12[2], 6, preferred_phase_deg=0.0
    )
    c12_out4, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c12[0], c12[1], c12[2], 4, preferred_phase_deg=0.0
    )
    c12_out3, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c12[0], c12[1], c12[2], 3, preferred_phase_deg=0.0
    )
    c12_in12, _ = _real_inscribed_ngon(
        la, lb, lc, c12[0], c12[1], c12[2], 12, preferred_phase_deg=0.0
    )
    c12_in6, _ = _real_inscribed_ngon(
        la, lb, lc, c12[0], c12[1], c12[2], 6, preferred_phase_deg=0.0
    )
    c12_in4, _ = _real_inscribed_ngon(
        la, lb, lc, c12[0], c12[1], c12[2], 4, preferred_phase_deg=0.0
    )
    c12_t_rays = [_line_from_abc(float(la[i]), float(lb[i]), float(lc[i])) for i in c12_t_lids]

    # C0 Vesica inner/outer {3,4,6} (16 tangents) & 24-gon
    c0_out6, _, c0_t_lids = _real_circumscribed_ngon(
        la, lb, lc, c0[0], c0[1], c0[2], 6, preferred_phase_deg=0.0
    )
    c0_out4, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c0[0], c0[1], c0[2], 4, preferred_phase_deg=0.0
    )
    c0_out3, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c0[0], c0[1], c0[2], 3, preferred_phase_deg=0.0
    )
    c0_in6, _ = _real_inscribed_ngon(la, lb, lc, c0[0], c0[1], c0[2], 6, preferred_phase_deg=0.0)
    c0_in4, _ = _real_inscribed_ngon(la, lb, lc, c0[0], c0[1], c0[2], 4, preferred_phase_deg=0.0)
    c0_in3, _ = _real_inscribed_ngon(la, lb, lc, c0[0], c0[1], c0[2], 3, preferred_phase_deg=0.0)
    c0_t_rays = [_line_from_abc(float(la[i]), float(lb[i]), float(lc[i])) for i in c0_t_lids]

    c0_v24, _ = _real_inscribed_ngon(la, lb, lc, c0[0], c0[1], c0[2], 24, preferred_phase_deg=0.0)
    c0_24_cuts = _minimal_cutting_lines_for_verts(la, lb, lc, c0_v24)
    c0_24_rays = [_line_from_abc(float(la[i]), float(lb[i]), float(lc[i])) for i in c0_24_cuts]
    c239_v24, _ = _real_inscribed_ngon(
        la, lb, lc, c239[0], c239[1], c239[2], 24, preferred_phase_deg=0.0
    )

    # 96 axial pentagons & 4 giant r=3 decagons (sorted radially for ripple reveal)
    pent_raw, dec_raw = _real_axial_pentagons_and_decagons(la, lb, lc, csigs)
    pentagons = sorted(
        [(int(cid), verts) for cid, verts in pent_raw],
        key=lambda item: math.hypot(float(csigs[item[0], 0]), float(csigs[item[0], 1])),
    )
    decagons = [
        (int(cid), (float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])), dverts)
        for cid, dverts in dec_raw
    ]

    # C26 5-gon DAG
    c26_v5, _ = _real_inscribed_ngon(
        la, lb, lc, c26[0], c26[1], c26[2], 5, preferred_phase_deg=90.0
    )
    c26_v5_cuts = _minimal_cutting_lines_for_verts(la, lb, lc, c26_v5)
    c26_v5_seeds = _find_l2_seeds_for_cuts(ctx, {"A"}, c26_v5_cuts)
    c26_dag = _extract_dag_pure_float(ctx, c26_v5_seeds, c26_v5_cuts, la, lb, lc)
    c26_dag["n_l2_non_center"] = len(c26_v5_seeds - {"A"})

    # C26 10-gon & C1 8-gon
    c26_v10, _ = _real_inscribed_ngon(
        la, lb, lc, c26[0], c26[1], c26[2], 10, preferred_phase_deg=90.0
    )
    c26_v10_cuts = _minimal_cutting_lines_for_verts(la, lb, lc, c26_v10)
    c26_v10_rays = [_line_from_abc(float(la[i]), float(lb[i]), float(lc[i])) for i in c26_v10_cuts]
    c1_v8, _ = _real_inscribed_ngon(la, lb, lc, c1[0], c1[1], c1[2], 8, preferred_phase_deg=0.0)
    c1_v8_cuts = _minimal_cutting_lines_for_verts(la, lb, lc, c1_v8)
    c1_v8_rays = [_line_from_abc(float(la[i]), float(lb[i]), float(lc[i])) for i in c1_v8_cuts]

    # C26 Lag Theorem (14 tangents, circumscribed 6-gon)
    c26_t_lids = np.flatnonzero(np.abs(np.abs(la * c26[0] + lb * c26[1] + lc) - c26[2]) < 1e-9)
    c26_t_rays = [_line_from_abc(float(la[i]), float(lb[i]), float(lc[i])) for i in c26_t_lids]
    c26_out6, _, _ = _real_circumscribed_ngon(
        la, lb, lc, c26[0], c26[1], c26[2], 6, preferred_phase_deg=0.0
    )

    # C13 Euclid IV.16 15-gon DAG
    c13_v15, _ = _real_inscribed_ngon(
        la, lb, lc, c13[0], c13[1], c13[2], 15, preferred_phase_deg=78.0
    )
    c13_cuts = _minimal_cutting_lines_for_verts(la, lb, lc, c13_v15)
    c13_seeds = _find_l2_seeds_for_cuts(ctx, {"E"}, c13_cuts)
    c13_dag = _extract_dag_pure_float(ctx, c13_seeds, c13_cuts, la, lb, lc)

    # Origin tangent envelopes (R = 3/4, 1/4, sqrt(3)/4)
    orig_d = np.abs(lc)
    r_top = math.sqrt(3.0) / 4.0
    t_top_ids = np.flatnonzero(np.abs(orig_d - r_top) < 1e-9)
    t_34_ids = np.flatnonzero(np.abs(orig_d - 0.75) < 1e-9)
    t_14_ids = np.flatnonzero(np.abs(orig_d - 0.25) < 1e-9)
    env_rays_top = [_line_from_abc(float(la[i]), float(lb[i]), float(lc[i])) for i in t_top_ids]
    env_rays_34 = [_line_from_abc(float(la[i]), float(lb[i]), float(lc[i])) for i in t_34_ids]
    env_rays_14 = [_line_from_abc(float(la[i]), float(lb[i]), float(lc[i])) for i in t_14_ids]
    env_hex, _, _ = _real_circumscribed_ngon(
        la, lb, lc, 0.0, 0.0, r_top, 6, preferred_phase_deg=None
    )
    env_tri, _, _ = _real_circumscribed_ngon(
        la, lb, lc, 0.0, 0.0, r_top, 3, preferred_phase_deg=None
    )

    # Concentric towers on Seeds A & B (sorted by radius for ripple sweep)
    rp = json.loads((WAVE_DIR / "regular_polygons_all_levels_summary.json").read_text("utf-8"))

    def _pack_hosts(tx: float) -> list[tuple[float, float, float, bool]]:
        out: list[tuple[float, float, float, bool]] = []
        for h_entry in rp["l3_hosts"]:
            if abs(h_entry["cx"] - tx) < 1e-4 and abs(h_entry["cy"]) < 1e-4:
                cid = int(h_entry["cid"])
                ccx, ccy, cr = (float(v) for v in csigs[cid])
                orders = h_entry["ngons"]
                is_hi = (15 in orders) or (24 in orders) or (12 in orders)
                out.append((ccx, ccy, cr, is_hi))
        out.sort(key=lambda item: item[2])
        return out

    a_hosts = _pack_hosts(-0.5)
    b_hosts = _pack_hosts(0.5)

    return {
        "l1_pts": l1_pts,
        "l2_lines": l2_lines,
        "l2_other_circs": l2_other_circs,
        "l2_hosts_12": l2_hosts_12,
        "l2_pts": l2_pts,
        "c0": c0,
        "c1": c1,
        "c12": c12,
        "c13": c13,
        "c26": c26,
        "c239": c239,
        "c12_out12": c12_out12,
        "c12_out6": c12_out6,
        "c12_out4": c12_out4,
        "c12_out3": c12_out3,
        "c12_in12": c12_in12,
        "c12_in6": c12_in6,
        "c12_in4": c12_in4,
        "c12_t_rays": c12_t_rays,
        "c0_out6": c0_out6,
        "c0_out4": c0_out4,
        "c0_out3": c0_out3,
        "c0_in6": c0_in6,
        "c0_in4": c0_in4,
        "c0_in3": c0_in3,
        "c0_t_rays": c0_t_rays,
        "c0_v24": c0_v24,
        "c0_24_rays": c0_24_rays,
        "c239_v24": c239_v24,
        "pentagons": pentagons,
        "decagons": decagons,
        "c26_v5": c26_v5,
        "c26_dag": c26_dag,
        "c26_v10": c26_v10,
        "c26_v10_rays": c26_v10_rays,
        "c1_v8": c1_v8,
        "c1_v8_rays": c1_v8_rays,
        "c26_t_rays": c26_t_rays,
        "c26_out6": c26_out6,
        "c13_v15": c13_v15,
        "c13_dag": c13_dag,
        "r_top": r_top,
        "env_rays_top": env_rays_top,
        "env_rays_34": env_rays_34,
        "env_rays_14": env_rays_14,
        "env_hex": env_hex,
        "env_tri": env_tri,
        "a_hosts": a_hosts,
        "b_hosts": b_hosts,
    }


# ---------------------------------------------------------------------------
# Worker State
# ---------------------------------------------------------------------------

_W: dict[str, object] = {}


def _init_worker(
    w: int,
    h: int,
    mj_cache: dict[str, Image.Image],
    geom: dict[str, object],
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if _W:
        return
    _W.update(
        {
            "w": w,
            "h": h,
            "s": w / 1280.0,
            "fc": get_fabric_context(),
            "mj": mj_cache,
            "g": geom,
        }
    )


# ---------------------------------------------------------------------------
# Act 1: Hook (100% Zero-Text) & L1/L2 Orientation
# ---------------------------------------------------------------------------


def _render_hook_scene(
    fc: FabricContext,
    g: dict[str, object],
    w: int,
    h: int,
    u: float,
    dur: float,
    *,
    is_thumb: bool = False,
) -> Image.Image:
    """Shared real-geometry KF 01 hook renderer (also used for thumbnail)."""
    eu = smoothstep(u)
    cx = _lerp(-0.92, -0.78, eu) if not is_thumb else -0.80
    cy = _lerp(0.05, -0.02, eu) if not is_thumb else 0.0
    hx = _log_lerp(4.22, 3.74, eu) if not is_thumb else 3.85

    base = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        hx,
        w,
        h,
        gamma_l=1.55,
        gamma_c=1.55,
        floor_pct=15.0,
        weight_l=0.34,
        weight_c=0.32,
    )
    cv = ExplorerCanvas(w, h, ss=2, transparent=True)

    c12x, c12y, c12r = g["c12"]  # type: ignore[misc]
    c0x, c0y, c0r = g["c0"]  # type: ignore[misc]
    c239x, c239y, c239r = g["c239"]  # type: ignore[misc]
    c26x, c26y, c26r = g["c26"]  # type: ignore[misc]
    t_rays: list[tuple[tuple[float, float], tuple[float, float]]] = g["c12_t_rays"]  # type: ignore[assignment]

    # Subtle 36 tangent lines fan out around C12
    u_tan = 1.0 if is_thumb else clamp01(u / 0.30)
    nt = max(1, len(t_rays))
    for i, (p1, p2) in enumerate(t_rays):
        lu = clamp01(u_tan * 1.45 - (i / nt) * 0.45)
        if lu > 0.004:
            cv.draw_ray_line(
                p1, p2, lu, cx, cy, hx, color=EXPLORER_LINE, alpha=58, width_px=0.9, tip_glow=False
            )

    # C12 Archimedes inner/outer {4, 6, 12}
    u_c12 = 1.0 if is_thumb else smoothstep((u - 0.04) / 0.22)
    cv.draw_ccw_circle(
        (c12x, c12y),
        _circle_rim_pt(c12x, c12y, c12r, 0.0),
        u_c12,
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=212,
        width_px=2.1,
        tip_glow=(not is_thumb and u_c12 < 0.99),
    )
    _draw_poly_prog(
        cv,
        g["c12_out4"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_TEAL,
        stroke_alpha=182,
        width_px=1.6,
        progress=1.0 if is_thumb else smoothstep((u - 0.16) / 0.24),
    )
    _draw_poly_prog(
        cv,
        g["c12_out6"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_LINE,
        stroke_alpha=202,
        width_px=1.7,
        progress=1.0 if is_thumb else smoothstep((u - 0.24) / 0.24),
    )
    _draw_poly_prog(
        cv,
        g["c12_out12"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_TEAL,
        stroke_alpha=235,
        width_px=2.1,
        fill_alpha=10,
        progress=1.0 if is_thumb else smoothstep((u - 0.30) / 0.26),
    )
    _draw_poly_prog(
        cv,
        g["c12_in12"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_GOLD,
        stroke_alpha=192,
        width_px=1.6,
        progress=1.0 if is_thumb else smoothstep((u - 0.36) / 0.24),
    )
    _draw_poly_prog(
        cv,
        g["c12_in6"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_AMBER,
        stroke_alpha=178,
        width_px=1.4,
        progress=1.0 if is_thumb else smoothstep((u - 0.42) / 0.22),
    )

    # C0 & Soddy C239 concentric 24-gons
    u_c0 = 1.0 if is_thumb else smoothstep((u - 0.18) / 0.22)
    u_c239 = 1.0 if is_thumb else smoothstep((u - 0.28) / 0.20)
    cv.draw_ccw_circle(
        (c0x, c0y),
        _circle_rim_pt(c0x, c0y, c0r, 0.0),
        u_c0,
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=190,
        width_px=1.8,
        tip_glow=False,
    )
    cv.draw_ccw_circle(
        (c239x, c239y),
        _circle_rim_pt(c239x, c239y, c239r, 0.0),
        u_c239,
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=215,
        width_px=1.6,
        tip_glow=False,
    )
    _draw_poly_prog(
        cv,
        g["c0_v24"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_CIRCLE,
        stroke_alpha=225,
        width_px=1.7,
        fill_alpha=12,
        progress=1.0 if is_thumb else smoothstep((u - 0.34) / 0.28),
    )
    _draw_poly_prog(
        cv,
        g["c239_v24"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_TEAL,
        stroke_alpha=235,
        width_px=1.4,
        progress=1.0 if is_thumb else smoothstep((u - 0.42) / 0.26),
    )

    # C26 golden pentagon + pentagram
    u_c26 = 1.0 if is_thumb else smoothstep((u - 0.38) / 0.20)
    cv.draw_ccw_circle(
        (c26x, c26y),
        _circle_rim_pt(c26x, c26y, c26r, 90.0),
        u_c26,
        cx,
        cy,
        hx,
        color=EXPLORER_GOLD,
        alpha=158,
        width_px=1.5,
        tip_glow=False,
    )
    _draw_poly_prog(
        cv,
        g["c26_v5"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_GOLD,
        stroke_alpha=250,
        width_px=2.5,
        fill_alpha=14,
        progress=1.0 if is_thumb else smoothstep((u - 0.44) / 0.24),
        tip_glow=(not is_thumb),
    )
    _draw_poly_prog(
        cv,
        g["c26_v5"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_AMBER,
        stroke_alpha=238,
        width_px=2.0,
        order=[0, 2, 4, 1, 3],
        progress=1.0 if is_thumb else smoothstep((u - 0.50) / 0.24),
        tip_glow=(not is_thumb),
    )

    # Crisp dark-moated vertices & green seeds A, B
    if is_thumb:
        for vx, vy in (*g["c12_out12"], *g["c26_v5"], *g["c0_v24"]):  # type: ignore[misc]
            cv.draw_point(vx, vy, cx, cy, hx, radius_px=2.4, ring_px=1.2, alpha=240)
    else:
        _draw_vert_sparks(
            cv,
            list(g["c12_out12"]),  # type: ignore[arg-type]
            u,
            0.34,
            0.58,
            dur,
            cx,
            cy,
            hx,
            radius_px=2.3,
            ring_px=1.1,
        )
        _draw_vert_sparks(
            cv,
            list(g["c0_v24"]),  # type: ignore[arg-type]
            u,
            0.36,
            0.62,
            dur,
            cx,
            cy,
            hx,
            radius_px=2.1,
            ring_px=1.0,
        )
        _draw_vert_sparks(
            cv,
            list(g["c26_v5"]),  # type: ignore[arg-type]
            u,
            0.46,
            0.70,
            dur,
            cx,
            cy,
            hx,
            radius_px=2.6,
            ring_px=1.3,
        )
    cv.draw_point(-0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_point(0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    return composite_explorer_over_rgb(base, cv.finish())


def _act1_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    g: dict[str, object] = _W["g"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    t = fi / FPS

    c_hook = _find_cue(act, "HOOK_ARCHIMEDES_PENTAGRAM")
    c_l1 = _find_cue(act, "L1_FOUR_EQUILATERALS")
    c_l2 = _find_cue(act, "L2_HEX_CEILING")

    if t < c_l1[0]:
        # 100% ZERO-TEXT full-bleed hook
        u = _cue_u(t, c_hook)
        dur = max(0.01, c_hook[1] - c_hook[0])
        return _render_hook_scene(fc, g, w, h, u, dur).tobytes()

    if t < c_l2[0]:
        # L1_FOUR_EQUILATERALS
        u = _cue_u(t, c_l1)
        dur = max(0.01, c_l1[1] - c_l1[0])
        eu = smoothstep(u)
        cx = _lerp(-0.78, -0.84, eu)
        cy = _lerp(-0.18, -0.12, eu)
        hx = _log_lerp(3.32, 2.98, eu)
        pts: dict[str, tuple[float, float]] = g["l1_pts"]  # type: ignore[assignment]

        cv = ExplorerCanvas(w, h, ss=2)
        u_line = smoothstep((u - 0.03) / 0.16)
        cv.draw_ray_line(
            pts["A"],
            pts["B"],
            u_line,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=136,
            width_px=1.45,
            tip_glow=(u_line < 0.99),
        )
        u_c = smoothstep((u - 0.10) / 0.24)
        cv.draw_ccw_circle(
            pts["A"],
            pts["B"],
            u_c,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=188,
            width_px=1.85,
            tip_glow=(u_c < 0.99),
        )
        cv.draw_ccw_circle(
            pts["B"],
            pts["A"],
            u_c,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=188,
            width_px=1.85,
            tip_glow=(u_c < 0.99),
        )

        # Side sqrt(3): CEF, DFE (teal)
        for ti, tri in enumerate((("C", "E", "F"), ("D", "F", "E"))):
            _draw_poly_prog(
                cv,
                [pts[k] for k in tri],
                cx,
                cy,
                hx,
                stroke=EXPLORER_TEAL,
                stroke_alpha=235,
                width_px=2.3,
                fill_alpha=18,
                progress=smoothstep((u - (0.54 + ti * 0.08)) / 0.20),
                tip_glow=True,
            )
        # Side 1: ABF, AEB (gold)
        for ti, tri in enumerate((("A", "B", "F"), ("A", "E", "B"))):
            _draw_poly_prog(
                cv,
                [pts[k] for k in tri],
                cx,
                cy,
                hx,
                stroke=EXPLORER_GOLD,
                stroke_alpha=250,
                width_px=2.6,
                fill_alpha=24,
                progress=smoothstep((u - (0.38 + ti * 0.08)) / 0.18),
                tip_glow=True,
            )

        lbl_offsets = {
            "A": (-16, 20),
            "B": (16, 20),
            "C": (-18, -16),
            "D": (18, -16),
            "E": (0, 22),
            "F": (0, -22),
        }
        births = {"A": 0.0, "B": 0.0, "E": 0.30, "F": 0.30, "C": 0.34, "D": 0.34}
        for pid, (px, py) in pts.items():
            if pid in {"A", "B"}:
                cv.draw_point(
                    px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
                )
            else:
                age = (u - births[pid]) * dur
                if age >= 0.0:
                    cv.draw_spark_or_point(
                        px, py, age, cx, cy, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720 + 0.2
                    )
            la_val = int(255 * smoothstep((u - births[pid]) / 0.10))
            if la_val > 2:
                cv.draw_label(
                    px,
                    py,
                    pid,
                    cx,
                    cy,
                    hx,
                    offset_px=lbl_offsets[pid],
                    size_px=18,
                    color=EXPLORER_SEED if pid in {"A", "B"} else EXPLORER_WHITE,
                    alpha=la_val,
                )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.14)
        _draw_left_scrim_scaled(im, width_720=380.0, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="Four Equilateral Triangles",
            kicker="LEVEL 1 ORIENTATION",
            title_alpha=hud_a,
        )
        _draw_element_panel_scaled(
            im,
            [
                {
                    "label": "ABF, AEB",
                    "accent": EXPLORER_GOLD,
                    "math_imgs": [mj["s1"]],
                    "alpha": smoothstep((u - 0.32) / 0.14),
                },
                {
                    "label": "CEF, DFE",
                    "accent": EXPLORER_TEAL,
                    "math_imgs": [mj["s_sqrt3"]],
                    "alpha": smoothstep((u - 0.48) / 0.14),
                    "facts": [
                        ("TRIANGLES", "4", EXPLORER_WHITE, smoothstep((u - 0.58) / 0.12)),
                        ("HIGHER ORDERS", "0", EXPLORER_CORAL, smoothstep((u - 0.66) / 0.12)),
                    ],
                },
            ],
            y_top_720=128.0,
            fade_alpha=hud_a,
        )
        return im.tobytes()

    # L2_HEX_CEILING
    u = _cue_u(t, c_l2)
    dur = max(0.01, c_l2[1] - c_l2[0])
    eu = smoothstep(u)
    cx = _lerp(-1.10, -1.18, eu)
    cy = _lerp(0.03, -0.02, eu)
    hx = _log_lerp(4.12, 3.74, eu)
    l2_lines: list[tuple[tuple[float, float], tuple[float, float]]] = g["l2_lines"]  # type: ignore[assignment]
    l2_other: list[tuple[float, float, float]] = g["l2_other_circs"]  # type: ignore[assignment]
    l2_hosts_12: list[tuple[str, tuple[float, float], float, list[tuple[float, float]]]] = g[
        "l2_hosts_12"
    ]  # type: ignore[assignment]
    l2_pts: list[tuple[float, float]] = g["l2_pts"]  # type: ignore[assignment]

    cv = ExplorerCanvas(w, h, ss=2)
    u_bg = smoothstep(u / 0.24)
    if u_bg > 0.004:
        for i, (p1, p2) in enumerate(l2_lines):
            lu = clamp01(u_bg * 1.4 - (i / max(1, len(l2_lines))) * 0.4)
            cv.draw_ray_line(
                p1, p2, lu, cx, cy, hx, color=GRAY_LINE, alpha=118, width_px=1.0, tip_glow=False
            )
        for i, (ccx, ccy, rr) in enumerate(l2_other):
            cu = clamp01(u_bg * 1.4 - (i / max(1, len(l2_other))) * 0.4)
            cv.draw_ccw_circle(
                (ccx, ccy),
                _circle_rim_pt(ccx, ccy, rr, 0.0),
                cu,
                cx,
                cy,
                hx,
                color=GRAY_CIRC,
                alpha=114,
                width_px=1.0,
                tip_glow=False,
                steps_n=120,
            )

    u_hosts = smoothstep((u - 0.14) / 0.22)
    u_p12 = smoothstep((u - 0.28) / 0.26)
    u_p6 = smoothstep((u - 0.48) / 0.22)
    for cid, cc, rr, chosen12 in l2_hosts_12:
        cv.draw_ccw_circle(
            cc,
            _circle_rim_pt(cc[0], cc[1], rr, 0.0),
            u_hosts,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=218,
            width_px=1.9,
            tip_glow=(u_hosts < 0.99),
        )
        if chosen12:
            _draw_poly_prog(
                cv,
                chosen12,
                cx,
                cy,
                hx,
                stroke=EXPLORER_GOLD,
                stroke_alpha=245,
                width_px=2.3,
                fill_alpha=18,
                progress=u_p12,
                tip_glow=True,
            )
            _draw_poly_prog(
                cv,
                [chosen12[i] for i in range(0, 12, 2)],
                cx,
                cy,
                hx,
                stroke=EXPLORER_TEAL,
                stroke_alpha=190,
                width_px=1.45,
                progress=u_p6,
            )
            _draw_vert_sparks(cv, chosen12, u, 0.30, 0.56, dur, cx, cy, hx)
        if u_hosts > 0.45:
            off_y = 26 if cid == "( E A )" else -26
            cv.draw_label(
                cc[0],
                cc[1],
                cid,
                cx,
                cy,
                hx,
                offset_px=(0, off_y),
                size_px=15,
                color=EXPLORER_CIRCLE,
                alpha=int(255 * smoothstep((u_hosts - 0.45) / 0.55)),
            )

    pt_a = int(round(98 * smoothstep((u - 0.12) / 0.18)))
    if pt_a > 2:
        for px, py in l2_pts:
            cv.draw_point(px, py, cx, cy, hx, radius_px=1.5, ring_px=0.5, alpha=pt_a)
    cv.draw_point(-0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_point(0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_label(-0.5, 0.0, "A", cx, cy, hx, offset_px=(-16, 18), size_px=16, color=EXPLORER_SEED)
    cv.draw_label(0.5, 0.0, "B", cx, cy, hx, offset_px=(16, 18), size_px=16, color=EXPLORER_SEED)

    im = cv.finish().convert("RGB")
    hud_a = smoothstep(u / 0.12)
    _draw_left_scrim_scaled(im, width_720=430.0, fade_alpha=hud_a)
    draw_tv_overlay(
        im,
        title="The Hexagonal Ceiling",
        kicker="LEVEL 2 ORIENTATION",
        title_alpha=hud_a,
    )
    _draw_left_rows_scaled(
        im,
        [
            ("INSCRIBED HOSTS", "3:36 · 4:16", EXPLORER_LINE),
            ("HEX · DODECAGON", "6:14 · 12:2", EXPLORER_GOLD),
            ("POINT-SET TOTALS", "564 · 26 · 15 · 2", EXPLORER_WHITE),
            ("5 · 8 · 10 · 15 · 24", "0", EXPLORER_CORAL),
            ("CIRCUMSCRIBED (3..24)", "0", EXPLORER_CORAL),
        ],
        y_top_720=122.0,
        row_step_720=54.0,
        val_size_720=25.0,
        lbl_size_720=12.0,
        row_alphas=[
            smoothstep((u - 0.08) / 0.12),
            smoothstep((u - 0.18) / 0.12),
            smoothstep((u - 0.28) / 0.12),
            smoothstep((u - 0.38) / 0.12),
            smoothstep((u - 0.48) / 0.12),
        ],
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 2: Inscribed Awakening ({5, 8, 10, 15, 24})
# ---------------------------------------------------------------------------


def _act2_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    g: dict[str, object] = _W["g"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    t = fi / FPS

    c_96 = _find_cue(act, "L3_PENTAGONS_DECAGONS")
    c_c26 = _find_cue(act, "C26_PENTAGON_DAG")
    c_c13 = _find_cue(act, "C13_PENTADECAGON")
    c_24 = _find_cue(act, "C0_C239_24GONS")
    c_oct = _find_cue(act, "L3_DECAGON_OCTAGONS")

    if t < c_c26[0]:
        # L3_PENTAGONS_DECAGONS
        u = _cue_u(t, c_96)
        dur = max(0.01, c_96[1] - c_96[0])
        eu = smoothstep(u)
        cx = _lerp(-2.55, -2.20, eu)
        cy = _lerp(0.14, -0.02, eu)
        hx = _log_lerp(11.4, 10.3, eu)

        base = render_c99_dual_fabric(
            fc,
            cx,
            cy,
            hx,
            w,
            h,
            gamma_l=1.50,
            gamma_c=1.50,
            floor_pct=16.0,
            weight_l=0.30,
            weight_c=0.30,
        )
        cv = ExplorerCanvas(w, h, ss=2, transparent=True)
        pentagons: list[tuple[int, list[tuple[float, float]]]] = g["pentagons"]  # type: ignore[assignment]
        decagons: list[tuple[int, tuple[float, float, float], list[tuple[float, float]]]] = g[
            "decagons"
        ]  # type: ignore[assignment]

        # 96 real axial pentagons ripple outward in gold
        n_p = max(1, len(pentagons))
        u_pent = clamp01((u - 0.06) / 0.56)
        for idx, (_cid, verts) in enumerate(pentagons):
            pu = clamp01(u_pent * 2.2 - (idx / n_p) * 1.2)
            if pu > 0.004:
                _draw_poly_prog(
                    cv,
                    verts,
                    cx,
                    cy,
                    hx,
                    stroke=EXPLORER_GOLD,
                    stroke_alpha=128,
                    width_px=1.05,
                    progress=pu,
                )

        # 4 giant r=3 decagons sweep CCW & draw in cyan
        dec_labels = {619: (148, -6), 620: (145, -18), 1013: (155, 8), 1242: (155, -8)}
        u_dc = smoothstep((u - 0.36) / 0.28)
        u_dp = smoothstep((u - 0.48) / 0.30)
        for idx, (cid, (dcx, dcy, dr), dverts) in enumerate(decagons):
            c_u = clamp01(u_dc * 1.35 - idx * 0.12)
            p_u = clamp01(u_dp * 1.35 - idx * 0.12)
            cv.draw_ccw_circle(
                (dcx, dcy),
                _circle_rim_pt(dcx, dcy, dr, 0.0),
                c_u,
                cx,
                cy,
                hx,
                color=EXPLORER_LINE,
                alpha=162,
                width_px=1.4,
                tip_glow=(c_u < 0.99),
            )
            _draw_poly_prog(
                cv,
                dverts,
                cx,
                cy,
                hx,
                stroke=EXPLORER_LINE,
                stroke_alpha=245,
                width_px=2.1,
                fill_alpha=14,
                progress=p_u,
                tip_glow=True,
            )
            _draw_vert_sparks(
                cv,
                dverts,
                u,
                0.50 + idx * 0.04,
                0.76 + idx * 0.04,
                dur,
                cx,
                cy,
                hx,
                radius_px=2.0,
                ring_px=0.9,
            )
            if cid in dec_labels and p_u > 0.35:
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
                    alpha=int(255 * smoothstep((p_u - 0.35) / 0.65)),
                )

        for gx in (-0.5, 0.5):
            cv.draw_circle_static(
                (gx, 0.0), 1.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=220, width_px=1.8
            )
            cv.draw_point(
                gx, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
            )

        im = composite_explorer_over_rgb(base, cv.finish())
        hud_a = smoothstep(u / 0.12)
        _draw_left_scrim_scaled(im, width_720=400.0, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="Pentagons & Decagons",
            kicker="LEVEL 3 AWAKENING",
            title_alpha=hud_a,
        )
        _draw_left_rows_scaled(
            im,
            [
                ("AXIAL PENTAGONS", str(len(pentagons)), EXPLORER_GOLD),
                ("GIANT DECAGONS", str(len(decagons)), EXPLORER_LINE),
            ],
            y_top_720=132.0,
            row_step_720=64.0,
            val_size_720=32.0,
            math_block=mj["sin36"],
            math_label="DEPTH-2 RADICAL",
            math_gap_720=16.0,
            row_alphas=[smoothstep((u - 0.12) / 0.16), smoothstep((u - 0.40) / 0.16)],
            math_alpha=smoothstep((u - 0.56) / 0.18),
        )
        return im.tobytes()

    if t < c_c13[0]:
        # C26_PENTAGON_DAG
        u = _cue_u(t, c_c26)
        dur = max(0.01, c_c26[1] - c_c26[0])
        eu = smoothstep(u)
        c26x, c26y, c26r = g["c26"]  # type: ignore[misc]
        cx = _lerp(c26x - 1.56, c26x - 1.40, eu)
        cy = _lerp(-0.22, -0.10, eu)
        hx = _log_lerp(4.92, 4.46, eu)
        dag: dict[str, object] = g["c26_dag"]  # type: ignore[assignment]
        verts: list[tuple[float, float]] = g["c26_v5"]  # type: ignore[assignment]

        cv = ExplorerCanvas(w, h, ss=2)
        _draw_l2_dag_animated(
            cv,
            dag,
            cx,
            cy,
            hx,
            u_vesica=smoothstep(u / 0.18),
            u_l2=smoothstep((u - 0.10) / 0.24),
            u_l3=smoothstep((u - 0.28) / 0.22),
            line_alpha=68,
            circ_alpha=58,
            l3_alpha=185,
            l3_width=1.6,
        )
        u_c26 = smoothstep((u - 0.38) / 0.20)
        cv.draw_ccw_circle(
            (c26x, c26y),
            _circle_rim_pt(c26x, c26y, c26r, 90.0),
            u_c26,
            cx,
            cy,
            hx,
            color=EXPLORER_TEAL,
            alpha=235,
            width_px=2.2,
            tip_glow=(u_c26 < 0.99),
        )
        _draw_poly_prog(
            cv,
            verts,
            cx,
            cy,
            hx,
            stroke=EXPLORER_GOLD,
            stroke_alpha=250,
            width_px=2.7,
            fill_alpha=18,
            progress=smoothstep((u - 0.50) / 0.24),
            tip_glow=True,
        )
        _draw_poly_prog(
            cv,
            verts,
            cx,
            cy,
            hx,
            stroke=EXPLORER_AMBER,
            stroke_alpha=240,
            width_px=2.0,
            order=[0, 2, 4, 1, 3],
            progress=smoothstep((u - 0.64) / 0.22),
            tip_glow=True,
        )
        _draw_vert_sparks(
            cv,
            verts,
            u,
            0.50,
            0.72,
            dur,
            cx,
            cy,
            hx,
            radius_px=PT_R_720 + 0.5,
            ring_px=PT_RING_720 + 0.2,
        )

        # Direct L2 defining points with clean outward offsets (zero overlap)
        lbl_offs = {
            "A": (-16, 18),
            "B": (16, 18),
            "F": (16, -14),
            "K4": (-28, -12),
            "F7": (28, -12),
            "E7": (-26, 20),
            "L4": (26, 20),
        }
        seed_pts: dict[str, tuple[float, float]] = dag["seed_pts"]  # type: ignore[assignment]
        pa = int(round(255 * smoothstep((u - 0.22) / 0.16)))
        for pid, (px, py) in seed_pts.items():
            is_s = pid in {"A", "B"}
            if is_s:
                cv.draw_point(
                    px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
                )
            elif pa > 2:
                cv.draw_point(px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720, alpha=pa)
            la_v = 255 if is_s else pa
            if pid in lbl_offs and la_v > 2:
                cv.draw_label(
                    px,
                    py,
                    pid,
                    cx,
                    cy,
                    hx,
                    offset_px=lbl_offs[pid],
                    size_px=15 if is_s else 14,
                    color=EXPLORER_SEED if is_s else EXPLORER_WHITE,
                    alpha=la_v,
                )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.12)
        _draw_element_panel_scaled(
            im,
            [
                {
                    "label": "C26  ·  5-gon",
                    "sub": "CENTER A",
                    "accent": EXPLORER_GOLD,
                    "math_imgs": [mj["c26_center"], mj["r_sqrt3"]],
                    "facts": [
                        (
                            "L3 CUTTING LINES",
                            str(dag["n_l3_cuts"]),
                            EXPLORER_LINE,
                            smoothstep((u - 0.28) / 0.14),
                        ),
                        (
                            "L2 DEFINING PTS",
                            str(dag["n_l2_non_center"]),
                            EXPLORER_WHITE,
                            smoothstep((u - 0.36) / 0.14),
                        ),
                        (
                            "ANCESTOR TREE",
                            f"{dag['n_ap']}p · {dag['n_al']}l · {dag['n_ac']}c",
                            _VIOLET,
                            smoothstep((u - 0.44) / 0.14),
                        ),
                    ],
                }
            ],
            y_top_720=44.0,
            fade_alpha=hud_a,
        )
        return im.tobytes()

    if t < c_24[0]:
        # C13_PENTADECAGON
        u = _cue_u(t, c_c13)
        dur = max(0.01, c_c13[1] - c_c13[0])
        eu = smoothstep(u)
        c13x, c13y, c13r = g["c13"]  # type: ignore[misc]
        cx = _lerp(c13x - 1.28, c13x - 1.12, eu)
        cy = _lerp(c13y - 0.08, c13y + 0.02, eu)
        hx = _log_lerp(4.62, 4.18, eu)
        dag = g["c13_dag"]  # type: ignore[assignment]
        verts15: list[tuple[float, float]] = g["c13_v15"]  # type: ignore[assignment]

        cv = ExplorerCanvas(w, h, ss=2)
        _draw_l2_dag_animated(
            cv,
            dag,
            cx,
            cy,
            hx,
            u_vesica=smoothstep(u / 0.16),
            u_l2=smoothstep((u - 0.08) / 0.22),
            u_l3=smoothstep((u - 0.20) / 0.24),
            line_alpha=52,
            circ_alpha=44,
            l3_alpha=158,
            l3_width=1.35,
        )
        u_c13 = smoothstep((u - 0.30) / 0.20)
        cv.draw_ccw_circle(
            (c13x, c13y),
            _circle_rim_pt(c13x, c13y, c13r, 90.0),
            u_c13,
            cx,
            cy,
            hx,
            color=EXPLORER_TEAL,
            alpha=232,
            width_px=2.1,
            tip_glow=(u_c13 < 0.99),
        )
        _draw_poly_prog(
            cv,
            [verts15[i] for i in range(0, 15, 5)],
            cx,
            cy,
            hx,
            stroke=EXPLORER_CIRCLE,
            stroke_alpha=215,
            width_px=1.7,
            progress=smoothstep((u - 0.44) / 0.18),
        )
        _draw_poly_prog(
            cv,
            [verts15[i] for i in range(0, 15, 3)],
            cx,
            cy,
            hx,
            stroke=EXPLORER_AMBER,
            stroke_alpha=235,
            width_px=2.0,
            progress=smoothstep((u - 0.52) / 0.18),
        )
        _draw_poly_prog(
            cv,
            verts15,
            cx,
            cy,
            hx,
            stroke=EXPLORER_TEAL,
            stroke_alpha=250,
            width_px=2.6,
            fill_alpha=14,
            progress=smoothstep((u - 0.62) / 0.24),
            tip_glow=True,
        )
        _draw_vert_sparks(cv, verts15, u, 0.62, 0.86, dur, cx, cy, hx)

        seed_pts = dag["seed_pts"]  # type: ignore[assignment]
        for pid, off in (("A", (-16, 18)), ("B", (16, 18)), ("E", (16, 16))):
            px, py = seed_pts[pid]
            is_s = pid in {"A", "B"}
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                hx,
                radius_px=SEED_R_720 if is_s else PT_R_720,
                ring_px=SEED_RING_720 if is_s else PT_RING_720,
                is_seed=is_s,
            )
            cv.draw_label(
                px,
                py,
                pid,
                cx,
                cy,
                hx,
                offset_px=off,
                size_px=15 if is_s else 14,
                color=EXPLORER_SEED if is_s else EXPLORER_WHITE,
            )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.12)
        _draw_element_panel_scaled(
            im,
            [
                {
                    "label": "C13  ·  15-gon",
                    "sub": "EUCLID IV.16 · CENTER E",
                    "accent": EXPLORER_TEAL,
                    "math_imgs": [mj["c13_center"], mj["r_sqrt3"], mj["three_five"]],
                    "facts": [
                        (
                            "L3 CUTTING LINES",
                            str(dag["n_l3_cuts"]),
                            EXPLORER_LINE,
                            smoothstep((u - 0.24) / 0.14),
                        ),
                        (
                            "L2 DEFINING PTS",
                            str(dag["n_l2_direct"]),
                            EXPLORER_WHITE,
                            smoothstep((u - 0.34) / 0.14),
                        ),
                    ],
                }
            ],
            y_top_720=44.0,
            fade_alpha=hud_a,
        )
        return im.tobytes()

    if t < c_oct[0]:
        # C0_C239_24GONS
        u = _cue_u(t, c_24)
        dur = max(0.01, c_24[1] - c_24[0])
        eu = smoothstep(u)
        c0x, c0y, c0r = g["c0"]  # type: ignore[misc]
        c239x, c239y, c239r = g["c239"]  # type: ignore[misc]
        cx = _lerp(c0x - 0.96, c0x - 0.84, eu)
        cy = _lerp(0.04, -0.02, eu)
        hx = _log_lerp(2.86, 2.44, eu)
        rays24: list[tuple[tuple[float, float], tuple[float, float]]] = g["c0_24_rays"]  # type: ignore[assignment]
        v24_0: list[tuple[float, float]] = g["c0_v24"]  # type: ignore[assignment]
        v24_s: list[tuple[float, float]] = g["c239_v24"]  # type: ignore[assignment]

        cv = ExplorerCanvas(w, h, ss=2)
        u_d = smoothstep((u - 0.04) / 0.32)
        nr = max(1, len(rays24))
        for idx, (p1, p2) in enumerate(rays24):
            ru = clamp01(u_d * 1.45 - (idx / nr) * 0.45)
            if ru > 0.004:
                cv.draw_ray_line(
                    p1,
                    p2,
                    ru,
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_LINE,
                    alpha=145,
                    width_px=1.2,
                    tip_glow=(ru < 0.99),
                )
        cv.draw_ccw_circle(
            (0.5, 0.0),
            (-0.5, 0.0),
            smoothstep(u / 0.22),
            cx,
            cy,
            hx,
            color=VESICA_GHOST,
            alpha=145,
            width_px=1.4,
            tip_glow=False,
        )
        u_c0 = smoothstep((u - 0.16) / 0.20)
        u_c239 = smoothstep((u - 0.26) / 0.20)
        cv.draw_ccw_circle(
            (c0x, c0y),
            _circle_rim_pt(c0x, c0y, c0r, 0.0),
            u_c0,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=235,
            width_px=2.1,
            tip_glow=(u_c0 < 0.99),
        )
        cv.draw_ccw_circle(
            (c239x, c239y),
            _circle_rim_pt(c239x, c239y, c239r, 0.0),
            u_c239,
            cx,
            cy,
            hx,
            color=EXPLORER_TEAL,
            alpha=235,
            width_px=2.0,
            tip_glow=(u_c239 < 0.99),
        )
        _draw_poly_prog(
            cv,
            v24_0,
            cx,
            cy,
            hx,
            stroke=EXPLORER_GOLD,
            stroke_alpha=245,
            width_px=2.3,
            fill_alpha=12,
            progress=smoothstep((u - 0.38) / 0.34),
            tip_glow=True,
        )
        _draw_poly_prog(
            cv,
            v24_s,
            cx,
            cy,
            hx,
            stroke=EXPLORER_TEAL,
            stroke_alpha=245,
            width_px=2.0,
            fill_alpha=22,
            progress=smoothstep((u - 0.44) / 0.34),
            tip_glow=True,
        )
        _draw_vert_sparks(cv, v24_0, u, 0.40, 0.74, dur, cx, cy, hx)
        _draw_vert_sparks(cv, v24_s, u, 0.46, 0.78, dur, cx, cy, hx, radius_px=1.8, ring_px=0.9)
        cv.draw_point(
            c0x, c0y, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
        )
        cv.draw_label(
            c0x, c0y, "A", cx, cy, hx, offset_px=(-16, 18), size_px=16, color=EXPLORER_SEED
        )
        if u_c0 > 0.55:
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
                alpha=int(255 * smoothstep((u_c0 - 0.55) / 0.45)),
            )
        if u_c239 > 0.55:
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
                alpha=int(255 * smoothstep((u_c239 - 0.55) / 0.45)),
            )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.12)
        _draw_element_panel_scaled(
            im,
            [
                {
                    "label": "C0  ·  24-gon",
                    "accent": EXPLORER_GOLD,
                    "math_imgs": [mj["r_one"]],
                    "alpha": smoothstep((u - 0.12) / 0.14),
                },
                {
                    "label": "C239  ·  24-gon",
                    "sub": "SODDY CORE",
                    "accent": EXPLORER_TEAL,
                    "math_imgs": [mj["r_soddy"]],
                    "alpha": smoothstep((u - 0.28) / 0.14),
                    "facts": [
                        (
                            "SHARED L3 DIAMETERS",
                            str(len(rays24)),
                            EXPLORER_LINE,
                            smoothstep((u - 0.36) / 0.14),
                        ),
                        ("L2 DEFINING PTS", "13", EXPLORER_WHITE, smoothstep((u - 0.46) / 0.14)),
                    ],
                },
            ],
            y_top_720=44.0,
            fade_alpha=hud_a,
        )
        return im.tobytes()

    # L3_DECAGON_OCTAGONS
    u = _cue_u(t, c_oct)
    dur = max(0.01, c_oct[1] - c_oct[0])
    eu = smoothstep(u)
    cx = _lerp(-1.16, -1.04, eu)
    cy = _lerp(0.05, -0.02, eu)
    hx = _log_lerp(4.60, 4.18, eu)
    c26x, c26y, c26r = g["c26"]  # type: ignore[misc]
    c1x, c1y, c1r = g["c1"]  # type: ignore[misc]
    v10: list[tuple[float, float]] = g["c26_v10"]  # type: ignore[assignment]
    v8: list[tuple[float, float]] = g["c1_v8"]  # type: ignore[assignment]
    r10: list[tuple[tuple[float, float], tuple[float, float]]] = g["c26_v10_rays"]  # type: ignore[assignment]
    r8: list[tuple[tuple[float, float], tuple[float, float]]] = g["c1_v8_rays"]  # type: ignore[assignment]

    cv = ExplorerCanvas(w, h, ss=2)
    u_r10 = smoothstep(u / 0.24)
    for i, (p1, p2) in enumerate(r10):
        ru = clamp01(u_r10 * 1.4 - (i / max(1, len(r10))) * 0.4)
        cv.draw_ray_line(
            p1, p2, ru, cx, cy, hx, color=EXPLORER_LINE, alpha=110, width_px=1.1, tip_glow=False
        )
    u_r8 = smoothstep((u - 0.36) / 0.22)
    for i, (p1, p2) in enumerate(r8):
        ru = clamp01(u_r8 * 1.4 - (i / max(1, len(r8))) * 0.4)
        cv.draw_ray_line(
            p1, p2, ru, cx, cy, hx, color=EXPLORER_TEAL, alpha=88, width_px=1.0, tip_glow=False
        )

    u_c26 = smoothstep((u - 0.10) / 0.20)
    cv.draw_ccw_circle(
        (c26x, c26y),
        _circle_rim_pt(c26x, c26y, c26r, 90.0),
        u_c26,
        cx,
        cy,
        hx,
        color=EXPLORER_GOLD,
        alpha=215,
        width_px=1.9,
        tip_glow=(u_c26 < 0.99),
    )
    _draw_poly_prog(
        cv,
        v10,
        cx,
        cy,
        hx,
        stroke=EXPLORER_GOLD,
        stroke_alpha=245,
        width_px=2.3,
        fill_alpha=12,
        progress=smoothstep((u - 0.22) / 0.26),
        tip_glow=True,
    )
    _draw_poly_prog(
        cv,
        [v10[i] for i in range(0, 10, 2)],
        cx,
        cy,
        hx,
        stroke=EXPLORER_AMBER,
        stroke_alpha=235,
        width_px=2.0,
        progress=smoothstep((u - 0.36) / 0.20),
    )

    u_c1 = smoothstep((u - 0.44) / 0.20)
    cv.draw_ccw_circle(
        (c1x, c1y),
        _circle_rim_pt(c1x, c1y, c1r, 0.0),
        u_c1,
        cx,
        cy,
        hx,
        color=EXPLORER_TEAL,
        alpha=225,
        width_px=2.0,
        tip_glow=(u_c1 < 0.99),
    )
    _draw_poly_prog(
        cv,
        v8,
        cx,
        cy,
        hx,
        stroke=EXPLORER_TEAL,
        stroke_alpha=250,
        width_px=2.4,
        fill_alpha=22,
        progress=smoothstep((u - 0.56) / 0.24),
        tip_glow=True,
    )
    _draw_vert_sparks(cv, v10, u, 0.24, 0.50, dur, cx, cy, hx)
    _draw_vert_sparks(cv, v8, u, 0.58, 0.80, dur, cx, cy, hx)

    cv.draw_point(-0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_point(0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_label(-0.5, 0.0, "A", cx, cy, hx, offset_px=(-16, 18), size_px=15, color=EXPLORER_SEED)
    cv.draw_label(0.5, 0.0, "B", cx, cy, hx, offset_px=(14, 18), size_px=15, color=EXPLORER_SEED)
    if u_c26 > 0.55:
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
            alpha=int(255 * smoothstep((u_c26 - 0.55) / 0.45)),
        )
    if u_c1 > 0.55:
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
            alpha=int(255 * smoothstep((u_c1 - 0.55) / 0.45)),
        )

    im = cv.finish().convert("RGB")
    hud_a = smoothstep(u / 0.12)
    _draw_left_scrim_scaled(im, width_720=410.0, fade_alpha=hud_a)
    draw_tv_overlay(
        im,
        title="Decagon & Octagons",
        kicker="INSCRIBED ORDERS",
        title_alpha=hud_a,
    )
    _draw_left_rows_scaled(
        im,
        [
            ("C26 DECAGON", f"{len(r10)} L3 lines", EXPLORER_GOLD),
            ("OCTAGON HOSTS", "58 circles", EXPLORER_TEAL),
            ("CORE 240 · 15-GONS", "10 circles", EXPLORER_WHITE),
            ("CORE 240 · 24-GONS", "8 circles", EXPLORER_CIRCLE),
        ],
        y_top_720=132.0,
        row_step_720=64.0,
        val_size_720=29.0,
        row_alphas=[
            smoothstep((u - 0.10) / 0.12),
            smoothstep((u - 0.28) / 0.12),
            smoothstep((u - 0.42) / 0.12),
            smoothstep((u - 0.54) / 0.12),
        ],
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 3: The Circumscribed One-Level Lag Theorem
# ---------------------------------------------------------------------------


def _act3_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    g: dict[str, object] = _W["g"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    t = fi / FPS

    c_lag = _find_cue(act, "LAG_THEOREM_MATRIX")
    c_env = _find_cue(act, "ORIGIN_ENVELOPES")

    if t < c_env[0]:
        # LAG_THEOREM_MATRIX
        u = _cue_u(t, c_lag)
        dur = max(0.01, c_lag[1] - c_lag[0])
        eu = smoothstep(u)
        c26x, c26y, c26r = g["c26"]  # type: ignore[misc]
        cx = _lerp(c26x - 1.52, c26x - 1.36, eu)
        cy = _lerp(0.05, -0.02, eu)
        hx = _log_lerp(4.60, 4.18, eu)
        v5: list[tuple[float, float]] = g["c26_v5"]  # type: ignore[assignment]
        t_rays: list[tuple[tuple[float, float], tuple[float, float]]] = g["c26_t_rays"]  # type: ignore[assignment]
        out6: list[tuple[float, float]] = g["c26_out6"]  # type: ignore[assignment]

        cv = ExplorerCanvas(w, h, ss=2)
        u_tan = smoothstep((u - 0.26) / 0.28)
        nt = max(1, len(t_rays))
        for i, (p1, p2) in enumerate(t_rays):
            lu = clamp01(u_tan * 1.45 - (i / nt) * 0.45)
            if lu > 0.004:
                cv.draw_ray_line(
                    p1,
                    p2,
                    lu,
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_CORAL,
                    alpha=112,
                    width_px=1.2,
                    tip_glow=(lu < 0.99),
                )
        _draw_poly_prog(
            cv,
            out6,
            cx,
            cy,
            hx,
            stroke=EXPLORER_LINE,
            stroke_alpha=190,
            width_px=1.85,
            progress=smoothstep((u - 0.44) / 0.24),
            tip_glow=True,
        )
        u_c26 = smoothstep((u - 0.04) / 0.18)
        cv.draw_ccw_circle(
            (c26x, c26y),
            _circle_rim_pt(c26x, c26y, c26r, 90.0),
            u_c26,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=225,
            width_px=2.0,
            tip_glow=(u_c26 < 0.99),
        )
        _draw_poly_prog(
            cv,
            v5,
            cx,
            cy,
            hx,
            stroke=EXPLORER_GOLD,
            stroke_alpha=250,
            width_px=2.7,
            fill_alpha=22,
            progress=smoothstep((u - 0.12) / 0.20),
            tip_glow=True,
        )
        _draw_vert_sparks(
            cv,
            v5,
            u,
            0.14,
            0.34,
            dur,
            cx,
            cy,
            hx,
            radius_px=PT_R_720 + 0.5,
            ring_px=PT_RING_720 + 0.2,
        )
        cv.draw_point(
            c26x, c26y, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
        )
        cv.draw_label(
            c26x, c26y, "A", cx, cy, hx, offset_px=(-16, 18), size_px=15, color=EXPLORER_SEED
        )
        if u_c26 > 0.55:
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
                alpha=int(255 * smoothstep((u_c26 - 0.55) / 0.45)),
            )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.12)
        _draw_left_scrim_scaled(im, width_720=520.0, fade_alpha=hud_a)
        draw_tv_overlay(
            im,
            title="One-Level Lag",
            kicker="THEOREM",
            title_alpha=hud_a,
        )
        _draw_left_rows_scaled(
            im,
            [
                ("CIRCUMSCRIBED (L2)", "0", EXPLORER_CORAL),
                ("CIRCUMSCRIBED (L3)", "3:210 · 4:66", EXPLORER_LINE),
                ("HEX · DODECAGON", "6:36 · 12:14", EXPLORER_TEAL),
                ("5 · 8 · 10 · 15 · 24", "0", EXPLORER_CORAL),
            ],
            y_top_720=128.0,
            row_step_720=62.0,
            val_size_720=27.0,
            math_block=mj["lag_eq"],
            math_label="L3 INHERITS L2 ORDERS",
            math_gap_720=14.0,
            row_alphas=[
                smoothstep((u - 0.10) / 0.12),
                smoothstep((u - 0.22) / 0.12),
                smoothstep((u - 0.34) / 0.12),
                smoothstep((u - 0.44) / 0.12),
            ],
            math_alpha=smoothstep((u - 0.54) / 0.14),
        )
        return im.tobytes()

    # ORIGIN_ENVELOPES
    u = _cue_u(t, c_env)
    dur = max(0.01, c_env[1] - c_env[0])
    eu = smoothstep(u)
    cx = _lerp(-0.58, -0.49, eu)
    cy = _lerp(0.03, -0.02, eu)
    hx = _log_lerp(1.94, 1.66, eu)
    r_top = float(g["r_top"])  # type: ignore[arg-type]
    r_34: list[tuple[tuple[float, float], tuple[float, float]]] = g["env_rays_34"]  # type: ignore[assignment]
    r_14: list[tuple[tuple[float, float], tuple[float, float]]] = g["env_rays_14"]  # type: ignore[assignment]
    r_tp: list[tuple[tuple[float, float], tuple[float, float]]] = g["env_rays_top"]  # type: ignore[assignment]
    env_hex: list[tuple[float, float]] = g["env_hex"]  # type: ignore[assignment]
    env_tri: list[tuple[float, float]] = g["env_tri"]  # type: ignore[assignment]

    cv = ExplorerCanvas(w, h, ss=2)
    for rays, u0, u_span, col, al, wd in (
        (r_34, 0.04, 0.24, EXPLORER_LINE, 95, 1.1),
        (r_14, 0.18, 0.26, EXPLORER_TEAL, 112, 1.1),
        (r_tp, 0.30, 0.28, EXPLORER_GOLD, 148, 1.35),
    ):
        uu = smoothstep((u - u0) / u_span)
        nr = max(1, len(rays))
        for idx, (p1, p2) in enumerate(rays):
            lu = clamp01(uu * 1.45 - (idx / nr) * 0.45)
            if lu > 0.004:
                cv.draw_ray_line(
                    p1, p2, lu, cx, cy, hx, color=col, alpha=al, width_px=wd, tip_glow=False
                )

    u_ring = smoothstep((u - 0.44) / 0.20)
    cv.draw_ccw_circle(
        (0.0, 0.0),
        _circle_rim_pt(0.0, 0.0, r_top, 0.0),
        u_ring,
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=192,
        width_px=1.5,
        tip_glow=(u_ring < 0.99),
    )
    _draw_poly_prog(
        cv,
        env_hex,
        cx,
        cy,
        hx,
        stroke=EXPLORER_GOLD,
        stroke_alpha=245,
        width_px=2.4,
        fill_alpha=18,
        progress=smoothstep((u - 0.52) / 0.24),
        tip_glow=True,
    )
    _draw_poly_prog(
        cv,
        env_tri,
        cx,
        cy,
        hx,
        stroke=EXPLORER_AMBER,
        stroke_alpha=225,
        width_px=2.0,
        progress=smoothstep((u - 0.62) / 0.22),
    )
    _draw_vert_sparks(cv, env_hex, u, 0.54, 0.78, dur, cx, cy, hx)
    cv.draw_point(0.0, 0.0, cx, cy, hx, radius_px=PT_R_720 + 0.5, ring_px=PT_RING_720)
    cv.draw_label(0.0, 0.0, "O", cx, cy, hx, offset_px=(14, -14), size_px=15, color=EXPLORER_WHITE)

    im = cv.finish().convert("RGB")
    hud_a = smoothstep(u / 0.12)
    _draw_left_scrim_scaled(im, width_720=460.0, fade_alpha=hud_a)
    draw_tv_overlay(
        im,
        title="Origin Tangent Cages",
        kicker="UNCONSTRUCTED ENVELOPES",
        title_alpha=hud_a,
    )
    _draw_left_rows_scaled(
        im,
        [
            ("ENVELOPE COUNTS", "3:5 · 4:27 · 6:5", EXPLORER_GOLD),
            ("5 · 8 · 10 · 12 · 15 · 24", "0", EXPLORER_CORAL),
            ("TOP ENVELOPE", f"{len(r_tp)} lines", EXPLORER_LINE),
        ],
        y_top_720=132.0,
        row_step_720=64.0,
        val_size_720=27.0,
        math_block=mj["env_r"],
        math_label="LINE DISTANCE FROM O",
        math_gap_720=16.0,
        row_alphas=[
            smoothstep((u - 0.14) / 0.14),
            smoothstep((u - 0.30) / 0.14),
            smoothstep((u - 0.46) / 0.14),
        ],
        math_alpha=smoothstep((u - 0.56) / 0.16),
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 4: Archimedes Inner/Outer Traps (C12, C15, Vesica C0)
# ---------------------------------------------------------------------------


def _act4_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    g: dict[str, object] = _W["g"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    t = fi / FPS

    c_c12 = _find_cue(act, "ARCHIMEDES_C12_C15")
    c_c0 = _find_cue(act, "ARCHIMEDES_VESICA_C0")

    if t < c_c0[0]:
        # ARCHIMEDES_C12_C15
        u = _cue_u(t, c_c12)
        dur = max(0.01, c_c12[1] - c_c12[0])
        eu = smoothstep(u)
        c12x, c12y, c12r = g["c12"]  # type: ignore[misc]
        cx = _lerp(c12x - 2.08, c12x - 1.90, eu)
        cy = _lerp(0.06, -0.02, eu)
        hx = _log_lerp(5.40, 4.82, eu)
        t_rays: list[tuple[tuple[float, float], tuple[float, float]]] = g["c12_t_rays"]  # type: ignore[assignment]

        cv = ExplorerCanvas(w, h, ss=2)
        u_tan = smoothstep((u - 0.04) / 0.30)
        nt = max(1, len(t_rays))
        for i, (p1, p2) in enumerate(t_rays):
            lu = clamp01(u_tan * 1.45 - (i / nt) * 0.45)
            if lu > 0.004:
                cv.draw_ray_line(
                    p1,
                    p2,
                    lu,
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_LINE,
                    alpha=84,
                    width_px=1.0,
                    tip_glow=False,
                )

        # Outer Archimedes cages lock progressively
        for key, u0, col, al, wd, fa in (
            ("c12_out3", 0.24, EXPLORER_LINE, 152, 1.3, 0),
            ("c12_out4", 0.34, EXPLORER_TEAL, 188, 1.6, 0),
            ("c12_out6", 0.44, EXPLORER_LINE, 218, 1.9, 0),
            ("c12_out12", 0.54, EXPLORER_TEAL, 250, 2.5, 12),
        ):
            _draw_poly_prog(
                cv,
                g[key],  # type: ignore[arg-type]
                cx,
                cy,
                hx,
                stroke=col,
                stroke_alpha=al,
                width_px=wd,
                fill_alpha=fa,
                progress=smoothstep((u - u0) / 0.22),
                tip_glow=(key == "c12_out12"),
            )

        u_c12 = smoothstep((u - 0.12) / 0.20)
        cv.draw_ccw_circle(
            (c12x, c12y),
            _circle_rim_pt(c12x, c12y, c12r, 0.0),
            u_c12,
            cx,
            cy,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=240,
            width_px=2.3,
            tip_glow=(u_c12 < 0.99),
        )

        # Inner inscribed polygons lock inside C12
        for key, u0, col, al, wd, fa in (
            ("c12_in4", 0.38, EXPLORER_GOLD, 170, 1.4, 0),
            ("c12_in6", 0.48, EXPLORER_AMBER, 210, 1.7, 0),
            ("c12_in12", 0.58, EXPLORER_GOLD, 250, 2.2, 14),
        ):
            _draw_poly_prog(
                cv,
                g[key],  # type: ignore[arg-type]
                cx,
                cy,
                hx,
                stroke=col,
                stroke_alpha=al,
                width_px=wd,
                fill_alpha=fa,
                progress=smoothstep((u - u0) / 0.22),
                tip_glow=(key == "c12_in12"),
            )

        _draw_vert_sparks(cv, list(g["c12_out12"]), u, 0.56, 0.78, dur, cx, cy, hx)  # type: ignore[arg-type]
        _draw_vert_sparks(cv, list(g["c12_in12"]), u, 0.60, 0.82, dur, cx, cy, hx)  # type: ignore[arg-type]
        cv.draw_point(c12x, c12y, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720)
        cv.draw_label(
            c12x, c12y, "C", cx, cy, hx, offset_px=(-16, 18), size_px=15, color=EXPLORER_WHITE
        )
        if u_c12 > 0.55:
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
                alpha=int(255 * smoothstep((u_c12 - 0.55) / 0.45)),
            )

        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.12)
        _draw_element_panel_scaled(
            im,
            [
                {
                    "label": "C12  ·  C15",
                    "sub": "ARCHIMEDES TRAP",
                    "accent": EXPLORER_TEAL,
                    "math_imgs": [mj["c12_spec"], mj["set_34612"]],
                    "facts": [
                        (
                            "EXACT TANGENTS",
                            f"{len(t_rays)} each",
                            EXPLORER_LINE,
                            smoothstep((u - 0.18) / 0.14),
                        ),
                        (
                            "C635 · C969",
                            "36 tangents",
                            EXPLORER_WHITE,
                            smoothstep((u - 0.34) / 0.14),
                        ),
                        (
                            "C764 · C1001",
                            "32 tangents",
                            EXPLORER_WHITE,
                            smoothstep((u - 0.46) / 0.14),
                        ),
                        (
                            "C1103 · C1381",
                            "30 tangents",
                            EXPLORER_WHITE,
                            smoothstep((u - 0.58) / 0.14),
                        ),
                    ],
                }
            ],
            y_top_720=44.0,
            fade_alpha=hud_a,
        )
        return im.tobytes()

    # ARCHIMEDES_VESICA_C0
    u = _cue_u(t, c_c0)
    dur = max(0.01, c_c0[1] - c_c0[0])
    eu = smoothstep(u)
    c0x, c0y, c0r = g["c0"]  # type: ignore[misc]
    cx = _lerp(c0x - 1.06, c0x - 0.94, eu)
    cy = _lerp(0.04, -0.02, eu)
    hx = _log_lerp(3.26, 2.90, eu)
    t_rays = g["c0_t_rays"]  # type: ignore[assignment]

    cv = ExplorerCanvas(w, h, ss=2)
    u_tan = smoothstep((u - 0.04) / 0.30)
    nt = max(1, len(t_rays))
    for i, (p1, p2) in enumerate(t_rays):
        lu = clamp01(u_tan * 1.45 - (i / nt) * 0.45)
        if lu > 0.004:
            cv.draw_ray_line(
                p1, p2, lu, cx, cy, hx, color=EXPLORER_LINE, alpha=110, width_px=1.1, tip_glow=False
            )
    cv.draw_ccw_circle(
        (0.5, 0.0),
        (-0.5, 0.0),
        smoothstep(u / 0.22),
        cx,
        cy,
        hx,
        color=VESICA_GHOST,
        alpha=140,
        width_px=1.3,
        tip_glow=False,
    )

    for key, u0, col, al, wd, fa in (
        ("c0_out3", 0.26, EXPLORER_LINE, 185, 1.6, 0),
        ("c0_out4", 0.36, EXPLORER_TEAL, 240, 2.3, 10),
        ("c0_out6", 0.46, EXPLORER_LINE, 245, 2.4, 12),
    ):
        _draw_poly_prog(
            cv,
            g[key],  # type: ignore[arg-type]
            cx,
            cy,
            hx,
            stroke=col,
            stroke_alpha=al,
            width_px=wd,
            fill_alpha=fa,
            progress=smoothstep((u - u0) / 0.22),
            tip_glow=(key == "c0_out6"),
        )

    u_c0 = smoothstep((u - 0.14) / 0.20)
    cv.draw_ccw_circle(
        (c0x, c0y),
        _circle_rim_pt(c0x, c0y, c0r, 0.0),
        u_c0,
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=245,
        width_px=2.4,
        tip_glow=(u_c0 < 0.99),
    )

    for key, u0, col, al, wd, fa in (
        ("c0_in3", 0.40, EXPLORER_GOLD, 200, 1.6, 0),
        ("c0_in4", 0.48, EXPLORER_AMBER, 225, 1.9, 0),
        ("c0_in6", 0.56, EXPLORER_GOLD, 245, 2.2, 14),
    ):
        _draw_poly_prog(
            cv,
            g[key],  # type: ignore[arg-type]
            cx,
            cy,
            hx,
            stroke=col,
            stroke_alpha=al,
            width_px=wd,
            fill_alpha=fa,
            progress=smoothstep((u - u0) / 0.22),
            tip_glow=(key == "c0_in6"),
        )

    _draw_vert_sparks(cv, list(g["c0_out6"]), u, 0.48, 0.70, dur, cx, cy, hx)  # type: ignore[arg-type]
    _draw_vert_sparks(cv, list(g["c0_out4"]), u, 0.38, 0.60, dur, cx, cy, hx)  # type: ignore[arg-type]
    _draw_vert_sparks(cv, list(g["c0_in6"]), u, 0.58, 0.80, dur, cx, cy, hx)  # type: ignore[arg-type]
    cv.draw_point(c0x, c0y, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
    cv.draw_label(c0x, c0y, "A", cx, cy, hx, offset_px=(-16, 18), size_px=16, color=EXPLORER_SEED)
    if u_c0 > 0.55:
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
            alpha=int(255 * smoothstep((u_c0 - 0.55) / 0.45)),
        )

    im = cv.finish().convert("RGB")
    hud_a = smoothstep(u / 0.12)
    _draw_element_panel_scaled(
        im,
        [
            {
                "label": "C0  ·  Vesica",
                "sub": "CENTER A · INNER & OUTER",
                "accent": EXPLORER_CIRCLE,
                "math_imgs": [mj["c0_spec"], mj["set_346"]],
                "facts": [
                    (
                        "EXACT TANGENTS",
                        str(len(t_rays)),
                        EXPLORER_LINE,
                        smoothstep((u - 0.22) / 0.14),
                    ),
                ],
            }
        ],
        y_top_720=44.0,
        fade_alpha=hud_a,
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 5: 37-Circle Concentric Polygon Towers
# ---------------------------------------------------------------------------


def _act5_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    g: dict[str, object] = _W["g"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    t = fi / FPS

    c_tw = _find_cue(act, "CONCENTRIC_TOWERS_AB")
    u = _cue_u(t, c_tw)
    eu = smoothstep(u)
    cx = _lerp(-1.14, -1.04, eu)
    cy = _lerp(0.05, -0.02, eu)
    hx = _log_lerp(4.62, 4.24, eu)

    base = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        hx,
        w,
        h,
        gamma_l=1.60,
        gamma_c=1.60,
        floor_pct=18.0,
        weight_l=0.22,
        weight_c=0.20,
    )
    cv = ExplorerCanvas(w, h, ss=2, transparent=True)
    a_hosts: list[tuple[float, float, float, bool]] = g["a_hosts"]  # type: ignore[assignment]
    b_hosts: list[tuple[float, float, float, bool]] = g["b_hosts"]  # type: ignore[assignment]

    # 37 concentric circles radiate outward from A and B in lockstep
    u_rad = clamp01((u - 0.03) / 0.48)
    for h_list, col in ((a_hosts, EXPLORER_CIRCLE), (b_hosts, _TOWER_B_COL)):
        nh = max(1, len(h_list))
        for idx, (ccx, ccy, cr, is_hi) in enumerate(h_list):
            cu = clamp01(u_rad * 2.1 - (idx / nh) * 1.1)
            if cu > 0.004:
                al = 185 if is_hi else 94
                wd = 1.5 if is_hi else 1.0
                cv.draw_ccw_circle(
                    (ccx, ccy),
                    _circle_rim_pt(ccx, ccy, cr, 0.0),
                    cu,
                    cx,
                    cy,
                    hx,
                    color=col,
                    alpha=al,
                    width_px=wd,
                    tip_glow=False,
                    steps_n=140,
                )

    # Signature inscribed polygons: C0 24-gon (teal), C26 5-gon (gold), C1 8-gon (cyan)
    _draw_poly_prog(
        cv,
        g["c0_v24"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_TEAL,
        stroke_alpha=228,
        width_px=1.65,
        progress=smoothstep((u - 0.34) / 0.24),
        tip_glow=True,
    )
    _draw_poly_prog(
        cv,
        g["c26_v5"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_GOLD,
        stroke_alpha=245,
        width_px=2.3,
        progress=smoothstep((u - 0.44) / 0.22),
        tip_glow=True,
    )
    _draw_poly_prog(
        cv,
        g["c1_v8"],  # type: ignore[arg-type]
        cx,
        cy,
        hx,
        stroke=EXPLORER_LINE,
        stroke_alpha=235,
        width_px=1.9,
        progress=smoothstep((u - 0.52) / 0.22),
        tip_glow=True,
    )

    cv.draw_point(
        -0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720 + 0.4, ring_px=SEED_RING_720, is_seed=True
    )
    cv.draw_point(
        0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720 + 0.4, ring_px=SEED_RING_720, is_seed=True
    )
    cv.draw_label(-0.5, 0.0, "A", cx, cy, hx, offset_px=(-16, 20), size_px=16, color=EXPLORER_SEED)
    cv.draw_label(0.5, 0.0, "B", cx, cy, hx, offset_px=(16, 20), size_px=16, color=EXPLORER_SEED)

    im = composite_explorer_over_rgb(base, cv.finish())
    hud_a = smoothstep(u / 0.12)
    _draw_left_scrim_scaled(im, width_720=420.0, fade_alpha=hud_a)
    draw_tv_overlay(
        im,
        title="Polygon Towers",
        kicker="CONCENTRIC HIERARCHY",
        title_alpha=hud_a,
    )
    _draw_left_rows_scaled(
        im,
        [
            ("SEEDS A & B", f"{len(a_hosts)} each", EXPLORER_CIRCLE),
            ("VERTICES E & F", "33 each", EXPLORER_LINE),
            ("TOTAL CENTERS", "13", EXPLORER_WHITE),
        ],
        y_top_720=132.0,
        row_step_720=64.0,
        val_size_720=29.0,
        math_block=mj["all8"],
        math_label="ALL 8 ORDERS ON A, B",
        math_gap_720=16.0,
        row_alphas=[
            smoothstep((u - 0.14) / 0.14),
            smoothstep((u - 0.28) / 0.14),
            smoothstep((u - 0.40) / 0.14),
        ],
        math_alpha=smoothstep((u - 0.50) / 0.16),
    )
    handoff_a = smoothstep((u - 0.80) / 0.10)
    if handoff_a > 0.02:
        _draw_callout_bottom_right(
            im, "The Circles  (Flower of Life & Soddy Quads)", "NEXT  ·  EPISODE 5", handoff_a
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


def _build_ep04_thumbnail(fc: FabricContext, g: dict[str, object]) -> Image.Image:
    """Render clean 1280x720 Episode 4 thumbnail directly from real geometry hook."""
    tw, th = 1280, 720
    base = _render_hook_scene(fc, g, tw, th, 1.0, 1.0, is_thumb=True).convert("RGBA")
    scrim = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(250):
        fy = max(0.0, 1.0 - y / 250.0) ** 1.35
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(232 * fy)))
    for y in range(th - 110, th):
        fy = max(0.0, (y - (th - 110)) / 110.0) ** 1.4
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(200 * fy)))

    tx_ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx_ov)
    td.rectangle([38, 42, 46, 178], fill=(*EXPLORER_GOLD, 255))
    td.text(
        (60, 40),
        "GEOMETOR LEVELS  ·  EPISODE 4",
        fill=(*EXPLORER_LINE, 250),
        font=_load_font(22, bold=True),
    )
    td.text(
        (60, 72),
        "THE REGULARS",
        fill=(*EXPLORER_WHITE, 255),
        font=_load_font(60, bold=True),
    )
    td.text(
        (60, 146),
        "96 Pentagons  ·  Archimedes Traps  ·  One-Level Lag",
        fill=(*EXPLORER_GOLD, 250),
        font=_load_font(24, bold=True),
    )
    return Image.alpha_composite(Image.alpha_composite(base, scrim), tx_ov).convert("RGB")


def _promote_ep04(tl: dict[str, object], fc: FabricContext, g: dict[str, object]) -> None:
    acts_by_id = {str(a["id"]): a for a in tl["acts"]}  # type: ignore[union-attr]
    chapters = [
        "0:00 Zero-Text Hook & Level-1 / Level-2 Orientation",
        f"{_fmt_mmss(float(acts_by_id['act2_inscribed_awakening']['start_sec']))}"
        " Inscribed Awakening: 96 Pentagons, Decagons, 15- & 24-gons",
        f"{_fmt_mmss(float(acts_by_id['act3_lag_theorem']['start_sec']))}"
        " The Circumscribed One-Level Lag Theorem",
        f"{_fmt_mmss(float(acts_by_id['act4_archimedes_traps']['start_sec']))}"
        " Archimedes Inner & Outer Traps (C12, C15, Vesica C0)",
        f"{_fmt_mmss(float(acts_by_id['act5_concentric_towers']['start_sec']))}"
        " 37-Circle Concentric Polygon Towers on Seeds A & B",
    ]
    thumb = _build_ep04_thumbnail(fc, g)
    promote_series_package(
        _EP_DIR,
        SLUG,
        ep_num=4,
        title="GEOMETOR Levels — Ep 4: The Regulars",
        description_intro=(
            "Level 3 breaks cleanly past the hexagonal ceiling of Levels 1 and 2 — awakening "
            "96 exact axial pentagons, 4 giant r=3 decagons, 58 octagon hosts, Euclid's IV.16 "
            "15-gon, and concentric 24-gons — while proving the Circumscribed One-Level Lag "
            "Theorem: tangent cages always trail inscribed orders by one full construction level, "
            "locking Archimedes' exact {3,4,6,12} traps on C12/C15 (36 tangents each) and "
            "Vesica C0 (16 tangents)."
        ),
        chapters=chapters,
        tags=[
            "GEOMETOR",
            "regular polygons",
            "Euclidean geometry",
            "Archimedes",
            "pentagon",
            "decagon",
            "pentadecagon",
            "Level 3",
            "straightedge and compass",
        ],
        thumb_img=thumb,
        tl=tl,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Render unified frame-by-frame Episode 4 synced to ``timeline.json``."""
    ap = argparse.ArgumentParser(description="Episode 4: The Regulars renderer")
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
            fc = get_fabric_context()
            geom = _precompute_geometry()
            _promote_ep04(tl, fc, geom)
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
    fc = get_fabric_context()
    mj_cache = _precache_mathjax(w / 1280.0)
    geom = _precompute_geometry()
    print(f"Pre-cached EP04 assets for {w}x{h} in {time.perf_counter() - t_pre:.1f}s")

    initargs = (w, h, mj_cache, geom)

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
                frac = 0.72 if action != "HOOK_ARCHIMEDES_PENTAGRAM" else 0.78
                t_rep = c0 + frac * max(0.05, c1 - c0)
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
    print(f"Rendering EP04 {w}x{h} with {nw} workers -> {target_label}")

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
        _promote_ep04(tl, fc, geom)

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
