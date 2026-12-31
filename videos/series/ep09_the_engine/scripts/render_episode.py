"""Unified frame-by-frame Episode 9 renderer (720p look-dev & 1440p canonical master).

Reads exact locked cue timings from ``timeline.json`` produced by ``studio speak`` +
``common/run_audio.py``. Zero static PNG zooming, zero Gaussian point blur, zero cartoon
funnels, zero arches, zero code dumps, zero CLI flags, zero internal jargon on screen.

Every custom HUD offset, font size, scrim width, line width, point radius, and MathJax
``ex_px`` scales cleanly by ``s = w / 1280.0`` (``2.0`` at ``2560x1440``), keeping the
bottom 18% (``y <= int(1180 * w / 2560)``) completely free of text.

Side-thread point-cloud hooks (when ``common/cache_point_cloud_<w>x<h>.npz`` is present,
or generated in an isolated multi-core subprocess prior to ``mp.Pool`` fork in non-smoke
mode):
  - ``L3_NAIVE_WALL`` transitions into ``Just Points`` (``1.747B`` slots, ``hx = 18.0``).
  - ``OORT_PULLBACK_L3_BOUND`` & ``LEVEL4_CLIFF_FRONTIER`` pair the linear outer-cloud
    pullback with the angle-preserving logarithmic ``30.36M`` full-universe sky-map and
    the verified ``~10×``-per-decade exterior ``LL`` decay ladder.
In ``--smoke-test`` mode without the cache, cleanly falls back to ``render_c99_dual_fabric``
and ``_render_oort_offset`` without ever launching the full ``1.747B`` sweep.
"""

from __future__ import annotations

import os

# Prevent libgomp/OpenBLAS thread oversubscription & post-fork deadlocks inside mp.Pool.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_EP_DIR = Path(__file__).resolve().parents[1]
_SERIES_DIR = _EP_DIR.parent
_COMMON_DIR = _SERIES_DIR / "common"
_REPO_ROOT = _SERIES_DIR.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_COMMON_DIR), str(_SRC_DIR)):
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
    smoothstep,
)
from fabric_render import (  # noqa: E402
    OORT_FRONTIER_LIDS,
    OORT_PRIMARY_LIDS,
    FabricContext,
    _composite_stars,
    get_fabric_context,
    render_c99_dual_fabric,
    render_c99_elemental_hx18,
    render_deep_space_and_log_universe_frame,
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
from geometor.levels.field_render import _load_font, accum_lines, accum_points  # noqa: E402

FPS = 30
SLUG = "ep09_the_engine"
TL_PATH = _EP_DIR / "timeline.json"
WAV_PATH = _EP_DIR / f"{SLUG}.wav"
M4A_PATH = _EP_DIR / f"{SLUG}.m4a"
SEG_DIR = _EP_DIR / "segments"

SIGS_PATH = _REPO_ROOT / "runs" / "l3_structures_sigs.npz"
SECTIONS_DIR = _REPO_ROOT / "runs" / "runpod_l3_waves" / "sections"
OORT_CACHE_PATH = _COMMON_DIR / "cache_l3_oort_cloud.npz"

PHI = (1.0 + math.sqrt(5.0)) / 2.0
Y_ORBIT_3265 = math.sqrt(3.0) / (2.0 * PHI)  # exact horizontal L3 carrier L12288

# Verified real 4-line Klein D2 orbit (multiplicity 4): L6112, L6439, L7083, L7796
D2_ORBIT_MEMBERS = (6112, 6439, 7083, 7796)
D2_REP_LINE = 6112

# Verified real golden triple (3671, 5299, 6346) on L12288 (y = sqrt(3) / (2 phi))
TRIPLE_C27_ID = 27
TRIPLE_L388_ID = 388
TRIPLE_C15_ID = 15
TRIPLE_X1 = 1.0 - math.sqrt(30.0 - 6.0 * math.sqrt(5.0)) / 4.0  # -0.018073920910
TRIPLE_X2 = 1.75 - math.sqrt(5.0) / 4.0  # 1.190983005625
TRIPLE_X3 = 1.5 + math.sqrt(30.0 + 6.0 * math.sqrt(5.0)) / 4.0  # 3.147278207093

# Verified exterior LL crossing decay (~10x per decade, matching PC_HIST_EDGES)
# 100..40M bins verified directly against cache_l3_oort_cloud.npz (1,180,450 total)
EXTERIOR_LL_DECAY: tuple[tuple[str, float, str], ...] = (
    ("13.5–30", 4_890_000.0, "4.89M"),
    ("30–100", 2_800_000.0, "2.80M"),
    ("100–1k", 1_072_110.0, "1.07M"),
    ("1k–10k", 99_040.0, "99,040"),
    ("10k–100k", 8_484.0, "8,484"),
    ("100k–1M", 736.0, "736"),
    ("1M–10M", 72.0, "72"),
    ("10M–40M", 8.0, "8"),
)

SLATE_RGB = (168, 182, 202)
DIM_WHITE = (214, 224, 238)

_ACT_PLAN_IDS = (
    "act1_hook_and_scale",
    "act2_symmetry_folding",
    "act3_carrier_line_pivot",
    "act4_fast_to_exact",
    "act5_archive_and_cliff",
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


def _apply_left_scrim(
    im: Image.Image,
    width_720: float = 440.0,
    alpha_max: int = 224,
    fade_alpha: float = 1.0,
) -> None:
    """Feathered obsidian left scrim (full height fade, bottom 18% free of text)."""
    a = clamp01(fade_alpha)
    if a <= 0.01:
        return
    w, h = im.size
    s = w / 1280.0
    sw = min(w, max(16, int(round(width_720 * s))))
    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    fx = 1.0 - np.clip((xs - 0.56) / 0.44, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    arr = np.zeros((h, sw, 4), dtype=np.uint8)
    arr[..., 0] = BG_RGB[0]
    arr[..., 1] = BG_RGB[1]
    arr[..., 2] = BG_RGB[2]
    arr[..., 3] = (float(alpha_max) * a * fx[None, :]).astype(np.uint8)
    ov = Image.fromarray(arr, mode="RGBA")
    patch = im.crop((0, 0, sw, h)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, 0))


def _draw_left_column(
    im: Image.Image,
    *,
    kicker: str = "",
    title: str = "",
    y_rows_720: float = 122.0,
    rows: list[tuple[str, str, tuple[int, int, int]]] | None = None,
    row_alphas: list[float] | None = None,
    extras: list[tuple[str, str, tuple[int, int, int]]] | None = None,
    extra_alphas: list[float] | None = None,
    math_blocks: list[tuple[str, Image.Image, float, float]] | None = None,
    extra_note_rows: list[tuple[str, str, tuple[int, int, int]]] | None = None,
    note_alphas: list[float] | None = None,
    scrim_width_720: float = 440.0,
    hud_alpha: float = 1.0,
    divider_w_720: float = 230.0,
    row_step_720: float = 60.0,
    compact_step_720: float = 46.0,
    val_size_720: float = 32.0,
    compact_val_size_720: float = 21.0,
) -> int:
    """Flush-left editorial column strictly above bottom 18% safe zone (scaled by w/1280)."""
    ha = clamp01(hud_alpha)
    if ha <= 0.01:
        return int(round(y_rows_720 * im.size[0] / 1280.0))

    _apply_left_scrim(im, width_720=scrim_width_720, alpha_max=222, fade_alpha=ha)

    w, h = im.size
    sc = w / 1280.0
    max_y = _safe_bot_y(w) - int(round(6 * sc))
    x_l = int(round(48 * sc))

    ov = Image.new("RGBA", (min(w, int(round((scrim_width_720 + 60) * sc))), h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    f_kick = _load_font(max(11, int(round(14 * sc))), bold=True)
    f_title = _load_font(max(18, int(round(30 * sc))), bold=True)
    f_lbl = _load_font(max(10, int(round(12.5 * sc))), bold=True)
    f_val = _load_font(max(16, int(round(val_size_720 * sc))), bold=True)
    f_val_sm = _load_font(max(13, int(round(compact_val_size_720 * sc))), bold=True)

    if kicker:
        od.text(
            (x_l, int(round(32 * sc))),
            kicker,
            fill=(*EXPLORER_LINE, int(245 * ha)),
            font=f_kick,
        )
    if title:
        od.text(
            (x_l, int(round(54 * sc))), title, fill=(*EXPLORER_WHITE, int(255 * ha)), font=f_title
        )

    cur_y = int(round(y_rows_720 * sc))
    pending_math: list[tuple[Image.Image, int, int, float]] = []

    def _draw_row(
        lbl: str, val: str, col: tuple[int, int, int], ra: float, *, compact: bool = False
    ) -> None:
        nonlocal cur_y
        step = int(round((compact_step_720 if compact else row_step_720) * sc))
        if cur_y + int(round((36 if compact else 50) * sc)) > max_y:
            return
        a_eff = clamp01(ra * ha)
        if a_eff > 0.01:
            od.text((x_l, cur_y), lbl, fill=(*SLATE_RGB, int(238 * a_eff)), font=f_lbl)
            od.text(
                (x_l, cur_y + int(round(15 * sc))),
                val,
                fill=(*col, int(255 * a_eff)),
                font=f_val_sm if compact else f_val,
            )
        cur_y += step

    def _divider(da: float = 1.0) -> None:
        nonlocal cur_y
        if cur_y + int(round(12 * sc)) > max_y:
            return
        a_eff = clamp01(da * ha)
        if a_eff > 0.01:
            od.line(
                [
                    (x_l, cur_y + int(round(2 * sc))),
                    (x_l + int(round(divider_w_720 * sc)), cur_y + int(round(2 * sc))),
                ],
                fill=(62, 78, 108, int(210 * a_eff)),
                width=max(1, int(round(sc))),
            )
        cur_y += int(round(12 * sc))

    if rows:
        for i, (lbl, val, col) in enumerate(rows):
            ra = row_alphas[i] if (row_alphas is not None and i < len(row_alphas)) else 1.0
            _draw_row(lbl, val, col, ra, compact=False)

    if extras:
        if rows:
            first_ea = extra_alphas[0] if extra_alphas else 1.0
            _divider(first_ea)
        for i, (lbl, val, col) in enumerate(extras):
            ea = extra_alphas[i] if (extra_alphas is not None and i < len(extra_alphas)) else 1.0
            _draw_row(lbl, val, col, ea, compact=True)

    if math_blocks:
        if rows or extras:
            _divider(math_blocks[0][3])
        for lbl, m_img, gap_after_720, ma in math_blocks:
            mh = m_img.height
            lbl_h = int(round(18 * sc)) if lbl else 0
            if cur_y + lbl_h + mh > max_y:
                break
            a_eff = clamp01(ma * ha)
            if lbl and a_eff > 0.01:
                od.text((x_l, cur_y), lbl, fill=(*SLATE_RGB, int(238 * a_eff)), font=f_lbl)
            cur_y += lbl_h
            if a_eff > 0.01:
                pending_math.append((m_img, x_l, cur_y, a_eff))
            cur_y += mh + int(round(gap_after_720 * sc))

    if extra_note_rows:
        first_na = note_alphas[0] if note_alphas else 1.0
        _divider(first_na)
        for i, (lbl, val, col) in enumerate(extra_note_rows):
            na = note_alphas[i] if (note_alphas is not None and i < len(note_alphas)) else 1.0
            _draw_row(lbl, val, col, na, compact=True)

    _paste_rgba(im, ov, 0, 0)
    for m_img, mx, my, ma in pending_math:
        _paste_rgba(im, m_img, mx, my, alpha=ma)
    return cur_y


def _draw_decay_ladder(
    im: Image.Image,
    y_top_720: float,
    progress: float,
    *,
    alpha: float = 1.0,
) -> None:
    """Compact verified ~10x-per-decade exterior LL decay spark-ladder strictly above safe zone."""
    a = clamp01(alpha)
    if a <= 0.01 or progress <= 0.01:
        return
    w, h = im.size
    sc = w / 1280.0
    max_y = _safe_bot_y(w) - int(round(6 * sc))
    x_l = int(round(48 * sc))
    y0 = int(round(y_top_720 * sc))
    hdr_h = int(round(22 * sc))
    row_h = int(round(24 * sc))
    if y0 + hdr_h + 4 * row_h > max_y:
        return

    ov = Image.new("RGBA", (min(w, int(round(420 * sc))), h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    f_hdr = _load_font(max(10, int(round(12 * sc))), bold=True)
    f_bin = _load_font(max(10, int(round(12 * sc))), bold=False)
    f_cnt = _load_font(max(10, int(round(12.5 * sc))), bold=True)

    od.line(
        [(x_l, y0 - int(round(6 * sc))), (x_l + int(round(290 * sc)), y0 - int(round(6 * sc)))],
        fill=(62, 78, 108, int(205 * a)),
        width=max(1, int(round(sc))),
    )
    od.text(
        (x_l, y0),
        "EXTERIOR LL DECAY  (~10× / DECADE)",
        fill=(*SLATE_RGB, int(238 * a)),
        font=f_hdr,
    )

    bar_x0 = x_l + int(round(78 * sc))
    bar_w_max = int(round(150 * sc))
    bar_h = max(4, int(round(10 * sc)))
    cnt_x = bar_x0 + bar_w_max + int(round(10 * sc))
    log_max = math.log10(EXTERIOR_LL_DECAY[0][1])

    for idx, (label, count, count_str) in enumerate(EXTERIOR_LL_DECAY):
        ry = y0 + hdr_h + idx * row_h
        if ry + int(round(18 * sc)) > max_y:
            break
        ru = smoothstep((progress * 1.45) - idx * 0.08)
        if ru <= 0.01:
            continue
        ia = int(round(255 * a * ru))
        frac = max(0.035, math.log10(max(1.0, count)) / log_max) * ru
        bw = max(2, int(round(bar_w_max * frac)))
        # Color ramp from cool cyan (inner dense) to bright gold/white (outer frontier stars)
        if idx >= 6:
            col = EXPLORER_GOLD
        elif idx >= 4:
            col = EXPLORER_WHITE
        else:
            col = EXPLORER_LINE
        od.text((x_l, ry), label, fill=(*DIM_WHITE, int(225 * a * ru)), font=f_bin)
        by = ry + int(round(3 * sc))
        od.rounded_rectangle(
            [bar_x0, by, bar_x0 + bar_w_max, by + bar_h],
            radius=max(2, int(round(2.5 * sc))),
            fill=(18, 26, 42, int(190 * a * ru)),
        )
        od.rounded_rectangle(
            [bar_x0, by, bar_x0 + bw, by + bar_h],
            radius=max(2, int(round(2.5 * sc))),
            fill=(*col, int(235 * a * ru)),
        )
        od.text((cnt_x, ry), count_str, fill=(*col, ia), font=f_cnt)

    _paste_rgba(im, ov, 0, 0)


# ---------------------------------------------------------------------------
# Pre-Caching Helpers (Executed Once on Main Process Before Pool Fork)
# ---------------------------------------------------------------------------


def _load_l2_geometry() -> dict[str, object]:
    m2 = build_level(2)
    pts = [(m2[p].ID, float(p.x.evalf()), float(p.y.evalf())) for p in m2.points]
    lines = [
        (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
            m2[ln].ID,
        )
        for ln in m2.lines
    ]
    circles = [
        (
            float(c.center.x.evalf()),
            float(c.center.y.evalf()),
            float(c.radius.evalf()),
            m2[c].ID,
        )
        for c in m2.circles
    ]
    return {"pts": pts, "lines": lines, "circles": circles}


def _compute_orbit_3265_crossings(lsigs: np.ndarray, csigs: np.ndarray) -> np.ndarray:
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


def _select_orbit_3265_crossing_curves(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    x_min: float,
    x_max: float,
    max_lines: int,
    max_circs: int,
) -> tuple[list[tuple[int, float, float]], list[tuple[int, float, float, float, float]]]:
    y0 = Y_ORBIT_3265
    l_cands: list[tuple[float, int]] = []
    for i in range(0, len(lsigs), 7):
        a, b, c = float(lsigs[i, 0]), float(lsigs[i, 1]), float(lsigs[i, 2])
        if abs(a) < 0.35 or abs(a) > 0.92:
            continue
        x_hit = -(b * y0 + c) / a
        if x_min <= x_hit <= x_max:
            l_cands.append((x_hit, i))
    l_cands.sort()
    chosen_l: list[tuple[int, float, float]] = []
    last_x = -1e9
    step_l = (x_max - x_min) / max(1, max_lines)
    for xh, idx in l_cands:
        if xh - last_x >= step_l * 0.78:
            chosen_l.append((idx, xh, y0))
            last_x = xh
            if len(chosen_l) >= max_lines:
                break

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


def _select_sorted_triples(
    o3265_triples: np.ndarray, o3265_pt_x: np.ndarray
) -> list[tuple[float, float, float]]:
    selected: list[tuple[float, float, float]] = []
    for t_idx in range(0, len(o3265_triples), 41):
        i, j, k = (
            int(o3265_triples[t_idx, 0]),
            int(o3265_triples[t_idx, 1]),
            int(o3265_triples[t_idx, 2]),
        )
        xi, xj, xk = float(o3265_pt_x[i]), float(o3265_pt_x[j]), float(o3265_pt_x[k])
        if 0.0 <= xi and xk <= 3.70 and 0.95 <= (xk - xi) <= 3.35:
            if all(abs(xi - a) > 0.14 or abs(xk - c) > 0.18 for a, _, c in selected):
                selected.append((xi, xj, xk))
                if len(selected) >= 7:
                    break
    return [(TRIPLE_X1, TRIPLE_X2, TRIPLE_X3)] + selected


def _precache_mathjax(scale: float) -> dict[str, Image.Image]:
    def _rj(
        tex: str,
        ex_720: float,
        color: tuple[int, int, int],
        *,
        display: bool = False,
    ) -> Image.Image:
        return render_mathjax_rgba(
            tex, ex_px=ex_720 * scale, color=color, display=display, halo_px=0
        )

    return {
        "mirrors": _rj(r"x = 0,\quad y = 0", 13.5, EXPLORER_TEAL, display=False),
        "carrier_y": _rj(r"y = \frac{\sqrt{3}}{2\varphi}", 15.5, EXPLORER_LINE, display=True),
        "ratio": _rj(
            r"\frac{d_2}{d_1} \approx 1.6180339887\ldots", 13.5, EXPLORER_GOLD, display=True
        ),
        "ratio_rough": _rj(
            r"\frac{d_2}{d_1} \approx 1.618\ldots", 13.5, EXPLORER_LINE, display=True
        ),
        "d1": _rj(r"d_1 = 1.2090569265\ldots", 11.4, EXPLORER_WHITE, display=False),
        "d2": _rj(r"d_2 = 1.9562952014\ldots", 11.4, EXPLORER_AMBER, display=False),
        "x1": _rj(r"x_1 = 1 - \frac{\sqrt{30 - 6\sqrt{5}}}{4}", 10.6, EXPLORER_WHITE),
        "x2": _rj(r"x_2 = \frac{7 - \sqrt{5}}{4}", 10.6, EXPLORER_WHITE),
        "x3": _rj(r"x_3 = \frac{3}{2} + \frac{\sqrt{30 + 6\sqrt{5}}}{4}", 10.6, EXPLORER_WHITE),
        "zero": _rj(r"d_2 - \varphi\,d_1 = 0", 14.4, EXPLORER_TEAL, display=True),
        "l4_cross": _rj(r"\sim 10^{18}", 22.0, EXPLORER_CORAL, display=True),
    }


def _load_pc_cache_if_present(w: int, h: int) -> dict[str, np.ndarray] | None:
    cache_path = _COMMON_DIR / f"cache_point_cloud_{w}x{h}.npz"
    if not cache_path.is_file() or cache_path.stat().st_size <= 10_000:
        return None
    with np.load(cache_path) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def _build_pc_cache_subprocess(w: int, h: int, n_threads: int) -> dict[str, np.ndarray]:
    """Run ``ensure_point_cloud_cache`` in a clean child process before ``mp.Pool`` fork."""
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            f"sys.path.insert(0, {str(_COMMON_DIR)!r}); "
            f"sys.path.insert(0, {str(_SRC_DIR)!r}); "
            "from fabric_render import ensure_point_cloud_cache, get_fabric_context; "
            f"ensure_point_cloud_cache(get_fabric_context(), w={w}, h={h})"
        ),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(max(1, n_threads))
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    subprocess.run(cmd, env=env, check=True)
    loaded = _load_pc_cache_if_present(w, h)
    if loaded is None:
        raise RuntimeError(f"Point-cloud cache was not produced for {w}x{h}")
    return loaded


# ---------------------------------------------------------------------------
# Geometry Drawing Helpers
# ---------------------------------------------------------------------------


def _line_endpoints_from_abc(
    a: float,
    b: float,
    c: float,
    cx: float,
    cy: float,
    half_x: float,
    half_y: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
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
    return (uniq[0], uniq[1]) if len(uniq) >= 2 else None


def _draw_l2_layer(
    cv: ExplorerCanvas,
    l2: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    *,
    ghost: bool = False,
    line_alpha: int = 200,
    circ_alpha: int = 180,
    line_progress: float = 1.0,
    circ_progress: float = 1.0,
    pt_alpha: float = 1.0,
    show_pts: bool = True,
    show_seed_labels: bool = False,
) -> None:
    lines: list[tuple[tuple[float, float], tuple[float, float], str]] = l2["lines"]  # type: ignore[assignment]
    circles: list[tuple[float, float, float, str]] = l2["circles"]  # type: ignore[assignment]
    pts: list[tuple[str, float, float]] = l2["pts"]  # type: ignore[assignment]

    l_col = GRAY_LINE if ghost else EXPLORER_LINE
    c_col = GRAY_CIRC if ghost else EXPLORER_CIRCLE
    lw = 1.05 if ghost else 1.32
    cw = 1.05 if ghost else 1.28

    if line_progress > 0.005 and line_alpha > 2:
        n_l = len(lines)
        for idx, (p1, p2, _lid) in enumerate(lines):
            lu = clamp01(line_progress * (n_l * 0.55 + 1.0) - idx * 0.35)
            if lu <= 0.004:
                continue
            cv.draw_ray_line(
                p1,
                p2,
                lu,
                cx,
                cy,
                half_x,
                color=l_col,
                alpha=line_alpha,
                width_px=lw,
                tip_glow=(not ghost and lu < 0.99),
            )

    if circ_progress > 0.005 and circ_alpha > 2:
        n_c = len(circles)
        for idx, (ccx, ccy, ccr, cid) in enumerate(circles):
            cu = clamp01(circ_progress * (n_c * 0.5 + 1.0) - idx * 0.32)
            if cu <= 0.004:
                continue
            col = VESICA_GHOST if (ghost and cid in ("( A B )", "( B A )")) else c_col
            al = (
                min(255, circ_alpha + 24)
                if (ghost and cid in ("( A B )", "( B A )"))
                else circ_alpha
            )
            if cu >= 0.995:
                cv.draw_circle_static(
                    (ccx, ccy), ccr, cx, cy, half_x, color=col, alpha=al, width_px=cw
                )
            else:
                cv.draw_ccw_circle(
                    (ccx, ccy),
                    (ccx + ccr, ccy),
                    cu,
                    cx,
                    cy,
                    half_x,
                    color=col,
                    alpha=al,
                    width_px=cw,
                    tip_glow=(not ghost),
                )

    if show_pts and pt_alpha > 0.01:
        ia = int(round((145 if ghost else 255) * clamp01(pt_alpha)))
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
                alpha=ia,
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


def _render_dark_gray_l3_bg(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    line_weight: float = 0.52,
    circ_weight: float = 0.40,
) -> Image.Image:
    hy = half_x * h / w
    xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
    l_buf = np.zeros((h, w), dtype=np.float32)
    c_buf = np.zeros((h, w), dtype=np.float32)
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
    rgb = np.empty((h, w, 3), dtype=np.float32)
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
    a = clamp01(intensity)
    if a <= 0.03:
        return
    px, py = cv.to_px(x, y, cx, cy, half_x)
    s = cv.scale
    r_core = max(2.2, (1.8 + 1.6 * a) * s)
    r_ring = max(3.6, (arm_px * 0.52 * a) * s)
    cv.d.ellipse(
        [px - r_ring, py - r_ring, px + r_ring, py + r_ring],
        outline=(*color, int(round(130 * a))),
        width=max(1, int(round(1.1 * s))),
    )
    arm_l = arm_px * (0.65 + 0.7 * a) * s
    cv.d.line(
        [(px - arm_l, py), (px + arm_l, py)],
        fill=(*color, int(round(220 * a))),
        width=max(1, int(round(1.15 * s))),
    )
    cv.d.line(
        [(px, py - arm_l * 0.78), (px, py + arm_l * 0.78)],
        fill=(*color, int(round(190 * a))),
        width=max(1, int(round(1.1 * s))),
    )
    cv.d.ellipse(
        [px - r_core, py - r_core, px + r_core, py + r_core], fill=(*color, int(round(255 * a)))
    )


def _draw_dashed_line_world(
    cv: ExplorerCanvas,
    p1: tuple[float, float],
    p2: tuple[float, float],
    cx: float,
    cy: float,
    half_x: float,
    *,
    color: tuple[int, int, int],
    alpha: int,
    width_px: float = 1.5,
    dash_px_720: float = 18.0,
    progress: float = 1.0,
) -> None:
    if progress <= 0.005 or alpha <= 2:
        return
    a_px = cv.to_px(*p1, cx, cy, half_x)
    b_px = cv.to_px(*p2, cx, cy, half_x)
    dx, dy = b_px[0] - a_px[0], b_px[1] - a_px[1]
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        return
    n = max(1, int(dist / (dash_px_720 * cv.scale)))
    wd = max(1, int(round(width_px * cv.scale)))
    for k in range(0, n, 2):
        t0 = k / n
        if t0 >= progress:
            break
        t1 = min(progress, min(1.0, (k + 1) / n))
        cv.d.line(
            [(a_px[0] + dx * t0, a_px[1] + dy * t0), (a_px[0] + dx * t1, a_px[1] + dy * t1)],
            fill=(*color, alpha),
            width=wd,
        )


def _draw_real_triple_scene(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    w: int,
    h: int,
    *,
    cx: float,
    cy: float,
    half_x: float,
    carrier_u: float = 1.0,
    c27_u: float = 1.0,
    l388_u: float = 1.0,
    c15_u: float = 1.0,
    pts_u: tuple[float, float, float] = (1.0, 1.0, 1.0),
    bar_u: float = 1.0,
    show_coords: bool = False,
    highlight_pulse: float = 1.0,
    recipe_leader_u: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent_alpha_mult: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[Image.Image, ExplorerCanvas]:
    hy = half_x * h / w
    base = _render_dark_gray_l3_bg(
        lsigs, csigs, cx, cy, half_x, w, h, line_weight=0.33, circ_weight=0.27
    )
    cv = ExplorerCanvas(w, h, ss=2, transparent=True)

    # Carrier line L12288
    if carrier_u > 0.005:
        p_l = (-half_x * 1.2 + cx, Y_ORBIT_3265)
        p_r = (half_x * 1.2 + cx, Y_ORBIT_3265)
        cv.draw_ray_line(
            p_l, p_r, carrier_u, cx, cy, half_x, color=EXPLORER_SELECT, alpha=70, width_px=5.4,
            tip_glow=False,
        )
        cv.draw_ray_line(
            p_l, p_r, carrier_u, cx, cy, half_x, color=EXPLORER_LINE, alpha=218, width_px=1.9,
            tip_glow=(carrier_u < 0.99),
        )

    # Parent 1: C27 centered (1, -sqrt(3)/2), r = sqrt(3)
    c27 = csigs[TRIPLE_C27_ID]
    a_c27 = int(round(238 * clamp01(parent_alpha_mult[0])))
    if c27_u > 0.005 and a_c27 > 4:
        if c27_u >= 0.995:
            cv.draw_circle_static(
                (float(c27[0]), float(c27[1])), float(c27[2]), cx, cy, half_x,
                color=EXPLORER_CIRCLE, alpha=a_c27, width_px=2.3,
            )
        else:
            cv.draw_ccw_circle(
                (float(c27[0]), float(c27[1])), (TRIPLE_X1, Y_ORBIT_3265), c27_u, cx, cy, half_x,
                color=EXPLORER_CIRCLE, alpha=a_c27, width_px=2.3, tip_glow=True,
            )

    # Parent 2: L388
    l388 = lsigs[TRIPLE_L388_ID]
    a_l388 = int(round(242 * clamp01(parent_alpha_mult[1])))
    if l388_u > 0.005 and a_l388 > 4:
        ep = _line_endpoints_from_abc(
            float(l388[0]), float(l388[1]), float(l388[2]), cx, cy, half_x, hy
        )
        if ep is not None:
            cv.draw_ray_line(
                ep[0], ep[1], l388_u, cx, cy, half_x, color=EXPLORER_LINE, alpha=a_l388,
                width_px=2.3, tip_glow=(l388_u < 0.99),
            )

    # Parent 3: C15 centered (3/2, 0), r = sqrt(3)
    c15 = csigs[TRIPLE_C15_ID]
    a_c15 = int(round(238 * clamp01(parent_alpha_mult[2])))
    if c15_u > 0.005 and a_c15 > 4:
        if c15_u >= 0.995:
            cv.draw_circle_static(
                (float(c15[0]), float(c15[1])), float(c15[2]), cx, cy, half_x,
                color=EXPLORER_CIRCLE, alpha=a_c15, width_px=2.3,
            )
        else:
            cv.draw_ccw_circle(
                (float(c15[0]), float(c15[1])), (TRIPLE_X3, Y_ORBIT_3265), c15_u, cx, cy, half_x,
                color=EXPLORER_CIRCLE, alpha=a_c15, width_px=2.3, tip_glow=True,
            )

    # Alternating Gold / Amber golden section strictly along the carrier line (zero arches!)
    if bar_u > 0.005:
        b1 = clamp01(bar_u * 2.0)
        b2 = clamp01(bar_u * 2.0 - 1.0)
        if b1 > 0.005:
            cv.draw_segment(
                (TRIPLE_X1, Y_ORBIT_3265), (TRIPLE_X2, Y_ORBIT_3265), cx, cy, half_x,
                color=EXPLORER_GOLD, alpha=255, width_px=4.8, progress=b1,
            )
        if b2 > 0.005:
            cv.draw_segment(
                (TRIPLE_X2, Y_ORBIT_3265), (TRIPLE_X3, Y_ORBIT_3265), cx, cy, half_x,
                color=EXPLORER_AMBER, alpha=255, width_px=4.8, progress=b2,
            )

    # Animated recipe leader lines (used in KF 10: ARCHIVE_LIVE_RECONSTRUCT)
    if any(lu > 0.005 for lu in recipe_leader_u):
        targets = (
            (TRIPLE_X1, Y_ORBIT_3265, 342.0, 344.0, EXPLORER_CIRCLE, True, recipe_leader_u[0]),
            (TRIPLE_X2, Y_ORBIT_3265, 342.0, 412.0, EXPLORER_LINE, False, recipe_leader_u[1]),
            (TRIPLE_X3, Y_ORBIT_3265, 342.0, 480.0, EXPLORER_CIRCLE, False, recipe_leader_u[2]),
        )
        for tx, ty, lx720, ly720, col, route_above, lu in targets:
            if lu <= 0.005:
                continue
            tx_p, ty_p = cv.to_px(tx, ty, cx, cy, half_x)
            sx_p, sy_p = lx720 * cv.scale, ly720 * cv.scale
            elbow_x = (lx720 + 60.0) * cv.scale
            if route_above:
                poly = [
                    (sx_p, sy_p),
                    (elbow_x, sy_p - 44.0 * cv.scale),
                    (tx_p - 26.0 * cv.scale, sy_p - 44.0 * cv.scale),
                    (tx_p, ty_p),
                ]
            else:
                poly = [(sx_p, sy_p), (elbow_x, sy_p), (tx_p, ty_p)]
            # Draw partial polyline up to lu
            segs = [
                (
                    poly[i],
                    poly[i + 1],
                    math.hypot(poly[i + 1][0] - poly[i][0], poly[i + 1][1] - poly[i][1]),
                )
                for i in range(len(poly) - 1)
            ]
            tot = max(1e-3, sum(d for _, _, d in segs))
            rem = tot * clamp01(lu)
            wd = max(1, int(round(1.4 * cv.scale)))
            al_l = int(round(188 * clamp01(lu * 1.6)))
            for p0, p1, sl in segs:
                if rem <= 0:
                    break
                frac = min(1.0, rem / max(1e-3, sl))
                pe = (p0[0] + (p1[0] - p0[0]) * frac, p0[1] + (p1[1] - p0[1]) * frac)
                cv.d.line([p0, pe], fill=(*col, al_l), width=wd)
                rem -= sl
            cv.d.ellipse(
                [
                    sx_p - 3.6 * cv.scale, sy_p - 3.6 * cv.scale,
                    sx_p + 3.6 * cv.scale, sy_p + 3.6 * cv.scale,
                ],
                fill=(*col, int(round(245 * clamp01(lu * 2.0)))),
            )

    # Exact intersection points P1, P2, P3 with dark-moated rings & upright sans-serif IDs
    pt_specs = (
        (TRIPLE_X1, "P1", EXPLORER_GOLD, (-28, -30), pts_u[0]),
        (TRIPLE_X2, "P2", EXPLORER_SELECT, (-10, -32), pts_u[1]),
        (TRIPLE_X3, "P3", EXPLORER_GOLD, (10, -30), pts_u[2]),
    )
    for xv, lbl, col, off, pu in pt_specs:
        if pu <= 0.01:
            continue
        hl_al = int(round(220 * clamp01(pu * highlight_pulse)))
        cv.draw_highlight_point(
            xv, Y_ORBIT_3265, cx, cy, half_x, color=col, alpha=hl_al, outer_radius_px=9.8
        )
        cv.draw_point(
            xv, Y_ORBIT_3265, cx, cy, half_x, radius_px=PT_R_720 * 1.18, ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE, alpha=int(round(255 * clamp01(pu))),
        )
        cv.draw_label(
            xv, Y_ORBIT_3265, lbl, cx, cy, half_x, offset_px=off, size_px=16,
            color=EXPLORER_WHITE, alpha=int(round(255 * clamp01(pu))),
        )

    # Parent curve labels cleanly away from intersections and safe bottom zone
    if c27_u > 0.55 and a_c27 > 80:
        cv.draw_label(
            float(c27[0]) - float(c27[2]) * 0.94,
            float(c27[1]) + float(c27[2]) * 0.34,
            "C27", cx, cy, half_x, offset_px=(-44, -8), size_px=15,
            color=EXPLORER_CIRCLE, alpha=int(round(a_c27 * smoothstep((c27_u - 0.55) / 0.45))),
        )
    if l388_u > 0.55 and a_l388 > 80:
        cv.draw_label(
            0.26, 2.14, "L388", cx, cy, half_x, offset_px=(14, -8), size_px=15,
            color=EXPLORER_LINE, alpha=int(round(a_l388 * smoothstep((l388_u - 0.55) / 0.45))),
        )
    if c15_u > 0.55 and a_c15 > 80:
        cv.draw_label(
            float(c15[0]) + float(c15[2]) * 0.74,
            float(c15[1]) + float(c15[2]) * 0.67,
            "C15", cx, cy, half_x, offset_px=(10, -14), size_px=15,
            color=EXPLORER_CIRCLE, alpha=int(round(a_c15 * smoothstep((c15_u - 0.55) / 0.45))),
        )

    if show_coords and bar_u > 0.35:
        da = int(round(245 * smoothstep((bar_u - 0.35) / 0.45)))
        cv.draw_label(
            0.55, Y_ORBIT_3265, "d1", cx, cy, half_x, offset_px=(-10, 14),
            size_px=15, color=EXPLORER_GOLD, alpha=da,
        )
        cv.draw_label(
            2.38, Y_ORBIT_3265, "d2", cx, cy, half_x, offset_px=(-10, 14),
            size_px=15, color=EXPLORER_AMBER, alpha=da,
        )

    return base, cv


def _render_oort_offset(
    fc: FabricContext,
    oort: dict[str, np.ndarray],
    cx_w: float,
    hx: float,
    w: int,
    h: int,
    *,
    show_stars: bool = True,
    show_rings: bool = True,
    show_frontier: bool = True,
    frontier_pulse: float = 1.0,
) -> Image.Image:
    """Native HDR Oort-cloud pullback shifted cleanly for flush-left typography."""
    hy = hx * h / w
    xmin, xmax, ymin, ymax = cx_w - hx, cx_w + hx, -hy, hy

    lbuf = np.zeros((h, w), dtype=np.float32)
    accum_lines(lbuf, fc.la, fc.lb, fc.lc, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    cbuf: np.ndarray | None = None
    if hx <= 600.0:
        cbuf = np.zeros((h, w), dtype=np.float32)
        accum_circles_fast(cbuf, fc.ccx, fc.ccy, fc.ccr, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)

    dec = max(0.0, math.log10(max(hx, 15.0) / 15.0))
    l_nz = lbuf[lbuf > 0]
    p_l = max(1.0, float(np.percentile(l_nz, 99.6))) if l_nz.size > 0 else 1.0
    l_scale = 0.85 * (1.0 - 0.10 * min(dec, 6.5))
    l_val = (np.clip(np.log1p(lbuf * (8.0 / p_l)) / math.log1p(12.0), 0.0, 1.0) ** 1.65) * l_scale

    arr = np.empty((h, w, 3), dtype=np.float32)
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
            sbuf = np.zeros((h * ss_o, w * ss_o), dtype=np.float32)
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

    ov = ExplorerCanvas(w, h, ss=2, transparent=True)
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
            r_px = (r_val / hx) * (w * 0.5)
            if r_px < 4.0 or r_px > w * 0.72:
                continue
            ov.draw_circle_static(
                (0.0, 0.0), r_val, cx_w, 0.0, hx, color=col, alpha=190, width_px=1.35
            )
            if 55.0 <= r_px <= h * 0.44:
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
            ep = _line_endpoints_from_abc(la_i, lb_i, lc_i, cx_w, 0.0, hx, hy)
            if ep is not None:
                ov.draw_segment(
                    ep[0],
                    ep[1],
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
        hl_al = int(round(220 * clamp01(frontier_pulse)))
        for px_w, py_w in oort["pts_30m"]:
            ov.draw_highlight_point(
                float(px_w),
                float(py_w),
                cx_w,
                0.0,
                hx,
                color=EXPLORER_GOLD,
                alpha=hl_al,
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
# Worker State
# ---------------------------------------------------------------------------

_W: dict[str, object] = {}


def _init_worker(
    w: int,
    h: int,
    mj_cache: dict[str, Image.Image],
    l2: dict[str, object],
    lsigs: np.ndarray,
    csigs: np.ndarray,
    all_x: np.ndarray,
    hook_l_hits: list[tuple[int, float, float]],
    hook_c_hits: list[tuple[int, float, float, float, float]],
    pivot_l_hits: list[tuple[int, float, float]],
    pivot_c_hits: list[tuple[int, float, float, float, float]],
    hook_spark_xs: np.ndarray,
    sorted_triples: list[tuple[float, float, float]],
    oort: dict[str, np.ndarray],
    pc_cache: dict[str, np.ndarray] | None,
    pc_pts_hx18_u8: np.ndarray | None,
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
            "lsigs": lsigs,
            "csigs": csigs,
            "all_x": all_x,
            "hook_l_hits": hook_l_hits,
            "hook_c_hits": hook_c_hits,
            "pivot_l_hits": pivot_l_hits,
            "pivot_c_hits": pivot_c_hits,
            "hook_spark_xs": hook_spark_xs,
            "sorted_triples": sorted_triples,
            "oort": oort,
            "pc_cache": pc_cache,
            "pc_pts_hx18_u8": pc_pts_hx18_u8,
        }
    )


# ---------------------------------------------------------------------------
# Act Renderers (True Frame-by-Frame Motion on Every Cue)
# ---------------------------------------------------------------------------


def _act1_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    t = fi / FPS
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    lsigs: np.ndarray = _W["lsigs"]  # type: ignore[assignment]
    csigs: np.ndarray = _W["csigs"]  # type: ignore[assignment]
    pc_pts_u8: np.ndarray | None = _W["pc_pts_hx18_u8"]  # type: ignore[assignment]

    c_hook = _find_cue(act, "HOOK_CARRIER_SWEEP")
    c_l2 = _find_cue(act, "L2_SOLVES_DIRECTLY")
    c_wall = _find_cue(act, "L3_NAIVE_WALL")

    # Cue 1 — HOOK_CARRIER_SWEEP (100% ZERO TEXT!)
    if t < c_l2[0]:
        u = _cue_u(t, c_hook)
        eu = smoothstep(u)
        cx = _lerp(-0.26, 0.24, eu)
        cy = Y_ORBIT_3265
        half_x = _lerp(4.36, 3.92, eu)
        hy = half_x * h / w
        x_scan = _lerp(-3.55, 3.45, 0.12 * u + 0.88 * smoothstep(u))

        base = _render_dark_gray_l3_bg(
            lsigs, csigs, cx, cy, half_x, w, h, line_weight=0.52, circ_weight=0.40
        )
        cv = ExplorerCanvas(w, h, ss=2, transparent=True)
        l_hits: list[tuple[int, float, float]] = _W["hook_l_hits"]  # type: ignore[assignment]
        c_hits: list[tuple[int, float, float, float, float]] = _W["hook_c_hits"]  # type: ignore[assignment]
        spark_xs: np.ndarray = _W["hook_spark_xs"]  # type: ignore[assignment]

        for idx, xh, _yh in l_hits:
            a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
            ep = _line_endpoints_from_abc(a, b, c, cx, cy, half_x, hy)
            if ep is None:
                continue
            prox = math.exp(-(((xh - x_scan) / 0.85) ** 2))
            if xh <= x_scan + 0.08:
                al = int(round(48 + 138 * prox))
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

        cv.draw_segment(
            (cx - half_x * 1.08, Y_ORBIT_3265), (x_scan, Y_ORBIT_3265), cx, cy, half_x,
            color=EXPLORER_SELECT, alpha=90, width_px=6.5,
        )
        cv.draw_segment(
            (cx - half_x * 1.08, Y_ORBIT_3265), (x_scan, Y_ORBIT_3265), cx, cy, half_x,
            color=EXPLORER_LINE, alpha=250, width_px=2.3,
        )
        cv.draw_segment(
            (x_scan, Y_ORBIT_3265), (cx + half_x * 1.08, Y_ORBIT_3265), cx, cy, half_x,
            color=(86, 124, 152), alpha=155, width_px=1.45,
        )
        cv.draw_segment(
            (x_scan, cy - hy * 1.02), (x_scan, cy + hy * 1.02), cx, cy, half_x,
            color=EXPLORER_GOLD, alpha=58, width_px=4.8,
        )
        cv.draw_segment(
            (x_scan, cy - hy * 1.02), (x_scan, cy + hy * 1.02), cx, cy, half_x,
            color=EXPLORER_GOLD, alpha=220, width_px=1.4,
        )

        for xvf_raw in spark_xs:
            xvf = float(xvf_raw)
            if xvf < cx - half_x - 0.1 or xvf > cx + half_x + 0.1:
                continue
            if xvf > x_scan + 0.04:
                cv.draw_point(
                    xvf, Y_ORBIT_3265, cx, cy, half_x, radius_px=1.15, ring_px=0.45,
                    fill_color=(118, 138, 168), alpha=115,
                )
            elif x_scan - 0.65 <= xvf <= x_scan + 0.04:
                p = math.exp(-(((xvf - x_scan) / 0.30) ** 2))
                _draw_spark(
                    cv, xvf, Y_ORBIT_3265, cx, cy, half_x, 0.45 + 0.55 * p,
                    color=EXPLORER_WHITE, arm_px=7.5 + 8.0 * p,
                )
            else:
                cv.draw_point(
                    xvf, Y_ORBIT_3265, cx, cy, half_x,
                    radius_px=1.65 + 0.85 * math.exp(-(((xvf - x_scan) / 2.2) ** 2)),
                    ring_px=0.95, fill_color=EXPLORER_WHITE, alpha=235,
                )

        for _idx, xh, yh in l_hits:
            if x_scan - 1.1 <= xh <= x_scan + 0.05:
                p = math.exp(-(((xh - x_scan) / 0.45) ** 2))
                _draw_spark(
                    cv, xh, yh, cx, cy, half_x, 0.5 + 0.5 * p,
                    color=EXPLORER_GOLD if p > 0.72 else EXPLORER_WHITE, arm_px=13.0,
                )

        for tx in (TRIPLE_X1, TRIPLE_X2, TRIPLE_X3):
            if tx <= x_scan:
                _draw_spark(
                    cv, tx, Y_ORBIT_3265, cx, cy, half_x, 0.88, color=EXPLORER_GOLD, arm_px=11.5
                )

        return composite_explorer_over_rgb(base, cv.finish()).tobytes()

    # Cue 2 — L2_SOLVES_DIRECTLY
    if t < c_wall[0]:
        u = _cue_u(t, c_l2)
        eu = smoothstep(u)
        cx = _lerp(-2.35, -1.96, eu)
        cy = _lerp(-0.22, -0.26, eu)
        half_x = _log_lerp(8.20, 7.42, eu)

        cv = ExplorerCanvas(w, h, ss=2, transparent=False)
        _draw_l2_layer(
            cv,
            l2,
            cx,
            cy,
            half_x,
            ghost=False,
            line_alpha=215,
            circ_alpha=185,
            line_progress=smoothstep(u / 0.28),
            circ_progress=smoothstep((u - 0.14) / 0.34),
            pt_alpha=smoothstep((u - 0.36) / 0.22),
            show_pts=True,
            show_seed_labels=True,
        )
        im = cv.finish().convert("RGB")
        hud_a = smoothstep(u / 0.12)
        draw_left_tally(
            im,
            points=203,
            lines=10,
            circles=16,
            alpha=hud_a,
            y_top_720=128,
            extras=[
                ("PAIRS", "15", EXPLORER_WHITE),
                ("DIRECT SOLVE", "< 2 s", EXPLORER_GOLD),
            ],
        )
        draw_tv_overlay(
            im, kicker="LEVEL 2  ·  ORIENTATION", title="Solves Directly", title_alpha=hud_a
        )
        return im.tobytes()

    # Cue 3 — L3_NAIVE_WALL (+ smooth cross-fade into Just Points 1.747B hx=18.0 when cached)
    u = _cue_u(t, c_wall)
    eu = smoothstep(u)
    cx = _lerp(-2.15, -2.95, eu)
    cy = _lerp(-0.22, -0.10, eu)
    hx_end = 18.0 if pc_pts_u8 is not None else 13.8
    half_x = _log_lerp(8.20, hx_end, smoothstep(min(1.0, u / 0.72)))

    fabric_im = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        half_x,
        w,
        h,
        gamma_l=1.68,
        gamma_c=1.66,
        floor_pct=12.0,
        weight_l=0.92,
        weight_c=0.90,
    )
    if pc_pts_u8 is not None and u > 0.48:
        # Cross-fade cleanly into registered Just Points (1.747B slots, hx = 18.0)
        blend_u = smoothstep((u - 0.48) / 0.30)
        # Render centered hx=18 dual fabric slightly faded so transition reads seamlessly
        pts_im = Image.fromarray(pc_pts_u8, mode="RGB")
        im = Image.blend(fabric_im, pts_im, blend_u)
    else:
        im = fabric_im

    l2_fade = 1.0 - smoothstep((u - 0.10) / 0.45)
    if l2_fade > 0.03:
        cv = ExplorerCanvas(w, h, ss=2, transparent=True)
        _draw_l2_layer(
            cv, l2, cx, cy, half_x, ghost=True,
            line_alpha=int(round(72 * l2_fade)), circ_alpha=int(round(58 * l2_fade)),
            show_pts=False, show_seed_labels=False,
        )
        im = composite_explorer_over_rgb(im, cv.finish())

    in_pts_phase = pc_pts_u8 is not None and u > 0.56
    _draw_left_column(
        im,
        kicker="LEVEL 3  ·  POINT-CLOUD WALL" if in_pts_phase else "LEVEL 3  ·  BRUTE-FORCE CLIFF",
        title="1.747B Crossing Slots" if in_pts_phase else "The Naive Wall",
        y_rows_720=114,
        rows=[
            ("POINT PAIRS", "20,503", EXPLORER_WHITE),
            ("UNIQUE CURVES", "50,281", EXPLORER_LINE),
            ("CROSSING SLOTS", "~2.37 B", EXPLORER_GOLD),
        ],
        row_alphas=[
            smoothstep(u / 0.14),
            smoothstep((u - 0.10) / 0.14),
            smoothstep((u - 0.22) / 0.14),
        ],
        extras=[
            ("LEVEL GROWTH", "2 → 6 → 203 → ~1.72B", EXPLORER_TEAL),
            ("NAIVE TIME", "~8,180 CPU-h", EXPLORER_CORAL),
            ("NAIVE STORAGE", "2 TB", EXPLORER_CORAL),
        ],
        extra_alphas=[
            smoothstep((u - 0.06) / 0.16),
            smoothstep((u - 0.34) / 0.16),
            smoothstep((u - 0.42) / 0.16),
        ],
        compact_val_size_720=19.0,
        scrim_width_720=438.0,
        hud_alpha=smoothstep(u / 0.10),
    )
    return im.tobytes()


def _act2_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    t = fi / FPS
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    lsigs: np.ndarray = _W["lsigs"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    c_orbit = _find_cue(act, "D2_FOUR_LINE_ORBIT")
    c_fold = _find_cue(act, "D2_FOLD_REDUCTION")

    # Cue 4 — D2_FOUR_LINE_ORBIT
    if t < c_fold[0]:
        u = _cue_u(t, c_orbit)
        eu = smoothstep(u)
        cx = _lerp(-1.85, -1.62, eu)
        cy = _lerp(-0.18, -0.14, eu)
        half_x = _log_lerp(6.85, 6.08, eu)
        hy = half_x * h / w

        cv = ExplorerCanvas(w, h, ss=2, transparent=False)
        _draw_l2_layer(
            cv, l2, cx, cy, half_x, ghost=True, line_alpha=72, circ_alpha=68,
            show_pts=False, show_seed_labels=True,
        )

        ax_u = smoothstep((u - 0.06) / 0.24)
        _draw_dashed_line_world(
            cv, (-10.0, 0.0), (10.0, 0.0), cx, cy, half_x,
            color=EXPLORER_TEAL, alpha=158, width_px=1.5, progress=ax_u,
        )
        _draw_dashed_line_world(
            cv, (0.0, -8.0), (0.0, 8.0), cx, cy, half_x,
            color=EXPLORER_TEAL, alpha=158, width_px=1.5, progress=ax_u,
        )

        for m_i, idx in enumerate(D2_ORBIT_MEMBERS):
            lu = smoothstep((u - 0.16 - m_i * 0.10) / 0.18)
            if lu <= 0.005:
                continue
            a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
            ep = _line_endpoints_from_abc(a, b, c, cx, cy, half_x, hy)
            if ep is None:
                continue
            if idx == D2_REP_LINE:
                cv.draw_ray_line(
                    ep[0], ep[1], lu, cx, cy, half_x, color=EXPLORER_GOLD, alpha=95, width_px=6.8,
                    tip_glow=False,
                )
                cv.draw_ray_line(
                    ep[0], ep[1], lu, cx, cy, half_x, color=EXPLORER_GOLD, alpha=255, width_px=2.6,
                    tip_glow=(lu < 0.99),
                )
            else:
                cv.draw_ray_line(
                    ep[0], ep[1], lu, cx, cy, half_x, color=EXPLORER_LINE, alpha=235, width_px=2.1,
                    tip_glow=(lu < 0.99),
                )

        label_specs = (
            (6112, 2.35, EXPLORER_GOLD, (-22, -26), 0.28),
            (6439, 2.35, EXPLORER_LINE, (-22, 12), 0.38),
            (7083, -2.35, EXPLORER_LINE, (-24, -26), 0.48),
            (7796, -2.35, EXPLORER_LINE, (-24, 12), 0.58),
        )
        for idx, x_lbl, col, off, t0 in label_specs:
            la = smoothstep((u - t0) / 0.14)
            if la <= 0.01:
                continue
            a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
            y_lbl = -(a * x_lbl + c) / b
            cv.draw_label(
                x_lbl, y_lbl, f"L{idx}", cx, cy, half_x, offset_px=off, size_px=15,
                color=col, alpha=int(round(255 * la)),
            )
            fx, fy = -a * c, -b * c
            if idx == D2_REP_LINE:
                cv.draw_highlight_point(
                    fx, fy, cx, cy, half_x, color=EXPLORER_GOLD, alpha=int(round(215 * la)),
                    outer_radius_px=9.0,
                )
            cv.draw_point(
                fx, fy, cx, cy, half_x, radius_px=PT_R_720 * 1.15, ring_px=PT_RING_720,
                fill_color=EXPLORER_WHITE, alpha=int(round(255 * la)),
            )

        im = cv.finish().convert("RGB")
        _draw_left_column(
            im,
            kicker="LEVEL 3  ·  SYMMETRY FOLDING",
            title="One Line Certifies Four",
            y_rows_720=124,
            rows=[("ONE ORBIT", "4 LINES", EXPLORER_GOLD)],
            row_alphas=[smoothstep((u - 0.12) / 0.16)],
            math_blocks=[("MIRROR AXES", mj["mirrors"], 12.0, smoothstep((u - 0.24) / 0.18))],
            scrim_width_720=415.0,
            hud_alpha=smoothstep(u / 0.10),
        )
        return im.tobytes()

    # Cue 5 — D2_FOLD_REDUCTION
    u = _cue_u(t, c_fold)
    eu = smoothstep(u)
    cx = _lerp(-1.62, -1.72, eu)
    cy = _lerp(-0.14, -0.18, eu)
    half_x = _log_lerp(6.08, 5.75, eu)
    hy = half_x * h / w
    fold_u = smoothstep((u - 0.08) / 0.34)

    cv = ExplorerCanvas(w, h, ss=2, transparent=False)
    for i in range(0, len(lsigs), 75):
        a, b, c = float(lsigs[i, 0]), float(lsigs[i, 1]), float(lsigs[i, 2])
        ep = _line_endpoints_from_abc(a, b, c, cx, cy, half_x, hy)
        if ep is not None:
            cv.draw_segment(ep[0], ep[1], cx, cy, half_x, color=GRAY_LINE, alpha=58, width_px=0.9)

    _draw_l2_layer(cv, l2, cx, cy, half_x, ghost=True, line_alpha=46, circ_alpha=42, show_pts=False)

    # Gently veil the 3 redundant quadrants while keeping L3 lines continuous beneath
    ox, oy = cv.to_px(0.0, 0.0, cx, cy, half_x)
    veil_a = int(round(112 * fold_u))
    if veil_a > 2:
        for q_rect in ([0, 0, ox, oy], [ox, 0, cv.sw, oy], [0, oy, ox, cv.sh]):
            cv.d.rectangle(q_rect, fill=(5, 7, 12, veil_a))

    for p1, p2 in (((-10.0, 0.0), (10.0, 0.0)), ((0.0, -8.0), (0.0, 8.0))):
        _draw_dashed_line_world(
            cv, p1, p2, cx, cy, half_x, color=EXPLORER_TEAL, alpha=165, width_px=1.45
        )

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
            ghost_al = int(round(_lerp(220.0, 118.0, fold_u)))
            _draw_dashed_line_world(
                cv, ep[0], ep[1], cx, cy, half_x, color=EXPLORER_LINE, alpha=ghost_al,
                width_px=1.5, dash_px_720=15.0,
            )

    ra, rb, rc = (
        float(lsigs[D2_REP_LINE, 0]),
        float(lsigs[D2_REP_LINE, 1]),
        float(lsigs[D2_REP_LINE, 2]),
    )
    rx, ry = -ra * rc, -rb * rc
    arrow_u = smoothstep((u - 0.16) / 0.30)
    pulse = 0.85 + 0.15 * math.sin(u * math.pi * 6.0)
    for idx in D2_ORBIT_MEMBERS:
        a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
        fx, fy = -a * c, -b * c
        if idx == D2_REP_LINE:
            cv.draw_highlight_point(
                fx, fy, cx, cy, half_x, color=EXPLORER_GOLD, alpha=int(round(235 * pulse)),
                outer_radius_px=10.5 + 2.0 * (1.0 - pulse),
            )
            cv.draw_point(
                fx, fy, cx, cy, half_x, radius_px=PT_R_720 * 1.25, ring_px=PT_RING_720,
                fill_color=EXPLORER_WHITE, alpha=255,
            )
        else:
            cv.draw_highlight_point(
                fx, fy, cx, cy, half_x, color=EXPLORER_LINE, alpha=165, outer_radius_px=5.8
            )
            cv.draw_point(
                fx, fy, cx, cy, half_x, radius_px=2.3, ring_px=1.0,
                fill_color=EXPLORER_WHITE, alpha=225,
            )
            if arrow_u > 0.02:
                a_p = cv.to_px(fx, fy, cx, cy, half_x)
                b_p = cv.to_px(rx, ry, cx, cy, half_x)
                ux, uy = b_p[0] - a_p[0], b_p[1] - a_p[1]
                ln = math.hypot(ux, uy)
                if ln > 18 * cv.scale:
                    ux, uy = ux / ln, uy / ln
                    st = (a_p[0] + ux * 16 * cv.scale, a_p[1] + uy * 16 * cv.scale)
                    full_en = (b_p[0] - ux * 20 * cv.scale, b_p[1] - uy * 20 * cv.scale)
                    en = (
                        st[0] + (full_en[0] - st[0]) * arrow_u,
                        st[1] + (full_en[1] - st[1]) * arrow_u,
                    )
                    cv.d.line(
                        [st, en], fill=(*EXPLORER_TEAL, 190),
                        width=max(1, int(round(1.65 * cv.scale))),
                    )
                    if arrow_u > 0.25:
                        ah = 8.5 * cv.scale
                        px_n, py_n = -uy, ux
                        ah_al = int(round(215 * smoothstep((arrow_u - 0.25) / 0.25)))
                        cv.d.polygon(
                            [
                                en,
                                (
                                    en[0] - ux * ah + px_n * ah * 0.45,
                                    en[1] - uy * ah + py_n * ah * 0.45,
                                ),
                                (
                                    en[0] - ux * ah - px_n * ah * 0.45,
                                    en[1] - uy * ah - py_n * ah * 0.45,
                                ),
                            ],
                            fill=(*EXPLORER_TEAL, ah_al),
                        )

    cv.draw_label(
        2.25, -(ra * 2.25 + rc) / rb, f"L{D2_REP_LINE}", cx, cy, half_x,
        offset_px=(-18, -28), size_px=16, color=EXPLORER_GOLD, alpha=255,
    )

    n_orbits = int(round(_lerp(17_562.0, 4_449.0, smoothstep((u - 0.16) / 0.42))))
    im = cv.finish().convert("RGB")
    _draw_left_column(
        im,
        kicker="KLEIN SYMMETRY  ·  MIRROR FOLD",
        title="Folded Four Into One",
        y_rows_720=120,
        rows=[
            ("ALL L3 LINES", "17,562", EXPLORER_WHITE),
            ("UNIQUE ORBITS", f"{n_orbits:,}", EXPLORER_GOLD),
            ("REDUCTION", "3.95×", EXPLORER_TEAL),
        ],
        row_alphas=[
            smoothstep(u / 0.12),
            smoothstep((u - 0.14) / 0.16),
            smoothstep((u - 0.42) / 0.16),
        ],
        scrim_width_720=415.0,
        hud_alpha=smoothstep(u / 0.08),
    )
    return im.tobytes()


def _act3_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    t = fi / FPS
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    lsigs: np.ndarray = _W["lsigs"]  # type: ignore[assignment]
    csigs: np.ndarray = _W["csigs"]  # type: ignore[assignment]
    all_x: np.ndarray = _W["all_x"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    c_piv = _find_cue(act, "PIVOT_ONE_CARRIER_LINE")
    c_sort = _find_cue(act, "PIVOT_SORTED_SECTIONS")

    # Cue 6 — PIVOT_ONE_CARRIER_LINE
    if t < c_sort[0]:
        u = _cue_u(t, c_piv)
        eu = smoothstep(u)
        cx = _lerp(-1.42, -0.96, eu)
        cy = Y_ORBIT_3265
        half_x = _lerp(5.05, 4.55, eu)
        hy = half_x * h / w

        base = _render_dark_gray_l3_bg(
            lsigs, csigs, cx, cy, half_x, w, h, line_weight=0.45, circ_weight=0.36
        )
        cv = ExplorerCanvas(w, h, ss=2, transparent=True)
        l_hits: list[tuple[int, float, float]] = _W["pivot_l_hits"]  # type: ignore[assignment]
        c_hits: list[tuple[int, float, float, float, float]] = _W["pivot_c_hits"]  # type: ignore[assignment]

        curve_u = smoothstep((u - 0.14) / 0.36)
        for k, (idx, _xh, _yh) in enumerate(l_hits):
            lu = clamp01(curve_u * 2.2 - k * 0.06)
            if lu <= 0.01:
                continue
            a, b, c = float(lsigs[idx, 0]), float(lsigs[idx, 1]), float(lsigs[idx, 2])
            ep = _line_endpoints_from_abc(a, b, c, cx, cy, half_x, hy)
            if ep is not None:
                cv.draw_segment(
                    ep[0], ep[1], cx, cy, half_x, color=EXPLORER_LINE,
                    alpha=int(round(122 * lu)), width_px=1.22,
                )
        for k, (_j, ccx, ccy, ccr, _xh) in enumerate(c_hits):
            cu = clamp01(curve_u * 2.2 - k * 0.08)
            if cu <= 0.01:
                continue
            cv.draw_circle_static(
                (ccx, ccy), ccr, cx, cy, half_x, color=EXPLORER_CIRCLE,
                alpha=int(round(108 * cu)), width_px=1.22,
            )

        axis_u = smoothstep(u / 0.24)
        cv.draw_ray_line(
            (-half_x * 1.2 + cx, Y_ORBIT_3265), (half_x * 1.2 + cx, Y_ORBIT_3265), axis_u,
            cx, cy, half_x, color=EXPLORER_SELECT, alpha=88, width_px=7.2, tip_glow=False,
        )
        cv.draw_ray_line(
            (-half_x * 1.2 + cx, Y_ORBIT_3265), (half_x * 1.2 + cx, Y_ORBIT_3265), axis_u,
            cx, cy, half_x, color=EXPLORER_LINE, alpha=255, width_px=2.5,
            tip_glow=(axis_u < 0.99),
        )

        dots_u = smoothstep((u - 0.24) / 0.36)
        if dots_u > 0.01:
            vis = all_x[(all_x >= cx - half_x) & (all_x <= cx + half_x)]
            stride = max(1, len(vis) // 180)
            sample = vis[::stride]
            x_lim = _lerp(cx - half_x, cx + half_x, dots_u)
            for xv in sample:
                xvf = float(xv)
                if xvf > x_lim:
                    break
                cv.draw_point(
                    xvf, Y_ORBIT_3265, cx, cy, half_x, radius_px=2.1, ring_px=0.9,
                    fill_color=EXPLORER_WHITE, alpha=230,
                )
            for _idx, xh, yh in l_hits:
                if xh <= x_lim:
                    cv.draw_point(
                        xh, yh, cx, cy, half_x, radius_px=PT_R_720, ring_px=PT_RING_720,
                        fill_color=EXPLORER_WHITE, alpha=255,
                    )
            for _j, _ccx, _ccy, _ccr, xh in c_hits:
                if xh <= x_lim:
                    cv.draw_highlight_point(
                        xh, Y_ORBIT_3265, cx, cy, half_x, color=EXPLORER_GOLD,
                        alpha=205, outer_radius_px=6.4,
                    )
                    cv.draw_point(
                        xh, Y_ORBIT_3265, cx, cy, half_x, radius_px=PT_R_720, ring_px=PT_RING_720,
                        fill_color=EXPLORER_WHITE, alpha=255,
                    )

        im = composite_explorer_over_rgb(base, cv.finish())
        _draw_left_column(
            im,
            kicker="1D PIVOT  ·  CARRIER AXIS",
            title="Collapse 2D to One Axis",
            y_rows_720=126,
            rows=[("CROSSINGS ON LINE", "67,901", EXPLORER_WHITE)],
            row_alphas=[smoothstep((u - 0.16) / 0.18)],
            math_blocks=[("CARRIER LINE", mj["carrier_y"], 12.0, smoothstep((u - 0.08) / 0.18))],
            scrim_width_720=420.0,
            hud_alpha=smoothstep(u / 0.10),
        )
        return im.tobytes()

    # Cue 7 — PIVOT_SORTED_SECTIONS (zero arches!)
    u = _cue_u(t, c_sort)
    eu = smoothstep(u)
    cx = _lerp(0.42, 0.85, eu)
    cy = Y_ORBIT_3265
    half_x = _lerp(4.12, 3.68, eu)

    base = _render_dark_gray_l3_bg(
        lsigs, csigs, cx, cy, half_x, w, h, line_weight=0.28, circ_weight=0.24
    )
    cv = ExplorerCanvas(w, h, ss=2, transparent=True)
    cv.draw_segment(
        (-half_x * 1.15 + cx, Y_ORBIT_3265), (half_x * 1.15 + cx, Y_ORBIT_3265),
        cx, cy, half_x, color=EXPLORER_LINE, alpha=215, width_px=2.0,
    )

    # Crisp 1D sorted barcode ticks (refined alpha/height so dense clusters stay textured)
    tick_u = smoothstep(u / 0.30)
    x0_vis, x1_vis = -0.35, 3.85
    x_tick_lim = _lerp(x0_vis, x1_vis, tick_u)
    vis = all_x[(all_x >= x0_vis) & (all_x <= x_tick_lim)]
    stride = max(1, len(all_x[(all_x >= x0_vis) & (all_x <= x1_vis)]) // 320)
    for xv in vis[::stride]:
        px, py = cv.to_px(float(xv), Y_ORBIT_3265, cx, cy, half_x)
        cv.d.line(
            [(px, py - 12 * cv.scale), (px, py + 12 * cv.scale)],
            fill=(*EXPLORER_WHITE, 102),
            width=max(1, int(round(0.85 * cv.scale))),
        )

    # Subtle vertical scan marker sweeping during barcode draw-in
    if 0.01 < tick_u < 0.99:
        mx_p, my_p = cv.to_px(x_tick_lim, Y_ORBIT_3265, cx, cy, half_x)
        cv.d.line(
            [(mx_p, my_p - 26 * cv.scale), (mx_p, my_p + 26 * cv.scale)],
            fill=(*EXPLORER_GOLD, 210),
            width=max(1, int(round(1.6 * cv.scale))),
        )

    # 8 real golden triples stepping in strictly 2D Gold/Amber tracks (ZERO arches!)
    sorted_triples: list[tuple[float, float, float]] = _W["sorted_triples"]  # type: ignore[assignment]
    offsets = (0.0, 0.34, -0.34, 0.62, -0.62, 0.90, -0.90, 1.18)
    for ti, ((xi, xj, xk), dy) in enumerate(zip(sorted_triples, offsets, strict=True)):
        tu = smoothstep((u - 0.18 - ti * 0.065) / 0.18)
        if tu <= 0.01:
            continue
        yt = Y_ORBIT_3265 + dy
        is_hero = abs(dy) < 1e-6
        w_bar = 4.6 if is_hero else 2.6
        al = int(round((255 if is_hero else 210) * tu))
        if not is_hero:
            drop_al = int(round(72 * tu))
            for xv in (xi, xj, xk):
                cv.draw_segment(
                    (xv, yt), (xv, Y_ORBIT_3265), cx, cy, half_x,
                    color=(150, 168, 194), alpha=drop_al, width_px=0.9,
                )
        b1 = clamp01(tu * 2.0)
        b2 = clamp01(tu * 2.0 - 1.0)
        if b1 > 0.005:
            cv.draw_segment(
                (xi, yt), (xj, yt), cx, cy, half_x, color=EXPLORER_GOLD, alpha=al,
                width_px=w_bar, progress=b1,
            )
        if b2 > 0.005:
            cv.draw_segment(
                (xj, yt), (xk, yt), cx, cy, half_x, color=EXPLORER_AMBER, alpha=al,
                width_px=w_bar, progress=b2,
            )
        for xv in (xi, xj, xk):
            cv.draw_point(
                xv, yt, cx, cy, half_x, radius_px=PT_R_720 if is_hero else 2.1,
                ring_px=PT_RING_720 if is_hero else 1.0, fill_color=EXPLORER_WHITE, alpha=al,
            )

    cv.draw_label(
        3.62, Y_ORBIT_3265, "x →", cx, cy, half_x, offset_px=(6, -24), size_px=15,
        color=EXPLORER_LINE, alpha=230,
    )

    n_found = int(round(139_814 * smoothstep((u - 0.16) / 0.56)))
    im = composite_explorer_over_rgb(base, cv.finish())
    _draw_left_column(
        im,
        kicker="1D PIVOT  ·  SORTED CROSSINGS",
        title="Scan Along One Line",
        y_rows_720=122,
        rows=[
            ("SORTED POINTS", "67,901", EXPLORER_WHITE),
            ("GOLDEN SECTIONS", f"{n_found:,}", EXPLORER_GOLD),
            ("INTERSECT TIME", "3.3 s", EXPLORER_TEAL),
        ],
        row_alphas=[
            smoothstep(u / 0.14),
            smoothstep((u - 0.14) / 0.18),
            smoothstep((u - 0.42) / 0.18),
        ],
        scrim_width_720=415.0,
        hud_alpha=smoothstep(u / 0.08),
    )
    return im.tobytes()


def _act4_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    t = fi / FPS
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    lsigs: np.ndarray = _W["lsigs"]  # type: ignore[assignment]
    csigs: np.ndarray = _W["csigs"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    c_tr = _find_cue(act, "VERIFY_ONE_TRIPLE_PARENTS")
    c_ex = _find_cue(act, "VERIFY_EXACT_ZERO_TEST")

    # Cue 8 — VERIFY_ONE_TRIPLE_PARENTS
    if t < c_ex[0]:
        u = _cue_u(t, c_tr)
        eu = smoothstep(u)
        cx = _lerp(0.24, -0.05, eu)
        cy = _lerp(0.14, 0.22, eu)
        half_x = _log_lerp(4.95, 4.42, eu)

        base, cv = _draw_real_triple_scene(
            lsigs,
            csigs,
            w,
            h,
            cx=cx,
            cy=cy,
            half_x=half_x,
            carrier_u=smoothstep(u / 0.14),
            c27_u=smoothstep((u - 0.08) / 0.20),
            l388_u=smoothstep((u - 0.16) / 0.18),
            c15_u=smoothstep((u - 0.24) / 0.20),
            pts_u=(
                smoothstep((u - 0.26) / 0.14),
                smoothstep((u - 0.34) / 0.14),
                smoothstep((u - 0.42) / 0.14),
            ),
            bar_u=smoothstep((u - 0.44) / 0.22),
            show_coords=True,
            highlight_pulse=0.88 + 0.12 * math.sin(u * math.pi * 6.0),
        )
        im = composite_explorer_over_rgb(base, cv.finish())
        stage2_a = smoothstep((u - 0.48) / 0.18)
        ratio_img = mj["ratio"] if u >= 0.48 else mj["ratio_rough"]
        ratio_a = smoothstep((u - 0.36) / 0.16)
        _draw_left_column(
            im,
            kicker="THREE-STAGE VERIFICATION",
            title="Trace One Golden Triple",
            y_rows_720=120,
            extras=[
                ("STAGE 1", "Fast screen · pass", EXPLORER_LINE),
                ("STAGE 2", "60-digit check · pass", EXPLORER_TEAL),
            ],
            extra_alphas=[smoothstep((u - 0.24) / 0.16), stage2_a],
            math_blocks=[
                ("SPAN RATIO", ratio_img, 8.0, ratio_a),
                ("", mj["d1"], 5.0, smoothstep((u - 0.42) / 0.16)),
                ("", mj["d2"], 10.0, smoothstep((u - 0.46) / 0.16)),
            ],
            scrim_width_720=432.0,
            hud_alpha=smoothstep(u / 0.10),
        )
        return im.tobytes()

    # Cue 9 — VERIFY_EXACT_ZERO_TEST
    u = _cue_u(t, c_ex)
    eu = smoothstep(u)
    cx = _lerp(-0.05, -0.14, eu)
    cy = _lerp(0.22, 0.26, eu)
    half_x = _log_lerp(4.42, 4.20, eu)
    pulse = 0.84 + 0.16 * math.sin(u * math.pi * 7.0)

    base, cv = _draw_real_triple_scene(
        lsigs, csigs, w, h, cx=cx, cy=cy, half_x=half_x, show_coords=True, highlight_pulse=pulse
    )
    im = composite_explorer_over_rgb(base, cv.finish())
    n_cert = int(round(46_534_968 * smoothstep((u - 0.34) / 0.42)))
    _draw_left_column(
        im,
        kicker="EXACT SYMBOLIC PROOF",
        title="Zero False Positives",
        y_rows_720=98,
        math_blocks=[
            ("P1", mj["x1"], 5.0, smoothstep(u / 0.14)),
            ("P2", mj["x2"], 5.0, smoothstep((u - 0.08) / 0.14)),
            ("P3", mj["x3"], 12.0, smoothstep((u - 0.16) / 0.14)),
            ("STAGE 3 · EXACT ZERO TEST", mj["zero"], 10.0, smoothstep((u - 0.24) / 0.18)),
        ],
        extra_note_rows=[
            ("CERTIFIED SECTIONS", f"{n_cert:,}", EXPLORER_GOLD),
            ("FALSE POSITIVES", "0  (4 workers · 240.7 CPU-h)", EXPLORER_TEAL),
        ],
        note_alphas=[smoothstep((u - 0.32) / 0.18), smoothstep((u - 0.50) / 0.18)],
        compact_val_size_720=19.5,
        scrim_width_720=452.0,
        hud_alpha=smoothstep(u / 0.08),
    )
    return im.tobytes()


def _act5_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    t = fi / FPS
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    lsigs: np.ndarray = _W["lsigs"]  # type: ignore[assignment]
    csigs: np.ndarray = _W["csigs"]  # type: ignore[assignment]
    oort: dict[str, np.ndarray] = _W["oort"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    pc_cache: dict[str, np.ndarray] | None = _W["pc_cache"]  # type: ignore[assignment]

    c_arc = _find_cue(act, "ARCHIVE_LIVE_RECONSTRUCT")
    c_oort = _find_cue(act, "OORT_PULLBACK_L3_BOUND")
    c_l4 = _find_cue(act, "LEVEL4_CLIFF_FRONTIER")

    # Cue 10 — ARCHIVE_LIVE_RECONSTRUCT
    if t < c_oort[0]:
        u = _cue_u(t, c_arc)
        eu = smoothstep(u)
        cx = _lerp(-0.14, -0.22, eu)
        cy = _lerp(0.24, 0.20, eu)
        half_x = _log_lerp(4.40, 4.62, eu)

        r1 = smoothstep((u - 0.14) / 0.18)
        r2 = smoothstep((u - 0.30) / 0.18)
        r3 = smoothstep((u - 0.46) / 0.18)
        bar_u = smoothstep((u - 0.54) / 0.22)

        base, cv = _draw_real_triple_scene(
            lsigs,
            csigs,
            w,
            h,
            cx=cx,
            cy=cy,
            half_x=half_x,
            carrier_u=smoothstep(u / 0.12),
            c27_u=r1,
            l388_u=r2,
            c15_u=r3,
            pts_u=(
                smoothstep((r1 - 0.45) / 0.55),
                smoothstep((r2 - 0.45) / 0.55),
                smoothstep((r3 - 0.45) / 0.55),
            ),
            bar_u=bar_u,
            show_coords=False,
            highlight_pulse=0.86 + 0.14 * math.sin(u * math.pi * 6.0),
            recipe_leader_u=(r1, r2, r3),
            parent_alpha_mult=(
                0.35 + 0.65 * r1,
                0.35 + 0.65 * r2,
                0.35 + 0.65 * r3,
            ),
        )
        im = composite_explorer_over_rgb(base, cv.finish())

        _draw_left_column(
            im,
            kicker="COMPACT PROVENANCE",
            title="Rebuilt On Demand",
            y_rows_720=112,
            rows=[
                ("ARCHIVE SIZE", "148 MB", EXPLORER_GOLD),
                ("COMPRESSION", "13,500×", EXPLORER_TEAL),
                ("UNIQUE POINTS", "10,694,683", EXPLORER_WHITE),
            ],
            row_alphas=[
                smoothstep(u / 0.14),
                smoothstep((u - 0.08) / 0.14),
                smoothstep((u - 0.16) / 0.14),
            ],
            scrim_width_720=415.0,
            hud_alpha=smoothstep(u / 0.08),
        )

        # Compact scaled parent recipe tuples aligned strictly with leader line starts
        sc = w / 1280.0
        ov = Image.new("RGBA", (min(w, int(round(415 * sc))), h), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        od.line(
            [
                (int(round(48 * sc)), int(round(304 * sc))),
                (int(round(332 * sc)), int(round(304 * sc))),
            ],
            fill=(62, 78, 108, 210),
            width=max(1, int(round(sc))),
        )
        od.text(
            (int(round(48 * sc)), int(round(311 * sc))),
            "PARENT RECIPE  (c1, c2, branch)",
            fill=(*SLATE_RGB, 240),
            font=_load_font(max(10, int(round(12 * sc))), bold=True),
        )
        f_tup = _load_font(max(13, int(round(19.5 * sc))), bold=True)
        f_sub = _load_font(max(10, int(round(11.5 * sc))), bold=False)
        recipes = (
            (334, "P1  ←  (L12288, C27, −)", "Circle left branch", EXPLORER_CIRCLE, r1),
            (402, "P2  ←  (L12288, L388, 0)", "Unique line crossing", EXPLORER_LINE, r2),
            (470, "P3  ←  (L12288, C15, +)", "Circle right branch", EXPLORER_CIRCLE, r3),
        )
        for ry720, tup, sub, col, ra in recipes:
            a_e = clamp01(0.28 + 0.72 * ra)
            od.text(
                (int(round(48 * sc)), int(round(ry720 * sc))),
                tup,
                fill=(*col, int(round(255 * a_e))),
                font=f_tup,
            )
            od.text(
                (int(round(48 * sc)), int(round((ry720 + 25) * sc))),
                sub,
                fill=(*DIM_WHITE, int(round(235 * a_e))),
                font=f_sub,
            )
        _paste_rgba(im, ov, 0, 0)
        return im.tobytes()

    # Cue 11 — OORT_PULLBACK_L3_BOUND
    if t < c_l4[0]:
        u = _cue_u(t, c_oort)
        eu = smoothstep(u)
        hx = _log_lerp(18.0, 95_000.0, eu)
        if pc_cache is not None:
            im = render_deep_space_and_log_universe_frame(
                fc, pc_cache, hx_lin=hx, u_log_morph=0.0, w=w, h=h, show_frontier=True
            )
        else:
            cx_w = -0.29 * hx
            im = _render_oort_offset(
                fc, oort, cx_w=cx_w, hx=hx, w=w, h=h,
                show_stars=True, show_rings=True, show_frontier=True,
            )
        _draw_left_column(
            im,
            kicker="OUTER CLOUD  ·  BEYOND ARCS",
            title="Leaving the Circle Bound",
            y_rows_720=124,
            rows=[
                ("CIRCLE BOUND", "13.5", EXPLORER_CIRCLE),
                ("OUTER CROSSINGS", "1,180,450", EXPLORER_WHITE),
            ],
            row_alphas=[smoothstep(u / 0.14), smoothstep((u - 0.18) / 0.18)],
            extras=[("OUTER CLOUD", "> 100 units", EXPLORER_LINE)],
            extra_alphas=[smoothstep((u - 0.32) / 0.18)],
            scrim_width_720=425.0,
            hud_alpha=smoothstep(u / 0.10),
        )
        return im.tobytes()

    # Cue 12 — LEVEL4_CLIFF_FRONTIER (Angle-Preserving Log 30.36M Sky-Map + LL Decay Ladder)
    u = _cue_u(t, c_l4)
    pulse = 0.85 + 0.15 * math.sin(u * math.pi * 6.0)
    if pc_cache is not None:
        hx_lin = _log_lerp(95_000.0, 58_000_000.0, smoothstep(min(1.0, u / 0.36)))
        u_morph = smoothstep((u - 0.24) / 0.44)
        im = render_deep_space_and_log_universe_frame(
            fc, pc_cache, hx_lin=hx_lin, u_log_morph=u_morph, w=w, h=h, show_frontier=True
        )
        title_txt = "30.36M Log Sky-Map" if u_morph > 0.65 else "The Edge of Level Four"
    else:
        hx = _log_lerp(95_000.0, 62_000_000.0, smoothstep(min(1.0, u / 0.50)))
        cx_w = -0.26 * hx
        im = _render_oort_offset(
            fc, oort, cx_w=cx_w, hx=hx, w=w, h=h,
            show_stars=True, show_rings=True, show_frontier=True, frontier_pulse=pulse,
        )
        title_txt = "The Edge of Level Four"

    next_y_px = _draw_left_column(
        im,
        kicker="NEXT FRONTIER  ·  SCALE JUMP",
        title=title_txt,
        y_rows_720=98,
        rows=[
            ("L3 OUTER REACH", "30,358,813.68", EXPLORER_LINE),
        ],
        row_alphas=[smoothstep(u / 0.14)],
        math_blocks=[
            ("L4 CROSSINGS", mj["l4_cross"], 8.0, smoothstep((u - 0.12) / 0.18)),
        ],
        extra_note_rows=[
            ("L4 CIRCLES", "> 91 million", EXPLORER_GOLD),
        ],
        note_alphas=[smoothstep((u - 0.24) / 0.18)],
        row_step_720=54.0,
        compact_step_720=42.0,
        scrim_width_720=425.0,
        hud_alpha=smoothstep(u / 0.08),
    )
    # Verified ~10x-per-decade exterior LL decay ladder dynamically anchored below column
    _draw_decay_ladder(
        im,
        y_top_720=(next_y_px / (w / 1280.0)) + 10.0,
        progress=smoothstep((u - 0.18) / 0.44),
        alpha=smoothstep(u / 0.12),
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
    return label, _ACT_FUNCS[ai - 1]((fi, nf, act))


# ---------------------------------------------------------------------------
# Promotion Helper (1280x720 < 2 MiB Thumbnail + youtube.json)
# ---------------------------------------------------------------------------


def _build_ep09_thumbnail(
    fc: FabricContext,
    oort: dict[str, np.ndarray],
    pc_cache: dict[str, np.ndarray] | None,
) -> Image.Image:
    tw, th = 1280, 720
    if pc_cache is not None:
        base_rgb = render_deep_space_and_log_universe_frame(
            fc, pc_cache, hx_lin=58_000_000.0, u_log_morph=1.0, w=2560, h=1440, show_frontier=True
        ).resize((tw, th), Image.Resampling.LANCZOS)
    else:
        base_rgb = _render_oort_offset(
            fc, oort, cx_w=-14_000_000.0, hx=56_000_000.0, w=tw, h=th,
            show_stars=True, show_rings=True, show_frontier=True,
        )
    base = base_rgb.convert("RGBA")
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
        "GEOMETOR LEVELS  ·  EPISODE 9",
        fill=(*EXPLORER_LINE, 250),
        font=_load_font(22, bold=True),
    )
    td.text(
        (60, 72),
        "THE ENGINE",
        fill=(*EXPLORER_WHITE, 255),
        font=_load_font(66, bold=True),
    )
    td.text(
        (60, 148),
        "2.37B Slots  ·  46.53M Certified  ·  0 False Positives",
        fill=(*EXPLORER_GOLD, 250),
        font=_load_font(24, bold=True),
    )
    return Image.alpha_composite(Image.alpha_composite(base, scrim), tx_ov).convert("RGB")


def _promote_ep09(
    tl: dict[str, object],
    fc: FabricContext,
    oort: dict[str, np.ndarray],
    pc_cache: dict[str, np.ndarray] | None,
) -> None:
    acts_by_id = {str(a["id"]): a for a in tl["acts"]}  # type: ignore[union-attr]
    chapters = [
        "0:00 Zero-Text Carrier Sweep & Level-2 Orientation",
        f"{_fmt_mmss(float(acts_by_id['act2_symmetry_folding']['start_sec']))}"
        " Klein Symmetry Folding (17,562 → 4,449 Orbits)",
        f"{_fmt_mmss(float(acts_by_id['act3_carrier_line_pivot']['start_sec']))}"
        " The 1D Carrier-Line Pivot (67,901 Crossings)",
        f"{_fmt_mmss(float(acts_by_id['act4_fast_to_exact']['start_sec']))}"
        " Three-Stage Exact Verification (46.53M Certified, 0 False)",
        f"{_fmt_mmss(float(acts_by_id['act5_archive_and_cliff']['start_sec']))}"
        " 148 MB Provenance, 30.36M Log Sky-Map & Level-4 Cliff",
    ]
    thumb = _build_ep09_thumbnail(fc, oort, pc_cache)
    promote_series_package(
        _EP_DIR,
        SLUG,
        ep_num=9,
        title="GEOMETOR Levels — Ep 9: The Engine",
        description_intro=(
            "How we searched 2,373,925,539 intersection slots and certified 46,534,968 "
            "exact golden sections with zero false positives in 240.7 processor hours — "
            "folding 17,562 lines down to 4,449 symmetry orbits, pivoting onto one 1D "
            "carrier line, compressing 10,694,683 golden points into a 148 MB parent "
            "recipe archive (13,500× smaller than 2 TB), and mapping the 30.36M-unit "
            "outer cloud facing Level 4's ~10¹⁸ crossings and >91M-unit circles."
        ),
        chapters=chapters,
        tags=[
            "GEOMETOR",
            "golden ratio",
            "golden section",
            "Euclidean geometry",
            "Level 3",
            "exact arithmetic",
            "symbolic geometry",
            "computational geometry",
        ],
        thumb_img=thumb,
        tl=tl,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Render unified frame-by-frame Episode 9 synced to ``timeline.json``."""
    ap = argparse.ArgumentParser(description="Episode 9: The Engine renderer")
    ap.add_argument("--res", choices=("720p", "1440p"), default="720p")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="Worker count (0 = sched_getaffinity)")
    ap.add_argument(
        "--only-acts",
        type=str,
        default="",
        help="Optional comma-separated 1-based act numbers (e.g. '1,5')",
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
            oort_npz = np.load(OORT_CACHE_PATH)
            oort = {k: np.asarray(oort_npz[k]) for k in oort_npz.files}
            pc_cache = _load_pc_cache_if_present(w, h)
            _promote_ep09(tl, fc, oort, pc_cache)
        mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"MUX DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_mx:.1f}s")
        return

    smoke_mode = bool(args.smoke_test.strip())
    target_acts = (
        list(range(1, len(_ACT_PLAN_IDS) + 1))
        if (smoke_mode or selected_acts is None)
        else sorted(selected_acts)
    )
    need_pc = (1 in target_acts) or (5 in target_acts) or (args.promote and args.res == "1440p")

    t_pre = time.perf_counter()
    # Load or generate point-cloud cache in an isolated subprocess BEFORE mp.Pool fork
    pc_cache: dict[str, np.ndarray] | None = None
    if need_pc:
        pc_cache = _load_pc_cache_if_present(w, h)
        if pc_cache is None and not smoke_mode:
            print(
                f"Building cache_point_cloud_{w}x{h}.npz in isolated subprocess ({nw} threads)..."
            )
            pc_cache = _build_pc_cache_subprocess(w, h, nw)
        elif pc_cache is None and smoke_mode:
            print(
                f"NOTE: cache_point_cloud_{w}x{h}.npz not found; "
                "smoke-test using clean fallback renderers (no 1.747B sweep)."
            )

    fc = get_fabric_context()
    l2 = _load_l2_geometry()
    mj_cache = _precache_mathjax(w / 1280.0)
    sigs = np.load(SIGS_PATH)
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)
    all_x = _compute_orbit_3265_crossings(lsigs, csigs)

    o3265_npz = np.load(SECTIONS_DIR / "orbit_3265.npz")
    sorted_triples = _select_sorted_triples(o3265_npz["triples"], o3265_npz["pt_x"])

    hook_l_hits, hook_c_hits = _select_orbit_3265_crossing_curves(lsigs, csigs, -3.7, 3.7, 22, 14)
    pivot_l_hits, pivot_c_hits = _select_orbit_3265_crossing_curves(lsigs, csigs, -2.5, 3.4, 18, 12)

    vis = all_x[(all_x >= -4.6) & (all_x <= 4.6)]
    rng = np.random.default_rng(3265)
    pick_pool = vis if len(vis) <= 220 else np.sort(rng.choice(vis, size=220, replace=False))
    extra_x = np.array([xh for _i, xh, _y in hook_l_hits] + [TRIPLE_X1, TRIPLE_X2, TRIPLE_X3])
    hook_spark_xs = np.sort(np.concatenate([pick_pool, extra_x]))

    oort_npz = np.load(OORT_CACHE_PATH)
    oort = {k: np.asarray(oort_npz[k]) for k in oort_npz.files}

    pc_pts_hx18_u8: np.ndarray | None = None
    if pc_cache is not None and (1 in target_acts):
        pts_f32 = render_c99_elemental_hx18(fc, pc_cache, "points_only", w, h)
        pc_pts_hx18_u8 = np.clip(pts_f32, 0.0, 255.0).astype(np.uint8)

    print(
        f"Pre-cached EP09 assets for {w}x{h} "
        f"(pc_cache={'yes' if pc_cache is not None else 'fallback'}, crossings={len(all_x):,}) "
        f"in {time.perf_counter() - t_pre:.1f}s"
    )

    initargs = (
        w,
        h,
        mj_cache,
        l2,
        lsigs,
        csigs,
        all_x,
        hook_l_hits,
        hook_c_hits,
        pivot_l_hits,
        pivot_c_hits,
        hook_spark_xs,
        sorted_triples,
        oort,
        pc_cache,
        pc_pts_hx18_u8,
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
                t_rep = c0 + 0.62 * max(0.05, c1 - c0)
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
    print(f"Rendering EP09 {w}x{h} with {nw} workers -> {target_label}")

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
        _promote_ep09(tl, fc, oort, pc_cache)

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
