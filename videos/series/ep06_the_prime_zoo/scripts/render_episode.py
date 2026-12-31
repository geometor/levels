"""Unified frame-by-frame Episode 6 renderer (720p look-dev & 1440p canonical master).

Strictly 2D — reads exact locked cue timings from ``timeline.json`` produced by
``studio speak`` + ``common/run_audio.py``. Zero static PNG zooming, zero Gaussian
point blur, canonical Explorer grammar (green seeds, dark-moated white points,
cyan rays, magenta CCW circles, Layer-2 gold collars, upright sans-serif IDs,
MathJax algebra).

Special visual features:
  - Elemental Toggle Proof of the Compass-Only New-Prime Theorem: filtered to the
    11 primes newly awakened at Level 3 (``{17,19,23,29,31,37,41,43,47,67,73}``),
    toggles live between **Just Lines = 0 (pitch black)** and **Just Circles = 300
    exact glowing circles** (45 exact ``sqrt(17)`` in gold).
  - Native C99 ``accum_box_intersections_ss(..., ss=1)`` + ``tone_map_white_points``
    **Just Points** comparison inside Act 2 (``102.5M`` ``sqrt(11)`` vs. ``57.7M``
    ``sqrt(5)`` exact ``LL+LC+CC`` crossing hits at QHD).

Every custom HUD offset, font size, scrim width, line width, point radius, and
MathJax ``ex_px`` scales cleanly by ``s = w / 1280.0`` (``2.0`` at ``2560x1440``),
keeping the bottom 18% (``y <= int(1180 * w / 2560)``) completely free of text.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import re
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
    draw_left_element_panel,
    draw_left_tally,
    draw_tv_overlay,
    smoothstep,
)
from fabric_render import (  # noqa: E402
    FabricContext,
    accum_box_intersections_ss,
    clip_line_to_rect,
    draw_exact_circle_arcs_ss,
    get_fabric_context,
    render_strata_frame,
    tone_map_white_points,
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
from geometor.levels.field_render import _load_font  # noqa: E402

FPS = 30
SLUG = "ep06_the_prime_zoo"
TL_PATH = _EP_DIR / "timeline.json"
WAV_PATH = _EP_DIR / f"{SLUG}.wav"
M4A_PATH = _EP_DIR / f"{SLUG}.m4a"
SEG_DIR = _EP_DIR / "segments"

PRIME_ZOO_JSON = _REPO_ROOT / "runs" / "runpod_l3_waves" / "l3_prime_zoo_17gon_summary.json"
AXIS_JSON = _REPO_ROOT / "docsrc" / "_static" / "l3_fabric" / "l3_axis_deep_summary.json"
STRUCT_JSON = _REPO_ROOT / "runs" / "l3_structures.json"

_RAD_PAT = re.compile(r"Pow\(Integer\((\d+)\),\s*Rational\(1,\s*2\)\)")

_ACT_PLAN_IDS = (
    "act1_hook_and_orientation",
    "act2_backbone_and_strata",
    "act3_compass_only_and_collisions",
    "act4_gauss_17gon",
    "act5_metallic_spectrum_and_nearmisses",
)

_ORDERED_NEW_PRIMES = (19, 17, 31, 23, 37, 47, 43, 73, 29, 41, 67)
_P11_P5_BOX = (-0.55, 0.0, 2.85)


# ---------------------------------------------------------------------------
# Timing, Easing & Scaling Helpers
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


def _fmt_hits_short(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return f"{n:,}"


def _prime_factors(n: int) -> set[int]:
    out: set[int] = set()
    d = 2
    while d * d <= n:
        while n % d == 0:
            out.add(d)
            n //= d
        d += 1
    if n > 1:
        out.add(n)
    return out


def _expr_prime_set(expr_str: str) -> frozenset[int]:
    ps: set[int] = set()
    for match in _RAD_PAT.findall(expr_str):
        ps |= _prime_factors(int(match))
    return frozenset(ps)


# ---------------------------------------------------------------------------
# Resolution-Scaled HUD & Compositing Helpers
# ---------------------------------------------------------------------------


def _draw_left_scrim_rect(
    im: Image.Image,
    x_right_720: float,
    y_top_720: float,
    y_bot_720: float,
    *,
    peak_alpha: float = 224.0,
    fade_alpha: float = 1.0,
) -> None:
    """Smooth left-column obsidian scrim strictly above the bottom 18% safe zone."""
    a = clamp01(fade_alpha)
    if a <= 0.01:
        return
    w, h = im.size
    s = w / 1280.0
    y0 = max(0, int(round(y_top_720 * s)))
    y1 = min(_safe_bot_y(w), int(round(y_bot_720 * s)))
    sw = min(w, max(8, int(round(x_right_720 * s))))
    sh = y1 - y0
    if sh <= 2:
        return
    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.36, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy_top = np.clip(ys / 0.09, 0.0, 1.0)
    fy_top = fy_top * fy_top * (3.0 - 2.0 * fy_top)
    fy_bot = np.clip((1.0 - ys) / 0.14, 0.0, 1.0)
    fy_bot = fy_bot * fy_bot * (3.0 - 2.0 * fy_bot)
    fy = np.minimum(fy_top, fy_bot)

    arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    arr[..., 0] = BG_RGB[0]
    arr[..., 1] = BG_RGB[1]
    arr[..., 2] = BG_RGB[2]
    arr[..., 3] = (peak_alpha * a * (fy[:, None] * fx[None, :])).astype(np.uint8)
    patch = im.crop((0, y0, sw, y1)).convert("RGBA")
    im.paste(
        Image.alpha_composite(patch, Image.fromarray(arr, mode="RGBA")).convert("RGB"),
        (0, y0),
    )


def _paste_rgba(im: Image.Image, ov: Image.Image, x: int, y: int, alpha: float = 1.0) -> None:
    a = clamp01(alpha)
    if a <= 0.01:
        return
    w, h = im.size
    if a < 0.995:
        ov = ov.copy()
        r, g, b, al = ov.split()
        al = al.point(lambda p: int(p * a))
        ov = Image.merge("RGBA", (r, g, b, al))
    ow, oh = ov.size
    cx0, cy0 = max(0, x), max(0, y)
    cx1, cy1 = min(w, x + ow), min(h, y + oh)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub = ov.crop((cx0 - x, cy0 - y, cx1 - x, cy1 - y))
    base = im.crop((cx0, cy0, cx1, cy1)).convert("RGBA")
    im.paste(Image.alpha_composite(base, sub).convert("RGB"), (cx0, cy0))


def _draw_left_math_list(
    im: Image.Image,
    items: list[tuple[Image.Image, tuple[int, int, int], str]],
    *,
    y_top_720: float,
    row_step_720: float = 58.0,
    scrim_w_720: float = 415.0,
    alpha: float = 1.0,
    row_alphas: list[float] | None = None,
) -> None:
    """Flush-left MathJax expression list paired with upright curve-count labels."""
    a = clamp01(alpha)
    if a <= 0.01 or not items:
        return
    w, _ = im.size
    s = w / 1280.0
    y_bot_720 = y_top_720 + len(items) * row_step_720 + 22.0
    _draw_left_scrim_rect(
        im, scrim_w_720, y_top_720 - 14.0, y_bot_720, peak_alpha=236.0, fade_alpha=a
    )
    f_note = _load_font(max(12, int(round(15 * s))), bold=True)
    x_left = int(round(48 * s))
    step = int(round(row_step_720 * s))
    max_mw = max((mj.width for mj, _, _ in items), default=0)
    note_x = x_left + max_mw + int(round(18 * s))
    safe_y = _safe_bot_y(w) - int(round(4 * s))

    ov = Image.new("RGBA", (w, min(im.size[1], safe_y + int(round(6 * s)))), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    y = int(round(y_top_720 * s))
    for i, (mj, col, note) in enumerate(items):
        ra = a * (clamp01(row_alphas[i]) if row_alphas is not None else 1.0)
        if ra <= 0.01 or y + mj.height > safe_y:
            y += step
            continue
        _paste_rgba(im, mj, x_left, y + (step - mj.height) // 2, alpha=ra)
        if note:
            ny = y + (step - int(round(18 * s))) // 2
            od.text((note_x, ny), note, fill=(*col, int(240 * ra)), font=f_note)
        y += step
    _paste_rgba(im, ov, 0, 0)


def _draw_toggle_chips(
    im: Image.Image,
    *,
    lines_active: bool,
    circles_active: bool,
    y_720: float = 136.0,
    alpha: float = 1.0,
) -> None:
    """Frameless high-contrast elemental toggle indicator: JUST LINES (0) | JUST CIRCLES (300)."""
    a = clamp01(alpha)
    if a <= 0.01:
        return
    w, h = im.size
    s = w / 1280.0
    x0 = int(round(48 * s))
    y0 = int(round(y_720 * s))
    cw = int(round(162 * s))
    ch = int(round(50 * s))
    gap = int(round(12 * s))
    rad = int(round(8 * s))
    bw = max(1, int(round(2.2 * s)))
    f_lbl = _load_font(max(11, int(round(13 * s))), bold=True)
    f_val = _load_font(max(14, int(round(21 * s))), bold=True)

    ov = Image.new("RGBA", (w, min(h, y0 + ch + int(round(14 * s)))), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    specs = [
        (x0, "JUST LINES", "0", EXPLORER_CORAL, lines_active),
        (x0 + cw + gap, "JUST CIRCLES", "300", EXPLORER_CIRCLE, circles_active),
    ]
    for px, lbl, val, col, is_on in specs:
        fill_a = int((232 if is_on else 135) * a)
        out_a = int((255 if is_on else 85) * a)
        txt_a = int((255 if is_on else 132) * a)
        fill_rgb = (20, 12, 18) if (is_on and col == EXPLORER_CORAL) else (8, 12, 20)
        od.rounded_rectangle(
            [px, y0, px + cw, y0 + ch],
            radius=rad,
            fill=(*fill_rgb, fill_a),
            outline=(*col, out_a),
            width=bw if is_on else max(1, int(round(s))),
        )
        od.text(
            (px + int(round(12 * s)), y0 + int(round(16 * s))),
            lbl,
            fill=(214, 224, 238, txt_a),
            font=f_lbl,
        )
        vw = od.textlength(val, font=f_val)
        od.text(
            (px + cw - vw - int(round(12 * s)), y0 + int(round(12 * s))),
            val,
            fill=(*col, txt_a),
            font=f_val,
        )

    _paste_rgba(im, ov, 0, 0)


def _draw_handoff_badge(im: Image.Image, kicker: str, text: str, alpha: float) -> None:
    """Restrained end-card handoff caption above the bottom 18% safe zone."""
    a = clamp01(alpha)
    if a <= 0.02:
        return
    w, _ = im.size
    s = w / 1280.0
    f_k = _load_font(max(10, int(round(13 * s))), bold=True)
    f_t = _load_font(max(14, int(round(22 * s))), bold=True)
    probe = ImageDraw.Draw(im)
    tw = max(probe.textlength(kicker, font=f_k), probe.textlength(text, font=f_t))
    pad_x = int(round(28 * s))
    pad_y = int(round(14 * s))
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
    od.text((pad_x, pad_y), kicker, fill=(*EXPLORER_LINE, int(240 * a)), font=f_k)
    od.text(
        (pad_x, pad_y + int(round(19 * s))), text, fill=(*EXPLORER_WHITE, int(255 * a)), font=f_t
    )
    _paste_rgba(im, ov, x0, y0)


# ---------------------------------------------------------------------------
# Data Extraction & Pre-Caching (Once in Main Process Before Fork)
# ---------------------------------------------------------------------------


def _extract_l1_l2_data() -> dict[str, dict[str, object]]:
    """Load real exact Level 1 and Level 2 models dynamically."""
    m1 = build_level(1)
    m2 = build_level(2)

    def _pack(m: object) -> dict[str, object]:
        pts_xy: dict[str, tuple[float, float]] = {}
        for p in m.points:  # type: ignore[attr-defined]
            pts_xy[m[p].ID] = (float(p.x.evalf()), float(p.y.evalf()))  # type: ignore[index]
        lines = [
            (
                (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
                (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
                m[ln].ID,
            )  # type: ignore[index]
            for ln in m.lines  # type: ignore[attr-defined]
        ]
        circles = [
            (
                (float(c.center.x.evalf()), float(c.center.y.evalf())),
                float(c.radius.evalf()),
                m[c].ID,
            )  # type: ignore[index]
            for c in m.circles  # type: ignore[attr-defined]
        ]
        return {"pts_xy": pts_xy, "lines": lines, "circles": circles}

    return {"l1": _pack(m1), "l2": _pack(m2)}


def _load_extra_masks(prime_zoo: dict[str, object]) -> dict[str, np.ndarray]:
    """Build exact L3 boolean masks for primes 2, 13, and the 45 exact sqrt(17) circles."""
    st = json.loads(STRUCT_JSON.read_text(encoding="utf-8"))
    l_ps = [_expr_prime_set(s) for s in st["lines"]]
    c_ps = [_expr_prime_set(s) for s in st["circles"]]

    g17_ids = list(prime_zoo["gauss_17gon"]["circle_ids_sqrt17"])  # type: ignore[index]
    g17_mask = np.zeros(len(c_ps), dtype=bool)
    g17_mask[g17_ids] = True

    return {
        "p13_l": np.asarray([13 in ps for ps in l_ps], dtype=bool),
        "p13_c": np.asarray([13 in ps for ps in c_ps], dtype=bool),
        "p2_l": np.asarray([2 in ps for ps in l_ps], dtype=bool),
        "p2_c": np.asarray([2 in ps for ps in c_ps], dtype=bool),
        "sqrt17_c": g17_mask,
    }


def _precache_mathjax(scale: float) -> dict[str, Image.Image | list[Image.Image]]:
    """Pre-render all MathJax RGBA assets at target resolution scale ``w / 1280.0``."""
    halo = max(1, int(round(2 * scale)))

    def _rj(
        tex: str,
        ex_720: float,
        color: tuple[int, int, int] = EXPLORER_WHITE,
        halo_720: float | None = None,
    ) -> Image.Image:
        hp = halo if halo_720 is None else max(0, int(round(halo_720 * scale)))
        return render_mathjax_rgba(tex, ex_px=ex_720 * scale, color=color, halo_px=hp)

    return {
        "l0_l1_primes": _rj(
            r"\mathrm{L0}\!:\;\varnothing \;\longrightarrow\; \mathrm{L1}\!:\;\{\sqrt{3}\}",
            13.5,
            EXPLORER_GOLD,
        ),
        "vesica_e": _rj(r"\left(0,\;-\frac{\sqrt{3}}{2}\right)", 13.5, EXPLORER_WHITE),
        "l2_set": _rj(r"\{2,\,3,\,5,\,7,\,11,\,13\}", 13.5, EXPLORER_GOLD),
        "q3_only": _rj(r"\mathbb{Q}(\sqrt{3})\;\text{only}", 13.0, EXPLORER_LINE),
        "p11_vs_p5": _rj(r"\sqrt{11}\;\text{vs.}\;\sqrt{5}", 13.5, EXPLORER_WHITE),
        "p11_label": _rj(r"\sqrt{11}", 14.0, EXPLORER_TEAL),
        "p5_label": _rj(r"\sqrt{5}", 14.0, EXPLORER_GOLD),
        "pc_x": _rj(r"x = \sqrt{6} - \frac{3}{2} \approx 0.9495", 13.0, EXPLORER_GOLD),
        "y_trip": [
            _rj(r"\sqrt{3} - \frac{\sqrt{7}}{2}", 10.6, EXPLORER_GOLD),
            _rj(r"3 - \frac{3\sqrt{3}}{2}", 10.6, EXPLORER_TEAL),
            _rj(r"\frac{\sqrt{11} - \sqrt{3}}{4}", 10.6, EXPLORER_CIRCLE),
        ],
        "orion_0957": [
            _rj(r"\sqrt{6} - \frac{3}{2}", 11.2, EXPLORER_GOLD),
            _rj(r"\frac{\sqrt{33}}{6}", 11.2, EXPLORER_CIRCLE),
            _rj(r"2\sqrt{3} - \frac{5}{2}", 11.2, EXPLORER_TEAL),
        ],
        "orion_1957": [
            _rj(r"\sqrt{6} - \frac{1}{2}", 11.2, EXPLORER_GOLD),
            _rj(r"\frac{\sqrt{33}}{6} + 1", 11.2, EXPLORER_CIRCLE),
            _rj(r"2\sqrt{3} - \frac{3}{2}", 11.2, EXPLORER_TEAL),
        ],
        "sqrt17_tag": _rj(r"\sqrt{17}\;\text{circles}", 13.0, EXPLORER_GOLD),
        "c5259_math": [
            _rj(r"h = \frac{9}{2},\;\;k = 0", 13.5, EXPLORER_WHITE),
            _rj(r"r = \sqrt{34} = \sqrt{2}\cdot\sqrt{17}", 13.5, EXPLORER_GOLD),
            _rj(r"\frac{1+\sqrt{17}}{2}\!:\;52\,/\,54\text{ exact}", 12.5, EXPLORER_TEAL),
            _rj(r"\cos\frac{2\pi}{17}\!:\;0\text{ hits}", 12.5, EXPLORER_CORAL),
        ],
        "metal_ratios": [
            _rj(r"2 : 1", 12.5, EXPLORER_WHITE, 1.0),
            _rj(r"\sqrt{3}", 12.5, EXPLORER_LINE, 1.0),
            _rj(r"2 + \sqrt{3}", 12.5, EXPLORER_LINE, 1.0),
            _rj(r"\varphi", 12.5, EXPLORER_GOLD, 1.0),
            _rj(r"\frac{3+\sqrt{13}}{2}", 12.5, EXPLORER_GOLD, 1.0),
            _rj(r"1 + \sqrt{2}", 12.5, EXPLORER_TEAL, 1.0),
            _rj(r"\rho,\;\psi,\;\pi/2", 12.5, EXPLORER_CORAL, 1.0),
        ],
        "hep_math": [
            _rj(r"\theta = 51.426895^\circ", 13.0, EXPLORER_WHITE),
            _rj(r"\left|\theta - \frac{360^\circ}{7}\right| = 6.04''", 12.5, EXPLORER_TEAL),
        ],
        "pi_math": [
            _rj(r"r = 3.141743", 13.0, EXPLORER_WHITE),
            _rj(r"\Delta\pi = 0.0048\%", 12.5, EXPLORER_GOLD),
            _rj(r"\Delta\sqrt{\pi} = 0.052\%", 12.0, EXPLORER_CORAL),
        ],
    }


def _build_point_cloud_pair(fc: FabricContext, w: int, h: int) -> dict[str, object]:
    """Compute exact C99 sqrt(11) and sqrt(5) intersection clouds once in main()."""
    cx, cy, hx = _P11_P5_BOX
    buf_11, hits_11 = accum_box_intersections_ss(
        fc,
        cx,
        cy,
        hx,
        w,
        h,
        ss=1,
        line_mask=fc.masks["p11_l"],
        circle_mask=fc.masks["p11_c"],
    )
    buf_5, hits_5 = accum_box_intersections_ss(
        fc,
        cx,
        cy,
        hx,
        w,
        h,
        ss=1,
        line_mask=fc.masks["p5_l"],
        circle_mask=fc.masks["p5_c"],
    )
    # Shared obsidian floor & ceiling so sqrt(11) vs sqrt(5) density ratio is visually exact!
    nz11 = buf_11[buf_11 > 0]
    lo_floor = float(np.percentile(nz11, 22.0)) if nz11.size > 0 else 0.0
    adj_11 = np.maximum(0.0, buf_11 - lo_floor)
    adj_5 = np.maximum(0.0, buf_5 - lo_floor)
    nz_adj = adj_11[adj_11 > 0]
    shared_hi = max(10.0, float(np.percentile(nz_adj, 99.85))) if nz_adj.size > 0 else 100.0
    rgb_11 = tone_map_white_points(adj_11, scale_hi=shared_hi, gamma=1.55, min_alpha=0.02).astype(
        np.uint8
    )
    rgb_5 = tone_map_white_points(adj_5, scale_hi=shared_hi, gamma=1.55, min_alpha=0.02).astype(
        np.uint8
    )
    return {
        "rgb_11": rgb_11,
        "rgb_5": rgb_5,
        "hits_11": int(hits_11),
        "hits_5": int(hits_5),
    }


def _build_microscope_cache(
    fc: FabricContext,
    cx: float,
    cy: float,
    hx_out: float,
    hx_can: float,
    w: int,
    h: int,
    hub_coords: list[tuple[float, float]],
) -> dict[str, object]:
    """Pre-solve exact outer-union curves, crossings, incidences, and hub circle lists."""
    l_idx, c_idx, (xmin, xmax, ymin, ymax) = fc.active_in_box(cx, cy, hx_out, w, h)
    sol = fc.solve_box_intersections(
        l_idx, c_idx, xmin, xmax, ymin, ymax, w, compute_incidences=False
    )
    pts: np.ndarray = np.asarray(sol["pts"], dtype=np.float64)
    is_g: np.ndarray = np.asarray(sol["is_golden"], dtype=bool)

    # Chunked exact incidence degrees (works cleanly even above 35k outer points)
    deg = np.zeros(len(pts), dtype=np.int16)
    inc_tol = min(1e-6, max(1e-9, ((xmax - xmin) / max(1, w)) * 0.25))
    al, bl, cl = fc.la[l_idx], fc.lb[l_idx], fc.lc[l_idx]
    xc, yc, rc = fc.ccx[c_idx], fc.ccy[c_idx], fc.ccr[c_idx]
    if len(pts) > 0:
        chunk = 1600
        for st in range(0, len(pts), chunk):
            sl = pts[st : st + chunk]
            cnt = np.zeros(len(sl), dtype=np.int16)
            if len(l_idx) > 0:
                dl = np.abs(sl[:, 0:1] * al[None, :] + sl[:, 1:2] * bl[None, :] + cl[None, :])
                cnt += np.sum(dl < inc_tol, axis=1, dtype=np.int16)
            if len(c_idx) > 0:
                dc = np.abs(
                    np.hypot(sl[:, 0:1] - xc[None, :], sl[:, 1:2] - yc[None, :]) - rc[None, :]
                )
                cnt += np.sum(dc < inc_tol, axis=1, dtype=np.int16)
            deg[st : st + chunk] = cnt

    hy_can = hx_can * h / w
    in_can = (
        (pts[:, 0] >= cx - hx_can)
        & (pts[:, 0] <= cx + hx_can)
        & (pts[:, 1] >= cy - hy_can)
        & (pts[:, 1] <= cy + hy_can)
    )
    hub_circles: list[np.ndarray] = []
    for hx_pt, hy_pt in hub_coords:
        d_h = np.abs(np.hypot(hx_pt - fc.ccx[c_idx], hy_pt - fc.ccy[c_idx]) - fc.ccr[c_idx])
        hub_circles.append(c_idx[d_h < 1e-6])

    return {
        "l_idx": l_idx,
        "c_idx": c_idx,
        "pts": pts.astype(np.float64),
        "is_g": is_g,
        "deg_ge3": deg >= 3,
        "n_can_pts": int(in_can.sum()),
        "n_can_gold": int((in_can & is_g).sum()),
        "hub_circles": hub_circles,
    }


# ---------------------------------------------------------------------------
# Crisp Zero-Blur Explorer Vector & Point Helpers
# ---------------------------------------------------------------------------


def _draw_l2_lines_circles(
    cv: ExplorerCanvas,
    packed: dict[str, object],
    cx: float,
    cy: float,
    hx: float,
    *,
    line_alpha: int = 165,
    circ_alpha: int = 155,
    line_w: float = 1.45,
    circ_w: float = 1.45,
    line_progress: float = 1.0,
    circ_progress: float = 1.0,
) -> None:
    if line_alpha > 2 and line_progress > 0.004:
        for p1, p2, _ in packed["lines"]:  # type: ignore[index]
            cv.draw_ray_line(
                p1,
                p2,
                line_progress,
                cx,
                cy,
                hx,
                color=EXPLORER_LINE,
                alpha=line_alpha,
                width_px=line_w,
                tip_glow=(line_progress < 0.995),
            )
    if circ_alpha > 2 and circ_progress > 0.004:
        for center, rad, _ in packed["circles"]:  # type: ignore[index]
            if circ_progress >= 0.995:
                cv.draw_circle_static(
                    center,
                    rad,
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_CIRCLE,
                    alpha=circ_alpha,
                    width_px=circ_w,
                )
            else:
                cv.draw_ccw_circle(
                    center,
                    (center[0] + rad, center[1]),
                    circ_progress,
                    cx,
                    cy,
                    hx,
                    color=EXPLORER_CIRCLE,
                    alpha=circ_alpha,
                    width_px=circ_w,
                    tip_glow=True,
                )


def _draw_l2_points(
    cv: ExplorerCanvas,
    packed: dict[str, object],
    cx: float,
    cy: float,
    hx: float,
    *,
    pt_r: float = 2.7,
    pt_ring: float = 1.5,
    seed_r: float = 3.2,
    seed_ring: float = 1.6,
    pt_alpha: int = 255,
    show_seeds: bool = True,
) -> None:
    pts_xy: dict[str, tuple[float, float]] = packed["pts_xy"]  # type: ignore[index]
    if pt_alpha > 2:
        for pid, (px, py) in pts_xy.items():
            if pid in ("A", "B"):
                continue
            cv.draw_point(px, py, cx, cy, hx, radius_px=pt_r, ring_px=pt_ring, alpha=pt_alpha)
    if show_seeds:
        for sid in ("A", "B"):
            px, py = pts_xy[sid]
            cv.draw_point(px, py, cx, cy, hx, radius_px=seed_r, ring_px=seed_ring, is_seed=True)


def _stamp_moated_dots_rgb(
    arr: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    color: tuple[int, int, int],
    radius_px: float,
    ring_px: float,
    alpha: float = 1.0,
) -> None:
    """Fast zero-blur linear-AA dark-moated Explorer dot stamping onto uint8 RGB."""
    if len(xs) == 0 or alpha <= 0.01:
        return
    h, w = arr.shape[:2]
    m = (xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax)
    if not np.any(m):
        return
    px = np.round((xs[m] - xmin) / (xmax - xmin) * (w - 1)).astype(np.int32)
    py = np.round((ymax - ys[m]) / (ymax - ymin) * (h - 1)).astype(np.int32)
    r_tot = radius_px + ring_px
    kr = int(math.ceil(r_tot + 0.6))
    # Keep kernel bounded and crisp
    gy, gx = np.mgrid[-kr : kr + 1, -kr : kr + 1].astype(np.float32)
    d = np.hypot(gx, gy)
    moat_k = np.clip((r_tot + 0.45 - d) / 0.90, 0.0, 1.0) * alpha
    core_k = np.clip((radius_px + 0.42 - d) / 0.84, 0.0, 1.0) * alpha

    # Accumulate via binary/max stamps using a tiny shifted mask buffer (blazing fast!)
    ok = (px >= kr) & (px < w - kr) & (py >= kr) & (py < h - kr)
    px, py = px[ok], py[ok]
    if len(px) == 0:
        return
    # Center occupancy map -> stamp offsets via max (avoids Python loop over 70k points!)
    occ = np.zeros((h, w), dtype=bool)
    occ[py, px] = True
    moat_m = np.zeros((h, w), dtype=np.float32)
    core_m = np.zeros((h, w), dtype=np.float32)
    pad = np.pad(occ, kr, mode="constant")
    for dy in range(-kr, kr + 1):
        for dx in range(-kr, kr + 1):
            mk = float(moat_k[dy + kr, dx + kr])
            ck = float(core_k[dy + kr, dx + kr])
            if mk <= 0.02 and ck <= 0.02:
                continue
            sl = pad[kr - dy : kr - dy + h, kr - dx : kr - dx + w]
            if mk > 0.02:
                moat_m[sl] = np.maximum(moat_m[sl], mk)
            if ck > 0.02:
                core_m[sl] = np.maximum(core_m[sl], ck)

    bg = np.array(BG_RGB, dtype=np.float32)
    col = np.array(color, dtype=np.float32)
    out = arr.astype(np.float32)
    has_m = moat_m > 0.01
    if np.any(has_m):
        mm = moat_m[has_m, None]
        out[has_m] = out[has_m] * (1.0 - mm) + bg * mm
    has_c = core_m > 0.01
    if np.any(has_c):
        cm = core_m[has_c, None]
        out[has_c] = out[has_c] * (1.0 - cm) + col * cm
    arr[:] = np.clip(out, 0.0, 255.0).astype(np.uint8)


def _render_microscope_cached(
    fc: FabricContext,
    cache: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    line_rgba: tuple[int, int, int, int] = (76, 201, 240, 74),
    circle_rgba: tuple[int, int, int, int] = (126, 62, 146, 54),
    line_w_720: float = 0.95,
    circle_w_720: float = 0.90,
    hi_groups: list[tuple[np.ndarray, tuple[int, int, int, int], float]] | None = None,
    dot_radii_720: tuple[float, float, float] = (1.30, 1.98, 2.80),
    beacons: list[tuple[float, float, str, tuple[int, int, int], tuple[float, float]]]
    | None = None,
    beacon_r_720: float = 3.4,
    beacon_font_720: float = 17.5,
    axis_guides: tuple[bool, bool] = (False, False),
    ss: int = 2,
) -> Image.Image:
    """Fast frame-by-frame zero-blur microscope using pre-solved exact outer intersections."""
    half_y = half_x * h / w
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    sw, sh = w * ss, h * ss
    scale = w / 1280.0
    scale_ss = scale * ss
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    wd_l = max(1, int(round(line_w_720 * scale_ss)))
    wd_c = max(1, int(round(circle_w_720 * scale_ss)))

    im_ss = Image.new("RGBA", (sw, sh), (*BG_RGB, 255))
    dr = ImageDraw.Draw(im_ss, "RGBA")

    if axis_guides[0] and ymin <= 0.0 <= ymax:
        py0 = (ymax - 0.0) * sc_y
        dr.line([(0.0, py0), (float(sw), py0)], fill=(255, 255, 255, 68), width=max(1, wd_l))
    if axis_guides[1] and xmin <= 0.0 <= xmax:
        px0 = (0.0 - xmin) * sc_x
        dr.line([(px0, 0.0), (px0, float(sh))], fill=(255, 255, 255, 68), width=max(1, wd_l))

    c_idx: np.ndarray = cache["c_idx"]  # type: ignore[assignment]
    l_idx: np.ndarray = cache["l_idx"]  # type: ignore[assignment]

    for cid in c_idx:
        draw_exact_circle_arcs_ss(
            dr,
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
            dr.line(
                [
                    ((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                    ((x1 - xmin) * sc_x, (ymax - y1) * sc_y),
                ],
                fill=line_rgba,
                width=wd_l,
            )

    if hi_groups:
        for grp, rgba, w720 in hi_groups:
            if rgba[3] <= 2 or len(grp) == 0:
                continue
            hw = max(1, int(round(w720 * scale_ss)))
            for cid in grp:
                draw_exact_circle_arcs_ss(
                    dr,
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
                    hw,
                )

    base = im_ss.convert("RGB")
    if ss > 1:
        base = base.resize((w, h), Image.Resampling.LANCZOS)
    arr = np.array(base, dtype=np.uint8)

    # Stamp crisp dark-moated exact intersection points directly in vectorized NumPy
    pts: np.ndarray = cache["pts"]  # type: ignore[assignment]
    is_g: np.ndarray = cache["is_g"]  # type: ignore[assignment]
    deg_ge3: np.ndarray = cache["deg_ge3"]  # type: ignore[assignment]

    m_ord = (~is_g) & (~deg_ge3)
    m_hub = (~is_g) & deg_ge3
    _stamp_moated_dots_rgb(
        arr,
        pts[m_ord, 0],
        pts[m_ord, 1],
        xmin,
        xmax,
        ymin,
        ymax,
        EXPLORER_WHITE,
        dot_radii_720[0] * scale * 0.72,
        0.55 * scale,
        alpha=0.84,
    )
    _stamp_moated_dots_rgb(
        arr,
        pts[m_hub, 0],
        pts[m_hub, 1],
        xmin,
        xmax,
        ymin,
        ymax,
        EXPLORER_TEAL,
        dot_radii_720[1] * scale * 0.80,
        0.78 * scale,
        alpha=0.96,
    )
    _stamp_moated_dots_rgb(
        arr,
        pts[is_g, 0],
        pts[is_g, 1],
        xmin,
        xmax,
        ymin,
        ymax,
        EXPLORER_GOLD,
        dot_radii_720[2] * scale * 0.86,
        0.95 * scale,
        alpha=1.0,
    )

    out = Image.fromarray(arr, mode="RGB")
    if beacons:
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov, "RGBA")
        rr = max(2.2, beacon_r_720 * scale)
        rr_ring = rr + max(1.4, 1.9 * scale)
        fnt = _load_font(max(13, int(round(beacon_font_720 * scale))), bold=True)
        sw_h = max(2, int(round(4.4 * scale)))
        for bx, by, lbl, col, off in beacons:
            px = (bx - xmin) / (xmax - xmin) * w
            py = (ymax - by) / (ymax - ymin) * h
            od.ellipse(
                [px - rr_ring, py - rr_ring, px + rr_ring, py + rr_ring], fill=(*BG_RGB, 255)
            )
            od.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(*col, 255))
            if lbl:
                od.text(
                    (px + off[0] * scale, py + off[1] * scale),
                    lbl,
                    fill=(*col, 255),
                    font=fnt,
                    stroke_width=sw_h,
                    stroke_fill=(*BG_RGB, 252),
                )
        out = Image.alpha_composite(out.convert("RGBA"), ov).convert("RGB")
    return out


def _draw_circle_ids_overlay(
    base_rgb: Image.Image,
    fc: FabricContext,
    cx: float,
    cy: float,
    half_x: float,
    groups: list[tuple[np.ndarray, tuple[int, int, int, int], float, float]],
    *,
    ss: int = 2,
) -> Image.Image:
    """Draw exact float64 circle arcs (with optional CCW progress in [0,1]) over RGB."""
    w, h = base_rgb.size
    half_y = half_x * h / w
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    sw, sh = w * ss, h * ss
    scale_ss = (w / 1280.0) * ss
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)

    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")
    for cids, rgba, w720, prog in groups:
        if rgba[3] <= 2 or prog <= 0.004 or len(cids) == 0:
            continue
        wd = max(1, int(round(w720 * scale_ss)))
        if prog >= 0.996:
            for cid in cids:
                i = int(cid)
                draw_exact_circle_arcs_ss(
                    od,
                    float(fc.ccx[i]),
                    float(fc.ccy[i]),
                    float(fc.ccr[i]),
                    xmin,
                    xmax,
                    ymin,
                    ymax,
                    sw,
                    sh,
                    rgba,
                    wd,
                )
        else:
            theta_end = 2.0 * math.pi * prog
            n_seg = max(24, int(round(96 * prog)))
            ths = np.linspace(0.0, theta_end, n_seg + 1, dtype=np.float64)
            cs_t, sn_t = np.cos(ths), np.sin(ths)
            for cid in cids:
                i = int(cid)
                ccx, ccy, r = float(fc.ccx[i]), float(fc.ccy[i]), float(fc.ccr[i])
                if ccx + r < xmin or ccx - r > xmax or ccy + r < ymin or ccy - r > ymax:
                    continue
                pxs = (ccx + r * cs_t - xmin) * sc_x
                pys = (ymax - (ccy + r * sn_t)) * sc_y
                od.line(
                    list(zip(pxs.tolist(), pys.tolist(), strict=True)),
                    fill=rgba,
                    width=wd,
                    joint="curve",
                )
    ov_1x = ov.resize((w, h), Image.Resampling.LANCZOS)
    return Image.alpha_composite(base_rgb.convert("RGBA"), ov_1x).convert("RGB")


# ---------------------------------------------------------------------------
# Multiprocessing Worker State
# ---------------------------------------------------------------------------

_W: dict[str, object] = {}


def _init_worker(
    w: int,
    h: int,
    mj_cache: dict[str, Image.Image | list[Image.Image]],
    l1_l2: dict[str, dict[str, object]],
    extra_masks: dict[str, np.ndarray],
    prime_zoo: dict[str, object],
    axis_json: dict[str, object],
    pc_pair: dict[str, object] | None,
    micro_caches: dict[str, dict[str, object]],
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
            "l1": l1_l2["l1"],
            "l2": l1_l2["l2"],
            "extra_masks": extra_masks,
            "prime_zoo": prime_zoo,
            "axis_json": axis_json,
            "pc_pair": pc_pair,
            "micro": micro_caches,
        }
    )


# ---------------------------------------------------------------------------
# Act 1: Zero-Text Hook & L0–L2 Orientation
# ---------------------------------------------------------------------------


def _act1_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    mj: dict[str, Image.Image | list[Image.Image]] = _W["mj"]  # type: ignore[assignment]
    t = fi / FPS

    c_hook = _find_cue(act, "HOOK_P11_VS_P5")
    c_l1 = _find_cue(act, "L0_L1_PRIME_3")
    c_l2 = _find_cue(act, "L2_SIX_PRIMES")

    if t < c_l1[0]:
        # KF 01: 100% ZERO-TEXT full-bleed dual-hue sqrt(11) vs sqrt(5) filtered strata
        u = _cue_u(t, c_hook)
        hx = _log_lerp(3.25, 2.28, smoothstep(u))
        cx = _lerp(0.26, -0.18, smoothstep(u))
        cy = 0.08 * math.sin(u * math.pi)
        wa = 0.88 + 0.14 * math.sin(u * 2.4 * math.pi)
        wb = 0.88 + 0.14 * math.cos(u * 2.4 * math.pi)
        im = render_strata_frame(
            cx,
            cy,
            hx,
            w,
            h,
            ctx=fc,
            line_mask_a=fc.masks["p11_l"],
            circle_mask_a=fc.masks["p11_c"],
            line_mask_b=fc.masks["p5_l"],
            circle_mask_b=fc.masks["p5_c"],
            rgb_a=(46.0, 224.0, 240.0),
            rgb_b=(255.0, 198.0, 72.0),
            gamma_a=1.50,
            gamma_b=1.54,
            floor_pct=15.0,
            weight_a=wa,
            weight_b=wb,
            show_seeds=True,
            seed_radius_720=2.3,
        )
        return im.tobytes()

    if t < c_l2[0]:
        # KF 02: Real build_level(1) Vesica Piscis: L0 empty set -> L1 {sqrt(3)}
        u = _cue_u(t, c_l1)
        l1: dict[str, object] = _W["l1"]  # type: ignore[assignment]
        pts: dict[str, tuple[float, float]] = l1["pts_xy"]  # type: ignore[index]
        cx = _lerp(-0.18, -0.35, smoothstep(clamp01(u / 0.7)))
        cy = _lerp(-0.08, -0.25, smoothstep(clamp01(u / 0.7)))
        hx = _lerp(2.25, 2.72, smoothstep(clamp01(u / 0.65))) - 0.10 * smoothstep(
            clamp01((u - 0.65) / 0.35)
        )
        line_p = smoothstep(clamp01((u - 0.10) / 0.24))
        circ_p = smoothstep(clamp01((u - 0.28) / 0.30))
        pts_a = int(255 * smoothstep(clamp01((u - 0.54) / 0.16)))
        e_glow = smoothstep(clamp01((u - 0.62) / 0.16))

        cv = ExplorerCanvas(w, h, ss=2)
        _draw_l2_lines_circles(
            cv,
            l1,
            cx,
            cy,
            hx,
            line_alpha=235,
            circ_alpha=225,
            line_w=2.0,
            circ_w=2.0,
            line_progress=line_p,
            circ_progress=circ_p,
        )
        if e_glow > 0.02:
            pulse = 8.4 + 1.4 * math.sin((u - 0.62) * 14.0)
            cv.draw_highlight_point(
                *pts["E"], cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=pulse
            )
        _draw_l2_points(
            cv,
            l1,
            cx,
            cy,
            hx,
            pt_r=3.6,
            pt_ring=1.8,
            seed_r=4.2,
            seed_ring=2.0,
            pt_alpha=pts_a,
        )
        offsets = {
            "A": (-22, 22),
            "B": (22, 22),
            "C": (-22, -22),
            "D": (22, -22),
            "E": (22, -4),
            "F": (22, -22),
        }
        for pid, (px, py) in pts.items():
            if pid not in ("A", "B") and pts_a < 20:
                continue
            col = (
                EXPLORER_SEED
                if pid in ("A", "B")
                else (EXPLORER_GOLD if pid == "E" and e_glow > 0.2 else EXPLORER_WHITE)
            )
            cv.draw_label(px, py, pid, cx, cy, hx, offset_px=offsets[pid], size_px=21, color=col)

        im = cv.finish().convert("RGB")
        ta = smoothstep(clamp01(u / 0.12))
        draw_tv_overlay(im, title="The First Prime", kicker="LEVEL 0 → LEVEL 1", title_alpha=ta)
        cur_pts = 6 if u >= 0.56 else 2
        cur_ln = 1 if u >= 0.12 else 0
        cur_ci = 2 if u >= 0.30 else 0
        draw_left_tally(
            im,
            points=cur_pts,
            lines=cur_ln,
            circles=cur_ci,
            points_is_seed=(cur_pts == 2),
            alpha=ta,
            math_extra=("ACTIVE PRIMES", mj["l0_l1_primes"]),  # type: ignore[arg-type]
        )
        if e_glow > 0.02:
            s = w / 1280.0
            _draw_left_scrim_rect(im, 315, 444, 560, peak_alpha=220.0, fade_alpha=e_glow)
            ov_e = Image.new("RGBA", (w, _safe_bot_y(w)), (0, 0, 0, 0))
            ImageDraw.Draw(ov_e).text(
                (int(round(48 * s)), int(round(456 * s))),
                "VESICA PEAK E",
                fill=(176, 190, 212, int(240 * e_glow)),
                font=_load_font(max(12, int(round(15 * s))), bold=True),
            )
            _paste_rgba(im, ov_e, 0, 0)
            _paste_rgba(
                im,
                mj["vesica_e"],  # type: ignore[arg-type]
                int(round(48 * s)),
                int(round(480 * s)),
                alpha=e_glow,
            )
        return im.tobytes()

    # KF 03: Real build_level(2): 6 primes {2, 3, 5, 7, 11, 13}, 0 >= 17
    u = _cue_u(t, c_l2)
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    pts = l2["pts_xy"]  # type: ignore[index]
    cx = _lerp(-0.92, -1.30, smoothstep(u))
    cy = _lerp(-0.16, -0.32, smoothstep(u))
    hx = _lerp(4.70, 5.72, smoothstep(u))
    lp = smoothstep(clamp01(u / 0.24))
    cp = smoothstep(clamp01((u - 0.08) / 0.28))

    cv = ExplorerCanvas(w, h, ss=2)
    _draw_l2_lines_circles(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=106,
        circ_alpha=96,
        line_w=1.15,
        circ_w=1.15,
        line_progress=lp,
        circ_progress=cp,
    )
    reps = [
        ("D3", EXPLORER_LINE, (18, 12)),
        ("E", EXPLORER_CIRCLE, (18, -10)),
        ("K", EXPLORER_GOLD, (-40, 12)),
        ("K2", EXPLORER_TEAL, (18, 10)),
        ("F3", EXPLORER_WHITE, (-36, -24)),
        ("Z", EXPLORER_CORAL, (-38, -16)),
    ]
    for i, (pid, col, _) in enumerate(reps):
        ru = smoothstep(clamp01((u - (0.18 + i * 0.09)) / 0.12))
        if ru > 0.02:
            rad_ring = 7.2 + 2.2 * (1.0 - ru)
            cv.draw_highlight_point(*pts[pid], cx, cy, hx, color=col, outer_radius_px=rad_ring)

    pt_a = int(255 * smoothstep(clamp01((u - 0.16) / 0.18)))
    _draw_l2_points(
        cv, l2, cx, cy, hx, pt_r=2.7, pt_ring=1.5, seed_r=3.2, seed_ring=1.6, pt_alpha=pt_a
    )
    for i, (pid, col, off) in enumerate(reps):
        if u >= 0.18 + i * 0.09:
            cv.draw_label(*pts[pid], pid, cx, cy, hx, offset_px=off, size_px=18, color=col)
    for sid, off in (("A", (-16, -18)), ("B", (14, -18))):
        cv.draw_label(*pts[sid], sid, cx, cy, hx, offset_px=off, size_px=17, color=EXPLORER_SEED)

    im = cv.finish().convert("RGB")
    ta = smoothstep(clamp01(u / 0.12))
    draw_tv_overlay(
        im, title="Six Primes at Level 2", kicker="LEVEL 2  ·  ORIENTATION", title_alpha=ta
    )
    draw_left_tally(
        im,
        points=203,
        lines=10,
        circles=16,
        alpha=ta,
        extras=[("PRIMES 17 AND ABOVE", "0", EXPLORER_CORAL)],
        math_extra=("L2 PRIME RADICALS", mj["l2_set"]),  # type: ignore[arg-type]
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 2: Pure Q(sqrt(3)) Backbone & sqrt(11) vs sqrt(5) (+ Just Points C99)
# ---------------------------------------------------------------------------


def _act2_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    s = w / 1280.0
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    mj: dict[str, Image.Image | list[Image.Image]] = _W["mj"]  # type: ignore[assignment]
    t = fi / FPS

    c_q3 = _find_cue(act, "Q_SQRT3_BACKBONE")
    c_p11 = _find_cue(act, "P11_BEATS_P5")

    if t < c_p11[0]:
        # KF 04: Strip away every higher prime -> pure Q(sqrt(3)) Eisenstein backbone (6,009)
        u = _cue_u(t, c_q3)
        q3_l, q3_c = fc.masks["q_sqrt3_l"], fc.masks["q_sqrt3_c"]
        peel = smoothstep(clamp01((u - 0.12) / 0.28))
        hx = _log_lerp(4.05, 2.86, smoothstep(u))
        cx = _lerp(-0.42, -0.58, smoothstep(u))
        cy = 0.04 * math.sin(u * math.pi)
        wb = 1.0 - peel

        im = render_strata_frame(
            cx,
            cy,
            hx,
            w,
            h,
            ctx=fc,
            line_mask_a=q3_l,
            circle_mask_a=q3_c,
            line_mask_b=(~q3_l) if wb > 0.01 else None,
            circle_mask_b=(~q3_c) if wb > 0.01 else None,
            rgb_a=(56.0, 206.0, 248.0),
            rgb_b=(168.0, 86.0, 214.0),
            single_hue="cyan" if wb <= 0.01 else None,
            gamma_a=1.42,
            gamma_b=1.82,
            floor_pct=10.0,
            weight_a=1.0,
            weight_b=wb * 0.72,
            show_seeds=True,
            seed_radius_720=1.7,
        )
        ta = smoothstep(clamp01(u / 0.12))
        draw_tv_overlay(
            im,
            title="The Eisenstein Backbone",
            kicker="LEVEL 3  ·  FILTERED STRATA",
            title_alpha=ta,
        )
        draw_left_tally(
            im,
            alpha=ta,
            custom_rows=[
                ("LINES", f"{int(q3_l.sum()):,}", EXPLORER_LINE),
                ("CIRCLES", f"{int(q3_c.sum()):,}", EXPLORER_CIRCLE),
                ("TOTAL", f"{int(q3_l.sum() + q3_c.sum()):,}", EXPLORER_WHITE),
            ],
            extras=[("SHARE OF L3", "11.95%", EXPLORER_GOLD)],
            math_extra=("SUBFIELD", mj["q3_only"]),  # type: ignore[arg-type]
        )
        return im.tobytes()

    # KF 05: sqrt(11) vs sqrt(5) Dual-Hue Strata + Native C99 Just Points Split Comparison
    u = _cue_u(t, c_p11)
    p11_l, p11_c = fc.masks["p11_l"], fc.masks["p11_c"]
    p5_l, p5_c = fc.masks["p5_l"], fc.masks["p5_c"]
    pc: dict[str, object] | None = _W["pc_pair"]  # type: ignore[assignment]

    in_pts_phase = pc is not None and 0.34 <= u <= 0.76
    if not in_pts_phase:
        hx = _log_lerp(3.12, 2.52, smoothstep(u))
        cx = _lerp(-0.62, -0.50, smoothstep(u))
        cy = 0.04 * math.sin(u * math.pi)
        wb = smoothstep(clamp01(u / 0.18)) if u < 0.34 else 1.0
        wa = 0.94 + 0.08 * math.sin(u * 2.5 * math.pi)
        im = render_strata_frame(
            cx,
            cy,
            hx,
            w,
            h,
            ctx=fc,
            line_mask_a=p11_l,
            circle_mask_a=p11_c,
            line_mask_b=p5_l,
            circle_mask_b=p5_c,
            rgb_a=(46.0, 224.0, 240.0),
            rgb_b=(255.0, 198.0, 72.0),
            gamma_a=1.50,
            gamma_b=1.54,
            floor_pct=15.0,
            weight_a=wa,
            weight_b=wb,
            show_seeds=True,
            seed_radius_720=1.6,
        )
        ta = smoothstep(clamp01(u / 0.10))
        draw_tv_overlay(
            im,
            title="Eleven Outweighs Five",
            kicker="LEVEL 3  ·  PRIME STRATA",
            title_alpha=ta,
        )
        draw_left_tally(
            im,
            alpha=ta,
            custom_rows=[
                ("ROOT 11  (35.1%)", f"{int(p11_l.sum() + p11_c.sum()):,}", EXPLORER_TEAL),
                ("ROOT 5   (26.4%)", f"{int(p5_l.sum() + p5_c.sum()):,}", EXPLORER_GOLD),
            ],
            extras=[("DIFFERENCE", "+4,353", EXPLORER_WHITE)],
            math_extra=("COMPARISON", mj["p11_vs_p5"]),  # type: ignore[arg-type]
        )
        return im.tobytes()

    # Native QHD C99 Just Points 50/50 split comparison (zero blur, zero scaling!)
    assert pc is not None
    up = clamp01((u - 0.34) / 0.42)
    rgb_11: np.ndarray = pc["rgb_11"]  # type: ignore[assignment]
    rgb_5: np.ndarray = pc["rgb_5"]  # type: ignore[assignment]
    hits_11 = int(pc["hits_11"])  # type: ignore[arg-type]
    hits_5 = int(pc["hits_5"])  # type: ignore[arg-type]

    # Animate divider from right edge (showing full sqrt(11)) to center (50/50 split)
    wipe_in = smoothstep(clamp01((up - 0.12) / 0.24))
    wipe_hold = 0.56 + 0.03 * math.sin((up - 0.36) * 6.0)
    split_frac = _lerp(0.96, wipe_hold, wipe_in)
    split_x = int(round(w * split_frac))

    comp = rgb_11.copy()
    if split_x < w:
        comp[:, split_x:, :] = rgb_5[:, split_x:, :]
    # Subtle breathing exposure lift (strictly real frame-by-frame update)
    gain = 0.96 + 0.06 * math.sin(up * math.pi)
    if abs(gain - 1.0) > 0.005:
        comp = np.clip(comp.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    im = Image.fromarray(comp, mode="RGB")

    # Crisp divider line + tiny jewel seeds A, B
    cx0, cy0, hx0 = _P11_P5_BOX
    hy0 = hx0 * h / w
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")
    if 4 < split_x < w - 4:
        od.line(
            [(split_x, 0), (split_x, h)],
            fill=(238, 244, 252, 225),
            width=max(1, int(round(1.6 * s))),
        )
    for sx_w in (-0.5, 0.5):
        ppx = (sx_w - (cx0 - hx0)) / (2.0 * hx0) * w
        ppy = ((cy0 + hy0) - 0.0) / (2.0 * hy0) * h
        rr = max(2.2, 2.5 * s)
        od.ellipse([ppx - rr - s, ppy - rr - s, ppx + rr + s, ppy + rr + s], fill=(*BG_RGB, 255))
        od.ellipse([ppx - rr, ppy - rr, ppx + rr, ppy + rr], fill=(*EXPLORER_SEED, 255))

    # Crisp side badges strictly above the bottom 18% safe zone
    f_hdr = _load_font(max(12, int(round(16 * s))), bold=True)
    f_cnt = _load_font(max(18, int(round(30 * s))), bold=True)
    by = int(round(110 * s))
    if split_x > int(round(460 * s)):
        lx = max(int(round(330 * s)), split_x - int(round(230 * s)))
        od.text(
            (lx, by),
            "JUST POINTS · √11",
            fill=(*EXPLORER_TEAL, 255),
            font=f_hdr,
            stroke_width=max(2, int(round(3.6 * s))),
            stroke_fill=(*BG_RGB, 252),
        )
        od.text(
            (lx, by + int(round(22 * s))),
            f"{_fmt_hits_short(hits_11)} hits",
            fill=(*EXPLORER_WHITE, 255),
            font=f_cnt,
            stroke_width=max(2, int(round(4.0 * s))),
            stroke_fill=(*BG_RGB, 252),
        )
    if w - split_x > int(round(220 * s)):
        rx = split_x + int(round(22 * s))
        od.text(
            (rx, by),
            "JUST POINTS · √5",
            fill=(*EXPLORER_GOLD, 255),
            font=f_hdr,
            stroke_width=max(2, int(round(3.6 * s))),
            stroke_fill=(*BG_RGB, 252),
        )
        od.text(
            (rx, by + int(round(22 * s))),
            f"{_fmt_hits_short(hits_5)} hits",
            fill=(*EXPLORER_WHITE, 255),
            font=f_cnt,
            stroke_width=max(2, int(round(4.0 * s))),
            stroke_fill=(*BG_RGB, 252),
        )

    im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    draw_tv_overlay(
        im,
        title="Eleven Outweighs Five",
        kicker="LEVEL 3  ·  JUST POINTS (C99)",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("ROOT 11 HITS", _fmt_hits_short(hits_11), EXPLORER_TEAL),
            ("ROOT 5 HITS", _fmt_hits_short(hits_5), EXPLORER_GOLD),
        ],
        extras=[("DENSITY RATIO", f"{hits_11 / max(1, hits_5):.2f}×", EXPLORER_WHITE)],
        math_extra=("COMPARISON", mj["p11_vs_p5"]),  # type: ignore[arg-type]
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 3: Compass-Only New-Prime Theorem & Axis Collisions
# ---------------------------------------------------------------------------


def _act3_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    s = w / 1280.0
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    mj: dict[str, Image.Image | list[Image.Image]] = _W["mj"]  # type: ignore[assignment]
    extra_masks: dict[str, np.ndarray] = _W["extra_masks"]  # type: ignore[assignment]
    prime_zoo: dict[str, object] = _W["prime_zoo"]  # type: ignore[assignment]
    axis_json: dict[str, object] = _W["axis_json"]  # type: ignore[assignment]
    micro: dict[str, dict[str, object]] = _W["micro"]  # type: ignore[assignment]
    t = fi / FPS

    c_comp = _find_cue(act, "COMPASS_ONLY_300")
    c_pc = _find_cue(act, "PURE_COMPASS_900X")
    c_yt = _find_cue(act, "Y_AXIS_TRIPLET_1260X")
    c_o0 = _find_cue(act, "ORION_BELT_0957")
    c_o1 = _find_cue(act, "ORION_BELT_1957")

    if t < c_pc[0]:
        # KF 06: Compass-Only New-Prime Theorem with elemental toggle!
        # u in [0.28, 0.52]: JUST LINES = 0 (pitch black proof!)
        # u in [0.52, 1.00]: JUST CIRCLES = 300 glowing exact arcs!
        u = _cue_u(t, c_comp)
        np_mask = fc.masks["new_prime_c"]
        g17_mask = extra_masks["sqrt17_c"]
        other_np = np.where(np_mask & ~g17_mask)[0]
        g17_ids = np.where(g17_mask)[0]
        counts: dict[str, int] = prime_zoo["l3_prime_structure_counts"]  # type: ignore[assignment]

        cx, cy = -2.4, 0.0
        hx = _log_lerp(17.8, 13.8, smoothstep(u))
        lines_mode = 0.28 <= u < 0.52
        circles_mode = u >= 0.52
        ta = smoothstep(clamp01(u / 0.10))

        if lines_mode:
            # Pitch-black #05070c proving ZERO straight lines carry the 11 new primes!
            ul = clamp01((u - 0.28) / 0.24)
            im = Image.new("RGB", (w, h), BG_RGB)
            ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov, "RGBA")
            half_y = hx * h / w
            # Faint reference frame (axes ticks + jewel seeds A, B) so space stays registered
            px_ox = (0.0 - (cx - hx)) / (2.0 * hx) * w
            py_oy = ((cy + half_y) - 0.0) / (2.0 * half_y) * h
            od.line([(0, py_oy), (w, py_oy)], fill=(48, 66, 92, 42), width=max(1, int(round(s))))
            od.line([(px_ox, 0), (px_ox, h)], fill=(48, 66, 92, 42), width=max(1, int(round(s))))
            for sx_w in (-0.5, 0.5):
                ppx = (sx_w - (cx - hx)) / (2.0 * hx) * w
                rr = max(2.2, 2.5 * s)
                od.ellipse([ppx - rr, py_oy - rr, ppx + rr, py_oy + rr], fill=(*EXPLORER_SEED, 185))
            # Subtle breathing coral "0" focal proof strictly right of the left HUD
            pulse = 0.85 + 0.15 * math.sin(ul * 2.0 * math.pi)
            f_zero = _load_font(max(44, int(round(138 * s))), bold=True)
            f_sub = _load_font(max(13, int(round(20 * s))), bold=True)
            f_p = _load_font(max(11, int(round(15 * s))), bold=False)
            msg_z = "0"
            msg_s = "NEW-PRIME LINES"
            msg_p = "{17, 19, 23, 29, 31, 37, 41, 43, 47, 67, 73}"
            tw_z = od.textlength(msg_z, font=f_zero)
            tw_s = od.textlength(msg_s, font=f_sub)
            tw_p = od.textlength(msg_p, font=f_p)
            fx_c = w * 0.56
            fy_c = h * 0.32
            od.text(
                (fx_c - tw_z * 0.5, fy_c),
                msg_z,
                fill=(*EXPLORER_CORAL, int(235 * pulse)),
                font=f_zero,
            )
            od.text(
                (fx_c - tw_s * 0.5, fy_c + int(round(142 * s))),
                msg_s,
                fill=(214, 224, 238, 228),
                font=f_sub,
            )
            od.text(
                (fx_c - tw_p * 0.5, fy_c + int(round(172 * s))),
                msg_p,
                fill=(152, 170, 196, 198),
                font=f_p,
            )
            im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
        else:
            # Dimmed L3 strata context + luminous exact 300 circles
            bg_w = (
                0.90
                if not circles_mode
                else _lerp(0.18, 0.92, smoothstep(clamp01((u - 0.52) / 0.16)))
            )
            bg = render_strata_frame(
                cx,
                cy,
                hx,
                w,
                h,
                ctx=fc,
                line_mask_a=np.ones(len(fc.la), dtype=bool),
                circle_mask_a=np.ones(len(fc.ccr), dtype=bool),
                rgb_a=(28.0, 48.0, 74.0),
                gamma_a=2.10,
                floor_pct=18.0,
                weight_a=bg_w,
                show_seeds=True,
                seed_radius_720=1.6,
            )
            if not circles_mode:
                c_prog = smoothstep(clamp01((u - 0.04) / 0.20))
                other_a = int(round(92 * smoothstep(clamp01(u / 0.14))))
                g17_a = int(round(128 * smoothstep(clamp01(u / 0.14))))
            else:
                uc = clamp01((u - 0.52) / 0.22)
                c_prog = smoothstep(uc)
                other_a = 158
                g17_a = 208
            im = _draw_circle_ids_overlay(
                bg,
                fc,
                cx,
                cy,
                hx,
                [
                    (other_np, (232, 121, 249, other_a), 1.05, c_prog),
                    (g17_ids, (*EXPLORER_GOLD, g17_a), 1.32, c_prog),
                ],
                ss=2,
            )

        draw_tv_overlay(
            im,
            title="Compass-Only New Primes",
            kicker="LEVEL 3  ·  11 NEW PRIMES",
            title_alpha=ta,
        )
        _draw_toggle_chips(
            im,
            lines_active=lines_mode,
            circles_active=circles_mode,
            y_720=120.0,
            alpha=ta,
        )
        draw_left_tally(
            im,
            y_top_720=194,
            alpha=ta,
            custom_rows=[
                ("NEW-PRIME LINES", "0", EXPLORER_CORAL),
                ("NEW-PRIME CIRCLES", f"{int(np_mask.sum()):,}", EXPLORER_CIRCLE),
                ("ROOT-17 CIRCLES", f"{len(g17_ids):,}", EXPLORER_GOLD),
            ],
        )
        # Clean two-column breakdown strictly above bottom 18% safe zone
        top_y_720 = 420.0
        _draw_left_scrim_rect(im, 326, top_y_720 - 10.0, 582.0, peak_alpha=228.0, fade_alpha=ta)
        ov_t = Image.new("RGBA", (w, _safe_bot_y(w)), (0, 0, 0, 0))
        dt = ImageDraw.Draw(ov_t)
        f_hdr = _load_font(max(11, int(round(14 * s))), bold=True)
        f_row = _load_font(max(13, int(round(18 * s))), bold=True)
        dt.text(
            (int(round(48 * s)), int(round(top_y_720 * s))),
            "CIRCLES BY PRIME",
            fill=(176, 190, 212, int(235 * ta)),
            font=f_hdr,
        )
        for idx, p in enumerate(_ORDERED_NEW_PRIMES):
            col_i = idx % 2
            row_i = idx // 2
            px = int(round((48 + col_i * 116) * s))
            py = int(round((top_y_720 + 22 + row_i * 23) * s))
            col = EXPLORER_GOLD if p == 17 else EXPLORER_CIRCLE
            dt.text((px, py), f"{p}: {counts[str(p)]}", fill=(*col, int(255 * ta)), font=f_row)
        _paste_rgba(im, ov_t, 0, 0)
        return im.tobytes()

    if t < c_yt[0]:
        # KF 07: 900x Pure-Compass Starburst at x = sqrt(6) - 3/2
        u = _cue_u(t, c_pc)
        px_hub = math.sqrt(6.0) - 1.5
        hx = _log_lerp(0.0182, 0.0130, smoothstep(u))
        cx = px_hub - 0.0038 + 0.0005 * math.sin(u * math.pi)
        mc = micro["pc900"]
        inc_c: np.ndarray = mc["hub_circles"][0]  # type: ignore[index]
        hi_a = int(round(212 * smoothstep(clamp01((u - 0.06) / 0.30))))
        im = _render_microscope_cached(
            fc,
            mc,
            cx,
            0.0,
            hx,
            w,
            h,
            hi_groups=[(inc_c, (*EXPLORER_CIRCLE, hi_a), 1.48)],
            beacons=[(px_hub, 0.0, "36c · 0l", EXPLORER_GOLD, (24.0, -56.0))],
            axis_guides=(True, False),
        )
        ta = smoothstep(clamp01(u / 0.12))
        draw_tv_overlay(
            im,
            title="A Pure-Compass Starburst",
            kicker="X-AXIS  ·  900× MICROSCOPE",
            title_alpha=ta,
        )
        _draw_left_scrim_rect(im, 415, 114, 520, peak_alpha=215.0, fade_alpha=ta)
        draw_left_tally(
            im,
            alpha=ta,
            custom_rows=[
                ("INCIDENT CIRCLES", f"{len(inc_c)}", EXPLORER_CIRCLE),
                ("NON-AXIS LINES", "0", EXPLORER_CORAL),
            ],
            extras=[("WINDOW CROSSINGS", f"{int(mc['n_can_pts']):,}", EXPLORER_WHITE)],
            math_extra=("EXACT COORDINATE", mj["pc_x"]),  # type: ignore[arg-type]
        )
        return im.tobytes()

    if t < c_o0[0]:
        # KF 08: 1,260x y-axis sqrt(11)·sqrt(3)·sqrt(7) collision
        u = _cue_u(t, c_yt)
        cy = 0.4026 + 0.0004 * math.sin(u * math.pi)
        hx = _log_lerp(0.0225, 0.0170, smoothstep(u))
        cx = -0.0062
        mc = micro["y1260"]
        yt = axis_json["set6_prime_triplets"]["y_triplet_0402"]  # type: ignore[index]
        trip = [
            (0.39614350, (232, 121, 249), "12", (20.0, 6.0)),
            (0.40192379, EXPLORER_TEAL, "67", (22.0, -10.0)),
            (0.40917515, EXPLORER_GOLD, "45", (20.0, -24.0)),
        ]
        hi_groups: list[tuple[np.ndarray, tuple[int, int, int, int], float]] = []
        for idx, (_yv, col, _lbl, _off) in enumerate(trip):
            ga = int(round(138 * smoothstep(clamp01((u - (0.06 + idx * 0.16)) / 0.22))))
            hi_groups.append((mc["hub_circles"][idx], (*col, ga), 1.15))  # type: ignore[index]
        im = _render_microscope_cached(
            fc,
            mc,
            cx,
            cy,
            hx,
            w,
            h,
            line_rgba=(76, 201, 240, 70),
            circle_rgba=(120, 74, 148, 46),
            line_w_720=0.90,
            circle_w_720=0.85,
            hi_groups=hi_groups,
            beacons=[(0.0, yv, lbl, col, off) for yv, col, lbl, off in trip],
            axis_guides=(False, True),
        )
        ta = smoothstep(clamp01(u / 0.12))
        draw_tv_overlay(
            im,
            title="Three Primes Collide",
            kicker="Y-AXIS  ·  1,260× MICROSCOPE",
            title_alpha=ta,
        )
        _draw_left_scrim_rect(im, 415, 114, 574, peak_alpha=225.0, fade_alpha=ta)
        draw_left_tally(
            im,
            alpha=ta,
            custom_rows=[
                ("CROSSINGS", f"{int(yt['unique_all']):,}", EXPLORER_WHITE),
                ("GOLDEN SECTIONS", f"{int(yt['golden_matched']):,}", EXPLORER_GOLD),
            ],
            extras=[("SPAN", "0.0130", EXPLORER_TEAL)],
        )
        y_mj: list[Image.Image] = mj["y_trip"]  # type: ignore[assignment]
        _draw_left_math_list(
            im,
            [
                (y_mj[0], EXPLORER_GOLD, "4l + 41c"),
                (y_mj[1], EXPLORER_TEAL, "18l + 49c"),
                (y_mj[2], EXPLORER_CIRCLE, "8l + 4c"),
            ],
            y_top_720=362.0,
            row_step_720=66.0,
            scrim_w_720=410.0,
            alpha=ta,
        )
        return im.tobytes()

    if t < c_o1[0]:
        # KF 09: Orion's Belt at x = 0.957 (1,125x)
        u = _cue_u(t, c_o0)
        mc = micro["o0957"]
        st = axis_json["set6_prime_triplets"]["x_belt_0957"]  # type: ignore[index]
        cx = 0.9568 - 0.0042 + 0.0004 * math.sin(u * math.pi)
        hx = _log_lerp(0.0188, 0.0142, smoothstep(u))
        hubs = [
            (math.sqrt(6.0) - 1.5, EXPLORER_GOLD, "36c · 0l", (-62.0, -42.0)),
            (math.sqrt(33.0) / 6.0, EXPLORER_CIRCLE, "13", (-16.0, 24.0)),
            (2.0 * math.sqrt(3.0) - 2.5, EXPLORER_TEAL, "16", (12.0, -42.0)),
        ]
        hi_groups = [
            (
                mc["hub_circles"][i],  # type: ignore[index]
                (*col, int(round(156 * smoothstep(clamp01((u - i * 0.14) / 0.22))))),
                1.28,
            )
            for i, (_, col, _, _) in enumerate(hubs)
        ]
        im = _render_microscope_cached(
            fc,
            mc,
            cx,
            0.0,
            hx,
            w,
            h,
            hi_groups=hi_groups,
            beacons=[(xv, 0.0, lbl, col, off) for xv, col, lbl, off in hubs],
            axis_guides=(True, False),
        )
        ta = smoothstep(clamp01(u / 0.12))
        draw_tv_overlay(
            im,
            title="Orion's Belt at 0.957",
            kicker="X-AXIS  ·  1,125× MICROSCOPE",
            title_alpha=ta,
        )
        _draw_left_scrim_rect(im, 405, 114, 512, peak_alpha=225.0, fade_alpha=ta)
        draw_left_tally(
            im,
            alpha=ta,
            custom_rows=[
                ("CROSSINGS", f"{int(st['unique_all']):,}", EXPLORER_WHITE),
                ("GOLDEN SECTIONS", f"{int(st['golden_matched']):,}", EXPLORER_GOLD),
            ],
        )
        o0_mj: list[Image.Image] = mj["orion_0957"]  # type: ignore[assignment]
        _draw_left_math_list(
            im,
            [
                (o0_mj[0], EXPLORER_GOLD, "0l + 36c"),
                (o0_mj[1], EXPLORER_CIRCLE, "1l + 12c"),
                (o0_mj[2], EXPLORER_TEAL, "6l + 10c"),
            ],
            y_top_720=304.0,
            row_step_720=64.0,
            scrim_w_720=395.0,
            alpha=ta,
        )
        return im.tobytes()

    # KF 10: Unit-Shifted Orion's Belt (+1 Flip at x = 1.957, 1,125x)
    u = _cue_u(t, c_o1)
    mc = micro["o1957"]
    st = axis_json["set6_prime_triplets"]["x_belt_1957"]  # type: ignore[index]
    cx = 1.9568 - 0.0042 + 0.0004 * math.sin(u * math.pi)
    hx = _log_lerp(0.0188, 0.0140, smoothstep(u))
    hubs = [
        (math.sqrt(6.0) - 0.5, EXPLORER_GOLD, "13", (-32.0, -42.0)),
        (1.0 + math.sqrt(33.0) / 6.0, EXPLORER_CIRCLE, "24", (-16.0, 24.0)),
        (2.0 * math.sqrt(3.0) - 1.5, EXPLORER_TEAL, "39", (12.0, -42.0)),
    ]
    hi_groups = [
        (
            mc["hub_circles"][i],  # type: ignore[index]
            (
                *col,
                int(
                    round(
                        (176 if i == 2 else 142) * smoothstep(clamp01((u - (2 - i) * 0.12) / 0.22))
                    )
                ),
            ),
            1.38 if i == 2 else 1.22,
        )
        for i, (_, col, _, _) in enumerate(hubs)
    ]
    im = _render_microscope_cached(
        fc,
        mc,
        cx,
        0.0,
        hx,
        w,
        h,
        hi_groups=hi_groups,
        beacons=[(xv, 0.0, lbl, col, off) for xv, col, lbl, off in hubs],
        axis_guides=(True, False),
    )
    ta = smoothstep(clamp01(u / 0.12))
    draw_tv_overlay(
        im,
        title="The +1 Unit-Shift Flip",
        kicker="X-AXIS  ·  1,125× MICROSCOPE",
        title_alpha=ta,
    )
    _draw_left_scrim_rect(im, 405, 114, 512, peak_alpha=225.0, fade_alpha=ta)
    draw_left_tally(
        im,
        alpha=ta,
        custom_rows=[
            ("CROSSINGS", f"{int(st['unique_all']):,}", EXPLORER_WHITE),
            ("GOLDEN SECTIONS", f"{int(st['golden_matched']):,}", EXPLORER_GOLD),
        ],
    )
    o1_mj: list[Image.Image] = mj["orion_1957"]  # type: ignore[assignment]
    _draw_left_math_list(
        im,
        [
            (o1_mj[0], EXPLORER_GOLD, "0l + 13c"),
            (o1_mj[1], EXPLORER_CIRCLE, "4l + 20c"),
            (o1_mj[2], EXPLORER_TEAL, "10l + 29c"),
        ],
        y_top_720=304.0,
        row_step_720=64.0,
        scrim_w_720=395.0,
        alpha=ta,
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 4: Gauss 17-gon Halfway Awakening
# ---------------------------------------------------------------------------


def _act4_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    mj: dict[str, Image.Image | list[Image.Image]] = _W["mj"]  # type: ignore[assignment]
    extra_masks: dict[str, np.ndarray] = _W["extra_masks"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    t = fi / FPS

    c_45 = _find_cue(act, "GAUSS_45_CIRCLES")
    c_5259 = _find_cue(act, "GAUSS_C5259_HALFWAY")

    if t < c_5259[0]:
        # KF 11: All 45 exact sqrt(17) circles (0 lines), C5259 highlighted in gold
        u = _cue_u(t, c_45)
        g17_ids = np.where(extra_masks["sqrt17_c"])[0]
        other_g17 = g17_ids[g17_ids != 5259]
        c5259 = np.asarray([5259], dtype=np.int32)
        cx = _lerp(-2.55, -1.95, smoothstep(u))
        hx = _log_lerp(14.8, 11.8, smoothstep(u))

        bg = render_strata_frame(
            cx,
            0.0,
            hx,
            w,
            h,
            ctx=fc,
            line_mask_a=np.ones(len(fc.la), dtype=bool),
            circle_mask_a=np.ones(len(fc.ccr), dtype=bool),
            rgb_a=(24.0, 42.0, 68.0),
            gamma_a=2.15,
            floor_pct=18.0,
            show_seeds=True,
            seed_radius_720=1.6,
        )
        p_all = smoothstep(clamp01((u - 0.04) / 0.42))
        p_gold = smoothstep(clamp01((u - 0.36) / 0.30))
        im = _draw_circle_ids_overlay(
            bg,
            fc,
            cx,
            0.0,
            hx,
            [
                (other_g17, (76, 201, 240, 158), 1.12, p_all),
                (c5259, (*EXPLORER_GOLD, 248), 2.20, p_gold),
            ],
            ss=2,
        )
        if p_gold > 0.15:
            ov = ExplorerCanvas(w, h, ss=2, transparent=True)
            pulse = 6.2 + 1.5 * math.sin((u - 0.36) * 14.0)
            ov.draw_highlight_point(
                4.5, 0.0, cx, 0.0, hx, color=EXPLORER_GOLD, outer_radius_px=pulse
            )
            ov.draw_point(4.5, 0.0, cx, 0.0, hx, radius_px=2.9, ring_px=1.4)
            ov.draw_label(
                4.5, 0.0, "C5259", cx, 0.0, hx, offset_px=(14, -18), size_px=18, color=EXPLORER_GOLD
            )
            im = Image.alpha_composite(im.convert("RGBA"), ov.finish()).convert("RGB")

        ta = smoothstep(clamp01(u / 0.12))
        draw_tv_overlay(
            im,
            title="Opening the 17-Gon Door",
            kicker="LEVEL 3  ·  EXACT ROOT-17 STRATA",
            title_alpha=ta,
        )
        draw_left_tally(
            im,
            alpha=ta,
            custom_rows=[
                ("ROOT-17 CIRCLES", "45", EXPLORER_GOLD),
                ("ROOT-17 LINES", "0", EXPLORER_CORAL),
                ("NESTED ROOT-17", "389", EXPLORER_LINE),
            ],
            math_extra=("FIRST-ORDER CARRIER", mj["sqrt17_tag"]),  # type: ignore[arg-type]
        )
        return im.tobytes()

    # KF 12: Single-element inspector of C5259 = (R3 U), r = sqrt(34)
    u = _cue_u(t, c_5259)
    pts: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[index]
    r3_pt = pts["R3"]
    u_pt = pts["U"]
    cx = _lerp(0.35, 0.85, smoothstep(u))
    hx = _log_lerp(12.2, 10.6, smoothstep(u))
    seg_p = smoothstep(clamp01((u - 0.06) / 0.22))
    circ_p = smoothstep(clamp01((u - 0.24) / 0.26))
    rim_a = smoothstep(clamp01((u - 0.44) / 0.16))

    cv = ExplorerCanvas(w, h, ss=2)
    _draw_l2_lines_circles(
        cv, l2, cx, 0.0, hx, line_alpha=44, circ_alpha=42, line_w=0.95, circ_w=0.95
    )
    if seg_p > 0.02:
        cv.draw_highlight_segment(
            r3_pt, u_pt, cx, 0.0, hx, color=EXPLORER_CIRCLE, width_px=5.8, marker_radius_px=8.4
        )
        cv.draw_segment(
            r3_pt, u_pt, cx, 0.0, hx, color=EXPLORER_GOLD, width_px=2.2, alpha=245, progress=seg_p
        )
    if circ_p > 0.02:
        cv.draw_ccw_circle(
            r3_pt,
            u_pt,
            circ_p,
            cx,
            0.0,
            hx,
            color=EXPLORER_GOLD,
            alpha=245,
            width_px=2.4,
            tip_glow=True,
        )
    if rim_a > 0.05:
        for pid in ("T", "U", "I2", "J2"):
            cv.draw_highlight_point(
                *pts[pid], cx, 0.0, hx, color=EXPLORER_CIRCLE, outer_radius_px=6.0
            )
    cv.draw_highlight_point(*r3_pt, cx, 0.0, hx, color=EXPLORER_GOLD, outer_radius_px=6.8)
    _draw_l2_points(
        cv, l2, cx, 0.0, hx, pt_r=2.1, pt_ring=1.1, seed_r=2.9, seed_ring=1.4, pt_alpha=205
    )

    for pid, off in (
        ("R3", (14, -18)),
        ("U", (-26, -16)),
        ("T", (-26, 16)),
        ("J2", (14, -18)),
        ("I2", (14, 16)),
    ):
        if pid != "R3" and rim_a < 0.15:
            continue
        cv.draw_label(
            *pts[pid],
            pid,
            cx,
            0.0,
            hx,
            offset_px=off,
            size_px=18,
            color=EXPLORER_GOLD if pid == "R3" else EXPLORER_WHITE,
        )

    im = cv.finish().convert("RGB")
    pa = smoothstep(clamp01(u / 0.12))
    c5_list: list[Image.Image] = mj["c5259_math"]  # type: ignore[assignment]
    # Reveal algebra lines progressively in sync with narration
    shown_math = [c5_list[0], c5_list[1]]
    if u >= 0.42:
        shown_math.append(c5_list[2])
    if u >= 0.68:
        shown_math.append(c5_list[3])
    draw_left_element_panel(
        im,
        [
            {
                "label": "( R3 U )",
                "sub": "C5259",
                "accent": EXPLORER_GOLD,
                "math_imgs": shown_math,
                "facts": [
                    ("NESTED ROOT-17", "389", EXPLORER_LINE),
                    ("ROOT-17 CIRCLES", "45", EXPLORER_GOLD),
                ],
            }
        ],
        alpha=pa,
        y_top_720=42,
    )
    return im.tobytes()


# ---------------------------------------------------------------------------
# Act 5: Proportional Spectrum & Classical Near-Misses
# ---------------------------------------------------------------------------


def _act5_frame(args: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = args
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    s = w / 1280.0
    fc: FabricContext = _W["fc"]  # type: ignore[assignment]
    mj: dict[str, Image.Image | list[Image.Image]] = _W["mj"]  # type: ignore[assignment]
    extra_masks: dict[str, np.ndarray] = _W["extra_masks"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    t = fi / FPS

    c_met = _find_cue(act, "METALLIC_SPECTRUM")
    c_nm = _find_cue(act, "NEARMISS_HEPTAGON_PI")

    if t < c_nm[0]:
        # KF 13: Static proportional spectrum (ZERO uncoupled growing bars!)
        u = _cue_u(t, c_met)
        p13_l, p13_c = extra_masks["p13_l"], extra_masks["p13_c"]
        p2_l, p2_c = extra_masks["p2_l"], extra_masks["p2_c"]
        hx = _log_lerp(3.62, 2.76, smoothstep(u))
        cx = _lerp(-0.98, -0.76, smoothstep(u))
        wa = 0.90 + 0.12 * math.sin(u * 2.5 * math.pi)
        wb = 0.90 + 0.12 * math.cos(u * 2.5 * math.pi)

        im = render_strata_frame(
            cx,
            0.0,
            hx,
            w,
            h,
            ctx=fc,
            line_mask_a=p13_l,
            circle_mask_a=p13_c,
            line_mask_b=p2_l,
            circle_mask_b=p2_c,
            rgb_a=(255.0, 198.0, 72.0),
            rgb_b=(56.0, 206.0, 248.0),
            gamma_a=1.55,
            gamma_b=1.58,
            floor_pct=16.0,
            weight_a=wa,
            weight_b=wb,
            show_seeds=True,
            seed_radius_720=1.6,
        )
        ta = smoothstep(clamp01(u / 0.10))
        draw_tv_overlay(
            im,
            title="Bronze Beats Silver",
            kicker="X-AXIS EXACT RATIOS  ·  L2 → L3",
            title_alpha=ta,
        )
        rows = [
            ("120", "21,499", EXPLORER_WHITE),
            ("110", "13,509", EXPLORER_LINE),
            ("108", "8,650", EXPLORER_LINE),
            ("34", "5,854", EXPLORER_GOLD),
            ("48", "3,816", EXPLORER_GOLD),
            ("8", "2,535", EXPLORER_TEAL),
            ("0", "2–6", EXPLORER_CORAL),
        ]
        m_imgs: list[Image.Image] = mj["metal_ratios"]  # type: ignore[assignment]
        top_y_720 = 128.0
        step_720 = 55.0
        _draw_left_scrim_rect(
            im,
            480.0,
            top_y_720 - 16.0,
            top_y_720 + 34.0 + len(rows) * step_720 + 16.0,
            peak_alpha=242.0,
            fade_alpha=ta,
        )
        ov = Image.new("RGBA", (w, _safe_bot_y(w)), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        f_hdr = _load_font(max(11, int(round(14 * s))), bold=True)
        f_l2 = _load_font(max(14, int(round(21 * s))), bold=True)
        f_val = _load_font(max(15, int(round(23 * s))), bold=True)
        ty = int(round(top_y_720 * s))
        od.text((int(round(48 * s)), ty), "RATIO", fill=(176, 190, 212, int(235 * ta)), font=f_hdr)
        od.text((int(round(224 * s)), ty), "L2", fill=(176, 190, 212, int(235 * ta)), font=f_hdr)
        od.text(
            (int(round(314 * s)), ty), "L3 X-AXIS", fill=(176, 190, 212, int(235 * ta)), font=f_hdr
        )
        od.line(
            [
                (int(round(48 * s)), ty + int(round(22 * s))),
                (int(round(420 * s)), ty + int(round(22 * s))),
            ],
            fill=(86, 106, 134, int(190 * ta)),
            width=max(1, int(round(s))),
        )
        y = ty + int(round(32 * s))
        step_px = int(round(step_720 * s))
        for i, ((v_l2, v_l3, col), mji) in enumerate(zip(rows, m_imgs, strict=True)):
            ra = ta * smoothstep(clamp01((u - i * 0.065) / 0.14))
            if ra > 0.01:
                _paste_rgba(
                    im,
                    mji,
                    int(round(48 * s)),
                    y + (step_px - int(round(10 * s)) - mji.height) // 2,
                    alpha=ra,
                )
                od.text(
                    (int(round(224 * s)), y + int(round(10 * s))),
                    v_l2,
                    fill=(214, 224, 238, int(245 * ra)),
                    font=f_l2,
                )
                od.text(
                    (int(round(314 * s)), y + int(round(9 * s))),
                    v_l3,
                    fill=(*col, int(255 * ra)),
                    font=f_val,
                )
            y += step_px
        _paste_rgba(im, ov, 0, 0)
        return im.tobytes()

    # KF 14: Classical Near-Misses — L8829 (6.04'' heptagon) & C19445 (0.0048% pi circle)
    u = _cue_u(t, c_nm)
    pts = l2["pts_xy"]  # type: ignore[index]
    h3, b5 = pts["H3"], pts["B5"]
    h6, u3 = pts["H6"], pts["U3"]
    cx = _lerp(-2.65, -2.28, smoothstep(u))
    cy = _lerp(-0.22, -0.10, smoothstep(u))
    hx = _log_lerp(10.5, 8.95, smoothstep(u))

    cv = ExplorerCanvas(w, h, ss=2)
    _draw_l2_lines_circles(cv, l2, cx, cy, hx, line_alpha=46, circ_alpha=42, line_w=1.0, circ_w=1.0)

    hep_p = smoothstep(clamp01((u - 0.04) / 0.28))
    pi_p = smoothstep(clamp01((u - 0.34) / 0.30))

    sw, sh = w * 2, h * 2
    half_y = hx * h / w
    sc_x = sw / (2.0 * hx)
    sc_y = sh / (2.0 * half_y)
    od = cv.d
    dash_w = max(2, int(round(3.0 * s)))

    if pi_p > 0.04:
        # Dashed exact target pi circle centered at H6 (coral)
        n_dash = 72
        for k in range(n_dash):
            t0 = 2.0 * math.pi * k / n_dash
            t1 = t0 + 2.0 * math.pi / (n_dash * 1.9)
            ts = np.linspace(t0, t1, 8)
            pxs = (h6[0] + math.pi * np.cos(ts) - (cx - hx)) * sc_x
            pys = ((cy + half_y) - (h6[1] + math.pi * np.sin(ts))) * sc_y
            od.line(
                list(zip(pxs.tolist(), pys.tolist(), strict=True)),
                fill=(*EXPLORER_CORAL, int(195 * pi_p)),
                width=dash_w,
            )
        cv.draw_highlight_segment(
            h6, u3, cx, cy, hx, color=EXPLORER_CIRCLE, width_px=5.2, marker_radius_px=7.8
        )
        cv.draw_segment(
            h6,
            u3,
            cx,
            cy,
            hx,
            color=EXPLORER_GOLD,
            width_px=2.0,
            alpha=235,
            progress=min(1.0, pi_p * 1.4),
        )
        cv.draw_ccw_circle(
            h6,
            u3,
            pi_p,
            cx,
            cy,
            hx,
            color=EXPLORER_GOLD,
            alpha=245,
            width_px=2.3,
            tip_glow=True,
        )

    if hep_p > 0.04:
        cv.draw_highlight_segment(
            h3, b5, cx, cy, hx, color=EXPLORER_TEAL, width_px=5.2, marker_radius_px=7.8
        )
        cv.draw_ray_line(
            h3,
            b5,
            hep_p,
            cx,
            cy,
            hx,
            color=EXPLORER_TEAL,
            alpha=245,
            width_px=2.2,
            tip_glow=(hep_p < 0.995),
        )
        ang_tgt = math.radians(360.0 / 7.0)
        dx, dy = math.cos(ang_tgt), math.sin(ang_tgt)
        for k in range(-10, 10):
            s0, s1 = k * 0.55, k * 0.55 + 0.30
            p0 = ((b5[0] + s0 * dx - (cx - hx)) * sc_x, ((cy + half_y) - (b5[1] + s0 * dy)) * sc_y)
            p1 = ((b5[0] + s1 * dx - (cx - hx)) * sc_x, ((cy + half_y) - (b5[1] + s1 * dy)) * sc_y)
            od.line([p0, p1], fill=(*EXPLORER_CORAL, int(195 * hep_p)), width=dash_w)

    _draw_l2_points(
        cv, l2, cx, cy, hx, pt_r=2.3, pt_ring=1.2, seed_r=3.0, seed_ring=1.5, pt_alpha=215
    )
    for pid, off, col, vis in (
        ("H3", (16, -20), EXPLORER_TEAL, hep_p > 0.15),
        ("B5", (14, 16), EXPLORER_TEAL, hep_p > 0.15),
        ("H6", (14, -20), EXPLORER_GOLD, pi_p > 0.15),
        ("U3", (-32, 14), EXPLORER_GOLD, pi_p > 0.15),
    ):
        if vis:
            cv.draw_label(*pts[pid], pid, cx, cy, hx, offset_px=off, size_px=18, color=col)

    im = cv.finish().convert("RGB")
    ta = smoothstep(clamp01(u / 0.10))
    draw_tv_overlay(
        im,
        title="Classical Near-Misses",
        kicker="LEVEL 3  ·  IMPOSSIBLE TARGETS",
        title_alpha=ta,
    )
    blocks: list[dict[str, object]] = [
        {
            "label": "L8829",
            "sub": "HEPTAGON",
            "accent": EXPLORER_TEAL,
            "math_imgs": mj["hep_math"],  # type: ignore[assignment]
        }
    ]
    if u >= 0.30:
        blocks.append(
            {
                "label": "C19445",
                "sub": "PI CIRCLE",
                "accent": EXPLORER_GOLD,
                "math_imgs": mj["pi_math"],  # type: ignore[assignment]
            }
        )
    draw_left_element_panel(im, blocks, alpha=ta, y_top_720=126)
    if u >= 0.80:
        _draw_handoff_badge(
            im,
            "NEXT  ·  EPISODE 7",
            "The Triads",
            smoothstep(clamp01((u - 0.80) / 0.12)),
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


def _build_ep06_thumbnail(fc: FabricContext) -> Image.Image:
    """Render crisp 1280x720 (< 2 MiB) Episode 6 thumbnail from native strata."""
    tw, th = 1280, 720
    base = render_strata_frame(
        -0.55,
        0.0,
        2.75,
        tw,
        th,
        ctx=fc,
        line_mask_a=fc.masks["p11_l"],
        circle_mask_a=fc.masks["p11_c"],
        line_mask_b=fc.masks["p5_l"],
        circle_mask_b=fc.masks["p5_c"],
        rgb_a=(46.0, 224.0, 240.0),
        rgb_b=(255.0, 198.0, 72.0),
        gamma_a=1.48,
        gamma_b=1.52,
        floor_pct=15.0,
        show_seeds=True,
        seed_radius_720=2.2,
    ).convert("RGBA")

    scrim = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(255):
        fy = max(0.0, 1.0 - y / 255.0) ** 1.35
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(234 * fy)))
    for y in range(th - 110, th):
        fy = max(0.0, (y - (th - 110)) / 110.0) ** 1.4
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(195 * fy)))

    tx_ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx_ov)
    td.rectangle([38, 42, 46, 178], fill=(*EXPLORER_GOLD, 255))
    td.text(
        (60, 40),
        "GEOMETOR LEVELS  ·  EPISODE 6",
        fill=(*EXPLORER_LINE, 250),
        font=_load_font(22, bold=True),
    )
    td.text(
        (60, 72),
        "THE PRIME ZOO",
        fill=(*EXPLORER_WHITE, 255),
        font=_load_font(62, bold=True),
    )
    td.text(
        (60, 146),
        "300 New-Prime Circles  ·  0 Lines  ·  √17 & Bronze > Silver",
        fill=(*EXPLORER_GOLD, 250),
        font=_load_font(23, bold=True),
    )
    return Image.alpha_composite(Image.alpha_composite(base, scrim), tx_ov).convert("RGB")


def _promote_ep06(tl: dict[str, object], fc: FabricContext) -> None:
    acts_by_id = {str(a["id"]): a for a in tl["acts"]}  # type: ignore[union-attr]
    chapters = [
        "0:00 Zero-Text Hook & L0–L2 Prime Orientation",
        f"{_fmt_mmss(float(acts_by_id['act2_backbone_and_strata']['start_sec']))}"
        " Pure Q(√3) Backbone & √11 vs √5",
        f"{_fmt_mmss(float(acts_by_id['act3_compass_only_and_collisions']['start_sec']))}"
        " Compass-Only New-Prime Theorem & Axis Collisions",
        f"{_fmt_mmss(float(acts_by_id['act4_gauss_17gon']['start_sec']))}"
        " Gauss 17-gon Halfway Awakening (C5259)",
        f"{_fmt_mmss(float(acts_by_id['act5_metallic_spectrum_and_nearmisses']['start_sec']))}"
        " Bronze > Silver & Classical Near-Misses",
    ]
    thumb = _build_ep06_thumbnail(fc)
    promote_series_package(
        _EP_DIR,
        SLUG,
        ep_num=6,
        title="GEOMETOR Levels — Ep 6: The Prime Zoo",
        description_intro=(
            "Every square-free prime radical that awakens across Euclidean Levels 0–3: "
            "∅ → {3} → {2, 3, 5, 7, 11, 13} → 11 brand-new primes (17 total). Across all "
            "11 new Level-3 primes, ZERO straight lines carry them — all 300 new-prime "
            "structures are circles, including 45 exact √17 circles led by C5259 (r = √34). "
            "Plus √11 vs √5 (102.5M vs 57.7M crossings), pure-compass √6 − 3/2 (36 circles, "
            "0 lines), Orion's Belt +1 flip, Bronze > Silver, and 6.04″ heptagon & 0.0048% π "
            "near-misses."
        ),
        chapters=chapters,
        tags=[
            "GEOMETOR",
            "Euclidean geometry",
            "Level 3",
            "prime numbers",
            "compass only",
            "17-gon",
            "Gauss",
            "symbolic geometry",
            "straightedge and compass",
        ],
        thumb_img=thumb,
        tl=tl,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Render unified frame-by-frame Episode 6 synced to ``timeline.json``."""
    ap = argparse.ArgumentParser(description="Episode 6: The Prime Zoo renderer")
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
        help="Render representative frames per cue (+ toggle/cloud proofs) at --res into PATH",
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

    fc = get_fabric_context()

    if args.mux_only:
        t_mx = time.perf_counter()
        concat_acts_and_mux_audio(act_mp4s, out_mp4, WAV_PATH, M4A_PATH)
        build_episode_master_contact_sheet(out_mp4, TL_PATH, contact_master)
        print(f"Wrote master beat contact sheet: {contact_master.name}")
        if args.promote and args.res == "1440p":
            _promote_ep06(tl, fc)
        mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"MUX DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_mx:.1f}s")
        return

    # Pre-cache shared data once on main process before multiprocessing Pool fork
    t_pre = time.perf_counter()
    smoke_mode = bool(args.smoke_test.strip())
    target_acts = (
        list(range(1, len(_ACT_PLAN_IDS) + 1))
        if (smoke_mode or selected_acts is None)
        else sorted(selected_acts)
    )
    need_a2 = 2 in target_acts
    need_a3 = 3 in target_acts

    prime_zoo = json.loads(PRIME_ZOO_JSON.read_text(encoding="utf-8"))
    axis_json = json.loads(AXIS_JSON.read_text(encoding="utf-8"))
    extra_masks = _load_extra_masks(prime_zoo)
    l1_l2 = _extract_l1_l2_data()
    mj_cache = _precache_mathjax(w / 1280.0)
    pc_pair = _build_point_cloud_pair(fc, w, h) if need_a2 else None

    micro_caches: dict[str, dict[str, object]] = {}
    if need_a3:
        micro_caches["pc900"] = _build_microscope_cache(
            fc,
            math.sqrt(6.0) - 1.5 - 0.0038,
            0.0,
            0.0185,
            0.0150,
            w,
            h,
            [(math.sqrt(6.0) - 1.5, 0.0)],
        )
        micro_caches["y1260"] = _build_microscope_cache(
            fc,
            -0.0062,
            0.4026,
            0.0228,
            0.0190,
            w,
            h,
            [(0.0, 0.39614350), (0.0, 0.40192379), (0.0, 0.40917515)],
        )
        micro_caches["o0957"] = _build_microscope_cache(
            fc,
            0.9568 - 0.0042,
            0.0,
            0.0190,
            0.0155,
            w,
            h,
            [
                (math.sqrt(6.0) - 1.5, 0.0),
                (math.sqrt(33.0) / 6.0, 0.0),
                (2.0 * math.sqrt(3.0) - 2.5, 0.0),
            ],
        )
        micro_caches["o1957"] = _build_microscope_cache(
            fc,
            1.9568 - 0.0042,
            0.0,
            0.0190,
            0.0155,
            w,
            h,
            [
                (math.sqrt(6.0) - 0.5, 0.0),
                (1.0 + math.sqrt(33.0) / 6.0, 0.0),
                (2.0 * math.sqrt(3.0) - 1.5, 0.0),
            ],
        )

    print(f"Pre-cached EP06 assets for {w}x{h} in {time.perf_counter() - t_pre:.1f}s")

    initargs = (w, h, mj_cache, l1_l2, extra_masks, prime_zoo, axis_json, pc_pair, micro_caches)

    # Smoke-test mode: 14 cue frames + 2 special proof tiles = exact 4x4 contact sheet
    if smoke_mode:
        t_sm = time.perf_counter()
        cue_u_override = {
            "HOOK_P11_VS_P5": 0.48,
            "L0_L1_PRIME_3": 0.85,
            "L2_SIX_PRIMES": 0.88,
            "Q_SQRT3_BACKBONE": 0.72,
            "P11_BEATS_P5": 0.22,
            "COMPASS_ONLY_300": 0.82,
            "PURE_COMPASS_900X": 0.72,
            "Y_AXIS_TRIPLET_1260X": 0.72,
            "ORION_BELT_0957": 0.72,
            "ORION_BELT_1957": 0.72,
            "GAUSS_45_CIRCLES": 0.84,
            "GAUSS_C5259_HALFWAY": 0.82,
            "METALLIC_SPECTRUM": 0.86,
            "NEARMISS_HEPTAGON_PI": 0.94,
        }
        smoke_tasks: list[tuple[int, int, int, dict[str, object], str]] = []
        for ai, aid in enumerate(_ACT_PLAN_IDS, start=1):
            act = acts[aid]
            nf = int(act["n_frames"])
            for cue in act["cues"]:  # type: ignore[union-attr]
                action = str(cue["action"])
                c0 = float(cue["local_start"])
                c1 = float(cue["local_end"])
                u_rep = cue_u_override.get(action, 0.72)
                fi = min(nf - 1, max(0, int(round((c0 + u_rep * max(0.05, c1 - c0)) * FPS))))
                smoke_tasks.append((ai, fi, nf, act, f"A{ai} {action} ({w}x{h})"))
                if action == "P11_BEATS_P5":
                    fi_pt = min(nf - 1, max(0, int(round((c0 + 0.56 * (c1 - c0)) * FPS))))
                    smoke_tasks.append((ai, fi_pt, nf, act, f"A{ai} P11_VS_P5_POINTS ({w}x{h})"))
                elif action == "COMPASS_ONLY_300":
                    fi_ln = min(nf - 1, max(0, int(round((c0 + 0.40 * (c1 - c0)) * FPS))))
                    smoke_tasks.append((ai, fi_ln, nf, act, f"A{ai} COMPASS_LINES_0 ({w}x{h})"))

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
    print(f"Rendering EP06 {w}x{h} with {nw} workers -> {target_label}")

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
        _promote_ep06(tl, fc)

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
