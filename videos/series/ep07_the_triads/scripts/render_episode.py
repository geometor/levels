"""Unified frame-by-frame Episode 7 renderer (720p look-dev & 1440p canonical master).

Episode 7 — The Triads: explores every right triangle and rational spread inside Levels 1
and 2 (4 Thales 30-60-90 triads in L1; 7,332 right triangles across 448 distinct spreads in
L2: 1,248 Thales-inscribed and 6,084 free-standing), and proves exact zero occurrences of
(3,4,5), (5,12,13), (7,24,25), (8,15,17), 17-gon (1:4:sqrt(17)), and Kepler (1:sqrt(phi):phi)
across both L2 right triangles and all 17,562 L3 line spreads.

Reads exact locked cue timings from ``timeline.json``. Zero static PNG zooming, zero Gaussian
point blur, full ``s = w / 1280.0`` QHD scaling, bottom 18% (``y > int(1180 * w / 2560)``)
completely clear of text, zero text on ``KF 01``, MathJax for algebra, upright sans-serif
for point/element IDs.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

_EP_DIR = Path(__file__).resolve().parents[1]
_SERIES_DIR = _EP_DIR.parent
_COMMON_DIR = _SERIES_DIR / "common"
_REPO_ROOT = _SERIES_DIR.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_COMMON_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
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
    clamp01,
    draw_left_tally,
    draw_tv_overlay,
    smoothstep,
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
from geometor.levels.field_render import _load_font, accum_segments  # noqa: E402

FPS = 30
SLUG = "ep07_the_triads"
TL_PATH = _EP_DIR / "timeline.json"
WAV_PATH = _EP_DIR / f"{SLUG}.wav"
M4A_PATH = _EP_DIR / f"{SLUG}.m4a"
SEG_DIR = _EP_DIR / "segments"
LSIGS_PATH = _REPO_ROOT / "runs" / "l3_structures_sigs.npz"

PHI = (1.0 + math.sqrt(5.0)) / 2.0
L1_CIRCLE_IDS = {"( A B )", "( B A )"}
S_15_75 = (2.0 - math.sqrt(3.0)) / 4.0
S_KEPLER_MIN = 1.0 / (PHI * PHI)  # 2 - phi

_ACT_PLAN_IDS = (
    "act1_hook_orientation",
    "act2_classical_families",
    "act3_radical_families",
    "act4_golden_pentagonal",
    "act5_exact_zero_absences",
)


# ---------------------------------------------------------------------------
# Timing, Easing & Resolution-Scaled Helpers
# ---------------------------------------------------------------------------


def _lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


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
    """Alpha-composite an RGBA overlay onto RGB image with optional opacity multiplier."""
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


def _draw_feathered_veil(
    im: Image.Image,
    x_start_720: float = 340.0,
    x_full_720: float = 470.0,
    alpha: int = 172,
) -> None:
    """Apply a smooth horizontal-feathered obsidian veil scaled to target resolution."""
    if alpha <= 2:
        return
    w, h = im.size
    s = w / 1280.0
    x0 = x_start_720 * s
    x1 = x_full_720 * s
    xs = np.arange(w, dtype=np.float32)
    t = np.clip((xs - x0) / max(1.0, x1 - x0), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[..., 0] = BG_RGB[0]
    arr[..., 1] = BG_RGB[1]
    arr[..., 2] = BG_RGB[2]
    arr[..., 3] = (float(alpha) * t[None, :]).astype(np.uint8)
    veil = Image.fromarray(arr, mode="RGBA")
    im.paste(Image.alpha_composite(im.convert("RGBA"), veil).convert("RGB"))


def _draw_scan_beam(
    im: Image.Image,
    x_norm: float,
    *,
    color: tuple[int, int, int] = EXPLORER_CORAL,
    alpha: float = 0.22,
    width_720: float = 76.0,
    x_min_720: float = 400.0,
    x_max_720: float = 1230.0,
) -> None:
    """Draw a crisp subtle vertical absence-audit scan sweep across the ghosted right region."""
    a = clamp01(alpha)
    if a <= 0.01:
        return
    w, h = im.size
    s = w / 1280.0
    xc = _lerp(x_min_720, x_max_720, clamp01(x_norm)) * s
    hw = max(8, int(round(width_720 * 0.5 * s)))
    x0 = max(0, int(math.floor(xc - hw)))
    x1 = min(w, int(math.ceil(xc + hw)))
    if x1 <= x0:
        return
    sh = min(h, _safe_bot_y(w))
    xs = np.arange(x0, x1, dtype=np.float32)
    dist = np.abs(xs - float(xc)) / max(1.0, float(hw))
    fx = np.clip(1.0 - dist, 0.0, 1.0) ** 2.4
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fy = np.minimum(np.clip(ys / 0.14, 0.0, 1.0), np.clip((1.0 - ys) / 0.18, 0.0, 1.0))
    arr = np.zeros((sh, x1 - x0, 4), dtype=np.uint8)
    arr[..., 0] = color[0]
    arr[..., 1] = color[1]
    arr[..., 2] = color[2]
    arr[..., 3] = (255.0 * a * (fy[:, None] * fx[None, :])).astype(np.uint8)
    patch = im.crop((x0, 0, x1, sh)).convert("RGBA")
    im.paste(
        Image.alpha_composite(patch, Image.fromarray(arr, mode="RGBA")).convert("RGB"),
        (x0, 0),
    )


def _draw_left_panel_animated(
    im: Image.Image,
    blocks: list[dict[str, object]],
    block_alphas: list[float],
    *,
    y_top_720: float = 48.0,
) -> None:
    """Scaled frameless left-column element inspector with per-block smooth fade-in."""
    if not blocks:
        return
    vis_a = [clamp01(x) for x in block_alphas]
    max_a = max(vis_a) if vis_a else 0.0
    if max_a <= 0.02:
        return

    w, h = im.size
    scale = w / 1280.0
    safe_y = _safe_bot_y(w) - int(round(2 * scale))
    f_hdr = _load_font(max(18, int(round(32 * scale))), bold=True)
    f_sub = _load_font(max(11, int(round(15 * scale))), bold=True)
    f_lbl = _load_font(max(11, int(round(15 * scale))), bold=True)
    f_val = _load_font(max(20, int(round(38 * scale))), bold=True)
    probe = ImageDraw.Draw(im)

    x_left = int(round(48 * scale))
    math_gap = int(round(10 * scale))
    hdr_gap = int(round(14 * scale))
    fact_row_h = int(round(58 * scale))
    fact_gap = int(round(14 * scale))
    div_gap = int(round(14 * scale))
    block_gap = int(round(16 * scale))
    div_w = int(round(76 * scale))

    max_w = 0.0
    tot_h = 0
    for bi, blk in enumerate(blocks):
        if bi > 0:
            tot_h += block_gap + 1 + block_gap
        lt = str(blk.get("label") or "")
        bb = probe.textbbox((0, 0), lt, font=f_hdr)
        hdr_h = bb[3] - bb[1] + int(round(6 * scale))
        hdr_w = float(bb[2] - bb[0])
        sub = str(blk.get("sub") or "")
        if sub:
            hdr_w += int(round(14 * scale)) + float(probe.textlength(sub, font=f_sub))
        max_w = max(max_w, hdr_w)
        tot_h += hdr_h

        m_imgs: list[Image.Image] = list(blk.get("math_imgs") or [])  # type: ignore[arg-type]
        if m_imgs:
            tot_h += hdr_gap
            for mi, mimg in enumerate(m_imgs):
                max_w = max(max_w, float(mimg.width))
                tot_h += mimg.height + (math_gap if mi < len(m_imgs) - 1 else 0)

        facts: list[tuple[str, str, tuple[int, int, int]]] = list(
            blk.get("facts") or []  # type: ignore[arg-type]
        )
        if facts:
            tot_h += div_gap + 1 + div_gap
            for fi, (fl, fv, _) in enumerate(facts):
                max_w = max(
                    max_w,
                    float(probe.textlength(fl, font=f_lbl)),
                    float(probe.textlength(fv, font=f_val)),
                )
                tot_h += fact_row_h + (fact_gap if fi < len(facts) - 1 else 0)

    y_top = int(round(y_top_720 * scale))
    sc_w = min(w, int(round(x_left + max_w + 68 * scale)))
    sy0 = max(0, y_top - int(round(20 * scale)))
    sy1 = min(safe_y, y_top + tot_h + int(round(24 * scale)))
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
    sc_arr[..., 3] = (232.0 * max_a * (fy_bot[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(sc_arr, mode="RGBA")
    od = ImageDraw.Draw(ov)

    cy = y_top - sy0
    for bi, blk in enumerate(blocks):
        ba = vis_a[bi] if bi < len(vis_a) else max_a
        if bi > 0:
            cy += block_gap
            if ba > 0.02:
                od.line(
                    [(x_left, cy), (x_left + div_w, cy)],
                    fill=(86, 106, 134, int(165 * ba)),
                    width=max(1, int(round(scale))),
                )
            cy += 1 + block_gap

        accent: tuple[int, int, int] = blk.get("accent", EXPLORER_GOLD)  # type: ignore[assignment]
        lt = str(blk.get("label") or "")
        bb = od.textbbox((0, 0), lt, font=f_hdr)
        hdr_h = bb[3] - bb[1] + int(round(6 * scale))
        if ba > 0.02:
            od.text(
                (x_left - bb[0], cy + int(round(2 * scale)) - bb[1]),
                lt,
                fill=(*accent, int(255 * ba)),
                font=f_hdr,
            )
            sub = str(blk.get("sub") or "")
            if sub:
                sb = od.textbbox((0, 0), sub, font=f_sub)
                sh_sub = sb[3] - sb[1]
                sub_x = x_left + (bb[2] - bb[0]) + int(round(14 * scale))
                od.text(
                    (sub_x, cy + (hdr_h - sh_sub) // 2 - sb[1]),
                    sub,
                    fill=(176, 190, 212, int(235 * ba)),
                    font=f_sub,
                )
        cy += hdr_h

        m_imgs = list(blk.get("math_imgs") or [])  # type: ignore[arg-type]
        if m_imgs:
            cy += hdr_gap
            for mi, mimg in enumerate(m_imgs):
                if ba > 0.02 and cy + mimg.height <= sh:
                    if ba < 0.995:
                        mc = mimg.copy()
                        r, g, b, al = mc.split()
                        al = al.point(lambda p, _a=ba: int(p * _a))
                        ov.alpha_composite(Image.merge("RGBA", (r, g, b, al)), (x_left, cy))
                    else:
                        ov.alpha_composite(mimg, (x_left, cy))
                cy += mimg.height + (math_gap if mi < len(m_imgs) - 1 else 0)

        facts = list(blk.get("facts") or [])  # type: ignore[arg-type]
        if facts:
            cy += div_gap
            if ba > 0.02:
                od.line(
                    [(x_left, cy), (x_left + div_w, cy)],
                    fill=(86, 106, 134, int(165 * ba)),
                    width=max(1, int(round(scale))),
                )
            cy += 1 + div_gap
            for fi, (fl, fv, fcol) in enumerate(facts):
                if ba > 0.02 and cy + int(round(46 * scale)) <= sh:
                    od.text((x_left, cy), fl, fill=(176, 190, 212, int(235 * ba)), font=f_lbl)
                    od.text(
                        (x_left, cy + int(round(17 * scale))),
                        fv,
                        fill=(*fcol, int(255 * ba)),
                        font=f_val,
                    )
                cy += fact_row_h + (fact_gap if fi < len(facts) - 1 else 0)

    _paste_rgba(im, ov, 0, sy0)


def _draw_callout_next_ep(im: Image.Image, text: str, kicker: str, alpha: float) -> None:
    """Subtle frameless end-card handoff caption strictly above the bottom 18% safe zone."""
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
    pad_y = int(round(16 * s))
    bw = int(tw + pad_x * 2)
    bh = int(round(68 * s))
    x0 = w - bw - int(round(48 * s))
    y0 = _safe_bot_y(w) - bh - int(round(20 * s))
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
    _paste_rgba(im, ov, x0, y0)


# ---------------------------------------------------------------------------
# Exact Geometry Extraction & SymPy Verification (Executed Once Before Fork)
# ---------------------------------------------------------------------------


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
        # Keep deterministic outer radius point on circle for CCW stroke origin
        circs_info[cid] = {
            "center": (cx_c, cy_c),
            "r": r_c,
            "r_pt": (cx_c + r_c, cy_c),
        }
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

    # Strip SymPy objects before multiprocessing fork so workers carry pure floats/strings
    _verify_map: dict[tuple[str, str, str], float] = {}
    if level == 1:
        _verify_list = [("E", "A", "D", 0.25)]
    else:
        _verify_list = [
            ("C", "V", "Y", 3.0 / 8.0),
            ("A", "D", "B2", 3.0 / 7.0),
            ("A", "B", "B2", 0.25),
            ("A", "I4", "J4", S_15_75),
            ("A", "I4", "U8", 0.5),
            ("A", "P", "Q4", 1.0 / 13.0),
            ("C", "B2", "I6", 4.0 / 13.0),
            ("E", "C", "N3", 1.0 / 3.0),
            ("A", "A7", "S8", 0.20),
            ("E", "K4", "V5", 1.0 / (2.0 + PHI)),
        ]
    for vp, vq, vr, exp_s in _verify_list:
        p, q, r = sym_pts[vp], sym_pts[vq], sym_pts[vr]
        dot = sp.simplify((q.x - p.x) * (r.x - p.x) + (q.y - p.y) * (r.y - p.y))
        if dot != 0:
            raise ValueError(f"Triangle {vp}-{vq}-{vr} not right at {vp}: dot={dot}")
        q1 = float(((q.x - p.x) ** 2 + (q.y - p.y) ** 2).evalf())
        q2 = float(((r.x - p.x) ** 2 + (r.y - p.y) ** 2).evalf())
        s_val = min(q1, q2) / (q1 + q2)
        if abs(s_val - exp_s) > 1e-6:
            raise ValueError(f"Spread mismatch for {vp}-{vq}-{vr}: {s_val} vs {exp_s}")
        _verify_map[(vp, vq, vr)] = s_val

    return {
        "pts_xy": pts_xy,
        "lines": lines_info,
        "circles": circs_info,
        "tris": tris,
        "n_distinct_spreads": len(spread_keys),
    }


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
        ("Kepler", S_KEPLER_MIN),
    ]
    for name, sv in absent:
        cnt = int(np.sum(np.abs(s_fold - sv) < 1e-9))
        if cnt != 0:
            raise ValueError(f"Unexpected L3 hit for {name}: {cnt}")
    return len(lsigs)


def _pack_segs(
    segs: list[tuple[tuple[float, float], tuple[float, float]]],
) -> dict[str, np.ndarray]:
    """Pack segment list into contiguous float64/float32 arrays for ``accum_segments``."""
    if not segs:
        empty64 = np.zeros(0, dtype=np.float64)
        return {
            "x0": empty64,
            "y0": empty64,
            "x1": empty64,
            "y1": empty64,
            "wt": np.zeros(0, dtype=np.float32),
            "r": empty64,
        }
    x0 = np.ascontiguousarray([s[0][0] for s in segs], dtype=np.float64)
    y0 = np.ascontiguousarray([s[0][1] for s in segs], dtype=np.float64)
    x1 = np.ascontiguousarray([s[1][0] for s in segs], dtype=np.float64)
    y1 = np.ascontiguousarray([s[1][1] for s in segs], dtype=np.float64)
    mx = 0.5 * (x0 + x1)
    my = 0.5 * (y0 + y1)
    r = np.hypot(mx, my)
    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "wt": np.ones(len(segs), dtype=np.float32),
        "r": r,
    }


def _build_thales_hook_cache(l2: dict[str, object]) -> dict[str, object]:
    """Pre-classify all 1,248 real L2 Thales legs and unique diameters for fast HDR animation."""
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    tris: list[tuple[str, str, str, float, str | None]] = l2["tris"]  # type: ignore[assignment]
    thales_tris = [t for t in tris if t[4] is not None]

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
        elif abs(s_val - S_15_75) < 1e-6 or abs(s_val - 3.0 / 8.0) < 1e-6:
            cyan_segs.append((p, q))
            cyan_segs.append((p, r))
        else:
            base_segs.append((p, q))
            base_segs.append((p, r))
    diam_segs = [(pts_xy[a], pts_xy[b]) for a, b in sorted(diam_set)]

    return {
        "base": _pack_segs(base_segs),
        "cyan": _pack_segs(cyan_segs),
        "diam": _pack_segs(diam_segs),
        "gold": _pack_segs(gold_segs),
        "n_thales": len(thales_tris),
    }


def _build_family_echoes(
    l2: dict[str, object],
    targets: dict[str, float],
    max_per_fam: int = 16,
) -> dict[str, list[tuple[str, str, str]]]:
    """Pre-select evenly distributed real L2 sibling triangles for subtle motion echoes."""
    tris: list[tuple[str, str, str, float, str | None]] = l2["tris"]  # type: ignore[assignment]
    out: dict[str, list[tuple[str, str, str]]] = {}
    for key, s_target in targets.items():
        matches = [(vp, vq, vr) for vp, vq, vr, sv, _ in tris if abs(sv - s_target) < 1e-6]
        if len(matches) <= max_per_fam:
            out[key] = matches
        else:
            step = max(1, len(matches) // max_per_fam)
            out[key] = matches[::step][:max_per_fam]
    return out


def _precache_mathjax(scale: float) -> dict[str, Image.Image]:
    """Pre-render all MathJax RGBA assets once on main process at target resolution scale."""
    halo_sm = max(1, int(round(2 * scale)))
    halo_lg = max(2, int(round(5 * scale)))

    def _rj(
        tex: str,
        ex_720: float,
        color: tuple[int, int, int] = EXPLORER_WHITE,
        *,
        halo_px: int = halo_sm,
    ) -> Image.Image:
        return render_mathjax_rgba(
            tex,
            ex_px=ex_720 * scale,
            color=color,
            display=False,
            halo_px=halo_px,
            halo_color=BG_RGB,
        )

    return {
        "l1_eq": _rj(r"1 : \sqrt{3} : 2, \quad s = \frac{1}{4}", 13.0, EXPLORER_GOLD, halo_px=0),
        "c30_r": _rj(r"1 : \sqrt{3} : 2", 14.0, EXPLORER_WHITE),
        "c30_s": _rj(r"s = \frac{1}{4}", 14.0, EXPLORER_GOLD),
        "c15_r": _rj(r"1 : (2 + \sqrt{3}) : (\sqrt{6} + \sqrt{2})", 12.5, EXPLORER_WHITE),
        "c15_s": _rj(r"s = \frac{2 - \sqrt{3}}{4}", 14.0, EXPLORER_LINE),
        "c45_r": _rj(r"1 : 1 : \sqrt{2}", 15.5, EXPLORER_WHITE),
        "c45_q": _rj(r"Q = (2+\sqrt{3},\, 2+\sqrt{3},\, 4+2\sqrt{3})", 11.5, EXPLORER_TEAL),
        "c45_s": _rj(r"s = \frac{1}{2}", 15.0, EXPLORER_GOLD),
        "eis_r": _rj(r"\sqrt{3} : 2 : \sqrt{7}", 15.5, EXPLORER_WHITE),
        "eis_q": _rj(r"Q = (3,\, 4,\, 7)", 13.5, EXPLORER_TEAL),
        "eis_s": _rj(r"s = \frac{3}{7}", 15.0, EXPLORER_GOLD),
        "eis_e_2": _rj(r"2", 13.5, EXPLORER_GOLD, halo_px=halo_lg),
        "eis_e_r3": _rj(r"\sqrt{3}", 13.5, EXPLORER_GOLD, halo_px=halo_lg),
        "eis_e_r7": _rj(r"\sqrt{7}", 13.5, EXPLORER_LINE, halo_px=halo_lg),
        "s13a_r": _rj(r"1 : 2\sqrt{3} : \sqrt{13}", 13.5, EXPLORER_WHITE),
        "s13a_s": _rj(r"s = \frac{1}{13}", 14.0, EXPLORER_GOLD),
        "s13b_r": _rj(r"2 : 3 : \sqrt{13}", 13.5, EXPLORER_WHITE),
        "s13b_s": _rj(r"s = \frac{4}{13}", 14.0, EXPLORER_LINE),
        "tw_r": _rj(r"\sqrt{3} : \sqrt{5} : 2\sqrt{2}", 13.5, EXPLORER_WHITE),
        "tw_s": _rj(r"s = \frac{3}{8}", 14.0, EXPLORER_LINE),
        "cb_r": _rj(r"1 : \sqrt{2} : \sqrt{3}", 13.5, EXPLORER_WHITE),
        "cb_s": _rj(r"s = \frac{1}{3}", 14.0, EXPLORER_GOLD),
        "g_r": _rj(r"1 : 2 : \sqrt{5}", 15.5, EXPLORER_WHITE),
        "g_s": _rj(r"s = \frac{1}{5}", 15.0, EXPLORER_GOLD),
        "g_phi": _rj(r"\varphi = \frac{1 + \sqrt{5}}{2}", 13.5, EXPLORER_AMBER),
        "g_e_1": _rj(r"1", 13.0, EXPLORER_GOLD, halo_px=halo_lg),
        "g_e_2": _rj(r"2", 13.0, EXPLORER_GOLD, halo_px=halo_lg),
        "g_e_r5": _rj(r"\sqrt{5}", 13.0, EXPLORER_AMBER, halo_px=halo_lg),
        "ph_r": _rj(r"1 : \varphi : \sqrt{2 + \varphi}", 14.5, EXPLORER_WHITE),
        "ph_s": _rj(r"s = \frac{1}{2 + \varphi} = \frac{5 - \sqrt{5}}{10}", 12.5, EXPLORER_GOLD),
        "ph_e_1": _rj(r"1", 13.0, EXPLORER_GOLD, halo_px=halo_lg),
        "ph_e_phi": _rj(r"\varphi", 13.5, EXPLORER_GOLD, halo_px=halo_lg),
        "ph_e_hyp": _rj(r"\sqrt{2+\varphi}", 12.5, EXPLORER_TEAL, halo_px=halo_lg),
        # Absent target equation plates (larger halo for clean separation over L2 ghost)
        "t345_r": _rj(r"3 : 4 : 5", 14.5, EXPLORER_WHITE, halo_px=halo_lg),
        "t345_s": _rj(r"s = \frac{9}{25}", 13.3, EXPLORER_CORAL, halo_px=halo_lg),
        "t512_r": _rj(r"5 : 12 : 13", 14.5, EXPLORER_WHITE, halo_px=halo_lg),
        "t512_s": _rj(r"s = \frac{25}{169}", 13.3, EXPLORER_CORAL, halo_px=halo_lg),
        "t724_r": _rj(r"7 : 24 : 25", 14.5, EXPLORER_WHITE, halo_px=halo_lg),
        "t724_s": _rj(r"s = \frac{49}{625}", 13.3, EXPLORER_CORAL, halo_px=halo_lg),
        "t815_r": _rj(r"8 : 15 : 17", 14.5, EXPLORER_WHITE, halo_px=halo_lg),
        "t815_s": _rj(r"s = \frac{64}{289}", 13.3, EXPLORER_CORAL, halo_px=halo_lg),
        "t17_r": _rj(r"1 : 4 : \sqrt{17}", 14.5, EXPLORER_WHITE, halo_px=halo_lg),
        "t17_s": _rj(r"s = \frac{1}{17}", 13.3, EXPLORER_CORAL, halo_px=halo_lg),
        "tkep_r": _rj(r"1 : \sqrt{\varphi} : \varphi", 14.5, EXPLORER_WHITE, halo_px=halo_lg),
        "tkep_s": _rj(
            r"s = \frac{1}{\varphi^2} = 2 - \varphi", 13.3, EXPLORER_CORAL, halo_px=halo_lg
        ),
    }


# ---------------------------------------------------------------------------
# Worker State
# ---------------------------------------------------------------------------

_W: dict[str, object] = {}


def _init_worker(
    w: int,
    h: int,
    l1: dict[str, object],
    l2: dict[str, object],
    thales_cache: dict[str, object],
    echoes: dict[str, list[tuple[str, str, str]]],
    mj: dict[str, Image.Image],
    n_l3_lines: int,
) -> None:
    if _W:
        return
    _W.update(
        {
            "w": w,
            "h": h,
            "s": w / 1280.0,
            "l1": l1,
            "l2": l2,
            "thales": thales_cache,
            "echoes": echoes,
            "mj": mj,
            "n_l3": n_l3_lines,
        }
    )


# ---------------------------------------------------------------------------
# Geometry Drawing Primitives (Resolution-Scaled 2x-Supersampled Explorer)
# ---------------------------------------------------------------------------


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
    highlight_circles: dict[str, tuple[tuple[int, int, int], int, float, float]] | None = None,
    show_seeds: bool = True,
) -> None:
    """Render quiet architectural dark-gray background curves and points.

    ``highlight_circles`` maps ``cid -> (color, alpha, width_px, ccw_progress)``.
    """
    lines: dict[str, dict[str, object]] = data["lines"]  # type: ignore[assignment]
    circs: dict[str, dict[str, object]] = data["circles"]  # type: ignore[assignment]
    pts_xy: dict[str, tuple[float, float]] = data["pts_xy"]  # type: ignore[assignment]

    if line_alpha > 2:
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
        elif circ_alpha > 2:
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
        for cid, (col, al, wd, prog) in highlight_circles.items():
            ci = circs[cid]
            if prog >= 0.995:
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
            elif prog > 0.005:
                cv.draw_ccw_circle(
                    ci["center"],  # type: ignore[arg-type]
                    ci["r_pt"],  # type: ignore[arg-type]
                    prog,
                    cx,
                    cy,
                    half_x,
                    color=col,
                    alpha=al,
                    width_px=wd,
                    tip_glow=True,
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


def _draw_echo_triangles(
    cv: ExplorerCanvas,
    pts_xy: dict[str, tuple[float, float]],
    tris: list[tuple[str, str, str]],
    cx: float,
    cy: float,
    half_x: float,
    *,
    color: tuple[int, int, int],
    u_phase: float,
    alpha_max: int = 16,
    width_px: float = 0.80,
) -> None:
    """Softly pulse real sibling triangles across the L2 lattice."""
    if not tris or u_phase <= 0.0 or alpha_max <= 2:
        return
    n = len(tris)
    for i, (vp, vq, vr) in enumerate(tris):
        ph = (u_phase * 1.4 - i / max(1, n)) % 1.0
        env = math.sin(math.pi * clamp01(ph * 1.25)) ** 2 if ph < 0.8 else 0.0
        al = int(round(alpha_max * env))
        if al <= 2:
            continue
        p, q, r = pts_xy[vp], pts_xy[vq], pts_xy[vr]
        cv.draw_segment(p, q, cx, cy, half_x, color=color, alpha=al, width_px=width_px)
        cv.draw_segment(p, r, cx, cy, half_x, color=color, alpha=al, width_px=width_px)
        cv.draw_segment(q, r, cx, cy, half_x, color=color, alpha=int(al * 0.72), width_px=width_px)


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
    if alpha <= 2:
        return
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


def _draw_equal_tick(
    cv: ExplorerCanvas,
    a: tuple[float, float],
    b: tuple[float, float],
    cx: float,
    cy: float,
    half_x: float,
    *,
    color: tuple[int, int, int] = EXPLORER_GOLD,
    alpha: int = 235,
    tick_px: float = 7.5,
) -> None:
    """Draw a crisp perpendicular congruence tick mark at the midpoint of segment ``ab``."""
    if alpha <= 2:
        return
    sa = cv.to_px(a[0], a[1], cx, cy, half_x)
    sb = cv.to_px(b[0], b[1], cx, cy, half_x)
    dx, dy = sb[0] - sa[0], sb[1] - sa[1]
    ln = math.hypot(dx, dy)
    if ln < 8.0:
        return
    nx, ny = -dy / ln, dx / ln
    mx, my = 0.5 * (sa[0] + sb[0]), 0.5 * (sa[1] + sb[1])
    tk = tick_px * cv.scale
    wd = max(1, int(round(1.9 * cv.scale)))
    cv.d.line(
        [(mx - nx * tk, my - ny * tk), (mx + nx * tk, my + ny * tk)],
        fill=(*color, alpha),
        width=wd,
    )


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
    progress: float = 1.0,
) -> None:
    """Draw an animated real right triangle with right angle at ``vp``."""
    u = clamp01(progress)
    if u <= 0.004:
        return
    p, q, r = pts_xy[vp], pts_xy[vq], pts_xy[vr]
    u_leg1 = clamp01(u / 0.36)
    u_leg2 = clamp01((u - 0.16) / 0.36)
    u_hyp = clamp01((u - 0.38) / 0.38)
    u_fill = smoothstep((u - 0.52) / 0.34)
    u_sq = smoothstep((u - 0.62) / 0.25)

    if highlight_hyp_diameter and u_hyp > 0.01:
        cv.draw_highlight_segment(
            q,
            r,
            cx,
            cy,
            half_x,
            color=EXPLORER_SELECT,
            bar_alpha=int(125 * smoothstep(u_hyp)),
            ring_alpha=int(215 * smoothstep(u_hyp)),
            width_px=6.2,
            marker_radius_px=8.0,
            progress=u_hyp,
        )
    if fill_alpha > 0 and u_fill > 0.01:
        fill_ov = Image.new("RGBA", (cv.sw, cv.sh), (0, 0, 0, 0))
        fd = ImageDraw.Draw(fill_ov, "RGBA")
        spts = [cv.to_px(vx, vy, cx, cy, half_x) for vx, vy in (p, q, r)]
        fd.polygon(spts, fill=(*leg_color, int(round(fill_alpha * u_fill))))
        cv.img.alpha_composite(fill_ov)
    hc = hyp_color if hyp_color is not None else leg_color
    if u_hyp > 0.005:
        cv.draw_segment(q, r, cx, cy, half_x, color=hc, alpha=235, width_px=hyp_w, progress=u_hyp)
    if u_leg1 > 0.005:
        cv.draw_segment(
            p, q, cx, cy, half_x, color=leg_color, alpha=250, width_px=leg_w, progress=u_leg1
        )
    if u_leg2 > 0.005:
        cv.draw_segment(
            p, r, cx, cy, half_x, color=leg_color, alpha=250, width_px=leg_w, progress=u_leg2
        )
    if u_sq > 0.01:
        _draw_right_angle_square(
            cv,
            p,
            q,
            r,
            cx,
            cy,
            half_x,
            color=leg_color,
            size_px=sq_px,
            alpha=int(round(238 * u_sq)),
        )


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
    alpha: float = 1.0,
) -> None:
    """Draw Layer-4 points and Layer-5 upright sans-serif Explorer labels."""
    ia = int(round(255 * clamp01(alpha)))
    if ia <= 2:
        return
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
            alpha=ia,
            is_seed=is_seed,
        )
    for vid, off, col_override in labels:
        vx, vy = pts_xy[vid]
        col = (
            col_override
            if col_override is not None
            else (EXPLORER_SEED if vid in ("A", "B") else EXPLORER_WHITE)
        )
        cv.draw_label(
            vx, vy, vid, cx, cy, half_x, offset_px=off, size_px=size_px, color=col, alpha=ia
        )


def _place_edge_math_label(
    im: Image.Image,
    badge: Image.Image,
    a: tuple[float, float],
    b: tuple[float, float],
    opp: tuple[float, float],
    cx: float,
    cy: float,
    half_x: float,
    *,
    offset_720: float = 20.0,
    alpha: float = 1.0,
) -> None:
    """Place a MathJax side-ratio badge strictly outward from triangle edge ``ab``."""
    al = clamp01(alpha)
    if al <= 0.02:
        return
    w, h = im.size
    s = w / 1280.0
    sc = (w * 0.5) / half_x
    sax, say = w * 0.5 + (a[0] - cx) * sc, h * 0.5 - (a[1] - cy) * sc
    sbx, sby = w * 0.5 + (b[0] - cx) * sc, h * 0.5 - (b[1] - cy) * sc
    sox, soy = w * 0.5 + (opp[0] - cx) * sc, h * 0.5 - (opp[1] - cy) * sc
    mx, my = 0.5 * (sax + sbx), 0.5 * (say + sby)
    dx, dy = sbx - sax, sby - say
    ln = math.hypot(dx, dy)
    if ln < 1e-6:
        return
    nx, ny = -dy / ln, dx / ln
    # Flip normal away from opposite vertex ``opp``
    if (sox - mx) * nx + (soy - my) * ny > 0:
        nx, ny = -nx, -ny
    off = offset_720 * s
    px = int(round(mx + nx * off - badge.width * 0.5))
    py = int(round(my + ny * off - badge.height * 0.5))
    py = min(py, _safe_bot_y(w) - badge.height - int(round(4 * s)))
    _paste_rgba(im, badge, px, py, alpha=al)


def _draw_dashed_line_progress_px(
    d: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: tuple[int, int, int, int],
    *,
    width: int = 3,
    dash: float = 14.0,
    gap: float = 9.0,
    progress: float = 1.0,
) -> None:
    """Draw a crisp dashed line segment with progressive trace ``progress in [0, 1]``."""
    u = clamp01(progress)
    if u <= 0.005:
        return
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    limit = dist * u
    pos = 0.0
    while pos < limit:
        end = min(limit, pos + dash)
        a = (p1[0] + ux * pos, p1[1] + uy * pos)
        b = (p1[0] + ux * end, p1[1] + uy * end)
        d.line([a, b], fill=color, width=width)
        pos += dash + gap


def _draw_dashed_target_triangle(
    im: Image.Image,
    x_right_720: float,
    y_bot_720: float,
    leg_horiz_720: float,
    leg_vert_720: float,
    *,
    ratio_img: Image.Image,
    spread_img: Image.Image,
    title_text: str = "",
    right_angle_left: bool = True,
    color: tuple[int, int, int] = EXPLORER_CORAL,
    title_px_720: float = 15.0,
    progress: float = 1.0,
) -> None:
    """Resolution-scaled exact-proportion dashed coral target silhouette + MathJax label."""
    u = clamp01(progress)
    if u <= 0.01:
        return
    w, h = im.size
    s = w / 1280.0
    ss = 2
    sf = s * ss

    xr = x_right_720 * sf
    yb = y_bot_720 * sf
    lh_px = leg_horiz_720 * sf
    lv_px = leg_vert_720 * sf

    if right_angle_left:
        p0 = (xr, yb)
        p1 = (xr + lh_px, yb)
        p2 = (xr, yb - lv_px)
        sq = min(14.0 * sf, lh_px * 0.25, lv_px * 0.25)
        sq_pts = [(p0[0] + sq, p0[1]), (p0[0] + sq, p0[1] - sq), (p0[0], p0[1] - sq)]
    else:
        p0 = (xr + lh_px, yb)
        p1 = (xr, yb)
        p2 = (xr + lh_px, yb - lv_px)
        sq = min(14.0 * sf, lh_px * 0.25, lv_px * 0.25)
        sq_pts = [(p0[0] - sq, p0[1]), (p0[0] - sq, p0[1] - sq), (p0[0], p0[1] - sq)]

    ov = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")

    u_fill = smoothstep((u - 0.55) / 0.35)
    if u_fill > 0.01:
        od.polygon([p0, p1, p2], fill=(*color, int(round(28 * u_fill))))

    edges = ((p0, p1), (p1, p2), (p2, p0))
    wd = max(2, int(round(4.0 * s)))
    dash_px = 14.0 * sf
    gap_px = 9.0 * sf
    for idx, (a_pt, b_pt) in enumerate(edges):
        eu = clamp01(u * 3.0 - idx)
        if eu > 0.005:
            _draw_dashed_line_progress_px(
                od,
                a_pt,
                b_pt,
                (*color, 238),
                width=wd,
                dash=dash_px,
                gap=gap_px,
                progress=eu,
            )

    u_sq = smoothstep((u - 0.65) / 0.25)
    if u_sq > 0.01:
        od.line(sq_pts, fill=(*color, int(round(228 * u_sq))), width=max(2, int(round(3.0 * s))))

    r_out = 6.5 * sf
    r_in = 4.0 * sf
    for idx, (vx, vy) in enumerate((p0, p1, p2)):
        vu = smoothstep((u * 3.0 - idx + 0.15) / 0.25)
        if vu > 0.01:
            al = int(round(240 * vu))
            od.ellipse([vx - r_out, vy - r_out, vx + r_out, vy + r_out], fill=(*BG_RGB, al))
            od.ellipse([vx - r_in, vy - r_in, vx + r_in, vy + r_in], fill=(*color, al))

    ov_1x = ov.resize((w, h), Image.Resampling.LANCZOS)
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov_1x).convert("RGB"))

    txt_a = smoothstep((u - 0.35) / 0.35)
    if txt_a <= 0.02:
        return
    tx = int(round(x_right_720 * s))
    ty = int(round((y_bot_720 + 10.0) * s))
    eq_y = ty
    if title_text:
        f_t = _load_font(max(11, int(round(title_px_720 * s))), bold=True)
        tw_ov = Image.new("RGBA", (w, min(h, _safe_bot_y(w))), (0, 0, 0, 0))
        td = ImageDraw.Draw(tw_ov)
        ia = int(round(255 * txt_a))
        td.text(
            (tx, ty),
            title_text,
            fill=(*color, ia),
            font=f_t,
            stroke_width=max(1, int(round(3 * s))),
            stroke_fill=(*BG_RGB, ia),
        )
        _paste_rgba(im, tw_ov, 0, 0)
        eq_y = ty + int(round((title_px_720 + 8.0) * s))

    _paste_rgba(im, ratio_img, tx - int(round(2 * s)), eq_y, alpha=txt_a)
    sx = tx - int(round(2 * s)) + ratio_img.width + int(round(16 * s))
    sy = eq_y + (ratio_img.height - spread_img.height) // 2
    _paste_rgba(im, spread_img, sx, sy, alpha=txt_a)


# ---------------------------------------------------------------------------
# Act Frame Renderers (All True Frame-by-Frame, 100% Locked to timeline.json)
# ---------------------------------------------------------------------------


def _accum_radial(
    pack: dict[str, np.ndarray],
    w: int,
    h: int,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    r_cut: float,
    wt_scale: float = 1.0,
) -> np.ndarray:
    buf = np.zeros((h, w), dtype=np.float32)
    x0 = pack["x0"]
    if len(x0) == 0 or wt_scale <= 0.005:
        return buf
    rm = pack["r"]
    if r_cut < 99.0:
        mask = rm <= r_cut
        if not np.any(mask):
            return buf
        x0_s = np.ascontiguousarray(x0[mask])
        y0_s = np.ascontiguousarray(pack["y0"][mask])
        x1_s = np.ascontiguousarray(pack["x1"][mask])
        y1_s = np.ascontiguousarray(pack["y1"][mask])
        wt_s = np.ascontiguousarray(pack["wt"][mask] * float(wt_scale))
    else:
        x0_s = x0
        y0_s = pack["y0"]
        x1_s = pack["x1"]
        y1_s = pack["y1"]
        wt_s = pack["wt"] if abs(wt_scale - 1.0) < 1e-4 else (pack["wt"] * float(wt_scale))
    accum_segments(
        buf, x0_s, y0_s, x1_s, y1_s, wt_s, xmin=cx - hx, xmax=cx + hx, ymin=cy - hy, ymax=cy + hy
    )
    return buf


def _tone_hdr(buf: np.ndarray, gain: float, gamma: float) -> np.ndarray:
    nz = buf[buf > 0]
    if nz.size == 0:
        return np.zeros_like(buf)
    hi = max(1.0, float(np.percentile(nz, 99.4)))
    v = np.clip(np.log1p(buf * (gain / hi)) / math.log1p(gain * 1.4), 0.0, 1.0)
    return v**gamma


def _render_kf01_hook(u: float) -> Image.Image:
    """100% ZERO-TEXT full-bleed HDR Thales constellation with radial & CCW motion."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    th: dict[str, object] = _W["thales"]  # type: ignore[assignment]

    hx = _lerp(5.58, 4.92, smoothstep(u))
    hy = hx * h / w
    cx, cy = 0.0, 0.0

    # Progressive radial blossom of all 1,248 real Thales legs (complete before u = 0.52)
    r_base = _lerp(0.6, 5.4, smoothstep(u / 0.44))
    r_cyan = _lerp(0.3, 5.4, smoothstep((u - 0.08) / 0.42))
    r_gold = _lerp(0.1, 5.4, smoothstep((u - 0.16) / 0.42))
    shimmer = 0.92 + 0.10 * math.sin(u * math.pi * 4.0)

    # Boost slightly at QHD so 1px accum_segments lines stay equally luminous
    res_boost = 1.38 if w >= 2000 else 1.0
    b_base = _accum_radial(
        th["base"],  # type: ignore[arg-type]
        w,
        h,
        cx,
        cy,
        hx,
        hy,
        r_base,
        wt_scale=res_boost * smoothstep(u / 0.24),
    )
    b_cyan = (
        _accum_radial(
            th["cyan"],  # type: ignore[arg-type]
            w,
            h,
            cx,
            cy,
            hx,
            hy,
            r_cyan,
            wt_scale=res_boost * smoothstep((u - 0.06) / 0.24),
        )
        + _accum_radial(
            th["diam"],  # type: ignore[arg-type]
            w,
            h,
            cx,
            cy,
            hx,
            hy,
            r_cyan,
            wt_scale=0.68 * res_boost * smoothstep((u - 0.10) / 0.26),
        )
    )
    b_gold = _accum_radial(
        th["gold"],  # type: ignore[arg-type]
        w,
        h,
        cx,
        cy,
        hx,
        hy,
        r_gold,
        wt_scale=res_boost * shimmer * smoothstep((u - 0.14) / 0.24),
    )

    vb = _tone_hdr(b_base, 4.4 * res_boost, 1.44)
    vc = _tone_hdr(b_cyan, 6.2 * res_boost, 1.28)
    vg = _tone_hdr(b_gold, 6.6 * res_boost, 1.24)

    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + vb * 62.0 + vc * 54.0 + vg * 242.0
    rgb[:, :, 1] = BG_RGB[1] + vb * 102.0 + vc * 194.0 + vg * 196.0
    rgb[:, :, 2] = BG_RGB[2] + vb * 168.0 + vc * 244.0 + vg * 94.0
    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    # Crisp 2x vector layer: quiet L2 lines, sweeping CCW magenta circles, refined points
    cv = ExplorerCanvas(w, h, ss=2, transparent=True)
    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=int(36 * smoothstep(u / 0.28)),
        circ_alpha=0,
        pt_alpha=0,
        line_w=0.85,
        show_seeds=False,
    )
    circs: dict[str, dict[str, object]] = l2["circles"]  # type: ignore[assignment]
    c_items = sorted(circs.items(), key=lambda kv: float(kv[1]["r"]))  # type: ignore[arg-type]
    n_c = len(c_items)
    for i, (_, ci) in enumerate(c_items):
        cu = smoothstep((u - 0.04 - 0.26 * (i / max(1, n_c))) / 0.20)
        if cu >= 0.995:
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
        elif cu > 0.005:
            cv.draw_ccw_circle(
                ci["center"],  # type: ignore[arg-type]
                ci["r_pt"],  # type: ignore[arg-type]
                cu,
                cx,
                cy,
                hx,
                color=EXPLORER_CIRCLE,
                alpha=186,
                width_px=1.45,
                tip_glow=True,
            )

    pt_a = int(round(245 * smoothstep((u - 0.08) / 0.22)))
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    if pt_a > 2:
        for pid, (px, py) in pts_xy.items():
            if pid in ("A", "B"):
                continue
            cv.draw_point(px, py, cx, cy, hx, radius_px=2.1, ring_px=1.15, alpha=pt_a)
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
    # ZERO text anywhere on KF 01!
    return Image.alpha_composite(base.convert("RGBA"), cv.finish()).convert("RGB")


def _render_kf02_l1(u: float, dur: float) -> Image.Image:
    """Real Level-1 orientation: all 4 Thales 30-60-90 triads, spotlighting E-A-D."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l1: dict[str, object] = _W["l1"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    cx = -0.82
    cy = _lerp(-0.20, -0.14, smoothstep(u))
    hx = _lerp(3.40, 3.06, smoothstep(u))
    pts_xy: dict[str, tuple[float, float]] = l1["pts_xy"]  # type: ignore[assignment]
    circs: dict[str, dict[str, object]] = l1["circles"]  # type: ignore[assignment]
    lines: dict[str, dict[str, object]] = l1["lines"]  # type: ignore[assignment]

    cv = ExplorerCanvas(w, h, ss=2)
    t_line = smoothstep(u / 0.14)
    for li in lines.values():
        cv.draw_ray_line(
            li["p1"],  # type: ignore[arg-type]
            li["p2"],  # type: ignore[arg-type]
            t_line,
            cx,
            cy,
            hx,
            color=GRAY_LINE,
            alpha=155,
            width_px=1.5,
            tip_glow=t_line < 0.99,
        )

    c_ab = smoothstep((u - 0.06) / 0.18)
    c_ba = smoothstep((u - 0.12) / 0.18)
    for cid, prog, al, wd in (("( A B )", c_ab, 125, 1.8), ("( B A )", c_ba, 238, 2.35)):
        ci = circs[cid]
        if prog >= 0.995:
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
        elif prog > 0.005:
            cv.draw_ccw_circle(
                ci["center"],  # type: ignore[arg-type]
                ci["r_pt"],  # type: ignore[arg-type]
                prog,
                cx,
                cy,
                hx,
                color=EXPLORER_CIRCLE,
                alpha=al,
                width_px=wd,
            )

    # Gently pulse/reveal the 3 sibling Thales triads
    tri_other = (("E", "B", "C"), ("F", "A", "D"), ("F", "B", "C"))
    ghost_ov = Image.new("RGBA", (cv.sw, cv.sh), (0, 0, 0, 0))
    gd = ImageDraw.Draw(ghost_ov, "RGBA")
    for idx, (vp, vq, vr) in enumerate(tri_other):
        gu = smoothstep((u - 0.22 - idx * 0.08) / 0.16)
        if gu <= 0.01:
            continue
        pulse = 0.85 + 0.35 * math.sin((u * 3.2 - idx * 0.9) * math.pi)
        spts = [cv.to_px(*pts_xy[v], cx, cy, hx) for v in (vp, vq, vr)]
        gd.polygon(spts, fill=(*EXPLORER_TEAL, int(round(20 * gu * pulse))))
    cv.img.alpha_composite(ghost_ov)
    for idx, (vp, vq, vr) in enumerate(tri_other):
        gu = smoothstep((u - 0.22 - idx * 0.08) / 0.16)
        if gu <= 0.01:
            continue
        cv.draw_segment(
            pts_xy[vp],
            pts_xy[vq],
            cx,
            cy,
            hx,
            color=EXPLORER_TEAL,
            alpha=int(110 * gu),
            width_px=1.25,
            progress=gu,
        )
        cv.draw_segment(
            pts_xy[vp],
            pts_xy[vr],
            cx,
            cy,
            hx,
            color=EXPLORER_TEAL,
            alpha=int(110 * gu),
            width_px=1.25,
            progress=gu,
        )

    # Spotlight E-A-D (right angle at E, diameter A D on ( B A ))
    u_ead = smoothstep((u - 0.32) / 0.24)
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
        progress=u_ead,
    )

    # Seeds A, B immediate; constructed C, D, E, F spark on circle completion
    for sid, off in (("A", (-19, -22)), ("B", (18, -22))):
        vx, vy = pts_xy[sid]
        cv.draw_point(vx, vy, cx, cy, hx, radius_px=4.9, ring_px=SEED_RING_720 + 0.3, is_seed=True)
        cv.draw_label(vx, vy, sid, cx, cy, hx, offset_px=off, size_px=21.0, color=EXPLORER_SEED)

    for vid, off, t0_u, col in (
        ("C", (-22, -22), 0.18, EXPLORER_WHITE),
        ("D", (22, -22), 0.22, EXPLORER_WHITE),
        ("E", (0, 22), 0.24, EXPLORER_GOLD),
        ("F", (0, -25), 0.24, EXPLORER_WHITE),
    ):
        age = (u - t0_u) * dur
        if age >= 0.0:
            vx, vy = pts_xy[vid]
            cv.draw_spark_or_point(
                vx, vy, age, cx, cy, hx, radius_px=4.2, ring_px=PT_RING_720 + 0.3
            )
            cv.draw_label(
                vx,
                vy,
                vid,
                cx,
                cy,
                hx,
                offset_px=off,
                size_px=21.0,
                color=col if (vid != "E" or u_ead > 0.3) else EXPLORER_WHITE,
                alpha=int(255 * smoothstep(age / 0.35)),
            )

    im = cv.finish()
    hud_a = smoothstep(u / 0.14)
    draw_tv_overlay(
        im,
        title="Four Thales Triads",
        kicker="LEVEL 1  ·  ORIENTATION",
        title_alpha=hud_a,
    )
    draw_left_tally(
        im,
        points=6,
        lines=1,
        circles=2,
        alpha=smoothstep((u - 0.06) / 0.16),
        y_top_720=120,
        extras=[
            ("THALES", "4", EXPLORER_LINE),
            ("SPREADS", "1", EXPLORER_GOLD),
        ],
        math_extra=("E-A-D  ·  30°–60°–90°", mj["l1_eq"]),
    )
    return im


def _render_kf03_l2_orientation(u: float) -> Image.Image:
    """Real Level-2 orientation: 7,332 right triangles across 448 distinct spreads."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]

    cx = _lerp(-1.90, -1.70, smoothstep(u))
    cy = 0.0
    hx = _lerp(6.82, 6.20, smoothstep(u))
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    tris: list[tuple[str, str, str, float, str | None]] = l2["tris"]  # type: ignore[assignment]
    thales_tris = [t for t in tris if t[4] is not None]
    free_tris = [t for t in tris if t[4] is None]
    n_spreads = int(l2["n_distinct_spreads"])  # type: ignore[arg-type]

    cv = ExplorerCanvas(w, h, ss=2)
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

    # Progressive amber wave of free-standing triangles
    u_free = smoothstep((u - 0.14) / 0.34)
    if u_free > 0.01:
        sub_free = free_tris[::20]
        lim_f = int(math.ceil(len(sub_free) * u_free))
        for vp, vq, vr, _, _ in sub_free[:lim_f]:
            cv.draw_segment(
                pts_xy[vp], pts_xy[vq], cx, cy, hx, color=EXPLORER_AMBER, alpha=20, width_px=0.80
            )
            cv.draw_segment(
                pts_xy[vp], pts_xy[vr], cx, cy, hx, color=EXPLORER_AMBER, alpha=20, width_px=0.80
            )

    # Progressive cyan Thales diameters
    u_diam = smoothstep((u - 0.06) / 0.30)
    if u_diam > 0.01:
        diameters = sorted({(t[1], t[2]) if t[1] < t[2] else (t[2], t[1]) for t in thales_tris})
        lim_d = int(math.ceil(len(diameters) * u_diam))
        for vq, vr in diameters[:lim_d]:
            cv.draw_segment(
                pts_xy[vq], pts_xy[vr], cx, cy, hx, color=EXPLORER_LINE, alpha=52, width_px=0.88
            )

    circs: dict[str, dict[str, object]] = l2["circles"]  # type: ignore[assignment]
    c_items = sorted(circs.items(), key=lambda kv: float(kv[1]["r"]))  # type: ignore[arg-type]
    for idx, (cid, ci) in enumerate(c_items):
        cu = smoothstep((u - 0.02 - 0.22 * (idx / max(1, len(c_items)))) / 0.18)
        al = 225 if cid == "( B C )" else 135
        wd = 2.0 if cid == "( B C )" else 1.25
        if cu >= 0.995:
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
        elif cu > 0.005:
            cv.draw_ccw_circle(
                ci["center"],  # type: ignore[arg-type]
                ci["r_pt"],  # type: ignore[arg-type]
                cu,
                cx,
                cy,
                hx,
                color=EXPLORER_CIRCLE,
                alpha=al,
                width_px=wd,
                tip_glow=False,
            )

    # One real Thales-inscribed spotlight (cyan C-V-Y) + one real free-standing (gold A-D-B2)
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
        progress=smoothstep((u - 0.28) / 0.20),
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
        progress=smoothstep((u - 0.36) / 0.20),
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
    hud_a = smoothstep(u / 0.14)
    c_roll = smoothstep((u - 0.08) / 0.36)
    draw_tv_overlay(
        im,
        title="Inside Level Two",
        kicker="203 POINTS  ·  10 LINES  ·  16 CIRCLES",
        title_alpha=hud_a,
    )
    draw_left_tally(
        im,
        alpha=smoothstep((u - 0.04) / 0.14),
        y_top_720=120,
        custom_rows=[
            ("RIGHT TRIANGLES", f"{int(round(len(tris) * c_roll)):,}", EXPLORER_WHITE),
            ("THALES INSCRIBED", f"{int(round(len(thales_tris) * c_roll)):,}", EXPLORER_LINE),
            ("FREE-STANDING", f"{int(round(len(free_tris) * c_roll)):,}", EXPLORER_GOLD),
            ("DISTINCT SPREADS", f"{int(round(n_spreads * c_roll)):,}", EXPLORER_TEAL),
        ],
    )
    return im


def _act1_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _, act = task
    t_sec = fi / float(FPS)
    c1 = _find_cue(act, "THALES_CONSTELLATION_HOOK")
    c2 = _find_cue(act, "L1_FOUR_TRIADS")
    c3 = _find_cue(act, "L2_ORIENTATION_7332")
    if t_sec < c2[0]:
        im = _render_kf01_hook(_cue_u(t_sec, c1))
    elif t_sec < c3[0]:
        im = _render_kf02_l1(_cue_u(t_sec, c2), c2[1] - c2[0])
    else:
        im = _render_kf03_l2_orientation(_cue_u(t_sec, c3))
    return im.tobytes()


def _render_kf04_classical(u: float) -> Image.Image:
    """Real L2 classical pair sharing seed A: A-B-B2 (30-60-90) & A-I4-J4 (15-75-90)."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    echoes: dict[str, list[tuple[str, str, str]]] = _W["echoes"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    cx = _lerp(-1.92, -1.74, smoothstep(u))
    cy = _lerp(-0.88, -0.78, smoothstep(u))
    hx = _lerp(4.08, 3.64, smoothstep(u))
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(w, h, ss=2)

    p_ea = smoothstep((u - 0.04) / 0.18)
    p_ca = smoothstep((u - 0.28) / 0.18)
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
            "( E A )": (EXPLORER_CIRCLE, 232, 2.2, p_ea),
            "( C A )": (EXPLORER_CIRCLE, 232, 2.2, p_ca),
        },
        show_seeds=False,
    )
    _draw_echo_triangles(
        cv, pts_xy, echoes["s30"], cx, cy, hx, color=EXPLORER_GOLD, u_phase=u, alpha_max=15
    )
    _draw_echo_triangles(
        cv,
        pts_xy,
        echoes["s15"],
        cx,
        cy,
        hx,
        color=EXPLORER_LINE,
        u_phase=max(0.0, u - 0.25),
        alpha_max=15,
    )

    u_t1 = smoothstep((u - 0.08) / 0.22)
    u_t2 = smoothstep((u - 0.30) / 0.22)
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
        progress=u_t1,
    )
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
        progress=u_t2,
    )

    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("A", (-16, -24), EXPLORER_SEED),
            ("B", (20, -20), EXPLORER_SEED),
            ("B2", (28, -4), EXPLORER_GOLD),
            ("E", (18, 12), EXPLORER_CIRCLE),
        ],
        cx,
        cy,
        hx,
        pt_r=3.6,
        seed_r=4.2,
        size_px=19.5,
        alpha=smoothstep(u / 0.14),
    )
    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("I4", (-24, -22), EXPLORER_LINE),
            ("J4", (-20, 22), EXPLORER_LINE),
            ("C", (-16, 22), EXPLORER_CIRCLE),
        ],
        cx,
        cy,
        hx,
        pt_r=3.6,
        seed_r=4.2,
        size_px=19.5,
        alpha=smoothstep((u - 0.24) / 0.16),
    )

    im = cv.finish()
    _draw_left_panel_animated(
        im,
        blocks=[
            {
                "label": "A-B-B2",
                "sub": "30°–60°–90°  ·  868 IN L2",
                "accent": EXPLORER_GOLD,
                "math_imgs": [mj["c30_r"], mj["c30_s"]],
                "facts": [("THALES", "216", EXPLORER_LINE)],
            },
            {
                "label": "A-I4-J4",
                "sub": "15°–75°–90°  ·  296 IN L2",
                "accent": EXPLORER_LINE,
                "math_imgs": [mj["c15_r"], mj["c15_s"]],
                "facts": [("THALES", "168", EXPLORER_CIRCLE)],
            },
        ],
        block_alphas=[smoothstep((u - 0.04) / 0.16), smoothstep((u - 0.26) / 0.18)],
        y_top_720=48,
    )
    return im


def _render_kf05_isosceles(u: float) -> Image.Image:
    """Real L2 isosceles right triangle A-I4-U8 (45-45-90, s = 1/2)."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    echoes: dict[str, list[tuple[str, str, str]]] = _W["echoes"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    cx = _lerp(-2.12, -1.96, smoothstep(u))
    cy = _lerp(0.66, 0.76, smoothstep(u))
    hx = _lerp(3.16, 2.74, smoothstep(u))
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(w, h, ss=2)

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
    _draw_echo_triangles(
        cv, pts_xy, echoes["s45"], cx, cy, hx, color=EXPLORER_TEAL, u_phase=u, alpha_max=14
    )

    u_tri = smoothstep((u - 0.06) / 0.28)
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
        progress=u_tri,
    )
    tick_a = int(round(235 * smoothstep((u - 0.28) / 0.16) * (0.85 + 0.15 * math.sin(u * 10.0))))
    _draw_equal_tick(cv, pts_xy["A"], pts_xy["I4"], cx, cy, hx, color=EXPLORER_GOLD, alpha=tick_a)
    _draw_equal_tick(cv, pts_xy["A"], pts_xy["U8"], cx, cy, hx, color=EXPLORER_GOLD, alpha=tick_a)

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
        alpha=smoothstep(u / 0.14),
    )
    im = cv.finish()
    _draw_left_panel_animated(
        im,
        blocks=[
            {
                "label": "A-I4-U8",
                "sub": "45°–45°–90°  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [mj["c45_r"], mj["c45_q"], mj["c45_s"]],
                "facts": [
                    ("IN LEVEL 2", "292", EXPLORER_GOLD),
                    ("THALES", "72", EXPLORER_LINE),
                ],
            },
        ],
        block_alphas=[smoothstep((u - 0.04) / 0.16)],
        y_top_720=66,
    )
    return im


def _act2_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _, act = task
    t_sec = fi / float(FPS)
    c1 = _find_cue(act, "CLASSICAL_30_15")
    c2 = _find_cue(act, "ISOSCELES_45_45_90")
    if t_sec < c2[0]:
        im = _render_kf04_classical(_cue_u(t_sec, c1))
    else:
        im = _render_kf05_isosceles(_cue_u(t_sec, c2))
    return im.tobytes()


def _render_kf06_eisenstein(u: float) -> Image.Image:
    """Real L2 Eisenstein right triangle A-D-B2 (sqrt(3) : 2 : sqrt(7), s = 3/7)."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    echoes: dict[str, list[tuple[str, str, str]]] = _W["echoes"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    cx = _lerp(-0.64, -0.54, smoothstep(u))
    cy = _lerp(-0.98, -0.88, smoothstep(u))
    hx = _lerp(3.45, 3.04, smoothstep(u))
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(w, h, ss=2)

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
    _draw_echo_triangles(
        cv, pts_xy, echoes["seis"], cx, cy, hx, color=EXPLORER_GOLD, u_phase=u, alpha_max=14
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
        progress=smoothstep((u - 0.05) / 0.28),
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
        alpha=smoothstep(u / 0.14),
    )
    im = cv.finish()

    ea = smoothstep((u - 0.28) / 0.18)
    _place_edge_math_label(
        im,
        mj["eis_e_2"],
        pts_xy["A"],
        pts_xy["D"],
        pts_xy["B2"],
        cx,
        cy,
        hx,
        offset_720=26.0,
        alpha=ea,
    )
    _place_edge_math_label(
        im,
        mj["eis_e_r3"],
        pts_xy["A"],
        pts_xy["B2"],
        pts_xy["D"],
        cx,
        cy,
        hx,
        offset_720=26.0,
        alpha=ea,
    )
    _place_edge_math_label(
        im,
        mj["eis_e_r7"],
        pts_xy["D"],
        pts_xy["B2"],
        pts_xy["A"],
        cx,
        cy,
        hx,
        offset_720=26.0,
        alpha=ea,
    )

    _draw_left_panel_animated(
        im,
        blocks=[
            {
                "label": "A-D-B2",
                "sub": "EISENSTEIN  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [mj["eis_r"], mj["eis_q"], mj["eis_s"]],
                "facts": [
                    ("IN LEVEL 2", "280", EXPLORER_GOLD),
                    ("L3 LINES", "52", EXPLORER_LINE),
                ],
            },
        ],
        block_alphas=[smoothstep((u - 0.04) / 0.16)],
        y_top_720=66,
    )
    return im


def _render_kf07_sqrt13(u: float) -> Image.Image:
    """Real L2 twin sqrt(13) triangles: A-P-Q4 (s=1/13) & C-B2-I6 (s=4/13)."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    echoes: dict[str, list[tuple[str, str, str]]] = _W["echoes"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    cx = _lerp(-2.68, -2.48, smoothstep(u))
    cy = _lerp(-0.82, -0.74, smoothstep(u))
    hx = _lerp(4.74, 4.24, smoothstep(u))
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(w, h, ss=2)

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
    _draw_echo_triangles(
        cv, pts_xy, echoes["s13a"], cx, cy, hx, color=EXPLORER_GOLD, u_phase=u, alpha_max=14
    )
    _draw_echo_triangles(
        cv,
        pts_xy,
        echoes["s13b"],
        cx,
        cy,
        hx,
        color=EXPLORER_LINE,
        u_phase=max(0.0, u - 0.25),
        alpha_max=15,
    )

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
        progress=smoothstep((u - 0.28) / 0.24),
    )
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
        progress=smoothstep((u - 0.05) / 0.24),
    )

    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("A", (4, -24), EXPLORER_SEED),
            ("P", (0, -22), EXPLORER_GOLD),
            ("Q4", (-24, 24), EXPLORER_GOLD),
        ],
        cx,
        cy,
        hx,
        pt_r=3.6,
        seed_r=4.2,
        size_px=19.5,
        alpha=smoothstep(u / 0.14),
    )
    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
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
        alpha=smoothstep((u - 0.24) / 0.16),
    )
    im = cv.finish()
    _draw_left_panel_animated(
        im,
        blocks=[
            {
                "label": "A-P-Q4",
                "sub": "140 IN L2  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [mj["s13a_r"], mj["s13a_s"]],
                "facts": [("L3 LINES", "36", EXPLORER_LINE)],
            },
            {
                "label": "C-B2-I6",
                "sub": "40 IN L2  ·  FREE",
                "accent": EXPLORER_LINE,
                "math_imgs": [mj["s13b_r"], mj["s13b_s"]],
                "facts": [("L3 LINES", "4", EXPLORER_TEAL)],
            },
        ],
        block_alphas=[smoothstep((u - 0.04) / 0.16), smoothstep((u - 0.26) / 0.18)],
        y_top_720=48,
    )
    return im


def _render_kf08_twisted_cube(u: float) -> Image.Image:
    """Real L2 pair sharing C: C-V-Y (Twisted-Hex) & E-C-N3 (Cube-diagonal)."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    echoes: dict[str, list[tuple[str, str, str]]] = _W["echoes"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    cx = _lerp(-2.06, -1.84, smoothstep(u))
    cy = _lerp(-1.10, -0.98, smoothstep(u))
    hx = _lerp(7.05, 6.42, smoothstep(u))
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(w, h, ss=2)

    p_bc = smoothstep((u - 0.03) / 0.18)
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
        highlight_circles={"( B C )": (EXPLORER_CIRCLE, 232, 2.2, p_bc)},
        show_seeds=False,
    )
    _draw_echo_triangles(
        cv, pts_xy, echoes["stw"], cx, cy, hx, color=EXPLORER_LINE, u_phase=u, alpha_max=14
    )
    _draw_echo_triangles(
        cv,
        pts_xy,
        echoes["scb"],
        cx,
        cy,
        hx,
        color=EXPLORER_GOLD,
        u_phase=max(0.0, u - 0.25),
        alpha_max=14,
    )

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
        progress=smoothstep((u - 0.08) / 0.24),
    )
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
        progress=smoothstep((u - 0.30) / 0.24),
    )

    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("C", (-22, -16), EXPLORER_WHITE),
            ("V", (22, 16), EXPLORER_LINE),
            ("Y", (22, -18), EXPLORER_LINE),
            ("B", (20, -16), EXPLORER_SEED),
        ],
        cx,
        cy,
        hx,
        pt_r=3.5,
        seed_r=4.0,
        size_px=19.5,
        alpha=smoothstep(u / 0.14),
    )
    _draw_triangle_vertices(
        cv,
        pts_xy,
        [
            ("E", (22, -4), EXPLORER_GOLD),
            ("N3", (-28, -6), EXPLORER_GOLD),
        ],
        cx,
        cy,
        hx,
        pt_r=3.5,
        seed_r=4.0,
        size_px=19.5,
        alpha=smoothstep((u - 0.26) / 0.16),
    )
    im = cv.finish()
    _draw_left_panel_animated(
        im,
        blocks=[
            {
                "label": "C-V-Y",
                "sub": "TWISTED-HEX  ·  112 IN L2",
                "accent": EXPLORER_LINE,
                "math_imgs": [mj["tw_r"], mj["tw_s"]],
                "facts": [("THALES ( B C )", "40", EXPLORER_CIRCLE)],
            },
            {
                "label": "E-C-N3",
                "sub": "CUBE DIAGONAL  ·  68 IN L2",
                "accent": EXPLORER_GOLD,
                "math_imgs": [mj["cb_r"], mj["cb_s"]],
                "facts": [("L3 LINES", "24", EXPLORER_TEAL)],
            },
        ],
        block_alphas=[smoothstep((u - 0.04) / 0.16), smoothstep((u - 0.28) / 0.18)],
        y_top_720=48,
    )
    return im


def _act3_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _, act = task
    t_sec = fi / float(FPS)
    c1 = _find_cue(act, "EISENSTEIN_3_4_7")
    c2 = _find_cue(act, "BRONZE_SQRT13_FAMILY")
    c3 = _find_cue(act, "TWISTED_HEX_CUBE_DIAG")
    if t_sec < c2[0]:
        im = _render_kf06_eisenstein(_cue_u(t_sec, c1))
    elif t_sec < c3[0]:
        im = _render_kf07_sqrt13(_cue_u(t_sec, c2))
    else:
        im = _render_kf08_twisted_cube(_cue_u(t_sec, c3))
    return im.tobytes()


def _render_kf09_golden(u: float) -> Image.Image:
    """Real L2 tight Vesica zoom on golden constructor A-A7-S8 (1:2:sqrt(5), s=1/5)."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    echoes: dict[str, list[tuple[str, str, str]]] = _W["echoes"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    cx = _lerp(-0.88, -0.78, smoothstep(u))
    cy = _lerp(-0.66, -0.58, smoothstep(u))
    hx = _lerp(2.22, 1.88, smoothstep(u))
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(w, h, ss=2)

    ves_a = int(round(125 + 32 * math.sin(u * math.pi * 2.0)))
    _draw_ghost_level(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=68,
        circ_alpha=62,
        vesica_alpha=ves_a,
        pt_alpha=95,
        pt_r=2.0,
        ring_px=1.05,
        show_seeds=False,
    )
    _draw_echo_triangles(
        cv, pts_xy, echoes["sgld"], cx, cy, hx, color=EXPLORER_AMBER, u_phase=u, alpha_max=12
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
        progress=smoothstep((u - 0.05) / 0.28),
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
        alpha=smoothstep(u / 0.14),
    )
    im = cv.finish()

    # Assign edge labels strictly by exact verified vertex lengths (shorter leg = 1, longer = 2)
    pa, p1, p2 = pts_xy["A"], pts_xy["A7"], pts_xy["S8"]
    d1 = math.hypot(p1[0] - pa[0], p1[1] - pa[1])
    d2 = math.hypot(p2[0] - pa[0], p2[1] - pa[1])
    short_pt, long_pt = (p1, p2) if d1 < d2 else (p2, p1)
    ea = smoothstep((u - 0.28) / 0.18)
    _place_edge_math_label(
        im, mj["g_e_1"], pa, short_pt, long_pt, cx, cy, hx, offset_720=20, alpha=ea
    )
    _place_edge_math_label(
        im, mj["g_e_2"], pa, long_pt, short_pt, cx, cy, hx, offset_720=22, alpha=ea
    )
    _place_edge_math_label(
        im, mj["g_e_r5"], short_pt, long_pt, pa, cx, cy, hx, offset_720=24, alpha=ea
    )

    _draw_left_panel_animated(
        im,
        blocks=[
            {
                "label": "A-A7-S8",
                "sub": "GOLDEN  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [mj["g_r"], mj["g_s"], mj["g_phi"]],
                "facts": [
                    ("IN LEVEL 2", "72", EXPLORER_GOLD),
                    ("L3 LINES", "0", EXPLORER_CORAL),
                ],
            },
        ],
        block_alphas=[smoothstep((u - 0.04) / 0.16)],
        y_top_720=66,
    )
    return im


def _render_kf10_pentagon_half(u: float) -> Image.Image:
    """Real L2 pentagon-half right triangle E-K4-V5 (1 : phi : sqrt(2+phi))."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    echoes: dict[str, list[tuple[str, str, str]]] = _W["echoes"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    cx = _lerp(-2.62, -2.42, smoothstep(u))
    cy = _lerp(-1.30, -1.18, smoothstep(u))
    hx = _lerp(4.52, 4.02, smoothstep(u))
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    cv = ExplorerCanvas(w, h, ss=2)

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
    _draw_echo_triangles(
        cv, pts_xy, echoes["spen"], cx, cy, hx, color=EXPLORER_TEAL, u_phase=u, alpha_max=13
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
        progress=smoothstep((u - 0.05) / 0.28),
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
        alpha=smoothstep(u / 0.14),
    )
    im = cv.finish()

    pe, p1, p2 = pts_xy["E"], pts_xy["K4"], pts_xy["V5"]
    d1 = math.hypot(p1[0] - pe[0], p1[1] - pe[1])
    d2 = math.hypot(p2[0] - pe[0], p2[1] - pe[1])
    short_pt, long_pt = (p1, p2) if d1 < d2 else (p2, p1)
    ea = smoothstep((u - 0.28) / 0.18)
    _place_edge_math_label(
        im, mj["ph_e_1"], pe, short_pt, long_pt, cx, cy, hx, offset_720=22, alpha=ea
    )
    _place_edge_math_label(
        im, mj["ph_e_phi"], pe, long_pt, short_pt, cx, cy, hx, offset_720=22, alpha=ea
    )
    _place_edge_math_label(
        im, mj["ph_e_hyp"], short_pt, long_pt, pe, cx, cy, hx, offset_720=32, alpha=ea
    )

    _draw_left_panel_animated(
        im,
        blocks=[
            {
                "label": "E-K4-V5",
                "sub": "PENTAGON HALF  ·  FREE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [mj["ph_r"], mj["ph_s"]],
                "facts": [
                    ("IN LEVEL 2", "24", EXPLORER_GOLD),
                    ("L3 LINES", "0", EXPLORER_CORAL),
                ],
            },
        ],
        block_alphas=[smoothstep((u - 0.04) / 0.16)],
        y_top_720=66,
    )
    return im


def _act4_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _, act = task
    t_sec = fi / float(FPS)
    c1 = _find_cue(act, "GOLDEN_CONSTRUCTOR")
    c2 = _find_cue(act, "PENTAGON_HALF")
    if t_sec < c2[0]:
        im = _render_kf09_golden(_cue_u(t_sec, c1))
    else:
        im = _render_kf10_pentagon_half(_cue_u(t_sec, c2))
    return im.tobytes()


def _render_kf11_pythagorean_wall(u: float) -> Image.Image:
    """Real L2 ghosted behind 4 exact-proportion dashed coral Pythagorean targets (all 0)."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    n_l3: int = _W["n_l3"]  # type: ignore[assignment]

    cx = _lerp(-1.90, -1.65, smoothstep(u))
    cy = 0.0
    hx = _lerp(6.48, 6.08, smoothstep(u))
    cv = ExplorerCanvas(w, h, ss=2)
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
    _draw_feathered_veil(im, x_start_720=340.0, x_full_720=470.0, alpha=172)

    scan_x = (u * 1.65) % 1.0
    _draw_scan_beam(im, scan_x, color=EXPLORER_CORAL, alpha=0.14 * math.sin(math.pi * scan_x))

    specs = [
        (465.0, 245.0, 240.0, 180.0, mj["t345_r"], mj["t345_s"], 0.04),
        (865.0, 245.0, 312.0, 130.0, mj["t512_r"], mj["t512_s"], 0.16),
        (465.0, 474.0, 312.0, 91.0, mj["t724_r"], mj["t724_s"], 0.28),
        (865.0, 474.0, 285.0, 152.0, mj["t815_r"], mj["t815_s"], 0.40),
    ]
    for x0, y_bot, lw, lh, r_img, s_img, t0 in specs:
        pu = smoothstep((u - t0) / 0.20)
        _draw_dashed_target_triangle(
            im,
            x0,
            y_bot,
            lw,
            lh,
            ratio_img=r_img,
            spread_img=s_img,
            right_angle_left=True,
            color=EXPLORER_CORAL,
            progress=pu,
        )

    hud_a = smoothstep(u / 0.14)
    draw_tv_overlay(
        im,
        title="The Pythagorean Wall",
        kicker="EXACT ABSENCE AUDIT",
        title_alpha=hud_a,
    )
    draw_left_tally(
        im,
        alpha=smoothstep((u - 0.04) / 0.14),
        y_top_720=126,
        custom_rows=[
            ("L2 RIGHT TRIANGLES", "0", EXPLORER_CORAL),
            ("L3 LINE SPREADS", "0", EXPLORER_CORAL),
            ("L3 LINES SCANNED", f"{n_l3:,}", EXPLORER_LINE),
        ],
    )
    return im


def _render_kf12_kepler_17gon(u: float) -> Image.Image:
    """Real L2 ghosted behind dashed coral 17-gon (1:4:sqrt(17)) & Kepler (1:sqrt(phi):phi)."""
    w: int = _W["w"]  # type: ignore[assignment]
    h: int = _W["h"]  # type: ignore[assignment]
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    cx = _lerp(-1.90, -1.65, smoothstep(u))
    cy = 0.0
    hx = _lerp(6.48, 6.08, smoothstep(u))
    cv = ExplorerCanvas(w, h, ss=2)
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
    _draw_feathered_veil(im, x_start_720=340.0, x_full_720=470.0, alpha=172)

    scan_x = (u * 1.45) % 1.0
    _draw_scan_beam(im, scan_x, color=EXPLORER_CORAL, alpha=0.14 * math.sin(math.pi * scan_x))

    # 17-gon constructor: legs 4 : 1 -> width 504, height 126
    _draw_dashed_target_triangle(
        im,
        525.0,
        198.0,
        504.0,
        126.0,
        title_text="17-GON CONSTRUCTOR",
        ratio_img=mj["t17_r"],
        spread_img=mj["t17_s"],
        right_angle_left=True,
        color=EXPLORER_CORAL,
        title_px_720=15.0,
        progress=smoothstep((u - 0.05) / 0.24),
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
        ratio_img=mj["tkep_r"],
        spread_img=mj["tkep_s"],
        right_angle_left=True,
        color=EXPLORER_CORAL,
        title_px_720=15.0,
        progress=smoothstep((u - 0.24) / 0.26),
    )

    hud_a = smoothstep(u / 0.14)
    draw_tv_overlay(
        im,
        title="Kepler & 17-gon",
        kicker="EXACT ABSENCE AUDIT",
        title_alpha=hud_a,
    )
    draw_left_tally(
        im,
        alpha=smoothstep((u - 0.04) / 0.14),
        y_top_720=126,
        custom_rows=[
            ("L2 RIGHT TRIANGLES", "0", EXPLORER_CORAL),
            ("L3 LINE SPREADS", "0", EXPLORER_CORAL),
            ("L2 SPREADS PRESENT", f"{int(l2['n_distinct_spreads'])}", EXPLORER_TEAL),  # type: ignore[arg-type]
        ],
    )
    handoff_a = smoothstep((u - 0.85) / 0.09)
    if handoff_a > 0.02:
        _draw_callout_next_ep(
            im,
            "The Dual  (Twisted Star & Polar Duality)",
            "NEXT  ·  EPISODE 8",
            handoff_a,
        )
    return im


def _act5_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _, act = task
    t_sec = fi / float(FPS)
    c1 = _find_cue(act, "PYTHAGOREAN_WALL_ZERO")
    c2 = _find_cue(act, "KEPLER_17GON_ZERO")
    if t_sec < c2[0]:
        im = _render_kf11_pythagorean_wall(_cue_u(t_sec, c1))
    else:
        im = _render_kf12_kepler_17gon(_cue_u(t_sec, c2))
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


def _build_ep07_thumbnail(
    l2: dict[str, object],
    thales_cache: dict[str, object],
) -> Image.Image:
    """Render crisp 1280x720 Episode 7 thumbnail from native L2 Thales HDR constellation."""
    tw, th = 1280, 720
    hx = 5.10
    hy = hx * th / tw
    b_base = _accum_radial(
        thales_cache["base"],  # type: ignore[arg-type]
        tw,
        th,
        0.0,
        0.0,
        hx,
        hy,
        999.0,
    )
    b_cyan = _accum_radial(
        thales_cache["cyan"],  # type: ignore[arg-type]
        tw,
        th,
        0.0,
        0.0,
        hx,
        hy,
        999.0,
    ) + _accum_radial(
        thales_cache["diam"],  # type: ignore[arg-type]
        tw,
        th,
        0.0,
        0.0,
        hx,
        hy,
        999.0,
        wt_scale=0.65,
    )
    b_gold = _accum_radial(
        thales_cache["gold"],  # type: ignore[arg-type]
        tw,
        th,
        0.0,
        0.0,
        hx,
        hy,
        999.0,
    )
    vb = _tone_hdr(b_base, 4.2, 1.46)
    vc = _tone_hdr(b_cyan, 6.0, 1.30)
    vg = _tone_hdr(b_gold, 6.4, 1.26)
    rgb = np.empty((th, tw, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + vb * 62.0 + vc * 54.0 + vg * 242.0
    rgb[:, :, 1] = BG_RGB[1] + vb * 102.0 + vc * 194.0 + vg * 196.0
    rgb[:, :, 2] = BG_RGB[2] + vb * 168.0 + vc * 244.0 + vg * 94.0
    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    cv = ExplorerCanvas(tw, th, ss=2, transparent=True)
    circs: dict[str, dict[str, object]] = l2["circles"]  # type: ignore[assignment]
    for ci in circs.values():
        cv.draw_circle_static(
            ci["center"],  # type: ignore[arg-type]
            float(ci["r"]),  # type: ignore[arg-type]
            0.0,
            0.0,
            hx,
            color=EXPLORER_CIRCLE,
            alpha=182,
            width_px=1.45,
        )
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    for pid, (px, py) in pts_xy.items():
        if pid in ("A", "B"):
            continue
        cv.draw_point(px, py, 0.0, 0.0, hx, radius_px=2.1, ring_px=1.15, alpha=245)
    for sid in ("A", "B"):
        px, py = pts_xy[sid]
        cv.draw_point(
            px,
            py,
            0.0,
            0.0,
            hx,
            radius_px=SEED_R_720,
            ring_px=SEED_RING_720,
            alpha=255,
            is_seed=True,
        )
    comp = Image.alpha_composite(base.convert("RGBA"), cv.finish())

    scrim = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(256):
        fy = max(0.0, 1.0 - y / 256.0) ** 1.35
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(232 * fy)))
    for y in range(th - 110, th):
        fy = max(0.0, (y - (th - 110)) / 110.0) ** 1.4
        sd.line([(0, y), (tw, y)], fill=(5, 7, 12, int(205 * fy)))

    tx_ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx_ov)
    td.rectangle([38, 42, 46, 178], fill=(*EXPLORER_GOLD, 255))
    td.text(
        (60, 40),
        "GEOMETOR LEVELS  ·  EPISODE 7",
        fill=(*EXPLORER_LINE, 250),
        font=_load_font(22, bold=True),
    )
    td.text(
        (60, 72),
        "THE TRIADS",
        fill=(*EXPLORER_WHITE, 255),
        font=_load_font(62, bold=True),
    )
    td.text(
        (60, 146),
        "7,332 Right Triangles  ·  448 Spreads  ·  Exact Zeros",
        fill=(*EXPLORER_GOLD, 250),
        font=_load_font(24, bold=True),
    )
    return Image.alpha_composite(Image.alpha_composite(comp, scrim), tx_ov).convert("RGB")


def _promote_ep07(
    tl: dict[str, object],
    l2: dict[str, object],
    thales_cache: dict[str, object],
) -> None:
    acts_by_id = {str(a["id"]): a for a in tl["acts"]}  # type: ignore[union-attr]
    chapters = [
        "0:00 Zero-Text Thales Constellation & L1/L2 Orientation",
        f"{_fmt_mmss(float(acts_by_id['act2_classical_families']['start_sec']))}"
        " Classical Families: 30-60-90, 15-75-90 & 45-45-90",
        f"{_fmt_mmss(float(acts_by_id['act3_radical_families']['start_sec']))}"
        " Radical Families: Eisenstein √7, Twin √13, Twisted-Hex & Cube-Diag",
        f"{_fmt_mmss(float(acts_by_id['act4_golden_pentagonal']['start_sec']))}"
        " Golden (1:2:√5) & Pentagon-Half (1:φ:√(2+φ)) Triads",
        f"{_fmt_mmss(float(acts_by_id['act5_exact_zero_absences']['start_sec']))}"
        " Exact Zero Absences: Pythagorean Wall, 17-gon & Kepler",
    ]
    thumb = _build_ep07_thumbnail(l2, thales_cache)
    promote_series_package(
        _EP_DIR,
        SLUG,
        ep_num=7,
        title="GEOMETOR Levels — Ep 7: The Triads",
        description_intro=(
            "Every right triangle and rational spread hiding directly inside Levels 1 and 2: "
            "4 Thales 30°-60°-90° triads in L1, exploding to 7,332 right triangles "
            "(1,248 Thales-inscribed, 6,084 free-standing) across 448 distinct spreads in L2 — "
            "including Eisenstein √3:2:√7 (s=3/7), twin √13 shapes (A-P-Q4 1:2√3:√13, s=1/13 "
            "and C-B2-I6 2:3:√13, s=4/13), Twisted-Hex √3:√5:2√2 (s=3/8), Golden 1:2:√5 (s=1/5), "
            "and Pentagon-half 1:φ:√(2+φ). Then prove exact zero occurrences of (3,4,5), "
            "(5,12,13), (7,24,25), (8,15,17), 17-gon (1:4:√17), and Kepler (1:√φ:φ, "
            "s=1/φ²=2−φ) across L2 right triangles and all 17,562 L3 line spreads."
        ),
        chapters=chapters,
        tags=[
            "GEOMETOR",
            "rational trigonometry",
            "right triangles",
            "spread",
            "Thales theorem",
            "Eisenstein triangle",
            "Kepler triangle",
            "Pythagorean triples",
            "straightedge and compass",
        ],
        thumb_img=thumb,
        tl=tl,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """Render unified frame-by-frame Episode 7 synced to ``timeline.json``."""
    ap = argparse.ArgumentParser(description="Episode 7: The Triads renderer")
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

    out_mp4 = _EP_DIR / f"{SLUG}_{args.res}.mp4"
    act_mp4s = [SEG_DIR / f"act_{ai:02d}_{args.res}.mp4" for ai in range(1, len(_ACT_PLAN_IDS) + 1)]
    contact_master = _EP_DIR / f"{SLUG}_contact.png"

    if args.mux_only:
        t_mx = time.perf_counter()
        concat_acts_and_mux_audio(act_mp4s, out_mp4, WAV_PATH, M4A_PATH)
        build_episode_master_contact_sheet(out_mp4, TL_PATH, contact_master)
        print(f"Wrote master beat contact sheet: {contact_master.name}")
        if args.promote and args.res == "1440p":
            l2_p = _extract_model_data(2)
            _promote_ep07(tl, l2_p, _build_thales_hook_cache(l2_p))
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

    l1 = _extract_model_data(1)
    l2 = _extract_model_data(2)
    n_l3_lines = _verify_l3_absences()
    if n_l3_lines != 17562:
        raise ValueError(f"Expected 17,562 L3 lines, got {n_l3_lines}")
    thales_cache = _build_thales_hook_cache(l2)
    echoes = _build_family_echoes(
        l2,
        {
            "s30": 0.25,
            "s15": S_15_75,
            "s45": 0.5,
            "seis": 3.0 / 7.0,
            "s13a": 1.0 / 13.0,
            "s13b": 4.0 / 13.0,
            "stw": 3.0 / 8.0,
            "scb": 1.0 / 3.0,
            "sgld": 0.20,
            "spen": 1.0 / (2.0 + PHI),
        },
        max_per_fam=16,
    )
    mj_cache = _precache_mathjax(w / 1280.0)
    print(f"Pre-cached EP07 assets for {w}x{h} in {time.perf_counter() - t_pre:.1f}s")

    initargs = (w, h, l1, l2, thales_cache, echoes, mj_cache, n_l3_lines)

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
    print(f"Rendering EP07 {w}x{h} with {nw} workers -> {target_label}")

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
        _promote_ep07(tl, l2, thales_cache)

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
