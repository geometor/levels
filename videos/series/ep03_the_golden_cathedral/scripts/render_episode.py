"""Unified full-motion Episode 3 renderer (720p look-dev & 2560x1440 QHD master).

Reads exact cue timings from ``timeline.json`` produced by ``studio speak`` +
``common/run_audio.py``. Reuses verified real geometry loaders and compositions
from ``scripts/render_storyboard.py`` and ``common/range_mandala_3d.py``.

Hard Episode 3 constraints:
  - ZERO arches in 2D (L2_ORIENTATION, FILTER_ZIGZAG_VS_MONO, WARMUP_2D_BUILD,
    WARMUP_TRIPLE_SPOTLIGHT, WARMUP_D2_MANDALA, K14_2D_BUILD, K14_OBSTRUCTION_QED).
  - Strictly UNFILLED (fill=None) wireframe arches in 3D (HOOK_GLIDE,
    WARMUP_3D_UNFILLED_ROOF, K14_3D_VGABLE).
  - Universal alpha = arcsin(phi^-3) ≈ 13.6546° white straight tangent rooflines & kiss pearls.
  - HOOK_GLIDE (KF 01) is 100% ZERO-TEXT full-bleed motion.
  - Every HUD offset, font size, scrim, line width, point radius, and MathJax ex_px
    scales cleanly by ``s = w / 1280.0``, keeping bottom 18% (y <= int(1180 * w / 2560)) clear.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_SCRIPTS_DIR = Path(__file__).resolve().parent
_EP_DIR = _SCRIPTS_DIR.parent
_SERIES_DIR = _EP_DIR.parent
_COMMON_DIR = _SERIES_DIR / "common"
_REPO_ROOT = _SERIES_DIR.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_COMMON_DIR), str(_SCRIPTS_DIR), str(_SRC_DIR)):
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
    PHI,
    PT_R_720,
    PT_RING_720,
    RUNS_DIR,
    SEED_R_720,
    SEED_RING_720,
    VESICA_GHOST,
    WAVE_DIR,
    ExplorerCanvas,
    clamp01,
    draw_left_tally,
    draw_tv_overlay,
    smoothstep,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from range_mandala_3d import (  # noqa: E402
    ALPHA_ROOF_RAD,
    COS_ALPHA_ROOF,
    SIN_ALPHA_ROOF,
    OrbitRangeBundle,
    _cam_basis,
    _circle_pts_xy,
    _clip_line_to_rect,
    _draw_polyline_3d,
    _draw_pt_3d,
    _proj_pts,
    load_orbit_range_bundle,
    render_mandala_2d_frame,
    render_mandala_3d_frame,
    render_range_2d_frame,
)
from render_storyboard import (  # noqa: E402
    Y_3265,
    _clip_ray_to_z_and_xy,
    _draw_l2_floor_3d,
    _draw_label_3d,
    _expand_rays_d2,
    _load_l2_model,
    _sample_real_aerial_nodes,
    _tonemap_hdr,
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

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402

FPS = 30
SLUG = "ep03_the_golden_cathedral"
EP_NUM = 3
TL_PATH = _EP_DIR / "timeline.json"
WAV_PATH = _EP_DIR / f"{SLUG}.wav"
M4A_PATH = _EP_DIR / f"{SLUG}.m4a"
SEG_DIR = _EP_DIR / "segments"

HERO_NODES: tuple[tuple[tuple[float, float, float], tuple[float, float, float], float], ...] = (
    ((0.5, math.sqrt(3.0), 0.343561), (1.0, 0.88, 0.56), 0.65),
    ((0.5, math.sqrt(3.0), 0.212332), (0.32, 0.96, 0.86), 0.48),
    ((-0.5, math.sqrt(3.0), 0.343561), (1.0, 0.88, 0.56), 0.42),
    ((0.0, math.sqrt(15.0) * 0.5, 0.555893), (0.94, 0.96, 1.0), 0.50),
    ((math.sqrt(5.0) * 0.5, 0.0, 0.555893), (0.94, 0.96, 1.0), 0.42),
)

ACT_ORDER: tuple[str, ...] = (
    "act1_hook_and_filter",
    "act2_warmup_mandala",
    "act3_twin_k14_wings",
    "act4_roofline_sky",
    "act5_aerial_crystal_nodes",
)


# ---------------------------------------------------------------------------
# Fast vectorized HDR segment splatting (np.bincount, zero Gaussian blur)
# ---------------------------------------------------------------------------


def _splat_plane_bincount(
    plane: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    wt: np.ndarray,
) -> None:
    """Bilinearly accumulate flattened samples into ``plane`` via ``np.bincount``."""
    h, w = plane.shape
    inside = (px >= 0.0) & (px < w - 1) & (py >= 0.0) & (py < h - 1)
    if not np.any(inside):
        return
    pxi = px[inside]
    pyi = py[inside]
    wv = wt[inside]
    xi = pxi.astype(np.int32)
    yi = pyi.astype(np.int32)
    fx = pxi - xi
    fy = pyi - yi
    idx = yi * w + xi
    hw = h * w
    flat = plane.ravel()
    flat += np.bincount(idx, weights=wv * (1.0 - fx) * (1.0 - fy), minlength=hw).astype(np.float32)
    flat += np.bincount(idx + 1, weights=wv * fx * (1.0 - fy), minlength=hw).astype(np.float32)
    flat += np.bincount(idx + w, weights=wv * (1.0 - fx) * fy, minlength=hw).astype(np.float32)
    flat += np.bincount(idx + w + 1, weights=wv * fx * fy, minlength=hw).astype(np.float32)


def _splat_segments_hdr_fast(
    buf: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    weights: np.ndarray,
    rgb: tuple[float, float, float],
    n_samples: int = 0,
) -> None:
    """Vectorized crisp line-segment accumulation into ``(H, W, 3)`` float32 HDR buffer."""
    h, w, _ = buf.shape
    if len(x0) == 0:
        return
    ok = (
        np.isfinite(x0)
        & np.isfinite(y0)
        & np.isfinite(x1)
        & np.isfinite(y1)
        & (np.maximum(x0, x1) >= -2.0)
        & (np.minimum(x0, x1) <= w + 1.0)
        & (np.maximum(y0, y1) >= -2.0)
        & (np.minimum(y0, y1) <= h + 1.0)
    )
    if not np.any(ok):
        return
    x0f = x0[ok].astype(np.float32, copy=False)
    y0f = y0[ok].astype(np.float32, copy=False)
    x1f = x1[ok].astype(np.float32, copy=False)
    y1f = y1[ok].astype(np.float32, copy=False)
    wtf = weights[ok].astype(np.float32, copy=False)
    dx = x1f - x0f
    dy = y1f - y0f
    plane = np.zeros((h, w), dtype=np.float32)

    if n_samples > 0:
        steps = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
        chunk = max(1024, int(4_500_000 // n_samples))
        for s in range(0, len(x0f), chunk):
            e = s + chunk
            px = (x0f[s:e, None] + dx[s:e, None] * steps[None, :]).ravel()
            py = (y0f[s:e, None] + dy[s:e, None] * steps[None, :]).ravel()
            wv = np.repeat(wtf[s:e], n_samples)
            _splat_plane_bincount(plane, px, py, wv)
    else:
        seg_len = np.hypot(dx, dy)
        scale_ref = w / 1280.0
        edges = [
            0.0,
            18.0 * scale_ref,
            64.0 * scale_ref,
            220.0 * scale_ref,
            640.0 * scale_ref,
            8000.0,
        ]
        for b_lo, b_hi in zip(edges[:-1], edges[1:]):
            m = (seg_len >= b_lo) & (seg_len < b_hi)
            if not np.any(m):
                continue
            bx0, by0 = x0f[m], y0f[m]
            bdx, bdy = dx[m], dy[m]
            bsl = seg_len[m]
            bw = wtf[m]
            max_sl = float(np.max(bsl))
            ns = max(4, min(2000, int(math.ceil(min(b_hi, max_sl) * 1.15))))
            t_arr = np.linspace(0.0, 1.0, ns, dtype=np.float32)
            norm_step = max_sl / max(1, ns)
            chunk = max(128, int(4_000_000 // ns))
            for s in range(0, len(bx0), chunk):
                e = s + chunk
                px = (bx0[s:e, None] + bdx[s:e, None] * t_arr[None, :]).ravel()
                py = (by0[s:e, None] + bdy[s:e, None] * t_arr[None, :]).ravel()
                dens = (bsl[s:e] / max(1, ns)) * bw[s:e] / max(0.35, norm_step)
                wv = np.repeat(dens, ns)
                _splat_plane_bincount(plane, px, py, wv)

    buf[..., 0] += plane * rgb[0]
    buf[..., 1] += plane * rgb[1]
    buf[..., 2] += plane * rgb[2]


# ---------------------------------------------------------------------------
# QHD-scaled HUD, Scrim & Pre-rendered MathJax helpers (s = w / 1280.0)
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


def _fade_in_out(u: float, fi: float = 0.08, fo: float = 0.06) -> float:
    return min(smoothstep(u / max(1e-4, fi)), smoothstep((1.0 - u) / max(1e-4, fo)))


def _draw_left_scrim_qhd(
    im: Image.Image,
    width_720: int = 380,
    y0_720: int = 0,
    y1_720: int = 588,
    alpha: float = 1.0,
) -> None:
    """Draw feathered left-hand obsidian scrim scaled cleanly by ``s = w / 1280.0``."""
    a = clamp01(alpha)
    if a <= 0.02:
        return
    w, h = im.size
    s = w / 1280.0
    sw = min(w, max(1, int(round(width_720 * s))))
    y0 = max(0, int(round(y0_720 * s)))
    y1 = min(int(round(590 * s)), int(round(y1_720 * s)))
    y1 = min(h, y1)
    sh = max(1, y1 - y0)
    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.48, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = np.clip((1.0 - ys) / 0.16, 0.0, 1.0)
    fy = fy * fy * (3.0 - 2.0 * fy)
    arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = BG_RGB
    arr[..., 3] = (228.0 * a * (fy[:, None] * fx[None, :])).astype(np.uint8)
    patch = im.crop((0, y0, sw, y1)).convert("RGBA")
    im.paste(
        Image.alpha_composite(patch, Image.fromarray(arr, mode="RGBA")).convert("RGB"),
        (0, y0),
    )


def _apply_alpha_rgba(img: Image.Image, alpha: float) -> Image.Image:
    a = clamp01(alpha)
    if a >= 0.995:
        return img
    out = img.copy()
    ch_a = out.getchannel("A").point(lambda v: int(round(v * a)))
    out.putalpha(ch_a)
    return out


def _paste_left_math_cached(
    im: Image.Image,
    items: list[tuple[str, Image.Image, float]],
    x_720: int = 48,
    y_start_720: int = 128,
    gap_720: int = 12,
) -> None:
    """Paste pre-rendered ``(caption, rgba_img, alpha)`` MathJax rows scaled by ``w / 1280.0``."""
    w, h = im.size
    s = w / 1280.0
    x0 = int(round(x_720 * s))
    y = int(round(y_start_720 * s))
    safe_y = int(round(580 * s))
    lbl_h = int(round(18 * s))
    gap = int(round(gap_720 * s))
    f_lbl = _load_font(max(12, int(round(14 * s))), bold=True)
    d = ImageDraw.Draw(im, "RGBA")
    for lbl, eq_raw, al in items:
        a = clamp01(al)
        if a <= 0.02:
            y += (lbl_h if lbl else 0) + eq_raw.height + gap
            continue
        block_h = (lbl_h if lbl else 0) + eq_raw.height
        if y + block_h > safe_y:
            break
        if lbl:
            d.text((x0, y), lbl, font=f_lbl, fill=(176, 190, 212, int(round(235 * a))))
            y += lbl_h
        eq = _apply_alpha_rgba(eq_raw, a)
        cx1 = min(w, x0 + eq.width)
        cy1 = min(h, y + eq.height)
        if cx1 > x0 and cy1 > y:
            sub_eq = eq.crop((0, 0, cx1 - x0, cy1 - y))
            patch = im.crop((x0, y, cx1, cy1)).convert("RGBA")
            im.paste(Image.alpha_composite(patch, sub_eq).convert("RGB"), (x0, y))
        y += eq_raw.height + gap


def _precache_mathjax(scale: float, proofs: dict[str, object]) -> dict[str, Image.Image]:
    """Pre-render all Episode 3 MathJax RGBA images on the main process before Pool fork."""
    ob = proofs["k14_obstruction"]  # type: ignore[index]
    gap_m1 = float(ob["p_minus1_min_dist"])
    gap_15 = float(ob["p_plus15_min_dist"])
    halo = max(2, int(round(3 * scale)))

    def _rj(tex: str, ex_720: float, col: tuple[int, int, int]) -> Image.Image:
        return render_mathjax_rgba(tex, ex_px=ex_720 * scale, color=col, display=True, halo_px=halo)

    cache: dict[str, Image.Image] = {
        "w_prog": _rj(r"[\,\varphi^{-5},\;\dots,\;1\,]", 16.5, EXPLORER_GOLD),
        "w_ratio": _rj(r"\frac{g_{m+1}}{g_m} = \varphi", 16.5, EXPLORER_WHITE),
        "roof_alpha": _rj(
            r"\alpha = \arcsin(\varphi^{-3}) \approx 13.655^\circ", 16.5, EXPLORER_GOLD
        ),
        "roof_tan": _rj(r"\tan\alpha = \frac{1}{2\varphi^{3/2}}", 17.0, EXPLORER_WHITE),
        "k14_g0": _rj(r"g_0 = \varphi^{-8}", 16.5, EXPLORER_TEAL),
        "k14_lucas": _rj(r"2,\,1,\,3,\,4,\,7,\,11,\,18,\,29", 12.2, EXPLORER_WHITE),
        "ob_left": _rj(rf"{gap_m1 * 1e5:.2f} \times 10^{{-5}}", 18.0, EXPLORER_CORAL),
        "ob_right": _rj(rf"{gap_15 * 1e3:.2f} \times 10^{{-3}}", 18.0, EXPLORER_CORAL),
        "sky_alpha": _rj(
            r"\alpha = \arcsin(\varphi^{-3}) \approx 13.655^\circ", 16.0, EXPLORER_WHITE
        ),
        "phi_17_13": _rj(
            r"\frac{z_{17}}{z_{13}} = \frac{0.343561}{0.212332} = \varphi", 15.5, EXPLORER_GOLD
        ),
        "phi_16_17": _rj(
            r"\frac{z_{16}}{z_{17}} = \frac{0.555893}{0.343561} = \varphi", 15.5, EXPLORER_WHITE
        ),
    }
    for ti in range(5):
        num = rf"|\mathrm{{P{ti + 1}}}\,\mathrm{{P{ti + 2}}}|"
        den = rf"|\mathrm{{P{ti}}}\,\mathrm{{P{ti + 1}}}|"
        tex = rf"\frac{{{num}}}{{{den}}} = \varphi"
        cache[f"triple_{ti}"] = _rj(tex, 16.0, EXPLORER_GOLD)
    return cache


# ---------------------------------------------------------------------------
# Precomputed geometry helpers (main process -> Pool workers)
# ---------------------------------------------------------------------------


def _build_zigzag_data() -> dict[str, object]:
    """Precompute real orbit_1143 zigzag reversal path & background chords."""
    d = np.load(WAVE_DIR / "sections" / "orbit_1143.npz")
    tri = np.asarray(d["triples"], dtype=np.int32)
    pt_x = np.asarray(d["pt_x"], dtype=np.float64)
    core_mask = np.abs(pt_x) <= 3.6
    adj: dict[int, list[tuple[int, int]]] = {}
    for a, b, c in tri:
        ia, ib, ic = int(a), int(b), int(c)
        if core_mask[ia] and core_mask[ib] and core_mask[ic]:
            adj.setdefault(ia, []).append((ib, ic))
            adj.setdefault(ic, []).append((ib, ia))
    v_idx = int(np.argmin(np.abs(pt_x)))
    edges: list[tuple[float, float]] = []
    pts_set: set[int] = {v_idx}
    cur = v_idx
    last_dir = 0
    rng = np.random.default_rng(7)
    for _ in range(18):
        opts = adj.get(cur, [])
        if not opts:
            break
        revs = [o for o in opts if last_dir == 0 or (pt_x[o[1]] - pt_x[cur]) * last_dir < 0]
        pick_pool = revs if revs else opts
        good = [o for o in pick_pool if 0.28 <= abs(pt_x[o[1]] - pt_x[cur]) <= 2.9]
        pool = good if good else pick_pool
        mid, nxt = pool[int(rng.integers(0, len(pool)))]
        last_dir = 1 if pt_x[nxt] > pt_x[cur] else -1
        edges.append((float(pt_x[cur]), float(pt_x[mid])))
        edges.append((float(pt_x[mid]), float(pt_x[nxt])))
        pts_set.update((cur, mid, nxt))
        cur = nxt

    step_t = max(1, len(tri) // 260)
    bg_chords: list[tuple[float, float, int]] = []
    for k_i, (a, _b, c) in enumerate(tri[::step_t]):
        xa, xc = float(pt_x[a]), float(pt_x[c])
        if abs(xa) <= 3.65 and abs(xc) <= 3.65:
            bg_chords.append((xa, xc, k_i % 9))

    core_x = pt_x[core_mask][::18].astype(np.float64)
    z_pts_x = [float(pt_x[pi]) for pi in sorted(pts_set)]
    return {
        "edges": edges[:14],
        "bg_chords": bg_chords,
        "core_x": core_x,
        "z_pts_x": z_pts_x,
    }


def _build_obstruction_bundle(proofs: dict[str, object]) -> dict[str, object]:
    """Pre-extract local background curves around P_-1 and P_15 for fast QHD rendering."""
    ob = proofs["k14_obstruction"]  # type: ignore[index]
    pm1_x = float(ob["p_minus1_x"])
    p15_x = float(ob["p_plus15_x"])
    gap_m1 = float(ob["p_minus1_min_dist"])
    gap_15 = float(ob["p_plus15_min_dist"])
    c_id = int(str(ob["p_minus1_nearest"]).lstrip("C"))
    l_id = int(str(ob["p_plus15_nearest"]).lstrip("L"))

    with np.load(RUNS_DIR / "l3_structures_sigs.npz") as sigs:
        lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
        csigs = np.asarray(sigs["csigs"], dtype=np.float64)

    c_main = tuple(float(v) for v in csigs[c_id])
    near_circs: list[tuple[float, float, float]] = []
    hx_m1_max = 6.5e-4
    for j in range(0, len(csigs), 6):
        if j == c_id:
            continue
        bx_c, by_c, br = float(csigs[j, 0]), float(csigs[j, 1]), float(csigs[j, 2])
        if abs(math.hypot(pm1_x - bx_c, Y_3265 - by_c) - br) < hx_m1_max * 1.5:
            near_circs.append((bx_c, by_c, br))

    l_main = tuple(float(v) for v in lsigs[l_id])
    near_lines: list[tuple[float, float, float]] = []
    hx_15_max = 3.8e-2
    for j in range(0, len(lsigs), 4):
        a, b, c = float(lsigs[j, 0]), float(lsigs[j, 1]), float(lsigs[j, 2])
        nrm = math.hypot(a, b)
        if nrm > 1e-12 and abs((a * p15_x + b * Y_3265 + c) / nrm) < hx_15_max * 1.5:
            near_lines.append((a / nrm, b / nrm, c / nrm))

    return {
        "pm1_x": pm1_x,
        "p15_x": p15_x,
        "gap_m1": gap_m1,
        "gap_15": gap_15,
        "c_main": c_main,
        "near_circs": near_circs,
        "l_main": l_main,
        "near_lines": near_lines,
    }


def _precompute_ray_bundle(rays: dict[str, np.ndarray]) -> dict[str, object]:
    """Expand D2 rays & precompute hero-node intersection subsets once before fork."""
    m7 = rays["k"] >= 7
    p0_7, dn_7, kk_7 = _expand_rays_d2(
        rays["ax"][m7],
        rays["ay"][m7],
        rays["tx"][m7],
        rays["ty"][m7],
        rays["tz"][m7],
        rays["k"][m7],
    )
    m9 = rays["k"] >= 9
    p0_9, dn_9, kk_9 = _expand_rays_d2(
        rays["ax"][m9],
        rays["ay"][m9],
        rays["tx"][m9],
        rays["ty"][m9],
        rays["tz"][m9],
        rays["k"][m9],
    )
    m11 = kk_9 >= 11
    p0_11, dn_11, kk_11 = p0_9[m11], dn_9[m11], kk_9[m11]

    m3265 = rays["orbit_id"] == 3265
    p0_3265, dn_3265, kk_3265 = _expand_rays_d2(
        rays["ax"][m3265],
        rays["ay"][m3265],
        rays["tx"][m3265],
        rays["ty"][m3265],
        rays["tz"][m3265],
        rays["k"][m3265],
    )

    hero_hits_9: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float], float]] = []
    for node_xyz, rgb_n, w_n in HERO_NODES:
        nv = np.array(node_xyz, dtype=np.float64)
        v = nv[None, :] - p0_9
        t_c = np.sum(v * dn_9, axis=1)
        d_c = np.linalg.norm(v - t_c[:, None] * dn_9, axis=1)
        hit = (d_c < 0.015) & (t_c >= -0.05)
        hero_hits_9.append((p0_9[hit], dn_9[hit], rgb_n, w_n))

    triad_nodes = (
        ((0.5, math.sqrt(3.0), 0.343561), EXPLORER_GOLD),
        ((0.5, math.sqrt(3.0), 0.212332), EXPLORER_TEAL),
        ((0.0, math.sqrt(15.0) * 0.5, 0.555893), EXPLORER_WHITE),
        ((math.sqrt(5.0) * 0.5, 0.0, 0.555893), EXPLORER_WHITE),
    )
    triad_segs: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = []
    for node, col in triad_nodes:
        nv = np.array(node, dtype=np.float64)
        v = nv[None, :] - p0_9
        t_c = np.sum(v * dn_9, axis=1)
        dd = np.linalg.norm(v - t_c[:, None] * dn_9, axis=1)
        hits = np.flatnonzero((dd < 0.015) & (t_c >= -0.05))
        for hi in hits:
            p_start = p0_9[hi]
            p_end = p_start + (float(t_c[hi]) + 1.35) * dn_9[hi]
            triad_segs.append((p_start, p_end, col))

    # Precompute compact float32 ortho elevation arrays for Act 4
    ax = rays["ax"].astype(np.float32)
    tx = rays["tx"].astype(np.float32)
    tz = rays["tz"].astype(np.float32)
    dx = tx - ax
    dz = tz
    seg_len = np.maximum(1e-6, np.hypot(dx, dz))
    ext = np.minimum(14.0, np.maximum(seg_len, 4.5)).astype(np.float32)
    ux = (dx / seg_len).astype(np.float32)
    uz = (dz / seg_len).astype(np.float32)
    kk = rays["k"].astype(np.int8)
    mult = rays["mult"].astype(np.float32)

    return {
        "p0_7": p0_7,
        "dn_7": dn_7,
        "kk_7": kk_7,
        "p0_9": p0_9,
        "dn_9": dn_9,
        "kk_9": kk_9,
        "p0_11": p0_11,
        "dn_11": dn_11,
        "kk_11": kk_11,
        "p0_3265": p0_3265,
        "dn_3265": dn_3265,
        "kk_3265": kk_3265,
        "hero_hits_9": hero_hits_9,
        "triad_segs": triad_segs,
        "ortho": {
            "ax": ax,
            "ax_end": (ax + ux * ext).astype(np.float32),
            "z_end": (uz * ext).astype(np.float32),
            "k": kk,
            "mult": mult,
        },
    }


def _load_shared_hub_xy(
    proofs: dict[str, object],
) -> tuple[list[str], dict[str, tuple[float, float]]]:
    m2 = build_level(2)
    l2_xy = {m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points}
    hubs = [name for name, _ in proofs["k14_obstruction"]["shared_l2_hubs"][:9]]  # type: ignore[index]
    return hubs, l2_xy


# ---------------------------------------------------------------------------
# Worker State (initialized once per pool process via fork/initargs)
# ---------------------------------------------------------------------------

_W: dict[str, object] = {}


def _init_worker(
    w: int,
    h: int,
    l2: dict[str, object],
    b0: OrbitRangeBundle,
    b3265: OrbitRangeBundle,
    mj: dict[str, Image.Image],
    zigzag: dict[str, object],
    ob: dict[str, object],
    ray_b: dict[str, object],
    hub_names: list[str],
    l2_xy: dict[str, tuple[float, float]],
    aerial_nodes: np.ndarray,
) -> None:
    _W.clear()
    _W.update(
        {
            "w": w,
            "h": h,
            "l2": l2,
            "b0": b0,
            "b3265": b3265,
            "mj": mj,
            "zigzag": zigzag,
            "ob": ob,
            "ray_b": ray_b,
            "hub_names": hub_names,
            "l2_xy": l2_xy,
            "aerial_nodes": aerial_nodes,
        }
    )


# ---------------------------------------------------------------------------
# ACT 1 — Zero-Text Hook Glide, L2 Orientation & 18.64Q -> 5.65M Filter
# ---------------------------------------------------------------------------


def _render_hook_glide(u: float, w: int, h: int) -> Image.Image:
    """100% Zero-Text continuous 3D glide along unfilled arches toward the crystal crown."""
    b0: OrbitRangeBundle = _W["b0"]  # type: ignore[assignment]
    b3265: OrbitRangeBundle = _W["b3265"]  # type: ignore[assignment]
    ray_b: dict[str, object] = _W["ray_b"]  # type: ignore[assignment]

    eu = smoothstep(u)
    az_deg = _lerp(-128.0, -104.0, eu)
    el_deg = _lerp(14.5, 22.0, eu)
    dist = _log_lerp(8.9, 6.2, eu)
    target = (_lerp(0.32, 0.56, eu), math.sqrt(3.0) * _lerp(0.46, 0.58, eu), _lerp(0.32, 0.42, eu))
    cam, fwd, right, up = _cam_basis(math.radians(az_deg), math.radians(el_deg), dist, target)
    fov_px = w * 1.18

    hdr = np.zeros((h, w, 3), dtype=np.float32)
    p0_9: np.ndarray = ray_b["p0_9"]  # type: ignore[assignment]
    dn_9: np.ndarray = ray_b["dn_9"]  # type: ignore[assignment]
    kk_9: np.ndarray = ray_b["kk_9"]  # type: ignore[assignment]
    ray_reach = _lerp(9.5, 14.5, smoothstep(u / 0.55))
    q0, q1, keep = _clip_ray_to_z_and_xy(p0_9, p0_9 + dn_9 * ray_reach, cam, fwd)
    if len(q0):
        x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, w, h, fov_px)
        x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, w, h, fov_px)
        wt = np.where(kk_9[keep] >= 12, 0.16, np.where(kk_9[keep] >= 11, 0.075, 0.026)).astype(
            np.float32
        )
        _splat_segments_hdr_fast(hdr, x0, y0, x1, y1, wt, (0.38, 0.80, 1.0))

    hero_hits: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float], float]] = ray_b[
        "hero_hits_9"
    ]  # type: ignore[assignment]
    for hp0, hdn, rgb_n, w_n in hero_hits:
        if len(hp0) == 0:
            continue
        hc0, hc1, _ = _clip_ray_to_z_and_xy(hp0, hp0 + hdn * 11.0, cam, fwd)
        if len(hc0):
            hx0, hy0, _ = _proj_pts(hc0, cam, fwd, right, up, w, h, fov_px)
            hx1, hy1, _ = _proj_pts(hc1, cam, fwd, right, up, w, h, fov_px)
            _splat_segments_hdr_fast(
                hdr, hx0, hy0, hx1, hy1, np.full(len(hc0), w_n * 1.15, np.float32), rgb_n
            )
    base_rgb = _tonemap_hdr(hdr, exposure=1.24, gamma=0.92)

    ec = ExplorerCanvas(w, h, ss=2, transparent=True)
    fov_ss = fov_px * ec.ss
    _draw_l2_floor_3d(
        ec, b0, cam, fwd, right, up, fov_ss, clip_hx=11.0, clip_hy=8.0, alpha_scale=0.95
    )
    for rec in b0.mandala_lines:
        abc: tuple[float, float, float] = rec["abc"]  # type: ignore[assignment]
        seg = _clip_line_to_rect(*abc, 11.0, 8.0)
        if seg:
            arr = np.array([[seg[0][0], seg[0][1], 0.0], [seg[1][0], seg[1][1], 0.0]])
            _draw_polyline_3d(ec, arr, cam, fwd, right, up, fov_ss, EXPLORER_LINE, 125, 1.35)
    for rec in b0.mandala_circs:
        _draw_polyline_3d(
            ec,
            _circle_pts_xy(float(rec["cx"]), float(rec["cy"]), float(rec["r"]), 180),  # type: ignore[arg-type]
            cam,
            fwd,
            right,
            up,
            fov_ss,
            EXPLORER_CIRCLE,
            142,
            1.45,
            closed=True,
        )

    arch_prog = smoothstep(u / 0.36)
    roof_prog = smoothstep((u - 0.14) / 0.42)
    for bundle, max_w_px, line_w_px, al_arch in (
        (b0, 3.6, 2.75, 250),
        (b3265, 3.2, 2.55, 235),
    ):
        for wing in bundle.wings:
            ux, uy = wing.u_hat
            k_seg = bundle.k_segments
            for m in range(k_seg):
                p0, p1 = wing.pts_xy[m], wing.pts_xy[m + 1]
                col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
                _draw_polyline_3d(
                    ec,
                    np.array([[p0[0], p0[1], 0.0], [p1[0], p1[1], 0.0]]),
                    cam,
                    fwd,
                    right,
                    up,
                    fov_ss,
                    col,
                    220,
                    max_w_px,
                )
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                rad = 0.5 * math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if rad > 9.0:
                    continue
                mp_seg = clamp01(0.35 + 0.65 * arch_prog)
                n_s = max(12, int(round(56 * mp_seg)))
                th = np.linspace(math.pi, math.pi * (1.0 - mp_seg), n_s)
                arch = np.zeros((n_s, 3), dtype=np.float64)
                arch[:, 0] = mx + rad * np.cos(th) * ux
                arch[:, 1] = my + rad * np.cos(th) * uy
                arch[:, 2] = rad * np.sin(th)
                _draw_polyline_3d(ec, arch, cam, fwd, right, up, fov_ss, col, al_arch, line_w_px)

            d0 = math.hypot(
                wing.pts_xy[1][0] - wing.pts_xy[0][0], wing.pts_xy[1][1] - wing.pts_xy[0][1]
            )
            p_inf = (wing.pts_xy[0][0] - d0 * PHI * ux, wing.pts_xy[0][1] - d0 * PHI * uy)
            pl0, pl1 = wing.pts_xy[-2], wing.pts_xy[-1]
            ml_x, ml_y = 0.5 * (pl0[0] + pl1[0]), 0.5 * (pl0[1] + pl1[1])
            r_last = min(9.0, 0.5 * math.hypot(pl1[0] - pl0[0], pl1[1] - pl0[1]))
            if bundle is b3265:
                ray_len = 9.5
                t_end = (
                    p_inf[0] + ray_len * COS_ALPHA_ROOF * ux,
                    p_inf[1] + ray_len * COS_ALPHA_ROOF * uy,
                    ray_len * SIN_ALPHA_ROOF,
                )
            else:
                t_end = (
                    ml_x - r_last * SIN_ALPHA_ROOF * ux,
                    ml_y - r_last * SIN_ALPHA_ROOF * uy,
                    r_last * COS_ALPHA_ROOF,
                )
            rp = clamp01(0.28 + 0.72 * roof_prog)
            cur_end = (
                _lerp(p_inf[0], t_end[0], rp),
                _lerp(p_inf[1], t_end[1], rp),
                _lerp(0.0, t_end[2], rp),
            )
            _draw_polyline_3d(
                ec,
                np.array([[p_inf[0], p_inf[1], 0.0], list(cur_end)]),
                cam,
                fwd,
                right,
                up,
                fov_ss,
                EXPLORER_WHITE,
                245,
                2.65,
            )
            _draw_pt_3d(
                ec, (p_inf[0], p_inf[1], 0.0), cam, fwd, right, up, fov_ss, 2.8, 1.4, EXPLORER_TEAL
            )
            max_s = (cur_end[0] - p_inf[0]) * ux + (cur_end[1] - p_inf[1]) * uy
            for m in range(k_seg):
                p0, p1 = wing.pts_xy[m], wing.pts_xy[m + 1]
                rm = 0.5 * math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if rm > 9.0:
                    continue
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                kiss = (
                    mx - rm * SIN_ALPHA_ROOF * ux,
                    my - rm * SIN_ALPHA_ROOF * uy,
                    rm * COS_ALPHA_ROOF,
                )
                sm = (kiss[0] - p_inf[0]) * ux + (kiss[1] - p_inf[1]) * uy
                if sm <= max_s + 1e-4:
                    _draw_pt_3d(ec, kiss, cam, fwd, right, up, fov_ss, 2.6, 1.3, EXPLORER_WHITE)

    pulse = 1.0 + 0.14 * math.sin(u * 2.0 * math.pi * 1.5)
    for (xyz, _, _), col, rr in zip(
        HERO_NODES,
        (EXPLORER_GOLD, EXPLORER_TEAL, EXPLORER_GOLD, EXPLORER_WHITE, EXPLORER_WHITE),
        (4.8, 3.6, 4.2, 4.2, 3.8),
    ):
        _draw_pt_3d(ec, xyz, cam, fwd, right, up, fov_ss, rr * pulse, 1.8, col, 255)

    ov = ec.img.resize((w, h), Image.Resampling.LANCZOS)
    return Image.alpha_composite(base_rgb.convert("RGBA"), ov).convert("RGB")


def _render_l2_orientation(u: float, w: int, h: int) -> Image.Image:
    """Real build_level(2) animated reveal: k_max=3 on [ C E ], ZERO arches in 2D."""
    l2: dict[str, object] = _W["l2"]  # type: ignore[assignment]
    pts: dict[str, tuple[float, float]] = l2["pts"]  # type: ignore[assignment]
    lines: list[tuple[str, tuple[float, float], tuple[float, float]]] = l2["lines"]  # type: ignore[assignment]
    circs: list[tuple[str, tuple[float, float], float]] = l2["circs"]  # type: ignore[assignment]

    eu = smoothstep(u)
    cx = _lerp(-2.05, -2.30, eu)
    cy = _lerp(0.14, 0.06, eu)
    hx = _log_lerp(5.15, 4.55, eu)
    ec = ExplorerCanvas(w, h, ss=2)

    l_prog = smoothstep(u / 0.34)
    c_prog = smoothstep((u - 0.10) / 0.34)
    for idx, (lid, p1, p2) in enumerate(lines):
        if lid == "[ C E ]":
            continue
        lp = clamp01(l_prog * len(lines) - idx * 0.55)
        if lp > 0.01:
            ec.draw_ray_line(
                p1, p2, lp, cx, cy, hx, GRAY_LINE, alpha=92, width_px=1.2, tip_glow=False
            )
    if c_prog > 0.01:
        ca = int(round(84 * c_prog))
        for _, ctr, rr in circs:
            ec.draw_circle_static(ctr, rr, cx, cy, hx, GRAY_CIRC, alpha=ca, width_px=1.15)
    ec.draw_circle_static((-0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=110, width_px=1.4)
    ec.draw_circle_static((0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=110, width_px=1.4)

    ce_prog = smoothstep((u - 0.22) / 0.24)
    c_pt, e_pt = pts["C"], pts["E"]
    if ce_prog > 0.01:
        ec.draw_ray_line(
            c_pt, e_pt, ce_prog, cx, cy, hx, EXPLORER_LINE, alpha=235, width_px=2.3, tip_glow=False
        )

    range_ids = ["I5", "K4", "C", "E"]
    seg_f = smoothstep((u - 0.36) / 0.34) * 3.0
    for i in range(3):
        sp = clamp01(seg_f - i)
        if sp > 0.01:
            col = EXPLORER_GOLD if i % 2 == 0 else EXPLORER_AMBER
            ec.draw_segment(
                pts[range_ids[i]],
                pts[range_ids[i + 1]],
                cx,
                cy,
                hx,
                color=col,
                width_px=5.0,
                progress=sp,
            )

    pt_alpha = int(round(185 * smoothstep((u - 0.14) / 0.25)))
    if pt_alpha > 4:
        for pid, (px, py) in pts.items():
            if pid in ("A", "B") or pid in range_ids:
                continue
            ec.draw_point(px, py, cx, cy, hx, radius_px=2.0, ring_px=1.1, alpha=pt_alpha)
    for i, pid in enumerate(range_ids):
        if seg_f >= i - 0.05:
            ec.draw_point(*pts[pid], cx, cy, hx, radius_px=PT_R_720 + 0.6, ring_px=PT_RING_720)
    for sid in ("A", "B"):
        ec.draw_point(
            *pts[sid], cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
        )

    lbl_a = int(round(255 * smoothstep((u - 0.42) / 0.22)))
    if lbl_a > 6:
        offsets = {
            "I5": (-18.0, -24.0),
            "K4": (-24.0, 22.0),
            "C": (-12.0, -24.0),
            "E": (16.0, 18.0),
            "A": (-16.0, 20.0),
            "B": (14.0, 20.0),
        }
        for pid, off in offsets.items():
            col = EXPLORER_SEED if pid in ("A", "B") else EXPLORER_WHITE
            ec.draw_label(
                *pts[pid], pid, cx, cy, hx, offset_px=off, size_px=18.0, color=col, alpha=lbl_a
            )

    im = ec.finish()
    ta = _fade_in_out(u, 0.08, 0.06)
    draw_tv_overlay(
        im, title="Level 2 Ceiling", kicker="ORIENTATION  ·  NO ARCHES IN 2D", title_alpha=ta
    )
    draw_left_tally(
        im,
        points=203,
        lines=10,
        circles=16,
        alpha=ta,
        y_top_720=122,
        extras=[
            ("MAX LADDER", "3 steps", EXPLORER_GOLD),
            ("LADDERS (4+ STEPS)", "0", EXPLORER_CORAL),
            ("AERIAL TOWERS", "0", EXPLORER_CORAL),
        ],
    )
    return im


def _render_filter_zigzag_vs_mono(u: float, w: int, h: int) -> Image.Image:
    """Real orbit_1143 zigzag leaps vs monotonic orbit_0000 k=6 ladder (ZERO arches)."""
    b0: OrbitRangeBundle = _W["b0"]  # type: ignore[assignment]
    zz: dict[str, object] = _W["zigzag"]  # type: ignore[assignment]
    edges: list[tuple[float, float]] = zz["edges"]  # type: ignore[assignment]
    bg_chords: list[tuple[float, float, int]] = zz["bg_chords"]  # type: ignore[assignment]
    core_x: np.ndarray = zz["core_x"]  # type: ignore[assignment]
    z_pts_x: list[float] = zz["z_pts_x"]  # type: ignore[assignment]

    ec = ExplorerCanvas(w, h, ss=2)
    sc = ec.scale

    def _zx(xv: float) -> float:
        return (450.0 + (xv + 3.7) / 7.4 * 780.0) * sc

    cy_zig = 160.0 * sc
    ec.d.line(
        [(430 * sc, cy_zig), (1250 * sc, cy_zig)],
        fill=(*EXPLORER_LINE, 165),
        width=max(1, int(round(2.0 * sc))),
    )

    bg_a = int(round(36 * smoothstep(u / 0.25)))
    if bg_a > 2:
        for xa, xc, lane in bg_chords:
            sx0, sx1 = _zx(xa), _zx(xc)
            if abs(sx1 - sx0) < 6 * sc:
                continue
            yt = cy_zig + (10 + lane * 19) * sc
            ec.d.line(
                [(sx0, yt), (sx1, yt)],
                fill=(*EXPLORER_CORAL, bg_a),
                width=max(1, int(round(sc * 0.6))),
            )

    n_z = len(edges)
    z_prog = smoothstep(u / 0.56) * n_z
    y_step = 11.5 * sc
    prev_y = cy_zig
    for idx in range(n_z):
        seg_p = clamp01(z_prog - idx)
        if seg_p <= 0.01:
            break
        xa, xb = edges[idx]
        sx0, sx1 = _zx(xa), _zx(xb)
        cur_y = cy_zig + (idx + 1) * y_step
        fwd = sx1 >= sx0
        col = EXPLORER_CORAL if not fwd else EXPLORER_AMBER
        drop_p = clamp01(seg_p / 0.28)
        horiz_p = clamp01((seg_p - 0.28) / 0.72)
        ec.d.line(
            [(sx0, prev_y), (sx0, _lerp(prev_y, cur_y, drop_p))],
            fill=(*col, 140),
            width=max(1, int(round(1.3 * sc))),
        )
        if horiz_p > 0.01:
            ex = _lerp(sx0, sx1, horiz_p)
            ec.d.line(
                [(sx0, cur_y), (ex, cur_y)],
                fill=(*col, 235),
                width=max(2, int(round(2.6 * sc))),
            )
            if horiz_p > 0.90:
                sgn = -1.0 if fwd else 1.0
                ec.d.line(
                    [(sx1, cur_y), (sx1 + sgn * 7 * sc, cur_y - 4 * sc)],
                    fill=(*col, 240),
                    width=max(1, int(round(1.8 * sc))),
                )
                ec.d.line(
                    [(sx1, cur_y), (sx1 + sgn * 7 * sc, cur_y + 4 * sc)],
                    fill=(*col, 240),
                    width=max(1, int(round(1.8 * sc))),
                )
        prev_y = cur_y

    dot_r = max(1.0, 1.3 * sc)
    for xv in core_x:
        sx = _zx(float(xv))
        ec.d.ellipse(
            [sx - dot_r, cy_zig - dot_r, sx + dot_r, cy_zig + dot_r], fill=(*EXPLORER_WHITE, 120)
        )
    for xv in z_pts_x:
        sx = _zx(xv)
        ro = (PT_R_720 + PT_RING_720) * sc
        rc = PT_R_720 * sc
        ec.d.ellipse([sx - ro, cy_zig - ro, sx + ro, cy_zig + ro], fill=(*BG_RGB, 255))
        ec.d.ellipse([sx - rc, cy_zig - rc, sx + rc, cy_zig + rc], fill=(*EXPLORER_WHITE, 255))

    vx = _zx(0.0)
    ec.d.text(
        (vx - 8 * sc, cy_zig - 28 * sc),
        "V",
        font=_load_font(max(12, int(round(17 * sc))), bold=True),
        fill=(*EXPLORER_WHITE, 245),
        stroke_width=max(2, int(round(2.5 * sc))),
        stroke_fill=(*BG_RGB, 240),
    )

    cy_mono = 472.0 * sc
    ec.d.line(
        [(430 * sc, cy_mono), (1250 * sc, cy_mono)],
        fill=(*EXPLORER_LINE, 165),
        width=max(1, int(round(2.0 * sc))),
    )
    ec.d.line(
        [(450 * sc, 378 * sc), (1230 * sc, 378 * sc)],
        fill=(86, 106, 134, 130),
        width=max(1, int(round(1.0 * sc))),
    )

    x_pts = [p[0] for p in b0.pts_xy]
    xmin, xmax = min(x_pts), max(x_pts)
    m_px = [(490.0 + (xv - xmin) / (xmax - xmin) * 700.0) * sc for xv in x_pts]
    m_prog = smoothstep((u - 0.44) / 0.40) * (len(m_px) - 1)
    for i in range(len(m_px) - 1):
        sp = clamp01(m_prog - i)
        if sp <= 0.01:
            break
        col = EXPLORER_GOLD if i % 2 == 0 else EXPLORER_AMBER
        ex = _lerp(m_px[i], m_px[i + 1], sp)
        ec.d.line(
            [(m_px[i], cy_mono), (ex, cy_mono)],
            fill=(*col, 255),
            width=max(2, int(round(5.2 * sc))),
        )

    f_pt = _load_font(max(12, int(round(16 * sc))), bold=True)
    for i, mx in enumerate(m_px):
        if i == 0 or m_prog >= i - 0.02:
            ro = (PT_R_720 + PT_RING_720 + 0.5) * sc
            rc = (PT_R_720 + 0.5) * sc
            ec.d.ellipse([mx - ro, cy_mono - ro, mx + ro, cy_mono + ro], fill=(*BG_RGB, 255))
            ec.d.ellipse(
                [mx - rc, cy_mono - rc, mx + rc, cy_mono + rc], fill=(*EXPLORER_WHITE, 255)
            )
            dy_l = -28 * sc if i % 2 == 0 else 14 * sc
            ec.d.text(
                (mx - 9 * sc, cy_mono + dy_l),
                f"P{i}",
                font=f_pt,
                fill=(*EXPLORER_WHITE, 240),
                stroke_width=max(2, int(round(2.5 * sc))),
                stroke_fill=(*BG_RGB, 240),
            )

    f_sec = _load_font(max(12, int(round(16 * sc))), bold=True)
    ec.d.text(
        (452 * sc, 102 * sc),
        "ZIGZAG REVERSALS  ·  MAX 140 STEPS",
        font=f_sec,
        fill=(*EXPLORER_CORAL, 245),
    )
    mono_a = int(round(245 * smoothstep((u - 0.36) / 0.16)))
    if mono_a > 4:
        ec.d.text(
            (452 * sc, 396 * sc),
            "ONE-WAY MONOTONIC  ·  ZERO BRANCHES",
            font=f_sec,
            fill=(*EXPLORER_GOLD, mono_a),
        )

    im = ec.finish()
    ta = _fade_in_out(u, 0.08, 0.06)
    draw_tv_overlay(im, title="The Filter", kicker="LEVEL 3  ·  ORDER FROM CHAOS", title_alpha=ta)
    draw_left_tally(
        im,
        alpha=ta,
        y_top_720=128,
        custom_rows=[
            ("ZIGZAG CHAINS", "18.64Q", EXPLORER_CORAL),
            ("GOLDEN LADDERS", "5,647,366", EXPLORER_GOLD),
        ],
        extras=[
            ("BRANCH VERTICES", "0", EXPLORER_WHITE),
            ("13-STEP / 14-STEP LADDERS", "32  /  4", EXPLORER_TEAL),
        ],
    )
    return im


def _act1_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    c_l2 = _find_cue(act, "L2_ORIENTATION")
    c_fil = _find_cue(act, "FILTER_ZIGZAG_VS_MONO")
    if t < c_l2[0]:
        return _render_hook_glide(_cue_u(t, (0.0, c_l2[0])), w, h).tobytes()
    if t < c_fil[0]:
        return _render_l2_orientation(_cue_u(t, c_l2), w, h).tobytes()
    return _render_filter_zigzag_vs_mono(_cue_u(t, c_fil), w, h).tobytes()


# ---------------------------------------------------------------------------
# ACT 2 — Warmup: orbit_0000 k=6 -> Triple Spotlight -> D2 Mandala -> 3D
# ---------------------------------------------------------------------------


def _render_warmup_2d_build(u: float, w: int, h: int) -> Image.Image:
    b0: OrbitRangeBundle = _W["b0"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    im = render_range_2d_frame(
        b0,
        phase="build",
        u=u,
        close_cam=(0.62, 0.16, 2.38),
        finale_cam=(-1.25, 0.72, 6.25),
        w=w,
        h=h,
        start_cam=(-0.15, 0.16, 1.35),
    )
    ta = _fade_in_out(u, 0.08, 0.06)
    _draw_left_scrim_qhd(im, width_720=365, y0_720=0, y1_720=395, alpha=ta)
    draw_tv_overlay(im, title="Six-Step Warmup", kicker="PURE 2D  ·  NO ARCHES", title_alpha=ta)
    _paste_left_math_cached(
        im,
        [
            ("PROGRESSION", mj["w_prog"], ta),
            ("STEP RATIO", mj["w_ratio"], ta * smoothstep((u - 0.18) / 0.18)),
        ],
        y_start_720=128,
    )
    return im


def _render_warmup_spotlight(u: float, w: int, h: int) -> Image.Image:
    b0: OrbitRangeBundle = _W["b0"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    im = render_range_2d_frame(
        b0,
        phase="spotlight",
        u=u,
        close_cam=(0.55, 0.12, 2.55),
        finale_cam=(-1.25, 0.72, 6.25),
        w=w,
        h=h,
    )
    ti = min(4, int(u * 5))
    ta = _fade_in_out(u, 0.08, 0.06)
    _draw_left_scrim_qhd(im, width_720=375, y0_720=0, y1_720=465, alpha=ta)
    draw_tv_overlay(im, title="Golden Triple", kicker="LOCKED SPOTLIGHT", title_alpha=ta)
    _paste_left_math_cached(im, [("CONSECUTIVE TRIPLE", mj[f"triple_{ti}"], ta)], y_start_720=126)
    draw_left_tally(
        im,
        alpha=ta,
        y_top_720=290,
        custom_rows=[
            ("ACTIVE TRIPLE", f"{ti + 1} / 5", EXPLORER_GOLD),
            ("OVERLAPPING TRIPLES", "5", EXPLORER_WHITE),
            ("SEGMENTS", "6", EXPLORER_AMBER),
        ],
    )
    return im


def _render_warmup_mandala(u: float, w: int, h: int) -> Image.Image:
    b0: OrbitRangeBundle = _W["b0"]  # type: ignore[assignment]
    if u < 0.22:
        zu = u / 0.22
        im = render_range_2d_frame(
            b0,
            phase="zoom_out",
            u=zu,
            close_cam=(0.55, 0.12, 2.55),
            finale_cam=(-1.85, 0.0, 8.45),
            w=w,
            h=h,
        )
        n_l, n_c, n_a = 4, 3, 7
    else:
        mu = (u - 0.22) / 0.78
        y_u = smoothstep(mu / 0.42)
        x_u = smoothstep((mu - 0.40) / 0.42)
        y_flash = math.sin(math.pi * clamp01(mu / 0.42)) * 0.75 + 0.52 * x_u
        x_flash = math.sin(math.pi * clamp01((mu - 0.40) / 0.42)) * 0.75 + 0.52 * smoothstep(
            (mu - 0.78) / 0.22
        )
        im = render_mandala_2d_frame(
            b0,
            y_mirror_u=y_u,
            x_mirror_u=x_u,
            cx=-1.85,
            cy=0.0,
            half_x=8.45,
            w=w,
            h=h,
            y_axis_flash=clamp01(y_flash),
            x_axis_flash=clamp01(x_flash),
        )
        if x_u > 0.08:
            n_l, n_c, n_a = len(b0.mandala_lines), len(b0.mandala_circs), len(b0.mandala_anchors)
        elif y_u > 0.08:
            n_l = sum(int(r["stage"]) <= 1 for r in b0.mandala_lines)
            n_c = sum(int(r["stage"]) <= 1 for r in b0.mandala_circs)
            n_a = sum(int(r["stage"]) <= 1 for r in b0.mandala_anchors)
        else:
            n_l = sum(int(r["stage"]) == 0 for r in b0.mandala_lines)
            n_c = sum(int(r["stage"]) == 0 for r in b0.mandala_circs)
            n_a = sum(int(r["stage"]) == 0 for r in b0.mandala_anchors)

    ta = _fade_in_out(u, 0.08, 0.06)
    draw_tv_overlay(im, title="Fourfold Mandala", kicker="FOURFOLD MIRROR BLOOM", title_alpha=ta)
    draw_left_tally(
        im,
        alpha=ta,
        y_top_720=128,
        custom_rows=[
            ("LINES", str(n_l), EXPLORER_LINE),
            ("CIRCLES", str(n_c), EXPLORER_CIRCLE),
            ("ANCHORS", str(n_a), EXPLORER_WHITE),
        ],
        extras=[("TOTAL CURVES", str(n_l + n_c), EXPLORER_GOLD)],
    )
    return im


def _render_warmup_3d_roof(u: float, w: int, h: int) -> Image.Image:
    b0: OrbitRangeBundle = _W["b0"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    tilt_u = clamp01(u / 0.30)
    arch_u = clamp01((u - 0.24) / 0.40)
    roof_u = clamp01((u - 0.56) / 0.30)
    orbit_deg = _lerp(0.0, 22.0, smoothstep(u))
    im = render_mandala_3d_frame(
        b0,
        tilt_u=tilt_u,
        arch_hop_u=arch_u,
        roof_ray_u=roof_u,
        orbit_deg=orbit_deg,
        mandala_hx=7.05,
        w=w,
        h=h,
    )
    ta = _fade_in_out(u, 0.08, 0.06)
    math_a = ta * smoothstep((u - 0.42) / 0.16)
    _draw_left_scrim_qhd(im, width_720=410, y0_720=0, y1_720=370, alpha=max(ta * 0.7, math_a))
    draw_tv_overlay(im, title="Universal Roofline", kicker="UNFILLED ARCHES  ·  3D", title_alpha=ta)
    _paste_left_math_cached(
        im,
        [
            ("ROOFLINE ANGLE", mj["roof_alpha"], math_a),
            ("EXACT SLOPE", mj["roof_tan"], math_a * smoothstep((u - 0.58) / 0.14)),
        ],
        y_start_720=122,
    )
    return im


def _act2_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    c_spot = _find_cue(act, "WARMUP_TRIPLE_SPOTLIGHT")
    c_d2 = _find_cue(act, "WARMUP_D2_MANDALA")
    c_3d = _find_cue(act, "WARMUP_3D_UNFILLED_ROOF")
    if t < c_spot[0]:
        return _render_warmup_2d_build(_cue_u(t, (0.0, c_spot[0])), w, h).tobytes()
    if t < c_d2[0]:
        return _render_warmup_spotlight(_cue_u(t, c_spot), w, h).tobytes()
    if t < c_3d[0]:
        return _render_warmup_mandala(_cue_u(t, c_d2), w, h).tobytes()
    return _render_warmup_3d_roof(_cue_u(t, c_3d), w, h).tobytes()


# ---------------------------------------------------------------------------
# ACT 3 — Twin k=14 Lucas-29 Wings, Obstruction QED & 3D V-Gable
# ---------------------------------------------------------------------------


def _render_k14_2d(u: float, w: int, h: int) -> Image.Image:
    b3265: OrbitRangeBundle = _W["b3265"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    hub_names: list[str] = _W["hub_names"]  # type: ignore[assignment]
    l2_xy: dict[str, tuple[float, float]] = _W["l2_xy"]  # type: ignore[assignment]

    ec = ExplorerCanvas(w, h, ss=2)
    sc = ec.scale
    eu = smoothstep(u)
    cx = _lerp(5.2, 7.8, eu)
    cy = _lerp(-1.25, -1.5, eu)
    hx = _log_lerp(20.8, 23.6, eu)

    for p1, p2 in b3265.l2_line_pts:
        ec.draw_ray_line(p1, p2, 1.0, cx, cy, hx, GRAY_LINE, alpha=38, width_px=0.9, tip_glow=False)
    for cxc, cyc, rr in b3265.l2_circs:
        ec.draw_circle_static((cxc, cyc), rr, cx, cy, hx, GRAY_CIRC, alpha=34, width_px=0.9)
    ec.draw_circle_static((-0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=78, width_px=1.2)
    ec.draw_circle_static((0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=78, width_px=1.2)

    pts = b3265.pts_xy
    k_prog = smoothstep(u / 0.72) * (len(pts) - 1)
    for idx, cu in enumerate(b3265.cutters):
        cp = clamp01(k_prog + 0.65 - idx)
        if cp > 0.02:
            ec.draw_ray_line(
                cu["p0"],  # type: ignore[arg-type]
                cu["p1"],  # type: ignore[arg-type]
                cp,
                cx,
                cy,
                hx,
                EXPLORER_LINE,
                alpha=145,
                width_px=1.25,
                tip_glow=False,
            )

    ec.draw_ray_line(
        (-5.0, Y_3265),
        (35.0, Y_3265),
        1.0,
        cx,
        cy,
        hx,
        EXPLORER_LINE,
        alpha=110,
        width_px=1.1,
        tip_glow=False,
    )
    for m in range(len(pts) - 1):
        sp = clamp01(k_prog - m)
        if sp > 0.01:
            col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
            ec.draw_segment(pts[m], pts[m + 1], cx, cy, hx, color=col, width_px=4.8, progress=sp)
    for m, (px, py) in enumerate(pts):
        if m == 0 or k_prog >= m - 0.04:
            ec.draw_point(px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)

    hub_a = int(round(210 * smoothstep((u - 0.35) / 0.25)))
    if hub_a > 4:
        for lbl in hub_names:
            if lbl in l2_xy:
                ec.draw_highlight_point(
                    *l2_xy[lbl], cx, cy, hx, color=EXPLORER_TEAL, alpha=hub_a, outer_radius_px=6.5
                )
                ec.draw_point(*l2_xy[lbl], cx, cy, hx, radius_px=2.8, ring_px=1.4, alpha=hub_a)

    ec.draw_label(*pts[0], "P0", cx, cy, hx, offset_px=(-16.0, -24.0), size_px=16.5)
    for idx_l, name, off in (
        (11, "P11", (-12.0, 18.0)),
        (12, "P12", (-12.0, -26.0)),
        (13, "P13", (-12.0, 18.0)),
        (14, "P14", (-10.0, -26.0)),
    ):
        la = int(round(255 * clamp01(k_prog - (idx_l - 0.5))))
        if la > 4:
            ec.draw_label(
                *pts[idx_l],
                name,
                cx,
                cy,
                hx,
                offset_px=off,
                size_px=15.0 if idx_l < 14 else 16.5,
                alpha=la,
            )
    if hub_a > 12:
        for lbl, off in (("D", (12.0, -16.0)), ("F", (-18.0, -20.0)), ("M", (10.0, 18.0))):
            if lbl in l2_xy:
                ec.draw_label(
                    *l2_xy[lbl],
                    lbl,
                    cx,
                    cy,
                    hx,
                    offset_px=off,
                    size_px=16.5,
                    color=EXPLORER_TEAL,
                    alpha=hub_a,
                )

    span_p = smoothstep((u - 0.58) / 0.24)
    if span_p > 0.02:
        sx0, sy0 = ec.to_px(pts[0][0], Y_3265, cx, cy, hx)
        sx1, _ = ec.to_px(pts[-1][0], Y_3265, cx, cy, hx)
        s_end = _lerp(sx0, sx1, span_p)
        by = sy0 - 52 * sc
        ec.d.line(
            [(sx0, by), (s_end, by)], fill=(*EXPLORER_GOLD, 220), width=max(1, int(round(1.6 * sc)))
        )
        ec.d.line(
            [(sx0, by - 7 * sc), (sx0, by + 7 * sc)],
            fill=(*EXPLORER_GOLD, 220),
            width=max(1, int(round(1.6 * sc))),
        )
        if span_p > 0.92:
            ec.d.line(
                [(sx1, by - 7 * sc), (sx1, by + 7 * sc)],
                fill=(*EXPLORER_GOLD, 220),
                width=max(1, int(round(1.6 * sc))),
            )
        f_span = _load_font(max(12, int(round(17 * sc))), bold=True)
        ec.d.text(
            (0.5 * (sx0 + s_end) - 36 * sc, by - 26 * sc),
            "SPAN  29",
            font=f_span,
            fill=(*EXPLORER_GOLD, int(round(255 * span_p))),
        )

    bx0, by0, bx1, by1 = 478 * sc, 420 * sc, 1235 * sc, 536 * sc
    ec.d.rectangle([bx0, by0, bx1, by1], fill=(9, 13, 22, 195))
    ec.d.line(
        [(bx0, by0), (bx1, by0)], fill=(76, 201, 240, 125), width=max(1, int(round(1.2 * sc)))
    )
    x_lo, x_hi = 0.16, 4.45
    y_mid = 0.5 * (by0 + by1) + 8 * sc
    ec.d.line(
        [(bx0 + 18 * sc, y_mid), (bx1 - 18 * sc, y_mid)],
        fill=(*EXPLORER_LINE, 120),
        width=max(1, int(round(1.4 * sc))),
    )

    def _mx(xv: float) -> float:
        return bx0 + 24 * sc + (xv - x_lo) / (x_hi - x_lo) * (bx1 - bx0 - 48 * sc)

    for m in range(10):
        sp = clamp01(k_prog - m)
        if sp > 0.01:
            col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
            x_a, x_b = _mx(pts[m][0]), _mx(pts[m + 1][0])
            ec.d.line(
                [(x_a, y_mid), (_lerp(x_a, x_b, sp), y_mid)],
                fill=(*col, 255),
                width=max(2, int(round(4.4 * sc))),
            )
    f_sub = _load_font(max(11, int(round(14 * sc))), bold=True)
    ec.d.text(
        (bx0 + 16 * sc, by0 + 10 * sc),
        "CLOSE-UP  ·  P0 TO P10",
        font=f_sub,
        fill=(*EXPLORER_GOLD, 240),
    )
    for m in range(11):
        if m == 0 or k_prog >= m - 0.04:
            xp = _mx(pts[m][0])
            ro = (PT_R_720 + PT_RING_720) * sc
            rc = PT_R_720 * sc
            ec.d.ellipse([xp - ro, y_mid - ro, xp + ro, y_mid + ro], fill=(9, 13, 22, 255))
            ec.d.ellipse([xp - rc, y_mid - rc, xp + rc, y_mid + rc], fill=(*EXPLORER_WHITE, 255))
            if m in (0, 6, 7, 8, 9, 10):
                ec.d.text(
                    (xp - 9 * sc, y_mid + 12 * sc), f"P{m}", font=f_sub, fill=(*EXPLORER_WHITE, 240)
                )

    im = ec.finish()
    ta = _fade_in_out(u, 0.08, 0.06)
    _draw_left_scrim_qhd(im, width_720=415, y0_720=0, y1_720=565, alpha=ta)
    draw_tv_overlay(im, title="Lucas-29 Wing", kicker="FOURTEEN STEPS  ·  PURE 2D", title_alpha=ta)
    draw_left_tally(
        im,
        alpha=ta,
        y_top_720=126,
        custom_rows=[("POINTS", "15", EXPLORER_WHITE), ("EXACT SPAN", "29", EXPLORER_GOLD)],
    )
    _paste_left_math_cached(
        im,
        [("SEED GAP", mj["k14_g0"], ta), ("LUCAS SEQUENCE", mj["k14_lucas"], ta)],
        y_start_720=290,
    )
    return im


def _render_obstruction_qed(u: float, w: int, h: int) -> Image.Image:
    ob: dict[str, object] = _W["ob"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    pm1_x = float(ob["pm1_x"])  # type: ignore[arg-type]
    p15_x = float(ob["p15_x"])  # type: ignore[arg-type]
    c_main: tuple[float, float, float] = ob["c_main"]  # type: ignore[assignment]
    near_circs: list[tuple[float, float, float]] = ob["near_circs"]  # type: ignore[assignment]
    l_main: tuple[float, float, float] = ob["l_main"]  # type: ignore[assignment]
    near_lines: list[tuple[float, float, float]] = ob["near_lines"]  # type: ignore[assignment]

    s = w / 1280.0
    im = Image.new("RGB", (w, h), BG_RGB)
    left_zoom = smoothstep(u / 0.36)
    right_zoom = smoothstep((u - 0.34) / 0.36)
    hx_left = _log_lerp(5.8e-4, 2.9e-4, left_zoom)
    hx_right = _log_lerp(3.4e-2, 1.75e-2, right_zoom)
    left_cal = smoothstep((u - 0.16) / 0.24)
    right_cal = smoothstep((u - 0.50) / 0.24)

    def _draw_pane(
        pw: int, ph: int, cx_w: float, cy_w: float, hx_w: float, mode: str
    ) -> Image.Image:
        ec = ExplorerCanvas(pw, ph, ss=2)
        ec.draw_ray_line(
            (cx_w - hx_w, Y_3265),
            (cx_w + hx_w, Y_3265),
            1.0,
            cx_w,
            cy_w,
            hx_w,
            EXPLORER_LINE,
            alpha=125,
            width_px=1.6,
            tip_glow=False,
        )
        if mode == "left":
            xc, yc, rr = c_main
            ang_c = math.atan2(Y_3265 - yc, pm1_x - xc)
            half_span = max(1e-5, (hx_w * 2.2) / max(1e-6, rr))
            thetas = np.linspace(ang_c - half_span, ang_c + half_span, 180)
            arc_px = [
                ec.to_px(xc + rr * math.cos(t), yc + rr * math.sin(t), cx_w, cy_w, hx_w)
                for t in thetas
            ]
            ec.d.line(
                arc_px, fill=(*EXPLORER_CIRCLE, 250), width=max(2, int(round(3.4 * ec.scale)))
            )
            for bx_c, by_c, br in near_circs:
                if abs(math.hypot(cx_w - bx_c, cy_w - by_c) - br) < hx_w * 1.4:
                    ba = math.atan2(cy_w - by_c, cx_w - bx_c)
                    bs = max(1e-5, (hx_w * 2.2) / max(1e-6, br))
                    bt = np.linspace(ba - bs, ba + bs, 96)
                    bpx = [
                        ec.to_px(bx_c + br * math.cos(t), by_c + br * math.sin(t), cx_w, cy_w, hx_w)
                        for t in bt
                    ]
                    ec.d.line(bpx, fill=(*GRAY_CIRC, 82), width=max(1, int(round(1.1 * ec.scale))))
            qx, qy = xc + rr * math.cos(ang_c), yc + rr * math.sin(ang_c)
            if left_cal > 0.01:
                ec.draw_segment(
                    (pm1_x, Y_3265),
                    (qx, qy),
                    cx_w,
                    cy_w,
                    hx_w,
                    color=EXPLORER_CORAL,
                    width_px=4.2,
                    progress=left_cal,
                )
            ec.draw_highlight_point(
                qx, qy, cx_w, cy_w, hx_w, color=EXPLORER_CIRCLE, alpha=210, outer_radius_px=7.5
            )
            ec.draw_point(qx, qy, cx_w, cy_w, hx_w, radius_px=3.2, ring_px=1.5)
            p_sx, p_sy = ec.to_px(pm1_x, Y_3265, cx_w, cy_w, hx_w)
            r_h = 14.0 * ec.scale * 2.2
            ec.d.ellipse(
                [p_sx - r_h, p_sy - r_h, p_sx + r_h, p_sy + r_h],
                fill=(*BG_RGB, 220),
                outline=(*EXPLORER_CORAL, 255),
                width=max(2, int(round(4.0 * ec.scale))),
            )
            ec.draw_label(
                pm1_x,
                Y_3265,
                "P-1",
                cx_w,
                cy_w,
                hx_w,
                offset_px=(26.0, 26.0),
                size_px=54.0,
                color=EXPLORER_CORAL,
            )
            ec.draw_label(
                qx,
                qy,
                "closest circle",
                cx_w,
                cy_w,
                hx_w,
                offset_px=(24.0, -98.0),
                size_px=44.0,
                color=EXPLORER_CIRCLE,
            )
        else:
            hy_w = hx_w * (ph / pw)
            for an, bn, cn in near_lines:
                seg = _clip_line_to_rect(an, bn, cn + an * cx_w + bn * cy_w, hx_w * 1.1, hy_w * 1.1)
                if seg is not None:
                    ec.draw_segment(
                        (seg[0][0] + cx_w, seg[0][1] + cy_w),
                        (seg[1][0] + cx_w, seg[1][1] + cy_w),
                        cx_w,
                        cy_w,
                        hx_w,
                        GRAY_LINE,
                        alpha=70,
                        width_px=2.2,
                    )
            a, b, c = l_main
            nrm = math.hypot(a, b)
            an, bn, cn = a / nrm, b / nrm, c / nrm
            seg_hi = _clip_line_to_rect(an, bn, cn + an * cx_w + bn * cy_w, hx_w * 1.1, hy_w * 1.1)
            if seg_hi is not None:
                ec.draw_segment(
                    (seg_hi[0][0] + cx_w, seg_hi[0][1] + cy_w),
                    (seg_hi[1][0] + cx_w, seg_hi[1][1] + cy_w),
                    cx_w,
                    cy_w,
                    hx_w,
                    EXPLORER_LINE,
                    alpha=250,
                    width_px=7.2,
                )
            signed_d = an * p15_x + bn * Y_3265 + cn
            qx, qy = p15_x - signed_d * an, Y_3265 - signed_d * bn
            if right_cal > 0.01:
                ec.draw_segment(
                    (p15_x, Y_3265),
                    (qx, qy),
                    cx_w,
                    cy_w,
                    hx_w,
                    color=EXPLORER_CORAL,
                    width_px=8.0,
                    progress=right_cal,
                )
            ec.draw_highlight_point(
                qx, qy, cx_w, cy_w, hx_w, color=EXPLORER_LINE, alpha=210, outer_radius_px=15.0
            )
            ec.draw_point(qx, qy, cx_w, cy_w, hx_w, radius_px=6.5, ring_px=3.0)
            p_sx, p_sy = ec.to_px(p15_x, Y_3265, cx_w, cy_w, hx_w)
            r_h = 14.0 * ec.scale * 2.2
            ec.d.ellipse(
                [p_sx - r_h, p_sy - r_h, p_sx + r_h, p_sy + r_h],
                fill=(*BG_RGB, 220),
                outline=(*EXPLORER_CORAL, 255),
                width=max(2, int(round(4.0 * ec.scale))),
            )
            ec.draw_label(
                p15_x,
                Y_3265,
                "P15",
                cx_w,
                cy_w,
                hx_w,
                offset_px=(40.0, 22.0),
                size_px=54.0,
                color=EXPLORER_CORAL,
            )
            ec.draw_label(
                qx,
                qy,
                "closest line",
                cx_w,
                cy_w,
                hx_w,
                offset_px=(32.0, -76.0),
                size_px=44.0,
                color=EXPLORER_LINE,
            )
        return ec.finish()

    pw = int(round(392 * s))
    ph = int(round(466 * s))
    im.paste(
        _draw_pane(pw, ph, pm1_x, Y_3265, hx_left, "left"),
        (int(round(430 * s)), int(round(88 * s))),
    )
    im.paste(
        _draw_pane(pw, ph, p15_x, Y_3265, hx_right, "right"),
        (int(round(844 * s)), int(round(88 * s))),
    )

    d = ImageDraw.Draw(im)
    d.line(
        [(int(round(833 * s)), int(round(98 * s))), (int(round(833 * s)), int(round(544 * s)))],
        fill=(86, 106, 134, 150),
        width=max(1, int(round(s))),
    )
    f_hdr = _load_font(max(12, int(round(15 * s))), bold=True)
    d.text(
        (int(round(444 * s)), int(round(102 * s))),
        "LEFT END  ·  P-1",
        font=f_hdr,
        fill=EXPLORER_WHITE,
    )
    d.text(
        (int(round(858 * s)), int(round(102 * s))),
        "RIGHT END  ·  P15",
        font=f_hdr,
        fill=EXPLORER_WHITE,
    )

    ta = _fade_in_out(u, 0.08, 0.06)
    draw_tv_overlay(
        im, title="Why It Stops at 14", kicker="EXACT OBSTRUCTION PROOF", title_alpha=ta
    )
    _paste_left_math_cached(
        im,
        [
            ("LEFT MISS AT P-1", mj["ob_left"], ta * smoothstep((u - 0.14) / 0.16)),
            ("RIGHT MISS AT P15", mj["ob_right"], ta * smoothstep((u - 0.48) / 0.16)),
        ],
        y_start_720=132,
    )
    draw_left_tally(
        im,
        alpha=ta,
        y_top_720=336,
        custom_rows=[("15-STEP LADDERS", "0", EXPLORER_GOLD), ("MAX STEPS", "14", EXPLORER_WHITE)],
    )
    return im


def _render_k14_3d_vgable(u: float, w: int, h: int) -> Image.Image:
    b3265: OrbitRangeBundle = _W["b3265"]  # type: ignore[assignment]
    ray_b: dict[str, object] = _W["ray_b"]  # type: ignore[assignment]

    eu = smoothstep(u)
    az_deg = _lerp(-82.0, -54.0, eu)
    el_deg = _lerp(34.0, 22.0, eu)
    dist = _log_lerp(28.5, 22.0, eu)
    target = (0.0, 0.0, _lerp(0.55, 1.05, eu))
    cam, fwd, right, up = _cam_basis(math.radians(az_deg), math.radians(el_deg), dist, target)
    fov_px = w * 1.16

    p0_3265: np.ndarray = ray_b["p0_3265"]  # type: ignore[assignment]
    dn_3265: np.ndarray = ray_b["dn_3265"]  # type: ignore[assignment]
    kk_3265: np.ndarray = ray_b["kk_3265"]  # type: ignore[assignment]
    ray_prog = smoothstep((u - 0.25) / 0.55)
    hdr = np.zeros((h, w, 3), dtype=np.float32)
    if ray_prog > 0.01:
        r_len = _lerp(1.5, 18.0, ray_prog)
        q0, q1, keep = _clip_ray_to_z_and_xy(p0_3265, p0_3265 + dn_3265 * r_len, cam, fwd)
        if len(q0):
            x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, w, h, fov_px)
            x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, w, h, fov_px)
            wt = (
                np.where(
                    kk_3265[keep] >= 12, 0.25, np.where(kk_3265[keep] >= 8, 0.072, 0.024)
                ).astype(np.float32)
                * ray_prog
            )
            _splat_segments_hdr_fast(hdr, x0, y0, x1, y1, wt, (0.32, 0.84, 0.98))
    base_rgb = _tonemap_hdr(hdr, exposure=1.20, gamma=0.92)

    ec = ExplorerCanvas(w, h, ss=2, transparent=True)
    fov_ss = fov_px * ec.ss
    _draw_l2_floor_3d(
        ec, b3265, cam, fwd, right, up, fov_ss, clip_hx=24.0, clip_hy=14.0, alpha_scale=0.65
    )
    for rec in b3265.mandala_lines:
        abc: tuple[float, float, float] = rec["abc"]  # type: ignore[assignment]
        seg = _clip_line_to_rect(*abc, 24.0, 14.0)
        if seg:
            arr = np.array([[seg[0][0], seg[0][1], 0.0], [seg[1][0], seg[1][1], 0.0]])
            _draw_polyline_3d(ec, arr, cam, fwd, right, up, fov_ss, EXPLORER_LINE, 108, 1.15)

    hop_f = smoothstep(u / 0.56) * b3265.k_segments
    spine_p = smoothstep((u - 0.30) / 0.42)
    for wing in b3265.wings:
        ux, uy = wing.u_hat
        for m in range(b3265.k_segments):
            p0, p1 = wing.pts_xy[m], wing.pts_xy[m + 1]
            col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
            _draw_polyline_3d(
                ec,
                np.array([[p0[0], p0[1], 0.0], [p1[0], p1[1], 0.0]]),
                cam,
                fwd,
                right,
                up,
                fov_ss,
                col,
                225,
                2.9,
            )
            mp_s = clamp01(hop_f - m)
            if mp_s > 0.01:
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                rad = 0.5 * math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                n_seg = max(12, int(round(56 * mp_s)))
                th = np.linspace(math.pi, math.pi * (1.0 - mp_s), n_seg)
                arch = np.zeros((n_seg, 3), dtype=np.float64)
                arch[:, 0] = mx + rad * np.cos(th) * ux
                arch[:, 1] = my + rad * np.cos(th) * uy
                arch[:, 2] = rad * np.sin(th)
                _draw_polyline_3d(ec, arch, cam, fwd, right, up, fov_ss, col, 242, 2.35)
        if spine_p > 0.01:
            d0 = math.hypot(
                wing.pts_xy[1][0] - wing.pts_xy[0][0], wing.pts_xy[1][1] - wing.pts_xy[0][1]
            )
            p_inf = (wing.pts_xy[0][0] - d0 * PHI * ux, wing.pts_xy[0][1] - d0 * PHI * uy)
            pl0, pl1 = wing.pts_xy[-2], wing.pts_xy[-1]
            ml_x, ml_y = 0.5 * (pl0[0] + pl1[0]), 0.5 * (pl0[1] + pl1[1])
            r_last = 0.5 * math.hypot(pl1[0] - pl0[0], pl1[1] - pl0[1])
            t_last = (
                ml_x - r_last * SIN_ALPHA_ROOF * ux,
                ml_y - r_last * SIN_ALPHA_ROOF * uy,
                r_last * COS_ALPHA_ROOF,
            )
            ce = (
                _lerp(p_inf[0], t_last[0], spine_p),
                _lerp(p_inf[1], t_last[1], spine_p),
                t_last[2] * spine_p,
            )
            _draw_polyline_3d(
                ec,
                np.array([[p_inf[0], p_inf[1], 0.0], list(ce)]),
                cam,
                fwd,
                right,
                up,
                fov_ss,
                EXPLORER_WHITE,
                252,
                2.9,
            )
            _draw_pt_3d(
                ec, (p_inf[0], p_inf[1], 0.0), cam, fwd, right, up, fov_ss, 3.6, 1.6, EXPLORER_TEAL
            )

    ov = ec.img.resize((w, h), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base_rgb.convert("RGBA"), ov).convert("RGB")
    ta = _fade_in_out(u, 0.08, 0.06)
    _draw_left_scrim_qhd(im, width_720=360, y0_720=0, y1_720=395, alpha=ta)
    draw_tv_overlay(im, title="Twin V-Gable", kicker="FOURTEEN-STEP CATHEDRAL", title_alpha=ta)
    draw_left_tally(
        im,
        alpha=ta,
        y_top_720=128,
        custom_rows=[
            ("TANGENT RAYS", "16,012", EXPLORER_TEAL),
            ("PER FOCUS P∞", "192", EXPLORER_GOLD),
            ("MANDALA LINES", "56", EXPLORER_LINE),
        ],
    )
    return im


def _act3_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    c_ob = _find_cue(act, "K14_OBSTRUCTION_QED")
    c_3d = _find_cue(act, "K14_3D_VGABLE")
    if t < c_ob[0]:
        return _render_k14_2d(_cue_u(t, (0.0, c_ob[0])), w, h).tobytes()
    if t < c_3d[0]:
        return _render_obstruction_qed(_cue_u(t, c_ob), w, h).tobytes()
    return _render_k14_3d_vgable(_cue_u(t, c_3d), w, h).tobytes()


# ---------------------------------------------------------------------------
# ACT 4 — 5.65M Roofline Sky (Ortho Elevation & Starburst Corridor Fly-In)
# ---------------------------------------------------------------------------


def _render_sky_ortho(u: float, w: int, h: int) -> Image.Image:
    ray_b: dict[str, object] = _W["ray_b"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]
    ortho: dict[str, np.ndarray] = ray_b["ortho"]  # type: ignore[assignment]

    s = w / 1280.0
    eu = smoothstep(u)
    cx = _lerp(-2.8, -1.8, eu)
    x_span = _lerp(26.5, 22.0, eu)
    z_top = _lerp(4.45, 4.05, eu)
    px_scale = w / x_span
    z_ground_py = 560.0 * s
    pz_scale = (z_ground_py - 56.0 * s) / z_top

    ax = ortho["ax"]
    ax_end = ortho["ax_end"]
    z_end = ortho["z_end"]
    kk = ortho["k"]
    mult = ortho["mult"]

    # Progressive reveal by ladder order (bulk -> mid -> golden high-k ridges)
    f_lo = smoothstep(u / 0.35)
    f_mid = smoothstep((u - 0.14) / 0.38)
    f_hi = smoothstep((u - 0.28) / 0.42)
    q_boost = 1.0 + 1.15 * (s - 1.0)

    hdr = np.zeros((h, w, 3), dtype=np.float32)
    low = kk < 7
    mid = (kk >= 7) & (kk < 10)
    hi = kk >= 10
    for sgn in (1.0, -1.0):
        x0 = (ax * sgn - cx) * px_scale + w * 0.5
        y0 = np.full_like(x0, z_ground_py)
        x1 = (ax_end * sgn - cx) * px_scale + w * 0.5
        y1 = z_ground_py - z_end * pz_scale
        if f_lo > 0.01 and np.any(low):
            _splat_segments_hdr_fast(
                hdr,
                x0[low],
                y0[low],
                x1[low],
                y1[low],
                mult[low] * 0.00052 * f_lo * q_boost,
                (0.24, 0.68, 0.96),
                n_samples=28,
            )
        if f_mid > 0.01 and np.any(mid):
            _splat_segments_hdr_fast(
                hdr,
                x0[mid],
                y0[mid],
                x1[mid],
                y1[mid],
                mult[mid] * 0.0095 * f_mid * q_boost,
                (0.52, 0.88, 1.0),
                n_samples=40,
            )
        if f_hi > 0.01 and np.any(hi):
            _splat_segments_hdr_fast(
                hdr,
                x0[hi],
                y0[hi],
                x1[hi],
                y1[hi],
                mult[hi] * 0.068 * f_hi * q_boost,
                (1.0, 0.84, 0.42),
                n_samples=56,
            )

    base = _tonemap_hdr(hdr, exposure=1.22, gamma=0.86)
    ec = ExplorerCanvas(w, h, ss=2, transparent=True)
    sc = ec.scale
    ec.d.line(
        [(0, z_ground_py * ec.ss), (w * ec.ss, z_ground_py * ec.ss)],
        fill=(*EXPLORER_LINE, 185),
        width=max(1, int(round(1.6 * sc))),
    )

    env_p = smoothstep((u - 0.30) / 0.45)
    if env_p > 0.01:
        gx0 = (0.0 - cx) * px_scale + w * 0.5
        gy0 = z_ground_py
        run_w = 10.5 * env_p
        gx1 = (run_w - cx) * px_scale + w * 0.5
        gy1 = z_ground_py - run_w * math.tan(ALPHA_ROOF_RAD) * pz_scale
        ec.d.line(
            [(gx0 * ec.ss, gy0 * ec.ss), (gx1 * ec.ss, gy1 * ec.ss)],
            fill=(*EXPLORER_GOLD, 220),
            width=max(2, int(round(1.9 * sc))),
        )

    ov = ec.img.resize((w, h), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    ta = _fade_in_out(u, 0.08, 0.06)
    _draw_left_scrim_qhd(im, width_720=390, y0_720=0, y1_720=395, alpha=ta)
    draw_tv_overlay(
        im, title="The Roofline Sky", kicker="EDGE-ON ORTHOGRAPHIC ELEVATION", title_alpha=ta
    )
    draw_left_tally(
        im,
        alpha=ta,
        y_top_720=128,
        custom_rows=[
            ("TOTAL SPINES", "5,647,366", EXPLORER_GOLD),
            ("APEX BINS", "3,932,707", EXPLORER_LINE),
        ],
    )
    _paste_left_math_cached(
        im, [("", mj["sky_alpha"], ta * smoothstep((u - 0.32) / 0.18))], y_start_720=300
    )
    return im


def _render_sky_starburst(u: float, w: int, h: int) -> Image.Image:
    b0: OrbitRangeBundle = _W["b0"]  # type: ignore[assignment]
    ray_b: dict[str, object] = _W["ray_b"]  # type: ignore[assignment]

    eu = smoothstep(u)
    az_deg = _lerp(-72.0, -54.0, eu)
    el_deg = _lerp(33.0, 24.0, eu)
    dist = _log_lerp(12.6, 8.2, eu)
    target = (0.0, 0.0, _lerp(0.32, 0.22, eu))
    cam, fwd, right, up = _cam_basis(math.radians(az_deg), math.radians(el_deg), dist, target)
    fov_px = w * 1.18

    p0_7: np.ndarray = ray_b["p0_7"]  # type: ignore[assignment]
    dn_7: np.ndarray = ray_b["dn_7"]  # type: ignore[assignment]
    kk_7: np.ndarray = ray_b["kk_7"]  # type: ignore[assignment]
    hdr = np.zeros((h, w, 3), dtype=np.float32)
    q0, q1, keep = _clip_ray_to_z_and_xy(p0_7, p0_7 + dn_7 * 12.0, cam, fwd)
    if len(q0):
        x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, w, h, fov_px)
        x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, w, h, fov_px)
        lo = kk_7[keep] < 10
        hi = kk_7[keep] >= 10
        if np.any(lo):
            _splat_segments_hdr_fast(
                hdr,
                x0[lo],
                y0[lo],
                x1[lo],
                y1[lo],
                np.full(int(lo.sum()), 0.044, np.float32),
                (0.28, 0.78, 1.0),
            )
        if np.any(hi):
            _splat_segments_hdr_fast(
                hdr,
                x0[hi],
                y0[hi],
                x1[hi],
                y1[hi],
                np.full(int(hi.sum()), 0.28, np.float32),
                (1.0, 0.85, 0.45),
            )
    base = _tonemap_hdr(hdr, exposure=1.55, gamma=0.88)

    ec = ExplorerCanvas(w, h, ss=2, transparent=True)
    fov_ss = fov_px * ec.ss
    _draw_l2_floor_3d(
        ec, b0, cam, fwd, right, up, fov_ss, clip_hx=7.0, clip_hy=6.0, alpha_scale=0.68
    )

    lbl_a = int(round(255 * smoothstep((u - 0.18) / 0.22)))
    hubs = [
        ((0.0, math.sqrt(15.0) * 0.5, 0.0), "W · 2,544", EXPLORER_GOLD, (12.0, -20.0)),
        ((0.0, -math.sqrt(15.0) * 0.5, 0.0), "V · 2,544", EXPLORER_GOLD, (12.0, 14.0)),
        ((2.427051, 0.535233, 0.0), "2,264", EXPLORER_TEAL, (12.0, -16.0)),
        ((0.927051, 1.401259, 0.0), "2,102", EXPLORER_WHITE, (10.0, -18.0)),
    ]
    for xyz, lbl, col, off in hubs:
        _draw_pt_3d(ec, xyz, cam, fwd, right, up, fov_ss, 4.4, 1.8, col, 255)
        if lbl_a > 12:
            _draw_label_3d(
                ec, xyz, lbl, cam, fwd, right, up, fov_ss, offset_px=off, size_px=15.0, color=col
            )

    ov = ec.img.resize((w, h), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    ta = _fade_in_out(u, 0.08, 0.06)
    _draw_left_scrim_qhd(im, width_720=355, y0_720=0, y1_720=395, alpha=ta)
    draw_tv_overlay(im, title="Focal Hubs", kicker="CORRIDOR FLY-IN", title_alpha=ta)
    draw_left_tally(
        im,
        alpha=ta,
        y_top_720=128,
        custom_rows=[
            ("V & W  (EACH)", "2,544", EXPLORER_GOLD),
            ("QUARTET HUBS", "2,264", EXPLORER_TEAL),
            ("INNER QUARTET", "2,102", EXPLORER_WHITE),
        ],
    )
    return im


def _act4_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    c_fly = _find_cue(act, "SKY_STARBURST_FLYIN")
    if t < c_fly[0]:
        return _render_sky_ortho(_cue_u(t, (0.0, c_fly[0])), w, h).tobytes()
    return _render_sky_starburst(_cue_u(t, c_fly), w, h).tobytes()


# ---------------------------------------------------------------------------
# ACT 5 — 18,344 Aerial Crystal Nodes & Hero phi-Stacked Triad
# ---------------------------------------------------------------------------


def _render_aerial_nodes_field(u: float, w: int, h: int) -> Image.Image:
    b0: OrbitRangeBundle = _W["b0"]  # type: ignore[assignment]
    ray_b: dict[str, object] = _W["ray_b"]  # type: ignore[assignment]
    nodes: np.ndarray = _W["aerial_nodes"]  # type: ignore[assignment]

    eu = smoothstep(u)
    az_deg = _lerp(-74.0, -52.0, eu)
    el_deg = _lerp(24.0, 18.5, eu)
    dist = _log_lerp(16.8, 14.2, eu)
    target = (-0.65, 0.0, _lerp(1.35, 1.65, eu))
    cam, fwd, right, up = _cam_basis(math.radians(az_deg), math.radians(el_deg), dist, target)
    fov_px = w * 1.15

    p0_11: np.ndarray = ray_b["p0_11"]  # type: ignore[assignment]
    dn_11: np.ndarray = ray_b["dn_11"]  # type: ignore[assignment]
    kk_11: np.ndarray = ray_b["kk_11"]  # type: ignore[assignment]
    hdr = np.zeros((h, w, 3), dtype=np.float32)
    q0, q1, keep = _clip_ray_to_z_and_xy(p0_11, p0_11 + dn_11 * 18.0, cam, fwd)
    if len(q0):
        x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, w, h, fov_px)
        x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, w, h, fov_px)
        wt = np.where(kk_11[keep] >= 13, 0.44, 0.17).astype(np.float32)
        _splat_segments_hdr_fast(hdr, x0, y0, x1, y1, wt, (0.35, 0.86, 0.98))
    base = _tonemap_hdr(hdr, exposure=1.35, gamma=0.88)

    ec = ExplorerCanvas(w, h, ss=2, transparent=True)
    fov_ss = fov_px * ec.ss
    _draw_l2_floor_3d(
        ec, b0, cam, fwd, right, up, fov_ss, clip_hx=8.0, clip_hy=6.5, alpha_scale=0.72
    )

    z_cap = _lerp(0.25, 4.65, smoothstep(u / 0.72))
    if len(nodes):
        sx, sy, ok = _proj_pts(nodes, cam, fwd, right, up, ec.sw, ec.sh, fov_ss)
        vis = ok & (nodes[:, 2] <= z_cap)
        for i in np.flatnonzero(vis):
            px, py = float(sx[i]), float(sy[i])
            if px < 0 or px >= ec.sw or py < 0 or py >= ec.sh:
                continue
            zt = clamp01(float(nodes[i, 2]) / 3.2)
            col = (
                int(round(120 + 135 * zt)),
                int(round(225 - 16 * zt)),
                int(round(255 - 150 * zt)),
            )
            r_c = (1.6 + 1.5 * zt) * ec.scale
            ec.d.ellipse([px - r_c, py - r_c, px + r_c, py + r_c], fill=(*col, 230))

    for xyz, col, rr in (
        ((0.5, math.sqrt(3.0), 0.343561), EXPLORER_GOLD, 4.6),
        ((-0.5, math.sqrt(3.0), 0.343561), EXPLORER_GOLD, 4.4),
        ((0.0, math.sqrt(15.0) * 0.5, 0.555893), EXPLORER_WHITE, 4.4),
        ((math.sqrt(5.0) * 0.5, 0.0, 0.555893), EXPLORER_WHITE, 4.2),
    ):
        _draw_pt_3d(ec, xyz, cam, fwd, right, up, fov_ss, rr, 1.8, col, 255)

    z_bar_h = min(4.560052, z_cap)
    z_top_pt = (3.1, 0.0, z_bar_h)
    _draw_polyline_3d(
        ec,
        np.array([(3.1, 0.0, 0.0), z_top_pt]),
        cam,
        fwd,
        right,
        up,
        fov_ss,
        EXPLORER_GOLD,
        210,
        1.5,
    )
    _draw_pt_3d(ec, z_top_pt, cam, fwd, right, up, fov_ss, 3.2, 1.4, EXPLORER_GOLD, 255)

    ov = ec.img.resize((w, h), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    ta = _fade_in_out(u, 0.08, 0.06)
    _draw_left_scrim_qhd(im, width_720=375, y0_720=0, y1_720=430, alpha=ta)
    draw_tv_overlay(im, title="Aerial Crystal Nodes", kicker="MID-AIR CONVERGENCE", title_alpha=ta)
    draw_left_tally(
        im,
        alpha=ta,
        y_top_720=128,
        custom_rows=[
            ("AERIAL NODES", "18,344", EXPLORER_GOLD),
            ("CROSSINGS", "26,898", EXPLORER_TEAL),
            ("MAX ALTITUDE", "4.560", EXPLORER_WHITE),
        ],
    )
    return im


def _render_aerial_phi_stack(u: float, w: int, h: int) -> Image.Image:
    b0: OrbitRangeBundle = _W["b0"]  # type: ignore[assignment]
    ray_b: dict[str, object] = _W["ray_b"]  # type: ignore[assignment]
    mj: dict[str, Image.Image] = _W["mj"]  # type: ignore[assignment]

    n17 = (0.5, math.sqrt(3.0), 0.343561)
    n13 = (0.5, math.sqrt(3.0), 0.212332)
    n16_w = (0.0, math.sqrt(15.0) * 0.5, 0.555893)
    n16_s = (math.sqrt(5.0) * 0.5, 0.0, 0.555893)

    eu = smoothstep(u)
    az_deg = _lerp(-50.0, -39.0, eu)
    el_deg = _lerp(20.5, 16.0, eu)
    dist = _log_lerp(4.75, 4.00, eu)
    target = (0.12, 1.25, _lerp(0.32, 0.36, eu))
    cam, fwd, right, up = _cam_basis(math.radians(az_deg), math.radians(el_deg), dist, target)
    fov_px = w * 1.18

    p0_9: np.ndarray = ray_b["p0_9"]  # type: ignore[assignment]
    dn_9: np.ndarray = ray_b["dn_9"]  # type: ignore[assignment]
    hdr = np.zeros((h, w, 3), dtype=np.float32)
    q0, q1, _ = _clip_ray_to_z_and_xy(p0_9, p0_9 + dn_9 * 8.0, cam, fwd)
    if len(q0):
        x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, w, h, fov_px)
        x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, w, h, fov_px)
        _splat_segments_hdr_fast(
            hdr, x0, y0, x1, y1, np.full(len(q0), 0.028, np.float32), (0.30, 0.72, 0.92)
        )
    base = _tonemap_hdr(hdr, exposure=1.45, gamma=0.88)

    ec = ExplorerCanvas(w, h, ss=2, transparent=True)
    fov_ss = fov_px * ec.ss
    _draw_l2_floor_3d(
        ec, b0, cam, fwd, right, up, fov_ss, clip_hx=6.5, clip_hy=6.5, alpha_scale=0.65
    )

    ray_p = smoothstep(u / 0.45)
    triad_segs: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = ray_b["triad_segs"]  # type: ignore[assignment]
    for p_start, p_end, col in triad_segs:
        pe = p_start + (p_end - p_start) * ray_p
        _draw_polyline_3d(ec, np.array([p_start, pe]), cam, fwd, right, up, fov_ss, col, 175, 1.55)

    cal_p = smoothstep((u - 0.16) / 0.34)
    for top_pt, col in ((n17, EXPLORER_GOLD), (n16_w, EXPLORER_WHITE), (n16_s, EXPLORER_WHITE)):
        if cal_p > 0.01:
            _draw_polyline_3d(
                ec,
                np.array([[top_pt[0], top_pt[1], 0.0], [top_pt[0], top_pt[1], top_pt[2] * cal_p]]),
                cam,
                fwd,
                right,
                up,
                fov_ss,
                col,
                195,
                1.65,
            )
            _draw_pt_3d(
                ec, (top_pt[0], top_pt[1], 0.0), cam, fwd, right, up, fov_ss, 2.8, 1.3, col, 210
            )

    _draw_pt_3d(ec, n17, cam, fwd, right, up, fov_ss, 7.2, 2.6, EXPLORER_GOLD, 255)
    _draw_pt_3d(ec, n13, cam, fwd, right, up, fov_ss, 5.8, 2.2, EXPLORER_TEAL, 255)
    _draw_pt_3d(ec, n16_w, cam, fwd, right, up, fov_ss, 6.4, 2.4, EXPLORER_WHITE, 255)
    _draw_pt_3d(ec, n16_s, cam, fwd, right, up, fov_ss, 6.2, 2.4, EXPLORER_WHITE, 255)

    if u > 0.22:
        _draw_label_3d(
            ec,
            n17,
            "17 rays (0.344)",
            cam,
            fwd,
            right,
            up,
            fov_ss,
            offset_px=(14.0, -24.0),
            size_px=16.5,
            color=EXPLORER_GOLD,
        )
        _draw_label_3d(
            ec,
            n13,
            "13 rays (0.212)",
            cam,
            fwd,
            right,
            up,
            fov_ss,
            offset_px=(14.0, 8.0),
            size_px=16.0,
            color=EXPLORER_TEAL,
        )
        _draw_label_3d(
            ec,
            n16_w,
            "16 rays (0.556)",
            cam,
            fwd,
            right,
            up,
            fov_ss,
            offset_px=(-168.0, -28.0),
            size_px=16.0,
            color=EXPLORER_WHITE,
        )
        _draw_label_3d(
            ec,
            n16_s,
            "16 rays (0.556)",
            cam,
            fwd,
            right,
            up,
            fov_ss,
            offset_px=(14.0, -18.0),
            size_px=15.5,
            color=EXPLORER_WHITE,
        )

    ov = ec.img.resize((w, h), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    ta = _fade_in_out(u, 0.08, 0.05)
    _draw_left_scrim_qhd(im, width_720=415, y0_720=0, y1_720=450, alpha=ta)
    draw_tv_overlay(im, title="The Golden Stack", kicker="GOLDEN ALTITUDE RATIOS", title_alpha=ta)
    _paste_left_math_cached(
        im,
        [
            ("CROWN OVER BASE", mj["phi_17_13"], ta * smoothstep((u - 0.14) / 0.18)),
            ("FLANKS OVER CROWN", mj["phi_16_17"], ta * smoothstep((u - 0.42) / 0.18)),
        ],
        y_start_720=132,
        gap_720=18,
    )
    return im


def _act5_frame(task: tuple[int, int, dict[str, object]]) -> bytes:
    fi, _nf, act = task
    t = fi / FPS
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    c_phi = _find_cue(act, "AERIAL_PHI_STACK")
    if t < c_phi[0]:
        return _render_aerial_nodes_field(_cue_u(t, (0.0, c_phi[0])), w, h).tobytes()
    return _render_aerial_phi_stack(_cue_u(t, c_phi), w, h).tobytes()


# ---------------------------------------------------------------------------
# Thumbnail & Promote helper
# ---------------------------------------------------------------------------


def _fmt_mmss(sec: float) -> str:
    mm, ss = divmod(max(0, int(round(sec))), 60)
    return f"{mm}:{ss:02d}"


def _build_ep03_thumbnail() -> Image.Image:
    """Render a crisp 1280x720 Episode 3 thumbnail from the zero-text 3D hook glide."""
    hero = _render_hook_glide(0.62, 1280, 720).convert("RGBA")
    scrim = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(210):
        fy = (1.0 - y / 210.0) ** 1.45
        sd.line([(0, y), (1280, y)], fill=(5, 7, 12, int(225 * fy)))
    tx = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx)
    td.rectangle([42, 34, 48, 174], fill=(*EXPLORER_GOLD, 255))
    td.text(
        (64, 34),
        "GEOMETOR LEVELS  ·  EPISODE 3",
        fill=(*EXPLORER_LINE, 250),
        font=_load_font(20, bold=True),
    )
    td.text(
        (64, 64),
        "THE GOLDEN CATHEDRAL",
        fill=(*EXPLORER_WHITE, 255),
        font=_load_font(56, bold=True),
    )
    td.text(
        (64, 136),
        "5.65M Ladders  ·  13.655° Universal Roofline",
        fill=(*EXPLORER_GOLD, 250),
        font=_load_font(24, bold=True),
    )
    return Image.alpha_composite(Image.alpha_composite(hero, scrim), tx).convert("RGB")


def _promote_ep03(tl: dict[str, object]) -> None:
    acts = list(tl["acts"])  # type: ignore[arg-type]
    chapter_titles = {
        "act1_hook_and_filter": "The Golden Cathedral — Level 2 Ceiling & 18.64Q → 5.65M",
        "act2_warmup_mandala": "Warmup: orbit_0000 k=6, Klein D2 Mandala & 13.655° Roofline",
        "act3_twin_k14_wings": "Twin k=14 Lucas-29 Wings, Obstruction QED & 3D V-Gable",
        "act4_roofline_sky": "The 5.65M Roofline Sky & Focal Hubs (V, W)",
        "act5_aerial_crystal_nodes": "18,344 Aerial Crystal Nodes & The φ-Stacked Triad",
    }
    chapters = [
        f"{_fmt_mmss(float(a['start_sec']))} {chapter_titles.get(str(a['id']), str(a['id']))}"
        for a in acts
    ]
    thumb = _build_ep03_thumbnail()
    promote_series_package(
        _EP_DIR,
        SLUG,
        EP_NUM,
        title="GEOMETOR Levels — Ep 3: The Golden Cathedral",
        description_intro=(
            "Filtering 18.64 quintillion chaotic zigzag chains down to strictly monotonic "
            "progressions reveals 5,647,366 unbranched golden ladders led by the twin k=14 "
            "Lucas-29 wings (orbit 3265). Unfilled semicircular arches lift above the Klein D2 "
            "Mandala floor under one universal roofline law: α = arcsin(φ⁻³) ≈ 13.6546°, "
            "whose crossing rays crystallize in 18,344 φ-stacked aerial nodes."
        ),
        chapters=chapters,
        tags=[
            "GEOMETOR",
            "Euclidean geometry",
            "golden ratio",
            "Lucas numbers",
            "straightedge and compass",
            "Level 3",
            "symbolic geometry",
            "Klein D2 symmetry",
        ],
        thumb_img=thumb,
        tl=tl,
    )


# ---------------------------------------------------------------------------
# CLI & Main Entry Point (act loop, --mux-only, --smoke-test)
# ---------------------------------------------------------------------------


def _smoke_worker(task: tuple[str, int, float, int]) -> tuple[str, Image.Image]:
    """Render one representative frame for a single timeline cue."""
    aid, cue_idx, u, fi = task
    w, h = int(_W["w"]), int(_W["h"])  # type: ignore[arg-type]
    if aid == "act1_hook_and_filter":
        im = (
            _render_hook_glide(u, w, h),
            _render_l2_orientation(u, w, h),
            _render_filter_zigzag_vs_mono(u, w, h),
        )[cue_idx]
    elif aid == "act2_warmup_mandala":
        im = (
            _render_warmup_2d_build(u, w, h),
            _render_warmup_spotlight(u, w, h),
            _render_warmup_mandala(u, w, h),
            _render_warmup_3d_roof(u, w, h),
        )[cue_idx]
    elif aid == "act3_twin_k14_wings":
        im = (
            _render_k14_2d(u, w, h),
            _render_obstruction_qed(u, w, h),
            _render_k14_3d_vgable(u, w, h),
        )[cue_idx]
    elif aid == "act4_roofline_sky":
        im = (_render_sky_ortho(u, w, h), _render_sky_starburst(u, w, h))[cue_idx]
    else:
        im = (_render_aerial_nodes_field(u, w, h), _render_aerial_phi_stack(u, w, h))[cue_idx]
    return f"KF {fi:02d} · {aid}", im.resize((640, 360), Image.Resampling.LANCZOS)


def main() -> None:
    """Render Episode 3 frame-by-frame synced to ``timeline.json``."""
    ap = argparse.ArgumentParser(description="Episode 3: The Golden Cathedral renderer")
    ap.add_argument("--res", choices=("720p", "1440p"), default="720p")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="Worker count (0 = sched_getaffinity)")
    ap.add_argument(
        "--only-acts",
        type=str,
        default="",
        help="Optional comma-separated 1-based act numbers (e.g. '2,3')",
    )
    ap.add_argument(
        "--mux-only",
        action="store_true",
        help="Losslessly concat cached segments/act_01..05_<res>.mp4 with audio + contact sheet",
    )
    ap.add_argument(
        "--smoke-test",
        type=Path,
        default=None,
        help="Render 1 representative frame per cue at --res -> contact sheet PNG",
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
    act_mp4s = [SEG_DIR / f"act_{ai:02d}_{args.res}.mp4" for ai in range(1, len(ACT_ORDER) + 1)]
    contact_master = _EP_DIR / f"{SLUG}_contact.png"

    if args.mux_only:
        t_mx = time.perf_counter()
        concat_acts_and_mux_audio(act_mp4s, out_mp4, WAV_PATH, M4A_PATH)
        build_episode_master_contact_sheet(out_mp4, TL_PATH, contact_master)
        print(f"Wrote master beat contact sheet: {contact_master.name}")
        if args.promote and args.res == "1440p":
            _promote_ep03(tl)
        mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"MUX DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_mx:.1f}s")
        return

    t_pre = time.perf_counter()
    print(f"Pre-loading verified L2/L3 datasets for {w}x{h} (s={w / 1280.0:.2f})...")
    l2 = _load_l2_model()
    b0 = load_orbit_range_bundle(orbit_id=0, min_segments=6, target_k=6)
    b3265 = load_orbit_range_bundle(orbit_id=3265, min_segments=14, target_k=14)
    proofs = json.loads((WAVE_DIR / "l3_twisted_star_k14_proofs.json").read_text(encoding="utf-8"))
    mj = _precache_mathjax(w / 1280.0, proofs)
    zigzag = _build_zigzag_data()
    ob = _build_obstruction_bundle(proofs)
    hub_names, l2_xy = _load_shared_hub_xy(proofs)
    with np.load(WAVE_DIR / "all_tangent_rays.npz") as d:
        rays = {k: d[k].copy() for k in ("ax", "ay", "tx", "ty", "tz", "k", "mult", "orbit_id")}
    ray_b = _precompute_ray_bundle(rays)
    aerial_nodes = _sample_real_aerial_nodes(rays, max_nodes=2600)
    dt_pre = time.perf_counter() - t_pre
    print(f"Pre-loaded assets & {len(aerial_nodes):,} aerial nodes in {dt_pre:.1f}s")

    initargs = (w, h, l2, b0, b3265, mj, zigzag, ob, ray_b, hub_names, l2_xy, aerial_nodes)

    if args.smoke_test is not None:
        smoke_u: dict[str, float] = {
            "HOOK_GLIDE": 0.62,
            "L2_ORIENTATION": 0.85,
            "FILTER_ZIGZAG_VS_MONO": 0.90,
            "WARMUP_2D_BUILD": 0.95,
            "WARMUP_TRIPLE_SPOTLIGHT": 0.65,
            "WARMUP_D2_MANDALA": 0.92,
            "WARMUP_3D_UNFILLED_ROOF": 0.95,
            "K14_2D_BUILD": 0.90,
            "K14_OBSTRUCTION_QED": 0.85,
            "K14_3D_VGABLE": 0.88,
            "SKY_ORTHO_ELEVATION": 0.88,
            "SKY_STARBURST_FLYIN": 0.82,
            "AERIAL_NODES_FIELD": 0.88,
            "AERIAL_PHI_STACK": 0.82,
        }
        t_sm = time.perf_counter()
        tasks: list[tuple[str, int, float, int]] = []
        cue_names: list[str] = []
        k_idx = 1
        for aid in ACT_ORDER:
            act = acts[aid]
            for c_i, cue in enumerate(act["cues"]):
                act_name = str(cue["action"])
                tasks.append((aid, c_i, smoke_u.get(act_name, 0.82), k_idx))
                cue_names.append(f"KF {k_idx:02d} · {act_name}")
                k_idx += 1
        frames_out: list[tuple[str, Image.Image]] = []
        with mp.Pool(processes=nw, initializer=_init_worker, initargs=initargs) as pool:
            for idx, (_, thumb) in enumerate(pool.imap(_smoke_worker, tasks, chunksize=1)):
                frames_out.append((cue_names[idx], thumb))
        save_contact_sheet_from_frames(
            frames_out, args.smoke_test, cols=2, tile_size=(640, 360), header_bar=True
        )
        print(
            f"SMOKE TEST DONE: {len(frames_out)} cues @ {w}x{h} in "
            f"{time.perf_counter() - t_sm:.1f}s -> {args.smoke_test}"
        )
        return

    act_plan = [
        ("act1_hook_and_filter", _act1_frame),
        ("act2_warmup_mandala", _act2_frame),
        ("act3_twin_k14_wings", _act3_frame),
        ("act4_roofline_sky", _act4_frame),
        ("act5_aerial_crystal_nodes", _act5_frame),
    ]
    target_acts = sorted(selected_acts) if selected_acts is not None else list(range(1, 6))
    t_all = time.perf_counter()
    with mp.Pool(processes=nw, initializer=_init_worker, initargs=initargs) as pool:
        for ai in target_acts:
            aid, fn = act_plan[ai - 1]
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
            tasks_a = [(fi, nf, act) for fi in range(nf)]
            try:
                for fi, raw in enumerate(pool.imap(fn, tasks_a, chunksize=4)):
                    stdin.write(raw)  # type: ignore[attr-defined]
                    if fi in c_set and fi not in snaps:
                        snaps[fi] = Image.frombytes("RGB", (w, h), raw)
            except BaseException:
                stdin.close()  # type: ignore[attr-defined]
                proc.wait()
                tmp_seg.unlink(missing_ok=True)
                raise
            stdin.close()  # type: ignore[attr-defined]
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
        _init_worker(*initargs)
        _promote_ep03(tl)
    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE {out_mp4.name} ({mb:.2f} MB) in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
