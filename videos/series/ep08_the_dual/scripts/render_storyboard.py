"""Render Episode 8 ("The Dual") 12 native 1280x720 storyboard keyframes + contact sheet.

Strictly uses real exact geometry from ``build_level(2)``,
``runs/l3_structures_sigs.npz``, ``videos/series/common/cache_polar_dual.npz``,
and verified JSON summaries in ``runs/runpod_l3_waves/``. Single-process only,
zero Matplotlib, zero synthetic cartoons, zero PNG upscaling.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

_EP_DIR = Path(__file__).resolve().parents[1]
_SERIES_ROOT = _EP_DIR.parent
_COMMON_DIR = _SERIES_ROOT / "common"
_REPO_ROOT = _SERIES_ROOT.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_COMMON_DIR, _SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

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
    composite_explorer_over_rgb,
    draw_left_tally,
    draw_tv_overlay,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from series_common import save_contact_sheet_from_frames  # noqa: E402

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font, accum_lines  # noqa: E402

W, H = 1280, 720
OUT_DIR = _EP_DIR / "storyboard"
POLAR_CACHE = _COMMON_DIR / "cache_polar_dual.npz"
SIGS_PATH = _REPO_ROOT / "runs" / "l3_structures_sigs.npz"
TWISTED_JSON = _REPO_ROOT / "runs" / "runpod_l3_waves" / "l3_twisted_star_k14_proofs.json"
ENV_JSON = _REPO_ROOT / "runs" / "runpod_l3_waves" / "l3_envelopes_duality_summary.json"
HARM_JSON = _REPO_ROOT / "runs" / "runpod_l3_waves" / "l3_harmonics_towers_summary.json"

PHI = (1.0 + math.sqrt(5.0)) * 0.5
SQRT3 = math.sqrt(3.0)
SQRT5 = math.sqrt(5.0)
SQRT15 = math.sqrt(15.0)
SAFE_Y_720 = 590

VIOLET = (167, 139, 250)
SLATE_BLUE = (108, 138, 178)
CORAL = (255, 107, 107)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _load_bundle() -> dict[str, object]:
    """Load exact L2 model, L3 line signatures, polar dual cache, and summaries."""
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

    twisted = json.loads(TWISTED_JSON.read_text(encoding="utf-8"))
    env_sum = json.loads(ENV_JSON.read_text(encoding="utf-8"))
    harm_sum = json.loads(HARM_JSON.read_text(encoding="utf-8"))
    return {
        "pts_xy": pts_xy,
        "l2_lines": l2_lines,
        "l2_circs": l2_circs,
        "lsigs": lsigs,
        "dual": dual_data,
        "twisted": twisted,
        "env": env_sum,
        "harm": harm_sum,
    }


def _spread_masks(lsigs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute exact boolean masks for the 5 D6 spread families."""
    a, b = lsigs[:, 0], lsigs[:, 1]
    s = (a * a) / (a * a + b * b)
    families: dict[str, list[float]] = {
        "hex": [0.0, 0.25, 0.75, 1.0],
        "star": [
            3.0 / 8.0,
            5.0 / 8.0,
            (7.0 - 3.0 * SQRT5) / 16.0,
            (7.0 + 3.0 * SQRT5) / 16.0,
            (9.0 - 3.0 * SQRT5) / 16.0,
            (9.0 + 3.0 * SQRT5) / 16.0,
        ],
        "split12": [
            1.0 / 16.0,
            15.0 / 16.0,
            (9.0 - 3.0 * SQRT5) / 32.0,
            (9.0 + 3.0 * SQRT5) / 32.0,
            (23.0 - 3.0 * SQRT5) / 32.0,
            (23.0 + 3.0 * SQRT5) / 32.0,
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


def _draw_compact_left_stack(
    im: Image.Image,
    rows: list[tuple[str, str, tuple[int, int, int]]],
    *,
    y_top: int = 124,
    row_step: int = 56,
    val_size: int = 30,
    lbl_size: int = 13,
    divider_after: int | None = None,
    math_block: tuple[str, Image.Image] | None = None,
    extra_math: Image.Image | None = None,
    scrim_alpha: float = 228.0,
) -> None:
    """Draw a clean, frameless flush-left HUD stack guaranteed to clear y=590."""
    f_lbl = _load_font(lbl_size, bold=True)
    f_val = _load_font(val_size, bold=True)
    probe = ImageDraw.Draw(im)

    x_left = 48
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
        tot_h += 18
    if math_block is not None:
        tot_h += 24 + lbl_size + 6 + math_block[1].height
    if extra_math is not None:
        tot_h += 14 + extra_math.height

    sc_w = min(W, int(round(x_left + max_w + 96)))
    sy0 = max(0, y_top - 22)
    sy1 = min(SAFE_Y_720, y_top + tot_h + 22)
    sh = max(1, sy1 - sy0)

    xs = np.linspace(0.0, 1.0, sc_w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.36, 0.0, 1.0)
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
    sc_arr[..., 3] = (scrim_alpha * (fy[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(sc_arr, mode="RGBA")
    od = ImageDraw.Draw(ov)

    lbl_col = (182, 196, 218, 238)
    div_col = (94, 114, 144, 175)
    cy = y_top - sy0
    for idx, (lbl, val, col) in enumerate(rows):
        if cy + lbl_size + val_size > sh + 2:
            break
        od.text((x_left, cy), lbl, fill=lbl_col, font=f_lbl)
        od.text((x_left, cy + lbl_size + 4), val, fill=(*col, 255), font=f_val)
        cy += row_step
        if divider_after is not None and idx == divider_after:
            od.line([(x_left, cy - 5), (x_left + 72, cy - 5)], fill=div_col, width=1)
            cy += 14

    if math_block is not None and cy + 16 + math_block[1].height <= sh + 8:
        od.line([(x_left, cy - 2), (x_left + 72, cy - 2)], fill=div_col, width=1)
        cy += 12
        od.text((x_left, cy), math_block[0], fill=lbl_col, font=f_lbl)
        cy += lbl_size + 6
        if cy + math_block[1].height <= sh:
            ov.alpha_composite(math_block[1], (x_left, cy))
            cy += math_block[1].height + 10

    if extra_math is not None and cy + extra_math.height <= sh:
        ov.alpha_composite(extra_math, (x_left, cy))

    patch = im.crop((0, sy0, sc_w, sy1)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, sy0))


def _render_mandala_hdr(
    dx: np.ndarray,
    dy: np.ndarray,
    nsec: np.ndarray,
    *,
    cx: float,
    cy: float,
    half_x: float,
    w: int = W,
    h: int = H,
    mode: str = "radiolarian",
    star_mask: np.ndarray | None = None,
    dot_r: float = 1.65,
    bloom_strength: float = 0.48,
    bloom_radius: float = 1.6,
    unit_circle_alpha: int = 120,
    show_seed_a: bool = False,
) -> Image.Image:
    """Render silky subpixel bioluminescent Polar Dual HDR field with golden weighting."""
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

        # Log golden weighting so rich pencils glow gold while structural lines read teal/cyan
        wt_gold = np.log1p(np.maximum(0.0, ns) / 140.0).astype(np.float32)
        g_norm = wt_gold / max(1.0, float(np.percentile(wt_gold, 98.0)))
        wt = (0.38 + 0.62 * g_norm).astype(np.float32)

        colors = np.empty((len(xv), 3), dtype=np.float32)
        sm = star_mask[ok] if (mode == "star_split" and star_mask is not None) else None
        if mode == "star_split" and sm is not None:
            # Deep sapphire-indigo field so 150 gold twisted-star ribs blaze cleanly on top
            colors[:, 0] = 0.08
            colors[:, 1] = 0.36
            colors[:, 2] = 0.68
            wt = np.where(sm, 0.0, wt * 0.44).astype(np.float32)
        elif mode == "comet":
            g_t = np.clip(wt_gold / max(1.0, float(np.percentile(wt_gold, 95.0))), 0.0, 1.0)
            colors[:, 0] = 0.08 + 0.92 * (g_t**1.35)
            colors[:, 1] = 0.78 + 0.16 * g_t
            colors[:, 2] = 0.92 - 0.56 * (g_t**1.2)
            wt = np.where(ns > 2000, wt * 1.40, wt * 0.80).astype(np.float32)
        else:
            # Radiolarian Mandala: deep teal/cyan scalloped envelopes, bright amber-gold core
            g_t = np.clip(wt_gold / max(1.0, float(np.percentile(wt_gold, 92.0))), 0.0, 1.0)
            in_ring = np.exp(-((rr_world - 2.3094) ** 2) / 0.10).astype(np.float32)
            r_in = np.clip(1.0 - (rr_world / 1.45), 0.0, 1.0).astype(np.float32)
            gold_mix = np.clip(0.76 * (g_t**1.05) + 0.46 * r_in * (0.4 + 0.6 * g_t), 0.0, 1.0)
            b_r = 0.04 + 0.05 * in_ring
            b_g = 0.66 + 0.28 * in_ring
            b_b = 0.88 + 0.08 * in_ring
            colors[:, 0] = b_r * (1.0 - gold_mix) + 1.00 * gold_mix
            colors[:, 1] = b_g * (1.0 - gold_mix) + 0.79 * gold_mix
            colors[:, 2] = b_b * (1.0 - gold_mix) + 0.24 * gold_mix

        rad = max(1, int(math.ceil(dot_r * 1.6)))
        inv_2s2 = 1.0 / max(0.35, 2.0 * (dot_r * 0.52) ** 2)
        max_r2 = (dot_r * 1.65) ** 2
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
                kw = np.exp(-r2[in_k] * inv_2s2).astype(np.float32)
                wk = wt[in_k] * kw
                for ci in range(3):
                    np.add.at(rgb[:, :, ci], (py_k, px_o), wk * colors[in_k, ci])

        # Render the 150 blazing golden star points cleanly into a dedicated overlay layer
        if star_rgb is not None and sm is not None and np.any(sm):
            s_ix, s_iy = ix[sm], iy[sm]
            s_fx, s_fy = frac_x[sm], frac_y[sm]
            s_rad = 3
            s_inv = 1.0 / (2.0 * 1.35 * 1.35)
            for dy_o in range(-s_rad, s_rad + 1):
                dd_y = float(dy_o) - s_fy
                py_o = np.clip(s_iy + dy_o, 0, h - 1)
                for dx_o in range(-s_rad, s_rad + 1):
                    dd_x = float(dx_o) - s_fx
                    r2 = dd_x * dd_x + dd_y * dd_y
                    kw = np.exp(-r2 * s_inv).astype(np.float32)
                    px_o = np.clip(s_ix + dx_o, 0, w - 1)
                    np.add.at(star_rgb[:, :, 0], (py_o, px_o), kw * 1.00)
                    np.add.at(star_rgb[:, :, 1], (py_o, px_o), kw * 0.80)
                    np.add.at(star_rgb[:, :, 2], (py_o, px_o), kw * 0.22)

    lum = np.max(rgb, axis=2)
    nz = lum[lum > 0.03]
    p92 = float(np.percentile(nz, 92.0)) if nz.size > 0 else 1.0
    sc_base = 1.05 if mode == "star_split" else 1.55
    norm_lum = np.clip(lum * (sc_base / max(p92, 1e-6)), 0.0, 14.0)
    disp_lum = np.clip((norm_lum / (1.0 + norm_lum * 0.42)) ** 0.54, 0.0, 1.0)
    hue = rgb / np.maximum(lum[:, :, None], 1e-6)
    core_f = np.clip(hue * disp_lum[:, :, None] * 255.0, 0.0, 255.0)
    core_im = Image.fromarray(core_f.astype(np.uint8), mode="RGB")

    # Multi-scale subtle bioluminescent HDR glow (wide soft aura + tight core)
    aura_sm = core_im.resize((max(16, w // 4), max(16, h // 4)), Image.Resampling.BILINEAR)
    aura = aura_sm.filter(ImageFilter.GaussianBlur(radius=2.0)).resize(
        (w, h), Image.Resampling.BILINEAR
    )
    halo = core_im.filter(ImageFilter.GaussianBlur(radius=bloom_radius))
    bg = np.array(BG_RGB, dtype=np.float32)[None, None, :]
    out_f = (
        bg
        + core_f
        + np.asarray(halo, dtype=np.float32) * bloom_strength
        + np.asarray(aura, dtype=np.float32) * (bloom_strength * 0.30)
    )

    if star_rgb is not None:
        s_lum = np.max(star_rgb, axis=2)
        s_disp = np.clip((s_lum * 1.35) ** 0.62, 0.0, 1.0)
        s_hue = star_rgb / np.maximum(s_lum[:, :, None], 1e-6)
        s_core = np.clip(s_hue * s_disp[:, :, None] * 255.0, 0.0, 255.0)
        s_halo = np.asarray(
            Image.fromarray(s_core.astype(np.uint8), mode="RGB").filter(
                ImageFilter.GaussianBlur(radius=2.6)
            ),
            dtype=np.float32,
        )
        # Dim background slightly under blazing golden star points for jewel contrast
        out_f = bg + (out_f - bg) * 0.62 + s_core * 1.05 + s_halo * 0.72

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
                width_px=1.6,
            )
        if show_seed_a:
            ec.draw_highlight_point(
                -0.5, 0.0, cx, cy, half_x, color=EXPLORER_SEED, alpha=210, outer_radius_px=6.5
            )
            ec.draw_point(-0.5, 0.0, cx, cy, half_x, radius_px=3.0, ring_px=1.3, is_seed=True)
        im = composite_explorer_over_rgb(im, ec.finish())
    return im


def _kf01_hook_mandala(bundle: dict[str, object]) -> Image.Image:
    """100% ZERO-TEXT full-bleed 17,474-pt Polar Dual Radiolarian Mandala."""
    dual: dict[str, np.ndarray] = bundle["dual"]  # type: ignore[assignment]
    ok = dual["ok"]
    return _render_mandala_hdr(
        dual["ux"][ok],
        dual["uy"][ok],
        dual["nsec"][ok],
        cx=0.0,
        cy=0.0,
        half_x=3.05,
        mode="radiolarian",
        dot_r=1.45,
        bloom_strength=0.46,
        bloom_radius=1.6,
        unit_circle_alpha=0,
    )


def _draw_top_left_scrim(
    im: Image.Image, *, w_sc: int = 620, h_sc: int = 128, alpha: float = 215.0
) -> None:
    """Soft feathered obsidian scrim behind the top-left title over bright HDR fields."""
    sw = min(W, w_sc)
    sh = min(H, h_sc)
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
    arr[..., 3] = (alpha * (fy[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(arr, mode="RGBA")
    patch = im.crop((0, 0, sw, sh)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, 0))


def _kf02_l2_hex_angles(bundle: dict[str, object]) -> Image.Image:
    """Mandatory L2 Orientation (1/2): 10 lines locked onto 6 hex angles, 51 anchors."""
    pts_xy: dict[str, tuple[float, float]] = bundle["pts_xy"]  # type: ignore[assignment]
    l2_lines: list[dict[str, object]] = bundle["l2_lines"]  # type: ignore[assignment]
    l2_circs: list[dict[str, object]] = bundle["l2_circs"]  # type: ignore[assignment]

    cx, cy, hx = -1.65, -0.35, 5.55
    cv = ExplorerCanvas(W, H, ss=2)

    # Layer 2 subtle rings on twin launch apexes V, W
    for hid in ("V", "W"):
        if hid in pts_xy:
            px, py = pts_xy[hid]
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_GOLD, alpha=215, outer_radius_px=8.8
            )

    # Quiet architectural gray circles (16)
    for ci in l2_circs:
        cv.draw_circle_static(
            ci["center"],
            float(ci["r"]),
            cx,
            cy,
            hx,
            color=GRAY_CIRC,
            alpha=145,
            width_px=1.25,  # type: ignore[arg-type]
        )

    # All 10 L2 lines locked on 0, 30, 60, 90, 120, 150 degrees (cyan)
    for li in l2_lines:
        cv.draw_ray_line(
            li["p1"],
            li["p2"],
            1.0,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=220,
            width_px=1.9,
            tip_glow=False,  # type: ignore[arg-type]
        )

    # Refined Explorer points (203)
    for pid, (px, py) in pts_xy.items():
        if pid in ("A", "B"):
            continue
        cv.draw_point(px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720, alpha=240)
    for sid in ("A", "B"):
        px, py = pts_xy[sid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)

    # Upright sans-serif labels in unoccupied sectors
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
            cv.draw_label(px, py, pid, cx, cy, hx, offset_px=(ox, oy), size_px=21, color=col)

    im = cv.finish()
    draw_tv_overlay(
        im, title="Six Hex Angles Only", kicker="LEVEL 2  ·  ORIENTATION", title_alpha=1.0
    )
    draw_left_tally(
        im,
        points=203,
        lines=10,
        circles=16,
        extras=[
            ("TWISTED STAR LINES", "0", CORAL),
            ("HARMONIC QUADRUPLES", "84", EXPLORER_TEAL),
            ("FUTURE STAR ANCHORS", "51", EXPLORER_GOLD),
        ],
    )
    return im


def _kf03_l2_polar_dual(bundle: dict[str, object]) -> Image.Image:
    """Mandatory L2 Orientation (2/2): 10 L2 lines dualize to 8 lone dots + 2 axes -> inf."""
    l2_lines: list[dict[str, object]] = bundle["l2_lines"]  # type: ignore[assignment]
    cx, cy, hx = -1.35, -0.25, 4.25
    cv = ExplorerCanvas(W, H, ss=2)

    # Subtle guide rails X = ±2 and Y = ±2/sqrt(3)
    y_ef = 2.0 / SQRT3
    for gx in (-2.0, 2.0):
        cv.draw_segment((gx, -2.5), (gx, 2.5), cx, cy, hx, color=GRAY_LINE, alpha=145, width_px=1.2)
    for gy in (-y_ef, y_ef):
        cv.draw_segment((-3.1, gy), (3.1, gy), cx, cy, hx, color=GRAY_LINE, alpha=145, width_px=1.2)

    # Primal origin axes [ A B ] and [ E F ] departing to infinity
    cv.draw_ray_line(
        (-0.5, 0.0),
        (0.5, 0.0),
        1.0,
        cx,
        cy,
        hx,
        color=EXPLORER_LINE,
        alpha=115,
        width_px=1.5,
        tip_glow=False,
    )
    cv.draw_ray_line(
        (0.0, -0.866),
        (0.0, 0.866),
        1.0,
        cx,
        cy,
        hx,
        color=EXPLORER_LINE,
        alpha=115,
        width_px=1.5,
        tip_glow=False,
    )

    # Magenta unit circle (center of polar inversion)
    cv.draw_circle_static(
        (0.0, 0.0), 1.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=230, width_px=2.2
    )

    # Origin marker: canonical white core over Layer-2 magenta ring
    cv.draw_highlight_point(
        0.0, 0.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=230, outer_radius_px=6.6
    )
    cv.draw_point(0.0, 0.0, cx, cy, hx, radius_px=2.8, ring_px=1.3, fill_color=EXPLORER_WHITE)

    # Label the 2 vanishing origin axes cleanly
    cv.draw_label(
        2.32, 0.0, "[ A B ] → ∞", cx, cy, hx, offset_px=(0, -20), size_px=15, color=EXPLORER_LINE
    )
    cv.draw_label(
        0.0, 1.55, "[ E F ] → ∞", cx, cy, hx, offset_px=(64, 0), size_px=15, color=EXPLORER_LINE
    )

    # 8 finite dual dots with Layer-2 gold highlight rings + upright sans-serif labels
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
    for li in l2_lines:
        dual = li["dual"]
        if dual is None:
            continue
        dx, dy = dual  # type: ignore[misc]
        lid = str(li["id"])
        cv.draw_highlight_point(
            dx, dy, cx, cy, hx, color=EXPLORER_GOLD, alpha=190, outer_radius_px=8.0
        )
        cv.draw_point(dx, dy, cx, cy, hx, radius_px=3.6, ring_px=1.6, fill_color=EXPLORER_WHITE)
        ox, oy = lbl_offsets.get(lid, (0, -22))
        cv.draw_label(dx, dy, lid, cx, cy, hx, offset_px=(ox, oy), size_px=16, color=EXPLORER_WHITE)

    im = cv.finish()
    mj = render_mathjax_rgba(
        r"P^* = \left(-\frac{a}{c},\,-\frac{b}{c}\right)",
        ex_px=13.5,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    mj_rails = render_mathjax_rgba(
        r"X = \pm 2,\quad Y = \pm\frac{2}{\sqrt{3}}",
        ex_px=11.5,
        color=EXPLORER_TEAL,
        halo_px=2,
    )
    draw_tv_overlay(
        im, title="Eight Lone Dual Dots", kicker="LEVEL 2  ·  POLAR DUAL", title_alpha=1.0
    )
    _draw_compact_left_stack(
        im,
        [
            ("FINITE DUAL DOTS", "8", EXPLORER_GOLD),
            ("ORIGIN AXES → ∞", "2", EXPLORER_LINE),
        ],
        y_top=132,
        row_step=62,
        val_size=36,
        math_block=("INVERSION LAW", mj),
        extra_math=mj_rails,
    )
    return im


def _kf04_twisted_star(bundle: dict[str, object]) -> Image.Image:
    """150-line ±7.761244° 12-Fold Twisted Golden Star (+75 gold / -75 cyan)."""
    lsigs: np.ndarray = bundle["lsigs"]  # type: ignore[assignment]
    dual: dict[str, np.ndarray] = bundle["dual"]  # type: ignore[assignment]
    is_star = dual["is_star"]
    a, b, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]
    ang = (np.degrees(np.arctan2(-a, b)) + 180.0) % 30.0
    theta_star = math.degrees(math.atan(1.0 / (SQRT3 * (PHI**3))))
    is_plus = is_star & (np.abs(((ang - theta_star) + 15.0) % 30.0 - 15.0) < 1e-4)
    is_minus = is_star & (~is_plus)

    cx, cy, hx = -1.25, 0.0, 3.85
    hy = hx * H / W
    xmin, xmax = cx - hx, cx + hx
    ymin, ymax = cy - hy, cy + hy

    # Crisp native HDR glow for +75 (gold) and -75 (cyan) over pure obsidian #05070c
    b_p = np.zeros((H, W), dtype=np.float32)
    b_m = np.zeros((H, W), dtype=np.float32)
    accum_lines(b_p, a[is_plus], b[is_plus], c[is_plus], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    accum_lines(
        b_m, a[is_minus], b[is_minus], c[is_minus], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax
    )
    vp = np.clip(b_p * 0.72, 0.0, 1.8) ** 0.78
    vm = np.clip(b_m * 0.72, 0.0, 1.8) ** 0.78
    rgb = np.empty((H, W, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + vp * 248.0 + vm * 44.0
    rgb[:, :, 1] = BG_RGB[1] + vp * 192.0 + vm * 198.0
    rgb[:, :, 2] = BG_RGB[2] + vp * 62.0 + vm * 242.0
    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    # Subtle exact outer bound r = 2.477 + crisp top vector accents
    cv = ExplorerCanvas(W, H, ss=2, transparent=True)
    cv.draw_circle_static(
        (0.0, 0.0), 2.477099, cx, cy, hx, color=GRAY_LINE, alpha=175, width_px=1.3
    )
    cv.draw_point(0.0, 0.0, cx, cy, hx, radius_px=2.2, ring_px=1.0, fill_color=EXPLORER_WHITE)

    im = composite_explorer_over_rgb(base, cv.finish())
    mj = render_mathjax_rgba(
        r"\theta^* = \arctan\!\left(\frac{1}{\sqrt{3}\,\varphi^3}\right) \approx \pm 7.761^\circ",
        ex_px=11.0,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    draw_tv_overlay(
        im, title="Twisted Golden Star", kicker="LEVEL 3  ·  CHIRAL STARFIELD", title_alpha=1.0
    )
    _draw_compact_left_stack(
        im,
        [
            ("STAR LINES (+75 / −75)", "150", EXPLORER_GOLD),
            ("SHARE OF L3 LINES", "0.85%", EXPLORER_LINE),
            ("GOLDEN SECTIONS", "7,405,244", EXPLORER_GOLD),
            ("CONCENTRATION", "15.9% · 18.7×", EXPLORER_TEAL),
        ],
        y_top=126,
        row_step=58,
        val_size=30,
        math_block=("EXACT TILT ANGLE", mj),
        scrim_alpha=240.0,
    )
    return im


def _kf05_star_anchors(bundle: dict[str, object]) -> Image.Image:
    """51 real L2 anchor points launching the Twisted Star, led by V, W (12 each)."""
    pts_xy: dict[str, tuple[float, float]] = bundle["pts_xy"]  # type: ignore[assignment]
    l2_lines: list[dict[str, object]] = bundle["l2_lines"]  # type: ignore[assignment]
    l2_circs: list[dict[str, object]] = bundle["l2_circs"]  # type: ignore[assignment]
    lsigs: np.ndarray = bundle["lsigs"]  # type: ignore[assignment]
    dual: dict[str, np.ndarray] = bundle["dual"]  # type: ignore[assignment]
    is_star = dual["is_star"]
    sa, sb, sc = lsigs[is_star, 0], lsigs[is_star, 1], lsigs[is_star, 2]

    cx, cy, hx = -1.65, -0.35, 5.55
    cv = ExplorerCanvas(W, H, ss=2)

    # Whisper-quiet L2 architectural ghost + faint star rays
    for ci in l2_circs:
        cv.draw_circle_static(
            ci["center"], float(ci["r"]), cx, cy, hx, color=GRAY_CIRC, alpha=95, width_px=1.0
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
            alpha=110,
            width_px=1.0,
            tip_glow=False,
        )  # type: ignore[arg-type]
    for ai, bi, ci in zip(sa, sb, sc, strict=True):
        p0 = (-float(ai * ci), -float(bi * ci))
        p1 = (p0[0] - float(bi), p0[1] + float(ai))
        cv.draw_ray_line(
            p0, p1, 1.0, cx, cy, hx, color=EXPLORER_GOLD, alpha=48, width_px=0.9, tip_glow=False
        )

    # Classify L2 points by exact star-line incidence
    star_counts: dict[str, int] = {}
    for pid, (px, py) in pts_xy.items():
        cnt = int((np.abs(sa * px + sb * py + sc) < 1e-6).sum())
        if cnt > 0:
            star_counts[pid] = cnt

    # Non-anchor L2 points dim
    for pid, (px, py) in pts_xy.items():
        if pid in star_counts or pid in ("A", "B"):
            continue
        cv.draw_point(px, py, cx, cy, hx, radius_px=1.7, ring_px=0.8, alpha=125)

    # Layer-2 rings on active anchors by tier
    for pid, cnt in star_counts.items():
        px, py = pts_xy[pid]
        if cnt == 12:
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_GOLD, alpha=235, outer_radius_px=10.0
            )
        elif cnt == 10:
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_LINE, alpha=215, outer_radius_px=7.4
            )
        elif cnt == 8:
            cv.draw_highlight_point(
                px, py, cx, cy, hx, color=EXPLORER_TEAL, alpha=185, outer_radius_px=5.8
            )

    # Layer-4 crisp white moated cores for all 51 star anchors
    for pid, cnt in star_counts.items():
        px, py = pts_xy[pid]
        r_pt = 3.4 if cnt == 12 else (2.9 if cnt == 10 else PT_R_720)
        cv.draw_point(px, py, cx, cy, hx, radius_px=r_pt, ring_px=PT_RING_720, alpha=255)
    for sid in ("A", "B"):
        px, py = pts_xy[sid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)

    # Clean non-overlapping upright sans-serif labels for top hubs
    labels = [
        ("V", (24, -14), EXPLORER_GOLD),
        ("W", (24, 4), EXPLORER_GOLD),
        ("C", (-24, -18), EXPLORER_TEAL),
        ("D", (24, -18), EXPLORER_TEAL),
        ("A6", (-26, -16), EXPLORER_LINE),
        ("L4", (26, -16), EXPLORER_LINE),
        ("E7", (-26, 16), EXPLORER_LINE),
        ("F8", (26, 16), EXPLORER_LINE),
        ("F7", (-26, -14), EXPLORER_LINE),
        ("K4", (26, -14), EXPLORER_LINE),
        ("G8", (-26, 14), EXPLORER_LINE),
        ("Z5", (26, 14), EXPLORER_LINE),
    ]
    for pid, off, col in labels:
        if pid in pts_xy:
            px, py = pts_xy[pid]
            cv.draw_label(px, py, pid, cx, cy, hx, offset_px=off, size_px=18, color=col)

    im = cv.finish()
    draw_tv_overlay(
        im,
        title="Fifty-One Launch Anchors",
        kicker="LEVEL 2 → LEVEL 3  ·  TWISTED STAR",
        title_alpha=1.0,
    )
    _draw_compact_left_stack(
        im,
        [
            ("L2 STAR ANCHORS", str(len(star_counts)), EXPLORER_WHITE),
            ("V, W", "12 rays ea.", EXPLORER_GOLD),
            ("12 DECA-HUBS", "10 rays ea.", EXPLORER_LINE),
            ("C, D", "8 rays ea.", EXPLORER_TEAL),
        ],
        y_top=132,
        row_step=62,
        val_size=30,
        divider_after=0,
        scrim_alpha=244.0,
    )
    return im


def _kf06_spread_stars(bundle: dict[str, object]) -> Image.Image:
    """5 D6 Spread Stars: 850 lines (4.84%) carrying 21,997,480 sections (47.27%)."""
    lsigs: np.ndarray = bundle["lsigs"]  # type: ignore[assignment]
    masks = _spread_masks(lsigs)
    a, b, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]

    cx, cy, hx = -1.45, 0.0, 3.85
    hy = hx * H / W
    xmin, xmax = cx - hx, cx + hx
    ymin, ymax = cy - hy, cy + hy

    # Dominant-hue native HDR line weave so 850 lines stay crisp & jewel-clean (zero soup)
    palette = [
        ("hex", EXPLORER_LINE, 0.55),
        ("star", EXPLORER_GOLD, 0.85),
        ("split12", EXPLORER_CIRCLE, 0.72),
        ("dodec", EXPLORER_TEAL, 0.56),
        ("rat28", VIOLET, 0.48),
    ]
    acc_r = np.zeros((H, W), dtype=np.float32)
    acc_g = np.zeros((H, W), dtype=np.float32)
    acc_b = np.zeros((H, W), dtype=np.float32)
    max_val = np.zeros((H, W), dtype=np.float32)

    for key, col, gain in palette:
        m = masks[key]
        buf = np.zeros((H, W), dtype=np.float32)
        accum_lines(buf, a[m], b[m], c[m], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        v = np.clip(buf * gain * 0.52, 0.0, 1.35) ** 0.88
        is_dom = v > max_val
        max_val = np.maximum(max_val, v)
        acc_r = np.where(is_dom, v * (col[0] / 255.0), acc_r * 0.90 + v * (col[0] / 255.0) * 0.25)
        acc_g = np.where(is_dom, v * (col[1] / 255.0), acc_g * 0.90 + v * (col[1] / 255.0) * 0.25)
        acc_b = np.where(is_dom, v * (col[2] / 255.0), acc_b * 0.90 + v * (col[2] / 255.0) * 0.25)

    rgb = np.empty((H, W, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + np.clip(acc_r, 0.0, 1.0) * 245.0
    rgb[:, :, 1] = BG_RGB[1] + np.clip(acc_g, 0.0, 1.0) * 245.0
    rgb[:, :, 2] = BG_RGB[2] + np.clip(acc_b, 0.0, 1.0) * 245.0
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    draw_tv_overlay(
        im, title="Five Spread Stars", kicker="LEVEL 3  ·  DIHEDRAL SYMMETRY", title_alpha=1.0
    )
    _draw_compact_left_stack(
        im,
        [
            ("HEX LATTICE · 278", "20.48%", EXPLORER_LINE),
            ("TWISTED STAR · 150", "15.91%", EXPLORER_GOLD),
            ("SPLIT-12 · 94", "4.82%", EXPLORER_CIRCLE),
            ("DODECAGONAL · 156", "4.14%", EXPLORER_TEAL),
            ("RATIONAL-28 · 172", "1.92%", VIOLET),
            ("850 LINES (4.84%)", "47.27%", EXPLORER_WHITE),
        ],
        y_top=124,
        row_step=58,
        val_size=28,
        divider_after=4,
        scrim_alpha=246.0,
    )
    return im


def _kf07_super_pencil_ring(bundle: dict[str, object]) -> Image.Image:
    """10-hub Super-Pencil Ring + 8 emergent L3 hubs at (±3/2, ±√3·φ^±1)."""
    pts_xy: dict[str, tuple[float, float]] = bundle["pts_xy"]  # type: ignore[assignment]
    lsigs: np.ndarray = bundle["lsigs"]  # type: ignore[assignment]
    a, b, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]

    cx, cy, hx = -1.65, -0.35, 5.55
    hy = hx * H / W
    xmin, xmax = cx - hx, cx + hx
    ymin, ymax = cy - hy, cy + hy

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

    # Native HDR weave of the 3 concurrent hub families
    b_g = np.zeros((H, W), dtype=np.float32)
    b_c = np.zeros((H, W), dtype=np.float32)
    b_t = np.zeros((H, W), dtype=np.float32)
    accum_lines(b_g, a[m_vw], b[m_vw], c[m_vw], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    accum_lines(b_c, a[m_hex], b[m_hex], c[m_hex], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    accum_lines(b_t, a[m_luc], b[m_luc], c[m_luc], xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)

    def _norm(arr: np.ndarray) -> np.ndarray:
        nz = arr[arr > 0]
        hi = max(1.0, float(np.percentile(nz, 99.0))) if nz.size > 0 else 1.0
        return np.clip(np.log1p(arr * (3.6 / hi)) / math.log1p(6.0), 0.0, 1.0) ** 1.35

    vg, vc, vt = _norm(b_g), _norm(b_c), _norm(b_t)
    rgb = np.empty((H, W, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + vg * 215.0 + vc * 38.0 + vt * 12.0
    rgb[:, :, 1] = BG_RGB[1] + vg * 172.0 + vc * 165.0 + vt * 192.0
    rgb[:, :, 2] = BG_RGB[2] + vg * 58.0 + vc * 225.0 + vt * 175.0
    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    cv = ExplorerCanvas(W, H, ss=2, transparent=True)
    # 8 emergent L3 hubs as crisp magenta diamonds
    l3_hubs: list[tuple[float, float]] = []
    for sx in (-1.5, 1.5):
        for sy in (-1.0, 1.0):
            for pw in (PHI, 1.0 / PHI):
                hx_p, hy_p = sx, sy * SQRT3 * pw
                l3_hubs.append((hx_p, hy_p))
                d_r = 0.085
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
                    outline_alpha=245,
                    width_px=1.8,
                    fill_rgba=(*EXPLORER_CIRCLE, 110),
                )

    # 10 L2 super-hubs on top with Layer-2 rings & crisp white cores
    hub_groups = [
        (vw_ids, EXPLORER_GOLD, 9.8, 3.6),
        (hex_ids, EXPLORER_LINE, 8.2, 3.2),
        (luc_ids, EXPLORER_TEAL, 8.2, 3.2),
    ]
    for grp, col, r_hl, r_pt in hub_groups:
        for pid in grp:
            px, py = pts_xy[pid]
            cv.draw_highlight_point(px, py, cx, cy, hx, color=col, alpha=230, outer_radius_px=r_hl)
            cv.draw_point(px, py, cx, cy, hx, radius_px=r_pt, ring_px=PT_RING_720, alpha=255)

    lbl_off = {
        "V": (24, 12, EXPLORER_GOLD),
        "W": (24, -12, EXPLORER_GOLD),
        "A6": (-26, -18, EXPLORER_LINE),
        "L4": (26, -18, EXPLORER_LINE),
        "E7": (-26, 18, EXPLORER_LINE),
        "F8": (26, 18, EXPLORER_LINE),
        "F7": (-28, -16, EXPLORER_TEAL),
        "K4": (28, -16, EXPLORER_TEAL),
        "G8": (-28, 16, EXPLORER_TEAL),
        "Z5": (28, 16, EXPLORER_TEAL),
    }
    for pid, (ox, oy, col) in lbl_off.items():
        px, py = pts_xy[pid]
        cv.draw_label(px, py, pid, cx, cy, hx, offset_px=(ox, oy), size_px=16, color=col)

    im = composite_explorer_over_rgb(base, cv.finish())
    mj = render_mathjax_rgba(
        r"\left(\pm\frac{3}{2},\,\pm\sqrt{3}\,\varphi^{\pm 1}\right)",
        ex_px=11.0,
        color=EXPLORER_CIRCLE,
        halo_px=2,
    )
    draw_tv_overlay(
        im, title="Super-Pencil Ring", kicker="LEVEL 3  ·  CONCURRENCY HUBS", title_alpha=1.0
    )
    _draw_compact_left_stack(
        im,
        [
            ("V, W  (182 LINES EA.)", "2,171,228", EXPLORER_GOLD),
            ("GOLDEN-HEX 4  (180 EA.)", "2,166,112", EXPLORER_LINE),
            ("LUCAS-29 4  (180 EA.)", "2,165,573", EXPLORER_TEAL),
            ("EMERGENT L3 HUBS", "8", EXPLORER_CIRCLE),
        ],
        y_top=128,
        row_step=60,
        val_size=28,
        math_block=("L3 HUB COORDINATES", mj),
    )
    return im


def _kf08_morph_pencils(bundle: dict[str, object]) -> Image.Image:
    """Primal -> Dual morph: concurrent pencils through A,B / E,F / V,W -> beaded straight rails."""
    pts_xy: dict[str, tuple[float, float]] = bundle["pts_xy"]  # type: ignore[assignment]
    lsigs: np.ndarray = bundle["lsigs"]  # type: ignore[assignment]
    a, b, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]

    cx, cy, hx = -1.65, -0.35, 5.50
    cv = ExplorerCanvas(W, H, ss=2)

    # Subtle magenta unit circle + center
    cv.draw_circle_static(
        (0.0, 0.0), 1.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=210, width_px=2.0
    )

    # Rails: A, B -> X = ±2; E, F -> Y = ±2/√3; V, W -> Y = ±2/√15
    y_ef = 2.0 / SQRT3
    y_vw = 2.0 / SQRT15
    rail_defs = [
        ("A", EXPLORER_SEED, "v", -2.0),
        ("B", EXPLORER_SEED, "v", 2.0),
        ("E", EXPLORER_LINE, "h", -y_ef),
        ("F", EXPLORER_LINE, "h", y_ef),
        ("V", EXPLORER_GOLD, "h", -y_vw),
        ("W", EXPLORER_GOLD, "h", y_vw),
    ]

    # Subtle guide lines for the 6 dual rails (clipped cleanly above safe bottom zone)
    for _pid, col, orient, val in rail_defs:
        if orient == "v":
            cv.draw_segment(
                (val, -1.90), (val, 2.55), cx, cy, hx, color=col, alpha=130, width_px=1.4
            )
        else:
            cv.draw_segment(
                (-3.4, val), (3.4, val), cx, cy, hx, color=col, alpha=130, width_px=1.4
            )

    # Subtle connecting morph rays from origin to representative dual beads on B and W
    for pid, col in (("B", EXPLORER_SEED), ("W", EXPLORER_GOLD), ("F", EXPLORER_LINE)):
        px, py = pts_xy[pid]
        m = (np.abs(a * px + b * py + c) < 1e-6) & (np.abs(c) > 1e-6)
        ux = -a[m] / c[m]
        uy = -b[m] / c[m]
        vis = (np.abs(ux) <= 3.35) & (uy >= -1.88) & (uy <= 2.45)
        ux, uy = ux[vis], uy[vis]
        # Draw ~14 faint primal->dual projection spokes to convey the morph motion
        step = max(1, len(ux) // 12)
        for qx, qy in zip(ux[::step], uy[::step], strict=False):
            cv.draw_segment(
                (0.0, 0.0), (float(qx), float(qy)), cx, cy, hx, color=col, alpha=42, width_px=0.85
            )

    # Crisp real dual beads for every finite line through A, B, E, F, V, W
    for pid, col, _orient, _val in rail_defs:
        px, py = pts_xy[pid]
        m = (np.abs(a * px + b * py + c) < 1e-6) & (np.abs(c) > 1e-6)
        ux = -a[m] / c[m]
        uy = -b[m] / c[m]
        for qx, qy in zip(ux, uy, strict=True):
            if abs(qx) <= 3.45 and -1.90 <= qy <= 2.50:
                cv.draw_point(
                    float(qx), float(qy), cx, cy, hx, radius_px=2.3, ring_px=0.95, fill_color=col
                )

    # Mark primal hubs A, B (green), E, F (cyan ring), V, W (gold ring)
    for pid, col in (
        ("A", EXPLORER_SEED),
        ("B", EXPLORER_SEED),
        ("E", EXPLORER_LINE),
        ("F", EXPLORER_LINE),
        ("V", EXPLORER_GOLD),
        ("W", EXPLORER_GOLD),
    ):
        px, py = pts_xy[pid]
        cv.draw_highlight_point(px, py, cx, cy, hx, color=col, alpha=210, outer_radius_px=7.2)
        cv.draw_point(px, py, cx, cy, hx, radius_px=3.0, ring_px=1.3, is_seed=pid in ("A", "B"))

    # Clean upright sans-serif labels for hubs and rail IDs
    cv.draw_label(
        -2.0, -1.35, "A*", cx, cy, hx, offset_px=(-22, 0), size_px=17, color=EXPLORER_SEED
    )
    cv.draw_label(2.0, -1.35, "B*", cx, cy, hx, offset_px=(22, 0), size_px=17, color=EXPLORER_SEED)
    cv.draw_label(2.65, y_ef, "F*", cx, cy, hx, offset_px=(0, -18), size_px=17, color=EXPLORER_LINE)
    cv.draw_label(2.65, -y_ef, "E*", cx, cy, hx, offset_px=(0, 18), size_px=17, color=EXPLORER_LINE)
    cv.draw_label(2.65, y_vw, "W*", cx, cy, hx, offset_px=(0, -18), size_px=17, color=EXPLORER_GOLD)
    cv.draw_label(2.65, -y_vw, "V*", cx, cy, hx, offset_px=(0, 18), size_px=17, color=EXPLORER_GOLD)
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
    mj = render_mathjax_rgba(
        r"X = \pm 2,\;\; Y = \pm\frac{2}{\sqrt{3}},\;\; Y = \pm\frac{2}{\sqrt{15}}",
        ex_px=10.5,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    draw_tv_overlay(im, title="Pencils Become Rails", kicker="PRIMAL → DUAL MORPH", title_alpha=1.0)
    _draw_compact_left_stack(
        im,
        [
            ("A, B RAILS", "129 pts ea.", EXPLORER_SEED),
            ("E, F RAILS", "109 pts ea.", EXPLORER_LINE),
            ("V, W RAILS", "181 pts ea.", EXPLORER_GOLD),
        ],
        y_top=132,
        row_step=62,
        val_size=30,
        math_block=("EXACT DUAL RAILS", mj),
    )
    return im


def _kf09_morph_envelopes(bundle: dict[str, object]) -> Image.Image:
    """18 tangents of R=sqrt(3)/4 -> r*=2.309 ring; 24 Vesica tangents; parallel Thales spokes."""
    lsigs: np.ndarray = bundle["lsigs"]  # type: ignore[assignment]
    a, b, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]

    cx, cy, hx = -1.15, 0.0, 4.10
    cv = ExplorerCanvas(W, H, ss=2)

    r_primal = SQRT3 / 4.0
    r_dual = 1.0 / r_primal  # 4/sqrt(3) ≈ 2.3094
    m_ring = np.abs(np.abs(c) - r_primal) < 1e-6
    m_ell = np.abs(a * a + 0.75 * b * b - c * c) < 1e-6

    # Draw subtle primal tangent lines of R = sqrt(3)/4 inside background
    for ai, bi, ci in zip(a[m_ring], b[m_ring], c[m_ring], strict=True):
        p0 = (-float(ai * ci), -float(bi * ci))
        p1 = (p0[0] - float(bi), p0[1] + float(ai))
        cv.draw_ray_line(
            p0, p1, 1.0, cx, cy, hx, color=EXPLORER_TEAL, alpha=38, width_px=0.9, tip_glow=False
        )

    # Real parallel Thales bundles (0..150 deg) dualizing into crisp radial spokes!
    ang = (np.degrees(np.arctan2(-a, b)) + 180.0) % 180.0
    for target_ang in (0.0, 30.0, 60.0, 90.0, 120.0, 150.0):
        m_p = (np.abs(((ang - target_ang) + 90.0) % 180.0 - 90.0) < 1e-4) & (np.abs(c) > 1e-6)
        rad = math.radians(target_ang + 90.0)
        ux_d, uy_d = math.cos(rad), math.sin(rad)
        cv.draw_segment(
            (-3.2 * ux_d, -3.2 * uy_d),
            (3.2 * ux_d, 3.2 * uy_d),
            cx,
            cy,
            hx,
            color=SLATE_BLUE,
            alpha=95,
            width_px=1.0,
        )
        for qx, qy in zip(-a[m_p] / c[m_p], -b[m_p] / c[m_p], strict=True):
            if math.hypot(qx, qy) <= 3.15:
                cv.draw_point(
                    float(qx),
                    float(qy),
                    cx,
                    cy,
                    hx,
                    radius_px=1.8,
                    ring_px=0.7,
                    fill_color=SLATE_BLUE,
                )

    # Primal circle R = √3/4 (subtle teal), unit circle (magenta), dual ring r* = 4/√3 (bright teal)
    cv.draw_circle_static(
        (0.0, 0.0), r_primal, cx, cy, hx, color=EXPLORER_TEAL, alpha=145, width_px=1.5
    )
    cv.draw_circle_static(
        (0.0, 0.0), 1.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=205, width_px=1.9
    )
    cv.draw_circle_static(
        (0.0, 0.0), r_dual, cx, cy, hx, color=EXPLORER_TEAL, alpha=220, width_px=2.0
    )

    # Smooth dual oval of Vesica ellipse (1, √3/2) is x^2/1 + y^2/(4/3) = 1
    ell_pts = [
        (math.cos(2.0 * math.pi * i / 180.0), (2.0 / SQRT3) * math.sin(2.0 * math.pi * i / 180.0))
        for i in range(180)
    ]
    cv.draw_polygon(ell_pts, cx, cy, hx, outline=EXPLORER_GOLD, outline_alpha=210, width_px=1.8)

    # 18 teal dual beads on outer ring r* = 4/√3
    for qx, qy in zip(-a[m_ring] / c[m_ring], -b[m_ring] / c[m_ring], strict=True):
        cv.draw_highlight_point(
            float(qx), float(qy), cx, cy, hx, color=EXPLORER_TEAL, alpha=190, outer_radius_px=6.6
        )
        cv.draw_point(
            float(qx), float(qy), cx, cy, hx, radius_px=3.0, ring_px=1.2, fill_color=EXPLORER_WHITE
        )

    # 24 gold dual beads on the dual Vesica oval
    for qx, qy in zip(-a[m_ell] / c[m_ell], -b[m_ell] / c[m_ell], strict=True):
        cv.draw_highlight_point(
            float(qx), float(qy), cx, cy, hx, color=EXPLORER_GOLD, alpha=195, outer_radius_px=6.2
        )
        cv.draw_point(
            float(qx), float(qy), cx, cy, hx, radius_px=2.8, ring_px=1.1, fill_color=EXPLORER_WHITE
        )

    im = cv.finish()
    mj = render_mathjax_rgba(
        r"R = \frac{\sqrt{3}}{4} \;\mapsto\; r^* = \frac{4}{\sqrt{3}} \approx 2.309",
        ex_px=10.5,
        color=EXPLORER_TEAL,
        halo_px=2,
    )
    draw_tv_overlay(
        im, title="Envelopes & Radial Spokes", kicker="DUAL RECIPROCITY", title_alpha=1.0
    )
    _draw_compact_left_stack(
        im,
        [
            ("OUTER DUAL RING", "18 tangents", EXPLORER_TEAL),
            ("VESICA DUAL OVAL", "24 tangents", EXPLORER_GOLD),
            ("THALES PARALLEL TRIPLES", "352 → spokes", SLATE_BLUE),
        ],
        y_top=132,
        row_step=62,
        val_size=28,
        math_block=("RECIPROCAL RADIUS", mj),
    )
    return im


def _kf10_full_origin_dual(bundle: dict[str, object]) -> Image.Image:
    """Full 17,474-pt Origin Polar Dual Mandala with verified breakdown."""
    dual: dict[str, np.ndarray] = bundle["dual"]  # type: ignore[assignment]
    ok = dual["ok"]
    im = _render_mandala_hdr(
        dual["ux"][ok],
        dual["uy"][ok],
        dual["nsec"][ok],
        cx=-1.20,
        cy=0.0,
        half_x=4.15,
        mode="radiolarian",
        dot_r=1.40,
        bloom_strength=0.44,
        bloom_radius=1.5,
        unit_circle_alpha=195,
    )
    _draw_top_left_scrim(im, w_sc=620, h_sc=122, alpha=220.0)
    draw_tv_overlay(
        im,
        title="The Radiolarian Mandala",
        kicker="LEVEL 3  ·  17,474 DUAL POINTS",
        title_alpha=1.0,
    )
    _draw_compact_left_stack(
        im,
        [
            ("INSIDE UNIT (r < 1)", "6,510", EXPLORER_GOLD),
            ("ON UNIT CIRCLE (r = 1)", "4", EXPLORER_CIRCLE),
            ("OUTSIDE UNIT (r > 1)", "10,960", EXPLORER_TEAL),
            ("UNIQUE RADII", "4,278", EXPLORER_WHITE),
            ("ORIGIN LINES → ∞", "88", EXPLORER_LINE),
        ],
        y_top=124,
        row_step=52,
        val_size=26,
        divider_after=2,
        scrim_alpha=238.0,
    )
    return im


def _kf11_dual_variants(bundle: dict[str, object]) -> Image.Image:
    """Single flush-left HUD (x=48) comparing Star Dual & Seed-A Comet Dual in right two-thirds."""
    dual: dict[str, np.ndarray] = bundle["dual"]  # type: ignore[assignment]
    ok = dual["ok"]
    ok_a = dual["ok_a"]

    # Place both dual views cleanly in the open right two-thirds (x >= 360)
    split_x = 820
    pw_left = split_x - 360  # 460 px
    pw_right = W - split_x  # 460 px

    left = _render_mandala_hdr(
        dual["ux"][ok],
        dual["uy"][ok],
        dual["nsec"][ok],
        cx=0.0,
        cy=0.0,
        half_x=2.75,
        w=pw_left,
        h=H,
        mode="star_split",
        star_mask=dual["is_star"][ok],
        dot_r=1.35,
        bloom_strength=0.44,
        bloom_radius=1.5,
        unit_circle_alpha=155,
    )
    right = _render_mandala_hdr(
        dual["ax"][ok_a],
        dual["ay"][ok_a],
        dual["nsec"][ok_a],
        cx=0.75,
        cy=0.0,
        half_x=3.85,
        w=pw_right,
        h=H,
        mode="comet",
        dot_r=1.35,
        bloom_strength=0.46,
        bloom_radius=1.5,
        unit_circle_alpha=150,
        show_seed_a=True,
    )

    canvas = Image.new("RGB", (W, H), BG_RGB)
    canvas.paste(left, (360, 0))
    canvas.paste(right, (split_x, 0))

    d = ImageDraw.Draw(canvas)
    d.line([(360, 0), (360, H)], fill=(38, 52, 74), width=1)
    d.line([(split_x, 0), (split_x, H)], fill=(58, 76, 104), width=1)

    mj_tilt = render_mathjax_rgba(
        r"\theta^* \approx \pm 7.761^\circ",
        ex_px=12.0,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    _draw_top_left_scrim(canvas, w_sc=420, h_sc=122, alpha=230.0)
    draw_tv_overlay(
        canvas,
        title="Dual Variants",
        kicker="STAR  ·  SEED-A COMET",
        title_alpha=1.0,
    )
    _draw_compact_left_stack(
        canvas,
        [
            ("SPREAD-STAR DUAL", "150 pts", EXPLORER_GOLD),
            ("SEED-A COMET DUAL", "17,432 pts", EXPLORER_TEAL),
            ("LINES THROUGH A → ∞", "130", EXPLORER_SEED),
        ],
        y_top=132,
        row_step=62,
        val_size=28,
        divider_after=0,
        math_block=("STAR TILT", mj_tilt),
        scrim_alpha=240.0,
    )
    return canvas


def _kf12_living_forms(bundle: dict[str, object]) -> Image.Image:
    """Central dark cavity & scalloped envelopes + Dual Golden Ray Fans + 4 mechanisms."""
    dual: dict[str, np.ndarray] = bundle["dual"]  # type: ignore[assignment]
    lsigs: np.ndarray = bundle["lsigs"]  # type: ignore[assignment]
    pts_xy: dict[str, tuple[float, float]] = bundle["pts_xy"]  # type: ignore[assignment]
    ok = dual["ok"]
    a, b, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]

    cx, cy, hx = -1.05, 0.0, 2.55
    base = _render_mandala_hdr(
        dual["ux"][ok],
        dual["uy"][ok],
        dual["nsec"][ok],
        cx=cx,
        cy=cy,
        half_x=hx,
        mode="radiolarian",
        dot_r=1.50,
        bloom_strength=0.48,
        bloom_radius=1.7,
        unit_circle_alpha=155,
    )

    # Subtle Dual Golden Ray Fan radiating from the origin through top W* track beads
    cv = ExplorerCanvas(W, H, ss=2, transparent=True)
    wx, wy = pts_xy["W"]
    mw = (np.abs(a * wx + b * wy + c) < 1e-6) & (np.abs(c) > 1e-6)
    ux_w, uy_w = -a[mw] / c[mw], -b[mw] / c[mw]
    order = np.argsort(ux_w)
    ux_w, uy_w = ux_w[order], uy_w[order]
    in_view = np.abs(ux_w) <= 2.6
    for qx, qy in zip(ux_w[in_view][::3], uy_w[in_view][::3], strict=False):
        cv.draw_segment(
            (0.0, 0.0),
            (float(qx), float(qy)),
            cx,
            cy,
            hx,
            color=EXPLORER_GOLD,
            alpha=78,
            width_px=1.0,
        )
    # Mark subtle golden rail points along W*
    for qx, qy in zip(ux_w[in_view][::3], uy_w[in_view][::3], strict=False):
        cv.draw_point(
            float(qx), float(qy), cx, cy, hx, radius_px=1.9, ring_px=0.6, fill_color=EXPLORER_GOLD
        )

    im = composite_explorer_over_rgb(base, cv.finish())
    _draw_top_left_scrim(im, w_sc=620, h_sc=122, alpha=224.0)
    draw_tv_overlay(im, title="Why It Looks Alive", kicker="MORPHOLOGICAL GRAMMAR", title_alpha=1.0)
    _draw_compact_left_stack(
        im,
        [
            ("MECHANISM 1", "Harmonic Tapering", EXPLORER_TEAL),
            ("MECHANISM 2", "Klein Symmetry + Radicals", EXPLORER_LINE),
            ("MECHANISM 3", "Curved Negative Space", EXPLORER_CIRCLE),
            ("MECHANISM 4", "Golden Nucleus & Ray Fans", EXPLORER_GOLD),
        ],
        y_top=144,
        row_step=68,
        val_size=26,
    )
    return im


def main() -> None:
    """Render all 12 native 1280x720 keyframes and the 4x3 contact sheet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = _load_bundle()

    specs = [
        ("kf_01_hook_mandala.png", "KF 01 · HOOK MANDALA (ZERO TEXT)", _kf01_hook_mandala),
        ("kf_02_l2_hex_angles.png", "KF 02 · L2 HEX ANGLES", _kf02_l2_hex_angles),
        ("kf_03_l2_polar_dual.png", "KF 03 · L2 POLAR DUAL (8 DOTS)", _kf03_l2_polar_dual),
        ("kf_04_twisted_star.png", "KF 04 · 150-LINE TWISTED STAR", _kf04_twisted_star),
        ("kf_05_star_anchors.png", "KF 05 · 51 L2 LAUNCH ANCHORS", _kf05_star_anchors),
        ("kf_06_spread_stars.png", "KF 06 · 5 D6 SPREAD STARS", _kf06_spread_stars),
        (
            "kf_07_super_pencil_ring.png",
            "KF 07 · 10-HUB SUPER-PENCIL RING",
            _kf07_super_pencil_ring,
        ),
        ("kf_08_morph_pencils.png", "KF 08 · PENCILS → BEADED RAILS", _kf08_morph_pencils),
        ("kf_09_morph_envelopes.png", "KF 09 · ENVELOPES & SPOKES", _kf09_morph_envelopes),
        ("kf_10_full_origin_dual.png", "KF 10 · 17,474-PT ORIGIN DUAL", _kf10_full_origin_dual),
        ("kf_11_dual_variants.png", "KF 11 · STAR & SEED-A COMET DUAL", _kf11_dual_variants),
        ("kf_12_living_forms.png", "KF 12 · 4 ORGANIC MECHANISMS", _kf12_living_forms),
    ]

    frames: list[tuple[str, Image.Image]] = []
    for fname, label, fn in specs:
        im = fn(bundle)
        out_path = OUT_DIR / fname
        im.save(out_path)
        frames.append((label, im))
        print(f"Saved {out_path.name} ({im.size[0]}x{im.size[1]})")

    contact_path = OUT_DIR / "storyboard_contact.png"
    save_contact_sheet_from_frames(
        frames, contact_path, cols=4, tile_size=(640, 360), header_bar=True
    )
    print(f"Saved {contact_path.name}")


if __name__ == "__main__":
    main()
