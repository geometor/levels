"""Render high-res 3D HDR plates of ALL 5,647,366 Level-3 tangent rooflines colored by k."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels.field_render import (  # noqa: E402
    _compose_dominant_specs,
    _gaussian_blur_2d,
    _load_font,
    accum_points,
    accum_segments,
)

NEAR = 0.15
FOV_DEG = 46.0
R_CLIP = 34.0

# Canonical 7-tier depth-k thermal-spectral ramp (shared with WebGL & Act 01)
K_TIER_SPECS: tuple[dict[str, object], ...] = (
    {
        "label": "k = 3–4",
        "k_min": 3,
        "k_max": 4,
        "rgb": (58, 92, 214),
        "hex": "#3a5cd6",
        "boost": 0.90,
    },
    {
        "label": "k = 5–6",
        "k_min": 5,
        "k_max": 6,
        "rgb": (38, 198, 245),
        "hex": "#26c6f5",
        "boost": 0.98,
    },
    {
        "label": "k = 7–8",
        "k_min": 7,
        "k_max": 8,
        "rgb": (46, 213, 155),
        "hex": "#2ed59b",
        "boost": 1.06,
    },
    {
        "label": "k = 9–10",
        "k_min": 9,
        "k_max": 10,
        "rgb": (255, 77, 255),
        "hex": "#ff4dff",
        "boost": 1.15,
    },
    {
        "label": "k = 11–12",
        "k_min": 11,
        "k_max": 12,
        "rgb": (251, 146, 60),
        "hex": "#fb923c",
        "boost": 1.24,
    },
    {
        "label": "k = 13",
        "k_min": 13,
        "k_max": 13,
        "rgb": (255, 209, 102),
        "hex": "#ffd166",
        "boost": 1.32,
    },
    {
        "label": "k = 14",
        "k_min": 14,
        "k_max": 14,
        "rgb": (255, 248, 224),
        "hex": "#fff8e0",
        "boost": 1.42,
    },
)


def tier_of_k(k_arr: np.ndarray) -> np.ndarray:
    """Map integer segment counts ``k = 3..14`` to tier indices ``0..6``."""
    out = np.zeros(len(k_arr), dtype=np.int8)
    out[(k_arr >= 5) & (k_arr <= 6)] = 1
    out[(k_arr >= 7) & (k_arr <= 8)] = 2
    out[(k_arr >= 9) & (k_arr <= 10)] = 3
    out[(k_arr >= 11) & (k_arr <= 12)] = 4
    out[k_arr == 13] = 5
    out[k_arr >= 14] = 6
    return out


def build_camera(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(eye, right, up, forward)`` basis with world-up ``+Z``."""
    e = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - e
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    rn = float(np.linalg.norm(right))
    right = np.array([1.0, 0.0, 0.0]) if rn < 1e-6 else right / rn
    up = np.cross(right, fwd)
    return e, right, up, fwd


def project_rays_to_hdr_buf(
    buf: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    mult: np.ndarray,
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    focal: float,
    w: int,
    h: int,
    *,
    mirror_z: bool = False,
    weight_scale: float = 1.0,
    r_clip: float = R_CLIP,
    chunk: int = 250_000,
) -> None:
    """Vectorized D2-expanded 3D projection into C ``accum_segments`` buffer (``+Z`` upward!)."""
    n = len(ax)
    if n == 0:
        return
    cx_sc, cy_sc = 0.5 * w, 0.5 * h
    hm1 = float(h - 1)
    wm1 = float(w - 1)
    z_sign = -0.80 if mirror_z else 1.0

    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        ax_c = ax[i0:i1].astype(np.float64)
        ay_c = ay[i0:i1].astype(np.float64)
        tx_c = tx[i0:i1].astype(np.float64)
        ty_c = ty[i0:i1].astype(np.float64)
        tz_c = tz[i0:i1].astype(np.float64) * z_sign
        wt_c = (mult[i0:i1].astype(np.float32) * (0.25 * weight_scale))

        # Clip ray endpoint smoothly to world radius r_clip so stray 100k rays stay finite
        rad_a = np.hypot(ax_c, ay_c)
        keep_a = rad_a <= r_clip
        if not np.any(keep_a):
            continue
        ax_c = ax_c[keep_a]
        ay_c = ay_c[keep_a]
        tx_c = tx_c[keep_a]
        ty_c = ty_c[keep_a]
        tz_c = tz_c[keep_a]
        wt_c = wt_c[keep_a]

        dx = tx_c - ax_c
        dy = ty_c - ay_c
        seg_len = np.hypot(dx, dy)
        too_far = seg_len > r_clip * 1.4
        if np.any(too_far):
            sc_f = np.where(too_far, (r_clip * 1.4) / np.maximum(seg_len, 1e-9), 1.0)
            tx_c = ax_c + dx * sc_f
            ty_c = ay_c + dy * sc_f
            tz_c = tz_c * sc_f

        for fx, fy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            p0x = fx * ax_c - eye[0]
            p0y = fy * ay_c - eye[1]
            p0z = np.full_like(p0x, -eye[2])
            p1x = fx * tx_c - eye[0]
            p1y = fy * ty_c - eye[1]
            p1z = tz_c - eye[2]

            z0 = p0x * fwd[0] + p0y * fwd[1] + p0z * fwd[2]
            z1 = p1x * fwd[0] + p1y * fwd[1] + p1z * fwd[2]
            vis = (z0 >= NEAR) | (z1 >= NEAR)
            if not np.any(vis):
                continue
            p0x, p0y, p0z, z0 = p0x[vis], p0y[vis], p0z[vis], z0[vis]
            p1x, p1y, p1z, z1 = p1x[vis], p1y[vis], p1z[vis], z1[vis]
            wv = wt_c[vis]

            x0 = p0x * right[0] + p0y * right[1] + p0z * right[2]
            y0 = p0x * up[0] + p0y * up[1] + p0z * up[2]
            x1 = p1x * right[0] + p1y * right[1] + p1z * right[2]
            y1 = p1x * up[0] + p1y * up[1] + p1z * up[2]

            c0 = z0 < NEAR
            if np.any(c0):
                t = (NEAR - z0[c0]) / np.maximum(z1[c0] - z0[c0], 1e-9)
                x0[c0] = x0[c0] + t * (x1[c0] - x0[c0])
                y0[c0] = y0[c0] + t * (y1[c0] - y0[c0])
                z0[c0] = NEAR
            c1 = z1 < NEAR
            if np.any(c1):
                t = (NEAR - z1[c1]) / np.maximum(z0[c1] - z1[c1], 1e-9)
                x1[c1] = x1[c1] + t * (x0[c1] - x1[c1])
                y1[c1] = y1[c1] + t * (y0[c1] - y1[c1])
                z1[c1] = NEAR

            sx0 = cx_sc + focal * (x0 / z0)
            sy0 = cy_sc - focal * (y0 / z0)
            sx1 = cx_sc + focal * (x1 / z1)
            sy1 = cy_sc - focal * (y1 / z1)

            # CRITICAL: accum_segments flips y via (ymax - wy), so pass wy = (H-1) - sy!
            accum_segments(
                buf,
                sx0,
                hm1 - sy0,
                sx1,
                hm1 - sy1,
                wv,
                xmin=0.0,
                xmax=wm1,
                ymin=0.0,
                ymax=hm1,
                reflect_d2=False,
            )


def _norm_hdr(buf: np.ndarray, *, pct: float = 99.65, gain: float = 8.5, gamma: float = 0.72,
              sigma: float = 0.75) -> np.ndarray:
    nz = buf[buf > 0.0]
    if nz.size == 0:
        return np.zeros_like(buf, dtype=np.float32)
    bl = buf + 0.55 * _gaussian_blur_2d(buf, sigma)
    hi = float(np.percentile(nz, pct))
    v = np.log1p(bl * (gain / max(hi, 1e-6))) / math.log1p(gain)
    return np.power(np.clip(v, 0.0, 1.0), gamma).astype(np.float32)


def _proj_single_poly(
    pts_w: np.ndarray,
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    focal: float,
    w: int,
    h: int,
) -> list[tuple[float, float]]:
    rel = pts_w - eye
    zc = rel @ fwd
    xc = rel @ right
    yc = rel @ up
    out: list[tuple[float, float]] = []
    for i in range(len(pts_w)):
        if zc[i] >= NEAR:
            out.append((0.5 * w + focal * (xc[i] / zc[i]), 0.5 * h - focal * (yc[i] / zc[i])))
    return out


def _draw_vesica_and_rings(
    od: ImageDraw.ImageDraw,
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    focal: float,
    w: int,
    h: int,
    *,
    lw: int = 2,
) -> None:
    ang = np.linspace(0.0, 2.0 * math.pi, 97)
    for rr, col in ((10.0, (52, 72, 102, 85)), (29.2254, (255, 209, 102, 92))):
        rw = np.stack([rr * np.cos(ang), rr * np.sin(ang), np.zeros_like(ang)], axis=-1)
        poly = _proj_single_poly(rw, eye, right, up, fwd, focal, w, h)
        if len(poly) >= 2:
            od.line(poly, fill=col, width=lw)
    for gx_v in (-0.5, 0.5):
        vw = np.stack([gx_v + np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=-1)
        poly = _proj_single_poly(vw, eye, right, up, fwd, focal, w, h)
        if len(poly) >= 2:
            od.line(poly, fill=(255, 77, 255, 195), width=lw)


def _draw_crisp_crown(
    od: ImageDraw.ImageDraw,
    ax: np.ndarray,
    ay: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    k_arr: np.ndarray,
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    focal: float,
    w: int,
    h: int,
    *,
    lw13: int = 2,
    lw14: int = 5,
) -> None:
    """Overlay crisp white-gold k=14 twin V-gable & gold k=13 spines on top of HDR field."""
    seen: set[tuple[int, int, int, int]] = set()
    for mask_k, rgb, lw, glow in (
        (k_arr == 13, (255, 209, 102), lw13, lw13 + 3),
        (k_arr >= 14, (255, 248, 224), lw14, lw14 + 6),
    ):
        for i in np.flatnonzero(mask_k):
            for fx, fy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
                p0 = (round(fx * float(ax[i]) * 100), round(fy * float(ay[i]) * 100))
                p1 = (round(fx * float(tx[i]) * 100), round(fy * float(ty[i]) * 100))
                key = (p0[0], p0[1], p1[0], p1[1])
                if key in seen:
                    continue
                seen.add(key)
                pts = np.asarray(
                    [
                        (fx * float(ax[i]), fy * float(ay[i]), 0.0),
                        (fx * float(tx[i]), fy * float(ty[i]), float(tz[i])),
                    ]
                )
                poly = _proj_single_poly(pts, eye, right, up, fwd, focal, w, h)
                if len(poly) == 2:
                    od.line(poly, fill=(*rgb, 96), width=glow)
                    od.line(poly, fill=(*rgb, 248), width=lw)


def main() -> None:
    """Render Hero (2560x1440) and 3x2 Atlas (2400x1760) of ALL 5.65M tangent rays colored by k."""
    t0 = time.perf_counter()
    wave_dir = _REPO / "runs" / "runpod_l3_waves"
    out_dir = _REPO / "docsrc" / "_static" / "l3_wonders"
    out_dir.mkdir(parents=True, exist_ok=True)
    hero_path = out_dir / "l3_all_tangent_rooflines_hero.png"
    atlas_path = out_dir / "l3_all_tangent_rooflines_atlas.png"

    with np.load(wave_dir / "all_tangent_rays.npz") as dat:
        ax = dat["ax"]
        ay = dat["ay"]
        tx = dat["tx"]
        ty = dat["ty"]
        tz = dat["tz"]
        k_arr = dat["k"]
        mult = dat["mult"]
    summary = json.loads((wave_dir / "all_tangent_apexes_summary.json").read_text(encoding="utf-8"))
    tier = tier_of_k(k_arr)
    hist_exp: dict[str, int] = summary["hist_k_expanded"]
    tier_counts = [
        sum(
            int(hist_exp.get(str(kv), 0))
            for kv in range(int(sp["k_min"]), int(sp["k_max"]) + 1)  # type: ignore[arg-type]
        )
        for sp in K_TIER_SPECS
    ]
    total_exp = int(summary["total_ranges_expanded"])
    print(f"Loaded {len(ax):,} orbit rays ({total_exp:,} D2-expanded) in {time.perf_counter()-t0:.1f}s")  # noqa: E501

    # --- Plate 1: Hero 2560x1440 (ALL 5,647,366 tangent rooflines colored by depth k!) ---
    hw, hh = 2560, 1440
    eye, right, up, fwd = build_camera((11.0, -44.0, 14.5), (0.0, 0.0, 2.6))
    focal_h = (hh * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))

    rgb_list: list[tuple[int, int, int]] = [sp["rgb"] for sp in K_TIER_SPECS]  # type: ignore[misc]
    boosts = tuple(float(sp["boost"]) for sp in K_TIER_SPECS)  # type: ignore[arg-type]

    t_bufs_up = [np.zeros((hh, hw), dtype=np.float32) for _ in K_TIER_SPECS]
    t_bufs_dn = [np.zeros((hh, hw), dtype=np.float32) for _ in K_TIER_SPECS]
    for ti in range(len(K_TIER_SPECS)):
        m = tier == ti
        if not np.any(m):
            continue
        project_rays_to_hdr_buf(
            t_bufs_up[ti], ax[m], ay[m], tx[m], ty[m], tz[m], mult[m],
            eye, right, up, fwd, focal_h, hw, hh, mirror_z=False,
        )
        if ti >= 1:
            # Subtle mirror reflections below z = 0 for k >= 5 so canopy floats over glass
            project_rays_to_hdr_buf(
                t_bufs_dn[ti], ax[m], ay[m], tx[m], ty[m], tz[m], mult[m],
                eye, right, up, fwd, focal_h, hw, hh, mirror_z=True, weight_scale=0.35,
            )

    pct_map = (99.5, 99.6, 99.7, 99.8, 99.9, 99.95, 99.95)
    norms_up = [
        _norm_hdr(t_bufs_up[i], pct=pct_map[i], gain=8.0 + i * 0.8, gamma=0.72 if i < 2 else 0.68)
        for i in range(len(K_TIER_SPECS))
    ]
    norms_dn = [
        _norm_hdr(t_bufs_dn[i], pct=99.8, gain=7.0, gamma=0.78) * 0.42
        for i in range(len(K_TIER_SPECS))
    ]
    hero_up = _compose_dominant_specs(norms_up, rgb_list, hue_gamma=2.5, boosts=boosts)
    hero_dn = _compose_dominant_specs(norms_dn, rgb_list, hue_gamma=2.4, boosts=boosts)
    hero_rgb = np.clip(
        hero_up.astype(np.float32)
        + np.maximum(0.0, hero_dn.astype(np.float32) - np.array([5, 7, 12])),
        0,
        255,
    ).astype(np.uint8)
    hero_img = Image.fromarray(hero_rgb, mode="RGB")
    od = ImageDraw.Draw(hero_img, "RGBA")
    _draw_vesica_and_rings(od, eye, right, up, fwd, focal_h, hw, hh, lw=2)
    _draw_crisp_crown(od, ax, ay, tx, ty, tz, k_arr, eye, right, up, fwd, focal_h, hw, hh)

    # Lower-left obsidian HUD + top-right 7-tier depth-k legend
    f_t = _load_font(38, bold=True)
    f_s = _load_font(24, bold=False)
    f_l = _load_font(21, bold=True)
    title = "All 5,647,366 Golden Tangent Rooflines  ·  Colored by Depth k"
    sub = (
        "Universal elevation α = 13.655° (sin α = φ⁻³, spread s = φ⁻⁶ = 9 − 4√5)  ·  "
        "From k = 3 indigo base to twin k = 14 white-gold crown"
    )
    tw = max(od.textlength(title, font=f_t), od.textlength(sub, font=f_s))
    od.rectangle([48, hh - 146, min(hw - 48, 84 + int(tw) + 46), hh - 44], fill=(5, 7, 12, 206))
    od.rectangle([48, hh - 146, 54, hh - 44], fill=(255, 209, 102, 255))
    od.text((76, hh - 132), title, fill=(248, 249, 250, 252), font=f_t)
    od.text((76, hh - 82), sub, fill=(255, 218, 118, 242), font=f_s)

    lx0 = hw - 430
    od.rectangle([lx0, 38, hw - 42, 38 + 26 + 7 * 30], fill=(5, 7, 12, 208))
    for rev_i in range(7):
        ti = 6 - rev_i
        sp = K_TIER_SPECS[ti]
        col = sp["rgb"]
        assert isinstance(col, tuple)
        yy = 52 + rev_i * 30
        od.rectangle([lx0 + 16, yy + 4, lx0 + 40, yy + 22], fill=(*col, 250))
        cnt_lbl = "4 rays (2 twins)" if ti == 6 else f"{tier_counts[ti]:,} ranges"
        od.text(
            (lx0 + 54, yy),
            f"{sp['label']:9s}  {cnt_lbl}",
            fill=(235, 240, 248, 246),
            font=f_l,
        )
    hero_img.save(hero_path)
    print(f"Saved Hero plate ({time.perf_counter()-t0:.1f}s) -> {hero_path}")

    # --- Plate 2: 3x2 Depth-Band & Vanishing-Apex Floor Atlas (2400x1760) ---
    panel, pad, head, cap = 760, 24, 112, 54
    aw, ah = 3 * panel + 4 * pad, head + 2 * (panel + cap) + pad
    atlas = Image.new("RGB", (aw, ah), (5, 7, 12))
    ad = ImageDraw.Draw(atlas)
    f_at = _load_font(34, bold=True)
    f_as = _load_font(19, bold=False)
    f_pt = _load_font(18, bold=True)
    f_ps = _load_font(13, bold=False)
    ad.text(
        (aw // 2, 24),
        "Level 3 · Tangent Rooflines by Ladder Depth k  &  Vanishing-Apex Floor Map",
        fill=(248, 249, 250),
        font=f_at,
        anchor="mt",
    )
    ad.text(
        (aw // 2, 70),
        f"{total_exp:,} exact α = 13.655° tangent rays  ·  "
        "Every progressive golden range collapses to one straight spine & vanishing apex P∞",
        fill=(148, 163, 184),
        font=f_as,
        anchor="mt",
    )

    focal_p = (panel * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))
    bands: list[tuple[str, str, tuple[int, ...]]] = [
        ("k = 12–14 · Apex Cathedrals", "White-gold k=14, gold k=13, amber k=12", (4, 5, 6)),
        ("k = 10–11 · High-Tier Spines", "Amber k=11 & vivid magenta k=10", (3, 4)),
        ("k = 8–9 · Crystalline Canopy", "Magenta k=9 & emerald k=8", (2, 3)),
        ("k = 6–7 · Mid-Depth Tapestry", "Emerald k=7 & cyan k=6", (1, 2)),
        ("All k = 3–14 · Full 5.65M Canopy", f"{total_exp:,} tangent rooflines colored by k", (0, 1, 2, 3, 4, 5, 6)),  # noqa: E501
    ]

    for idx in range(6):
        row, col_i = divmod(idx, 3)
        px = pad + col_i * (panel + pad)
        py = head + row * (panel + cap + pad)

        if idx < 5:
            btitle, bsub, tis = bands[idx]
            if idx == 4:
                # Re-use full hero normalized aspect-correct crop into panel!
                p_arr = hero_up
                # Center square crop of hero (1440x1440) -> 760x760
                x_off = (hw - hh) // 2
                pimg = Image.fromarray(p_arr[:, x_off : x_off + hh], mode="RGB").resize(
                    (panel, panel), Image.Resampling.LANCZOS
                )
                pod = ImageDraw.Draw(pimg, "RGBA")
                _draw_vesica_and_rings(pod, eye, right, up, fwd, focal_h * (panel / hh), panel, panel, lw=1)  # noqa: E501
            else:
                k_lo = 12 if idx == 0 else (10 if idx == 1 else (8 if idx == 2 else 6))
                k_hi = 14 if idx == 0 else k_lo + 1
                b_norms: list[np.ndarray] = []
                b_rgbs: list[tuple[int, int, int]] = []
                for kv_pair in ((k_lo, k_lo), (k_hi, k_hi)) if idx != 0 else ((12, 12), (13, 13), (14, 14)):  # noqa: E501
                    mk = (k_arr >= kv_pair[0]) & (k_arr <= kv_pair[1])
                    buf_k = np.zeros((panel, panel), dtype=np.float32)
                    project_rays_to_hdr_buf(
                        buf_k, ax[mk], ay[mk], tx[mk], ty[mk], tz[mk], mult[mk],
                        eye, right, up, fwd, focal_p, panel, panel,
                    )
                    b_norms.append(_norm_hdr(buf_k, pct=99.8, gain=9.0, gamma=0.68, sigma=0.85))
                    ti_k = int(tier_of_k(np.asarray([kv_pair[0]]))[0])
                    rgb_k = K_TIER_SPECS[ti_k]["rgb"]
                    assert isinstance(rgb_k, tuple)
                    b_rgbs.append(rgb_k)
                pimg = Image.fromarray(
                    _compose_dominant_specs(b_norms, b_rgbs, hue_gamma=2.4), mode="RGB"
                )
                pod = ImageDraw.Draw(pimg, "RGBA")
                _draw_vesica_and_rings(pod, eye, right, up, fwd, focal_p, panel, panel, lw=1)
                if idx == 0:
                    _draw_crisp_crown(
                        pod, ax, ay, tx, ty, tz, k_arr, eye, right, up, fwd,
                        focal_p, panel, panel, lw13=1, lw14=3,
                    )
            accent = K_TIER_SPECS[tis[-1]]["rgb"]
            assert isinstance(accent, tuple)
        else:
            # Panel 6: Vanishing-Apex Floor Map (z = 0, [-6.5, 6.5]^2) colored by max/dominant k
            ext = 6.5
            p_bufs = [np.zeros((panel, panel), dtype=np.float32) for _ in K_TIER_SPECS]
            for ti in range(len(K_TIER_SPECS)):
                m = tier == ti
                if not np.any(m):
                    continue
                accum_points(
                    p_bufs[ti],
                    ax[m].astype(np.float64),
                    ay[m].astype(np.float64),
                    mult[m].astype(np.float32) * 0.25,
                    xmin=-ext,
                    xmax=ext,
                    ymin=-ext,
                    ymax=ext,
                    reflect_d2=True,
                )
            p_norms = [
                _norm_hdr(p_bufs[i], pct=99.7, gain=7.5 + i * 0.8, gamma=0.72, sigma=0.75)
                for i in range(len(K_TIER_SPECS))
            ]
            pimg = Image.fromarray(
                _compose_dominant_specs(p_norms, rgb_list, hue_gamma=2.5, boosts=boosts),
                mode="RGB",
            )
            pod = ImageDraw.Draw(pimg, "RGBA")
            sc_f = (panel - 1) / (2.0 * ext)
            # Vesica circles on floor
            for gv in (-0.5, 0.5):
                px_v = (gv + ext) * sc_f
                py_v = ext * sc_f
                pod.ellipse([px_v - sc_f, py_v - sc_f, px_v + sc_f, py_v + sc_f],
                            outline=(255, 255, 255, 92), width=1)
            # Highlight top 8 vanishing-apex cone hubs
            for hub in summary.get("top_apex_hubs", [])[:8]:
                hx, hy = float(hub["x"]), float(hub["y"])
                if abs(hx) > ext or abs(hy) > ext:
                    continue
                sx_h = (hx + ext) * sc_f
                sy_h = (ext - hy) * sc_f
                pod.ellipse([sx_h - 6, sy_h - 6, sx_h + 6, sy_h + 6],
                            outline=(255, 248, 224, 210), width=2)
            btitle = "Vanishing-Apex Floor Map  P∞ (z = 0)"
            bsub = "All 5.65M apexes colored by k  ·  Rings: top 8 cone hubs"
            accent = (255, 209, 102)

        atlas.paste(pimg, (px, py))
        ad.rectangle([px, py, px + panel - 1, py + panel - 1], outline=(42, 57, 79), width=1)
        ad.text((px + panel // 2, py + panel + 10), btitle, fill=accent, font=f_pt, anchor="mt")
        ad.text((px + panel // 2, py + panel + 34), bsub, fill=(148, 163, 184), font=f_ps, anchor="mt")  # noqa: E501

    atlas.save(atlas_path)
    print(f"Saved 3x2 Atlas ({time.perf_counter()-t0:.1f}s) -> {atlas_path}")


if __name__ == "__main__":
    main()
