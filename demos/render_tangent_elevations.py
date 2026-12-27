"""Render 3 dead-on 1:1 orthographic architectural elevation plates (2560x1440, zero Matplotlib)."""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
_DEMOS = _REPO / "demos"
for _p in (_SRC, _DEMOS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from geometor.levels.field_render import (  # noqa: E402
    _compose_dominant_specs,
    _load_font,
    accum_segments,
)
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402
from render_all_tangent_rooflines_plates import (  # noqa: E402
    K_TIER_SPECS,
    _norm_hdr,
    tier_of_k,
)

W, H = 2560, 1440
PHI = (1.0 + math.sqrt(5.0)) / 2.0
SIN_A = PHI ** -3
COS_A = math.sqrt(1.0 - SIN_A * SIN_A)
ALPHA_DEG = math.degrees(math.asin(SIN_A))


def project_rays_ortho_hdr(
    buf: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    mult: np.ndarray,
    *,
    az_rad: float,
    u_center: float,
    z_base_px: float,
    px_per_unit: float,
    reflect_d2: bool = True,
    mirror_z: bool = False,
    weight_scale: float = 1.0,
    r_clip: float = 42.0,
    chunk: int = 300_000,
) -> None:
    """Project 3D tangent rays into a true 1:1 orthographic elevation buffer (``+Z`` upward)."""
    n = len(ax)
    if n == 0:
        return
    bh, bw = buf.shape
    hm1 = float(bh - 1)
    wm1 = float(bw - 1)
    cx_sc = 0.5 * bw
    ca = math.cos(az_rad)
    sa = math.sin(az_rad)
    z_sign = -0.80 if mirror_z else 1.0
    d2_list = ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)) if reflect_d2 else ((1.0, 1.0),)

    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        ax_c = ax[i0:i1].astype(np.float64)
        ay_c = ay[i0:i1].astype(np.float64)
        tx_c = tx[i0:i1].astype(np.float64)
        ty_c = ty[i0:i1].astype(np.float64)
        tz_c = tz[i0:i1].astype(np.float64) * z_sign
        wt_base = mult[i0:i1].astype(np.float32) * (
            (0.25 if reflect_d2 else 1.0) * weight_scale
        )

        # Keep rays whose origin lies inside r_clip; clip overly long outer rays cleanly
        keep = np.hypot(ax_c, ay_c) <= r_clip
        if not np.any(keep):
            continue
        ax_c, ay_c = ax_c[keep], ay_c[keep]
        tx_c, ty_c, tz_c = tx_c[keep], ty_c[keep], tz_c[keep]
        wt_base = wt_base[keep]

        dx = tx_c - ax_c
        dy = ty_c - ay_c
        seg_l = np.hypot(dx, dy)
        far = seg_l > r_clip * 1.35
        if np.any(far):
            scf = np.where(far, (r_clip * 1.35) / np.maximum(seg_l, 1e-9), 1.0)
            tx_c = ax_c + dx * scf
            ty_c = ay_c + dy * scf
            tz_c = tz_c * scf

        for fx, fy in d2_list:
            u0 = (fx * ax_c) * ca + (fy * ay_c) * sa
            u1 = (fx * tx_c) * ca + (fy * ty_c) * sa
            sx0 = cx_sc + (u0 - u_center) * px_per_unit
            sy0 = z_base_px
            sx1 = cx_sc + (u1 - u_center) * px_per_unit
            sy1 = z_base_px - tz_c * px_per_unit

            accum_segments(
                buf,
                sx0,
                np.full_like(sx0, hm1 - sy0),
                sx1,
                hm1 - sy1,
                wt_base,
                xmin=0.0,
                xmax=wm1,
                ymin=0.0,
                ymax=hm1,
                reflect_d2=False,
            )


def _draw_arch_ortho(
    od: ImageDraw.ImageDraw,
    x0: float,
    x1: float,
    tx_fn: Callable[[float], float],
    ty_fn: Callable[[float], float],
    ppu: float,
    stroke_rgba: tuple[int, int, int, int],
    fill_rgba: tuple[int, int, int, int] | None,
    lw: int,
    *,
    n_seg: int = 48,
    progress: float = 1.0,
) -> None:
    p = max(0.0, min(1.0, progress))
    if p <= 0.005:
        return
    mx = 0.5 * (x0 + x1)
    r = 0.5 * abs(x1 - x0)
    if r * ppu < 0.5:
        return
    steps = max(6, int(math.ceil(n_seg * p)))
    max_a = math.pi * p
    pts = [
        (
            tx_fn(mx - r * math.cos(max_a * k / steps)),
            ty_fn(r * math.sin(max_a * k / steps)),
        )
        for k in range(steps + 1)
    ]
    if fill_rgba is not None and p >= 0.99:
        od.polygon(pts, fill=fill_rgba)
    od.line(pts, fill=stroke_rgba, width=lw, joint="curve")


def _draw_right_angle(
    od: ImageDraw.ImageDraw,
    kx: float,
    ky: float,
    rx_u: float,
    ry_u: float,
    sz: float = 11.0,
    col: tuple[int, int, int, int] = (76, 201, 240, 230),
) -> None:
    """Draw a tiny square right-angle mark ``⊥`` at tangency point ``(kx, ky)`` in screen px."""
    # Tangent vector perpendicular to radius vector (rx_u, ry_u)
    tx_u, ty_u = -ry_u, rx_u
    p1 = (kx + rx_u * sz, ky + ry_u * sz)
    p2 = (p1[0] + tx_u * sz, p1[1] + ty_u * sz)
    p3 = (kx + tx_u * sz, ky + ty_u * sz)
    od.line([p1, p2, p3], fill=col, width=2)


def _draw_dashed_line(
    od: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    col: tuple[int, int, int, int],
    lw: int = 2,
    dash: float = 9.0,
    gap: float = 6.0,
) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        od.line(
            [(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)],
            fill=col,
            width=lw,
        )
        pos += dash + gap


def _load_orbit_3265_wings() -> tuple[list[float], list[float], float]:
    with np.load(_REPO / "runs" / "runpod_l3_waves" / "sections" / "orbit_3265.npz") as dat:
        tri = dat["triples"]
        pt_s = dat["pt_s"]
        pt_x = dat["pt_x"]
        pt_y = dat["pt_y"]
    _, _, longs, _ = extract_progressive_ranges_from_triples(
        tri, pt_s, min_segments=3, top_min_segments=14
    )
    exp_pts = next(it for it in longs if it["direction"] == "expanding")["point_indices"]
    con_pts = next(it for it in longs if it["direction"] == "contracting")["point_indices"]
    assert isinstance(exp_pts, list) and isinstance(con_pts, list)
    exp_x = [float(pt_x[i]) for i in exp_pts]
    con_x = [float(pt_x[i]) for i in con_pts]
    if abs(con_x[1] - con_x[0]) > abs(con_x[-1] - con_x[-2]):
        con_x.reverse()
    y0 = float(pt_y[exp_pts[0]])
    return exp_x, con_x, y0


def _draw_depth_legend(
    od: ImageDraw.ImageDraw,
    counts: list[int],
    x_right: int = W - 44,
    y_top: int = 38,
    width_px: int = 396,
    labels_override: dict[int, str] | None = None,
) -> None:
    f_l = _load_font(20, bold=True)
    lx0 = x_right - width_px
    od.rectangle([lx0, y_top, x_right, y_top + 24 + 7 * 28], fill=(5, 7, 12, 210))
    for rev_i in range(7):
        ti = 6 - rev_i
        sp = K_TIER_SPECS[ti]
        col = sp["rgb"]
        assert isinstance(col, tuple)
        yy = y_top + 12 + rev_i * 28
        od.rectangle([lx0 + 16, yy + 4, lx0 + 38, yy + 20], fill=(*col, 250))
        if labels_override and ti in labels_override:
            cnt_lbl = labels_override[ti]
        else:
            cnt_lbl = f"{counts[ti]:,} ranges"
        od.text(
            (lx0 + 50, yy),
            f"{sp['label']:9s}  {cnt_lbl}",
            fill=(235, 240, 248, 246),
            font=f_l,
        )


def _draw_hud(
    od: ImageDraw.ImageDraw,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int] = (255, 209, 102),
    *,
    y_bot: int = H - 38,
) -> None:
    f_t = _load_font(36, bold=True)
    f_s = _load_font(22, bold=False)
    tw = max(od.textlength(title, font=f_t), od.textlength(subtitle, font=f_s))
    y0 = y_bot - 98
    od.rectangle([48, y0, min(W - 48, 84 + int(tw) + 46), y_bot], fill=(5, 7, 12, 214))
    od.rectangle([48, y0, 54, y_bot], fill=(*accent, 255))
    od.text((76, y0 + 13), title, fill=(248, 249, 250, 252), font=f_t)
    od.text((76, y0 + 60), subtitle, fill=(*accent, 242), font=f_s)


def _plate1_single_range(exp_x: list[float], out_path: Path) -> None:
    """Dead-on 1:1 orthographic elevation proof of ONE k=14 golden range + 50x inset."""
    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")

    ppu = 76.0
    x_left_margin = 160.0
    x_ref = 0.0
    z_base_y = 1140.0

    def tx(xw: float) -> float:
        return x_left_margin + (xw - x_ref) * ppu

    def ty(zw: float) -> float:
        return z_base_y - zw * ppu

    # Subtle architectural blueprint grid
    for gx in range(0, 31, 5):
        sx = tx(float(gx))
        od.line([(sx, 120), (sx, z_base_y)], fill=(22, 32, 48, 130), width=1)
    for gz in range(0, 13, 2):
        sy = ty(float(gz))
        od.line([(x_left_margin - 40, sy), (tx(30.4), sy)], fill=(22, 32, 48, 130), width=1)

    # Datum z = 0 line + scale ticks
    f_tk = _load_font(20, bold=False)
    f_lbl = _load_font(22, bold=True)
    f_sm = _load_font(18, bold=True)
    od.line([(48, z_base_y), (W - 48, z_base_y)], fill=(139, 233, 253, 185), width=2)
    for gx in (0, 5, 10, 15, 20, 25, 29.225):
        sx = tx(float(gx))
        od.line([(sx, z_base_y - 8), (sx, z_base_y + 10)], fill=(139, 233, 253, 210), width=2)
        lbl = f"{gx:.3f}" if gx > 28 else f"{int(gx)}"
        od.text((sx, z_base_y + 18), lbl, fill=(148, 163, 184, 240), font=f_tk, anchor="mt")
    od.text(
        (W - 56, z_base_y + 54),
        "z = 0 (Euclidean plane)",
        fill=(139, 233, 253, 215),
        font=f_sm,
        anchor="rt",
    )

    # All 14 exact semicircular arches (true 1:1 circles!)
    g0 = exp_x[1] - exp_x[0]
    p_inf_x = exp_x[0] - g0 * PHI
    kiss_pts: list[tuple[float, float, float, float]] = []  # (cx, r, kx, kz)
    for m in range(len(exp_x) - 1):
        x0, x1 = exp_x[m], exp_x[m + 1]
        cx_m = 0.5 * (x0 + x1)
        rm = 0.5 * (x1 - x0)
        col = (255, 209, 102) if m % 2 == 0 else (247, 134, 18)
        _draw_arch_ortho(
            od,
            x0,
            x1,
            tx,
            ty,
            ppu,
            (*col, 235),
            (*col, 24),
            3 if m >= 7 else 2,
            n_seg=64,
        )
        kx = cx_m - rm * SIN_A
        kz = rm * COS_A
        kiss_pts.append((cx_m, rm, kx, kz))

    # Dashed cyan radius normals & perpendicular square marks ⊥ on m = 9..13
    for m in (9, 10, 11, 12, 13):
        cx_m, _rm, kx, kz = kiss_pts[m]
        p_c = (tx(cx_m), ty(0.0))
        p_k = (tx(kx), ty(kz))
        _draw_dashed_line(od, p_c, p_k, (76, 201, 240, 205), lw=2, dash=8.0, gap=6.0)
        # Unit vector from kiss point toward arch center in SCREEN space
        vx, vy = p_c[0] - p_k[0], p_c[1] - p_k[1]
        vn = math.hypot(vx, vy)
        if vn > 1e-6:
            _draw_right_angle(od, p_k[0], p_k[1], vx / vn, vy / vn, sz=13.0)
        od.ellipse([p_c[0] - 4, p_c[1] - 4, p_c[0] + 4, p_c[1] + 4], fill=(76, 201, 240, 240))
        if m in (11, 12, 13):
            od.text(
                (p_k[0] - 12, p_k[1] - 24),
                f"t{m}",
                fill=(255, 248, 224, 245),
                font=f_lbl,
                anchor="rb",
            )
            od.text(
                (p_c[0], p_c[1] + 46),
                f"r{m}",
                fill=(76, 201, 240, 220),
                font=f_sm,
                anchor="mt",
            )

    # Exact incandescent white-gold tangent roofline P_inf -> t_13 (extended slightly past t_13)
    _, _, k_last_x, k_last_z = kiss_pts[-1]
    t_ext_x = p_inf_x + (k_last_x - p_inf_x) * 1.12
    t_ext_z = k_last_z * 1.12
    od.line(
        [(tx(p_inf_x), ty(0.0)), (tx(t_ext_x), ty(t_ext_z))],
        fill=(255, 248, 224, 96),
        width=12,
    )
    od.line(
        [(tx(p_inf_x), ty(0.0)), (tx(t_ext_x), ty(t_ext_z))],
        fill=(255, 252, 240, 255),
        width=4,
    )

    # Kiss beads t_0..t_13 + base points P_0..P_14
    for m, (_cx_m, _rm, kx, kz) in enumerate(kiss_pts):
        pkx, pky = tx(kx), ty(kz)
        rr = 7 if m >= 9 else 4
        od.ellipse([pkx - rr, pky - rr, pkx + rr, pky + rr], fill=(255, 250, 232, 255))
    for i, xw in enumerate(exp_x):
        px, py = tx(xw), ty(0.0)
        od.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 209, 102, 250))
        if i in (10, 11, 12, 13, 14):
            od.text((px, py - 24), f"P{i}", fill=(255, 209, 102, 245), font=f_sm, anchor="mb",
                    stroke_width=3, stroke_fill=(5, 7, 12, 220))

    # Vanishing apex P_inf marker + exact angle arc α = 13.655°
    px_a, py_a = tx(p_inf_x), ty(0.0)
    od.ellipse([px_a - 11, py_a - 11, px_a + 11, py_a + 11], outline=(255, 77, 255, 250), width=3)
    od.ellipse([px_a - 4, py_a - 4, px_a + 4, py_a + 4], fill=(255, 77, 255, 255))
    od.text(
        (px_a, py_a + 52),
        "P∞ = (0.191, 0)",
        fill=(255, 130, 255, 248),
        font=f_lbl,
        anchor="mt",
    )
    arc_r = 250.0
    od.arc(
        [px_a - arc_r, py_a - arc_r, px_a + arc_r, py_a + arc_r],
        start=-ALPHA_DEG,
        end=0.0,
        fill=(255, 77, 255, 245),
        width=3,
    )
    ang_mid = math.radians(ALPHA_DEG * 0.5)
    arc_tip = (px_a + arc_r * math.cos(ang_mid), py_a - arc_r * math.sin(ang_mid))
    lbl_pt = (tx(3.5), ty(3.15))
    od.line([arc_tip, (lbl_pt[0] - 8, lbl_pt[1] + 10)], fill=(255, 130, 255, 195), width=2)
    od.text(
        lbl_pt,
        "α = 13.655°  (sin α = φ⁻³)",
        fill=(255, 180, 255, 250),
        font=f_lbl,
        anchor="lb",
    )

    # 50x Architectural Detail Inset (top-left): P_inf, P_0..P_5!
    ix0, iy0, ix1, iy1 = 76, 130, 916, 560
    od.rounded_rectangle(
        [ix0, iy0, ix1, iy1],
        radius=12,
        fill=(8, 12, 22, 246),
        outline=(255, 209, 102, 210),
        width=2,
    )
    # Clip inset transform cleanly
    in_ppu = 1480.0
    in_x0 = 0.165
    in_base_y = iy1 - 68.0

    def itx(xw: float) -> float:
        return ix0 + 38.0 + (xw - in_x0) * in_ppu

    def ity(zw: float) -> float:
        return in_base_y - zw * in_ppu

    od.text(
        (ix0 + 24, iy0 + 18),
        "20× Detail Inset — Opening Steps P∞, P₀ – P₅  (same exact α = 13.655°)",
        fill=(255, 209, 102, 248),
        font=f_sm,
    )
    od.line([(ix0 + 20, in_base_y), (ix1 - 20, in_base_y)], fill=(139, 233, 253, 175), width=2)
    for m in range(6):
        x0, x1 = exp_x[m], exp_x[m + 1]
        col = (255, 209, 102) if m % 2 == 0 else (247, 134, 18)
        if itx(x1) > ix1 - 14:
            continue
        _draw_arch_ortho(od, x0, x1, itx, ity, in_ppu, (*col, 240), (*col, 26), 2, n_seg=48)
        cx_m = 0.5 * (x0 + x1)
        rm = 0.5 * (x1 - x0)
        kx, kz = cx_m - rm * SIN_A, rm * COS_A
        _draw_dashed_line(od, (itx(cx_m), ity(0.0)), (itx(kx), ity(kz)), (76, 201, 240, 185), lw=1)
        od.ellipse([itx(kx) - 4, ity(kz) - 4, itx(kx) + 4, ity(kz) + 4], fill=(255, 250, 232, 255))
    # Tangent line inside inset
    end_x_in = min(exp_x[6], in_x0 + (ix1 - ix0 - 60) / in_ppu)
    end_z_in = (end_x_in - p_inf_x) * (SIN_A / COS_A)
    od.line(
        [(itx(p_inf_x), ity(0.0)), (itx(end_x_in), ity(end_z_in))],
        fill=(255, 252, 240, 255),
        width=3,
    )
    od.ellipse(
        [itx(p_inf_x) - 7, ity(0.0) - 7, itx(p_inf_x) + 7, ity(0.0) + 7],
        outline=(255, 77, 255, 250),
        width=2,
    )
    od.text((itx(p_inf_x), ity(0.0) + 16), "P∞", fill=(255, 130, 255, 248), font=f_sm, anchor="mt")
    for idx_p in range(6):
        if itx(exp_x[idx_p]) < ix1 - 24:
            od.ellipse(
                [itx(exp_x[idx_p]) - 4, ity(0.0) - 4, itx(exp_x[idx_p]) + 4, ity(0.0) + 4],
                fill=(255, 209, 102, 250),
            )
            if idx_p in (0, 3, 4, 5):
                od.text(
                    (itx(exp_x[idx_p]), ity(0.0) + 16),
                    f"P{idx_p}",
                    fill=(255, 209, 102, 240),
                    font=f_sm,
                    anchor="mt",
                )

    # Top title banner
    f_ht = _load_font(40, bold=True)
    f_hs = _load_font(22, bold=False)
    od.text(
        (76, 38),
        "Single Range Proof · Dead-On 1:1 Orthographic Elevation (x, z)",
        fill=(248, 249, 250, 252),
        font=f_ht,
    )
    od.text(
        (76, 86),
        "Orbit 3265 · Right k = 14 wing (P₀ → P₁₄, span L₇ = 29, exact scale 1:1) · "
        "rₘ = dₘ/2 = g₀φᵐ/2",
        fill=(148, 163, 184, 240),
        font=f_hs,
    )

    _draw_hud(
        od,
        "One Straight Line Kisses Every Semicircle Simultaneously",
        "Spread s = sin²α = φ⁻⁶ = 9 − 4√5  ·  tan α = 1 / (2·φ^(3/2))  ·  "
        "Verified error across all 5,647,366 ranges: 3.50e-12",
        accent=(255, 209, 102),
    )
    canvas.save(out_path)


def _plate2_single_line(
    exp_x: list[float],
    con_x: list[float],
    ax: np.ndarray,
    ay: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    k_arr: np.ndarray,
    oid_arr: np.ndarray,
    out_path: Path,
) -> None:
    """Dead-on 1:1 orthographic elevation of ALL 16,012 tangent lines on ONE carrier line."""
    m3265 = oid_arr == 3265
    l_ax, l_ay = ax[m3265], ay[m3265]
    l_tx, l_ty, l_tz = tx[m3265], ty[m3265], tz[m3265]
    l_k = k_arr[m3265]
    l_tier = tier_of_k(l_k)
    ones = np.ones(len(l_ax), dtype=np.uint8)

    ppu = 38.0
    z_base_y = 1040.0
    bufs_up = [np.zeros((H, W), dtype=np.float32) for _ in K_TIER_SPECS]
    bufs_dn = [np.zeros((H, W), dtype=np.float32) for _ in K_TIER_SPECS]
    counts = [0] * len(K_TIER_SPECS)

    for ti in range(len(K_TIER_SPECS)):
        mk = l_tier == ti
        counts[ti] = int(mk.sum())
        if not np.any(mk):
            continue
        project_rays_ortho_hdr(
            bufs_up[ti], l_ax[mk], l_ay[mk], l_tx[mk], l_ty[mk], l_tz[mk], ones[mk],
            az_rad=0.0, u_center=0.0, z_base_px=z_base_y, px_per_unit=ppu,
            reflect_d2=False, mirror_z=False, r_clip=36.0,
        )
        project_rays_ortho_hdr(
            bufs_dn[ti], l_ax[mk], l_ay[mk], l_tx[mk], l_ty[mk], l_tz[mk], ones[mk],
            az_rad=0.0, u_center=0.0, z_base_px=z_base_y, px_per_unit=ppu,
            reflect_d2=False, mirror_z=True, weight_scale=0.35, r_clip=36.0,
        )

    rgb_list: list[tuple[int, int, int]] = [sp["rgb"] for sp in K_TIER_SPECS]  # type: ignore[misc]
    boosts = tuple(float(sp["boost"]) for sp in K_TIER_SPECS)  # type: ignore[arg-type]
    norms_up = [
        _norm_hdr(bufs_up[i], pct=99.85, gain=8.5 + i * 0.6, gamma=0.70, sigma=0.70)
        for i in range(7)
    ]
    norms_dn = [
        _norm_hdr(bufs_dn[i], pct=99.9, gain=7.0, gamma=0.76, sigma=0.70) * 0.36
        for i in range(7)
    ]
    img_up = _compose_dominant_specs(norms_up, rgb_list, hue_gamma=2.5, boosts=boosts)
    img_dn = _compose_dominant_specs(norms_dn, rgb_list, hue_gamma=2.4, boosts=boosts)
    comp = np.clip(
        img_up.astype(np.float32) + np.maximum(0.0, img_dn.astype(np.float32) - np.array([5, 7, 12])),  # noqa: E501
        0,
        255,
    ).astype(np.uint8)
    canvas = Image.fromarray(comp, mode="RGB")
    od = ImageDraw.Draw(canvas, "RGBA")

    def tx_fn(xw: float) -> float:
        return W * 0.5 + xw * ppu

    def ty_fn(zw: float) -> float:
        return z_base_y - zw * ppu

    # Ghost twin k=14 semicircular arches softly behind the diamond truss
    for xs_w in (exp_x, con_x):
        for m in range(len(xs_w) - 1):
            _draw_arch_ortho(
                od, xs_w[m], xs_w[m + 1], tx_fn, ty_fn, ppu,
                (255, 209, 102, 74), (255, 209, 102, 10), 2, n_seg=44,
            )

    # Crisp twin k=14 incandescent V-gable overlay
    for i in np.flatnonzero(l_k >= 14):
        p0 = (tx_fn(float(l_ax[i])), ty_fn(0.0))
        p1 = (tx_fn(float(l_tx[i])), ty_fn(float(l_tz[i])))
        od.line([p0, p1], fill=(255, 248, 224, 110), width=10)
        od.line([p0, p1], fill=(255, 252, 238, 255), width=4)

    # Datum line & ticks
    f_tk = _load_font(19, bold=False)
    od.line([(40, z_base_y), (W - 40, z_base_y)], fill=(139, 233, 253, 165), width=2)
    for gx in (-30, -20, -10, 0, 10, 20, 30):
        sx = tx_fn(float(gx))
        od.line([(sx, z_base_y - 7), (sx, z_base_y + 9)], fill=(139, 233, 253, 200), width=2)
        od.text((sx, z_base_y + 15), f"{gx:+d}" if gx else "0", fill=(148, 163, 184, 235),
                font=f_tk, anchor="mt")

    f_ht = _load_font(40, bold=True)
    f_hs = _load_font(22, bold=False)
    od.text(
        (56, 36),
        "One Single Carrier Line · All 16,012 Golden Tangent Lines (Orbit 3265)",
        fill=(248, 249, 250, 252),
        font=f_ht,
    )
    od.text(
        (56, 84),
        "Dead-on 1:1 orthographic elevation along y = √3/(2φ) ≈ 0.535233  ·  "
        "Every single line slopes at exact ±13.655°",
        fill=(148, 163, 184, 240),
        font=f_hs,
    )
    _draw_depth_legend(
        od,
        counts,
        labels_override={5: "0 (none on 3265)", 6: "2 twin k=14 wings"},
    )
    _draw_hud(
        od,
        "Parallel ±13.655° Architectural Diamond Truss",
        "All 16,012 progressive golden ranges on ONE single line lock into just two slopes: "
        "+tan α and −tan α",
        accent=(76, 201, 240),
    )
    canvas.save(out_path)


def _plate3_dual_all_565m(
    ax: np.ndarray,
    ay: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    k_arr: np.ndarray,
    mult: np.ndarray,
    out_path: Path,
) -> None:
    """Stacked dead-on 1:1 South (x,z) and East (y,z) orthographic elevations of ALL 5.65M rays."""
    tier = tier_of_k(k_arr)
    vw, vh = 2464, 540
    ppu = 36.0
    z_base_vp = 468.0
    rgb_list: list[tuple[int, int, int]] = [sp["rgb"] for sp in K_TIER_SPECS]  # type: ignore[misc]
    boosts = tuple(float(sp["boost"]) for sp in K_TIER_SPECS)  # type: ignore[arg-type]

    def _render_vp(az_rad: float) -> Image.Image:
        bufs = [np.zeros((vh, vw), dtype=np.float32) for _ in K_TIER_SPECS]
        for ti in range(7):
            mk = tier == ti
            if not np.any(mk):
                continue
            project_rays_ortho_hdr(
                bufs[ti], ax[mk], ay[mk], tx[mk], ty[mk], tz[mk], mult[mk],
                az_rad=az_rad, u_center=0.0, z_base_px=z_base_vp, px_per_unit=ppu,
                reflect_d2=True, mirror_z=False, r_clip=34.0,
            )
        pct_m = (99.5, 99.6, 99.7, 99.8, 99.9, 99.95, 99.95)
        norms = [
            _norm_hdr(bufs[i], pct=pct_m[i], gain=8.0 + i * 0.7, gamma=0.72 if i < 2 else 0.68)
            for i in range(7)
        ]
        rgb = _compose_dominant_specs(norms, rgb_list, hue_gamma=2.5, boosts=boosts)
        im = Image.fromarray(rgb, mode="RGB")
        pod = ImageDraw.Draw(im, "RGBA")
        # Crisp k=13 & k=14 crown overlay
        ca, sa = math.cos(az_rad), math.sin(az_rad)
        seen: set[tuple[int, int, int, int]] = set()
        for mask_k, col, lw in ((k_arr == 13, (255, 209, 102), 2), (k_arr >= 14, (255, 248, 224), 4)):  # noqa: E501
            for i in np.flatnonzero(mask_k):
                for fx, fy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
                    u0 = (fx * float(ax[i])) * ca + (fy * float(ay[i])) * sa
                    u1 = (fx * float(tx[i])) * ca + (fy * float(ty[i])) * sa
                    key = (round(u0 * 20), round(u1 * 20), round(float(tz[i]) * 20), lw)
                    if key in seen:
                        continue
                    seen.add(key)
                    p0 = (vw * 0.5 + u0 * ppu, z_base_vp)
                    p1 = (vw * 0.5 + u1 * ppu, z_base_vp - float(tz[i]) * ppu)
                    pod.line([p0, p1], fill=(*col, 92), width=lw + 4)
                    pod.line([p0, p1], fill=(*col, 248), width=lw)
        # Datum line & ticks
        f_tk = _load_font(17, bold=False)
        pod.line([(0, z_base_vp), (vw, z_base_vp)], fill=(139, 233, 253, 145), width=2)
        for gu in (-30, -20, -10, 0, 10, 20, 30):
            sx = vw * 0.5 + gu * ppu
            pod.line([(sx, z_base_vp - 6), (sx, z_base_vp + 8)], fill=(139, 233, 253, 190), width=1)
            pod.text((sx, z_base_vp + 13), f"{gu:+d}" if gu else "0",
                     fill=(148, 163, 184, 225), font=f_tk, anchor="mt")
        return im

    vp_south = _render_vp(0.0)
    vp_east = _render_vp(math.pi * 0.5)

    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    dr = ImageDraw.Draw(canvas)
    f_ht = _load_font(38, bold=True)
    f_hs = _load_font(20, bold=False)
    f_vp = _load_font(24, bold=True)
    f_lg = _load_font(19, bold=True)

    dr.text(
        (48, 28),
        "All 5,647,366 Golden Tangent Rooflines · Dead-On 1:1 Orthographic Elevations",
        fill=(248, 249, 250),
        font=f_ht,
    )
    dr.text(
        (48, 76),
        "True orthographic projection (zero perspective foreshortening, scale 1:1, "
        "all rays α = 13.655° in 3D)",
        fill=(148, 163, 184),
        font=f_hs,
    )

    # Compact horizontal depth-k legend cleanly right-aligned on the open bottom strip
    lx = W - 1030
    for ti, sp in enumerate(K_TIER_SPECS):
        col = sp["rgb"]
        assert isinstance(col, tuple)
        dr.rectangle([lx, 1360, lx + 20, 1378], fill=col)
        dr.text((lx + 26, 1358), str(sp["label"]), fill=(226, 232, 240), font=f_lg)
        lx += 142

    # Top panel: South Elevation (x, z)
    dr.text((48, 134), "SOUTH ELEVATION  (x, z)  ·  azimuth = 0°", fill=(255, 209, 102), font=f_vp)
    canvas.paste(vp_south, (48, 168))
    dr.rectangle([48, 168, 48 + vw - 1, 168 + vh - 1], outline=(42, 57, 79), width=2)

    # Bottom panel: East Elevation (y, z)
    dr.text(
        (48, 756),
        "EAST ELEVATION  (y, z)  ·  azimuth = 90°  (twin k = 14 wings stand edge-on at y = ±0.535)",
        fill=(76, 201, 240),
        font=f_vp,
    )
    canvas.paste(vp_east, (48, 790))
    dr.rectangle([48, 790, 48 + vw - 1, 790 + vh - 1], outline=(42, 57, 79), width=2)

    dr.text(
        (48, 1358),
        "True 3D elevation is identically α = 13.655°; shallower 2D slopes are foreshortening.",
        fill=(148, 163, 184),
        font=f_hs,
    )
    canvas.save(out_path)


def main() -> None:
    """Generate all three 2560x1440 dead-on orthographic elevation plates."""
    t0 = time.perf_counter()
    out_dir = _REPO / "docsrc" / "_static" / "l3_wonders"
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_x, con_x, _y0 = _load_orbit_3265_wings()
    summary = json.loads(
        (_REPO / "runs" / "runpod_l3_waves" / "all_tangent_apexes_summary.json").read_text(
            encoding="utf-8"
        )
    )
    with np.load(_REPO / "runs" / "runpod_l3_waves" / "all_tangent_rays.npz") as dat:
        ax = dat["ax"]
        ay = dat["ay"]
        tx = dat["tx"]
        ty = dat["ty"]
        tz = dat["tz"]
        k_arr = dat["k"]
        mult = dat["mult"]
        oid_arr = dat["orbit_id"]

    p1 = out_dir / "l3_elevation_single_range_proof.png"
    p2 = out_dir / "l3_elevation_single_line_16012.png"
    p3 = out_dir / "l3_elevation_all_565m_orthographic.png"

    _plate1_single_range(exp_x, p1)
    print(f"Saved Plate 1 ({time.perf_counter()-t0:.1f}s) -> {p1}")
    _plate2_single_line(exp_x, con_x, ax, ay, tx, ty, tz, k_arr, oid_arr, p2)
    print(f"Saved Plate 2 ({time.perf_counter()-t0:.1f}s) -> {p2}")
    _plate3_dual_all_565m(ax, ay, tx, ty, tz, k_arr, mult, p3)
    print(f"Saved Plate 3 ({time.perf_counter()-t0:.1f}s) -> {p3}")
    _ = summary


if __name__ == "__main__":
    main()
