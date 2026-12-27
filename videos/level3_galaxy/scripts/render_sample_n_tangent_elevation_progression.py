"""Sample N (36s 1440p): Single Range -> Single Line (16,012) -> All 5.65M -> Ortho Turntable."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "src"
_DEMOS = _REPO / "demos"
for _p in (_SRC, _DEMOS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from geometor.levels.field_render import _compose_dominant_specs, _load_font  # noqa: E402
from render_all_tangent_rooflines_plates import (  # noqa: E402
    K_TIER_SPECS,
    _norm_hdr,
    tier_of_k,
)
from render_tangent_elevations import (  # noqa: E402
    ALPHA_DEG,
    COS_A,
    PHI,
    SIN_A,
    _draw_arch_ortho,
    _draw_dashed_line,
    _draw_hud,
    _draw_right_angle,
    _load_orbit_3265_wings,
    project_rays_ortho_hdr,
)

W, H = 2560, 1440
W_TT, H_TT = 1280, 720
FPS = 30
DURATION_S = 36.0
N_FRAMES = int(FPS * DURATION_S)

# Stage boundaries (seconds)
T_S1_END = 11.0  # Single k=14 range proof (dead-on x,z)
T_S2_END = 20.0  # Pull back -> twin k=14 -> all 16,012 lines on orbit 3265
T_S3_END = 28.5  # Add the rest -> all 5,647,366 rays dead-on South Elevation (x,z)
# 28.5..36.0: Live orthographic turntable 0 deg (South) -> 90 deg (East)!

_STATE: dict[str, object] = {}


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _smoothstep(t: float) -> float:
    x = _clamp01(t)
    return x * x * (3.0 - 2.0 * x)


def _log_lerp(a: float, b: float, u: float) -> float:
    return a * ((b / a) ** u)


def _prepare_data() -> dict[str, object]:
    exp_x, con_x, _y0 = _load_orbit_3265_wings()
    with np.load(_REPO / "runs" / "runpod_l3_waves" / "all_tangent_rays.npz") as dat:
        ax = dat["ax"]
        ay = dat["ay"]
        tx = dat["tx"]
        ty = dat["ty"]
        tz = dat["tz"]
        k_arr = dat["k"]
        mult = dat["mult"]
        oid_arr = dat["orbit_id"]
    tier = tier_of_k(k_arr)

    ppu_wide = 38.0
    z_base_wide = 1040.0

    # Pre-render exact 7 depth-k HDR layers for Stage 2 (orbit 3265 ONLY: 16,012 rays!)
    m3265 = oid_arr == 3265
    l_ones = np.ones(int(m3265.sum()), dtype=np.uint8)
    s2_norms: list[np.ndarray] = []
    s2_dn: list[np.ndarray] = []
    for ti in range(7):
        mk = m3265 & (tier == ti)
        bu = np.zeros((H, W), dtype=np.float32)
        bd = np.zeros((H, W), dtype=np.float32)
        if np.any(mk):
            sub_ones = l_ones[: int(mk.sum())]
            project_rays_ortho_hdr(
                bu, ax[mk], ay[mk], tx[mk], ty[mk], tz[mk], sub_ones,
                az_rad=0.0, u_center=0.0, z_base_px=z_base_wide, px_per_unit=ppu_wide,
                reflect_d2=False, mirror_z=False, r_clip=36.0,
            )
            project_rays_ortho_hdr(
                bd, ax[mk], ay[mk], tx[mk], ty[mk], tz[mk], sub_ones,
                az_rad=0.0, u_center=0.0, z_base_px=z_base_wide, px_per_unit=ppu_wide,
                reflect_d2=False, mirror_z=True, weight_scale=0.35, r_clip=36.0,
            )
        s2_norms.append(_norm_hdr(bu, pct=99.85, gain=8.5 + ti * 0.6, gamma=0.70, sigma=0.70))
        s2_dn.append(_norm_hdr(bd, pct=99.9, gain=7.0, gamma=0.76, sigma=0.70) * 0.36)

    # Pre-render exact 7 depth-k HDR layers for Stage 3 (ALL 5,647,366 rays, South Elev!)
    s3_norms: list[np.ndarray] = []
    pct_m = (99.5, 99.6, 99.7, 99.8, 99.9, 99.95, 99.95)
    for ti in range(7):
        mk = tier == ti
        bu = np.zeros((H, W), dtype=np.float32)
        if np.any(mk):
            project_rays_ortho_hdr(
                bu, ax[mk], ay[mk], tx[mk], ty[mk], tz[mk], mult[mk],
                az_rad=0.0, u_center=0.0, z_base_px=z_base_wide, px_per_unit=ppu_wide,
                reflect_d2=True, mirror_z=False, r_clip=34.0,
            )
        s3_norms.append(
            _norm_hdr(bu, pct=pct_m[ti], gain=8.0 + ti * 0.7, gamma=0.72 if ti < 2 else 0.68)
        )

    # Fast turntable sample for Stage 4 (100% k>=5 + 6% k=3-4 weighted x16)
    rng = np.random.default_rng(13)
    low_idx = np.flatnonzero(k_arr <= 4)
    keep_low = rng.choice(low_idx, size=min(len(low_idx), int(len(low_idx) * 0.06)), replace=False)
    sel = np.concatenate([keep_low, np.flatnonzero(k_arr >= 5)])
    tt_wt = np.where(tier[sel] == 0, 16.0, 1.0).astype(np.float32)
    tt_tiers: list[tuple[np.ndarray, ...]] = []
    s_t = tier[sel]
    for ti in range(7):
        mt = s_t == ti
        tt_tiers.append(
            (
                ax[sel][mt],
                ay[sel][mt],
                tx[sel][mt],
                ty[sel][mt],
                tz[sel][mt],
                mult[sel][mt],
                tt_wt[mt],
            )
        )

    # Deduplicated crisp crown vectors for turntable (k=13 & k=14)
    crown_13: list[tuple[float, float, float, float, float]] = []
    crown_14: list[tuple[float, float, float, float, float]] = []
    seen_c: set[tuple[int, int, int, int]] = set()
    for i in np.flatnonzero(k_arr >= 13):
        is14 = int(k_arr[i]) >= 14
        for fx, fy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            r_ax, r_ay = fx * float(ax[i]), fy * float(ay[i])
            r_tx, r_ty, r_tz = fx * float(tx[i]), fy * float(ty[i]), float(tz[i])
            key = (round(r_ax * 25), round(r_ay * 25), round(r_tx * 25), round(r_ty * 25))
            if key in seen_c:
                continue
            seen_c.add(key)
            tup = (r_ax, r_ay, r_tx, r_ty, r_tz)
            (crown_14 if is14 else crown_13).append(tup)

    return {
        "exp_x": exp_x,
        "con_x": con_x,
        "s2_norms": s2_norms,
        "s2_dn": s2_dn,
        "s3_norms": s3_norms,
        "tt_tiers": tt_tiers,
        "crown_13": crown_13,
        "crown_14": crown_14,
    }


def _init_worker(data: dict[str, object]) -> None:
    global _STATE
    _STATE = data


def _draw_k_legend(od: ImageDraw.ImageDraw, alpha: float) -> None:
    a = int(255 * _clamp01(alpha))
    if a < 8:
        return
    f_l = _load_font(20, bold=True)
    lx = W - 260
    od.rectangle([lx, 36, W - 40, 36 + 22 + 7 * 28], fill=(5, 7, 12, int(204 * alpha)))
    for rev_i in range(7):
        ti = 6 - rev_i
        sp = K_TIER_SPECS[ti]
        col = sp["rgb"]
        assert isinstance(col, tuple)
        yy = 48 + rev_i * 28
        od.rectangle([lx + 14, yy + 4, lx + 36, yy + 20], fill=(*col, a))
        od.text((lx + 48, yy), str(sp["label"]), fill=(235, 240, 248, a), font=f_l)


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    exp_x: list[float] = _STATE["exp_x"]  # type: ignore[assignment]
    con_x: list[float] = _STATE["con_x"]  # type: ignore[assignment]
    rgb_list: list[tuple[int, int, int]] = [sp["rgb"] for sp in K_TIER_SPECS]  # type: ignore[misc]
    boosts = tuple(float(sp["boost"]) for sp in K_TIER_SPECS)  # type: ignore[arg-type]

    g0 = exp_x[1] - exp_x[0]
    p_inf_x = exp_x[0] - g0 * PHI
    ppu_wide = 38.0
    z_base_wide = 1040.0

    if t_s < 13.5:
        # Stage 1 (0..11s) + Stage 2 pull-back (11..13.5s)
        canvas = Image.new("RGB", (W, H), (5, 7, 12))
        od = ImageDraw.Draw(canvas, "RGBA")
        if t_s < T_S1_END:
            ppu = 76.0
            x_center = 14.74
            z_base_y = 1140.0
            pull_u = 0.0
        else:
            pull_u = _smoothstep((t_s - T_S1_END) / 2.5)
            ppu = _log_lerp(76.0, ppu_wide, pull_u)
            x_center = 14.74 * (1.0 - pull_u)
            z_base_y = 1140.0 + (z_base_wide - 1140.0) * pull_u

        def tx_fn(xw: float) -> float:
            return W * 0.5 + (xw - x_center) * ppu

        def ty_fn(zw: float) -> float:
            return z_base_y - zw * ppu

        # Datum line
        od.line([(40, z_base_y), (W - 40, z_base_y)], fill=(139, 233, 253, 175), width=2)

        # Stroke all 14 right-wing arches point-to-point (0.4..5.4s)!
        arch_prog_all = _clamp01((t_s - 0.4) / 5.0)
        n_arches = len(exp_x) - 1
        kiss_pts: list[tuple[float, float, float, float]] = []
        for m in range(n_arches):
            x0, x1 = exp_x[m], exp_x[m + 1]
            cx_m, rm = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
            col = (255, 209, 102) if m % 2 == 0 else (247, 134, 18)
            mp = _clamp01(arch_prog_all * n_arches - m)
            if mp > 0.005:
                _draw_arch_ortho(
                    od, x0, x1, tx_fn, ty_fn, ppu, (*col, 235),
                    (*col, 24) if mp >= 0.99 else None, 3 if m >= 7 else 2,
                    n_seg=56, progress=mp,
                )
                if 0.02 < mp < 0.98:
                    ang = math.pi * mp
                    qx = tx_fn(cx_m - rm * math.cos(ang))
                    qy = ty_fn(rm * math.sin(ang))
                    od.ellipse([qx - 10, qy - 10, qx + 10, qy + 10], fill=(*col, 100))
                    od.ellipse([qx - 4, qy - 4, qx + 4, qy + 4], fill=(255, 250, 232, 255))
            kiss_pts.append((cx_m, rm, cx_m - rm * SIN_A, rm * COS_A))

        # Mirror left k=14 wing fades in smoothly during pull-back (11.0..13.5s)
        if pull_u > 0.02:
            for m in range(len(con_x) - 1):
                col = (255, 209, 102) if m % 2 == 0 else (247, 134, 18)
                _draw_arch_ortho(
                    od, con_x[m], con_x[m + 1], tx_fn, ty_fn, ppu,
                    (*col, int(225 * pull_u)), (*col, int(22 * pull_u)), 2, n_seg=48,
                )

        # Radius normals & ⊥ squares (5.5..7.2s, fade out softly on pull-back)
        norm_a = _smoothstep((t_s - 5.5) / 0.8) * (1.0 - pull_u)
        if norm_a > 0.02:
            for m in (9, 10, 11, 12, 13):
                cx_m, _rm, kx, kz = kiss_pts[m]
                pc = (tx_fn(cx_m), ty_fn(0.0))
                pk = (tx_fn(kx), ty_fn(kz))
                _draw_dashed_line(od, pc, pk, (76, 201, 240, int(205 * norm_a)), lw=2)
                vx, vy = pc[0] - pk[0], pc[1] - pk[1]
                vn = math.hypot(vx, vy)
                if vn > 1e-6:
                    _draw_right_angle(
                        od, pk[0], pk[1], vx / vn, vy / vn, sz=12.0,
                        col=(76, 201, 240, int(230 * norm_a)),
                    )

        # White-gold tangent ray strokes from P_inf through all 14 kiss beads (7.2..10.2s)!
        ray_p = _smoothstep((t_s - 7.2) / 3.0)
        if ray_p > 0.005:
            _, _, k_last_x, k_last_z = kiss_pts[-1]
            cur_x = p_inf_x + (k_last_x - p_inf_x) * ray_p
            cur_z = k_last_z * ray_p
            od.line(
                [(tx_fn(p_inf_x), ty_fn(0.0)), (tx_fn(cur_x), ty_fn(cur_z))],
                fill=(255, 248, 224, 104), width=11,
            )
            od.line(
                [(tx_fn(p_inf_x), ty_fn(0.0)), (tx_fn(cur_x), ty_fn(cur_z))],
                fill=(255, 252, 240, 255), width=4,
            )
            if 0.02 < ray_p < 0.99:
                qx, qy = tx_fn(cur_x), ty_fn(cur_z)
                od.ellipse([qx - 14, qy - 14, qx + 14, qy + 14], fill=(255, 248, 224, 110))
                od.ellipse([qx - 6, qy - 6, qx + 6, qy + 6], fill=(255, 255, 245, 255))
            # Kiss beads ignite as the ray passes each arch
            for m, (_cx_m, _rm, kx, kz) in enumerate(kiss_pts):
                if kx <= cur_x + 0.01:
                    rr = 7 if m >= 9 else 4
                    od.ellipse(
                        [tx_fn(kx) - rr, ty_fn(kz) - rr, tx_fn(kx) + rr, ty_fn(kz) + rr],
                        fill=(255, 250, 232, 255),
                    )
            # P_inf marker + α = 13.655° arc callout
            px_a, py_a = tx_fn(p_inf_x), ty_fn(0.0)
            od.ellipse([px_a - 10, py_a - 10, px_a + 10, py_a + 10],
                       outline=(255, 77, 255, 245), width=3)
            if norm_a > 0.05:
                f_lbl = _load_font(22, bold=True)
                od.arc([px_a - 240, py_a - 240, px_a + 240, py_a + 240],
                       start=-ALPHA_DEG, end=0.0, fill=(255, 77, 255, int(240 * norm_a)), width=3)
                od.text((tx_fn(4.2), ty_fn(2.45)), "α = 13.655°  (sin α = φ⁻³)",
                        fill=(255, 180, 255, int(248 * norm_a)), font=f_lbl, anchor="lb")

        # Left twin tangent ray strokes in during pull-back!
        if pull_u > 0.08:
            lp = _smoothstep((pull_u - 0.08) / 0.85)
            l_end_x = -(p_inf_x + (kiss_pts[-1][2] - p_inf_x) * lp)
            l_end_z = kiss_pts[-1][3] * lp
            od.line(
                [(tx_fn(-p_inf_x), ty_fn(0.0)), (tx_fn(l_end_x), ty_fn(l_end_z))],
                fill=(255, 248, 224, 100), width=10,
            )
            od.line(
                [(tx_fn(-p_inf_x), ty_fn(0.0)), (tx_fn(l_end_x), ty_fn(l_end_z))],
                fill=(255, 252, 240, 255), width=4,
            )

        if t_s < 5.5:
            _draw_hud(od, "Step 1 · One Single Progressive Golden Range",
                      "True 1:1 semicircular arches (rₘ = g₀φᵐ/2) along orbit 3265",
                      accent=(255, 209, 102))
        elif t_s < T_S1_END:
            _draw_hud(od, "Exact Common Tangent Line · α = 13.655°",
                      "From vanishing apex P∞, one straight ray kisses every arch simultaneously",
                      accent=(255, 248, 224))
        else:
            _draw_hud(od, "Twin Mirror Wings · Pull Back on Orbit 3265",
                      "Both symmetric k = 14 wings meet in a V-gable at y = √3/(2φ)",
                      accent=(76, 201, 240))
        return canvas.tobytes()

    if t_s < T_S3_END:
        s2_norms: list[np.ndarray] = _STATE["s2_norms"]  # type: ignore[assignment]
        s2_dn: list[np.ndarray] = _STATE["s2_dn"]  # type: ignore[assignment]
        s3_norms: list[np.ndarray] = _STATE["s3_norms"]  # type: ignore[assignment]

        if t_s < T_S2_END:
            # Stage 2 (13.5..20.0s): cascade all 16,012 ranges on ONE single line (orbit 3265)!
            u2 = _clamp01((t_s - 13.5) / 5.5)
            wts = [
                _smoothstep((u2 - 0.72) / 0.26),  # k=3-4
                _smoothstep((u2 - 0.56) / 0.24),  # k=5-6
                _smoothstep((u2 - 0.40) / 0.22),  # k=7-8
                _smoothstep((u2 - 0.24) / 0.20),  # k=9-10
                _smoothstep((u2 - 0.08) / 0.18),  # k=11-12
                1.0,
                1.0,
            ]
            hdr_u = _compose_dominant_specs(
                [s2_norms[i] * wts[i] for i in range(7)], rgb_list, hue_gamma=2.5, boosts=boosts
            )
            hdr_d = _compose_dominant_specs(
                [s2_dn[i] * wts[i] for i in range(7)], rgb_list, hue_gamma=2.4, boosts=boosts
            )
            comp = np.clip(
                hdr_u.astype(np.float32)
                + np.maximum(0.0, hdr_d.astype(np.float32) - np.array([5, 7, 12])),
                0,
                255,
            ).astype(np.uint8)
        else:
            # Stage 3 (20.0..28.5s): add ALL 4,448 other orbits (5,647,366 rays, South Elev!)
            u3 = _clamp01((t_s - T_S2_END) / 7.2)
            mix_w = [
                _smoothstep((u3 - 0.70) / 0.28),  # k=3-4
                _smoothstep((u3 - 0.54) / 0.26),  # k=5-6
                _smoothstep((u3 - 0.38) / 0.24),  # k=7-8
                _smoothstep((u3 - 0.22) / 0.22),  # k=9-10
                _smoothstep((u3 - 0.08) / 0.20),  # k=11-12
                _smoothstep((u3 - 0.00) / 0.16),  # k=13 gold
                _smoothstep((u3 - 0.00) / 0.14),  # k=14
            ]
            blended = [
                np.maximum(s2_norms[i], s3_norms[i] * mix_w[i]) for i in range(7)
            ]
            comp = _compose_dominant_specs(blended, rgb_list, hue_gamma=2.5, boosts=boosts)

        canvas = Image.fromarray(comp, mode="RGB")
        od = ImageDraw.Draw(canvas, "RGBA")

        def tx_w(xw: float) -> float:
            return W * 0.5 + xw * ppu_wide

        def ty_w(zw: float) -> float:
            return z_base_wide - zw * ppu_wide

        # Soft ghost arches + blazing twin k=14 white-gold V-gable
        for xs_w in (exp_x, con_x):
            for m in range(len(xs_w) - 1):
                _draw_arch_ortho(
                    od, xs_w[m], xs_w[m + 1], tx_w, ty_w, ppu_wide,
                    (255, 209, 102, 52), None, 1, n_seg=36,
                )
        lx_end = -(p_inf_x + (exp_x[-1] - exp_x[-2]) * 0.5 * (-SIN_A) + (
            0.5 * (exp_x[-1] + exp_x[-2]) - p_inf_x))
        # Exact tips using formula
        cx_l = 0.5 * (exp_x[-1] + exp_x[-2])
        rm_l = 0.5 * (exp_x[-1] - exp_x[-2])
        tip_x = cx_l - rm_l * SIN_A
        tip_z = rm_l * COS_A
        for sgn in (1.0, -1.0):
            od.line(
                [(tx_w(sgn * p_inf_x), ty_w(0.0)), (tx_w(sgn * tip_x), ty_w(tip_z))],
                fill=(255, 248, 224, 104), width=10,
            )
            od.line(
                [(tx_w(sgn * p_inf_x), ty_w(0.0)), (tx_w(sgn * tip_x), ty_w(tip_z))],
                fill=(255, 252, 238, 255), width=4,
            )
        _ = lx_end
        od.line([(40, z_base_wide), (W - 40, z_base_wide)], fill=(139, 233, 253, 155), width=2)
        _draw_k_legend(od, 1.0)
        if t_s < T_S2_END:
            _draw_hud(od, "Step 2 · All 16,012 Tangent Lines on ONE Line (Orbit 3265)",
                      "Pure parallel ±13.655° architectural diamond truss along y = √3/(2φ)",
                      accent=(255, 77, 255))
        else:
            _draw_hud(od, "Step 3 · Add All 4,448 Other Orbits (5,647,366 Ranges)",
                      "Dead-on 1:1 South Elevation (x, z) · colored by ladder depth k",
                      accent=(255, 209, 102))
        return canvas.tobytes()

    # Stage 4 (28.5..36.0s): Live dead-on orthographic turntable 0 deg (South) -> 90 deg (East)!
    u4 = _smoothstep((t_s - T_S3_END) / (DURATION_S - T_S3_END - 0.8))
    az_rad = u4 * (math.pi * 0.5)
    az_deg = math.degrees(az_rad)
    tt_tiers: list[tuple[np.ndarray, ...]] = _STATE["tt_tiers"]  # type: ignore[assignment]
    ppu_tt = ppu_wide * (H_TT / H)
    z_base_tt = z_base_wide * (H_TT / H)

    norms_tt: list[np.ndarray] = []
    for ti, (rax, ray_y, rtx, rty, rtz, rmult, rwt) in enumerate(tt_tiers):
        buf = np.zeros((H_TT, W_TT), dtype=np.float32)
        if len(rax) > 0:
            project_rays_ortho_hdr(
                buf, rax, ray_y, rtx, rty, rtz, rmult * rwt,
                az_rad=az_rad, u_center=0.0, z_base_px=z_base_tt, px_per_unit=ppu_tt,
                reflect_d2=True, mirror_z=False, r_clip=34.0, chunk=300_000,
            )
        pct = 99.65 if ti < 2 else (99.82 if ti < 4 else 99.92)
        norms_tt.append(_norm_hdr(buf, pct=pct, gain=7.8 + ti * 0.7, gamma=0.70, sigma=0.68))

    comp_tt = _compose_dominant_specs(norms_tt, rgb_list, hue_gamma=2.5, boosts=boosts)
    canvas = Image.fromarray(comp_tt, mode="RGB").resize((W, H), Image.Resampling.BILINEAR)
    od = ImageDraw.Draw(canvas, "RGBA")
    ca, sa = math.cos(az_rad), math.sin(az_rad)
    for segs, col, lw in (
        (_STATE["crown_13"], (255, 209, 102), 2),  # type: ignore[arg-type]
        (_STATE["crown_14"], (255, 248, 224), 4),  # type: ignore[arg-type]
    ):
        for r_ax, r_ay, r_tx, r_ty, r_tz in segs:
            u0 = r_ax * ca + r_ay * sa
            u1 = r_tx * ca + r_ty * sa
            p0 = (W * 0.5 + u0 * ppu_wide, z_base_wide)
            p1 = (W * 0.5 + u1 * ppu_wide, z_base_wide - r_tz * ppu_wide)
            od.line([p0, p1], fill=(*col, 96), width=lw + 5)
            od.line([p0, p1], fill=(*col, 250), width=lw)

    od.line([(40, z_base_wide), (W - 40, z_base_wide)], fill=(139, 233, 253, 155), width=2)
    end_fade = 1.0 - _smoothstep((t_s - (DURATION_S - 1.0)) / 1.0)
    _draw_k_legend(od, end_fade)
    _draw_hud(
        od,
        f"Dead-On Orthographic Turntable  ·  az = {az_deg:4.1f}°",
        "South Elevation (x, z)  →  East Elevation (y, z)  ·  "
        "twin k = 14 wings pivot to twin spires",
        accent=(76, 201, 240),
    )
    if end_fade < 0.999:
        arr = np.asarray(canvas, dtype=np.float32)
        bg = np.array([5.0, 7.0, 12.0], dtype=np.float32)
        canvas = Image.fromarray(np.clip(bg + (arr - bg) * end_fade, 0, 255).astype(np.uint8))
    return canvas.tobytes()


def _synth_audio(wav_path: Path) -> None:
    sr = 48000
    n = int(sr * DURATION_S)
    t = np.linspace(0.0, DURATION_S, n, endpoint=False, dtype=np.float64)
    lfo = 0.78 + 0.22 * np.sin(2.0 * math.pi * 0.08 * t)
    left = (
        0.22 * np.sin(2.0 * math.pi * 55.0 * t)
        + 0.14 * np.sin(2.0 * math.pi * 82.5 * t)
        + 0.08 * np.sin(2.0 * math.pi * (110.0 * PHI) * t)
    ) * lfo
    right = (
        0.22 * np.sin(2.0 * math.pi * 55.08 * t)
        + 0.14 * np.sin(2.0 * math.pi * 82.61 * t)
        + 0.08 * np.sin(2.0 * math.pi * (110.0 * PHI * 1.0012) * t)
    ) * lfo
    for tc, freq, amp in (
        (0.5, 293.66, 0.09), (5.5, 369.99, 0.09), (7.2, 440.00, 0.11),
        (11.0, 523.25, 0.10), (13.6, 587.33, 0.11), (20.2, 659.25, 0.11),
        (28.6, 739.99, 0.11), (34.2, 880.00, 0.10),
    ):
        i0 = int(tc * sr)
        dt = t[i0:] - tc
        env = (1.0 - np.exp(-dt * 45.0)) * np.exp(-dt / 2.2)
        tone = amp * env * (
            np.sin(2.0 * math.pi * freq * dt) + 0.3 * np.sin(4.0 * math.pi * freq * dt)
        )
        left[i0:] += tone * 0.85
        right[i0:] += tone * 0.85
    fi, fo = int(1.2 * sr), int(1.8 * sr)
    env_m = np.ones(n)
    env_m[:fi] = np.sin(np.linspace(0.0, math.pi * 0.5, fi)) ** 2
    env_m[-fo:] = np.cos(np.linspace(0.0, math.pi * 0.5, fo)) ** 2
    left *= env_m
    right *= env_m
    pk = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    g = (10.0 ** (-3.0 / 20.0)) / pk
    pcm = np.clip(
        np.stack([left * g, right * g], axis=-1) * 32767.0, -32768, 32767
    ).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    """Render Sample N (36s QHD Orthographic Elevation Progression) + contact sheet."""
    t0 = time.perf_counter()
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_n_tangent_elevation_progression_1440p.mp4"
    wav_path = out_dir / "sample_n_elevation_audio.wav"
    sheet_path = out_dir / "sample_n_tangent_elevation_contact.png"

    data = _prepare_data()
    print(f"Prepared elevation progression data in {time.perf_counter()-t0:.1f}s")
    _synth_audio(wav_path)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    c_idxs = {180, 290, 480, 750, 910, 1040}
    c_frames: list[tuple[float, Image.Image]] = []
    n_workers = min(8, len(os.sched_getaffinity(0)))
    with Pool(processes=n_workers, initializer=_init_worker, initargs=(data,)) as pool:
        for fidx, raw in enumerate(pool.imap(_render_frame, range(N_FRAMES), chunksize=4)):
            proc.stdin.write(raw)
            if fidx in c_idxs:
                c_frames.append((fidx / FPS, Image.frombytes("RGB", (W, H), raw)))
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg failed: {err[-600:]}")

    tw, th, pad = 640, 360, 12
    sheet = Image.new("RGB", (3 * tw + 4 * pad, 2 * th + 3 * pad), (5, 7, 12))
    sd = ImageDraw.Draw(sheet)
    fn = _load_font(16, bold=True)
    for i, (ts, im) in enumerate(c_frames[:6]):
        r, c = divmod(i, 3)
        px, py = pad + c * (tw + pad), pad + r * (th + pad)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py))
        sd.rectangle([px + 10, py + 8, px + 118, py + 34], fill=(5, 7, 12))
        sd.text((px + 18, py + 12), f"t = {ts:4.1f}s", fill=(255, 209, 102), font=fn)
    sheet.save(sheet_path)
    print(f"Sample N done ({N_FRAMES}f) in {time.perf_counter()-t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
