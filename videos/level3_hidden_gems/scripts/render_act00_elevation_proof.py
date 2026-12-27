"""Act 00 (QHD 1440p): Narrated Dead-On 1:1 Orthographic Elevation Progression."""

from __future__ import annotations

import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_GALAXY_SCRIPTS = _HERE.parents[1] / "level3_galaxy" / "scripts"
_DEMOS = _HERE.parents[2] / "demos"
for _p in (_HERE, _GALAXY_SCRIPTS, _DEMOS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hg_common import (  # noqa: E402
    FPS,
    SEGMENTS_DIR,
    WAVE_DIR,
    H,
    W,
    clamp01,
    close_ffmpeg_writer,
    contact_indices,
    cue_window,
    draw_hud,
    load_act_timing,
    log_lerp,
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
    worker_count,
)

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
    _draw_right_angle,
    _load_orbit_3265_wings,
    project_rays_ortho_hdr,
)

W_TT, H_TT = 1280, 720
_STATE: dict[str, object] = {}


def _prepare_data(act: dict[str, object]) -> dict[str, object]:
    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    c_sr = cue_window(act, "SINGLE_RANGE", 1.2, dur * 0.22)
    c_tp = cue_window(act, "TANGENT_PROOF", c_sr[1], dur * 0.48)
    c_sl = cue_window(act, "SINGLE_LINE_16012", c_tp[1], dur * 0.72)
    c_all = cue_window(act, "ALL_565M_ELEVATION", c_sl[1], dur)

    exp_x, con_x, _y0 = _load_orbit_3265_wings()
    with np.load(WAVE_DIR / "all_tangent_rays.npz") as dat:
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

    # Stage 3: Pre-render exact 7 depth-k HDR layers for orbit 3265 (16,012 rays!)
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

    # Stage 4a: Pre-render exact 7 depth-k HDR layers for ALL 5,647,366 rays (South Elev!)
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

    # Stage 4b: Fast turntable sample (100% k>=5 + 6% k=3-4 weighted x16)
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
                ax[sel][mt], ay[sel][mt], tx[sel][mt], ty[sel][mt],
                tz[sel][mt], mult[sel][mt], tt_wt[mt],
            )
        )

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
            (crown_14 if is14 else crown_13).append((r_ax, r_ay, r_tx, r_ty, r_tz))

    return {
        "dur": dur,
        "t_tan": c_tp[0],
        "t_line": c_sl[0],
        "t_all": c_all[0],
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
    a = int(255 * clamp01(alpha))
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


def _draw_20x_inset(
    od: ImageDraw.ImageDraw,
    exp_x: list[float],
    p_inf_x: float,
    alpha: float,
) -> None:
    """Draw the crisp 20x architectural detail inset for P_inf, P_0..P_5."""
    a = int(255 * clamp01(alpha))
    if a < 8:
        return
    ix0, iy0, ix1, iy1 = 76, 112, 876, 512
    od.rounded_rectangle(
        [ix0, iy0, ix1, iy1],
        radius=12,
        fill=(8, 12, 22, int(244 * alpha)),
        outline=(255, 209, 102, int(215 * alpha)),
        width=2,
    )
    in_ppu = 1420.0
    in_x0 = 0.165
    in_base_y = iy1 - 62.0

    def itx(xw: float) -> float:
        return ix0 + 36.0 + (xw - in_x0) * in_ppu

    def ity(zw: float) -> float:
        return in_base_y - zw * in_ppu

    f_sm = _load_font(18, bold=True)
    od.text(
        (ix0 + 22, iy0 + 16),
        "20× Detail Inset — Opening Steps P∞, P₀ – P₅  (same exact α = 13.655°)",
        fill=(255, 209, 102, a),
        font=f_sm,
    )
    od.line([(ix0 + 18, in_base_y), (ix1 - 18, in_base_y)],
            fill=(139, 233, 253, int(175 * alpha)), width=2)
    for m in range(6):
        x0, x1 = exp_x[m], exp_x[m + 1]
        if itx(x1) > ix1 - 14:
            continue
        col = (255, 209, 102) if m % 2 == 0 else (247, 134, 18)
        _draw_arch_ortho(
            od, x0, x1, itx, ity, in_ppu,
            (*col, int(240 * alpha)), (*col, int(26 * alpha)), 2, n_seg=48,
        )
        cx_m = 0.5 * (x0 + x1)
        rm = 0.5 * (x1 - x0)
        kx, kz = cx_m - rm * SIN_A, rm * COS_A
        _draw_dashed_line(
            od, (itx(cx_m), ity(0.0)), (itx(kx), ity(kz)),
            (76, 201, 240, int(185 * alpha)), lw=1,
        )
        od.ellipse([itx(kx) - 4, ity(kz) - 4, itx(kx) + 4, ity(kz) + 4],
                   fill=(255, 250, 232, a))
    end_x_in = min(exp_x[6], in_x0 + (ix1 - ix0 - 58) / in_ppu)
    end_z_in = (end_x_in - p_inf_x) * (SIN_A / COS_A)
    od.line([(itx(p_inf_x), ity(0.0)), (itx(end_x_in), ity(end_z_in))],
            fill=(255, 252, 240, a), width=3)
    od.ellipse([itx(p_inf_x) - 7, ity(0.0) - 7, itx(p_inf_x) + 7, ity(0.0) + 7],
               outline=(255, 77, 255, a), width=2)
    od.text((itx(p_inf_x), ity(0.0) + 14), "P∞", fill=(255, 130, 255, a), font=f_sm, anchor="mt")
    for idx_p in (0, 3, 4, 5):
        if itx(exp_x[idx_p]) < ix1 - 24:
            od.ellipse([itx(exp_x[idx_p]) - 4, ity(0.0) - 4,
                        itx(exp_x[idx_p]) + 4, ity(0.0) + 4], fill=(255, 209, 102, a))
            od.text((itx(exp_x[idx_p]), ity(0.0) + 14), f"P{idx_p}",
                    fill=(255, 209, 102, a), font=f_sm, anchor="mt")


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    dur = float(_STATE["dur"])  # type: ignore[arg-type]
    t_tan = float(_STATE["t_tan"])  # type: ignore[arg-type]
    t_line = float(_STATE["t_line"])  # type: ignore[arg-type]
    t_all = float(_STATE["t_all"])  # type: ignore[arg-type]
    t_turn = t_all + 0.46 * max(dur - t_all - 3.5, 6.0)

    exp_x: list[float] = _STATE["exp_x"]  # type: ignore[assignment]
    con_x: list[float] = _STATE["con_x"]  # type: ignore[assignment]
    rgb_list: list[tuple[int, int, int]] = [sp["rgb"] for sp in K_TIER_SPECS]  # type: ignore[misc]
    boosts = tuple(float(sp["boost"]) for sp in K_TIER_SPECS)  # type: ignore[arg-type]

    g0 = exp_x[1] - exp_x[0]
    p_inf_x = exp_x[0] - g0 * PHI
    ppu_wide = 38.0
    z_base_wide = 1040.0
    t_pull_end = t_line + 2.5

    if t_s < t_pull_end:
        canvas = Image.new("RGB", (W, H), (5, 7, 12))
        od = ImageDraw.Draw(canvas, "RGBA")
        if t_s < t_line:
            ppu = 76.0
            x_center = 14.74
            z_base_y = 1140.0
            pull_u = 0.0
        else:
            pull_u = smoothstep((t_s - t_line) / 2.5)
            ppu = log_lerp(76.0, ppu_wide, pull_u)
            x_center = 14.74 * (1.0 - pull_u)
            z_base_y = 1140.0 + (z_base_wide - 1140.0) * pull_u

        def tx_fn(xw: float) -> float:
            return W * 0.5 + (xw - x_center) * ppu

        def ty_fn(zw: float) -> float:
            return z_base_y - zw * ppu

        od.line([(40, z_base_y), (W - 40, z_base_y)], fill=(139, 233, 253, 175), width=2)

        # Stroke all 14 right-wing arches point-to-point during SINGLE_RANGE
        arch_prog_all = clamp01((t_s - 0.8) / max(t_tan - 0.9, 2.5))
        n_arches = len(exp_x) - 1
        kiss_pts: list[tuple[float, float, float, float]] = []
        for m in range(n_arches):
            x0, x1 = exp_x[m], exp_x[m + 1]
            cx_m, rm = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
            col = (255, 209, 102) if m % 2 == 0 else (247, 134, 18)
            mp = clamp01(arch_prog_all * n_arches - m)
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

        # Mirror left wing fades in during pull-back
        if pull_u > 0.02:
            for m in range(len(con_x) - 1):
                col = (255, 209, 102) if m % 2 == 0 else (247, 134, 18)
                _draw_arch_ortho(
                    od, con_x[m], con_x[m + 1], tx_fn, ty_fn, ppu,
                    (*col, int(225 * pull_u)), (*col, int(22 * pull_u)), 2, n_seg=48,
                )

        # Radius normals & ⊥ squares appear at start of TANGENT_PROOF
        norm_a = smoothstep((t_s - t_tan) / 1.1) * (1.0 - pull_u)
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

        # White-gold tangent ray strokes from P_inf through all 14 kiss beads
        ray_p = smoothstep((t_s - (t_tan + 1.0)) / max(0.36 * (t_line - t_tan), 2.5))
        if ray_p > 0.005:
            _, _, k_last_x, k_last_z = kiss_pts[-1]
            cur_x = p_inf_x + (k_last_x - p_inf_x) * ray_p
            cur_z = k_last_z * ray_p
            od.line([(tx_fn(p_inf_x), ty_fn(0.0)), (tx_fn(cur_x), ty_fn(cur_z))],
                    fill=(255, 248, 224, 104), width=11)
            od.line([(tx_fn(p_inf_x), ty_fn(0.0)), (tx_fn(cur_x), ty_fn(cur_z))],
                    fill=(255, 252, 240, 255), width=4)
            if 0.02 < ray_p < 0.99:
                qx, qy = tx_fn(cur_x), ty_fn(cur_z)
                od.ellipse([qx - 14, qy - 14, qx + 14, qy + 14], fill=(255, 248, 224, 110))
                od.ellipse([qx - 6, qy - 6, qx + 6, qy + 6], fill=(255, 255, 245, 255))
            for m, (_cx_m, _rm, kx, kz) in enumerate(kiss_pts):
                if kx <= cur_x + 0.01:
                    rr = 7 if m >= 9 else 4
                    od.ellipse(
                        [tx_fn(kx) - rr, ty_fn(kz) - rr, tx_fn(kx) + rr, ty_fn(kz) + rr],
                        fill=(255, 250, 232, 255),
                    )
            px_a, py_a = tx_fn(p_inf_x), ty_fn(0.0)
            od.ellipse([px_a - 10, py_a - 10, px_a + 10, py_a + 10],
                       outline=(255, 77, 255, 245), width=3)
            if norm_a > 0.05:
                f_lbl = _load_font(22, bold=True)
                od.arc([px_a - 240, py_a - 240, px_a + 240, py_a + 240],
                       start=-ALPHA_DEG, end=0.0,
                       fill=(255, 77, 255, int(240 * norm_a)), width=3)
                od.line([(px_a + 230, py_a - 28), (tx_fn(3.5) - 8, ty_fn(3.05))],
                        fill=(255, 130, 255, int(190 * norm_a)), width=2)
                od.text((tx_fn(3.5), ty_fn(3.15)), "α = 13.655°  (sin α = φ⁻³)",
                        fill=(255, 180, 255, int(248 * norm_a)), font=f_lbl, anchor="lb")

        # 20x detail inset fades in cleanly on second half of TANGENT_PROOF, out on pull-back
        in_start = t_tan + 0.45 * (t_line - t_tan)
        in_a = smoothstep((t_s - in_start) / 0.9) * (1.0 - smoothstep((t_s - (t_line - 0.3)) / 0.7))
        if in_a > 0.02:
            _draw_20x_inset(od, exp_x, p_inf_x, in_a)

        # Left twin tangent ray strokes in during pull-back
        if pull_u > 0.08:
            lp = smoothstep((pull_u - 0.08) / 0.85)
            l_end_x = -(p_inf_x + (kiss_pts[-1][2] - p_inf_x) * lp)
            l_end_z = kiss_pts[-1][3] * lp
            od.line([(tx_fn(-p_inf_x), ty_fn(0.0)), (tx_fn(l_end_x), ty_fn(l_end_z))],
                    fill=(255, 248, 224, 100), width=10)
            od.line([(tx_fn(-p_inf_x), ty_fn(0.0)), (tx_fn(l_end_x), ty_fn(l_end_z))],
                    fill=(255, 252, 240, 255), width=4)

        fade_in = smoothstep(t_s / 0.8)
        if t_s < t_tan:
            draw_hud(od, "GEOMETOR Level 3: Hidden Gems · Single Range Elevation",
                     "True 1:1 semicircular arches (rₘ = g₀φᵐ/2) along orbit 3265",
                     accent=(255, 209, 102), alpha=fade_in)
        elif t_s < t_line:
            draw_hud(od, "Exact Common Tangent Line · α = 13.655°",
                     "From vanishing apex P∞, one straight ray kisses every arch simultaneously",
                     accent=(255, 248, 224))
        else:
            draw_hud(od, "Twin Mirror Wings · Pull Back on Orbit 3265",
                     "Both symmetric k = 14 wings meet in a V-gable at y = √3/(2φ)",
                     accent=(76, 201, 240))
        return canvas.tobytes()

    if t_s < t_turn:
        s2_norms: list[np.ndarray] = _STATE["s2_norms"]  # type: ignore[assignment]
        s2_dn: list[np.ndarray] = _STATE["s2_dn"]  # type: ignore[assignment]
        s3_norms: list[np.ndarray] = _STATE["s3_norms"]  # type: ignore[assignment]

        if t_s < t_all:
            u2 = clamp01((t_s - t_pull_end) / max(t_all - t_pull_end - 0.8, 2.5))
            wts = [
                smoothstep((u2 - 0.72) / 0.26),
                smoothstep((u2 - 0.56) / 0.24),
                smoothstep((u2 - 0.40) / 0.22),
                smoothstep((u2 - 0.24) / 0.20),
                smoothstep((u2 - 0.08) / 0.18),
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
                0, 255,
            ).astype(np.uint8)
        else:
            u3 = clamp01((t_s - t_all) / max(t_turn - t_all - 0.6, 2.5))
            mix_w = [
                smoothstep((u3 - 0.70) / 0.28),
                smoothstep((u3 - 0.54) / 0.26),
                smoothstep((u3 - 0.38) / 0.24),
                smoothstep((u3 - 0.22) / 0.22),
                smoothstep((u3 - 0.08) / 0.20),
                smoothstep((u3 - 0.00) / 0.16),
                smoothstep((u3 - 0.00) / 0.14),
            ]
            comp = _compose_dominant_specs(
                [np.maximum(s2_norms[i], s3_norms[i] * mix_w[i]) for i in range(7)],
                rgb_list, hue_gamma=2.5, boosts=boosts,
            )

        canvas = Image.fromarray(comp, mode="RGB")
        od = ImageDraw.Draw(canvas, "RGBA")

        def tx_w(xw: float) -> float:
            return W * 0.5 + xw * ppu_wide

        def ty_w(zw: float) -> float:
            return z_base_wide - zw * ppu_wide

        for xs_w in (exp_x, con_x):
            for m in range(len(xs_w) - 1):
                _draw_arch_ortho(od, xs_w[m], xs_w[m + 1], tx_w, ty_w, ppu_wide,
                                 (255, 209, 102, 52), None, 1, n_seg=36)
        cx_l = 0.5 * (exp_x[-1] + exp_x[-2])
        rm_l = 0.5 * (exp_x[-1] - exp_x[-2])
        tip_x, tip_z = cx_l - rm_l * SIN_A, rm_l * COS_A
        for sgn in (1.0, -1.0):
            od.line([(tx_w(sgn * p_inf_x), ty_w(0.0)), (tx_w(sgn * tip_x), ty_w(tip_z))],
                    fill=(255, 248, 224, 104), width=10)
            od.line([(tx_w(sgn * p_inf_x), ty_w(0.0)), (tx_w(sgn * tip_x), ty_w(tip_z))],
                    fill=(255, 252, 238, 255), width=4)
        od.line([(40, z_base_wide), (W - 40, z_base_wide)], fill=(139, 233, 253, 155), width=2)
        _draw_k_legend(od, 1.0)
        if t_s < t_all:
            draw_hud(od, "All 16,012 Tangent Lines on ONE Carrier Line (Orbit 3265)",
                     "Pure parallel ±13.655° architectural diamond truss along y = √3/(2φ)",
                     accent=(255, 77, 255))
        else:
            draw_hud(od, "Add All 4,448 Other Orbits (5,647,366 Ranges)",
                     "Dead-on 1:1 South Elevation (x, z) · colored by ladder depth k",
                     accent=(255, 209, 102))
        return canvas.tobytes()

    # Stage 4b: Live dead-on orthographic turntable 0 deg (South) -> 90 deg (East)!
    u4 = smoothstep((t_s - t_turn) / max(dur - t_turn - 1.4, 2.5))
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
    end_fade = 1.0 - smoothstep((t_s - (dur - 1.0)) / 1.0)
    _draw_k_legend(od, end_fade)
    draw_hud(
        od,
        f"Dead-On Orthographic Turntable  ·  az = {az_deg:4.1f}°",
        "South Elevation (x, z)  →  East Elevation (y, z)  ·  "
        "twin k = 14 wings pivot to twin spires",
        accent=(76, 201, 240),
        alpha=end_fade,
    )
    if end_fade < 0.999:
        arr = np.asarray(canvas, dtype=np.float32)
        bg = np.array([5.0, 7.0, 12.0], dtype=np.float32)
        canvas = Image.fromarray(np.clip(bg + (arr - bg) * end_fade, 0, 255).astype(np.uint8))
    return canvas.tobytes()


def main() -> None:
    """Render Act 00 (Narrated Dead-On 1:1 Orthographic Elevation Progression)."""
    t0 = time.perf_counter()
    act = load_act_timing("elevation_proof")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_00_elevation_proof_contact.png"

    data = _prepare_data(act)
    c_idxs = contact_indices(n_frames)
    c_frames: list[tuple[float, Image.Image]] = []
    proc, stdin = open_ffmpeg_writer(mp4_path)
    with Pool(processes=worker_count(8), initializer=_init_worker, initargs=(data,)) as pool:
        for fidx, raw in enumerate(pool.imap(_render_frame, range(n_frames), chunksize=4)):
            stdin.write(raw)
            if fidx in c_idxs:
                c_frames.append((fidx / FPS, Image.frombytes("RGB", (W, H), raw)))
    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(c_frames, sheet_path)
    print(f"Act 00 done ({n_frames}f) in {time.perf_counter()-t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
