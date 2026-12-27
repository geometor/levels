"""Act 01 (QHD 1440p): 3D Golden Tangent Rooflines (alpha=13.655 deg) & Vanishing-Apex Cones."""

from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_GALAXY_SCRIPTS = _HERE.parents[1] / "level3_galaxy" / "scripts"
_DEMOS_DIR = _HERE.parents[2] / "demos"
for _p in (_HERE, _GALAXY_SCRIPTS, _DEMOS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from export_cathedral_3d import _build_ladder_roof  # noqa: E402
from hg_common import (  # noqa: E402
    FPS,
    RANGES_JSON,
    SECTIONS_DIR,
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
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
    worker_count,
)
from render_cathedral_3d_wow_1440p import (  # noqa: E402
    FOV_DEG,
    _arch_pts_3d,
    _build_camera,
    _load_scene,
    _project_polyline,
    _render_background_and_floor,
)

from geometor.levels.field_render import _compose_dominant_specs, _load_font  # noqa: E402
from render_all_tangent_rooflines_plates import (  # noqa: E402
    K_TIER_SPECS,
    _norm_hdr,
    project_rays_to_hdr_buf,
    tier_of_k,
)

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_SIN_A = _PHI ** -3
_COS_A = math.sqrt(1.0 - _SIN_A * _SIN_A)
_TAN_A = _SIN_A / _COS_A

_STATE: dict[str, object] = {}


def _hex_rgb(hx: str) -> tuple[int, int, int]:
    s = hx.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _prepare_data(act: dict[str, object]) -> dict[str, object]:
    scene = _load_scene()
    pr = json.loads(RANGES_JSON.read_text(encoding="utf-8"))
    y0 = float(scene["y0"])  # type: ignore[arg-type]
    exp_x: list[float] = scene["exp_x"]  # type: ignore[assignment]
    con_out_x: list[float] = scene["con_out_x"]  # type: ignore[assignment]

    # Exact canonical deduplication: 2 twin k=14 wings + 32 k=13 ladders = 34 total
    ladders: list[dict[str, object]] = [
        _build_ladder_roof(exp_x, [y0] * len(exp_x), 14, 3265),
        _build_ladder_roof(con_out_x, [y0] * len(con_out_x), 14, 3265),
    ]
    seen_k13: set[tuple[int, int, int, int]] = set()
    for item in pr.get("top_ranges", []):
        if int(item["k_segments"]) != 13:
            continue
        oid = int(item["orbit_id"])
        pts = list(item["point_indices"])
        with np.load(SECTIONS_DIR / f"orbit_{oid:04d}.npz") as d_k:
            xs = [float(d_k["pt_x"][i]) for i in pts]
            ys = [float(d_k["pt_y"][i]) for i in pts]
        for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            p_a = (round(fx * xs[0] * 100), round(fy * ys[0] * 100))
            p_b = (round(fx * xs[-1] * 100), round(fy * ys[-1] * 100))
            key = (
                (p_a[0], p_a[1], p_b[0], p_b[1])
                if p_a <= p_b
                else (p_b[0], p_b[1], p_a[0], p_a[1])
            )
            if key in seen_k13:
                continue
            seen_k13.add(key)
            ladders.append(
                _build_ladder_roof([fx * v for v in xs], [fy * v for v in ys], 13, oid)
            )

    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    c_open = cue_window(act, "ROOFLINES_OPEN", 0.0, dur * 0.22)
    c_ray = cue_window(act, "V_GABLE_RAY", c_open[1], dur * 0.56)
    c_cones = cue_window(act, "APEX_CONES", c_ray[1], dur * 0.78)
    c_skel = cue_window(act, "PURE_SKELETON", c_cones[1], dur)

    # Pre-render the 7 depth-k HDR layers of ALL 5,647,366 tangent rays from the Phase-4 camera
    eye_s, right_s, up_s, fwd_s = _build_camera((-4.0, -52.0, 17.5), (0.0, y0, 2.6))
    focal_s = (H * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))
    with np.load(WAVE_DIR / "all_tangent_rays.npz") as rdat:
        r_ax, r_ay = rdat["ax"], rdat["ay"]
        r_tx, r_ty, r_tz = rdat["tx"], rdat["ty"], rdat["tz"]
        r_k, r_mult = rdat["k"], rdat["mult"]
    r_tier = tier_of_k(r_k)
    pct_map = (99.5, 99.6, 99.7, 99.8, 99.9, 99.95, 99.95)
    k_norms: list[np.ndarray] = []
    for ti in range(len(K_TIER_SPECS)):
        buf_t = np.zeros((H, W), dtype=np.float32)
        mk = r_tier == ti
        if np.any(mk):
            project_rays_to_hdr_buf(
                buf_t, r_ax[mk], r_ay[mk], r_tx[mk], r_ty[mk], r_tz[mk], r_mult[mk],
                eye_s, right_s, up_s, fwd_s, focal_s, W, H, mirror_z=False,
            )
        k_norms.append(
            _norm_hdr(buf_t, pct=pct_map[ti], gain=8.0 + ti * 0.8, gamma=0.72 if ti < 2 else 0.68)
        )
    k_rgbs: list[tuple[int, int, int]] = [sp["rgb"] for sp in K_TIER_SPECS]  # type: ignore[misc]
    k_boosts = tuple(float(sp["boost"]) for sp in K_TIER_SPECS)  # type: ignore[arg-type]

    # Tier counts from histogram summary for crisp legend
    apex_path = WAVE_DIR / "all_tangent_apexes_summary.json"
    apex_sum = json.loads(apex_path.read_text(encoding="utf-8"))
    hist_exp: dict[str, int] = apex_sum["hist_k_expanded"]
    tier_counts = [
        sum(
            int(hist_exp.get(str(kv), 0))
            for kv in range(int(sp["k_min"]), int(sp["k_max"]) + 1)  # type: ignore[arg-type]
        )
        for sp in K_TIER_SPECS
    ]

    return {
        "scene": scene,
        "ladders": ladders,
        "k_norms": k_norms,
        "k_rgbs": k_rgbs,
        "k_boosts": k_boosts,
        "tier_counts": tier_counts,
        "dur": dur,
        "t_open_end": c_open[1],
        "t_ray_start": c_ray[0],
        "t_ray_end": c_ray[1],
        "t_cones_start": c_cones[0],
        "t_cones_end": c_cones[1],
        "t_skel_start": c_skel[0],
    }


def _init_worker(data: dict[str, object]) -> None:
    global _STATE
    _STATE = data


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    scene: dict[str, object] = _STATE["scene"]  # type: ignore[assignment]
    ladders: list[dict[str, object]] = _STATE["ladders"]  # type: ignore[assignment]
    dur = float(_STATE["dur"])  # type: ignore[arg-type]
    t_ray_s = float(_STATE["t_ray_start"])  # type: ignore[arg-type]
    t_cones_s = float(_STATE["t_cones_start"])  # type: ignore[arg-type]
    t_skel_s = float(_STATE["t_skel_start"])  # type: ignore[arg-type]

    y0 = float(scene["y0"])  # type: ignore[arg-type]
    exp_x: list[float] = scene["exp_x"]  # type: ignore[assignment]
    con_out_x: list[float] = scene["con_out_x"]  # type: ignore[assignment]
    k13_ladders: list[list[tuple[tuple[float, float], tuple[float, float]]]] = (
        scene["k13_ladders"]  # type: ignore[assignment]
    )

    # Smooth continuous camera sweep from oblique right -> twin gable -> parallax left -> wide hold
    if t_s < t_ray_s:
        u = smoothstep(t_s / max(t_ray_s, 0.5))
        eye_x = 18.5 + (11.2 - 18.5) * u
        eye_y = -43.0 + (-48.5 - (-43.0)) * u
        eye_z = 21.0 + (14.5 - 21.0) * u
        tgt_z = 1.8 + (2.7 - 1.8) * u
    elif t_s < t_cones_s:
        u = smoothstep((t_s - t_ray_s) / max(t_cones_s - t_ray_s, 0.5))
        eye_x = 11.2 + (4.5 - 11.2) * u
        eye_y = -48.5 + (-47.0 - (-48.5)) * u
        eye_z = 14.5 + (13.4 - 14.5) * u
        tgt_z = 2.7 + (2.9 - 2.7) * u
    elif t_s < t_skel_s:
        u = smoothstep((t_s - t_cones_s) / max(t_skel_s - t_cones_s, 0.5))
        eye_x = 4.5 + (-11.0 - 4.5) * u
        eye_y = -47.0 + (-49.2 - (-47.0)) * u
        eye_z = 13.4 + (16.2 - 13.4) * u
        tgt_z = 2.9 + (2.8 - 2.9) * u
    else:
        # Hold steady on the pre-rendered Phase-4 HDR camera so all 5.65M rays cascade smoothly
        eye_x, eye_y, eye_z, tgt_z = -4.0, -52.0, 17.5, 2.6

    eye, right, up, fwd = _build_camera((eye_x, eye_y, eye_z), (0.0, y0, tgt_z))
    focal = (H * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))

    canvas = _render_background_and_floor(
        scene, eye, right, up, fwd, a_floor_gold=1.0, a_floor_star=0.80, w=W, h=H
    )
    od = ImageDraw.Draw(canvas, "RGBA")

    # Floor reference rings + magenta Vesica
    ang_r = np.linspace(0.0, 2.0 * math.pi, 97)
    for rr, col in (
        (10.0, (44, 62, 88, 92)),
        (29.2254, (255, 209, 102, 108)),
    ):
        rw = np.stack([rr * np.cos(ang_r), rr * np.sin(ang_r), np.zeros_like(ang_r)], axis=-1)
        poly = _project_polyline(rw, eye, right, up, fwd, focal, W, H)
        if len(poly) >= 2:
            od.line(poly, fill=col, width=2)
    for gx_v in (-0.5, 0.5):
        vw = np.stack([gx_v + np.cos(ang_r), np.sin(ang_r), np.zeros_like(ang_r)], axis=-1)
        poly = _project_polyline(vw, eye, right, up, fwd, focal, W, H)
        if len(poly) >= 2:
            od.line(poly, fill=(255, 77, 255, 195), width=2)

    # Phase controls
    ray14_p = smoothstep((t_s - t_ray_s) / max(0.55 * (t_cones_s - t_ray_s), 1.5))
    cone_a = smoothstep((t_s - t_cones_s) / 2.2)
    arch_fade = 1.0 - 0.84 * smoothstep((t_s - t_skel_s) / 2.4)
    ray13_p = smoothstep((t_s - (t_skel_s - 0.6)) / max(0.62 * (dur - t_skel_s), 2.0))

    # Translucent vanishing-apex cones (alpha = 13.655 deg) around twin k=14 P_inf hubs
    if cone_a > 0.01:
        # Dim slightly during pure skeleton finale so spines command attention
        cone_mult = cone_a * (1.0 - 0.35 * smoothstep((t_s - t_skel_s) / 2.0))
        for sx_a in (-1.0, 1.0):
            ax = sx_a / (2.0 * _PHI * _PHI)
            ay = y0
            r_cone = 30.0 * (0.25 + 0.75 * cone_a)
            h_cone = r_cone * _TAN_A
            for z_sgn, op_rib, op_rim in ((1.0, 56, 98), (-0.80, 22, 38)):
                for k in range(16):
                    a_k = 2.0 * math.pi * k / 16.0
                    rib = np.asarray(
                        [
                            (ax, ay, 0.0),
                            (
                                ax + r_cone * math.cos(a_k),
                                ay + r_cone * math.sin(a_k),
                                z_sgn * h_cone,
                            ),
                        ]
                    )
                    poly = _project_polyline(rib, eye, right, up, fwd, focal, W, H)
                    if len(poly) >= 2:
                        od.line(
                            poly,
                            fill=(255, 228, 160, int(op_rib * cone_mult)),
                            width=2,
                        )
                rim_w = np.stack(
                    [
                        ax + r_cone * np.cos(ang_r),
                        ay + r_cone * np.sin(ang_r),
                        np.full_like(ang_r, z_sgn * h_cone),
                    ],
                    axis=-1,
                )
                poly = _project_polyline(rim_w, eye, right, up, fwd, focal, W, H)
                if len(poly) >= 2:
                    od.line(
                        poly,
                        fill=(255, 218, 118, int(op_rim * cone_mult)),
                        width=2,
                    )

    # Full-radius semicircular arches (no z_scale stretching; fade down smoothly in pure skeleton)
    k13_a = int(52 * arch_fade)
    if k13_a >= 4:
        for ladder in k13_ladders:
            for p0, p1 in ladder:
                arch = _arch_pts_3d(p0, p1, n_seg=18)
                poly = _project_polyline(arch, eye, right, up, fwd, focal, W, H)
                if len(poly) >= 2:
                    od.line(poly, fill=(76, 201, 240, k13_a), width=1)

    for xs_w in (exp_x, con_out_x):
        for m in range(len(xs_w) - 1):
            arch = _arch_pts_3d((xs_w[m], y0), (xs_w[m + 1], y0), n_seg=38)
            bc = (255, 214, 108) if m % 2 == 0 else (247, 134, 18)
            poly = _project_polyline(arch, eye, right, up, fwd, focal, W, H)
            if len(poly) >= 3:
                od.polygon(poly, fill=(*bc, int(28 * arch_fade)))
                od.line(poly, fill=(*bc, int(190 * arch_fade)), width=3)

    # Twin k=14 tangent V-gable spines & 32 scale-family k=13 spines (stroked from P_inf outward)
    for idx_l, lad in enumerate(ladders):
        is14 = int(lad["k"]) == 14  # type: ignore[arg-type]
        if is14:
            prog = ray14_p
        else:
            stagger = (idx_l - 2) / max(1, len(ladders) - 2)
            prog = clamp01(ray13_p * 1.45 - stagger * 0.45)
        if prog <= 0.005:
            continue

        rgb = _hex_rgb(str(lad["color"]))
        ax, ay = lad["apex"]  # type: ignore[misc]
        tx, ty, tz = lad["tip"]  # type: ignore[misc]
        cx_t = ax + (tx - ax) * prog
        cy_t = ay + (ty - ay) * prog
        cz_t = tz * prog

        # Mirror reflection below z = 0
        seg_r = _project_polyline(
            np.asarray([(ax, ay, 0.0), (cx_t, cy_t, -0.80 * cz_t)]),
            eye, right, up, fwd, focal, W, H,
        )
        if len(seg_r) >= 2:
            od.line(seg_r, fill=(*rgb, 96 if is14 else 42), width=4 if is14 else 2)

        # Main ray P_inf -> current tip
        seg = _project_polyline(
            np.asarray([(ax, ay, 0.0), (cx_t, cy_t, cz_t)]),
            eye, right, up, fwd, focal, W, H,
        )
        if len(seg) >= 2:
            od.line(seg, fill=(*rgb, 110 if is14 else 56), width=12 if is14 else 5)
            od.line(seg, fill=(*rgb, 255 if is14 else 222), width=5 if is14 else 2)

        # Glowing comet tip while stroking
        if 0.02 < prog < 0.99:
            tp = _project_polyline(
                np.asarray([(cx_t, cy_t, cz_t)]), eye, right, up, fwd, focal, W, H
            )
            if len(tp) == 1:
                qx, qy = tp[0]
                rr_tip = 13 if is14 else 6
                od.ellipse(
                    [qx - rr_tip, qy - rr_tip, qx + rr_tip, qy + rr_tip],
                    fill=(*rgb, 110),
                )
                rc = 5 if is14 else 3
                od.ellipse([qx - rc, qy - rc, qx + rc, qy + rc], fill=(255, 252, 238, 255))

        # Exact kiss beads t_m ignite as the ray passes each arch!
        beads: list[list[float]] = lad["beads"]  # type: ignore[assignment]
        tip_dist = math.hypot(tx - ax, ty - ay)
        for bx, by, bz in beads:
            bfrac = math.hypot(bx - ax, by - ay) / max(tip_dist, 1e-9)
            if bfrac > prog + 0.01:
                continue
            bp = _project_polyline(
                np.asarray([(bx, by, bz)]), eye, right, up, fwd, focal, W, H
            )
            if len(bp) == 1:
                px_b, py_b = bp[0]
                if -12 <= px_b <= W + 12 and -12 <= py_b <= H + 12:
                    rr = 6 if is14 else 3
                    od.ellipse(
                        [px_b - rr, py_b - rr, px_b + rr, py_b + rr],
                        fill=(255, 250, 232, 255) if is14 else (*rgb, 235),
                    )

        # Vanishing apex marker P_inf on z = 0
        ap = _project_polyline(
            np.asarray([(ax, ay, 0.0)]), eye, right, up, fwd, focal, W, H
        )
        if len(ap) == 1:
            px_a, py_a = ap[0]
            rr = 10 if is14 else 4
            od.ellipse(
                [px_a - rr, py_a - rr, px_a + rr, py_a + rr],
                outline=(*rgb, 245),
                width=2,
            )

    # Phase 4 cascade: blend all 5,647,366 depth-k-colored tangent rooflines into view!
    if t_s >= t_skel_s:
        k_norms: list[np.ndarray] = _STATE["k_norms"]  # type: ignore[assignment]
        k_rgbs: list[tuple[int, int, int]] = _STATE["k_rgbs"]  # type: ignore[assignment]
        k_boosts: tuple[float, ...] = _STATE["k_boosts"]  # type: ignore[assignment]
        span_sk = max(dur - t_skel_s - 2.2, 2.5)
        u_sk = (t_s - t_skel_s) / span_sk
        # Cascade from k=14/13 down to k=3-4 so every tier blooms cleanly in order
        tier_weights = [
            smoothstep((u_sk - 0.68) / 0.28),  # k=3-4 indigo
            smoothstep((u_sk - 0.52) / 0.26),  # k=5-6 cyan
            smoothstep((u_sk - 0.36) / 0.24),  # k=7-8 emerald
            smoothstep((u_sk - 0.22) / 0.22),  # k=9-10 magenta
            smoothstep((u_sk - 0.08) / 0.20),  # k=11-12 amber
            smoothstep((u_sk - 0.00) / 0.14),  # k=13 gold
            smoothstep((u_sk - 0.00) / 0.12),  # k=14 white-gold
        ]
        weighted_norms = [k_norms[i] * tier_weights[i] for i in range(7)]
        hdr_arr = _compose_dominant_specs(weighted_norms, k_rgbs, hue_gamma=2.5, boosts=k_boosts)
        base_arr = np.asarray(canvas, dtype=np.float32)
        bg_add = np.maximum(0.0, hdr_arr.astype(np.float32) - np.array([5.0, 7.0, 12.0]))
        canvas = Image.fromarray(np.clip(base_arr + bg_add * 0.96, 0, 255).astype(np.uint8))
        od = ImageDraw.Draw(canvas, "RGBA")

    # Top-right compact 7-tier depth-k legend badge
    leg_a = smoothstep((t_s - t_skel_s) / 1.0)
    if leg_a > 0.02:
        f_lbl = _load_font(21, bold=True)
        tier_counts: list[int] = _STATE["tier_counts"]  # type: ignore[assignment]
        lx_box = W - 430
        od.rectangle([lx_box, 38, W - 42, 38 + 26 + 7 * 30], fill=(5, 7, 12, int(206 * leg_a)))
        for rev_i in range(7):
            ti = 6 - rev_i
            sp = K_TIER_SPECS[ti]
            col = sp["rgb"]
            assert isinstance(col, tuple)
            yy = 52 + rev_i * 30
            od.rectangle([lx_box + 16, yy + 4, lx_box + 40, yy + 22], fill=(*col, int(250 * leg_a)))
            cnt_lbl = "4 rays (2 twins)" if ti == 6 else f"{tier_counts[ti]:,} ranges"
            od.text(
                (lx_box + 54, yy),
                f"{sp['label']:9s}  {cnt_lbl}",
                fill=(235, 240, 248, int(246 * leg_a)),
                font=f_lbl,
            )

    # Opening / phase HUD
    fade_in = smoothstep(t_s / 0.8)
    fade_out = smoothstep((dur - t_s) / 0.9)
    h_a = min(fade_in, fade_out)
    if t_s < t_ray_s:
        draw_hud(
            od,
            "GEOMETOR Level 3: Hidden Gems · Twin Lucas-29 Wings",
            "Lift the k = 14 golden arches into 3D — a straight line emerges",
            accent=(255, 209, 102),
            alpha=h_a,
        )
    elif t_s < t_cones_s:
        draw_hud(
            od,
            "Golden Tangent Rooflines · Universal Elevation α = 13.655°",
            "sin α = φ⁻³  ·  spread s = φ⁻⁶ = 9 − 4√5  ·  P∞ = (±1/(2φ²), √3/(2φ), 0)",
            accent=(255, 244, 209),
            alpha=h_a,
        )
    elif t_s < t_skel_s:
        draw_hud(
            od,
            "Vanishing-Apex Cones · α = 13.655°",
            "Every ladder kisses its own cone ray simultaneously across all steps",
            accent=(255, 218, 118),
            alpha=h_a,
        )
    else:
        draw_hud(
            od,
            "All 5,647,366 Exact 13.655° Tangent Rooflines · Colored by Depth k",
            "Cascading from twin k = 14 white-gold crown down to k = 3 indigo base",
            accent=(255, 209, 102),
            alpha=h_a,
        )

    return canvas.tobytes()


def main() -> None:
    """Render Act 01 (Golden Tangent Rooflines & Vanishing-Apex Cones)."""
    t0 = time.perf_counter()
    act = load_act_timing("tangent_rooflines")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_01_tangent_rooflines_contact.png"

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
    print(f"Act 01 done ({n_frames}f) in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
