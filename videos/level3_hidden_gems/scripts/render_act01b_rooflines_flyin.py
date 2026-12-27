"""Act 01b (28s QHD 1440p): True 3D Moving-Camera Orbit & Dive Into the Tangent Starburst Core."""

from __future__ import annotations

import json
import math
import subprocess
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

from hg_common import (  # noqa: E402
    FPS,
    REPO_ROOT,
    SEGMENTS_DIR,
    VIDEO_DIR,
    WAVE_DIR,
    H,
    W,
    clamp01,
    close_ffmpeg_writer,
    contact_indices,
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
    FOV_DEG,
    K_TIER_SPECS,
    NEAR,
    _norm_hdr,
    build_camera,
    project_rays_to_hdr_buf,
    tier_of_k,
)

W_HDR, H_HDR = 1280, 720
Y0_TWIN = math.sqrt(3.0) / (2.0 * ((1.0 + math.sqrt(5.0)) / 2.0))
_STATE: dict[str, object] = {}


def _proj_poly(
    pts_w: np.ndarray,
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    focal: float,
) -> list[tuple[float, float]]:
    rel = pts_w - eye
    zc = rel @ fwd
    xc = rel @ right
    yc = rel @ up
    out: list[tuple[float, float]] = []
    for i in range(len(pts_w)):
        if zc[i] >= NEAR:
            out.append((0.5 * W + focal * (xc[i] / zc[i]), 0.5 * H - focal * (yc[i] / zc[i])))
    return out


def _proj_seg_clipped(
    p0: np.ndarray,
    p1: np.ndarray,
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    focal: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    r0 = p0 - eye
    r1 = p1 - eye
    z0 = float(r0 @ fwd)
    z1 = float(r1 @ fwd)
    if z0 < NEAR and z1 < NEAR:
        return None
    x0, y0 = float(r0 @ right), float(r0 @ up)
    x1, y1 = float(r1 @ right), float(r1 @ up)
    if z0 < NEAR:
        t = (NEAR - z0) / max(z1 - z0, 1e-9)
        x0 += t * (x1 - x0)
        y0 += t * (y1 - y0)
        z0 = NEAR
    elif z1 < NEAR:
        t = (NEAR - z1) / max(z0 - z1, 1e-9)
        x1 += t * (x0 - x1)
        y1 += t * (y0 - y1)
        z1 = NEAR
    return (
        (0.5 * W + focal * (x0 / z0), 0.5 * H - focal * (y0 / z0)),
        (0.5 * W + focal * (x1 / z1), 0.5 * H - focal * (y1 / z1)),
    )


def _prepare_data() -> dict[str, object]:
    with np.load(WAVE_DIR / "all_tangent_rays.npz") as dat:
        ax = dat["ax"]
        ay = dat["ay"]
        tx = dat["tx"]
        ty = dat["ty"]
        tz = dat["tz"]
        k_arr = dat["k"]
        mult = dat["mult"]
    summary = json.loads((WAVE_DIR / "all_tangent_apexes_summary.json").read_text(encoding="utf-8"))
    hist_exp: dict[str, int] = summary["hist_k_expanded"]
    tier_counts = [
        sum(
            int(hist_exp.get(str(kv), 0))
            for kv in range(int(sp["k_min"]), int(sp["k_max"]) + 1)  # type: ignore[arg-type]
        )
        for sp in K_TIER_SPECS
    ]

    # Keep 100% of ALL k>=5 orbit rays + deterministic 6% sample of k=3-4 (wt x16) for crisp speed
    rng = np.random.default_rng(7)
    is_low = k_arr <= 4
    low_idx = np.flatnonzero(is_low)
    keep_low = rng.choice(low_idx, size=min(len(low_idx), int(len(low_idx) * 0.06)), replace=False)
    hi_idx = np.flatnonzero(~is_low)
    sel = np.concatenate([keep_low, hi_idx])

    s_ax = ax[sel]
    s_ay = ay[sel]
    s_tx = tx[sel]
    s_ty = ty[sel]
    s_tz = tz[sel]
    s_k = k_arr[sel]
    s_mult = mult[sel]
    s_tier = tier_of_k(s_k)
    s_wt = np.where(s_tier == 0, 16.0, 1.0).astype(np.float32)

    # Pre-split per tier arrays so each frame projects instantaneously
    tiers_data: list[tuple[np.ndarray, ...]] = []
    for ti in range(len(K_TIER_SPECS)):
        mk = s_tier == ti
        tiers_data.append(
            (s_ax[mk], s_ay[mk], s_tx[mk], s_ty[mk], s_tz[mk], s_mult[mk], s_wt[mk])
        )

    # Exact deduplicated vector crown rays: k=14 (4), k=13 (32), k=11-12 (768)
    def _dedup_segs(k_lo: int, k_hi: int) -> list[tuple[np.ndarray, np.ndarray]]:
        seen: set[tuple[int, int, int, int]] = set()
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for i in np.flatnonzero((k_arr >= k_lo) & (k_arr <= k_hi)):
            for fx, fy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
                p0_k = (round(fx * float(ax[i]) * 50), round(fy * float(ay[i]) * 50))
                p1_k = (round(fx * float(tx[i]) * 50), round(fy * float(ty[i]) * 50))
                key = (p0_k[0], p0_k[1], p1_k[0], p1_k[1])
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    (
                        np.array([fx * float(ax[i]), fy * float(ay[i]), 0.0], dtype=np.float64),
                        np.array(
                            [fx * float(tx[i]), fy * float(ty[i]), float(tz[i])], dtype=np.float64
                        ),
                    )
                )
        return out

    vec_14 = _dedup_segs(14, 14)
    vec_13 = _dedup_segs(13, 13)
    vec_1112 = _dedup_segs(11, 12)
    hubs = summary.get("top_apex_hubs", [])[:12]
    print(
        f"Prepared fly-in: {len(sel):,} sampled orbit rays "
        f"(crown vecs: k14={len(vec_14)}, k13={len(vec_13)}, k11-12={len(vec_1112)})"
    )
    return {
        "tiers_data": tiers_data,
        "tier_counts": tier_counts,
        "vec_14": vec_14,
        "vec_13": vec_13,
        "vec_1112": vec_1112,
        "hubs": hubs,
    }


def _init_worker(data: dict[str, object]) -> None:
    global _STATE
    _STATE = data


def _camera_at(t_s: float, dur: float) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:  # noqa: E501
    """Match-cut Act 01 ending (-4.0, -52.0, 17.5) -> grand orbit -> wild spiral dive -> core."""
    t_a, t_b = 10.5, 20.5
    if t_s < t_a:
        u = smoothstep(t_s / t_a)
        az = -0.0768 + (1.85 - (-0.0768)) * u
        radius = log_lerp(52.15, 22.0, u)
        el = 0.324 + (0.24 - 0.324) * u
        ty = Y0_TWIN * (1.0 - 0.35 * u)
        tz = 2.6 + (1.4 - 2.6) * u
    elif t_s < t_b:
        u = smoothstep((t_s - t_a) / (t_b - t_a))
        az = 1.85 + (4.20 - 1.85) * u
        radius = log_lerp(22.0, 2.55, u)
        el = 0.24 + (0.14 - 0.24) * u
        ty = Y0_TWIN * 0.65 * (1.0 - u)
        tz = 1.4 + (0.35 - 1.4) * u
    else:
        u = smoothstep((t_s - t_b) / max(dur - t_b, 0.5))
        az = 4.20 + (6.20 - 4.20) * u
        radius = 2.55 + (4.9 - 2.55) * u
        el = 0.14 + (0.30 - 0.14) * u
        ty = 0.0
        tz = 0.35 + (0.55 - 0.35) * u

    ce, se = math.cos(el), math.sin(el)
    eye = (
        radius * ce * math.sin(az),
        ty - radius * ce * math.cos(az),
        tz + radius * se,
    )
    return eye, (0.0, ty, tz), radius


def _render_frame(fidx: int) -> bytes:
    dur = float(_STATE["dur"])  # type: ignore[arg-type]
    t_s = fidx / FPS
    tiers_data: list[tuple[np.ndarray, ...]] = _STATE["tiers_data"]  # type: ignore[assignment]
    tier_counts: list[int] = _STATE["tier_counts"]  # type: ignore[assignment]
    vec_14: list[tuple[np.ndarray, np.ndarray]] = _STATE["vec_14"]  # type: ignore[assignment]
    vec_13: list[tuple[np.ndarray, np.ndarray]] = _STATE["vec_13"]  # type: ignore[assignment]
    vec_1112: list[tuple[np.ndarray, np.ndarray]] = _STATE["vec_1112"]  # type: ignore[assignment]
    hubs: list[dict[str, float]] = _STATE["hubs"]  # type: ignore[assignment]

    eye_t, tgt_t, radius = _camera_at(t_s, dur)
    eye, right, up, fwd = build_camera(eye_t, tgt_t)
    focal_hdr = (H_HDR * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))
    focal_out = (H * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))
    r_clip = 36.0 if radius > 16.0 else (16.0 + (radius / 16.0) * 20.0)

    rgb_list: list[tuple[int, int, int]] = [sp["rgb"] for sp in K_TIER_SPECS]  # type: ignore[misc]
    boosts = tuple(float(sp["boost"]) for sp in K_TIER_SPECS)  # type: ignore[arg-type]

    norms_up: list[np.ndarray] = []
    norms_dn: list[np.ndarray] = []
    for ti, (rax, ray_y, rtx, rty, rtz, rmult, rwt) in enumerate(tiers_data):
        buf = np.zeros((H_HDR, W_HDR), dtype=np.float32)
        if len(rax) > 0:
            ws_base = 1.0 if radius > 12.0 else 0.72
            project_rays_to_hdr_buf(
                buf, rax, ray_y, rtx, rty, rtz, rmult * rwt,
                eye, right, up, fwd, focal_hdr, W_HDR, H_HDR,
                mirror_z=False, weight_scale=ws_base, r_clip=r_clip, chunk=300_000,
            )
        pct = 99.65 if ti < 2 else (99.80 if ti < 4 else 99.92)
        norms_up.append(_norm_hdr(buf, pct=pct, gain=7.5 + ti * 0.8, gamma=0.72, sigma=0.70))

        buf_d = np.zeros((H_HDR, W_HDR), dtype=np.float32)
        if ti >= 2 and len(rax) > 0:
            project_rays_to_hdr_buf(
                buf_d, rax, ray_y, rtx, rty, rtz, rmult * rwt,
                eye, right, up, fwd, focal_hdr, W_HDR, H_HDR,
                mirror_z=True, weight_scale=0.35, r_clip=r_clip, chunk=300_000,
            )
        norms_dn.append(_norm_hdr(buf_d, pct=99.85, gain=6.8, gamma=0.78, sigma=0.70) * 0.42)

    hdr_up = _compose_dominant_specs(norms_up, rgb_list, hue_gamma=2.5, boosts=boosts)
    hdr_dn = _compose_dominant_specs(norms_dn, rgb_list, hue_gamma=2.4, boosts=boosts)
    comp_hdr = np.clip(
        hdr_up.astype(np.float32)
        + np.maximum(0.0, hdr_dn.astype(np.float32) - np.array([5.0, 7.0, 12.0])),
        0,
        255,
    ).astype(np.uint8)
    canvas = Image.fromarray(comp_hdr, mode="RGB").resize((W, H), Image.Resampling.BILINEAR)
    od = ImageDraw.Draw(canvas, "RGBA")

    # Floor reference rings + crisp magenta Level-1 Vesica (A, B)
    ang = np.linspace(0.0, 2.0 * math.pi, 97)
    for rr, col in ((10.0, (52, 72, 102, 85)), (29.2254, (255, 209, 102, 95))):
        rw = np.stack([rr * np.cos(ang), rr * np.sin(ang), np.zeros_like(ang)], axis=-1)
        poly = _proj_poly(rw, eye, right, up, fwd, focal_out)
        if len(poly) >= 2:
            od.line(poly, fill=col, width=2)
    for gx_v in (-0.5, 0.5):
        vw = np.stack([gx_v + np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=-1)
        poly = _proj_poly(vw, eye, right, up, fwd, focal_out)
        if len(poly) >= 2:
            od.line(poly, fill=(255, 77, 255, 225), width=3 if radius < 12.0 else 2)

    # Crisp native 1440p vector overlays for k=11-12 (fade in as camera dives), k=13, k=14
    a_1112 = int(175 * clamp01((22.0 - radius) / 14.0))
    if a_1112 >= 12:
        for p0, p1 in vec_1112:
            seg = _proj_seg_clipped(p0, p1, eye, right, up, fwd, focal_out)
            if seg is not None:
                od.line([seg[0], seg[1]], fill=(251, 146, 60, a_1112), width=2)
    for p0, p1 in vec_13:
        seg = _proj_seg_clipped(p0, p1, eye, right, up, fwd, focal_out)
        if seg is not None:
            od.line([seg[0], seg[1]], fill=(255, 209, 102, 88), width=5)
            od.line([seg[0], seg[1]], fill=(255, 209, 102, 240), width=2)
    for p0, p1 in vec_14:
        seg = _proj_seg_clipped(p0, p1, eye, right, up, fwd, focal_out)
        if seg is not None:
            od.line([seg[0], seg[1]], fill=(255, 248, 224, 112), width=11)
            od.line([seg[0], seg[1]], fill=(255, 252, 236, 255), width=5)

    # Pulsing rings on top vanishing-apex cone hubs (V, W, E, F, ...) as we approach the core!
    hub_a = clamp01((18.0 - radius) / 10.0)
    if hub_a > 0.05:
        for h in hubs:
            hx, hy = float(h["x"]), float(h["y"])
            rp = _proj_poly(
                np.asarray([[hx, hy, 0.0]], dtype=np.float64), eye, right, up, fwd, focal_out
            )
            if len(rp) == 1:
                qx, qy = rp[0]
                if -20 <= qx <= W + 20 and -20 <= qy <= H + 20:
                    pr = 8.0 + 3.0 * math.sin(t_s * 4.0)
                    od.ellipse(
                        [qx - pr, qy - pr, qx + pr, qy + pr],
                        outline=(255, 248, 224, int(225 * hub_a)),
                        width=2,
                    )

    # Top-right 7-tier depth-k legend (fade softly out right at end)
    end_fade = 1.0 - smoothstep((t_s - (dur - 1.2)) / 1.2)
    f_l = _load_font(21, bold=True)
    lx_box = W - 430
    od.rectangle([lx_box, 38, W - 42, 38 + 26 + 7 * 30], fill=(5, 7, 12, int(200 * end_fade)))
    for rev_i in range(7):
        ti = 6 - rev_i
        sp = K_TIER_SPECS[ti]
        col = sp["rgb"]
        assert isinstance(col, tuple)
        yy = 52 + rev_i * 30
        od.rectangle([lx_box + 16, yy + 4, lx_box + 40, yy + 22], fill=(*col, int(248 * end_fade)))
        cnt_lbl = "4 rays (2 twins)" if ti == 6 else f"{tier_counts[ti]:,} ranges"
        od.text(
            (lx_box + 54, yy),
            f"{sp['label']:9s}  {cnt_lbl}",
            fill=(235, 240, 248, int(244 * end_fade)),
            font=f_l,
        )

    # Minimal lower-left HUD
    if t_s < 10.5:
        draw_hud(
            od,
            "Orbiting the 5.65M Tangent Starburst · α = 13.655°",
            f"All depth tiers k = 3–14 in true 3D parallax  ·  range = {radius:4.1f} units",
            accent=(255, 209, 102),
            alpha=end_fade,
        )
    elif t_s < 20.5:
        draw_hud(
            od,
            "Spiral Dive Into the Vanishing-Apex Core",
            f"Passing cone hubs V, W (2,544 rays each) & twin k = 14 crown  ·  r = {radius:4.2f}",
            accent=(255, 77, 255),
            alpha=end_fade,
        )
    else:
        draw_hud(
            od,
            "Inside the Heart of the Vesica · (A, B)",
            f"Looking upward through the 13.655° crystalline cathedral  ·  r = {radius:4.2f}",
            accent=(76, 201, 240),
            alpha=end_fade,
        )

    if end_fade < 0.999:
        arr = np.asarray(canvas, dtype=np.float32)
        bg = np.array([5.0, 7.0, 12.0], dtype=np.float32)
        canvas = Image.fromarray(np.clip(bg + (arr - bg) * end_fade, 0, 255).astype(np.uint8))

    return canvas.tobytes()


def main() -> None:
    """Render Act 01b (28s 3D Moving-Camera Fly-In) + standalone sample_m MP4."""
    t0 = time.perf_counter()
    act = load_act_timing("rooflines_flyin")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_01b_rooflines_flyin_contact.png"

    data = _prepare_data()
    data["dur"] = dur

    c_idxs = contact_indices(n_frames)
    c_frames: list[tuple[float, Image.Image]] = []
    proc, stdin = open_ffmpeg_writer(mp4_path)
    with Pool(processes=worker_count(8), initializer=_init_worker, initargs=(data,)) as pool:
        for fidx, raw in enumerate(pool.imap(_render_frame, range(n_frames), chunksize=3)):
            stdin.write(raw)
            if fidx in c_idxs:
                c_frames.append((fidx / FPS, Image.frombytes("RGB", (W, H), raw)))
    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(c_frames, sheet_path)
    print(f"Act 01b done ({n_frames}f) in {time.perf_counter() - t0:.1f}s -> {mp4_path}")

    # Also mux standalone sample_m_rooflines_flyin_1440p.mp4 cleanly (zero -vf!)
    audio_wav = VIDEO_DIR / "rooflines_flyin_audio.wav"
    sample_mp4 = (
        REPO_ROOT / "videos" / "level3_galaxy" / "samples" / "sample_m_rooflines_flyin_1440p.mp4"
    )
    if audio_wav.is_file():
        sample_mp4.parent.mkdir(parents=True, exist_ok=True)
        mux = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp4_path),
                "-i",
                str(audio_wav),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(sample_mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if mux.returncode != 0:
            raise RuntimeError(f"FFmpeg sample_m mux failed: {mux.stderr[-600:]}")
        print(f"Muxed standalone sample -> {sample_mp4}")


if __name__ == "__main__":
    main()
