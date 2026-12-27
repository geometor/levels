"""Render native 2560x1440 40s 3D Golden Cathedral showcase with HDR floor & mirror reflections."""

from __future__ import annotations

import json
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
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

W_OUT, H_OUT = 2560, 1440
W_FLOOR, H_FLOOR = 640, 360
FPS = 30
DURATION_S = 40.0
N_FRAMES = int(FPS * DURATION_S)
NEAR = 0.03
FOV_DEG = 46.0
FLOOR_EXTENT = 6.5

# Shared worker state initialized once per process via _init_worker
_WORKER_SCENE: dict[str, object] = {}


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _smoothstep(t: float) -> float:
    x = _clamp01(t)
    return x * x * (3.0 - 2.0 * x)


def _log_lerp(a: float, b: float, u: float) -> float:
    return a * ((b / a) ** u)


def _build_camera(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(eye, right, up, forward)`` basis with world-up ``+Z``."""
    e = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - e
    fn = float(np.linalg.norm(fwd))
    fwd = np.array([1.0, 0.0, 0.0]) if fn < 1e-9 else fwd / fn
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    rn = float(np.linalg.norm(right))
    right = np.array([1.0, 0.0, 0.0]) if rn < 1e-6 else right / rn
    up = np.cross(right, fwd)
    return e, right, up, fwd


def _project_polyline(
    pts_w: np.ndarray,
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    focal: float,
    w: int,
    h: int,
) -> list[tuple[float, float]]:
    """Project a 3D polyline with exact near-plane clipping against ``z_cam >= NEAR``."""
    rel = pts_w - eye
    xc = rel @ right
    yc = rel @ up
    zc = rel @ fwd
    out: list[tuple[float, float]] = []
    n = len(pts_w)
    for i in range(n - 1):
        z0, z1 = float(zc[i]), float(zc[i + 1])
        x0, y0 = float(xc[i]), float(yc[i])
        x1, y1 = float(xc[i + 1]), float(yc[i + 1])
        if z0 < NEAR and z1 < NEAR:
            continue
        if z0 < NEAR:
            t = (NEAR - z0) / (z1 - z0)
            x0, y0, z0 = x0 + t * (x1 - x0), y0 + t * (y1 - y0), NEAR
        elif z1 < NEAR:
            t = (NEAR - z0) / (z1 - z0)
            x1, y1, z1 = x0 + t * (x1 - x0), y0 + t * (y1 - y0), NEAR
        sx0 = w * 0.5 + (x0 / z0) * focal
        sy0 = h * 0.5 - (y0 / z0) * focal
        sx1 = w * 0.5 + (x1 / z1) * focal
        sy1 = h * 0.5 - (y1 / z1) * focal
        if not out:
            out.append((sx0, sy0))
        out.append((sx1, sy1))
    return out


def _arch_pts_3d(
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    n_seg: int = 36,
    arc_progress: float = 1.0,
) -> np.ndarray:
    """Return ``(n_eff+1, 3)`` vertices of a vertical semicircle stroked from ``p0`` to ``p1``."""
    prog = _clamp01(arc_progress)
    x0, y0 = p0
    x1, y1 = p1
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    dx, dy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    r = math.hypot(dx, dy)
    n_eff = max(2, int(math.ceil(n_seg * prog)))
    ang = np.linspace(math.pi, math.pi * (1.0 - prog), n_eff + 1)
    ca = np.cos(ang)
    sa = np.sin(ang)
    return np.stack([mx + dx * ca, my + dy * ca, r * sa], axis=-1)


def _load_floor_texture(path: Path, size: int = 1024) -> np.ndarray:
    """Load an HDR plate, scrub title/footer scrims, and apply a silky circular vignette."""
    img = Image.open(path).convert("RGB")
    raw = np.asarray(img, dtype=np.float32)
    h_raw, w_raw, _ = raw.shape
    # Blacken the small top/bottom caption scrims cleanly
    raw[: int(h_raw * 0.055), :, :] = 0.0
    raw[int(h_raw * 0.945) :, :, :] = 0.0
    # Subtract the near-black background floor so additive blending stays crisp
    raw = np.clip(raw - 6.0, 0.0, 255.0)
    img_clean = Image.fromarray(raw.astype(np.uint8), mode="RGB").resize(
        (size, size), Image.Resampling.LANCZOS
    )
    arr = np.asarray(img_clean, dtype=np.float32)
    # Apply smooth circular radial vignette inside [0.70, 0.99] so no hard square edge shows
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    gx, gy = np.meshgrid(lin, lin)
    rr = np.hypot(gx, gy)
    vig = np.clip((0.985 - rr) / (0.985 - 0.68), 0.0, 1.0)
    vig = vig * vig * (3.0 - 2.0 * vig)
    arr *= vig[..., None]
    # Flip vertically so world +y aligns with top of image
    return np.ascontiguousarray(arr[::-1, :, :], dtype=np.float32)


def _load_scene() -> dict[str, object]:
    """Load Level 3 k=14 twin colonnades, nested sub-arches, k=13 arcades, stars & floor."""
    base = _REPO / "runs" / "runpod_l3_waves"
    sec_dir = base / "sections"
    pr = json.loads((base / "progressive_ranges_summary.json").read_text(encoding="utf-8"))
    wonders_dir = _REPO / "docsrc" / "_static" / "l3_wonders"

    with np.load(sec_dir / "orbit_3265.npz") as dat:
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
    y0 = float(pt_y[exp_pts[0]])

    # Exact D-pencil rays on floor z=0
    m2 = build_level(2)
    l2_xy = {m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points}
    d_xy = l2_xy["D"]
    d_rays: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for p_ord in (5, 6, 7, 8):
        tx_p = exp_x[p_ord]
        dx, dy = tx_p - d_xy[0], y0 - d_xy[1]
        d_rays.append(
            (
                (d_xy[0] - dx * 0.65, d_xy[1] - dy * 0.65),
                (d_xy[0] + dx * 2.25, d_xy[1] + dy * 2.25),
            )
        )

    # Nested smaller sub-arches along orbit 3265 (both wings, ordered inner -> outer!)
    rng = np.random.default_rng(11)
    nested_arches: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    in_mask = (
        (pt_x[tri[:, 0]] >= 0.15)
        & (pt_x[tri[:, 2]] <= 29.3)
        & ((pt_x[tri[:, 2]] - pt_x[tri[:, 0]]) >= 0.03)
        & ((pt_x[tri[:, 2]] - pt_x[tri[:, 0]]) <= 9.5)
    )
    cand_idx = np.flatnonzero(in_mask)
    if len(cand_idx) > 220:
        cand_idx = rng.choice(cand_idx, size=220, replace=False)
    for ti in cand_idx:
        i0, i1, i2 = int(tri[ti, 0]), int(tri[ti, 1]), int(tri[ti, 2])
        for a, b in ((i0, i1), (i1, i2)):
            xa, xb = float(pt_x[a]), float(pt_x[b])
            span = abs(xb - xa)
            if 0.025 <= span <= 5.6:
                p_in, p_out = ((xa, y0), (xb, y0)) if abs(xa) <= abs(xb) else ((xb, y0), (xa, y0))
                nested_arches.append((p_in, p_out, span))

    # Full 32 D2-expanded k=13 cyan cathedral arcades (ordered smallest inner -> largest outer!)
    k13_ladders: list[list[tuple[tuple[float, float], tuple[float, float]]]] = []
    seen_k13: set[tuple[int, int, int, int]] = set()
    for item in pr.get("top_ranges", []):
        if int(item["k_segments"]) != 13:
            continue
        oid = int(item["orbit_id"])
        pts = list(item["point_indices"])
        with np.load(sec_dir / f"orbit_{oid:04d}.npz") as d_k:
            rx = d_k["pt_x"]
            ry = d_k["pt_y"]
            xs_seg = [float(rx[i]) for i in pts]
            ys_seg = [float(ry[i]) for i in pts]
        # Reverse contracting ladders so every arcade hops outward from smallest to largest!
        d_first = math.hypot(xs_seg[1] - xs_seg[0], ys_seg[1] - ys_seg[0])
        d_last = math.hypot(xs_seg[-1] - xs_seg[-2], ys_seg[-1] - ys_seg[-2])
        if d_last < d_first:
            xs_seg.reverse()
            ys_seg.reverse()
        for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            key = (
                round(fx * xs_seg[0] * 100),
                round(fy * ys_seg[0] * 100),
                round(fx * xs_seg[-1] * 100),
                round(fy * ys_seg[-1] * 100),
            )
            if key in seen_k13:
                continue
            seen_k13.add(key)
            ladder: list[tuple[tuple[float, float], tuple[float, float]]] = []
            for m in range(len(xs_seg) - 1):
                p0 = (fx * xs_seg[m], fy * ys_seg[m])
                p1 = (fx * xs_seg[m + 1], fy * ys_seg[m + 1])
                ladder.append((p0, p1))
            k13_ladders.append(ladder)

    # Sample ~30,000 real golden floor star points (z = 0) + subtle hovering 3D dust parallax
    floor_x: list[np.ndarray] = []
    floor_y: list[np.ndarray] = []
    for p in sorted(sec_dir.glob("orbit_*.npz"))[::14]:
        with np.load(p) as dat:
            if len(dat["triples"]) == 0:
                continue
            fx_raw = dat["pt_x"]
            fy_raw = dat["pt_y"]
        idx_ok = np.flatnonzero(np.hypot(fx_raw, fy_raw) <= 44.0)
        if len(idx_ok) > 36:
            idx_ok = idx_ok[:: max(1, len(idx_ok) // 36)]
        for sx_f, sy_f in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            floor_x.append(sx_f * fx_raw[idx_ok])
            floor_y.append(sy_f * fy_raw[idx_ok])
    f_pts = np.stack(
        [np.concatenate(floor_x), np.concatenate(floor_y), np.zeros(sum(len(a) for a in floor_x))],
        axis=-1,
    )
    if len(f_pts) > 30000:
        f_pts = f_pts[rng.choice(len(f_pts), size=30000, replace=False)]

    # Gentle floating star motes above the reflective floor for subtle depth parallax
    n_motes = 420
    ang_m = rng.uniform(0.0, 2.0 * math.pi, n_motes)
    rad_m = rng.uniform(0.8, 36.0, n_motes)
    motes = np.stack(
        [
            rad_m * np.cos(ang_m),
            rad_m * np.sin(ang_m),
            rng.uniform(0.08, 6.2, n_motes),
        ],
        axis=-1,
    )

    # Pre-baked HDR floor textures ([-6.5, 6.5]^2) at high res for silky macro close-ups
    tex_gold = _load_floor_texture(wonders_dir / "l3_totality_golden_field.png", size=2048)
    tex_star = _load_floor_texture(wonders_dir / "l3_twisted_12fold_star_hdr.png", size=2048)

    # Precompute pixel ray grid for fast vectorized half-res floor warp
    f_focal = (H_FLOOR * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))
    ux = (np.arange(W_FLOOR, dtype=np.float32) + 0.5 - W_FLOOR * 0.5) / f_focal
    uy = (H_FLOOR * 0.5 - (np.arange(H_FLOOR, dtype=np.float32) + 0.5)) / f_focal
    gx, gy = np.meshgrid(ux, uy)

    return {
        "exp_x": exp_x,
        "con_x": con_x,
        "con_out_x": list(reversed(con_x)),
        "y0": y0,
        "d_rays": d_rays,
        "nested_arches": nested_arches,
        "k13_ladders": k13_ladders,
        "floor_pts": f_pts,
        "motes": motes,
        "tex_gold": tex_gold,
        "tex_star": tex_star,
        "gx": gx,
        "gy": gy,
    }


def _render_background_and_floor(
    scene: dict[str, object],
    eye: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    *,
    a_floor_gold: float,
    a_floor_star: float,
    w: int,
    h: int,
) -> Image.Image:
    """Render atmospheric midnight sky + perspective ray-plane warped HDR golden floor."""
    gx: np.ndarray = scene["gx"]  # type: ignore[assignment]
    gy: np.ndarray = scene["gy"]  # type: ignore[assignment]
    tex_gold: np.ndarray = scene["tex_gold"]  # type: ignore[assignment]
    tex_star: np.ndarray = scene["tex_star"]  # type: ignore[assignment]
    tex_sz = tex_gold.shape[0]

    # World ray direction per pixel at half-res (W_FLOOR x H_FLOOR)
    rx = gx * float(right[0]) + gy * float(up[0]) + float(fwd[0])
    ry = gx * float(right[1]) + gy * float(up[1]) + float(fwd[1])
    rz = gx * float(right[2]) + gy * float(up[2]) + float(fwd[2])

    # Deep obsidian-to-indigo sky gradient with soft horizon glow
    bg = np.empty((H_FLOOR, W_FLOOR, 3), dtype=np.float32)
    h_glow = np.exp(-((rz / 0.14) ** 2))
    bg[..., 0] = 4.0 + 7.0 * h_glow
    bg[..., 1] = 6.0 + 10.0 * h_glow
    bg[..., 2] = 11.0 + 20.0 * h_glow

    # Intersect downward rays with z = 0 plane
    eye_z = float(eye[2])
    hit = rz < -1e-4
    if eye_z > 0.0 and np.any(hit):
        t = -eye_z / rz[hit]
        wx = float(eye[0]) + t * rx[hit]
        wy = float(eye[1]) + t * ry[hit]
        in_box = (
            (t > 0.0)
            & (t < 180.0)
            & (np.abs(wx) < FLOOR_EXTENT)
            & (np.abs(wy) < FLOOR_EXTENT)
        )
        if np.any(in_box):
            hx_idx, hy_idx = np.nonzero(hit)
            py_s = hx_idx[in_box]
            px_s = hy_idx[in_box]
            wx_v = wx[in_box]
            wy_v = wy[in_box]
            # Vectorized bilinear texture sampling so close-ups stay silky smooth
            fx = np.clip(
                (wx_v + FLOOR_EXTENT) / (2.0 * FLOOR_EXTENT) * (tex_sz - 1),
                0.0,
                tex_sz - 1.001,
            )
            fy = np.clip(
                (wy_v + FLOOR_EXTENT) / (2.0 * FLOOR_EXTENT) * (tex_sz - 1),
                0.0,
                tex_sz - 1.001,
            )
            x0 = fx.astype(np.int32)
            y0_i = fy.astype(np.int32)
            dx = (fx - x0)[:, None]
            dy = (fy - y0_i)[:, None]
            x1 = x0 + 1
            y1_i = y0_i + 1
            w00 = (1.0 - dx) * (1.0 - dy)
            w10 = dx * (1.0 - dy)
            w01 = (1.0 - dx) * dy
            w11 = dx * dy
            fade = np.exp(-t[in_box] / 95.0)[:, None]
            col = np.zeros((len(py_s), 3), dtype=np.float32)
            if a_floor_gold > 0.01:
                g_s = (
                    tex_gold[y0_i, x0] * w00
                    + tex_gold[y0_i, x1] * w10
                    + tex_gold[y1_i, x0] * w01
                    + tex_gold[y1_i, x1] * w11
                )
                col += g_s * (0.56 * a_floor_gold)
            if a_floor_star > 0.01:
                s_s = (
                    tex_star[y0_i, x0] * w00
                    + tex_star[y0_i, x1] * w10
                    + tex_star[y1_i, x0] * w01
                    + tex_star[y1_i, x1] * w11
                )
                col += s_s * (0.68 * a_floor_star)
            bg[py_s, px_s] = np.clip(bg[py_s, px_s] + col * fade, 0.0, 255.0)

    low_img = Image.fromarray(bg.astype(np.uint8), mode="RGB")
    return low_img.resize((w, h), Image.Resampling.BILINEAR)


def _camera_state(t_s: float) -> dict[str, object]:
    """Compute smooth 5-movement 2D-to-3D camera & hopping choreography at time ``t_s``."""
    y0 = 0.535233
    if t_s < 8.5:
        # Movement 1: Seamless 2D overhead -> 3D perspective tilt + first hopping arches P0->P14!
        tilt_u = _smoothstep(_clamp01(t_s / 3.4))
        az = math.radians(0.0 - 26.0 * tilt_u)
        el = math.radians(84.0 + (20.0 - 84.0) * tilt_u)
        rad = 31.5 + (26.0 - 31.5) * tilt_u
        eye_t = (
            14.2 * (1.0 - tilt_u) + 11.5 * tilt_u + rad * math.cos(el) * math.sin(az),
            y0 - rad * math.cos(el) * math.cos(az),
            rad * math.sin(el),
        )
        tgt_t = (14.2 + (11.5 - 14.2) * tilt_u, y0, 1.4 * tilt_u)
        return {
            "eye": eye_t,
            "tgt": tgt_t,
            "hop_exp": 14.5 * _clamp01((t_s - 1.5) / 8.5),
            "nested_prog": 0.0,
            "hop_mirror": 0.0,
            "hop_k13": 0.0,
            "a_nested": 0.0,
            "a_pencil": 0.55 + 0.30 * tilt_u,
            "a_floor_gold": 0.12 + 0.73 * tilt_u,
            "a_floor_star": 0.08 * tilt_u,
            "title": "Shift into 3D · Perpendicular Golden Arches",
            "sub": "Elevating the 14-segment Lucas-29 ladder off the plane, hopping point to point",
        }
    if t_s < 16.5:
        # Movement 2: "Not the Only Arch" — Nested sub-arches stroke along orbit 3265!
        u = _smoothstep((t_s - 8.5) / 8.0)
        az = math.radians(-26.0 + (-42.0 - (-26.0)) * u)
        el = math.radians(20.0 + 2.0 * u)
        rad = 26.0 + (44.0 - 26.0) * u
        tgt_x = 11.5 + (14.8 - 11.5) * u
        eye_t = (
            tgt_x + rad * math.cos(el) * math.sin(az),
            y0 - rad * math.cos(el) * math.cos(az),
            rad * math.sin(el),
        )
        tgt_t = (tgt_x, y0, 1.4 + 0.7 * u)
        return {
            "eye": eye_t,
            "tgt": tgt_t,
            "hop_exp": 14.5 + 0.5 * u,
            "nested_prog": _clamp01((t_s - 9.0) / 6.0),
            "hop_mirror": 0.0,
            "hop_k13": 0.0,
            "a_nested": 0.88,
            "a_pencil": 0.85 * (1.0 - 0.60 * u),
            "a_floor_gold": 0.90,
            "a_floor_star": 0.16 * u,
            "title": "Not the Only Arch · Nested Golden Sub-Arches",
            "sub": "Hundreds of smaller golden sections arc inside the very same orbit 3265 line",
        }
    if t_s < 24.5:
        # Movement 3: Exact Mirror Symmetry — Twin left wing hops outward (L7 = 29)!
        u = _smoothstep((t_s - 16.5) / 8.0)
        az = math.radians(-42.0 + 52.0 * u)
        el = math.radians(22.0 + 3.0 * u)
        rad = 44.0 + 4.0 * u
        eye_t = (
            rad * math.cos(el) * math.sin(az),
            -rad * math.cos(el) * math.cos(az),
            rad * math.sin(el),
        )
        tgt_t = (14.8 * (1.0 - u), y0, 2.1 - 0.1 * u)
        return {
            "eye": eye_t,
            "tgt": tgt_t,
            "hop_exp": 15.0,
            "nested_prog": 1.0,
            "hop_mirror": 14.6 * _clamp01((t_s - 16.8) / 6.8),
            "hop_k13": 0.0,
            "a_nested": 0.88,
            "a_pencil": 0.34 + 0.32 * u,
            "a_floor_gold": 0.95,
            "a_floor_star": 0.22 + 0.20 * u,
            "title": "Exact Mirror Symmetry · Twin Lucas-29 Wings",
            "sub": "Both k = 14 wings span exact L₇ = 29 symmetrically across x = 0",
        }
    if t_s < 33.0:
        # Movement 4: "And the Others" — 32 cyan k=13 cathedrals hop outward!
        u = _smoothstep((t_s - 24.5) / 8.5)
        az = math.radians(10.0 + 30.0 * u)
        el = math.radians(25.0 + 4.5 * u)
        rad = 48.0 + 5.0 * u
        eye_t = (
            rad * math.cos(el) * math.sin(az),
            -rad * math.cos(el) * math.cos(az),
            rad * math.sin(el),
        )
        tgt_t = (0.0, 0.5, 2.1)
        return {
            "eye": eye_t,
            "tgt": tgt_t,
            "hop_exp": 15.0,
            "nested_prog": 1.0,
            "hop_mirror": 15.0,
            "hop_k13": 13.6 * _clamp01((t_s - 24.8) / 6.8),
            "a_nested": 0.85,
            "a_pencil": 0.65,
            "a_floor_gold": 0.82,
            "a_floor_star": 0.42 + 0.45 * u,
            "title": "And the Others · 36 Record Cathedrals (k ≥ 13)",
            "sub": (
                "32 cyan k = 13 arcades hop outward around twin gold k = 14 vaults "
                "above the ±7.761° star"
            ),
        }
    # Movement 5: Grand Cathedral Vista (iconic hold & hero frame at t = 35.5s)
    u = _smoothstep((t_s - 33.0) / 7.0)
    az = math.radians(26.0 - 12.0 * u)
    el = math.radians(31.0 - 2.5 * u)
    rad = 62.0 - 4.0 * u
    eye_t = (
        rad * math.cos(el) * math.sin(az),
        -rad * math.cos(el) * math.cos(az),
        rad * math.sin(el),
    )
    tgt_t = (0.0, 0.5, 2.0)
    return {
        "eye": eye_t,
        "tgt": tgt_t,
        "hop_exp": 15.0,
        "nested_prog": 1.0,
        "hop_mirror": 15.0,
        "hop_k13": 14.0,
        "a_nested": 0.85,
        "a_pencil": 0.86,
        "a_floor_gold": 1.35,
        "a_floor_star": 1.25,
        "title": "GEOMETOR · LEVEL 3  —  The 3D Golden Cathedral",
        "sub": "Twin k = 14 Lucas-29 vaults  ·  32 k = 13 arcades  ·  46.5M golden sections below",
    }


def _render_frame(scene: dict[str, object], state: dict[str, object]) -> Image.Image:
    """Render one crisp 2560x1440 frame with HDR floor, mirror reflections & stained glass."""
    w, h = W_OUT, H_OUT
    eye_t: tuple[float, float, float] = state["eye"]  # type: ignore[assignment]
    tgt_t: tuple[float, float, float] = state["tgt"]  # type: ignore[assignment]
    eye, right, up, fwd = _build_camera(eye_t, tgt_t)
    focal = (h * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))

    y0 = float(scene["y0"])  # type: ignore[arg-type]
    exp_x: list[float] = scene["exp_x"]  # type: ignore[assignment]
    con_out_x: list[float] = scene["con_out_x"]  # type: ignore[assignment]
    nested_arches: list[tuple[tuple[float, float], tuple[float, float], float]] = (
        scene["nested_arches"]  # type: ignore[assignment]
    )
    k13_ladders: list[list[tuple[tuple[float, float], tuple[float, float]]]] = (
        scene["k13_ladders"]  # type: ignore[assignment]
    )
    d_rays: list[tuple[tuple[float, float], tuple[float, float]]] = (
        scene["d_rays"]  # type: ignore[assignment]
    )
    f_pts: np.ndarray = scene["floor_pts"]  # type: ignore[assignment]
    motes: np.ndarray = scene["motes"]  # type: ignore[assignment]

    hop_exp = float(state["hop_exp"])  # type: ignore[arg-type]
    nested_prog = float(state["nested_prog"])  # type: ignore[arg-type]
    hop_mirror = float(state["hop_mirror"])  # type: ignore[arg-type]
    hop_k13 = float(state["hop_k13"])  # type: ignore[arg-type]
    a_nested = float(state["a_nested"])  # type: ignore[arg-type]
    a_pencil = float(state["a_pencil"])  # type: ignore[arg-type]
    a_floor_gold = float(state["a_floor_gold"])  # type: ignore[arg-type]
    a_floor_star = float(state["a_floor_star"])  # type: ignore[arg-type]

    # 1. Atmospheric sky + perspective-projected glowing HDR floor (z = 0)
    canvas = _render_background_and_floor(
        scene, eye, right, up, fwd,
        a_floor_gold=a_floor_gold, a_floor_star=a_floor_star, w=w, h=h,
    )

    # 2. Vectorized crisp golden floor dust points & gentle 3D floating motes
    c_arr = np.asarray(canvas, dtype=np.uint8).copy()
    for pts_3d, add_rgb in ((f_pts, (148, 104, 34)), (motes, (220, 195, 130))):
        rel_f = pts_3d - eye
        zc = rel_f @ fwd
        vis = zc > NEAR
        if np.any(vis):
            rv = rel_f[vis]
            zv = zc[vis]
            sx_f = w * 0.5 + ((rv @ right) / zv) * focal
            sy_f = h * 0.5 - ((rv @ up) / zv) * focal
            in_scr = (sx_f >= 1) & (sx_f < w - 1) & (sy_f >= 1) & (sy_f < h - 1)
            sx_v = sx_f[in_scr].astype(np.int32)
            sy_v = sy_f[in_scr].astype(np.int32)
            c_arr[sy_v, sx_v, 0] = np.clip(
                c_arr[sy_v, sx_v, 0].astype(np.int32) + add_rgb[0], 0, 255
            )
            c_arr[sy_v, sx_v, 1] = np.clip(
                c_arr[sy_v, sx_v, 1].astype(np.int32) + add_rgb[1], 0, 255
            )
            c_arr[sy_v, sx_v, 2] = np.clip(
                c_arr[sy_v, sx_v, 2].astype(np.int32) + add_rgb[2], 0, 255
            )
            if pts_3d is motes:
                c_arr[sy_v, sx_v + 1, 0] = np.clip(
                    c_arr[sy_v, sx_v + 1, 0].astype(np.int32) + 90, 0, 255
                )
                c_arr[sy_v, sx_v + 1, 1] = np.clip(
                    c_arr[sy_v, sx_v + 1, 1].astype(np.int32) + 80, 0, 255
                )
                c_arr[sy_v + 1, sx_v, 0] = np.clip(
                    c_arr[sy_v + 1, sx_v, 0].astype(np.int32) + 90, 0, 255
                )
    canvas = Image.fromarray(c_arr, mode="RGB")
    od = ImageDraw.Draw(canvas, "RGBA")

    # 3. Ground radial rings, axes & Level-1 Vesica on z = 0
    ang_r = np.linspace(0.0, 2.0 * math.pi, 97)
    for rr, col in (
        (5.0, (44, 62, 88, 110)),
        (10.0, (44, 62, 88, 105)),
        (20.0, (40, 56, 80, 95)),
        (29.2254, (255, 209, 102, 112)),
        (40.0, (28, 40, 58, 80)),
    ):
        ring_w = np.stack([rr * np.cos(ang_r), rr * np.sin(ang_r), np.zeros_like(ang_r)], axis=-1)
        poly = _project_polyline(ring_w, eye, right, up, fwd, focal, w, h)
        if len(poly) >= 2:
            od.line(poly, fill=col, width=2)

    for p_a, p_b, col, lw in (
        ((-42.0, 0.0, 0.0), (42.0, 0.0, 0.0), (42, 60, 86, 120), 2),
        ((0.0, -42.0, 0.0), (0.0, 42.0, 0.0), (76, 201, 240, 175), 3),
        ((-40.0, y0, 0.0), (40.0, y0, 0.0), (139, 233, 253, 205), 3),
    ):
        seg = _project_polyline(np.asarray([p_a, p_b]), eye, right, up, fwd, focal, w, h)
        if len(seg) >= 2:
            od.line(seg, fill=col, width=lw)

    for gx_v in (-0.5, 0.5):
        vw = np.stack([gx_v + np.cos(ang_r), np.sin(ang_r), np.zeros_like(ang_r)], axis=-1)
        poly = _project_polyline(vw, eye, right, up, fwd, focal, w, h)
        if len(poly) >= 2:
            od.line(poly, fill=(255, 77, 255, 225), width=3)

    # Flat 2D golden baseline P0 -> P14 on z = 0 (seamless visual handoff from Act 6!)
    for m in range(len(exp_x) - 1):
        seg_b = _project_polyline(
            np.asarray([(exp_x[m], y0, 0.0), (exp_x[m + 1], y0, 0.0)]),
            eye, right, up, fwd, focal, w, h,
        )
        if len(seg_b) >= 2:
            bc = (255, 214, 108, 240) if m % 2 == 0 else (247, 134, 18, 240)
            od.line(seg_b, fill=bc, width=6)
    for xv_f in exp_x:
        pt_f = _project_polyline(np.asarray([(xv_f, y0, 0.0)]), eye, right, up, fwd, focal, w, h)
        if len(pt_f) == 1:
            fx, fy = pt_f[0]
            if -12 <= fx <= w + 12 and -12 <= fy <= h + 12:
                od.ellipse([fx - 5, fy - 5, fx + 5, fy + 5], fill=(255, 248, 228, 245))

    if a_pencil > 0.02:
        for pa, pb in d_rays:
            seg = _project_polyline(
                np.asarray([(pa[0], pa[1], 0.0), (pb[0], pb[1], 0.0)]),
                eye, right, up, fwd, focal, w, h,
            )
            if len(seg) >= 2:
                od.line(seg, fill=(0, 245, 212, int(215 * a_pencil)), width=3)

    # 4. Build upper stroked arches (z > 0) AND inverted obsidian mirror reflections (z < 0)!
    # Tuple: (depth, pts_3d, rim_rgba, fill_alpha, rim_width, is_primary, active_tip)
    reflections: list[tuple[float, np.ndarray, tuple[int, int, int, int], int, int]] = []
    arches: list[tuple[float, np.ndarray, tuple[int, int, int, int], int, int, bool, bool]] = []

    if hop_k13 > 0.01:
        for ladder in k13_ladders:
            for m, (p0, p1) in enumerate(ladder):
                pm = _clamp01(hop_k13 - m)
                if pm <= 0.005:
                    continue
                fill_p = _clamp01((hop_k13 - (m + 1.0)) / 0.55) if pm >= 0.99 else 0.0
                a_mod = _arch_pts_3d(p0, p1, n_seg=22, arc_progress=pm)
                mid = a_mod[len(a_mod) // 2]
                depth = float(np.dot(mid - eye, mid - eye))
                arches.append(
                    (
                        depth,
                        a_mod,
                        (76, 201, 240, 172),
                        int(14 * fill_p),
                        2,
                        False,
                        0.01 < pm < 0.99,
                    )
                )
                a_ref = a_mod.copy()
                a_ref[:, 2] *= -0.78
                reflections.append(
                    (depth, a_ref, (54, 150, 195, 44), int(5 * fill_p), 1)
                )

    if a_nested > 0.02 and nested_prog > 0.01:
        # Reveal hundreds of nested sub-arches inside orbit 3265 AFTER primary vaults hop!
        x_lo, x_hi = exp_x[0], exp_x[-1]
        for p_in, p_out, _span in nested_arches:
            u_in = max(0.0, (p_in[0] - x_lo) / max(x_hi - x_lo, 1e-6))
            t_start = 0.72 * (u_in ** 0.35)
            pn = _clamp01((nested_prog - t_start) / 0.28)
            if pn <= 0.01:
                continue
            a_mod = _arch_pts_3d(p_in, p_out, n_seg=24, arc_progress=pn)
            mid = a_mod[len(a_mod) // 2]
            depth = float(np.dot(mid - eye, mid - eye))
            arches.append(
                (
                    depth,
                    a_mod,
                    (247, 134, 16, int(78 * a_nested)),
                    int(5 * a_nested) if pn >= 0.99 else 0,
                    2,
                    False,
                    0.02 < pn < 0.98,
                )
            )

    # Expanding right wing k=14 colonnade: strict point-to-point hop P0 -> P14!
    for m in range(len(exp_x) - 1):
        pm = _clamp01(hop_exp - m)
        if pm <= 0.005:
            continue
        fill_p = _clamp01((hop_exp - (m + 1.0)) / 0.55) if pm >= 0.99 else 0.0
        arch = _arch_pts_3d((exp_x[m], y0), (exp_x[m + 1], y0), n_seg=46, arc_progress=pm)
        mid = arch[len(arch) // 2]
        depth = float(np.dot(mid - eye, mid - eye))
        base_c = (255, 218, 118) if m % 2 == 0 else (247, 138, 18)
        arches.append(
            (depth, arch, (*base_c, 255), int(50 * fill_p), 6, True, 0.01 < pm < 0.99)
        )
        a_ref = arch.copy()
        a_ref[:, 2] *= -0.82
        reflections.append((depth, a_ref, (*base_c, 68), int(14 * fill_p), 4))

    # Mirror contracting left wing k=14 colonnade: hops symmetrically outward from center!
    if hop_mirror > 0.01:
        for m in range(len(con_out_x) - 1):
            pm = _clamp01(hop_mirror - m)
            if pm <= 0.005:
                continue
            fill_p = _clamp01((hop_mirror - (m + 1.0)) / 0.55) if pm >= 0.99 else 0.0
            arch = _arch_pts_3d(
                (con_out_x[m], y0), (con_out_x[m + 1], y0), n_seg=46, arc_progress=pm
            )
            mid = arch[len(arch) // 2]
            depth = float(np.dot(mid - eye, mid - eye))
            base_c = (255, 218, 118) if m % 2 == 0 else (247, 138, 18)
            arches.append(
                (depth, arch, (*base_c, 255), int(50 * fill_p), 6, True, 0.01 < pm < 0.99)
            )
            a_ref = arch.copy()
            a_ref[:, 2] *= -0.82
            reflections.append((depth, a_ref, (*base_c, 68), int(14 * fill_p), 4))

    # Pass A: Draw faint mirror reflections underneath z = 0 first
    reflections.sort(key=lambda item: item[0], reverse=True)
    for _depth, arch, rim_col, fill_a, rw in reflections:
        poly = _project_polyline(arch, eye, right, up, fwd, focal, w, h)
        if len(poly) >= 2:
            if fill_a > 0 and len(poly) >= 3:
                od.polygon(poly, fill=(rim_col[0], rim_col[1], rim_col[2], fill_a))
            od.line(poly, fill=rim_col, width=rw, joint="curve")

    # Pass B: Draw luminous stained-glass arches above z = 0 (back-to-front painter sort)
    arches.sort(key=lambda item: item[0], reverse=True)
    for _depth, arch, rim_col, fill_a, rw, is_primary, active_tip in arches:
        poly = _project_polyline(arch, eye, right, up, fwd, focal, w, h)
        if len(poly) < 2:
            continue
        if fill_a > 0 and len(poly) >= 3:
            od.polygon(poly, fill=(rim_col[0], rim_col[1], rim_col[2], fill_a))
        if is_primary:
            od.line(
                poly,
                fill=(rim_col[0], rim_col[1], rim_col[2], int(rim_col[3] * 0.34)),
                width=rw + 6,
                joint="curve",
            )
            od.line(poly, fill=rim_col, width=rw, joint="curve")
            od.line(
                poly,
                fill=(255, 248, 224, int(rim_col[3] * 0.85)),
                width=max(2, rw // 3),
                joint="curve",
            )
            rf = 7
            end_pts = (poly[0],) if active_tip else (poly[0], poly[-1])
            for px_f, py_f in end_pts:
                if -12 <= px_f <= w + 12 and -12 <= py_f <= h + 12:
                    od.ellipse(
                        [px_f - rf, py_f - rf, px_f + rf, py_f + rf],
                        fill=(255, 248, 224, rim_col[3]),
                    )
        else:
            od.line(poly, fill=rim_col, width=rw, joint="curve")
        if active_tip:
            tx_t, ty_t = poly[-1]
            if -24 <= tx_t <= w + 24 and -24 <= ty_t <= h + 24:
                r_halo = 18 if is_primary else 10
                r_core = 8 if is_primary else 4
                od.ellipse(
                    [tx_t - r_halo, ty_t - r_halo, tx_t + r_halo, ty_t + r_halo],
                    fill=(rim_col[0], rim_col[1], rim_col[2], 105),
                )
                od.ellipse(
                    [tx_t - r_core, ty_t - r_core, tx_t + r_core, ty_t + r_core],
                    fill=(255, 250, 232, 255),
                )

    # 5. Museum-grade lower-left HUD scrim
    hud_title = str(state["title"])
    hud_sub = str(state["sub"])
    if hud_title:
        f_t = _load_font(36, bold=True)
        f_s = _load_font(24, bold=False)
        tw = max(od.textlength(hud_title, font=f_t), od.textlength(hud_sub, font=f_s))
        pad_x = 46
        by0 = h - 134
        by1 = h - 42
        od.rectangle([pad_x, by0, pad_x + int(tw) + 54, by1], fill=(5, 7, 12, 186))
        od.rectangle([pad_x, by0, pad_x + 6, by1], fill=(255, 209, 102, 240))
        od.text((pad_x + 26, by0 + 14), hud_title, fill=(248, 249, 250, 242), font=f_t)
        od.text((pad_x + 26, by0 + 56), hud_sub, fill=(255, 209, 102, 232), font=f_s)

    return canvas


def _synthesize_soundscape(wav_path: Path, duration_s: float = DURATION_S) -> Path:
    """Synthesize a warm 48 kHz stereo golden-harmonic pad with crystalline arch chimes."""
    sr = 48000
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    phi = (1.0 + math.sqrt(5.0)) / 2.0

    # Deep resonant drone pad (D2, A2, D3, F#3, golden shimmer)
    freqs_l = [73.42, 110.00, 146.83, 185.00, 146.83 * phi]
    freqs_r = [73.49, 110.08, 146.92, 185.15, 146.83 * phi * 1.0012]
    amps = [0.22, 0.16, 0.11, 0.055, 0.045]

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    breath = 0.78 + 0.22 * np.sin(2.0 * math.pi * 0.075 * t - 0.5)
    for fl, fr, am in zip(freqs_l, freqs_r, amps, strict=True):
        left += am * np.sin(2.0 * math.pi * fl * t)
        right += am * np.sin(2.0 * math.pi * fr * t)
    left *= breath
    right *= breath

    # Soft golden-ratio crystalline chimes timed to major visual beats
    chime_events = [
        (0.4, 293.66, 0.12, 3.2),
        (1.6, 369.99, 0.10, 3.0),
        (2.9, 440.00, 0.11, 3.0),
        (4.2, 587.33, 0.10, 3.2),
        (5.6, 739.99, 0.085, 3.4),
        (8.4, 440.00 * phi, 0.085, 4.2),
        (12.0, 587.33, 0.09, 4.0),
        (17.4, 293.66, 0.13, 4.8),
        (19.0, 440.00, 0.11, 4.5),
        (21.2, 587.33, 0.11, 4.6),
        (25.4, 369.99, 0.12, 5.2),
        (27.2, 554.37, 0.095, 5.0),
        (29.2, 739.99, 0.095, 5.0),
        (33.2, 293.66, 0.13, 6.2),
        (33.5, 440.00, 0.10, 6.2),
        (33.8, 587.33, 0.09, 6.0),
        (34.2, 880.00, 0.065, 5.8),
    ]
    for idx, (t0_c, freq, amp, decay) in enumerate(chime_events):
        i0 = int(t0_c * sr)
        if i0 >= n:
            continue
        dt = t[i0:] - t0_c
        env = (1.0 - np.exp(-dt * 42.0)) * np.exp(-dt / (decay * 0.42))
        tone = amp * env * (
            np.sin(2.0 * math.pi * freq * dt)
            + 0.22 * np.sin(2.0 * math.pi * freq * 2.0 * dt) * np.exp(-dt * 0.8)
        )
        pan = 0.5 + 0.28 * math.sin(idx * 1.15)
        left[i0:] += tone * math.sqrt(1.0 - pan)
        right[i0:] += tone * math.sqrt(pan)

    # Smooth fade-in (2.5s) and fade-out (3.5s)
    fade_in = int(2.5 * sr)
    fade_out = int(3.5 * sr)
    env_master = np.ones(n, dtype=np.float64)
    env_master[:fade_in] = np.sin(np.linspace(0.0, math.pi * 0.5, fade_in)) ** 2
    env_master[-fade_out:] = np.cos(np.linspace(0.0, math.pi * 0.5, fade_out)) ** 2
    left *= env_master
    right *= env_master

    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    gain = (10.0 ** (-3.0 / 20.0)) / peak
    stereo = np.stack([left * gain, right * gain], axis=-1)
    pcm = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype(np.int16)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return wav_path


def _init_worker(scene: dict[str, object]) -> None:
    global _WORKER_SCENE
    _WORKER_SCENE = scene


def _worker_render(fidx: int) -> bytes:
    t_s = fidx / FPS
    state = _camera_state(t_s)
    frm = _render_frame(_WORKER_SCENE, state)
    return frm.tobytes()


def _save_contact_sheet(frames: list[tuple[float, Image.Image]], out_path: Path) -> None:
    tw, th = 640, 360
    pad = 12
    sheet = Image.new("RGB", (3 * tw + 4 * pad, 2 * th + 3 * pad), (5, 7, 12))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(16, bold=True)
    for idx, (t_s, frm) in enumerate(frames[:6]):
        row, col = divmod(idx, 3)
        px = pad + col * (tw + pad)
        py = pad + row * (th + pad)
        sheet.paste(frm.resize((tw, th), Image.Resampling.LANCZOS), (px, py))
        draw.rectangle([px + 10, py + 8, px + 118, py + 34], fill=(5, 7, 12))
        draw.text((px + 18, py + 12), f"t = {t_s:4.1f}s", fill=(255, 209, 102), font=font)
    sheet.save(out_path)


def main() -> None:
    """Render 40s native 2560x1440 3D Cathedral showcase, hero still, audio & contact sheet."""
    t0 = time.perf_counter()
    scene = _load_scene()
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "cathedral_3d_wow_1440p.mp4"
    wav_path = out_dir / "cathedral_3d_wow_audio.wav"
    contact_path = out_dir / "cathedral_3d_wow_contact.png"
    hero_path = _REPO / "docsrc" / "_static" / "l3_wonders" / "l3_3d_cathedral_hero.png"
    hero_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Synthesize stereo golden-harmonic soundscape
    _synthesize_soundscape(wav_path, DURATION_S)
    print(f"Synthesized 40s stereo soundscape in {time.perf_counter() - t0:.1f}s -> {wav_path}")

    # 2. Save upgraded 2560x1440 hero still (t = 35.5s grand cathedral vista)
    hero_state = _camera_state(35.5)
    hero_img = _render_frame(scene, hero_state)
    hero_img.save(hero_path)
    print(f"Saved upgraded 2560x1440 hero still -> {hero_path}")

    # 3. Render 1200 frames in parallel across available CPUs and stream to clean FFmpeg
    n_workers = min(8, len(os.sched_getaffinity(0)))
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W_OUT}x{H_OUT}", "-r", str(FPS),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    contact_idx = {15, 135, 360, 615, 840, 1065}
    contact_frames: list[tuple[float, Image.Image]] = []

    with Pool(processes=n_workers, initializer=_init_worker, initargs=(scene,)) as pool:
        for fidx, raw in enumerate(pool.imap(_worker_render, range(N_FRAMES), chunksize=4)):
            proc.stdin.write(raw)
            if fidx in contact_idx:
                contact_frames.append(
                    (fidx / FPS, Image.frombytes("RGB", (W_OUT, H_OUT), raw))
                )
            if (fidx + 1) % 240 == 0 or fidx == N_FRAMES - 1:
                elapsed = time.perf_counter() - t0
                print(
                    f"  frame {fidx + 1:4d}/{N_FRAMES} ({100.0 * (fidx + 1) / N_FRAMES:5.1f}%) "
                    f"elapsed {elapsed:5.1f}s",
                    flush=True,
                )

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed (rc={rc}): {stderr[-600:]}")

    _save_contact_sheet(contact_frames, contact_path)
    print(f"DONE: 1440p 3D Cathedral Showcase in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
