"""Render 3D Perpendicular Golden-Arch Cathedral fly-through (20s MP4 + 2560x1440 hero still)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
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

W_VID, H_VID = 1280, 720
W_HERO, H_HERO = 2560, 1440
FPS = 30
DURATION_S = 20.0
N_FRAMES = int(FPS * DURATION_S)
NEAR = 0.02
FOV_DEG = 46.0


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
    """Return ``(eye, right, up, forward)`` orthonormal basis with world-up ``+Z``."""
    e = np.asarray(eye, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - e
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-9:
        fwd = np.array([1.0, 0.0, 0.0])
    else:
        fwd /= fn
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= rn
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
    z_scale: float = 1.0,
) -> np.ndarray:
    """Return ``(n_seg+1, 3)`` vertices of a vertical semicircle rising perpendicular to z=0."""
    x0, y0 = p0
    x1, y1 = p1
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    dx, dy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    r = math.hypot(dx, dy)
    ang = np.linspace(math.pi, 0.0, n_seg + 1)
    ca = np.cos(ang)
    sa = np.sin(ang)
    return np.stack([mx + dx * ca, my + dy * ca, (r * z_scale) * sa], axis=-1)


def _load_3d_scene() -> dict[str, object]:
    """Load real Level 3 k=14 twin colonnades, nested sub-arches, k=13 arcades, and star floor."""
    base = _REPO / "runs" / "runpod_l3_waves"
    sec_dir = base / "sections"
    pr = json.loads((base / "progressive_ranges_summary.json").read_text(encoding="utf-8"))
    raw = json.loads((_REPO / "runs" / "l3_structures.json").read_text(encoding="utf-8"))
    _ = raw

    # Orbit 3265 twin k=14 ladders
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
    id_list = list(l2_xy.keys())
    arr = np.asarray(list(l2_xy.values()), dtype=np.float64)
    d_xy = l2_xy["D"]
    d_rays: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for p_ord in (5, 6, 7, 8):
        tx_p = exp_x[p_ord]
        dx, dy = tx_p - d_xy[0], y0 - d_xy[1]
        d_rays.append(
            ((d_xy[0] - dx * 0.6, d_xy[1] - dy * 0.6), (d_xy[0] + dx * 2.2, d_xy[1] + dy * 2.2))
        )
    _ = (id_list, arr)

    # Nested smaller sub-arches along orbit 3265 inside x in [0.2, 29.3] (real golden triples!)
    nested_arches: list[tuple[np.ndarray, float]] = []
    rng = np.random.default_rng(7)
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
            if 0.025 <= span <= 5.2:
                nested_arches.append((_arch_pts_3d((xa, y0), (xb, y0), n_seg=24), span))

    # Full 32 D2-expanded k=13 cyan cathedral arcades (erecting every segment perpendicular!)
    k13_arches: list[np.ndarray] = []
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
            for m in range(len(xs_seg) - 1):
                p0 = (fx * xs_seg[m], fy * ys_seg[m])
                p1 = (fx * xs_seg[m + 1], fy * ys_seg[m + 1])
                k13_arches.append(_arch_pts_3d(p0, p1, n_seg=22))

    # Sample ~32,000 real golden floor star points (z = 0) across r <= 42
    floor_x: list[np.ndarray] = []
    floor_y: list[np.ndarray] = []
    for p in sorted(sec_dir.glob("orbit_*.npz"))[::14]:
        with np.load(p) as dat:
            tri_f = dat["triples"]
            if len(tri_f) == 0:
                continue
            fx_raw = dat["pt_x"]
            fy_raw = dat["pt_y"]
        rad = np.hypot(fx_raw, fy_raw)
        ok = rad <= 42.0
        idx_ok = np.flatnonzero(ok)
        if len(idx_ok) > 36:
            idx_ok = idx_ok[:: max(1, len(idx_ok) // 36)]
        for sx_f, sy_f in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            floor_x.append(sx_f * fx_raw[idx_ok])
            floor_y.append(sy_f * fy_raw[idx_ok])
    f_pts = np.stack(
        [np.concatenate(floor_x), np.concatenate(floor_y), np.zeros(sum(len(a) for a in floor_x))],
        axis=-1,
    )
    if len(f_pts) > 32000:
        sel = rng.choice(len(f_pts), size=32000, replace=False)
        f_pts = f_pts[sel]

    return {
        "exp_x": exp_x,
        "con_x": con_x,
        "y0": y0,
        "d_xy": d_xy,
        "d_rays": d_rays,
        "nested_arches": nested_arches,
        "k13_arches": k13_arches,
        "floor_pts": f_pts,
    }


def _render_frame(
    scene: dict[str, object],
    eye_t: tuple[float, float, float],
    target_t: tuple[float, float, float],
    w: int,
    h: int,
    *,
    a_mirror: float,
    a_k13: float,
    a_nested: float,
    a_pencil: float,
    z_scale_k13: float,
    hud_title: str = "",
    hud_sub: str = "",
) -> Image.Image:
    """Render one crisp perspective 3D cathedral frame via painter's depth sorting."""
    eye, right, up, fwd = _build_camera(eye_t, target_t)
    focal = (h * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))
    y0: float = float(scene["y0"])  # type: ignore[arg-type]
    exp_x: list[float] = scene["exp_x"]  # type: ignore[assignment]
    con_x: list[float] = scene["con_x"]  # type: ignore[assignment]
    nested_arches: list[tuple[np.ndarray, float]] = scene["nested_arches"]  # type: ignore[assignment]
    k13_arches: list[np.ndarray] = scene["k13_arches"]  # type: ignore[assignment]
    d_rays: list[tuple[tuple[float, float], tuple[float, float]]] = scene["d_rays"]  # type: ignore[assignment]
    f_pts: np.ndarray = scene["floor_pts"]  # type: ignore[assignment]

    canvas = Image.new("RGB", (w, h), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")

    # 1. Ground radial rings (r = 5, 10, 20, 29.23, 40) & axes on z=0
    ang_r = np.linspace(0.0, 2.0 * math.pi, 97)
    for rr, col in (
        (5.0, (30, 42, 60, 120)),
        (10.0, (30, 42, 60, 120)),
        (20.0, (30, 42, 60, 110)),
        (29.2254, (255, 209, 102, 90)),
        (40.0, (24, 34, 48, 95)),
    ):
        ring_w = np.stack([rr * np.cos(ang_r), rr * np.sin(ang_r), np.zeros_like(ang_r)], axis=-1)
        poly = _project_polyline(ring_w, eye, right, up, fwd, focal, w, h)
        if len(poly) >= 2:
            od.line(poly, fill=col, width=max(1, w // 1200))

    # Ground x=0 reflection plane axis and y=y0 carrier line
    for p_a, p_b, col, lw in (
        ((-42.0, 0.0, 0.0), (42.0, 0.0, 0.0), (35, 50, 72, 130), 1),
        ((0.0, -42.0, 0.0), (0.0, 42.0, 0.0), (76, 201, 240, 155), max(1, w // 900)),
        ((-40.0, y0, 0.0), (40.0, y0, 0.0), (139, 233, 253, 185), max(2, w // 760)),
    ):
        seg = _project_polyline(np.asarray([p_a, p_b]), eye, right, up, fwd, focal, w, h)
        if len(seg) >= 2:
            od.line(seg, fill=col, width=lw)

    # 2. Vectorized golden floor starfield (z = 0)
    rel_f = f_pts - eye
    zc = rel_f @ fwd
    vis = zc > NEAR
    if np.any(vis):
        rv = rel_f[vis]
        zv = zc[vis]
        xv = rv @ right
        yv = rv @ up
        sx_f = w * 0.5 + (xv / zv) * focal
        sy_f = h * 0.5 - (yv / zv) * focal
        in_scr = (sx_f >= 0) & (sx_f < w) & (sy_f >= 0) & (sy_f < h)
        sx_v = sx_f[in_scr].astype(np.int32)
        sy_v = sy_f[in_scr].astype(np.int32)
        # Fast direct pixel splat on base canvas for 32k crisp golden dust stars
        c_arr = np.asarray(canvas, dtype=np.uint8).copy()
        c_arr[sy_v, sx_v, 0] = np.clip(c_arr[sy_v, sx_v, 0].astype(np.int32) + 175, 0, 255)
        c_arr[sy_v, sx_v, 1] = np.clip(c_arr[sy_v, sx_v, 1].astype(np.int32) + 125, 0, 255)
        c_arr[sy_v, sx_v, 2] = np.clip(c_arr[sy_v, sx_v, 2].astype(np.int32) + 42, 0, 255)
        canvas = Image.fromarray(c_arr, mode="RGB")
        od = ImageDraw.Draw(canvas, "RGBA")

    # 3. Level-1 Vesica on floor (magenta)
    for gx in (-0.5, 0.5):
        vw = np.stack([gx + np.cos(ang_r), np.sin(ang_r), np.zeros_like(ang_r)], axis=-1)
        poly = _project_polyline(vw, eye, right, up, fwd, focal, w, h)
        if len(poly) >= 2:
            od.line(poly, fill=(255, 77, 255, 215), width=max(2, w // 700))

    # 4. Bright teal 4-ray pencil from D on floor z=0
    if a_pencil > 0.02:
        for pa, pb in d_rays:
            seg = _project_polyline(
                np.asarray([(pa[0], pa[1], 0.0), (pb[0], pb[1], 0.0)]),
                eye, right, up, fwd, focal, w, h,
            )
            if len(seg) >= 2:
                od.line(seg, fill=(0, 245, 212, int(215 * a_pencil)), width=max(2, w // 720))

    # 5. Collect ALL perpendicular 3D arches & painter-sort back-to-front by distance!
    draw_items: list[tuple[float, np.ndarray, tuple[int, int, int, int], int, int]] = []
    # Tuple: (depth, pts_3d, rim_rgba, fill_alpha, rim_width)

    if a_k13 > 0.02 and z_scale_k13 > 0.01:
        for arch in k13_arches:
            a_mod = arch.copy()
            a_mod[:, 2] *= z_scale_k13
            mid = a_mod[len(a_mod) // 2]
            depth = float(np.dot(mid - eye, mid - eye))
            draw_items.append(
                (depth, a_mod, (76, 201, 240, int(155 * a_k13)), int(14 * a_k13), max(1, w // 960))
            )

    if a_nested > 0.02:
        for arch, _span in nested_arches:
            mid = arch[len(arch) // 2]
            depth = float(np.dot(mid - eye, mid - eye))
            draw_items.append(
                (
                    depth,
                    arch,
                    (247, 127, 0, int(115 * a_nested)),
                    int(10 * a_nested),
                    max(1, w // 1100),
                )
            )

    # Expanding right wing k=14 golden colonnade
    for m in range(len(exp_x) - 1):
        arch = _arch_pts_3d((exp_x[m], y0), (exp_x[m + 1], y0), n_seg=42)
        mid = arch[len(arch) // 2]
        depth = float(np.dot(mid - eye, mid - eye))
        col = (255, 214, 110, 255) if m % 2 == 0 else (247, 138, 18, 255)
        draw_items.append((depth, arch, col, 48, max(2, w // 380)))

    # Mirror contracting left wing k=14 golden colonnade
    if a_mirror > 0.02:
        for m in range(len(con_x) - 1):
            local_p = _clamp01((a_mirror * 1.6) - ((13 - m) / 14.0) * 0.6)
            if local_p <= 0.01:
                continue
            arch = _arch_pts_3d((con_x[m], y0), (con_x[m + 1], y0), n_seg=42, z_scale=local_p)
            mid = arch[len(arch) // 2]
            depth = float(np.dot(mid - eye, mid - eye))
            base_c = (255, 214, 110) if m % 2 == 0 else (247, 138, 18)
            col = (*base_c, int(255 * local_p))
            draw_items.append((depth, arch, col, int(48 * local_p), max(2, w // 380)))

    draw_items.sort(key=lambda item: item[0], reverse=True)
    for _depth, arch, rim_col, fill_a, rw in draw_items:
        poly = _project_polyline(arch, eye, right, up, fwd, focal, w, h)
        if len(poly) >= 3:
            if fill_a > 0:
                od.polygon(poly, fill=(rim_col[0], rim_col[1], rim_col[2], fill_a))
            od.line(poly, fill=rim_col, width=rw, joint="curve")
            # Bright floor foot markers for primary k=14 arches
            if rw >= max(2, w // 420):
                rf = max(2, w // 320)
                for px_f, py_f in (poly[0], poly[-1]):
                    if -10 <= px_f <= w + 10 and -10 <= py_f <= h + 10:
                        od.ellipse(
                            [px_f - rf, py_f - rf, px_f + rf, py_f + rf],
                            fill=(255, 248, 224, rim_col[3]),
                        )

    # Quiet HUD overlay
    if hud_title:
        f_t = _load_font(max(18, w // 68), bold=True)
        f_s = _load_font(max(13, w // 96), bold=False)
        tw = max(od.textlength(hud_title, font=f_t), od.textlength(hud_sub, font=f_s))
        pad_x = max(22, w // 56)
        by0 = h - max(84, h // 10)
        by1 = h - max(20, h // 48)
        od.rectangle([pad_x, by0, pad_x + int(tw) + 42, by1], fill=(5, 7, 12, 182))
        od.rectangle([pad_x, by0, pad_x + 4, by1], fill=(255, 209, 102, 240))
        od.text((pad_x + 18, by0 + 10), hud_title, fill=(248, 249, 250, 240), font=f_t)
        od.text((pad_x + 18, by0 + max(34, h // 26)), hud_sub, fill=(255, 209, 102, 230), font=f_s)

    return canvas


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
        draw.rectangle([px + 10, py + 8, px + 114, py + 34], fill=(5, 7, 12))
        draw.text((px + 18, py + 12), f"t = {t_s:4.1f}s", fill=(255, 209, 102), font=font)
    sheet.save(out_path)


def main() -> None:
    """Render 20s 3D Cathedral MP4, 6-frame contact sheet, and 2560x1440 hero still."""
    t0 = time.perf_counter()
    scene = _load_3d_scene()
    y0: float = float(scene["y0"])  # type: ignore[arg-type]
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_f_3d_cathedral.mp4"
    contact_path = out_dir / "sample_f_3d_contact.png"
    hero_path = _REPO / "docsrc" / "_static" / "l3_wonders" / "l3_3d_cathedral_hero.png"
    hero_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Render razor-sharp native 2560x1440 hero still first!
    hero = _render_frame(
        scene,
        eye_t=(13.0, -48.0, 21.5),
        target_t=(0.0, 0.5, 2.2),
        w=W_HERO,
        h=H_HERO,
        a_mirror=1.0,
        a_k13=0.88,
        a_nested=0.92,
        a_pencil=0.95,
        z_scale_k13=1.0,
        hud_title="GEOMETOR Level 3 · 3D Golden Cathedral",
        hud_sub=(
            "Perpendicular golden arches: twin k=14 Lucas-29 vaults · "
            "32 k=13 arcades · nested sub-arches"
        ),
    )
    hero.save(hero_path)
    print(f"Rendered 2560x1440 hero still in {time.perf_counter() - t0:.1f}s -> {hero_path}")

    # 2. Stream 20s (600f @ 30fps) 1280x720 perspective fly-through to FFmpeg
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W_VID}x{H_VID}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    contact_idx = {25, 140, 260, 360, 460, 580}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(N_FRAMES):
        t_s = fidx / FPS
        if t_s < 5.0:
            # Beat 1: Low-altitude macro glide right beside smallest arches P0..P4!
            u = _smoothstep(t_s / 5.0)
            eye_t = (-0.08 + 0.36 * u, y0 - 0.62 - 0.34 * u, _log_lerp(0.18, 0.38, u))
            tgt_t = (0.50 + 0.55 * u, y0, 0.04 + 0.07 * u)
            a_mir, a_k13, a_nest, a_pen, z_k13 = 0.0, 0.0, 0.72, 0.90, 0.0
            ht = "Smallest Beginning Arches · P₀ – P₄"
            hs = "Perpendicular golden arches rising off the plane  (φ⁻⁸ … φ⁻⁵)"
        elif t_s < 12.0:
            # Beat 2: Pull back & fly along rising golden colonnade P0 -> P14!
            u = _smoothstep((t_s - 5.0) / 7.0)
            eye_t = (
                0.28 + (25.0 - 0.28) * u,
                (y0 - 0.96) + (-18.5 - (y0 - 0.96)) * u,
                _log_lerp(0.38, 8.8, u),
            )
            tgt_t = (1.20 + (15.5 - 1.20) * u, y0, 0.08 + 1.8 * u)
            a_mir, a_k13, a_nest, a_pen, z_k13 = 0.0, 0.0, 0.92, 0.85 * (1.0 - u), 0.0
            ht = "Rising Colonnade · P₀ → P₁₄"
            hs = "Nested sub-arches inside towering Lucas-29 vaults (×521 scale)"
        elif t_s < 16.0:
            # Beat 3: Sweeping orbit awakening exact mirror contracting wing on the left!
            u = _smoothstep((t_s - 12.0) / 4.0)
            az = math.radians(-38.0 + 48.0 * u)
            el = math.radians(24.0)
            rad = 44.0
            eye_t = (
                rad * math.cos(el) * math.sin(az),
                -rad * math.cos(el) * math.cos(az),
                rad * math.sin(el),
            )
            tgt_t = (15.5 * (1.0 - u), y0, 1.8)
            a_mir, a_k13, a_nest, a_pen, z_k13 = u, 0.0, 0.85, 0.45, 0.0
            ht = "Exact Mirror Symmetry · Both Wings"
            hs = "Twin k=14 colonnades spanning exact L₇ = 29 on either side of x = 0"
        else:
            # Beat 4: Full k >= 13 3D Cathedral City rises smoothly from z=0!
            u = _smoothstep((t_s - 16.0) / 4.0)
            az = math.radians(10.0 + 26.0 * u)
            el = math.radians(24.0 + 4.0 * u)
            rad = 44.0 + 4.0 * u
            eye_t = (
                rad * math.cos(el) * math.sin(az),
                -rad * math.cos(el) * math.cos(az),
                rad * math.sin(el),
            )
            tgt_t = (0.0, 0.5, 1.9)
            a_mir, a_k13, a_nest, a_pen, z_k13 = 1.0, u, 0.85, 0.60, u
            ht = "The 3D Golden Cathedral · k ≥ 13"
            hs = "32 cyan k=13 arcades intersect the twin white-gold k=14 vaults"

        frm = _render_frame(
            scene, eye_t, tgt_t, W_VID, H_VID,
            a_mirror=a_mir, a_k13=a_k13, a_nested=a_nest, a_pencil=a_pen, z_scale_k13=z_k13,
            hud_title=ht, hud_sub=hs,
        )
        if fidx in contact_idx:
            contact_frames.append((t_s, frm.copy()))
        proc.stdin.write(frm.tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed (rc={rc}): {stderr[-500:]}")

    _save_contact_sheet(contact_frames, contact_path)
    print(f"Sample F (3D Cathedral) done in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
