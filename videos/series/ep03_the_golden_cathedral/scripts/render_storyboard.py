"""Render Episode 3's 14 real 1280x720 storyboard keyframes + contact sheet.

Strictly single-process with BLAS thread capping before NumPy import.
Uses real exact geometry from ``build_level(2)``, ``common/range_mandala_3d.py``,
``runs/l3_structures_sigs.npz``, ``runs/runpod_l3_waves/sections/orbit_*.npz``,
and ``runs/runpod_l3_waves/all_tangent_rays.npz``.

Hard Episode 3 constraints:
  - ZERO arches in 2D (KF 02-06, 08, 09).
  - Strictly UNFILLED (fill=None) wireframe arches in 3D (KF 01, 07, 10).
  - Universal alpha = arcsin(phi^-3) ≈ 13.6546° white straight tangent rooflines.
  - KF 01 is 100% ZERO-TEXT full-bleed graphics.
  - Bottom 18% (y > 590 at 720p) strictly clear of overlays and labels.
  - All algebra typeset via MathJax; all point/element IDs in upright Explorer sans.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_EP_DIR = _HERE.parent
_SERIES_ROOT = _EP_DIR.parent
_COMMON_DIR = _SERIES_ROOT / "common"
_REPO_ROOT = _SERIES_ROOT.parents[1]
for _p in (str(_COMMON_DIR), str(_REPO_ROOT / "src")):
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
from series_common import save_contact_sheet_from_frames  # noqa: E402

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402

W, H = 1280, 720
OUT_DIR = _EP_DIR / "storyboard"
ALPHA_DEG = math.degrees(ALPHA_ROOF_RAD)
Y_3265 = math.sqrt(3.0) / (2.0 * PHI)
Y_1143 = -math.sqrt(15.0) * 0.5


# ---------------------------------------------------------------------------
# Fast HDR anti-aliased segment splatting (zero Gaussian blur)
# ---------------------------------------------------------------------------


def _splat_segments_hdr(
    buf: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    weights: np.ndarray,
    rgb: tuple[float, float, float],
    n_samples: int = 0,
) -> None:
    """Vectorized crisp line-segment accumulation into an ``(H, W, 3)`` float32 HDR buffer."""
    h, w, _ = buf.shape
    if len(x0) == 0:
        return
    # Clip loosely to viewport bounds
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
    x0 = x0[ok].astype(np.float32)
    y0 = y0[ok].astype(np.float32)
    x1 = x1[ok].astype(np.float32)
    y1 = y1[ok].astype(np.float32)
    wt = weights[ok].astype(np.float32)

    dx = x1 - x0
    dy = y1 - y0
    seg_len = np.hypot(dx, dy)
    if n_samples > 0:
        # Uniform sample count per batch
        steps = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
        px = x0[:, None] + dx[:, None] * steps[None, :]
        py = y0[:, None] + dy[:, None] * steps[None, :]
        ww = np.broadcast_to(wt[:, None], px.shape)
        px_f = px.ravel()
        py_f = py.ravel()
        ww_f = ww.ravel()
        inside = (px_f >= 0.0) & (px_f < w - 1) & (py_f >= 0.0) & (py_f < h - 1)
        if not np.any(inside):
            return
        xi = px_f[inside].astype(np.int32)
        yi = py_f[inside].astype(np.int32)
        fx = px_f[inside] - xi
        fy = py_f[inside] - yi
        wv = ww_f[inside]
        plane = np.zeros((h, w), dtype=np.float32)
        np.add.at(plane, (yi, xi), wv * (1.0 - fx) * (1.0 - fy))
        np.add.at(plane, (yi, xi + 1), wv * fx * (1.0 - fy))
        np.add.at(plane, (yi + 1, xi), wv * (1.0 - fx) * fy)
        np.add.at(plane, (yi + 1, xi + 1), wv * fx * fy)
        buf[..., 0] += plane * rgb[0]
        buf[..., 1] += plane * rgb[1]
        buf[..., 2] += plane * rgb[2]
        return

    # Adaptive per-segment clipping & chunked bilinear rasterization
    plane = np.zeros((h, w), dtype=np.float32)
    # Process in length buckets so short segments aren't oversampled and long ones stay solid
    edges = [0.0, 18.0, 64.0, 220.0, 640.0, 4000.0]
    for b_lo, b_hi in zip(edges[:-1], edges[1:]):
        m = (seg_len >= b_lo) & (seg_len < b_hi)
        if not np.any(m):
            continue
        bx0, by0 = x0[m], y0[m]
        bdx, bdy = dx[m], dy[m]
        bw = wt[m]
        ns = max(4, min(1400, int(math.ceil(min(b_hi, float(np.max(seg_len[m]))) * 1.15))))
        # Chunk to keep RAM low
        chunk = max(128, int(3_000_000 // ns))
        t_arr = np.linspace(0.0, 1.0, ns, dtype=np.float32)
        norm_step = float(np.max(seg_len[m])) / max(1, ns)
        for s in range(0, len(bx0), chunk):
            e = s + chunk
            px = bx0[s:e, None] + bdx[s:e, None] * t_arr[None, :]
            py = by0[s:e, None] + bdy[s:e, None] * t_arr[None, :]
            # Density compensation so brightness matches true line integral
            dens = (seg_len[m][s:e] / max(1, ns)) * bw[s:e] / max(0.35, norm_step)
            wv = np.broadcast_to(dens[:, None], px.shape)
            inside = (px >= 0.0) & (px < w - 1) & (py >= 0.0) & (py < h - 1)
            if not np.any(inside):
                continue
            xi = px[inside].astype(np.int32)
            yi = py[inside].astype(np.int32)
            fx = px[inside] - xi
            fy = py[inside] - yi
            w_in = wv[inside]
            np.add.at(plane, (yi, xi), w_in * (1.0 - fx) * (1.0 - fy))
            np.add.at(plane, (yi, xi + 1), w_in * fx * (1.0 - fy))
            np.add.at(plane, (yi + 1, xi), w_in * (1.0 - fx) * fy)
            np.add.at(plane, (yi + 1, xi + 1), w_in * fx * fy)
    buf[..., 0] += plane * rgb[0]
    buf[..., 1] += plane * rgb[1]
    buf[..., 2] += plane * rgb[2]


def _tonemap_hdr(buf: np.ndarray, exposure: float = 1.0, gamma: float = 0.88) -> Image.Image:
    """Log-tone-map an HDR float32 buffer cleanly onto obsidian void ``#05070c``."""
    scaled = np.maximum(0.0, buf) * float(exposure)
    mapped = np.log1p(scaled) / math.log1p(12.0)
    mapped = np.clip(mapped, 0.0, 1.0) ** gamma
    bg = np.array(BG_RGB, dtype=np.float32) / 255.0
    out = np.clip(bg[None, None, :] + mapped * (1.0 - bg[None, None, :]), 0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def _clip_ray_to_z_and_xy(
    p0: np.ndarray,
    p1: np.ndarray,
    cam: np.ndarray,
    fwd: np.ndarray,
    near: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clip 3D segments ``p0 -> p1`` against the camera near plane ``depth >= near``."""
    d0 = (p0 - cam[None, :]) @ fwd
    d1 = (p1 - cam[None, :]) @ fwd
    both_ok = (d0 >= near) & (d1 >= near)
    one_ok = ((d0 >= near) & (d1 < near)) | ((d0 < near) & (d1 >= near))
    keep = both_ok | one_ok
    if not np.any(keep):
        z = np.zeros((0, 3), dtype=np.float64)
        return z, z, keep
    q0 = p0[keep].copy()
    q1 = p1[keep].copy()
    dd0 = d0[keep]
    dd1 = d1[keep]
    c0 = dd0 < near
    if np.any(c0):
        t = (near - dd0[c0]) / np.maximum(1e-9, dd1[c0] - dd0[c0])
        q0[c0] = q0[c0] + t[:, None] * (q1[c0] - q0[c0])
    c1 = dd1 < near
    if np.any(c1):
        t = (near - dd1[c1]) / np.maximum(1e-9, dd0[c1] - dd1[c1])
        q1[c1] = q1[c1] + t[:, None] * (q0[c1] - q1[c1])
    return q0, q1, keep


def _draw_l2_floor_3d(
    ec: ExplorerCanvas,
    b: OrbitRangeBundle,
    cam: np.ndarray,
    fwd: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fov_ss: float,
    clip_hx: float = 10.0,
    clip_hy: float = 8.0,
    alpha_scale: float = 1.0,
) -> None:
    for a, bb, c in b.l2_lines:
        seg = _clip_line_to_rect(a, bb, c, clip_hx, clip_hy)
        if seg:
            arr = np.array([[seg[0][0], seg[0][1], 0.0], [seg[1][0], seg[1][1], 0.0]])
            _draw_polyline_3d(
                ec, arr, cam, fwd, right, up, fov_ss, GRAY_LINE, int(36 * alpha_scale), 0.85
            )
    for cxc, cyc, rr in b.l2_circs:
        _draw_polyline_3d(
            ec,
            _circle_pts_xy(cxc, cyc, rr, 96),
            cam,
            fwd,
            right,
            up,
            fov_ss,
            GRAY_CIRC,
            int(30 * alpha_scale),
            0.85,
            True,
        )
    for sx in (-0.5, 0.5):
        _draw_polyline_3d(
            ec,
            _circle_pts_xy(sx, 0.0, 1.0, 128),
            cam,
            fwd,
            right,
            up,
            fov_ss,
            VESICA_GHOST,
            int(86 * alpha_scale),
            1.35,
            True,
        )
    _draw_polyline_3d(
        ec,
        np.array([[-clip_hx, 0.0, 0.0], [clip_hx, 0.0, 0.0]]),
        cam,
        fwd,
        right,
        up,
        fov_ss,
        EXPLORER_LINE,
        int(130 * alpha_scale),
        1.45,
    )
    for sx in (-0.5, 0.5):
        _draw_pt_3d(
            ec,
            (sx, 0.0, 0.0),
            cam,
            fwd,
            right,
            up,
            fov_ss,
            SEED_R_720,
            SEED_RING_720,
            EXPLORER_SEED,
        )


def _draw_label_3d(
    ec: ExplorerCanvas,
    xyz: tuple[float, float, float],
    text: str,
    cam: np.ndarray,
    fwd: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fov_ss: float,
    offset_px: tuple[float, float] = (10.0, -18.0),
    size_px: float = 17.0,
    color: tuple[int, int, int] = EXPLORER_WHITE,
) -> None:
    sx, sy, ok = _proj_pts(
        np.array([xyz], dtype=np.float64), cam, fwd, right, up, ec.sw, ec.sh, fov_ss
    )
    if not ok[0]:
        return
    px = float(sx[0]) + offset_px[0] * ec.scale
    py = float(sy[0]) + offset_px[1] * ec.scale
    fnt = _load_font(max(12, int(round(size_px * ec.scale))), bold=True)
    # Keep clear of bottom 18% safe zone
    if py > ec.sh * 0.80 or py < 12 * ec.scale:
        return
    sw = max(2, int(round(3.0 * ec.scale)))
    ec.d.text(
        (px, py),
        text,
        font=fnt,
        fill=(*color, 255),
        stroke_width=sw,
        stroke_fill=(*BG_RGB, 240),
    )


def _expand_rays_d2(
    ax: np.ndarray,
    ay: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    kk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand orbit representative rays symmetrically under Klein D2 (deduplicated)."""
    p0s: list[np.ndarray] = []
    dns: list[np.ndarray] = []
    ks: list[np.ndarray] = []
    for sx, sy in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
        p0 = np.stack([ax * sx, ay * sy, np.zeros(len(ax))], axis=1).astype(np.float64)
        dv = np.stack([(tx - ax) * sx, (ty - ay) * sy, tz], axis=1).astype(np.float64)
        nrm = np.maximum(1e-12, np.linalg.norm(dv, axis=1, keepdims=True))
        p0s.append(p0)
        dns.append(dv / nrm)
        ks.append(kk.astype(np.int32))
    P0 = np.concatenate(p0s, axis=0)
    DN = np.concatenate(dns, axis=0)
    KK = np.concatenate(ks, axis=0)
    keys = np.round(np.concatenate([P0[:, :2], DN[:, :2]], axis=1), 4)
    _, uidx = np.unique(keys, axis=0, return_index=True)
    return P0[uidx], DN[uidx], KK[uidx]


def _paste_left_math(
    im: Image.Image,
    items: list[tuple[str, str, tuple[int, int, int], float]],
    x_720: int = 48,
    y_start_720: int = 128,
    gap_720: int = 12,
) -> None:
    """Paste stacked ``(caption, tex, color, ex_px)`` MathJax rows flush-left above y=580."""
    f_lbl = _load_font(14, bold=True)
    d = ImageDraw.Draw(im, "RGBA")
    y = y_start_720
    for lbl, tex, col, ex_px in items:
        eq = render_mathjax_rgba(tex, ex_px=ex_px, color=col, display=True, halo_px=3)
        block_h = (18 if lbl else 0) + eq.height
        if y + block_h > 578:
            break
        if lbl:
            d.text((x_720, y), lbl, font=f_lbl, fill=(176, 190, 212, 235))
            y += 18
        patch = im.crop((x_720, y, x_720 + eq.width, y + eq.height)).convert("RGBA")
        im.paste(Image.alpha_composite(patch, eq).convert("RGB"), (x_720, y))
        y += eq.height + gap_720


def _draw_left_scrim(im: Image.Image, width_720: int = 380, y0: int = 0, y1: int = 588) -> None:
    w, _ = im.size
    sw = min(w, int(width_720))
    sh = max(1, y1 - y0)
    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.48, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = np.clip((1.0 - ys) / 0.16, 0.0, 1.0)
    fy = fy * fy * (3.0 - 2.0 * fy)
    arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = BG_RGB
    arr[..., 3] = (228.0 * (fy[:, None] * fx[None, :])).astype(np.uint8)
    patch = im.crop((0, y0, sw, y1)).convert("RGBA")
    im.paste(
        Image.alpha_composite(patch, Image.fromarray(arr, mode="RGBA")).convert("RGB"), (0, y0)
    )


def _load_l2_model() -> dict[str, object]:
    m2 = build_level(2)
    pts: dict[str, tuple[float, float]] = {}
    for p in m2.points:
        pts[m2[p].ID] = (float(p.x.evalf()), float(p.y.evalf()))
    lines: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    for ln in m2.lines:
        p1, p2 = list(m2[ln].parents.keys())[:2]
        lines.append(
            (
                m2[ln].ID,
                (float(p1.x.evalf()), float(p1.y.evalf())),
                (float(p2.x.evalf()), float(p2.y.evalf())),
            )
        )
    circs: list[tuple[str, tuple[float, float], float]] = []
    for c in m2.circles:
        cs, rs = list(m2[c].parents.keys())[:2]
        cx_c, cy_c = float(cs.x.evalf()), float(cs.y.evalf())
        rr = math.hypot(float(rs.x.evalf()) - cx_c, float(rs.y.evalf()) - cy_c)
        circs.append((m2[c].ID, (cx_c, cy_c), rr))
    return {"pts": pts, "lines": lines, "circs": circs}


# ---------------------------------------------------------------------------
# KF 01 — 100% Zero-Text Full-Bleed 3D Unfilled-Arch Glide
# ---------------------------------------------------------------------------


def render_kf01_hook(
    b0: OrbitRangeBundle,
    b3265: OrbitRangeBundle,
    rays: dict[str, np.ndarray],
) -> Image.Image:
    """Pure edge-to-edge zero-text 3D flight along unfilled arches toward a crystal node."""
    # Look along the +x cathedral nave of orbit_3265's wing toward the (0.5, sqrt(3), 0.344) crown
    target = (0.50, math.sqrt(3.0) * 0.52, 0.38)
    cam, fwd, right, up = _cam_basis(math.radians(-118.0), math.radians(17.5), 7.6, target)
    fov_px = W * 1.18

    # Layer 1: delicate HDR veil of real D2-expanded k>=9 tangent rooflines (obsidian contrast!)
    hdr = np.zeros((H, W, 3), dtype=np.float32)
    m9 = rays["k"] >= 9
    P0, DN, KK = _expand_rays_d2(
        rays["ax"][m9],
        rays["ay"][m9],
        rays["tx"][m9],
        rays["ty"][m9],
        rays["tz"][m9],
        rays["k"][m9],
    )
    # Clip long rays from P_inf out to 14 units
    P1 = P0 + DN * 14.0
    q0, q1, keep = _clip_ray_to_z_and_xy(P0, P1, cam, fwd)
    if len(q0):
        x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, W, H, fov_px)
        x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, W, H, fov_px)
        wt = np.where(KK[keep] >= 12, 0.14, np.where(KK[keep] >= 11, 0.065, 0.022)).astype(
            np.float32
        )
        _splat_segments_hdr(hdr, x0, y0, x1, y1, wt, (0.38, 0.80, 1.0))

    # Emphasize rays piercing the hero aerial crystal nodes so each star looks genuinely anchored
    for node_xyz, rgb_n, w_n in (
        ((0.5, math.sqrt(3.0), 0.343561), (1.0, 0.88, 0.56), 0.65),
        ((0.5, math.sqrt(3.0), 0.212332), (0.32, 0.96, 0.86), 0.48),
        ((-0.5, math.sqrt(3.0), 0.343561), (1.0, 0.88, 0.56), 0.42),
        ((0.0, math.sqrt(15.0) * 0.5, 0.555893), (0.94, 0.96, 1.0), 0.50),
        ((math.sqrt(5.0) * 0.5, 0.0, 0.555893), (0.94, 0.96, 1.0), 0.42),
    ):
        nv = np.array(node_xyz, dtype=np.float64)
        v = nv[None, :] - P0
        t_c = np.sum(v * DN, axis=1)
        d_c = np.linalg.norm(v - t_c[:, None] * DN, axis=1)
        hit_c = (d_c < 0.015) & (t_c >= -0.05)
        if np.any(hit_c):
            hc0, hc1, _ = _clip_ray_to_z_and_xy(P0[hit_c], P0[hit_c] + DN[hit_c] * 11.0, cam, fwd)
            if len(hc0):
                hx0, hy0, _ = _proj_pts(hc0, cam, fwd, right, up, W, H, fov_px)
                hx1, hy1, _ = _proj_pts(hc1, cam, fwd, right, up, W, H, fov_px)
                _splat_segments_hdr(
                    hdr, hx0, hy0, hx1, hy1, np.full(len(hc0), w_n, np.float32), rgb_n
                )
    base_rgb = _tonemap_hdr(hdr, exposure=1.22, gamma=0.92)

    # Layer 2: 2x supersampled crisp Explorer floor Mandala + strictly unfilled arches
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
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

    # Strictly UNFILLED wireframe arches for orbit_0000 (foreground) & orbit_3265 (twin wings)
    for bundle, max_w_px, line_w_px, al_arch, draw_roof in (
        (b0, 3.6, 2.75, 250, True),
        (b3265, 3.2, 2.55, 235, True),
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
                th = np.linspace(math.pi, 0.0, 56)
                arch = np.zeros((56, 3), dtype=np.float64)
                arch[:, 0] = mx + rad * np.cos(th) * ux
                arch[:, 1] = my + rad * np.cos(th) * uy
                arch[:, 2] = rad * np.sin(th)
                _draw_polyline_3d(ec, arch, cam, fwd, right, up, fov_ss, col, al_arch, line_w_px)
            if draw_roof:
                d0 = math.hypot(
                    wing.pts_xy[1][0] - wing.pts_xy[0][0], wing.pts_xy[1][1] - wing.pts_xy[0][1]
                )
                p_inf = (wing.pts_xy[0][0] - d0 * PHI * ux, wing.pts_xy[0][1] - d0 * PHI * uy)
                pl0, pl1 = wing.pts_xy[-2], wing.pts_xy[-1]
                ml_x, ml_y = 0.5 * (pl0[0] + pl1[0]), 0.5 * (pl0[1] + pl1[1])
                r_last = min(9.0, 0.5 * math.hypot(pl1[0] - pl0[0], pl1[1] - pl0[1]))
                t_end = (
                    ml_x - r_last * SIN_ALPHA_ROOF * ux,
                    ml_y - r_last * SIN_ALPHA_ROOF * uy,
                    r_last * COS_ALPHA_ROOF,
                )
                if bundle is b3265:
                    # Extend clean ray up to radius ~7
                    ray_len = 9.5
                    t_end = (
                        p_inf[0] + ray_len * COS_ALPHA_ROOF * ux,
                        p_inf[1] + ray_len * COS_ALPHA_ROOF * uy,
                        ray_len * SIN_ALPHA_ROOF,
                    )
                _draw_polyline_3d(
                    ec,
                    np.array([[p_inf[0], p_inf[1], 0.0], [t_end[0], t_end[1], t_end[2]]]),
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
                    ec,
                    (p_inf[0], p_inf[1], 0.0),
                    cam,
                    fwd,
                    right,
                    up,
                    fov_ss,
                    2.8,
                    1.4,
                    EXPLORER_TEAL,
                )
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
                    _draw_pt_3d(ec, kiss, cam, fwd, right, up, fov_ss, 2.6, 1.3, EXPLORER_WHITE)

    # Jewel-crisp crystal nodes (ZERO text labels!)
    for xyz, col, rr in (
        ((0.5, math.sqrt(3.0), 0.343561), EXPLORER_GOLD, 4.8),
        ((0.5, math.sqrt(3.0), 0.212332), EXPLORER_TEAL, 3.6),
        ((-0.5, math.sqrt(3.0), 0.343561), EXPLORER_GOLD, 4.2),
        ((0.0, math.sqrt(15.0) * 0.5, 0.555893), EXPLORER_WHITE, 4.2),
        ((math.sqrt(5.0) * 0.5, 0.0, 0.555893), EXPLORER_WHITE, 3.8),
    ):
        _draw_pt_3d(ec, xyz, cam, fwd, right, up, fov_ss, rr, 1.8, col, 255)

    ov = ec.img.resize((W, H), Image.Resampling.LANCZOS)
    return Image.alpha_composite(base_rgb.convert("RGBA"), ov).convert("RGB")


# ---------------------------------------------------------------------------
# KF 02 — Mandatory Level-2 Orientation (ZERO Arches in 2D)
# ---------------------------------------------------------------------------


def render_kf02_l2_orientation(l2: dict[str, object]) -> Image.Image:
    """Real build_level(2): k_max = 3 (k=2: 14, k=3: 10, 0 ladders k>=4)."""
    pts: dict[str, tuple[float, float]] = l2["pts"]  # type: ignore[assignment]
    lines: list[tuple[str, tuple[float, float], tuple[float, float]]] = l2["lines"]  # type: ignore[assignment]
    circs: list[tuple[str, tuple[float, float], float]] = l2["circs"]  # type: ignore[assignment]

    # Pan center left so geometry sits in open right two-thirds
    cx, cy, hx = -2.25, 0.08, 4.65
    ec = ExplorerCanvas(W, H, ss=2)

    for lid, p1, p2 in lines:
        if lid == "[ C E ]":
            continue
        ec.draw_ray_line(p1, p2, 1.0, cx, cy, hx, GRAY_LINE, alpha=92, width_px=1.2, tip_glow=False)
    for cid, ctr, rr in circs:
        ec.draw_circle_static(ctr, rr, cx, cy, hx, GRAY_CIRC, alpha=84, width_px=1.15)
    ec.draw_circle_static((-0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=110, width_px=1.4)
    ec.draw_circle_static((0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=110, width_px=1.4)

    # Highlight carrier line [ C E ] and its k=3 golden range (I5, K4, C, E) — ZERO arches!
    c_pt, e_pt = pts["C"], pts["E"]
    ec.draw_ray_line(
        c_pt, e_pt, 1.0, cx, cy, hx, EXPLORER_LINE, alpha=235, width_px=2.3, tip_glow=False
    )

    range_ids = ["I5", "K4", "C", "E"]
    for i in range(3):
        col = EXPLORER_GOLD if i % 2 == 0 else EXPLORER_AMBER
        ec.draw_segment(
            pts[range_ids[i]], pts[range_ids[i + 1]], cx, cy, hx, color=col, width_px=5.0
        )

    for pid, (px, py) in pts.items():
        if pid in ("A", "B") or pid in range_ids:
            continue
        ec.draw_point(px, py, cx, cy, hx, radius_px=2.0, ring_px=1.1, alpha=185)
    for pid in range_ids:
        ec.draw_point(*pts[pid], cx, cy, hx, radius_px=PT_R_720 + 0.6, ring_px=PT_RING_720)
    for sid in ("A", "B"):
        ec.draw_point(
            *pts[sid], cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True
        )

    # Clean upright sans-serif Explorer labels in open sectors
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
        ec.draw_label(*pts[pid], pid, cx, cy, hx, offset_px=off, size_px=18.0, color=col)

    im = ec.finish()
    draw_tv_overlay(
        im, title="Level 2 Ceiling", kicker="ORIENTATION  ·  NO ARCHES IN 2D", title_alpha=1.0
    )
    draw_left_tally(
        im,
        points=203,
        lines=10,
        circles=16,
        y_top_720=122,
        extras=[
            ("MAX LADDER", "3 steps", EXPLORER_GOLD),
            ("LADDERS (4+ STEPS)", "0", EXPLORER_CORAL),
            ("AERIAL TOWERS", "0", EXPLORER_CORAL),
        ],
    )
    return im


# ---------------------------------------------------------------------------
# KF 03 — Zigzag Chaos (orbit_1143) vs. Monotonic Unbranched Ladders
# ---------------------------------------------------------------------------


def render_kf03_filter_zigzag_vs_mono(b0: OrbitRangeBundle) -> Image.Image:
    """Contrast real orbit_1143 zigzag leaps (18.64Q, max 140) vs monotonic (5,647,366)."""
    im = Image.new("RGB", (W, H), BG_RGB)
    ec = ExplorerCanvas(W, H, ss=2)

    # Right two-thirds split horizontally: TOP = orbit_1143 zigzag chaos; BOTTOM = clean monotonic
    d = np.load(WAVE_DIR / "sections" / "orbit_1143.npz")
    tri = d["triples"]
    pt_x = d["pt_x"]

    # Build real zigzag path on orbit_1143 inside [-3.4, 3.4] bouncing back & forth through V=(0, y)
    core_mask = np.abs(pt_x) <= 3.6
    adj: dict[int, list[tuple[int, int]]] = {}
    for a, b, c in tri:
        ia, ib, ic = int(a), int(b), int(c)
        if core_mask[ia] and core_mask[ib] and core_mask[ic]:
            adj.setdefault(ia, []).append((ib, ic))
            adj.setdefault(ic, []).append((ib, ia))
    # Start at V (closest to x=0) and take real alternating-direction golden triple leaps
    v_idx = int(np.argmin(np.abs(pt_x)))
    zigzag_edges: list[tuple[float, float]] = []
    zigzag_pts: set[int] = {v_idx}
    cur = v_idx
    last_dir = 0
    rng = np.random.default_rng(7)
    for _ in range(18):
        opts = adj.get(cur, [])
        if not opts:
            break
        # Prefer steps that reverse direction (true zigzag!)
        revs = [o for o in opts if last_dir == 0 or (pt_x[o[1]] - pt_x[cur]) * last_dir < 0]
        pick_pool = revs if revs else opts
        # Keep span visually distinct
        good = [o for o in pick_pool if 0.28 <= abs(pt_x[o[1]] - pt_x[cur]) <= 2.9]
        pool = good if good else pick_pool
        mid, nxt = pool[int(rng.integers(0, len(pool)))]
        last_dir = 1 if pt_x[nxt] > pt_x[cur] else -1
        zigzag_edges.append((float(pt_x[cur]), float(pt_x[mid])))
        zigzag_edges.append((float(pt_x[mid]), float(pt_x[nxt])))
        zigzag_pts.update((cur, mid, nxt))
        cur = nxt

    # Map orbit_1143 x in [-3.7, 3.7] -> screen x in [450, 1230], carrier y = 262
    def _zx(xv: float) -> float:
        return (450.0 + (xv + 3.7) / 7.4 * 780.0) * ec.ss

    cy_zig = 160.0 * ec.ss
    # Subtle 1D carrier line + real dots from orbit_1143 (STRICTLY ZERO ARCHES IN 2D!)
    ec.d.line(
        [(430 * ec.ss, cy_zig), (1250 * ec.ss, cy_zig)],
        fill=(*EXPLORER_LINE, 165),
        width=int(2 * ec.ss),
    )
    # Faint background horizontal chord ticks for real golden triples on orbit_1143 (no arcs!)
    step_t = max(1, len(tri) // 260)
    for k_i, (a, _b, c) in enumerate(tri[::step_t]):
        xa, xc = float(pt_x[a]), float(pt_x[c])
        if abs(xa) > 3.65 or abs(xc) > 3.65:
            continue
        sx0, sx1 = _zx(xa), _zx(xc)
        if abs(sx1 - sx0) < 6:
            continue
        yt = cy_zig + (10 + (k_i % 9) * 19) * ec.ss
        ec.d.line([(sx0, yt), (sx1, yt)], fill=(*EXPLORER_CORAL, 34), width=max(1, int(ec.ss)))

    # Crisp flat stepped 2D reversal staircase showing real alternating-direction leaps
    n_z = min(len(zigzag_edges), 14)
    y_step = 11.5 * ec.ss
    prev_y = cy_zig
    for idx in range(n_z):
        xa, xb = zigzag_edges[idx]
        sx0, sx1 = _zx(xa), _zx(xb)
        cur_y = cy_zig + (idx + 1) * y_step
        fwd = sx1 >= sx0
        col = EXPLORER_CORAL if not fwd else EXPLORER_AMBER
        # Vertical order drop + flat horizontal reversal segment (strictly 2D rectilinear!)
        ec.d.line([(sx0, prev_y), (sx0, cur_y)], fill=(*col, 140), width=max(1, int(1.3 * ec.ss)))
        ec.d.line([(sx0, cur_y), (sx1, cur_y)], fill=(*col, 235), width=max(2, int(2.6 * ec.ss)))
        # Small directional chevron tick at destination
        sgn = -1.0 if fwd else 1.0
        ec.d.line(
            [(sx1, cur_y), (sx1 + sgn * 7 * ec.ss, cur_y - 4 * ec.ss)],
            fill=(*col, 240),
            width=max(1, int(1.8 * ec.ss)),
        )
        ec.d.line(
            [(sx1, cur_y), (sx1 + sgn * 7 * ec.ss, cur_y + 4 * ec.ss)],
            fill=(*col, 240),
            width=max(1, int(1.8 * ec.ss)),
        )
        prev_y = cur_y
    for pi in core_mask.nonzero()[0][::18]:
        sx = _zx(float(pt_x[pi]))
        ec.d.ellipse([sx - 2, cy_zig - 2, sx + 2, cy_zig + 2], fill=(*EXPLORER_WHITE, 120))
    for pi in zigzag_pts:
        sx = _zx(float(pt_x[pi]))
        ro = (PT_R_720 + PT_RING_720) * ec.ss
        rc = PT_R_720 * ec.ss
        ec.d.ellipse([sx - ro, cy_zig - ro, sx + ro, cy_zig + ro], fill=(*BG_RGB, 255))
        ec.d.ellipse([sx - rc, cy_zig - rc, sx + rc, cy_zig + rc], fill=(*EXPLORER_WHITE, 255))
    # Mark super-hub V cleanly above the carrier line
    vx = _zx(0.0)
    ec.d.text(
        (vx - 8 * ec.ss, cy_zig - 28 * ec.ss),
        "V",
        font=_load_font(int(17 * ec.ss), bold=True),
        fill=(*EXPLORER_WHITE, 245),
        stroke_width=int(2.5 * ec.ss),
        stroke_fill=(*BG_RGB, 240),
    )

    # Bottom clean comparison strip (y = 480 at 720p, well above safe zone y=590!)
    cy_mono = 472.0 * ec.ss
    ec.d.line(
        [(430 * ec.ss, cy_mono), (1250 * ec.ss, cy_mono)],
        fill=(*EXPLORER_LINE, 165),
        width=int(2 * ec.ss),
    )
    # Subtle hairline divider
    ec.d.line(
        [(450 * ec.ss, 378 * ec.ss), (1230 * ec.ss, 378 * ec.ss)],
        fill=(86, 106, 134, 130),
        width=int(1 * ec.ss),
    )

    # Map real orbit_0000 k=6 monotonic progression cleanly onto [480, 1200]
    x_pts = [p[0] for p in b0.pts_xy]
    xmin, xmax = min(x_pts), max(x_pts)
    m_px = [(490.0 + (xv - xmin) / (xmax - xmin) * 700.0) * ec.ss for xv in x_pts]
    for i in range(len(m_px) - 1):
        col = EXPLORER_GOLD if i % 2 == 0 else EXPLORER_AMBER
        ec.d.line(
            [(m_px[i], cy_mono), (m_px[i + 1], cy_mono)], fill=(*col, 255), width=int(5.2 * ec.ss)
        )
    f_pt = _load_font(int(16 * ec.ss), bold=True)
    for i, mx in enumerate(m_px):
        ro = (PT_R_720 + PT_RING_720 + 0.5) * ec.ss
        rc = (PT_R_720 + 0.5) * ec.ss
        ec.d.ellipse([mx - ro, cy_mono - ro, mx + ro, cy_mono + ro], fill=(*BG_RGB, 255))
        ec.d.ellipse([mx - rc, cy_mono - rc, mx + rc, cy_mono + rc], fill=(*EXPLORER_WHITE, 255))
        dy_l = -28 * ec.ss if i % 2 == 0 else 14 * ec.ss
        ec.d.text(
            (mx - 9 * ec.ss, cy_mono + dy_l),
            f"P{i}",
            font=f_pt,
            fill=(*EXPLORER_WHITE, 240),
            stroke_width=int(2.5 * ec.ss),
            stroke_fill=(*BG_RGB, 240),
        )

    # Small clean section tags inside right area
    f_sec = _load_font(int(16 * ec.ss), bold=True)
    ec.d.text(
        (452 * ec.ss, 102 * ec.ss),
        "ZIGZAG REVERSALS  ·  MAX 140 STEPS",
        font=f_sec,
        fill=(*EXPLORER_CORAL, 245),
    )
    ec.d.text(
        (452 * ec.ss, 396 * ec.ss),
        "ONE-WAY MONOTONIC  ·  ZERO BRANCHES",
        font=f_sec,
        fill=(*EXPLORER_GOLD, 245),
    )

    im = ec.finish()
    draw_tv_overlay(im, title="The Filter", kicker="LEVEL 3  ·  ORDER FROM CHAOS", title_alpha=1.0)
    draw_left_tally(
        im,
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


# ---------------------------------------------------------------------------
# KF 04–07 — Pedagogical Warmup (orbit_0000 k = 6 via range_mandala_3d.py)
# ---------------------------------------------------------------------------


def render_kf04_warmup_2d_build(b0: OrbitRangeBundle) -> Image.Image:
    """Render KF 04: pure 2D non-sloshing build of orbit_0000 k=6 (zero arches)."""
    im = render_range_2d_frame(
        b0,
        phase="build",
        u=0.97,
        close_cam=(0.62, 0.16, 2.38),
        finale_cam=(-1.25, 0.72, 6.25),
        w=W,
        h=H,
        start_cam=(-0.15, 0.16, 1.35),
    )
    _draw_left_scrim(im, width_720=365, y0=0, y1=395)
    draw_tv_overlay(im, title="Six-Step Warmup", kicker="PURE 2D  ·  NO ARCHES", title_alpha=1.0)
    _paste_left_math(
        im,
        [
            ("PROGRESSION", r"[\,\varphi^{-5},\;\dots,\;1\,]", EXPLORER_GOLD, 16.5),
            ("STEP RATIO", r"\frac{g_{m+1}}{g_m} = \varphi", EXPLORER_WHITE, 16.5),
        ],
        y_start_720=128,
    )
    return im


def render_kf05_warmup_spotlight(b0: OrbitRangeBundle) -> Image.Image:
    """Render KF 05: locked steady triple spotlight on orbit_0000 k=6."""
    im = render_range_2d_frame(
        b0,
        phase="spotlight",
        u=0.58,
        close_cam=(0.55, 0.12, 2.55),
        finale_cam=(-1.25, 0.72, 6.25),
        w=W,
        h=H,
    )
    _draw_left_scrim(im, width_720=375, y0=0, y1=465)
    draw_tv_overlay(im, title="Golden Triple", kicker="LOCKED SPOTLIGHT", title_alpha=1.0)
    _paste_left_math(
        im,
        [
            (
                "CONSECUTIVE TRIPLE",
                r"\frac{|\mathrm{P3}\,\mathrm{P4}|}{|\mathrm{P2}\,\mathrm{P3}|} = \varphi",
                EXPLORER_GOLD,
                16.0,
            ),
        ],
        y_start_720=126,
    )
    draw_left_tally(
        im,
        y_top_720=290,
        custom_rows=[
            ("OVERLAPPING TRIPLES", "5", EXPLORER_WHITE),
            ("SEGMENTS", "6", EXPLORER_AMBER),
        ],
    )
    return im


def render_kf06_warmup_mandala(b0: OrbitRangeBundle) -> Image.Image:
    """Render KF 06: complete two-stage Klein D2 22-curve Mandala (12L, 10C, 26 anchors)."""
    im = render_mandala_2d_frame(
        b0,
        y_mirror_u=1.0,
        x_mirror_u=1.0,
        cx=-1.85,
        cy=0.0,
        half_x=8.45,
        w=W,
        h=H,
        y_axis_flash=0.52,
        x_axis_flash=0.52,
    )
    draw_tv_overlay(im, title="Fourfold Mandala", kicker="FOURFOLD MIRROR BLOOM", title_alpha=1.0)
    draw_left_tally(
        im,
        y_top_720=128,
        custom_rows=[
            ("LINES", str(len(b0.mandala_lines)), EXPLORER_LINE),
            ("CIRCLES", str(len(b0.mandala_circs)), EXPLORER_CIRCLE),
            ("ANCHORS", str(len(b0.mandala_anchors)), EXPLORER_WHITE),
        ],
        extras=[
            ("TOTAL CURVES", str(len(b0.mandala_lines) + len(b0.mandala_circs)), EXPLORER_GOLD),
        ],
    )
    return im


def render_kf07_warmup_3d_roof(b0: OrbitRangeBundle) -> Image.Image:
    """Render KF 07: 3D tilt, unfilled wireframe arches, and universal 13.655° roofline."""
    im = render_mandala_3d_frame(
        b0,
        tilt_u=1.0,
        arch_hop_u=1.0,
        roof_ray_u=1.0,
        orbit_deg=14.0,
        mandala_hx=7.05,
        w=W,
        h=H,
    )
    _draw_left_scrim(im, width_720=410, y0=0, y1=370)
    draw_tv_overlay(
        im, title="Universal Roofline", kicker="UNFILLED ARCHES  ·  3D", title_alpha=1.0
    )
    _paste_left_math(
        im,
        [
            (
                "ROOFLINE ANGLE",
                r"\alpha = \arcsin(\varphi^{-3}) \approx 13.655^\circ",
                EXPLORER_GOLD,
                16.5,
            ),
            ("EXACT SLOPE", r"\tan\alpha = \frac{1}{2\varphi^{3/2}}", EXPLORER_WHITE, 17.0),
        ],
        y_start_720=122,
    )
    return im


# ---------------------------------------------------------------------------
# KF 08 — Twin k=14 Lucas-29 Wings (2D Build + P0..P9 Magnifier Strip)
# ---------------------------------------------------------------------------


def render_kf08_k14_2d(b3265: OrbitRangeBundle) -> Image.Image:
    """Real orbit_3265 k=14 (15 pts, span 29, shared L2 hubs), ZERO arches."""
    proofs = json.loads((WAVE_DIR / "l3_twisted_star_k14_proofs.json").read_text())
    m2 = build_level(2)
    l2_xy = {m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points}
    shared_hubs = [name for name, _ in proofs["k14_obstruction"]["shared_l2_hubs"][:9]]

    ec = ExplorerCanvas(W, H, ss=2)
    # Main wide 2D viewport lifted slightly upward above the close-up strip
    cx, cy, hx = 7.8, -1.5, 23.6
    # Draw faint L2 background
    for p1, p2 in b3265.l2_line_pts:
        ec.draw_ray_line(p1, p2, 1.0, cx, cy, hx, GRAY_LINE, alpha=38, width_px=0.9, tip_glow=False)
    for cxc, cyc, rr in b3265.l2_circs:
        ec.draw_circle_static((cxc, cyc), rr, cx, cy, hx, GRAY_CIRC, alpha=34, width_px=0.9)
    ec.draw_circle_static((-0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=78, width_px=1.2)
    ec.draw_circle_static((0.5, 0.0), 1.0, cx, cy, hx, VESICA_GHOST, alpha=78, width_px=1.2)

    # Highlight the 15 real cyan line cutters for orbit_3265's k=14 wing
    for cu in b3265.cutters:
        ec.draw_ray_line(
            cu["p0"],  # type: ignore[arg-type]
            cu["p1"],  # type: ignore[arg-type]
            1.0,
            cx,
            cy,
            hx,
            EXPLORER_LINE,
            alpha=145,
            width_px=1.25,
            tip_glow=False,
        )

    # Carrier line y = Y_3265 and alternating Gold/Amber segments (ZERO arches!)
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
    pts = b3265.pts_xy
    for m in range(len(pts) - 1):
        col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
        ec.draw_segment(pts[m], pts[m + 1], cx, cy, hx, color=col, width_px=4.8)
    for m, (px, py) in enumerate(pts):
        ec.draw_point(px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    for lbl in shared_hubs:
        if lbl in l2_xy:
            ec.draw_highlight_point(
                *l2_xy[lbl], cx, cy, hx, color=EXPLORER_TEAL, alpha=210, outer_radius_px=6.5
            )
            ec.draw_point(*l2_xy[lbl], cx, cy, hx, radius_px=2.8, ring_px=1.4)

    # Upright Explorer labels for key endpoints & hubs
    ec.draw_label(*pts[0], "P0", cx, cy, hx, offset_px=(-16.0, -24.0), size_px=16.5)
    ec.draw_label(*pts[11], "P11", cx, cy, hx, offset_px=(-12.0, 18.0), size_px=15.0)
    ec.draw_label(*pts[12], "P12", cx, cy, hx, offset_px=(-12.0, -26.0), size_px=15.0)
    ec.draw_label(*pts[13], "P13", cx, cy, hx, offset_px=(-12.0, 18.0), size_px=15.0)
    ec.draw_label(*pts[14], "P14", cx, cy, hx, offset_px=(-10.0, -26.0), size_px=16.5)
    for lbl, off in (("D", (12.0, -16.0)), ("F", (-18.0, -20.0)), ("M", (10.0, 18.0))):
        if lbl in l2_xy:
            ec.draw_label(
                *l2_xy[lbl], lbl, cx, cy, hx, offset_px=off, size_px=16.5, color=EXPLORER_TEAL
            )

    # Bracket annotation showing exact span 29 above the wide wing
    sx0, sy0 = ec.to_px(pts[0][0], Y_3265, cx, cy, hx)
    sx1, _ = ec.to_px(pts[-1][0], Y_3265, cx, cy, hx)
    by = sy0 - 52 * ec.ss
    ec.d.line([(sx0, by), (sx1, by)], fill=(*EXPLORER_GOLD, 220), width=int(1.6 * ec.ss))
    ec.d.line(
        [(sx0, by - 7 * ec.ss), (sx0, by + 7 * ec.ss)],
        fill=(*EXPLORER_GOLD, 220),
        width=int(1.6 * ec.ss),
    )
    ec.d.line(
        [(sx1, by - 7 * ec.ss), (sx1, by + 7 * ec.ss)],
        fill=(*EXPLORER_GOLD, 220),
        width=int(1.6 * ec.ss),
    )
    f_span = _load_font(int(17 * ec.ss), bold=True)
    ec.d.text(
        (0.5 * (sx0 + sx1) - 36 * ec.ss, by - 26 * ec.ss),
        "SPAN  29",
        font=f_span,
        fill=(*EXPLORER_GOLD, 255),
    )

    # Frameless 2D magnification strip (P0..P10) lifted strictly above y=565 (no hard box border!)
    bx0, by0, bx1, by1 = 478 * ec.ss, 420 * ec.ss, 1235 * ec.ss, 536 * ec.ss
    ec.d.rectangle([bx0, by0, bx1, by1], fill=(9, 13, 22, 195))
    ec.d.line([(bx0, by0), (bx1, by0)], fill=(76, 201, 240, 125), width=int(1.2 * ec.ss))
    x_lo, x_hi = 0.16, 4.45
    y_mid = 0.5 * (by0 + by1) + 8 * ec.ss
    ec.d.line(
        [(bx0 + 18 * ec.ss, y_mid), (bx1 - 18 * ec.ss, y_mid)],
        fill=(*EXPLORER_LINE, 120),
        width=int(1.4 * ec.ss),
    )

    def _mx(xv: float) -> float:
        return bx0 + 24 * ec.ss + (xv - x_lo) / (x_hi - x_lo) * (bx1 - bx0 - 48 * ec.ss)

    for m in range(10):
        col = EXPLORER_GOLD if m % 2 == 0 else EXPLORER_AMBER
        ec.d.line(
            [(_mx(pts[m][0]), y_mid), (_mx(pts[m + 1][0]), y_mid)],
            fill=(*col, 255),
            width=int(4.4 * ec.ss),
        )
    f_sub = _load_font(int(14 * ec.ss), bold=True)
    ec.d.text(
        (bx0 + 16 * ec.ss, by0 + 10 * ec.ss),
        "CLOSE-UP  ·  P0 TO P10",
        font=f_sub,
        fill=(*EXPLORER_GOLD, 240),
    )
    for m in range(11):
        xp = _mx(pts[m][0])
        ro = (PT_R_720 + PT_RING_720) * ec.ss
        rc = PT_R_720 * ec.ss
        ec.d.ellipse([xp - ro, y_mid - ro, xp + ro, y_mid + ro], fill=(9, 13, 22, 255))
        ec.d.ellipse([xp - rc, y_mid - rc, xp + rc, y_mid + rc], fill=(*EXPLORER_WHITE, 255))
        if m in (0, 6, 7, 8, 9, 10):
            ec.d.text(
                (xp - 9 * ec.ss, y_mid + 12 * ec.ss),
                f"P{m}",
                font=f_sub,
                fill=(*EXPLORER_WHITE, 240),
            )

    im = ec.finish()
    _draw_left_scrim(im, width_720=415, y0=0, y1=565)
    draw_tv_overlay(im, title="Lucas-29 Wing", kicker="FOURTEEN STEPS  ·  PURE 2D", title_alpha=1.0)
    draw_left_tally(
        im,
        y_top_720=126,
        custom_rows=[
            ("POINTS", "15", EXPLORER_WHITE),
            ("EXACT SPAN", "29", EXPLORER_GOLD),
        ],
    )
    _paste_left_math(
        im,
        [
            ("SEED GAP", r"g_0 = \varphi^{-8}", EXPLORER_TEAL, 16.5),
            ("LUCAS SEQUENCE", r"2,\,1,\,3,\,4,\,7,\,11,\,18,\,29", EXPLORER_WHITE, 12.2),
        ],
        y_start_720=290,
    )
    return im


# ---------------------------------------------------------------------------
# KF 09 — Exact k=15 Obstruction QED (Real C29508 & L5116 Microscopes)
# ---------------------------------------------------------------------------


def render_kf09_obstruction_qed() -> Image.Image:
    """Dual real 2x Explorer microscope proving neither P_-1 nor P_15 is constructed."""
    proofs = json.loads((WAVE_DIR / "l3_twisted_star_k14_proofs.json").read_text())[
        "k14_obstruction"
    ]
    sigs = np.load(RUNS_DIR / "l3_structures_sigs.npz")
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)

    pm1_x = float(proofs["p_minus1_x"])
    p15_x = float(proofs["p_plus15_x"])
    gap_m1 = float(proofs["p_minus1_min_dist"])
    gap_15 = float(proofs["p_plus15_min_dist"])
    c_id = int(str(proofs["p_minus1_nearest"]).lstrip("C"))
    l_id = int(str(proofs["p_plus15_nearest"]).lstrip("L"))

    im = Image.new("RGB", (W, H), BG_RGB)

    def _draw_pane(
        x0: int,
        y0: int,
        pw: int,
        ph: int,
        cx_w: float,
        cy_w: float,
        hx_w: float,
        mode: str,
    ) -> Image.Image:
        ec = ExplorerCanvas(pw, ph, ss=2)
        # Carrier horizontal line y = Y_3265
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
            # Analytically sample local arc of C29508 (avoids 1.6M-px Pillow ellipse overflow!)
            xc, yc, rr = csigs[c_id]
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
            # Also sample nearby background circles analytically if they pass near this microscope
            for j in range(0, len(csigs), 6):
                if j == c_id:
                    continue
                bx_c, by_c, br = csigs[j]
                if abs(math.hypot(cx_w - bx_c, cy_w - by_c) - br) < hx_w * 1.4:
                    ba = math.atan2(cy_w - by_c, cx_w - bx_c)
                    bs = max(1e-5, (hx_w * 2.2) / max(1e-6, br))
                    bt = np.linspace(ba - bs, ba + bs, 96)
                    bpx = [
                        ec.to_px(bx_c + br * math.cos(t), by_c + br * math.sin(t), cx_w, cy_w, hx_w)
                        for t in bt
                    ]
                    ec.d.line(bpx, fill=(*GRAY_CIRC, 82), width=max(1, int(round(1.1 * ec.scale))))
            # Closest point on circle to P_-1
            qx, qy = xc + rr * math.cos(ang_c), yc + rr * math.sin(ang_c)
            ec.draw_segment(
                (pm1_x, Y_3265), (qx, qy), cx_w, cy_w, hx_w, color=EXPLORER_CORAL, width_px=4.2
            )
            ec.draw_highlight_point(
                qx, qy, cx_w, cy_w, hx_w, color=EXPLORER_CIRCLE, alpha=210, outer_radius_px=7.5
            )
            ec.draw_point(qx, qy, cx_w, cy_w, hx_w, radius_px=3.2, ring_px=1.5)
            # Absent P-1: hollow coral ring marker (unconstructed!)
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
            # Clip lines analytically to microscope box (avoids far-endpoint clipping!)
            for j in range(0, len(lsigs), 4):
                a, b, c = lsigs[j]
                seg = _clip_line_to_rect(a, b, c + a * cx_w + b * cy_w, hx_w * 1.1, hy_w * 1.1)
                if seg is not None:
                    q0w = (seg[0][0] + cx_w, seg[0][1] + cy_w)
                    q1w = (seg[1][0] + cx_w, seg[1][1] + cy_w)
                    ec.draw_segment(q0w, q1w, cx_w, cy_w, hx_w, GRAY_LINE, alpha=70, width_px=2.2)
            a, b, c = lsigs[l_id]
            nrm = math.hypot(a, b)
            an, bn, cn = a / nrm, b / nrm, c / nrm
            seg_hi = _clip_line_to_rect(an, bn, cn + an * cx_w + bn * cy_w, hx_w * 1.1, hy_w * 1.1)
            if seg_hi is not None:
                p0w = (seg_hi[0][0] + cx_w, seg_hi[0][1] + cy_w)
                p1w = (seg_hi[1][0] + cx_w, seg_hi[1][1] + cy_w)
                ec.draw_segment(p0w, p1w, cx_w, cy_w, hx_w, EXPLORER_LINE, alpha=250, width_px=7.2)
            signed_d = an * p15_x + bn * Y_3265 + cn
            qx, qy = p15_x - signed_d * an, Y_3265 - signed_d * bn
            ec.draw_segment(
                (p15_x, Y_3265), (qx, qy), cx_w, cy_w, hx_w, color=EXPLORER_CORAL, width_px=8.0
            )
            ec.draw_highlight_point(
                qx, qy, cx_w, cy_w, hx_w, color=EXPLORER_LINE, alpha=210, outer_radius_px=15.0
            )
            ec.draw_point(qx, qy, cx_w, cy_w, hx_w, radius_px=6.5, ring_px=3.0)
            # Absent P15: hollow coral ring marker (unconstructed!)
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

    # Two frameless microscopes in open right two-thirds with subtle single vertical divider
    left_pane = _draw_pane(430, 88, 392, 466, pm1_x, Y_3265, 2.9e-4, "left")
    right_pane = _draw_pane(844, 88, 392, 466, p15_x, Y_3265, 1.75e-2, "right")
    im.paste(left_pane, (430, 88))
    im.paste(right_pane, (844, 88))

    d = ImageDraw.Draw(im)
    d.line([(833, 98), (833, 544)], fill=(86, 106, 134, 150), width=1)
    f_hdr = _load_font(15, bold=True)
    d.text((444, 102), "LEFT END  ·  P-1", font=f_hdr, fill=EXPLORER_WHITE)
    d.text((858, 102), "RIGHT END  ·  P15", font=f_hdr, fill=EXPLORER_WHITE)

    draw_tv_overlay(
        im, title="Why It Stops at 14", kicker="EXACT OBSTRUCTION PROOF", title_alpha=1.0
    )
    _paste_left_math(
        im,
        [
            (
                "LEFT MISS AT P-1",
                rf"{gap_m1 * 1e5:.2f} \times 10^{{-5}}",
                EXPLORER_CORAL,
                18.0,
            ),
            (
                "RIGHT MISS AT P15",
                rf"{gap_15 * 1e3:.2f} \times 10^{{-3}}",
                EXPLORER_CORAL,
                18.0,
            ),
        ],
        y_start_720=132,
    )
    draw_left_tally(
        im,
        y_top_720=336,
        custom_rows=[
            ("15-STEP LADDERS", "0", EXPLORER_GOLD),
            ("MAX STEPS", "14", EXPLORER_WHITE),
        ],
    )
    return im


# ---------------------------------------------------------------------------
# KF 10 — 3D Twin k=14 V-Gable + 16,012 Real Orbit Rays
# ---------------------------------------------------------------------------


def render_kf10_k14_3d_vgable(
    b3265: OrbitRangeBundle,
    rays: dict[str, np.ndarray],
) -> Image.Image:
    """Unfilled twin k=14 V-gable arches + 13.655° spines + all 16,012 real orbit_3265 rays."""
    target = (0.0, 0.0, 0.95)
    cam, fwd, right, up = _cam_basis(math.radians(-68.0), math.radians(27.0), 24.5, target)
    fov_px = W * 1.16

    # Layer 1: all 16,012 unique orbit_3265 rays from all_tangent_rays.npz (translucent obsidian!)
    m3265 = rays["orbit_id"] == 3265
    P0, DN, KK = _expand_rays_d2(
        rays["ax"][m3265],
        rays["ay"][m3265],
        rays["tx"][m3265],
        rays["ty"][m3265],
        rays["tz"][m3265],
        rays["k"][m3265],
    )
    # Render crisp HDR ray fan
    hdr = np.zeros((H, W, 3), dtype=np.float32)
    P1 = P0 + DN * 18.0
    q0, q1, keep = _clip_ray_to_z_and_xy(P0, P1, cam, fwd)
    if len(q0):
        x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, W, H, fov_px)
        x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, W, H, fov_px)
        wt = np.where(KK[keep] >= 12, 0.24, np.where(KK[keep] >= 8, 0.068, 0.022)).astype(
            np.float32
        )
        _splat_segments_hdr(hdr, x0, y0, x1, y1, wt, (0.32, 0.84, 0.98))
    base_rgb = _tonemap_hdr(hdr, exposure=1.18, gamma=0.92)

    # Layer 2: 2x supersampled unfilled V-gable wings + 56-line cyan Mandala floor
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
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
            mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
            rad = 0.5 * math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            th = np.linspace(math.pi, 0.0, 56)
            arch = np.zeros((56, 3), dtype=np.float64)
            arch[:, 0] = mx + rad * np.cos(th) * ux
            arch[:, 1] = my + rad * np.cos(th) * uy
            arch[:, 2] = rad * np.sin(th)
            _draw_polyline_3d(ec, arch, cam, fwd, right, up, fov_ss, col, 242, 2.35)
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
        _draw_polyline_3d(
            ec,
            np.array([[p_inf[0], p_inf[1], 0.0], [t_last[0], t_last[1], t_last[2]]]),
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

    ov = ec.img.resize((W, H), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base_rgb.convert("RGBA"), ov).convert("RGB")
    _draw_left_scrim(im, width_720=360, y0=0, y1=395)
    draw_tv_overlay(im, title="Twin V-Gable", kicker="FOURTEEN-STEP CATHEDRAL", title_alpha=1.0)
    draw_left_tally(
        im,
        y_top_720=128,
        custom_rows=[
            ("TANGENT RAYS", "16,012", EXPLORER_TEAL),
            ("PER FOCUS P∞", "192", EXPLORER_GOLD),
            ("MANDALA LINES", "56", EXPLORER_LINE),
        ],
    )
    return im


# ---------------------------------------------------------------------------
# KF 11 — Dead-on Orthographic Elevation of All 5.65M Roofline Spines
# ---------------------------------------------------------------------------


def render_kf11_sky_ortho_elevation(rays: dict[str, np.ndarray]) -> Image.Image:
    """Dead-on orthographic (x, z) elevation showing the exact 13.655° roofline envelope."""
    hdr = np.zeros((H, W, 3), dtype=np.float32)
    ax, tx, tz = rays["ax"], rays["tx"], rays["tz"]
    kk = rays["k"]
    mult = rays["mult"].astype(np.float32)

    # Orthographic viewport framing x in [-10.5, 13.5], centered right of left HUD
    cx, x_span = -2.2, 23.0
    z_top = 4.15
    # Map world (x, z) -> (px, py) with groundline cleanly above the bottom 18% safe zone!
    px_scale = W / x_span
    z_ground_py = 560.0
    pz_scale = (z_ground_py - 56.0) / z_top

    # Accumulate all 1,548,045 unique orbit rays (both +x and -x D2 mirrors!) weighted by mult
    dx = (tx - ax).astype(np.float32)
    dz = tz.astype(np.float32)
    seg_len = np.maximum(1e-6, np.hypot(dx, dz))
    # Extend spines slightly so the cathedral envelope reads powerfully
    ext = np.minimum(14.0, np.maximum(seg_len, 4.5))
    ux = dx / seg_len
    uz = dz / seg_len
    for sgn in (1.0, -1.0):
        x0 = (ax * sgn - cx) * px_scale + W * 0.5
        y0 = np.full_like(x0, z_ground_py)
        x1 = ((ax + ux * ext) * sgn - cx) * px_scale + W * 0.5
        y1 = z_ground_py - (uz * ext) * pz_scale
        # Separate warm high-k ridges from cool cyan bulk (silky HDR, zero white blowout!)
        low = kk < 7
        mid = (kk >= 7) & (kk < 10)
        hi = kk >= 10
        if np.any(low):
            _splat_segments_hdr(
                hdr,
                x0[low],
                y0[low],
                x1[low],
                y1[low],
                mult[low] * 0.00048,
                (0.24, 0.68, 0.96),
                n_samples=32,
            )
        if np.any(mid):
            _splat_segments_hdr(
                hdr,
                x0[mid],
                y0[mid],
                x1[mid],
                y1[mid],
                mult[mid] * 0.0082,
                (0.52, 0.88, 1.0),
                n_samples=44,
            )
        if np.any(hi):
            _splat_segments_hdr(
                hdr,
                x0[hi],
                y0[hi],
                x1[hi],
                y1[hi],
                mult[hi] * 0.055,
                (1.0, 0.84, 0.42),
                n_samples=60,
            )

    base = _tonemap_hdr(hdr, exposure=0.92, gamma=0.90)
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
    # Crisp baseline z = 0
    ec.d.line(
        [(0, z_ground_py * ec.ss), (W * ec.ss, z_ground_py * ec.ss)],
        fill=(*EXPLORER_LINE, 185),
        width=int(1.6 * ec.ss),
    )
    # Subtle exact 13.655° reference guide rising from x = 0
    gx0 = (0.0 - cx) * px_scale + W * 0.5
    gy0 = z_ground_py
    run_w = 10.5
    gx1 = (run_w - cx) * px_scale + W * 0.5
    gy1 = z_ground_py - run_w * math.tan(ALPHA_ROOF_RAD) * pz_scale
    ec.d.line(
        [(gx0 * ec.ss, gy0 * ec.ss), (gx1 * ec.ss, gy1 * ec.ss)],
        fill=(*EXPLORER_GOLD, 210),
        width=int(1.8 * ec.ss),
    )
    ov = ec.img.resize((W, H), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    _draw_left_scrim(im, width_720=390, y0=0, y1=395)
    draw_tv_overlay(
        im, title="The Roofline Sky", kicker="EDGE-ON ORTHOGRAPHIC ELEVATION", title_alpha=1.0
    )
    draw_left_tally(
        im,
        y_top_720=128,
        custom_rows=[
            ("TOTAL SPINES", "5,647,366", EXPLORER_GOLD),
            ("APEX BINS", "3,932,707", EXPLORER_LINE),
        ],
    )
    _paste_left_math(
        im,
        [("", r"\alpha = \arcsin(\varphi^{-3}) \approx 13.655^\circ", EXPLORER_WHITE, 16.0)],
        y_start_720=300,
    )
    return im


# ---------------------------------------------------------------------------
# KF 12 — 3D Starburst Fly-In Toward Top Apex Hubs (V, W)
# ---------------------------------------------------------------------------


def render_kf12_sky_starburst_flyin(
    b0: OrbitRangeBundle,
    rays: dict[str, np.ndarray],
) -> Image.Image:
    """Dramatic 3D corridor fly-in toward the converging V, W focal hubs."""
    target = (0.0, 0.0, 0.30)
    cam, fwd, right, up = _cam_basis(math.radians(-58.0), math.radians(26.0), 8.2, target)
    fov_px = W * 1.18

    hdr = np.zeros((H, W, 3), dtype=np.float32)
    m7 = rays["k"] >= 7
    P0, DN, KK = _expand_rays_d2(
        rays["ax"][m7],
        rays["ay"][m7],
        rays["tx"][m7],
        rays["ty"][m7],
        rays["tz"][m7],
        rays["k"][m7],
    )
    # Render real converging spines
    P1 = P0 + DN * 12.0
    q0, q1, keep = _clip_ray_to_z_and_xy(P0, P1, cam, fwd)
    if len(q0):
        x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, W, H, fov_px)
        x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, W, H, fov_px)
        lo = KK[keep] < 10
        hi = KK[keep] >= 10
        if np.any(lo):
            _splat_segments_hdr(
                hdr,
                x0[lo],
                y0[lo],
                x1[lo],
                y1[lo],
                np.full(int(lo.sum()), 0.017, np.float32),
                (0.26, 0.76, 0.98),
            )
        if np.any(hi):
            _splat_segments_hdr(
                hdr,
                x0[hi],
                y0[hi],
                x1[hi],
                y1[hi],
                np.full(int(hi.sum()), 0.145, np.float32),
                (1.0, 0.85, 0.45),
            )
    base = _tonemap_hdr(hdr, exposure=1.18, gamma=0.92)

    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
    fov_ss = fov_px * ec.ss
    _draw_l2_floor_3d(
        ec, b0, cam, fwd, right, up, fov_ss, clip_hx=7.0, clip_hy=6.0, alpha_scale=0.68
    )

    # Mark exact top apex hubs from all_tangent_apexes_summary.json (clear of left column!)
    hubs = [
        ((0.0, math.sqrt(15.0) * 0.5, 0.0), "W · 2,544", EXPLORER_GOLD, (12.0, -20.0)),
        ((0.0, -math.sqrt(15.0) * 0.5, 0.0), "V · 2,544", EXPLORER_GOLD, (12.0, 14.0)),
        ((2.427051, 0.535233, 0.0), "2,264", EXPLORER_TEAL, (12.0, -16.0)),
        ((0.927051, 1.401259, 0.0), "2,102", EXPLORER_WHITE, (10.0, -18.0)),
    ]
    for xyz, lbl, col, off in hubs:
        _draw_pt_3d(ec, xyz, cam, fwd, right, up, fov_ss, 4.4, 1.8, col, 255)
        _draw_label_3d(
            ec, xyz, lbl, cam, fwd, right, up, fov_ss, offset_px=off, size_px=15.0, color=col
        )

    ov = ec.img.resize((W, H), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    _draw_left_scrim(im, width_720=355, y0=0, y1=395)
    draw_tv_overlay(im, title="Focal Hubs", kicker="CORRIDOR FLY-IN", title_alpha=1.0)
    draw_left_tally(
        im,
        y_top_720=128,
        custom_rows=[
            ("V & W  (EACH)", "2,544", EXPLORER_GOLD),
            ("QUARTET HUBS", "2,264", EXPLORER_TEAL),
            ("INNER QUARTET", "2,102", EXPLORER_WHITE),
        ],
    )
    return im


# ---------------------------------------------------------------------------
# KF 13 — 18,344 Aerial Crystal Nodes Field (Real k>=11 x k>=9 Crossings)
# ---------------------------------------------------------------------------


def _sample_real_aerial_nodes(rays: dict[str, np.ndarray], max_nodes: int = 2400) -> np.ndarray:
    """Compute real 3D mid-air closest-approach crossings from k>=11 x k>=9 rays."""
    m9 = rays["k"] >= 9
    P0, DN, KK = _expand_rays_d2(
        rays["ax"][m9],
        rays["ay"][m9],
        rays["tx"][m9],
        rays["ty"][m9],
        rays["tz"][m9],
        rays["k"][m9],
    )
    hi_idx = np.flatnonzero(KK >= 11)
    # Vectorized subset across high-k rays to find genuine exact 3D intersections
    pts: list[np.ndarray] = []
    # Stride k>=9 for fast crisp sampling (~2 seconds total, exact coordinates!)
    P0_9 = P0[::4]
    DN_9 = DN[::4]
    for i in hi_idx[::2]:
        pa = P0[i]
        da = DN[i]
        w0 = pa[None, :] - P0_9
        b = DN_9 @ da
        denom = 1.0 - b * b
        ok_d = denom > 1e-4
        if not np.any(ok_d):
            continue
        w0_o = w0[ok_d]
        b_o = b[ok_d]
        dn_o = DN_9[ok_d]
        p0_o = P0_9[ok_d]
        d_c = w0_o @ da
        e_c = np.sum(dn_o * w0_o, axis=1)
        inv = 1.0 / denom[ok_d]
        t_a = (b_o * e_c - d_c) * inv
        t_b = (e_c - b_o * d_c) * inv
        fwd_ok = (t_a > 0.05) & (t_b > 0.05) & (t_a < 22.0) & (t_b < 22.0)
        if not np.any(fwd_ok):
            continue
        qa = pa[None, :] + t_a[fwd_ok, None] * da[None, :]
        qb = p0_o[fwd_ok] + t_b[fwd_ok, None] * dn_o[fwd_ok]
        dist = np.linalg.norm(qa - qb, axis=1)
        hit = (dist < 4e-3) & (qa[:, 2] > 0.04) & (qa[:, 2] <= 4.65)
        if np.any(hit):
            pts.append(0.5 * (qa[hit] + qb[hit]))
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.concatenate(pts, axis=0)
    # Deduplicate slightly and cap cleanly
    keys = np.round(arr, 3)
    _, uidx = np.unique(keys, axis=0, return_index=True)
    arr = arr[uidx]
    if len(arr) > max_nodes:
        step = max(1, len(arr) // max_nodes)
        arr = arr[::step]
    return arr


def render_kf13_aerial_nodes_field(
    b0: OrbitRangeBundle,
    rays: dict[str, np.ndarray],
) -> Image.Image:
    """Wide 3D constellation of real mid-air crystal crossings soaring to z = 4.560."""
    target = (-0.75, 0.0, 1.45)
    cam, fwd, right, up = _cam_basis(math.radians(-62.0), math.radians(21.0), 14.2, target)
    fov_px = W * 1.15

    # Faint HDR veil of real k>=11 rays
    hdr = np.zeros((H, W, 3), dtype=np.float32)
    m11 = rays["k"] >= 11
    P0, DN, KK = _expand_rays_d2(
        rays["ax"][m11],
        rays["ay"][m11],
        rays["tx"][m11],
        rays["ty"][m11],
        rays["tz"][m11],
        rays["k"][m11],
    )
    q0, q1, keep = _clip_ray_to_z_and_xy(P0, P0 + DN * 18.0, cam, fwd)
    if len(q0):
        x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, W, H, fov_px)
        x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, W, H, fov_px)
        wt = np.where(KK[keep] >= 13, 0.42, 0.16).astype(np.float32)
        _splat_segments_hdr(hdr, x0, y0, x1, y1, wt, (0.35, 0.86, 0.98))
    base = _tonemap_hdr(hdr, exposure=1.35, gamma=0.88)

    nodes = _sample_real_aerial_nodes(rays, max_nodes=2600)
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
    fov_ss = fov_px * ec.ss
    _draw_l2_floor_3d(
        ec, b0, cam, fwd, right, up, fov_ss, clip_hx=8.0, clip_hy=6.5, alpha_scale=0.72
    )

    # Crisp glowing crystal pinpoints colored by altitude (cyan low -> white mid -> gold high)
    if len(nodes):
        sx, sy, ok = _proj_pts(nodes, cam, fwd, right, up, ec.sw, ec.sh, fov_ss)
        for i in np.flatnonzero(ok):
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

    # Highlight the crown phi-stack locations gently
    for xyz, col, rr in (
        ((0.5, math.sqrt(3.0), 0.343561), EXPLORER_GOLD, 4.6),
        ((-0.5, math.sqrt(3.0), 0.343561), EXPLORER_GOLD, 4.4),
        ((0.0, math.sqrt(15.0) * 0.5, 0.555893), EXPLORER_WHITE, 4.4),
        ((math.sqrt(5.0) * 0.5, 0.0, 0.555893), EXPLORER_WHITE, 4.2),
    ):
        _draw_pt_3d(ec, xyz, cam, fwd, right, up, fov_ss, rr, 1.8, col, 255)

    # Vertical altitude scale indicator clearly inside the right sky (strictly above y=580)
    z_top_pt = (3.1, 0.0, 4.560052)
    z_bot_pt = (3.1, 0.0, 0.0)
    _draw_polyline_3d(
        ec, np.array([z_bot_pt, z_top_pt]), cam, fwd, right, up, fov_ss, EXPLORER_GOLD, 210, 1.5
    )
    _draw_pt_3d(ec, z_top_pt, cam, fwd, right, up, fov_ss, 3.2, 1.4, EXPLORER_GOLD, 255)

    ov = ec.img.resize((W, H), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    _draw_left_scrim(im, width_720=375, y0=0, y1=430)
    draw_tv_overlay(im, title="Aerial Crystal Nodes", kicker="MID-AIR CONVERGENCE", title_alpha=1.0)
    draw_left_tally(
        im,
        y_top_720=128,
        custom_rows=[
            ("AERIAL NODES", "18,344", EXPLORER_GOLD),
            ("CROSSINGS", "26,898", EXPLORER_TEAL),
            ("MAX ALTITUDE", "4.560", EXPLORER_WHITE),
        ],
    )
    return im


# ---------------------------------------------------------------------------
# KF 14 — Hero Closeup: The phi-Stacked Aerial Crystal Triad (17 / 13 / 16)
# ---------------------------------------------------------------------------


def render_kf14_aerial_phi_stack(
    b0: OrbitRangeBundle,
    rays: dict[str, np.ndarray],
) -> Image.Image:
    """Intimate 3D hero closeup of the 17-ray / 13-ray / 16-ray exact phi altitude stack."""
    n17 = (0.5, math.sqrt(3.0), 0.343561)
    n13 = (0.5, math.sqrt(3.0), 0.212332)
    n16_w = (0.0, math.sqrt(15.0) * 0.5, 0.555893)
    n16_s = (math.sqrt(5.0) * 0.5, 0.0, 0.555893)

    # Frame cleanly in right two-thirds with generous headroom above bottom safe zone
    target = (0.12, 1.25, 0.34)
    cam, fwd, right, up = _cam_basis(math.radians(-42.0), math.radians(17.5), 4.05, target)
    fov_px = W * 1.18

    # Find real D2-expanded k>=9 rays passing through the exact triad nodes
    m9 = rays["k"] >= 9
    P0, DN, KK = _expand_rays_d2(
        rays["ax"][m9],
        rays["ay"][m9],
        rays["tx"][m9],
        rays["ty"][m9],
        rays["tz"][m9],
        rays["k"][m9],
    )

    hdr = np.zeros((H, W, 3), dtype=np.float32)
    # Soft ambient veil of nearby k>=9 rays
    q0, q1, _ = _clip_ray_to_z_and_xy(P0, P0 + DN * 8.0, cam, fwd)
    if len(q0):
        x0, y0, _ = _proj_pts(q0, cam, fwd, right, up, W, H, fov_px)
        x1, y1, _ = _proj_pts(q1, cam, fwd, right, up, W, H, fov_px)
        _splat_segments_hdr(
            hdr, x0, y0, x1, y1, np.full(len(q0), 0.025, np.float32), (0.30, 0.72, 0.92)
        )
    base = _tonemap_hdr(hdr, exposure=1.45, gamma=0.88)

    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
    fov_ss = fov_px * ec.ss
    _draw_l2_floor_3d(
        ec, b0, cam, fwd, right, up, fov_ss, clip_hx=6.5, clip_hy=6.5, alpha_scale=0.65
    )

    # Crisp vector rays piercing each hero node
    for node, col, tol in (
        (n17, EXPLORER_GOLD, 0.015),
        (n13, EXPLORER_TEAL, 0.015),
        (n16_w, EXPLORER_WHITE, 0.015),
        (n16_s, EXPLORER_WHITE, 0.015),
    ):
        nv = np.array(node, dtype=np.float64)
        v = nv[None, :] - P0
        t_c = np.sum(v * DN, axis=1)
        dd = np.linalg.norm(v - t_c[:, None] * DN, axis=1)
        hits = np.flatnonzero((dd < tol) & (t_c >= -0.05))
        for hi in hits:
            p_start = P0[hi]
            t_end = float(t_c[hi]) + 1.35
            p_end = p_start + t_end * DN[hi]
            arr = np.array([p_start, p_end], dtype=np.float64)
            _draw_polyline_3d(ec, arr, cam, fwd, right, up, fov_ss, col, 175, 1.55)

    # Vertical golden elevation calipers from floor z=0 through n13 -> n17 and n16_w, n16_s
    for top_pt, col in ((n17, EXPLORER_GOLD), (n16_w, EXPLORER_WHITE), (n16_s, EXPLORER_WHITE)):
        _draw_polyline_3d(
            ec,
            np.array([[top_pt[0], top_pt[1], 0.0], list(top_pt)]),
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

    # Hero crystal node markers
    _draw_pt_3d(ec, n17, cam, fwd, right, up, fov_ss, 7.2, 2.6, EXPLORER_GOLD, 255)
    _draw_pt_3d(ec, n13, cam, fwd, right, up, fov_ss, 5.8, 2.2, EXPLORER_TEAL, 255)
    _draw_pt_3d(ec, n16_w, cam, fwd, right, up, fov_ss, 6.4, 2.4, EXPLORER_WHITE, 255)
    _draw_pt_3d(ec, n16_s, cam, fwd, right, up, fov_ss, 6.2, 2.4, EXPLORER_WHITE, 255)

    # Clean upright sans-serif labels in open space (never overlapping!)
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
        offset_px=(-162.0, -24.0),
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
        offset_px=(14.0, -16.0),
        size_px=15.5,
        color=EXPLORER_WHITE,
    )

    ov = ec.img.resize((W, H), Image.Resampling.LANCZOS)
    im = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    _draw_left_scrim(im, width_720=415, y0=0, y1=450)
    draw_tv_overlay(im, title="The Golden Stack", kicker="GOLDEN ALTITUDE RATIOS", title_alpha=1.0)
    _paste_left_math(
        im,
        [
            (
                "CROWN OVER BASE",
                r"\frac{z_{17}}{z_{13}} = \frac{0.343561}{0.212332} = \varphi",
                EXPLORER_GOLD,
                15.5,
            ),
            (
                "FLANKS OVER CROWN",
                r"\frac{z_{16}}{z_{17}} = \frac{0.555893}{0.343561} = \varphi",
                EXPLORER_WHITE,
                15.5,
            ),
        ],
        y_start_720=132,
        gap_720=18,
    )
    return im


def main() -> None:
    """Render all 14 Episode 3 storyboard keyframes and the 2x7 contact sheet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("kf_*.png"):
        old.unlink()

    print("Loading verified Level 2 & Level 3 datasets...")
    l2 = _load_l2_model()
    b0 = load_orbit_range_bundle(orbit_id=0, min_segments=6, target_k=6)
    b3265 = load_orbit_range_bundle(orbit_id=3265, min_segments=14, target_k=14)
    with np.load(WAVE_DIR / "all_tangent_rays.npz") as d:
        rays = {k: d[k].copy() for k in ("ax", "ay", "tx", "ty", "tz", "k", "mult", "orbit_id")}

    specs = [
        (
            "kf_01_hook_glide.png",
            "KF 01 · Hook — Zero-Text Unfilled Arches & 13.655° Roofs",
            lambda: render_kf01_hook(b0, b3265, rays),
        ),
        (
            "kf_02_l2_orientation.png",
            "KF 02 · L2 Orientation — k_max = 3 (0 Ladders k ≥ 4)",
            lambda: render_kf02_l2_orientation(l2),
        ),
        (
            "kf_03_filter_zigzag_vs_mono.png",
            "KF 03 · Filter — 18.64Q Zigzags vs 5.65M Ladders",
            lambda: render_kf03_filter_zigzag_vs_mono(b0),
        ),
        (
            "kf_04_warmup_2d_build.png",
            "KF 04 · Warmup k=6 — Pure 2D Build (No Arches)",
            lambda: render_kf04_warmup_2d_build(b0),
        ),
        (
            "kf_05_warmup_triple_spotlight.png",
            "KF 05 · Warmup k=6 — Locked Triple Spotlight",
            lambda: render_kf05_warmup_spotlight(b0),
        ),
        (
            "kf_06_warmup_d2_mandala.png",
            "KF 06 · Warmup k=6 — 22-Curve Klein D2 Mandala",
            lambda: render_kf06_warmup_mandala(b0),
        ),
        (
            "kf_07_warmup_3d_unfilled_roof.png",
            "KF 07 · Warmup k=6 — 3D Unfilled Arches + 13.655° Roofs",
            lambda: render_kf07_warmup_3d_roof(b0),
        ),
        (
            "kf_08_k14_2d_build.png",
            "KF 08 · Twin k=14 — Lucas-29 Wing (Pure 2D)",
            lambda: render_kf08_k14_2d(b3265),
        ),
        (
            "kf_09_k14_obstruction_qed.png",
            "KF 09 · Exact k=15 Obstruction QED",
            render_kf09_obstruction_qed,
        ),
        (
            "kf_10_k14_3d_vgable.png",
            "KF 10 · 3D Twin V-Gable + 16,012 Orbit Rays",
            lambda: render_kf10_k14_3d_vgable(b3265, rays),
        ),
        (
            "kf_11_sky_ortho_elevation.png",
            "KF 11 · Dead-On Ortho Elevation — 5.65M Spines",
            lambda: render_kf11_sky_ortho_elevation(rays),
        ),
        (
            "kf_12_sky_starburst_flyin.png",
            "KF 12 · 3D Corridor Fly-In — Focal Hubs V, W",
            lambda: render_kf12_sky_starburst_flyin(b0, rays),
        ),
        (
            "kf_13_aerial_nodes_field.png",
            "KF 13 · 18,344 Aerial Crystal Nodes (z ≤ 4.560)",
            lambda: render_kf13_aerial_nodes_field(b0, rays),
        ),
        (
            "kf_14_aerial_phi_stack.png",
            "KF 14 · Exact φ-Stacked Crystal Triad (17 / 13 / 16)",
            lambda: render_kf14_aerial_phi_stack(b0, rays),
        ),
    ]

    frames: list[tuple[str, Image.Image]] = []
    for fname, label, fn in specs:
        print(f"Rendering {fname}...")
        im = fn()
        out_p = OUT_DIR / fname
        im.save(out_p)
        frames.append((label, im))
        print(f"  saved {out_p.name} ({im.size[0]}x{im.size[1]})")

    contact_path = OUT_DIR / "storyboard_contact.png"
    save_contact_sheet_from_frames(
        frames, contact_path, cols=2, tile_size=(640, 360), header_bar=True
    )
    print(f"Wrote contact sheet: {contact_path}")


if __name__ == "__main__":
    main()
