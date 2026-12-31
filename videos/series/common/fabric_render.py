"""Resolution-independent frame-by-frame L3 microscope & C99 strata renderer.

Reusable video-series engine distilled from ``demos/l3_fabric_explorer.py`` and
``demos/l3_axis_deep_dive.py``. Strictly zero Gaussian point blur, zero static PNG
zooming, and zero Pillow ``ImageDraw.ellipse`` overflow past 500x magnification.

Every frame is computed analytically for the requested viewport ``(cx, cy, half_x, w, h)``:
  - Microscopes (<= ~1,800 active curves): 2x supersampled (LANCZOS) float64 visible
    circle-arc intervals + clipped lines + crisp dark-moated Explorer points.
  - Wide/filtered strata fields: native exact-viewport C99 ``accum_lines`` and
    ``accum_circles_fast`` buffers with floor-subtracted log tone-mapping on ``#05070c``.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_HERE), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from explorer_render import (  # noqa: E402
    BG_RGB,
    EXPLORER_CIRCLE,
    EXPLORER_GOLD,
    EXPLORER_LINE,
    EXPLORER_TEAL,
    EXPLORER_WHITE,
    ExplorerCanvas,
    accum_circles_fast,
    accum_lines,
    clamp01,
    composite_explorer_over_rgb,
    ensure_golden_points_cache,
    render_l3_structures_native,
    smoothstep,
)

from geometor.levels.field_render import _load_font, accum_points  # noqa: E402

STRATA_CACHE_PATH = _HERE / "cache_l3_strata_masks.npz"
OORT_CACHE_PATH = _HERE / "cache_l3_oort_cloud.npz"
SIGS_PATH = _REPO_ROOT / "runs" / "l3_structures_sigs.npz"
STRUCT_JSON_PATH = _REPO_ROOT / "runs" / "l3_structures.json"
NEW_L3_PRIMES = (17, 19, 23, 29, 31, 37, 41, 43, 47, 67, 73)
_RAD_PAT = re.compile(r"Pow\(Integer\((\d+)\),\s*Rational\(1,\s*2\)\)")

BeaconSpec = tuple[float, float, str, tuple[int, int, int], tuple[float, float]]


def _prime_factors(n: int) -> set[int]:
    out: set[int] = set()
    d = 2
    while d * d <= n:
        while n % d == 0:
            out.add(d)
            n //= d
        d += 1
    if n > 1:
        out.add(n)
    return out


def _expr_prime_set(expr_str: str) -> frozenset[int]:
    ps: set[int] = set()
    for match in _RAD_PAT.findall(expr_str):
        ps |= _prime_factors(int(match))
    return frozenset(ps)


def ensure_strata_masks_cache(force: bool = False) -> Path:
    """Build and cache compact boolean strata masks for all 50,281 L3 curves."""
    if not force and STRATA_CACHE_PATH.is_file() and STRATA_CACHE_PATH.stat().st_size > 1_000:
        return STRATA_CACHE_PATH

    sigs = np.load(SIGS_PATH)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)
    ccx, ccy, ccr = csigs[:, 0], csigs[:, 1], csigs[:, 2]

    struct = json.loads(STRUCT_JSON_PATH.read_text(encoding="utf-8"))
    line_primes = [_expr_prime_set(s) for s in struct["lines"]]
    circle_primes = [_expr_prime_set(s) for s in struct["circles"]]

    q_sqrt3_l = np.asarray([ps <= {3} for ps in line_primes], dtype=bool)
    q_sqrt3_c = np.asarray([ps <= {3} for ps in circle_primes], dtype=bool)
    p11_l = np.asarray([11 in ps for ps in line_primes], dtype=bool)
    p11_c = np.asarray([11 in ps for ps in circle_primes], dtype=bool)
    p5_l = np.asarray([5 in ps for ps in line_primes], dtype=bool)
    p5_c = np.asarray([5 in ps for ps in circle_primes], dtype=bool)
    new_prime_c = np.asarray(
        [any(p in ps for p in NEW_L3_PRIMES) for ps in circle_primes], dtype=bool
    )
    x_centered_c = np.abs(ccy) < 1e-8
    y_centered_c = np.abs(ccx) < 1e-8
    x_tangent_c = np.abs(np.abs(ccy) - ccr) < 1e-8
    y_tangent_c = np.abs(np.abs(ccx) - ccr) < 1e-8
    axis_tangent_c = x_tangent_c | y_tangent_c

    np.savez_compressed(
        STRATA_CACHE_PATH,
        q_sqrt3_l=q_sqrt3_l,
        q_sqrt3_c=q_sqrt3_c,
        p11_l=p11_l,
        p11_c=p11_c,
        p5_l=p5_l,
        p5_c=p5_c,
        new_prime_c=new_prime_c,
        x_centered_c=x_centered_c,
        y_centered_c=y_centered_c,
        x_tangent_c=x_tangent_c,
        y_tangent_c=y_tangent_c,
        axis_tangent_c=axis_tangent_c,
    )
    return STRATA_CACHE_PATH


def clip_line_to_rect(
    a: float,
    b: float,
    c: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Clip unit-normal line ``ax + by + c = 0`` to ``[xmin, xmax] x [ymin, ymax]``."""
    pts: list[tuple[float, float]] = []
    if abs(b) > 1e-12:
        for xv in (xmin, xmax):
            yv = -(a * xv + c) / b
            if ymin - 1e-9 <= yv <= ymax + 1e-9:
                pts.append((xv, yv))
    if abs(a) > 1e-12:
        for yv in (ymin, ymax):
            xv = -(b * yv + c) / a
            if xmin - 1e-9 <= xv <= xmax + 1e-9:
                pts.append((xv, yv))
    if len(pts) < 2:
        return None
    best_pair = (pts[0], pts[1])
    best_d2 = -1.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d2 = (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2
            if d2 > best_d2:
                best_d2 = d2
                best_pair = (pts[i], pts[j])
    return best_pair if best_d2 > 1e-18 else None


def visible_circle_arcs(
    ccx: float,
    ccy: float,
    r: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[tuple[float, float]]:
    """Return angular intervals ``[(t0, t1), ...]`` where a circle crosses the viewport."""
    if r <= 0.0:
        return []
    if ccx + r < xmin or ccx - r > xmax or ccy + r < ymin or ccy - r > ymax:
        return []
    if ccx - r >= xmin and ccx + r <= xmax and ccy - r >= ymin and ccy + r <= ymax:
        return [(0.0, 2.0 * math.pi)]

    cuts: list[float] = []
    for xv in (xmin, xmax):
        dx = xv - ccx
        if abs(dx) < r:
            ang = math.acos(max(-1.0, min(1.0, dx / r)))
            cuts.extend([ang, 2.0 * math.pi - ang])
    for yv in (ymin, ymax):
        dy = yv - ccy
        if abs(dy) < r:
            ang = math.asin(max(-1.0, min(1.0, dy / r)))
            cuts.extend([ang % (2.0 * math.pi), (math.pi - ang) % (2.0 * math.pi)])

    if not cuts:
        return [(0.0, 2.0 * math.pi)]

    cuts = sorted(c % (2.0 * math.pi) for c in cuts)
    uniq: list[float] = [cuts[0]]
    for c in cuts[1:]:
        if c - uniq[-1] > 1e-10:
            uniq.append(c)
    if (2.0 * math.pi - (uniq[-1] - uniq[0])) < 1e-10 and len(uniq) > 1:
        uniq.pop()

    pad = max(xmax - xmin, ymax - ymin) * 0.02
    intervals: list[tuple[float, float]] = []
    n = len(uniq)
    for i in range(n):
        t0 = uniq[i]
        t1 = uniq[i + 1] if i + 1 < n else uniq[0] + 2.0 * math.pi
        if t1 - t0 < 1e-10:
            continue
        tm = 0.5 * (t0 + t1)
        mx = ccx + r * math.cos(tm)
        my = ccy + r * math.sin(tm)
        if xmin - pad <= mx <= xmax + pad and ymin - pad <= my <= ymax + pad:
            intervals.append((t0, t1))
    return intervals


def draw_exact_circle_arcs_ss(
    draw: ImageDraw.ImageDraw,
    ccx: float,
    ccy: float,
    r: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
    color_rgba: tuple[int, int, int, int],
    width_px: int,
) -> None:
    """Draw razor-sharp float64-sampled visible circle arcs onto a supersampled surface."""
    pad = (xmax - xmin) * 0.015
    arcs = visible_circle_arcs(ccx, ccy, r, xmin - pad, xmax + pad, ymin - pad, ymax + pad)
    if not arcs:
        return
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    r_px = r * sc_x
    for t0, t1 in arcs:
        arc_len_px = max(1.0, (t1 - t0) * r_px)
        n_seg = max(16, min(1400, int(math.ceil(arc_len_px / 6.0))))
        ths = np.linspace(t0, t1, n_seg + 1, dtype=np.float64)
        pxs = (ccx + r * np.cos(ths) - xmin) * sc_x
        pys = (ymax - (ccy + r * np.sin(ths))) * sc_y
        pts = list(zip(pxs.tolist(), pys.tolist(), strict=True))
        draw.line(pts, fill=color_rgba, width=max(1, width_px), joint="curve")


def _draw_halo_label_ss(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
    color: tuple[int, int, int],
    offset_px: tuple[float, float],
    font_size: int,
    stroke_w: int,
) -> None:
    px = (x - xmin) / (xmax - xmin) * sw + offset_px[0]
    py = (ymax - y) / (ymax - ymin) * sh + offset_px[1]
    fnt = _load_font(max(12, font_size), bold=True)
    draw.text(
        (px, py),
        text,
        fill=(*color, 255),
        font=fnt,
        stroke_width=max(2, stroke_w),
        stroke_fill=(*BG_RGB, 250),
    )


def _tone_map_single(
    buf: np.ndarray,
    hue: Literal["cyan", "magenta"],
    *,
    gamma: float = 1.65,
    floor_pct: float = 18.0,
    weight: float = 1.0,
) -> Image.Image:
    h, w = buf.shape
    nz = buf[buf > 0]
    if nz.size == 0 or weight <= 1e-4:
        return Image.new("RGB", (w, h), BG_RGB)
    lo = float(np.percentile(nz, floor_pct))
    hi = max(lo + 1.0, float(np.percentile(nz, 99.6)))
    adj = np.maximum(0.0, buf - lo)
    val = np.clip(np.log1p(adj * (8.8 / (hi - lo))) / math.log1p(12.5), 0.0, 1.0) ** gamma
    val *= weight
    rgb = np.empty((h, w, 3), dtype=np.float32)
    if hue == "cyan":
        rgb[:, :, 0] = BG_RGB[0] + (val**1.55) * 68.0 + (val**3.4) * 145.0
        rgb[:, :, 1] = BG_RGB[1] + (val**0.82) * 204.0 + (val**3.0) * 44.0
        rgb[:, :, 2] = BG_RGB[2] + (val**0.72) * 246.0
    else:
        rgb[:, :, 0] = BG_RGB[0] + (val**0.78) * 238.0 + (val**3.4) * 12.0
        rgb[:, :, 1] = BG_RGB[1] + (val**1.42) * 98.0 + (val**3.1) * 138.0
        rgb[:, :, 2] = BG_RGB[2] + (val**0.70) * 248.0
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def _tone_map_dual_hue(
    buf_a: np.ndarray,
    buf_b: np.ndarray,
    rgb_a: tuple[float, float, float],
    rgb_b: tuple[float, float, float],
    *,
    gamma_a: float = 1.68,
    gamma_b: float = 1.72,
    floor_pct: float = 18.0,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
) -> Image.Image:
    """Zero-blur dominant-hue dual HDR tone map on deep obsidian ``#05070c``."""
    h, w = buf_a.shape
    nz_a = buf_a[buf_a > 0]
    nz_b = buf_b[buf_b > 0]
    if nz_a.size > 0 and weight_a > 1e-4:
        lo_a = float(np.percentile(nz_a, floor_pct))
        hi_a = max(lo_a + 1.0, float(np.percentile(nz_a, 99.6)))
        scaled_a = np.maximum(0.0, buf_a - lo_a) * (8.5 / (hi_a - lo_a))
        va = (np.clip(np.log1p(scaled_a) / math.log1p(12.0), 0.0, 1.0) ** gamma_a) * weight_a
    else:
        va = np.zeros_like(buf_a)
    if nz_b.size > 0 and weight_b > 1e-4:
        lo_b = float(np.percentile(nz_b, floor_pct))
        hi_b = max(lo_b + 1.0, float(np.percentile(nz_b, 99.6)))
        scaled_b = np.maximum(0.0, buf_b - lo_b) * (8.5 / (hi_b - lo_b))
        vb = (np.clip(np.log1p(scaled_b) / math.log1p(12.0), 0.0, 1.0) ** gamma_b) * weight_b
    else:
        vb = np.zeros_like(buf_b)

    mx = np.maximum(va, vb) + 1e-6
    da = va * (va / mx) ** 0.52
    db = vb * (vb / mx) ** 0.52
    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + da * rgb_a[0] + db * rgb_b[0]
    rgb[:, :, 1] = BG_RGB[1] + da * rgb_a[1] + db * rgb_b[1]
    rgb[:, :, 2] = BG_RGB[2] + da * rgb_a[2] + db * rgb_b[2]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


class FabricContext:
    """Cached numeric signatures, golden-point cache, and boolean strata masks."""

    def __init__(self) -> None:
        """Load L3 structure signatures, golden-point cache, and strata mask cache."""
        sigs = np.load(SIGS_PATH)
        self.lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
        self.csigs = np.asarray(sigs["csigs"], dtype=np.float64)
        self.la = self.lsigs[:, 0]
        self.lb = self.lsigs[:, 1]
        self.lc = self.lsigs[:, 2]
        self.ccx = self.csigs[:, 0]
        self.ccy = self.csigs[:, 1]
        self.ccr = self.csigs[:, 2]

        gp_cache = _HERE / "cache_golden_points.npz"
        sections_dir = _REPO_ROOT / "runs" / "runpod_l3_waves" / "sections"
        if gp_cache.is_file() or (sections_dir.is_dir() and any(sections_dir.glob("orbit_*.npz"))):
            gp_path = ensure_golden_points_cache()
            gp = np.load(gp_path)
            self.gx = np.asarray(gp["x"], dtype=np.float64)
            self.gy = np.asarray(gp["y"], dtype=np.float64)
        else:
            self.gx = np.zeros(0, dtype=np.float64)
            self.gy = np.zeros(0, dtype=np.float64)

        masks_path = ensure_strata_masks_cache()
        self.masks: dict[str, np.ndarray] = {}
        with np.load(masks_path) as mdata:
            for k in mdata.files:
                self.masks[k] = np.asarray(mdata[k], dtype=bool)

    def active_in_box(
        self,
        cx: float,
        cy: float,
        half_x: float,
        w: int,
        h: int,
        *,
        line_mask: np.ndarray | None = None,
        circle_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
        """Return ``(l_idx, c_idx, (xmin, xmax, ymin, ymax))`` of curves hitting the box."""
        half_y = half_x * h / w
        xmin, xmax = cx - half_x, cx + half_x
        ymin, ymax = cy - half_y, cy + half_y
        diag = math.hypot(half_x, half_y)

        lm = np.abs(self.la * cx + self.lb * cy + self.lc) <= diag + 1e-8
        if line_mask is not None:
            lm &= line_mask
        l_idx = np.where(lm)[0]

        d_min = np.hypot(
            np.maximum(0.0, np.abs(self.ccx - cx) - half_x),
            np.maximum(0.0, np.abs(self.ccy - cy) - half_y),
        )
        d_max = np.hypot(np.abs(self.ccx - cx) + half_x, np.abs(self.ccy - cy) + half_y)
        cm = (self.ccr >= d_min - 1e-8) & (self.ccr <= d_max + 1e-8)
        if circle_mask is not None:
            cm &= circle_mask
        c_idx = np.where(cm)[0]
        return l_idx, c_idx, (xmin, xmax, ymin, ymax)

    def golden_points_in_box(
        self, xmin: float, xmax: float, ymin: float, ymax: float
    ) -> np.ndarray:
        """Return deduplicated D2-expanded golden-participating ``(x, y)`` inside the box."""
        parts: list[np.ndarray] = []
        for sx, sy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            px = sx * self.gx
            py = sy * self.gy
            m = (px >= xmin) & (px <= xmax) & (py >= ymin) & (py <= ymax)
            if np.any(m):
                parts.append(np.column_stack([px[m], py[m]]))
        if not parts:
            return np.zeros((0, 2), dtype=np.float64)
        return np.unique(np.round(np.vstack(parts), 5), axis=0)

    def solve_box_intersections(
        self,
        l_idx: np.ndarray,
        c_idx: np.ndarray,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        w: int,
        *,
        compute_incidences: bool = True,
    ) -> dict[str, object]:
        """Analytically compute 100% of true L3 intersections (LL, LC, CC) inside the box."""
        al, bl, cl = self.la[l_idx], self.lb[l_idx], self.lc[l_idx]
        if len(l_idx) >= 2:
            iu, ju = np.triu_indices(len(l_idx), k=1)
            det = al[iu] * bl[ju] - bl[iu] * al[ju]
            m_ll = np.abs(det) > 1e-11
            iu, ju, det = iu[m_ll], ju[m_ll], det[m_ll]
            x_ll = (bl[iu] * cl[ju] - bl[ju] * cl[iu]) / det
            y_ll = (cl[iu] * al[ju] - cl[ju] * al[iu]) / det
            in_ll = (x_ll >= xmin) & (x_ll <= xmax) & (y_ll >= ymin) & (y_ll <= ymax)
            pts_ll = np.column_stack([x_ll[in_ll], y_ll[in_ll]])
        else:
            pts_ll = np.zeros((0, 2), dtype=np.float64)

        xc, yc, rc = self.ccx[c_idx], self.ccy[c_idx], self.ccr[c_idx]
        if len(l_idx) > 0 and len(c_idx) > 0:
            dist_lc = al[:, None] * xc[None, :] + bl[:, None] * yc[None, :] + cl[:, None]
            il, ic = np.where(np.abs(dist_lc) <= rc[None, :] + 1e-11)
            d_v = dist_lc[il, ic]
            px0 = xc[ic] - al[il] * d_v
            py0 = yc[ic] - bl[il] * d_v
            h_v = np.sqrt(np.maximum(0.0, rc[ic] ** 2 - d_v**2))
            ux_l, uy_l = -bl[il], al[il]
            raw_lc = np.vstack(
                [
                    np.column_stack([px0 + ux_l * h_v, py0 + uy_l * h_v]),
                    np.column_stack([px0 - ux_l * h_v, py0 - uy_l * h_v]),
                ]
            )
            in_lc = (
                (raw_lc[:, 0] >= xmin)
                & (raw_lc[:, 0] <= xmax)
                & (raw_lc[:, 1] >= ymin)
                & (raw_lc[:, 1] <= ymax)
            )
            pts_lc = raw_lc[in_lc]
        else:
            pts_lc = np.zeros((0, 2), dtype=np.float64)

        if len(c_idx) >= 2:
            ic1, ic2 = np.triu_indices(len(c_idx), k=1)
            dx_c = xc[ic2] - xc[ic1]
            dy_c = yc[ic2] - yc[ic1]
            d_cc = np.hypot(dx_c, dy_c)
            r1, r2 = rc[ic1], rc[ic2]
            m_cc = (d_cc > 1e-11) & (d_cc <= r1 + r2 + 1e-11) & (d_cc >= np.abs(r1 - r2) - 1e-11)
            ic1, ic2 = ic1[m_cc], ic2[m_cc]
            dx_c, dy_c, d_cc, r1, r2 = dx_c[m_cc], dy_c[m_cc], d_cc[m_cc], r1[m_cc], r2[m_cc]
            a_cc = (r1**2 - r2**2 + d_cc**2) / (2.0 * d_cc)
            h_cc = np.sqrt(np.maximum(0.0, r1**2 - a_cc**2))
            ux_c, uy_c = dx_c / d_cc, dy_c / d_cc
            mx_c, my_c = xc[ic1] + a_cc * ux_c, yc[ic1] + a_cc * uy_c
            raw_cc = np.vstack(
                [
                    np.column_stack([mx_c - uy_c * h_cc, my_c + ux_c * h_cc]),
                    np.column_stack([mx_c + uy_c * h_cc, my_c - ux_c * h_cc]),
                ]
            )
            in_cc = (
                (raw_cc[:, 0] >= xmin)
                & (raw_cc[:, 0] <= xmax)
                & (raw_cc[:, 1] >= ymin)
                & (raw_cc[:, 1] <= ymax)
            )
            pts_cc = raw_cc[in_cc]
        else:
            pts_cc = np.zeros((0, 2), dtype=np.float64)

        half_span = max(1e-12, xmax - xmin)
        decimals = max(7, int(math.ceil(-math.log10(half_span / max(1, w)))) + 2)
        inc_tol = min(1e-6, max(1e-9, (half_span / max(1, w)) * 0.25))

        all_raw = np.vstack([pts_ll, pts_lc, pts_cc])
        uniq_pts = (
            np.unique(np.round(all_raw, decimals), axis=0) if len(all_raw) > 0 else np.zeros((0, 2))
        )

        gold_pts = self.golden_points_in_box(xmin, xmax, ymin, ymax)
        is_golden = np.zeros(len(uniq_pts), dtype=bool)
        if len(uniq_pts) > 0 and len(gold_pts) > 0:
            gx_s = gold_pts[np.argsort(gold_pts[:, 0])]
            gxs, gys = gx_s[:, 0], gx_s[:, 1]
            lo_idx = np.searchsorted(gxs, uniq_pts[:, 0] - 8.0e-6, side="left")
            hi_idx = np.searchsorted(gxs, uniq_pts[:, 0] + 8.0e-6, side="right")
            best_for_g: dict[int, tuple[float, int]] = {}
            for k in range(len(uniq_pts)):
                a0, a1 = int(lo_idx[k]), int(hi_idx[k])
                if a1 > a0:
                    d2 = (gxs[a0:a1] - uniq_pts[k, 0]) ** 2 + (gys[a0:a1] - uniq_pts[k, 1]) ** 2
                    bi = int(np.argmin(d2))
                    bd2 = float(d2[bi])
                    if bd2 < 6.4e-11:
                        gi = a0 + bi
                        prev = best_for_g.get(gi)
                        if prev is None or bd2 < prev[0]:
                            best_for_g[gi] = (bd2, k)
            for _d2, k in best_for_g.values():
                is_golden[k] = True

        n_lines = np.zeros(len(uniq_pts), dtype=np.int32)
        n_circs = np.zeros(len(uniq_pts), dtype=np.int32)
        if compute_incidences and len(uniq_pts) > 0 and len(uniq_pts) <= 35_000:
            chunk = 1500
            for start in range(0, len(uniq_pts), chunk):
                sl = uniq_pts[start : start + chunk]
                if len(l_idx) > 0:
                    dl = np.abs(sl[:, 0:1] * al[None, :] + sl[:, 1:2] * bl[None, :] + cl[None, :])
                    n_lines[start : start + chunk] = np.sum(dl < inc_tol, axis=1)
                if len(c_idx) > 0:
                    dc = np.abs(
                        np.hypot(sl[:, 0:1] - xc[None, :], sl[:, 1:2] - yc[None, :]) - rc[None, :]
                    )
                    n_circs[start : start + chunk] = np.sum(dc < inc_tol, axis=1)

        return {
            "pts": uniq_pts,
            "n_total_unique": len(uniq_pts),
            "gold_pts": gold_pts,
            "is_golden": is_golden,
            "n_lines": n_lines,
            "n_circles": n_circs,
            "deg": n_lines + n_circs,
        }


_CACHED_CTX: FabricContext | None = None


def get_fabric_context() -> FabricContext:
    """Return a singleton ``FabricContext`` so frame loops reuse loaded signatures."""
    global _CACHED_CTX
    if _CACHED_CTX is None:
        _CACHED_CTX = FabricContext()
    return _CACHED_CTX


def render_microscope_frame(
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    ctx: FabricContext | None = None,
    ss: int = 2,
    line_rgba: tuple[int, int, int, int] = (76, 201, 240, 122),
    circle_rgba: tuple[int, int, int, int] = (232, 121, 249, 134),
    line_w_720: float = 1.25,
    circle_w_720: float = 1.35,
    hi_lines: list[tuple[int, tuple[int, int, int, int], float]] | None = None,
    hi_circles: list[tuple[int, tuple[int, int, int, int], float]] | None = None,
    show_points: bool = True,
    compute_incidences: bool = True,
    dot_radii_720: tuple[float, float, float] = (1.6, 2.5, 3.4),
    beacons: list[BeaconSpec] | None = None,
    beacon_r_720: float = 3.6,
    beacon_font_720: float = 22.0,
    axis_guides: tuple[bool, bool] = (False, False),
) -> tuple[Image.Image, dict[str, object]]:
    """Render one frame-by-frame zero-blur float64 microscope frame at ``(w, h)``."""
    fc = ctx if ctx is not None else get_fabric_context()
    l_idx, c_idx, (xmin, xmax, ymin, ymax) = fc.active_in_box(cx, cy, half_x, w, h)
    pts_data: dict[str, object] | None = None
    if show_points:
        pts_data = fc.solve_box_intersections(
            l_idx, c_idx, xmin, xmax, ymin, ymax, w, compute_incidences=compute_incidences
        )

    sw, sh = w * ss, h * ss
    scale_ss = (w / 1280.0) * ss
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    wd_l = max(1, int(round(line_w_720 * scale_ss)))
    wd_c = max(1, int(round(circle_w_720 * scale_ss)))

    im = Image.new("RGBA", (sw, sh), (*BG_RGB, 255))
    draw = ImageDraw.Draw(im, "RGBA")

    if axis_guides[0] and ymin <= 0.0 <= ymax:
        py0 = (ymax - 0.0) * sc_y
        draw.line([(0.0, py0), (float(sw), py0)], fill=(255, 255, 255, 62), width=max(1, wd_l))
    if axis_guides[1] and xmin <= 0.0 <= xmax:
        px0 = (0.0 - xmin) * sc_x
        draw.line([(px0, 0.0), (px0, float(sh))], fill=(255, 255, 255, 62), width=max(1, wd_l))

    for cid in c_idx:
        draw_exact_circle_arcs_ss(
            draw,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            circle_rgba,
            wd_c,
        )
    for lid in l_idx:
        seg = clip_line_to_rect(
            float(fc.la[lid]), float(fc.lb[lid]), float(fc.lc[lid]), xmin, xmax, ymin, ymax
        )
        if seg is not None:
            (x0, y0), (x1, y1) = seg
            draw.line(
                [
                    ((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                    ((x1 - xmin) * sc_x, (ymax - y1) * sc_y),
                ],
                fill=line_rgba,
                width=wd_l,
            )

    if hi_circles:
        for cid, rgba, w720 in hi_circles:
            draw_exact_circle_arcs_ss(
                draw,
                float(fc.ccx[cid]),
                float(fc.ccy[cid]),
                float(fc.ccr[cid]),
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                rgba,
                max(1, int(round(w720 * scale_ss))),
            )
    if hi_lines:
        for lid, rgba, w720 in hi_lines:
            seg = clip_line_to_rect(
                float(fc.la[lid]), float(fc.lb[lid]), float(fc.lc[lid]), xmin, xmax, ymin, ymax
            )
            if seg is not None:
                (x0, y0), (x1, y1) = seg
                draw.line(
                    [
                        ((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                        ((x1 - xmin) * sc_x, (ymax - y1) * sc_y),
                    ],
                    fill=rgba,
                    width=max(1, int(round(w720 * scale_ss))),
                )

    if pts_data is not None:
        pts: np.ndarray = pts_data["pts"]  # type: ignore[assignment]
        deg: np.ndarray = pts_data["deg"]  # type: ignore[assignment]
        is_g: np.ndarray = pts_data["is_golden"]  # type: ignore[assignment]
        r_ord = max(1.1, dot_radii_720[0] * scale_ss)
        r_hub = max(1.5, dot_radii_720[1] * scale_ss)
        r_gld = max(1.9, dot_radii_720[2] * scale_ss)
        ring_o = max(0.8, 0.85 * scale_ss)
        ring_h = max(1.0, 1.05 * scale_ss)
        ring_g = max(1.2, 1.25 * scale_ss)

        for k in np.where((~is_g) & (deg <= 2))[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_ord + ring_o
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
            draw.ellipse(
                [px - r_ord, py - r_ord, px + r_ord, py + r_ord], fill=(*EXPLORER_WHITE, 228)
            )
        for k in np.where((~is_g) & (deg >= 3))[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_hub + ring_h
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
            draw.ellipse(
                [px - r_hub, py - r_hub, px + r_hub, py + r_hub], fill=(*EXPLORER_TEAL, 255)
            )
        for k in np.where(is_g)[0]:
            px = (float(pts[k, 0]) - xmin) * sc_x
            py = (ymax - float(pts[k, 1])) * sc_y
            ro = r_gld + ring_g
            draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
            draw.ellipse(
                [px - r_gld, py - r_gld, px + r_gld, py + r_gld], fill=(*EXPLORER_GOLD, 255)
            )

    if beacons:
        rr = max(2.2, beacon_r_720 * scale_ss)
        rr_ring = rr + max(1.4, 1.9 * scale_ss)
        fnt_sz = max(14, int(round(beacon_font_720 * scale_ss)))
        sw_h = max(2, int(round(3.6 * scale_ss)))
        for bx, by, lbl, col, off in beacons:
            px = (bx - xmin) * sc_x
            py = (ymax - by) * sc_y
            draw.ellipse(
                [px - rr_ring, py - rr_ring, px + rr_ring, py + rr_ring], fill=(*BG_RGB, 255)
            )
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(*col, 255))
            if lbl:
                _draw_halo_label_ss(
                    draw,
                    bx,
                    by,
                    lbl,
                    xmin,
                    xmax,
                    ymin,
                    ymax,
                    sw,
                    sh,
                    col,
                    offset_px=(off[0] * scale_ss, off[1] * scale_ss),
                    font_size=fnt_sz,
                    stroke_w=sw_h,
                )

    out = im.convert("RGB")
    if ss > 1:
        out = out.resize((w, h), Image.Resampling.LANCZOS)

    info: dict[str, object] = {
        "active_lines": int(len(l_idx)),
        "active_circles": int(len(c_idx)),
        "unique_pts": int(pts_data["n_total_unique"]) if pts_data is not None else 0,
        "golden_pts": int(np.sum(pts_data["is_golden"])) if pts_data is not None else 0,  # type: ignore[arg-type]
        "deg_ge3": int(np.sum(pts_data["deg"] >= 3)) if pts_data is not None else 0,  # type: ignore[operator]
    }
    return out, info


def render_strata_frame(
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    ctx: FabricContext | None = None,
    line_mask_a: np.ndarray | None = None,
    circle_mask_a: np.ndarray | None = None,
    line_mask_b: np.ndarray | None = None,
    circle_mask_b: np.ndarray | None = None,
    rgb_a: tuple[float, float, float] = (56.0, 206.0, 248.0),
    rgb_b: tuple[float, float, float] = (236.0, 86.0, 252.0),
    single_hue: Literal["cyan", "magenta"] | None = None,
    gamma_a: float = 1.55,
    gamma_b: float = 1.58,
    floor_pct: float = 14.0,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
    hi_circles: np.ndarray | list[int] | None = None,
    hi_circle_rgba: tuple[int, int, int, int] = (*EXPLORER_GOLD, 185),
    hi_circle_w_720: float = 1.2,
    hi_lines: np.ndarray | list[int] | None = None,
    hi_line_rgba: tuple[int, int, int, int] = (*EXPLORER_GOLD, 185),
    hi_line_w_720: float = 1.2,
    show_seeds: bool = True,
    seed_radius_720: float = 2.0,
    beacons: list[BeaconSpec] | None = None,
) -> Image.Image:
    """Render one frame-by-frame zero-blur C99 HDR strata frame at native ``(w, h)``."""
    fc = ctx if ctx is not None else get_fabric_context()
    half_y = half_x * h / w
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y

    buf_a = np.zeros((h, w), dtype=np.float32)
    buf_b = np.zeros((h, w), dtype=np.float32)
    if line_mask_a is not None and np.any(line_mask_a):
        accum_lines(
            buf_a,
            fc.la[line_mask_a],
            fc.lb[line_mask_a],
            fc.lc[line_mask_a],
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
        )
    if circle_mask_a is not None and np.any(circle_mask_a):
        accum_circles_fast(
            buf_a,
            fc.ccx[circle_mask_a],
            fc.ccy[circle_mask_a],
            fc.ccr[circle_mask_a],
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
        )

    has_b = (line_mask_b is not None and np.any(line_mask_b)) or (
        circle_mask_b is not None and np.any(circle_mask_b)
    )
    if has_b:
        if line_mask_b is not None and np.any(line_mask_b):
            accum_lines(
                buf_b,
                fc.la[line_mask_b],
                fc.lb[line_mask_b],
                fc.lc[line_mask_b],
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
            )
        if circle_mask_b is not None and np.any(circle_mask_b):
            accum_circles_fast(
                buf_b,
                fc.ccx[circle_mask_b],
                fc.ccy[circle_mask_b],
                fc.ccr[circle_mask_b],
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
            )
        base = _tone_map_dual_hue(
            buf_a,
            buf_b,
            rgb_a,
            rgb_b,
            gamma_a=gamma_a,
            gamma_b=gamma_b,
            floor_pct=floor_pct,
            weight_a=weight_a,
            weight_b=weight_b,
        )
    else:
        hue = single_hue if single_hue is not None else "cyan"
        base = _tone_map_single(buf_a, hue, gamma=gamma_a, floor_pct=floor_pct, weight=weight_a)

    need_ov = (
        (hi_circles is not None and len(hi_circles) > 0)
        or (hi_lines is not None and len(hi_lines) > 0)
        or show_seeds
        or bool(beacons)
    )
    if not need_ov:
        return base

    ss = 2
    sw, sh = w * ss, h * ss
    scale_ss = (w / 1280.0) * ss
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")

    if hi_circles is not None and len(hi_circles) > 0:
        wd_c = max(1, int(round(hi_circle_w_720 * scale_ss)))
        for cid in hi_circles:
            draw_exact_circle_arcs_ss(
                draw,
                float(fc.ccx[cid]),
                float(fc.ccy[cid]),
                float(fc.ccr[cid]),
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                hi_circle_rgba,
                wd_c,
            )
    if hi_lines is not None and len(hi_lines) > 0:
        wd_l = max(1, int(round(hi_line_w_720 * scale_ss)))
        for lid in hi_lines:
            seg = clip_line_to_rect(
                float(fc.la[lid]), float(fc.lb[lid]), float(fc.lc[lid]), xmin, xmax, ymin, ymax
            )
            if seg is not None:
                (x0, y0), (x1, y1) = seg
                draw.line(
                    [
                        ((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                        ((x1 - xmin) * sc_x, (ymax - y1) * sc_y),
                    ],
                    fill=hi_line_rgba,
                    width=wd_l,
                )

    if beacons:
        rr = max(2.2, 3.0 * scale_ss)
        rr_ring = rr + max(1.2, 1.5 * scale_ss)
        fnt_sz = max(14, int(round(19.0 * scale_ss)))
        sw_h = max(2, int(round(3.4 * scale_ss)))
        for bx, by, lbl, col, off in beacons:
            px = (bx - xmin) * sc_x
            py = (ymax - by) * sc_y
            draw.ellipse(
                [px - rr_ring, py - rr_ring, px + rr_ring, py + rr_ring], fill=(*BG_RGB, 255)
            )
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(*col, 255))
            if lbl:
                _draw_halo_label_ss(
                    draw,
                    bx,
                    by,
                    lbl,
                    xmin,
                    xmax,
                    ymin,
                    ymax,
                    sw,
                    sh,
                    col,
                    offset_px=(off[0] * scale_ss, off[1] * scale_ss),
                    font_size=fnt_sz,
                    stroke_w=sw_h,
                )
    elif show_seeds:
        ec = ExplorerCanvas(w, h, ss=2, transparent=True)
        ec.draw_point(
            -0.5, 0.0, cx, cy, half_x, radius_px=seed_radius_720, ring_px=1.0, is_seed=True
        )
        ec.draw_point(
            0.5, 0.0, cx, cy, half_x, radius_px=seed_radius_720, ring_px=1.0, is_seed=True
        )
        return composite_explorer_over_rgb(base, ec.finish())

    ov_1x = ov.resize((w, h), Image.Resampling.LANCZOS)
    return composite_explorer_over_rgb(base, ov_1x)


# ---------------------------------------------------------------------------
# Fast Batched Sub-Pixel Starfield & Alien-World Opening Vistas (Zero Blur)
# ---------------------------------------------------------------------------


def _accum_hits(
    buf_list: list[np.ndarray],
    xs: np.ndarray,
    ys: np.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
) -> int:
    """Collect integer pixel indices inside viewport for batched ``bincount``."""
    if xs.size == 0:
        return 0
    m = (xs >= xmin) & (xs < xmax) & (ys > ymin) & (ys <= ymax)
    if not np.any(m):
        return 0
    xv = xs[m]
    yv = ys[m]
    ix = ((xv - xmin) * (sw / (xmax - xmin))).astype(np.int64)
    iy = ((ymax - yv) * (sh / (ymax - ymin))).astype(np.int64)
    valid = (ix >= 0) & (ix < sw) & (iy >= 0) & (iy < sh)
    if not np.any(valid):
        return 0
    flat = iy[valid] * sw + ix[valid]
    buf_list.append(flat)
    return int(flat.size)


def _flush_hits(counts: np.ndarray, buf_list: list[np.ndarray], sw: int, sh: int) -> None:
    if not buf_list:
        return
    all_idx = np.concatenate(buf_list)
    buf_list.clear()
    counts += np.bincount(all_idx, minlength=sw * sh)


def accum_intersections_ss(
    fc: FabricContext,
    l_idx: np.ndarray,
    c_idx: np.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
    *,
    block_ll: int = 256,
    block_lc: int = 128,
    block_cc: int = 128,
) -> tuple[np.ndarray, dict[str, int]]:
    """Fast batched float64 exact ``LL + LC + CC`` sub-pixel hit counter (zero blur)."""
    counts = np.zeros(sw * sh, dtype=np.float32)
    pending: list[np.ndarray] = []
    pending_n = 0
    flush_at = 4_000_000
    al, bl, cl = fc.la[l_idx], fc.lb[l_idx], fc.lc[l_idx]
    xc, yc, rc = fc.ccx[c_idx], fc.ccy[c_idx], fc.ccr[c_idx]
    nl, nc = len(l_idx), len(c_idx)
    hits_ll = 0
    hits_lc = 0
    hits_cc = 0

    for i0 in range(0, nl, block_ll):
        i1 = min(nl, i0 + block_ll)
        ai, bi, ci = al[i0:i1], bl[i0:i1], cl[i0:i1]
        for j0 in range(i0, nl, block_ll):
            j1 = min(nl, j0 + block_ll)
            aj, bj, cj = al[j0:j1], bl[j0:j1], cl[j0:j1]
            det = ai[:, None] * bj[None, :] - bi[:, None] * aj[None, :]
            mask = np.abs(det) > 1e-11
            if i0 == j0:
                mask &= np.triu(np.ones(det.shape, dtype=bool), k=1)
            if not np.any(mask):
                continue
            ii, jj = np.nonzero(mask)
            dv = det[ii, jj]
            xv = (bi[ii] * cj[jj] - bj[jj] * ci[ii]) / dv
            yv = (ci[ii] * aj[jj] - cj[jj] * ai[ii]) / dv
            got = _accum_hits(pending, xv, yv, xmin, xmax, ymin, ymax, sw, sh)
            hits_ll += got
            pending_n += got
            if pending_n >= flush_at:
                _flush_hits(counts, pending, sw, sh)
                pending_n = 0

    for i0 in range(0, nl, block_lc):
        i1 = min(nl, i0 + block_lc)
        ai, bi, ci = al[i0:i1], bl[i0:i1], cl[i0:i1]
        for j0 in range(0, nc, block_lc * 2):
            j1 = min(nc, j0 + block_lc * 2)
            xj, yj, rj = xc[j0:j1], yc[j0:j1], rc[j0:j1]
            dist = ai[:, None] * xj[None, :] + bi[:, None] * yj[None, :] + ci[:, None]
            mask = np.abs(dist) <= rj[None, :] + 1e-11
            if not np.any(mask):
                continue
            ii, jj = np.nonzero(mask)
            dv = dist[ii, jj]
            px0 = xj[jj] - ai[ii] * dv
            py0 = yj[jj] - bi[ii] * dv
            hv = np.sqrt(np.maximum(0.0, rj[jj] * rj[jj] - dv * dv))
            tx = -bi[ii]
            ty = ai[ii]
            g1 = _accum_hits(pending, px0 + tx * hv, py0 + ty * hv, xmin, xmax, ymin, ymax, sw, sh)
            g2 = _accum_hits(pending, px0 - tx * hv, py0 - ty * hv, xmin, xmax, ymin, ymax, sw, sh)
            hits_lc += g1 + g2
            pending_n += g1 + g2
            if pending_n >= flush_at:
                _flush_hits(counts, pending, sw, sh)
                pending_n = 0

    for i0 in range(0, nc, block_cc):
        i1 = min(nc, i0 + block_cc)
        xi, yi, ri = xc[i0:i1], yc[i0:i1], rc[i0:i1]
        for j0 in range(i0, nc, block_cc):
            j1 = min(nc, j0 + block_cc)
            xj, yj, rj = xc[j0:j1], yc[j0:j1], rc[j0:j1]
            dx = xj[None, :] - xi[:, None]
            dy = yj[None, :] - yi[:, None]
            d = np.hypot(dx, dy)
            rsum = ri[:, None] + rj[None, :]
            rdiff = np.abs(ri[:, None] - rj[None, :])
            mask = (d > 1e-11) & (d <= rsum + 1e-11) & (d >= rdiff - 1e-11)
            if i0 == j0:
                mask &= np.triu(np.ones(d.shape, dtype=bool), k=1)
            if not np.any(mask):
                continue
            ii, jj = np.nonzero(mask)
            dv = d[ii, jj]
            dxv = dx[ii, jj]
            dyv = dy[ii, jj]
            r1 = ri[ii]
            r2 = rj[jj]
            av = (r1 * r1 - r2 * r2 + dv * dv) / (2.0 * dv)
            hv = np.sqrt(np.maximum(0.0, r1 * r1 - av * av))
            ux = dxv / dv
            uy = dyv / dv
            mx = xi[ii] + av * ux
            my = yi[ii] + av * uy
            g1 = _accum_hits(pending, mx - uy * hv, my + ux * hv, xmin, xmax, ymin, ymax, sw, sh)
            g2 = _accum_hits(pending, mx + uy * hv, my - ux * hv, xmin, xmax, ymin, ymax, sw, sh)
            hits_cc += g1 + g2
            pending_n += g1 + g2
            if pending_n >= flush_at:
                _flush_hits(counts, pending, sw, sh)
                pending_n = 0

    _flush_hits(counts, pending, sw, sh)
    return counts.reshape((sh, sw)), {
        "ll": hits_ll,
        "lc": hits_lc,
        "cc": hits_cc,
        "total": hits_ll + hits_lc + hits_cc,
    }


def solve_intersections_xy_in_box(
    fc: FabricContext,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    *,
    block_ll: int = 256,
    block_lc: int = 128,
    block_cc: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-solve exact float64 ``(xs, ys)`` ``LL + LC + CC`` hits inside a world box."""
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    diag = math.hypot(0.5 * (xmax - xmin), 0.5 * (ymax - ymin))
    l_idx = np.where(np.abs(fc.la * cx + fc.lb * cy + fc.lc) <= diag + 1e-8)[0]
    hx = 0.5 * (xmax - xmin)
    hy = 0.5 * (ymax - ymin)
    d_min = np.hypot(
        np.maximum(0.0, np.abs(fc.ccx - cx) - hx),
        np.maximum(0.0, np.abs(fc.ccy - cy) - hy),
    )
    d_max = np.hypot(np.abs(fc.ccx - cx) + hx, np.abs(fc.ccy - cy) + hy)
    c_idx = np.where((fc.ccr >= d_min - 1e-8) & (fc.ccr <= d_max + 1e-8))[0]

    al, bl, cl = fc.la[l_idx], fc.lb[l_idx], fc.lc[l_idx]
    xc, yc, rc = fc.ccx[c_idx], fc.ccy[c_idx], fc.ccr[c_idx]
    nl, nc = len(l_idx), len(c_idx)
    xs_parts: list[np.ndarray] = []
    ys_parts: list[np.ndarray] = []

    def _keep(xv: np.ndarray, yv: np.ndarray) -> None:
        if xv.size == 0:
            return
        m = (xv >= xmin) & (xv < xmax) & (yv > ymin) & (yv <= ymax)
        if np.any(m):
            xs_parts.append(xv[m].astype(np.float64, copy=False))
            ys_parts.append(yv[m].astype(np.float64, copy=False))

    for i0 in range(0, nl, block_ll):
        i1 = min(nl, i0 + block_ll)
        ai, bi, ci = al[i0:i1], bl[i0:i1], cl[i0:i1]
        for j0 in range(i0, nl, block_ll):
            j1 = min(nl, j0 + block_ll)
            aj, bj, cj = al[j0:j1], bl[j0:j1], cl[j0:j1]
            det = ai[:, None] * bj[None, :] - bi[:, None] * aj[None, :]
            mask = np.abs(det) > 1e-11
            if i0 == j0:
                mask &= np.triu(np.ones(det.shape, dtype=bool), k=1)
            if not np.any(mask):
                continue
            ii, jj = np.nonzero(mask)
            dv = det[ii, jj]
            _keep(
                (bi[ii] * cj[jj] - bj[jj] * ci[ii]) / dv,
                (ci[ii] * aj[jj] - cj[jj] * ai[ii]) / dv,
            )

    for i0 in range(0, nl, block_lc):
        i1 = min(nl, i0 + block_lc)
        ai, bi, ci = al[i0:i1], bl[i0:i1], cl[i0:i1]
        for j0 in range(0, nc, block_lc * 2):
            j1 = min(nc, j0 + block_lc * 2)
            xj, yj, rj = xc[j0:j1], yc[j0:j1], rc[j0:j1]
            dist = ai[:, None] * xj[None, :] + bi[:, None] * yj[None, :] + ci[:, None]
            mask = np.abs(dist) <= rj[None, :] + 1e-11
            if not np.any(mask):
                continue
            ii, jj = np.nonzero(mask)
            dv = dist[ii, jj]
            px0 = xj[jj] - ai[ii] * dv
            py0 = yj[jj] - bi[ii] * dv
            hv = np.sqrt(np.maximum(0.0, rj[jj] * rj[jj] - dv * dv))
            tx, ty = -bi[ii], ai[ii]
            _keep(px0 + tx * hv, py0 + ty * hv)
            _keep(px0 - tx * hv, py0 - ty * hv)

    for i0 in range(0, nc, block_cc):
        i1 = min(nc, i0 + block_cc)
        xi, yi, ri = xc[i0:i1], yc[i0:i1], rc[i0:i1]
        for j0 in range(i0, nc, block_cc):
            j1 = min(nc, j0 + block_cc)
            xj, yj, rj = xc[j0:j1], yc[j0:j1], rc[j0:j1]
            dx = xj[None, :] - xi[:, None]
            dy = yj[None, :] - yi[:, None]
            d = np.hypot(dx, dy)
            mask = (
                (d > 1e-11)
                & (d <= ri[:, None] + rj[None, :] + 1e-11)
                & (d >= np.abs(ri[:, None] - rj[None, :]) - 1e-11)
            )
            if i0 == j0:
                mask &= np.triu(np.ones(d.shape, dtype=bool), k=1)
            if not np.any(mask):
                continue
            ii, jj = np.nonzero(mask)
            dv = d[ii, jj]
            r1, r2 = ri[ii], rj[jj]
            av = (r1 * r1 - r2 * r2 + dv * dv) / (2.0 * dv)
            hv = np.sqrt(np.maximum(0.0, r1 * r1 - av * av))
            ux, uy = dx[ii, jj] / dv, dy[ii, jj] / dv
            mx, my = xi[ii] + av * ux, yi[ii] + av * uy
            _keep(mx - uy * hv, my + ux * hv)
            _keep(mx + uy * hv, my - ux * hv)

    if not xs_parts:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    return (
        np.ascontiguousarray(np.concatenate(xs_parts), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(ys_parts), dtype=np.float64),
    )


def project_intersections_xy_ss(
    xs: np.ndarray,
    ys: np.ndarray,
    weights_1: np.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
) -> np.ndarray:
    """Project pre-solved ``(xs, ys)`` onto ``(sh, sw)`` via C99 ``accum_points``."""
    buf = np.zeros((sh, sw), dtype=np.float32)
    if xs.size > 0:
        accum_points(
            buf,
            xs,
            ys,
            weights_1[: xs.size],
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            reflect_d2=False,
        )
    return buf


def _tone_map_stars_1x(
    star_ss: np.ndarray,
    *,
    ss: int = 2,
    min_hits: float = 2.0,
    single_alpha: float = 0.0,
    hub_boost: float = 1.0,
    gamma: float = 1.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Max-pool ``ss x ss`` sub-pixel star counts -> deep-obsidian pinpoint stars (zero blur)."""
    sh, sw = star_ss.shape
    h, w = sh // ss, sw // ss
    pooled = star_ss.reshape(h, ss, w, ss).max(axis=(1, 3))
    s = np.log1p(np.maximum(0.0, pooled - (min_hits - 1.0)))
    t = np.clip(s / 5.2, 0.0, 1.0) ** gamma

    alpha = np.zeros_like(pooled, dtype=np.float32)
    if single_alpha > 0.0:
        alpha[pooled >= 1.0] = single_alpha
    m_hi = pooled >= min_hits
    alpha[m_hi] = np.clip(0.24 + 0.76 * t[m_hi], 0.0, 1.0)
    alpha *= hub_boost

    w_hub = np.clip((pooled - min_hits) / 16.0, 0.0, 1.0)
    w_core = np.clip((pooled - 24.0) / 140.0, 0.0, 1.0)
    r = (195.0 * (1.0 - w_hub) + 148.0 * w_hub) * (1.0 - w_core) + 255.0 * w_core
    g = (218.0 * (1.0 - w_hub) + 238.0 * w_hub) * (1.0 - w_core) + 230.0 * w_core
    b = (244.0 * (1.0 - w_hub) + 255.0 * w_hub) * (1.0 - w_core) + 162.0 * w_core
    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    return rgb, np.clip(alpha, 0.0, 1.0)


def _composite_stars(
    base_rgb: Image.Image,
    star_ss: np.ndarray,
    *,
    ss: int = 2,
    min_hits: float = 2.0,
    single_alpha: float = 0.0,
    hub_boost: float = 1.0,
    gamma: float = 1.35,
) -> Image.Image:
    base_arr = np.asarray(base_rgb, dtype=np.float32)
    s_rgb, s_a = _tone_map_stars_1x(
        star_ss,
        ss=ss,
        min_hits=min_hits,
        single_alpha=single_alpha,
        hub_boost=hub_boost,
        gamma=gamma,
    )
    out = np.clip(base_arr + s_rgb * s_a[:, :, None], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


tone_map_stars_1x = _tone_map_stars_1x
composite_stars = _composite_stars


def render_c99_dual_fabric(
    fc: FabricContext,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    gamma_l: float = 1.48,
    gamma_c: float = 1.46,
    floor_pct: float = 11.0,
    weight_l: float = 1.0,
    weight_c: float = 1.0,
) -> Image.Image:
    """Render native exact-viewport dual cyan/magenta C99 Level-3 fabric."""
    half_y = half_x * h / w
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    bl = np.zeros((h, w), dtype=np.float32)
    bc = np.zeros((h, w), dtype=np.float32)
    accum_lines(bl, fc.la, fc.lb, fc.lc, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    accum_circles_fast(bc, fc.ccx, fc.ccy, fc.ccr, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)

    def _map(buf: np.ndarray, gamma: float, weight: float) -> np.ndarray:
        nz = buf[buf > 0]
        if nz.size == 0 or weight <= 1e-4:
            return np.zeros_like(buf)
        lo = float(np.percentile(nz, floor_pct))
        hi = max(lo + 1.0, float(np.percentile(nz, 99.65)))
        sc = np.maximum(0.0, buf - lo) * (8.6 / (hi - lo))
        return (np.clip(np.log1p(sc) / math.log1p(12.2), 0.0, 1.0) ** gamma) * weight

    vl = _map(bl, gamma_l, weight_l)
    vc = _map(bc, gamma_c, weight_c)
    mx = np.maximum(vl, vc) + 1e-6
    dl = vl * (vl / mx) ** 0.45
    dc = vc * (vc / mx) ** 0.45
    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + dl * 64.0 + dc * 228.0
    rgb[:, :, 1] = BG_RGB[1] + dl * 204.0 + dc * 88.0
    rgb[:, :, 2] = BG_RGB[2] + dl * 246.0 + dc * 248.0
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def pairwise_kiss_points(
    csigs: np.ndarray, cids: list[int], tol: float = 1e-6
) -> list[tuple[float, float]]:
    """Return exact external pairwise tangency points among ``cids``."""
    pts: list[tuple[float, float]] = []
    n = len(cids)
    for i in range(n):
        x1, y1, r1 = (float(csigs[cids[i], k]) for k in range(3))
        for j in range(i + 1, n):
            x2, y2, r2 = (float(csigs[cids[j], k]) for k in range(3))
            dx, dy = x2 - x1, y2 - y1
            d = math.hypot(dx, dy)
            if abs(d - (r1 + r2)) < tol and d > 1e-12:
                pts.append((x1 + dx * (r1 / d), y1 + dy * (r1 / d)))
    return pts


def dedup_pts(pts: list[tuple[float, float]], tol: float = 1e-5) -> list[tuple[float, float]]:
    """Deduplicate 2D points within Euclidean tolerance ``tol``."""
    uniq: list[tuple[float, float]] = []
    t2 = tol * tol
    for x, y in pts:
        if all((x - ux) ** 2 + (y - uy) ** 2 > t2 for ux, uy in uniq):
            uniq.append((x, y))
    return uniq


def find_axial_pentagons_decagons(
    lsigs: np.ndarray, csigs: np.ndarray
) -> tuple[list[tuple[str, float, float, float, float]], list[tuple[int, float, float, float]]]:
    """Identify all 96 exact axial pentagons and 4 exact decagons in Level 3."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    c36, c72 = phi / 2.0, 1.0 / (2.0 * phi)
    vert_x = -lsigs[np.abs(lsigs[:, 1]) < 1e-10, 2] / lsigs[np.abs(lsigs[:, 1]) < 1e-10, 0]
    horiz_y = -lsigs[np.abs(lsigs[:, 0]) < 1e-10, 2] / lsigs[np.abs(lsigs[:, 0]) < 1e-10, 1]

    pentagons: list[tuple[str, float, float, float, float]] = []
    decagons: list[tuple[int, float, float, float]] = []
    for cid in range(len(csigs)):
        cx_i, cy_i, r_i = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
        for sgn in (1.0, -1.0):
            if (
                np.min(np.abs(vert_x - (cx_i + sgn * r_i * c72))) < 1e-9
                and np.min(np.abs(vert_x - (cx_i - sgn * r_i * c36))) < 1e-9
                and np.min(np.abs(horiz_y - cy_i)) < 1e-9
            ):
                pentagons.append(("H", cx_i, cy_i, r_i, sgn))
            if (
                np.min(np.abs(horiz_y - (cy_i + sgn * r_i * c72))) < 1e-9
                and np.min(np.abs(horiz_y - (cy_i - sgn * r_i * c36))) < 1e-9
                and np.min(np.abs(vert_x - cx_i)) < 1e-9
            ):
                pentagons.append(("V", cx_i, cy_i, r_i, sgn))
        if (
            np.min(np.abs(vert_x - (cx_i + r_i * c72))) < 1e-9
            and np.min(np.abs(vert_x - (cx_i - r_i * c72))) < 1e-9
            and np.min(np.abs(vert_x - (cx_i + r_i * c36))) < 1e-9
            and np.min(np.abs(vert_x - (cx_i - r_i * c36))) < 1e-9
            and np.min(np.abs(horiz_y - cy_i)) < 1e-9
        ):
            decagons.append((cid, cx_i, cy_i, r_i))
    return pentagons, decagons


def load_opening_discovery_bundle(fc: FabricContext) -> dict[str, object]:
    """Pre-compute Descartes quads, polygon traces, and axial pentagons/decagons once."""
    demos_dir = str(_REPO_ROOT / "demos")
    if demos_dir not in sys.path:
        sys.path.insert(0, demos_dir)
    from export_l3_discoveries_svgs import (  # type: ignore[import-not-found]
        _draw_ngon_trace,
        _find_descartes_quads,
        _load_context,
    )

    ctx = _load_context()
    kf04_kisses = dedup_pts(
        pairwise_kiss_points(fc.csigs, [12, 816, 821, 404])
        + pairwise_kiss_points(fc.csigs, [44, 47, 4134, 404])
    )
    quads = _find_descartes_quads(ctx["csigs"])
    outer_ids: set[int] = set()
    soddy_ids: set[int] = set()
    all_kisses: list[tuple[float, float]] = []
    for quad in quads:
        all_kisses.extend(pairwise_kiss_points(fc.csigs, list(quad)))
        for cid in quad:
            if float(fc.ccr[cid]) < 0.5:
                soddy_ids.add(int(cid))
            else:
                outer_ids.add(int(cid))
    kf05_kisses = dedup_pts(all_kisses)

    v24_0, l24_0, _ = _draw_ngon_trace(ctx, 0, 24, 0.0)
    v24_s, _l24_s, _ = _draw_ngon_trace(ctx, 239, 24, 0.0)
    v15_13, l15_13, _ = _draw_ngon_trace(ctx, 13, 15, 78.0)
    v10_26, l10_26, _ = _draw_ngon_trace(ctx, 26, 10, 90.0)
    v5_26 = [v10_26[i] for i in range(0, 10, 2)]
    cut_lids = sorted(set(l24_0) | set(l15_13) | set(l10_26))
    main_verts = dedup_pts([*v24_0, *v15_13, *v10_26], tol=1e-4)

    pentagons, decagons = find_axial_pentagons_decagons(fc.lsigs, fc.csigs)
    return {
        "kf04_kisses": kf04_kisses,
        "kf05": {
            "quads": quads,
            "outer_ids": sorted(outer_ids),
            "soddy_ids": sorted(soddy_ids),
            "uniq_kisses": kf05_kisses,
        },
        "kf06": {
            "cut_lids": cut_lids,
            "v15_13": v15_13,
            "v10_26": v10_26,
            "v5_26": v5_26,
            "v24_0": v24_0,
            "v24_s": v24_s,
            "main_verts": main_verts,
        },
        "pentagons": pentagons,
        "decagons": decagons,
    }


def _draw_jewel_seeds_wh(
    img: Image.Image,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    radius_px: float = 1.6,
    ring_px: float = 0.9,
    seeds: tuple[str, ...] = ("A", "B"),
) -> Image.Image:
    ec = ExplorerCanvas(w, h, ss=2, transparent=True)
    if "A" in seeds:
        ec.draw_point(-0.5, 0.0, cx, cy, half_x, radius_px=radius_px, ring_px=ring_px, is_seed=True)
    if "B" in seeds:
        ec.draw_point(0.5, 0.0, cx, cy, half_x, radius_px=radius_px, ring_px=ring_px, is_seed=True)
    return composite_explorer_over_rgb(img, ec.finish())


def _draw_explorer_pt_ss(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
    *,
    ss: int = 2,
    qhd_scale: float = 1.0,
    radius_px: float = 3.2,
    ring_px: float = 1.6,
    fill: tuple[int, int, int] = EXPLORER_WHITE,
    alpha: int = 255,
) -> None:
    if alpha <= 2 or not (xmin - 0.1 <= x <= xmax + 0.1 and ymin - 0.1 <= y <= ymax + 0.1):
        return
    px = (x - xmin) / (xmax - xmin) * sw
    py = (ymax - y) / (ymax - ymin) * sh
    rr = max(1.0, radius_px * qhd_scale * ss)
    ro = rr + max(0.8, ring_px * qhd_scale * ss)
    draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, alpha))
    draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(*fill, alpha))


def _draw_poly_ss(
    draw: ImageDraw.ImageDraw,
    verts: list[tuple[float, float]],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
    stroke_rgba: tuple[int, int, int, int],
    width_ss: int,
    fill_rgba: tuple[int, int, int, int] | None = None,
    order: list[int] | None = None,
) -> None:
    if stroke_rgba[3] <= 2 and (fill_rgba is None or fill_rgba[3] <= 2):
        return
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    idx = order if order is not None else list(range(len(verts)))
    pts = [((verts[i][0] - xmin) * sc_x, (ymax - verts[i][1]) * sc_y) for i in idx]
    if fill_rgba is not None and fill_rgba[3] > 2:
        draw.polygon(pts, fill=fill_rgba)
    if stroke_rgba[3] > 2:
        draw.line([*pts, pts[0]], fill=stroke_rgba, width=max(1, width_ss), joint="curve")


def _sw_px(px_qhd_ss: float, qhd_scale: float) -> int:
    return max(1, int(round(px_qhd_ss * qhd_scale)))


def render_open_kf01_archipelago(
    fc: FabricContext,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    star_cloud: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Image.Image:
    """KF 01: Binary micro-Vesica archipelago (zero text, zero blur)."""
    ss = 2
    sw, sh = w * ss, h * ss
    qs = w / 2560.0
    li, ci, (xmin, xmax, ymin, ymax) = fc.active_in_box(cx, cy, half_x, w, h)
    ov = Image.new("RGBA", (sw, sh), (*BG_RGB, 255))
    draw = ImageDraw.Draw(ov, "RGBA")
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)

    for cid in ci:
        draw_exact_circle_arcs_ss(
            draw,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (232, 121, 249, 44),
            _sw_px(1.0, qs),
        )
    for lid in li:
        seg = clip_line_to_rect(
            float(fc.la[lid]), float(fc.lb[lid]), float(fc.lc[lid]), xmin, xmax, ymin, ymax
        )
        if seg is not None:
            (x0, y0), (x1, y1) = seg
            draw.line(
                [
                    ((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                    ((x1 - xmin) * sc_x, (ymax - y1) * sc_y),
                ],
                fill=(76, 201, 240, 42),
                width=_sw_px(1.0, qs),
            )
    for cid in ci:
        if float(fc.ccr[cid]) <= 0.19:
            draw_exact_circle_arcs_ss(
                draw,
                float(fc.ccx[cid]),
                float(fc.ccy[cid]),
                float(fc.ccr[cid]),
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                (244, 114, 255, 138),
                _sw_px(2.0, qs),
            )
    for cid in (11741, 11742, 9456, 9457):
        draw_exact_circle_arcs_ss(
            draw,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_GOLD, 210),
            _sw_px(3.0, qs),
        )

    base = ov.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    if star_cloud is not None:
        stars = project_intersections_xy_ss(
            star_cloud[0], star_cloud[1], star_cloud[2], xmin, xmax, ymin, ymax, sw, sh
        )
    else:
        stars, _ = accum_intersections_ss(fc, li, ci, xmin, xmax, ymin, ymax, sw, sh)
    return _composite_stars(
        base, stars, ss=ss, min_hits=2.0, single_alpha=0.05, hub_boost=0.92, gamma=1.28
    )


def render_open_kf02_caverns(
    fc: FabricContext,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    star_cloud: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Image.Image:
    """KF 02: Asymmetric caustic caverns & intersection valley (zero text, Seed B)."""
    ss = 2
    sw, sh = w * ss, h * ss
    li, ci, (xmin, xmax, ymin, ymax) = fc.active_in_box(cx, cy, half_x, w, h)
    base = render_c99_dual_fabric(
        fc, cx, cy, half_x, w, h, gamma_l=1.38, gamma_c=1.34, floor_pct=16.0, weight_l=0.96
    )
    if star_cloud is not None:
        stars = project_intersections_xy_ss(
            star_cloud[0], star_cloud[1], star_cloud[2], xmin, xmax, ymin, ymax, sw, sh
        )
    else:
        stars, _ = accum_intersections_ss(fc, li, ci, xmin, xmax, ymin, ymax, sw, sh)
    out = _composite_stars(
        base, stars, ss=ss, min_hits=3.0, single_alpha=0.0, hub_boost=0.90, gamma=1.32
    )
    return _draw_jewel_seeds_wh(
        out, cx, cy, half_x, w, h, radius_px=2.0, ring_px=1.05, seeds=("B",)
    )


def render_open_kf03_crown(
    fc: FabricContext,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    star_cloud: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Image.Image:
    """KF 03: Bilateral Vesica crown & whispering-gallery cathedral (zero text)."""
    ss = 2
    sw, sh = w * ss, h * ss
    li, ci, (xmin, xmax, ymin, ymax) = fc.active_in_box(cx, cy, half_x, w, h)
    base = render_c99_dual_fabric(
        fc, cx, cy, half_x, w, h, gamma_l=1.38, gamma_c=1.34, floor_pct=17.0, weight_l=0.96
    )
    if star_cloud is not None:
        stars = project_intersections_xy_ss(
            star_cloud[0], star_cloud[1], star_cloud[2], xmin, xmax, ymin, ymax, sw, sh
        )
    else:
        stars, _ = accum_intersections_ss(fc, li, ci, xmin, xmax, ymin, ymax, sw, sh)
    return _composite_stars(
        base, stars, ss=ss, min_hits=3.0, single_alpha=0.0, hub_boost=0.92, gamma=1.30
    )


def render_open_kf04_soddy_b(
    fc: FabricContext,
    bundle: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    reveal_u: float = 1.0,
) -> Image.Image:
    """KF 04: Double Descartes hexagram & golden Soddy C404 at Seed B (zero text)."""
    ss = 2
    sw, sh = w * ss, h * ss
    qs = w / 2560.0
    hy = half_x * h / w
    xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
    base = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        half_x,
        w,
        h,
        gamma_l=1.48,
        gamma_c=1.44,
        floor_pct=14.0,
        weight_l=0.52,
        weight_c=0.55,
    )
    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    rv = smoothstep(reveal_u)
    rv_c = smoothstep(clamp01((reveal_u - 0.12) / 0.88))
    rv_p = smoothstep(clamp01((reveal_u - 0.35) / 0.65))

    sx = (float(fc.ccx[404]) - xmin) / (xmax - xmin) * sw
    sy = (ymax - float(fc.ccy[404])) / (ymax - ymin) * sh
    sr = float(fc.ccr[404]) / (xmax - xmin) * sw
    draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(*EXPLORER_GOLD, int(round(22 * rv))))

    for cid in (12, 816, 821):
        draw_exact_circle_arcs_ss(
            draw,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_LINE, int(round(238 * rv_c))),
            _sw_px(5.0, qs),
        )
    for cid in (44, 47, 4134):
        draw_exact_circle_arcs_ss(
            draw,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_CIRCLE, int(round(225 * rv_c))),
            _sw_px(4.0, qs),
        )
    draw_exact_circle_arcs_ss(
        draw,
        float(fc.ccx[404]),
        float(fc.ccy[404]),
        float(fc.ccr[404]),
        xmin,
        xmax,
        ymin,
        ymax,
        sw,
        sh,
        (*EXPLORER_GOLD, int(round(250 * rv))),
        _sw_px(6.0, qs),
    )
    k_pts: list[tuple[float, float]] = bundle["kf04_kisses"]  # type: ignore[assignment]
    if rv_p > 0.02:
        for kx, ky in k_pts:
            _draw_explorer_pt_ss(
                draw,
                kx,
                ky,
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                ss=ss,
                qhd_scale=qs,
                radius_px=3.8,
                ring_px=1.9,
                alpha=int(round(255 * rv_p)),
            )
    out = composite_explorer_over_rgb(base, ov.resize((w, h), Image.Resampling.LANCZOS))
    return _draw_jewel_seeds_wh(out, cx, cy, half_x, w, h, radius_px=3.4, ring_px=1.7, seeds=("B",))


def render_open_kf05_crown_8(
    fc: FabricContext,
    bundle: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    reveal_u: float = 1.0,
) -> Image.Image:
    """KF 05: Molecular crown of all 8 external Descartes Soddy quads (zero text)."""
    ss = 2
    sw, sh = w * ss, h * ss
    qs = w / 2560.0
    hy = half_x * h / w
    xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
    base = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        half_x,
        w,
        h,
        gamma_l=1.42,
        gamma_c=1.38,
        floor_pct=14.0,
        weight_l=0.45,
        weight_c=0.47,
    )
    info = bundle["kf05"]
    outer_ids: list[int] = info["outer_ids"]  # type: ignore[index]
    soddy_ids: list[int] = info["soddy_ids"]  # type: ignore[index]
    uniq_kisses: list[tuple[float, float]] = info["uniq_kisses"]  # type: ignore[index]

    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    rv = smoothstep(reveal_u)
    rv_out = smoothstep(clamp01((reveal_u - 0.15) / 0.85))
    rv_k = smoothstep(clamp01((reveal_u - 0.35) / 0.65))
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)

    for gx in (-0.5, 0.5):
        draw_exact_circle_arcs_ss(
            draw,
            gx,
            0.0,
            1.0,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_CIRCLE, 120),
            _sw_px(3.0, qs),
        )
    for sid in soddy_ids:
        sx_w, sy_w, sr_w = float(fc.ccx[sid]), float(fc.ccy[sid]), float(fc.ccr[sid])
        is_ab = abs(sy_w) < 1e-6 and abs(abs(sx_w) - 0.5) < 1e-6
        col = EXPLORER_GOLD if is_ab else EXPLORER_TEAL
        px = (sx_w - xmin) * sc_x
        py = (ymax - sy_w) * sc_y
        pr = sr_w * sc_x
        al_f = int(round((30 if is_ab else 24) * rv))
        draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(*col, al_f))
    if rv_out > 0.02:
        al_o = int(round(165 * rv_out))
        for cid in outer_ids:
            draw_exact_circle_arcs_ss(
                draw,
                float(fc.ccx[cid]),
                float(fc.ccy[cid]),
                float(fc.ccr[cid]),
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                (*EXPLORER_LINE, al_o),
                _sw_px(3.0, qs),
            )
    for sid in soddy_ids:
        sx_w, sy_w, sr_w = float(fc.ccx[sid]), float(fc.ccy[sid]), float(fc.ccr[sid])
        is_ab = abs(sy_w) < 1e-6 and abs(abs(sx_w) - 0.5) < 1e-6
        col = EXPLORER_GOLD if is_ab else EXPLORER_TEAL
        draw_exact_circle_arcs_ss(
            draw,
            sx_w,
            sy_w,
            sr_w,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*col, int(round(245 * rv))),
            _sw_px(5.0, qs),
        )
    if rv_k > 0.02:
        al_k = int(round(255 * rv_k))
        for kx, ky in uniq_kisses:
            _draw_explorer_pt_ss(
                draw,
                kx,
                ky,
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                ss=ss,
                qhd_scale=qs,
                radius_px=3.1,
                ring_px=1.5,
                alpha=al_k,
            )
    out = composite_explorer_over_rgb(base, ov.resize((w, h), Image.Resampling.LANCZOS))
    return _draw_jewel_seeds_wh(
        out, cx, cy, half_x, w, h, radius_px=3.2, ring_px=1.6, seeds=("A", "B")
    )


def render_open_kf06_polygons(
    fc: FabricContext,
    bundle: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    reveal_u: float = 1.0,
) -> Image.Image:
    """KF 06: C13 15-gon, C26 5/10-gon & pentagram, C0/C239 24-gons (zero text)."""
    ss = 2
    sw, sh = w * ss, h * ss
    qs = w / 2560.0
    hy = half_x * h / w
    xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
    base = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        half_x,
        w,
        h,
        gamma_l=1.58,
        gamma_c=1.54,
        floor_pct=14.0,
        weight_l=0.35,
        weight_c=0.35,
    )
    info = bundle["kf06"]
    cut_lids: list[int] = info["cut_lids"]  # type: ignore[index]
    v15_13: list[tuple[float, float]] = info["v15_13"]  # type: ignore[index]
    v10_26: list[tuple[float, float]] = info["v10_26"]  # type: ignore[index]
    v5_26: list[tuple[float, float]] = info["v5_26"]  # type: ignore[index]
    v24_0: list[tuple[float, float]] = info["v24_0"]  # type: ignore[index]
    v24_s: list[tuple[float, float]] = info["v24_s"]  # type: ignore[index]
    main_verts: list[tuple[float, float]] = info["main_verts"]  # type: ignore[index]

    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    rv_l = smoothstep(clamp01(reveal_u / 0.45))
    rv_p = smoothstep(clamp01((reveal_u - 0.25) / 0.75))
    n_cuts = len(cut_lids)

    for idx_l, lid in enumerate(cut_lids):
        if reveal_u < 0.99 and idx_l / max(1, n_cuts) > rv_l * 1.15:
            continue
        seg = clip_line_to_rect(
            float(fc.la[lid]), float(fc.lb[lid]), float(fc.lc[lid]), xmin, xmax, ymin, ymax
        )
        if seg is not None:
            (x0, y0), (x1, y1) = seg
            draw.line(
                [
                    ((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                    ((x1 - xmin) * sc_x, (ymax - y1) * sc_y),
                ],
                fill=(76, 201, 240, int(round(96 * max(0.35, rv_l)))),
                width=_sw_px(2.0, qs),
            )

    for cid, col, w_ss in (
        (26, (*EXPLORER_LINE, 185), 4.0),
        (13, (*EXPLORER_TEAL, 195), 4.0),
        (0, (*EXPLORER_CIRCLE, 175), 3.0),
        (239, (*EXPLORER_CIRCLE, 185), 3.0),
    ):
        draw_exact_circle_arcs_ss(
            draw,
            float(fc.ccx[cid]),
            float(fc.ccy[cid]),
            float(fc.ccr[cid]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (col[0], col[1], col[2], int(round(col[3] * max(0.15, rv_p)))),
            _sw_px(w_ss, qs),
        )

    if rv_p > 0.02:
        _draw_poly_ss(
            draw,
            v15_13,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_TEAL, int(round(245 * rv_p))),
            _sw_px(5.0, qs),
            (*EXPLORER_TEAL, int(round(16 * rv_p))),
        )
        _draw_poly_ss(
            draw,
            [v15_13[i] for i in range(0, 15, 5)],
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_CIRCLE, int(round(185 * rv_p))),
            _sw_px(3.0, qs),
        )
        _draw_poly_ss(
            draw,
            [v15_13[i] for i in range(0, 15, 3)],
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (247, 127, 0, int(round(200 * rv_p))),
            _sw_px(3.0, qs),
        )
        _draw_poly_ss(
            draw,
            v10_26,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_GOLD, int(round(155 * rv_p))),
            _sw_px(3.0, qs),
        )
        _draw_poly_ss(
            draw,
            v5_26,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_GOLD, int(round(250 * rv_p))),
            _sw_px(6.0, qs),
            (*EXPLORER_GOLD, int(round(12 * rv_p))),
        )
        _draw_poly_ss(
            draw,
            v5_26,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (247, 127, 0, int(round(230 * rv_p))),
            _sw_px(4.0, qs),
            order=[0, 2, 4, 1, 3],
        )
        _draw_poly_ss(
            draw,
            v24_0,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_CIRCLE, int(round(225 * rv_p))),
            _sw_px(3.0, qs),
        )
        _draw_poly_ss(
            draw,
            v24_s,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_CIRCLE, int(round(225 * rv_p))),
            _sw_px(2.0, qs),
        )
        al_v = int(round(255 * rv_p))
        for vx, vy in main_verts:
            _draw_explorer_pt_ss(
                draw,
                vx,
                vy,
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                ss=ss,
                qhd_scale=qs,
                radius_px=2.7,
                ring_px=1.3,
                alpha=al_v,
            )
        for vx, vy in v24_s:
            _draw_explorer_pt_ss(
                draw,
                vx,
                vy,
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                ss=ss,
                qhd_scale=qs,
                radius_px=1.7,
                ring_px=0.9,
                alpha=al_v,
            )
    out = composite_explorer_over_rgb(base, ov.resize((w, h), Image.Resampling.LANCZOS))
    return _draw_jewel_seeds_wh(
        out, cx, cy, half_x, w, h, radius_px=3.0, ring_px=1.5, seeds=("A", "B")
    )


def render_open_kf07_pentagons(
    fc: FabricContext,
    bundle: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    reveal_u: float = 1.0,
) -> Image.Image:
    """KF 07: All 96 exact axial pentagons & 4 giant cyan decagons (zero text)."""
    ss = 2
    sw, sh = w * ss, h * ss
    qs = w / 2560.0
    hy = half_x * h / w
    xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
    base = render_c99_dual_fabric(
        fc,
        cx,
        cy,
        half_x,
        w,
        h,
        gamma_l=1.46,
        gamma_c=1.44,
        floor_pct=15.0,
        weight_l=0.46,
        weight_c=0.48,
    )
    pentagons: list[tuple[str, float, float, float, float]] = bundle["pentagons"]  # type: ignore[assignment]
    decagons: list[tuple[int, float, float, float]] = bundle["decagons"]  # type: ignore[assignment]

    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    rv = smoothstep(reveal_u)
    rv_d = smoothstep(clamp01((reveal_u - 0.25) / 0.75))
    n_p = len(pentagons)

    for idx_p, (ori, cx_i, cy_i, r_i, sgn) in enumerate(pentagons):
        if reveal_u < 0.99 and idx_p / max(1, n_p) > rv * 1.1:
            continue
        base_a = 0.0 if (ori == "H" and sgn > 0) else math.pi
        if ori == "V":
            base_a = math.pi * 0.5 if sgn > 0 else -math.pi * 0.5
        p_verts = [
            (
                cx_i + r_i * math.cos(base_a + k * 2.0 * math.pi / 5.0),
                cy_i + r_i * math.sin(base_a + k * 2.0 * math.pi / 5.0),
            )
            for k in range(5)
        ]
        _draw_poly_ss(
            draw,
            p_verts,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_GOLD, int(round(162 * max(0.25, rv)))),
            _sw_px(3.0, qs),
        )

    if rv_d > 0.02:
        for _cid, cx_i, cy_i, r_i in decagons:
            draw_exact_circle_arcs_ss(
                draw,
                cx_i,
                cy_i,
                r_i,
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                (*EXPLORER_LINE, int(round(180 * rv_d))),
                _sw_px(4.0, qs),
            )
            d_verts = [
                (cx_i + r_i * math.cos(k * math.pi / 5.0), cy_i + r_i * math.sin(k * math.pi / 5.0))
                for k in range(10)
            ]
            _draw_poly_ss(
                draw,
                d_verts,
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                (*EXPLORER_LINE, int(round(240 * rv_d))),
                _sw_px(5.0, qs),
                (*EXPLORER_LINE, int(round(16 * rv_d))),
            )
            al_dv = int(round(255 * rv_d))
            for vx, vy in d_verts:
                _draw_explorer_pt_ss(
                    draw,
                    vx,
                    vy,
                    xmin,
                    xmax,
                    ymin,
                    ymax,
                    sw,
                    sh,
                    ss=ss,
                    qhd_scale=qs,
                    radius_px=2.3,
                    ring_px=1.15,
                    alpha=al_dv,
                )

    for gx in (-0.5, 0.5):
        draw_exact_circle_arcs_ss(
            draw,
            gx,
            0.0,
            1.0,
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            (*EXPLORER_CIRCLE, 215),
            _sw_px(4.0, qs),
        )
    out = composite_explorer_over_rgb(base, ov.resize((w, h), Image.Resampling.LANCZOS))
    return _draw_jewel_seeds_wh(
        out, cx, cy, half_x, w, h, radius_px=2.1, ring_px=1.05, seeds=("A", "B")
    )


def render_open_kf08_galaxy(
    fc: FabricContext, cx: float, cy: float, half_x: float, w: int, h: int
) -> Image.Image:
    """KF 08: Full widescreen 50,281-curve Level-3 galaxy (zero text)."""
    im = render_l3_structures_native(
        fc.la,
        fc.lb,
        fc.lc,
        fc.ccx,
        fc.ccy,
        fc.ccr,
        cx=cx,
        cy=cy,
        half_x=half_x,
        w=w,
        h=h,
        mode="combined",
        gamma=1.74,
    )
    return _draw_jewel_seeds_wh(
        im, cx, cy, half_x, w, h, radius_px=1.55, ring_px=0.85, seeds=("A", "B")
    )


OORT_FRONTIER_LIDS = np.array(
    [3883, 9165, 4313, 9299, 7038, 10497, 7686, 10620, 5678, 5833, 5603, 5758],
    dtype=np.int32,
)
OORT_PRIMARY_LIDS = np.array(
    [3883, 9165, 4313, 9299, 7038, 10497, 7686, 10620],
    dtype=np.int32,
)


def ensure_oort_cloud_cache(
    fc: FabricContext | None = None,
    *,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """Build or load cached outer Level-3 line-line crossings (``r > 100``).

    Returns ``xs``, ``ys``, ``rs`` (float64 arrays of all unique ``LL`` crossings
    with ``r > 100.0``), plus ``pts_gt_1m`` (80×2), ``pts_21m`` (4×2),
    ``pts_30m`` (4×2), and ``frontier_lids``.
    """
    if not force and OORT_CACHE_PATH.is_file() and OORT_CACHE_PATH.stat().st_size > 1_000:
        data = np.load(OORT_CACHE_PATH)
        return {k: np.asarray(data[k]) for k in data.files}

    ctx = fc if fc is not None else get_fabric_context()
    a, b, c = ctx.la, ctx.lb, ctx.lc
    n = len(a)
    xs_parts: list[np.ndarray] = []
    ys_parts: list[np.ndarray] = []
    rs_parts: list[np.ndarray] = []
    blk = 512
    for i0 in range(0, n, blk):
        i1 = min(n, i0 + blk)
        ai, bi, ci = a[i0:i1], b[i0:i1], c[i0:i1]
        for j0 in range(i0, n, blk):
            j1 = min(n, j0 + blk)
            aj, bj, cj = a[j0:j1], b[j0:j1], c[j0:j1]
            det = ai[:, None] * bj[None, :] - bi[:, None] * aj[None, :]
            mask = np.abs(det) > 1e-13
            if i0 == j0:
                mask &= np.triu(np.ones(det.shape, dtype=bool), k=1)
            if not np.any(mask):
                continue
            ii, jj = np.nonzero(mask)
            dv = det[ii, jj]
            xv = (bi[ii] * cj[jj] - bj[jj] * ci[ii]) / dv
            yv = (ci[ii] * aj[jj] - cj[jj] * ai[ii]) / dv
            rv = np.hypot(xv, yv)
            m = rv > 100.0
            if np.any(m):
                xs_parts.append(xv[m].astype(np.float64, copy=False))
                ys_parts.append(yv[m].astype(np.float64, copy=False))
                rs_parts.append(rv[m].astype(np.float64, copy=False))

    xs = np.ascontiguousarray(np.concatenate(xs_parts), dtype=np.float64)
    ys = np.ascontiguousarray(np.concatenate(ys_parts), dtype=np.float64)
    rs = np.ascontiguousarray(np.concatenate(rs_parts), dtype=np.float64)

    order = np.argsort(-rs)
    xs, ys, rs = xs[order], ys[order], rs[order]

    # Deduplicate points above 10,000 cleanly; keep all r > 100 crossings sorted desc
    m_1m = rs > 1_000_000.0
    pts_1m_raw = np.column_stack((xs[m_1m], ys[m_1m], rs[m_1m]))
    q1m = np.column_stack((np.round(pts_1m_raw[:, 0], 1), np.round(pts_1m_raw[:, 1], 1)))
    _, uidx1m = np.unique(q1m, axis=0, return_index=True)
    u1m = pts_1m_raw[uidx1m]
    u1m = u1m[np.argsort(-u1m[:, 2])]

    pts_gt_1m = np.ascontiguousarray(u1m[:, :2], dtype=np.float64)
    pts_30m = np.ascontiguousarray(u1m[u1m[:, 2] > 28_000_000.0, :2], dtype=np.float64)
    pts_21m = np.ascontiguousarray(
        u1m[(u1m[:, 2] > 18_000_000.0) & (u1m[:, 2] <= 28_000_000.0), :2],
        dtype=np.float64,
    )

    OORT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OORT_CACHE_PATH,
        xs=xs,
        ys=ys,
        rs=rs,
        pts_gt_1m=pts_gt_1m,
        pts_21m=pts_21m,
        pts_30m=pts_30m,
        frontier_lids=OORT_FRONTIER_LIDS,
    )
    return {
        "xs": xs,
        "ys": ys,
        "rs": rs,
        "pts_gt_1m": pts_gt_1m,
        "pts_21m": pts_21m,
        "pts_30m": pts_30m,
        "frontier_lids": OORT_FRONTIER_LIDS,
    }


def render_oort_cloud_frame(
    fc: FabricContext,
    oort: dict[str, np.ndarray],
    hx: float,
    w: int,
    h: int,
    *,
    show_stars: bool = True,
    show_rings: bool = True,
    show_frontier: bool = True,
    frontier_progress: float = 1.0,
) -> Image.Image:
    """Render one frame-by-frame Oort-cloud zoom-out frame at half-width ``hx``.

    Uses native C99 ``accum_lines`` (+ ``accum_circles_fast`` while ``hx <= 600``),
    the cached ``1.18M`` outer line-line crossings (``r > 100``), receding scale rings
    (``13.5`` through ``30.36M``), a solar core beacon when the ``13.5`` circle galaxy
    shrinks to a point, and the 4 outermost ``30.36M`` frontier crossings.
    """
    hy = hx * h / w
    xmin, xmax, ymin, ymax = -hx, hx, -hy, hy

    # 1. Native C99 line starburst (and circles while visibly large)
    lbuf = np.zeros((h, w), dtype=np.float32)
    accum_lines(lbuf, fc.la, fc.lb, fc.lc, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    cbuf: np.ndarray | None = None
    if hx <= 600.0:
        cbuf = np.zeros((h, w), dtype=np.float32)
        accum_circles_fast(cbuf, fc.ccx, fc.ccy, fc.ccr, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)

    # Fade line-starburst gain smoothly across the 6.5-decade zoom so center stays luminous
    dec = max(0.0, math.log10(max(hx, 15.0) / 15.0))
    l_nz = lbuf[lbuf > 0]
    p_l = max(1.0, float(np.percentile(l_nz, 99.6))) if l_nz.size > 0 else 1.0
    l_scale = 0.85 * (1.0 - 0.10 * min(dec, 6.5))
    l_val = (np.clip(np.log1p(lbuf * (8.0 / p_l)) / math.log1p(12.0), 0.0, 1.0) ** 1.65) * l_scale

    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:, :, 0] = BG_RGB[0] + l_val * 56.0
    arr[:, :, 1] = BG_RGB[1] + l_val * 196.0
    arr[:, :, 2] = BG_RGB[2] + l_val * 246.0

    if cbuf is not None:
        c_nz = cbuf[cbuf > 0]
        p_c = max(1.0, float(np.percentile(c_nz, 99.6))) if c_nz.size > 0 else 1.0
        c_val = (np.clip(np.log1p(cbuf * (8.5 / p_c)) / math.log1p(12.0), 0.0, 1.0) ** 1.55) * 1.05
        arr[:, :, 0] += c_val * 236.0
        arr[:, :, 1] += c_val * 86.0
        arr[:, :, 2] += c_val * 252.0

    base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    # 2. Cached 1.18M outer crossing starfield (zero blur, single_alpha = 0.72)
    # Start gently once hx >= 900 so the r=100 cache floor never appears as a hard dark hole
    if show_stars and hx >= 900.0:
        xs_o = oort["xs"]
        ys_o = oort["ys"]
        rs_o = oort["rs"]
        n_vis = int(np.searchsorted(-rs_o, -(max(100.0, hx * 0.002)), side="right"))
        if n_vis > 0:
            ss_o = 2
            sbuf = np.zeros((h * ss_o, w * ss_o), dtype=np.float32)
            wt_o = np.ones(n_vis, dtype=np.float32)
            accum_points(
                sbuf,
                xs_o[:n_vis],
                ys_o[:n_vis],
                wt_o,
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
                reflect_d2=False,
            )
            star_fade = smoothstep((math.log10(hx) - math.log10(900.0)) / 0.65)
            base = _composite_stars(
                base,
                sbuf,
                ss=ss_o,
                min_hits=2.0,
                single_alpha=0.72 * star_fade,
                hub_boost=0.95,
                gamma=1.22,
            )

    # 3. Crisp 2x supersampled Explorer vector overlays
    ov = ExplorerCanvas(w, h, ss=2, transparent=True)
    r13_px = (13.5 / hx) * (w * 0.5)

    # Receding scale rings (fade smoothly so labels never collide at center or bottom safe zone)
    if show_rings:
        scale_specs = (
            (13.5, "L3 CIRCLES · 13.5", EXPLORER_CIRCLE, 14.0),
            (1_000.0, "1,000", EXPLORER_GOLD, -10.0),
            (100_000.0, "100,000", EXPLORER_GOLD, 12.0),
            (1_000_000.0, "1M  (80 PTS)", EXPLORER_GOLD, -12.0),
            (10_000_000.0, "10M  (8 PTS)", EXPLORER_GOLD, 12.0),
            (30_358_813.68, "30.36M", EXPLORER_LINE, 20.0),
        )
        max_r_px = w * 0.72
        for r_val, lbl, col, ang_deg in scale_specs:
            r_px = (r_val / hx) * (w * 0.5)
            if r_px < 3.0 or r_px > max_r_px:
                continue
            fade_in = smoothstep((r_px - 3.0) / 28.0)
            fade_out = smoothstep((max_r_px - r_px) / (w * 0.16))
            al = int(round(195 * fade_in * fade_out))
            if al < 8:
                continue
            ov.draw_circle_static(
                (0.0, 0.0), r_val, 0.0, 0.0, hx, color=col, alpha=al, width_px=1.35
            )
            # Label only when comfortably readable & clear of the central sun-dot / bottom safe zone
            if 68.0 <= r_px <= w * 0.44 and r_px < h * 0.42:
                ang = math.radians(ang_deg)
                lx = r_val * math.cos(ang)
                ly = r_val * math.sin(ang)
                ov.draw_label(
                    lx,
                    ly,
                    lbl,
                    0.0,
                    0.0,
                    hx,
                    offset_px=(88, -8) if ang_deg >= 0 else (88, -14),
                    size_px=18,
                    color=col,
                    alpha=al,
                )

    # 4. Frontier rays (4 primary pairs carrying 30.36M + 4 runner-up partners carrying 21.46M)
    if show_frontier and frontier_progress > 0.01:
        f_lids = oort.get("frontier_lids", OORT_FRONTIER_LIDS)
        ray_lids = OORT_PRIMARY_LIDS if hx < 4_000_000.0 else f_lids
        pr = smoothstep(frontier_progress)
        for lid in ray_lids:
            idx = int(lid)
            la_i = float(fc.la[idx])
            lb_i = float(fc.lb[idx])
            lc_i = float(fc.lc[idx])
            is_pri = idx in OORT_PRIMARY_LIDS
            if abs(lb_i) >= abs(la_i):
                p1 = (-hx * 1.15, -(la_i * (-hx * 1.15) + lc_i) / lb_i)
                p2 = (hx * 1.15, -(la_i * (hx * 1.15) + lc_i) / lb_i)
            else:
                p1 = (-(lb_i * (-hy * 1.15) + lc_i) / la_i, -hy * 1.15)
                p2 = (-(lb_i * (hy * 1.15) + lc_i) / la_i, hy * 1.15)
            ov.draw_ray_line(
                p1,
                p2,
                pr,
                0.0,
                0.0,
                hx,
                color=EXPLORER_LINE,
                alpha=165 if is_pri else 95,
                width_px=1.6 if is_pri else 1.1,
                tip_glow=pr < 0.99,
            )

    # 5. Outermost Explorer points (80 > 1M, 4 at 21.46M, 4 highlighted at 30.36M)
    if hx >= 400_000.0:
        al_1m = int(round(230 * smoothstep((hx - 400_000.0) / 800_000.0)))
        for px_w, py_w in oort["pts_gt_1m"]:
            ov.draw_point(
                float(px_w),
                float(py_w),
                0.0,
                0.0,
                hx,
                radius_px=2.0,
                ring_px=1.0,
                alpha=al_1m,
            )
    if hx >= 8_000_000.0:
        al_far = smoothstep((hx - 8_000_000.0) / 10_000_000.0)
        al_f = int(round(255 * al_far))
        for px_w, py_w in oort["pts_21m"]:
            ov.draw_point(
                float(px_w),
                float(py_w),
                0.0,
                0.0,
                hx,
                radius_px=3.0,
                ring_px=1.4,
                alpha=al_f,
            )
        for px_w, py_w in oort["pts_30m"]:
            ov.draw_highlight_point(
                float(px_w),
                float(py_w),
                0.0,
                0.0,
                hx,
                color=EXPLORER_GOLD,
                outer_radius_px=8.8,
                alpha=al_f,
            )
            ov.draw_point(
                float(px_w),
                float(py_w),
                0.0,
                0.0,
                hx,
                radius_px=4.0,
                ring_px=1.8,
                alpha=al_f,
            )

    # 6. Brilliant central sun-dot as r = 13.5 galaxy shrinks into a single point
    if r13_px < 28.0:
        sun_u = smoothstep((28.0 - r13_px) / 24.0)
        sun_a = int(round(78 * sun_u))
        cx_s, cy_s = ov.sw * 0.5, ov.sh * 0.5
        sc_sun = ov.scale
        for r_ring, col_ring, al_mult in (
            (15.0, EXPLORER_CIRCLE, 0.55),
            (9.0, EXPLORER_GOLD, 0.85),
            (5.5, EXPLORER_GOLD, 1.0),
        ):
            rr = r_ring * sc_sun
            ov.d.ellipse(
                [cx_s - rr, cy_s - rr, cx_s + rr, cy_s + rr],
                outline=(*col_ring, int(round(sun_a * al_mult))),
                width=max(1, int(round(1.3 * sc_sun))),
            )
        ov.draw_point(
            0.0,
            0.0,
            0.0,
            0.0,
            hx,
            radius_px=3.6,
            ring_px=1.6,
            fill_color=EXPLORER_GOLD,
            alpha=int(round(255 * sun_u)),
        )
        ov.draw_point(
            0.0,
            0.0,
            0.0,
            0.0,
            hx,
            radius_px=2.0,
            ring_px=0.0,
            fill_color=EXPLORER_WHITE,
            alpha=int(round(255 * sun_u)),
        )

    return composite_explorer_over_rgb(base, ov.finish())


# ---------------------------------------------------------------------------
# OpenMP C99 1.747B-Slot Point-Cloud Engine, Separated Dots & Log Universe Map
# ---------------------------------------------------------------------------

_PC_C_SRC = _HERE / "l3_point_cloud.c"
_PC_C_DIR = _HERE / ".c_cache"
_PC_C_SO = _PC_C_DIR / "l3_point_cloud.so"
_PC_LIB_CACHE: ctypes.CDLL | None = None

PC_R0_LOG = 1.2
PC_R_TOP_LOG = 3.4e7
PC_LOG_DENOM = math.log10(1.0 + PC_R_TOP_LOG / PC_R0_LOG)
PC_HIST_EDGES = (0.0, 0.5, 1.5, 4.5, 13.5, 30.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 4e7)
_PC_FRONTIER_XY = (18_474_325.08, 24_090_597.35)
_PC_FRONTIER_LIDS = (3883, 9165)


def load_point_cloud_lib() -> ctypes.CDLL:
    """Compile (if needed) and return the OpenMP C99 ``l3_point_cloud`` shared library."""
    global _PC_LIB_CACHE
    if _PC_LIB_CACHE is not None:
        return _PC_LIB_CACHE
    _PC_C_DIR.mkdir(parents=True, exist_ok=True)
    if not _PC_C_SO.is_file() or _PC_C_SO.stat().st_mtime < _PC_C_SRC.stat().st_mtime:
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(_PC_C_SRC),
                "-lm",
                "-o",
                str(_PC_C_SO),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(_PC_C_SO))
    dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fp = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")

    lib.sweep_ll_universe.argtypes = [
        dp,
        dp,
        dp,
        ctypes.c_int64,
        fp,
        fp,
        fp,
        fp,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ip,
        dp,
    ]
    lib.sweep_lc_global_and_log.argtypes = [
        dp,
        dp,
        dp,
        ctypes.c_int64,
        dp,
        dp,
        dp,
        ctypes.c_int64,
        fp,
        fp,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.sweep_lc_global_and_log.restype = ctypes.c_int64
    lib.sweep_cc_global_and_log.argtypes = [
        dp,
        dp,
        dp,
        dp,
        dp,
        ctypes.c_int64,
        fp,
        fp,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.sweep_cc_global_and_log.restype = ctypes.c_int64
    lib.accum_box_intersections_c99.argtypes = [
        dp,
        dp,
        dp,
        ctypes.c_int64,
        dp,
        dp,
        dp,
        ctypes.c_int64,
        fp,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.accum_box_intersections_c99.restype = ctypes.c_int64
    lib.accum_circles_log_c99.argtypes = [
        dp,
        dp,
        dp,
        ctypes.c_int64,
        fp,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.collect_exterior_ll_c99.argtypes = [
        dp,
        dp,
        dp,
        ctypes.c_int64,
        ctypes.c_double,
        fp,
        fp,
        ctypes.c_int64,
    ]
    lib.collect_exterior_ll_c99.restype = ctypes.c_int64
    lib.project_points_sky_morph_c99.argtypes = [
        fp,
        fp,
        ctypes.c_int64,
        fp,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    _PC_LIB_CACHE = lib
    return lib


def _pc_unit_arrays(
    fc: FabricContext,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    lnorm = np.hypot(fc.la, fc.lb)
    la = np.ascontiguousarray(fc.la / lnorm, dtype=np.float64)
    lb = np.ascontiguousarray(fc.lb / lnorm, dtype=np.float64)
    lc = np.ascontiguousarray(fc.lc / lnorm, dtype=np.float64)
    order = np.argsort(fc.ccx - fc.ccr)
    ccx = np.ascontiguousarray(fc.ccx[order], dtype=np.float64)
    ccy = np.ascontiguousarray(fc.ccy[order], dtype=np.float64)
    ccr = np.ascontiguousarray(fc.ccr[order], dtype=np.float64)
    xmin_c = np.ascontiguousarray(ccx - ccr, dtype=np.float64)
    xmax_c = np.ascontiguousarray(ccx + ccr, dtype=np.float64)
    return la, lb, lc, ccx, ccy, ccr, xmin_c, xmax_c


def ensure_point_cloud_cache(
    fc: FabricContext | None = None,
    w: int = 2560,
    h: int = 1440,
    *,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """Run the OpenMP C99 1.747B-slot sweep once (fork-safe via subprocess) and cache ``.npz``."""
    cache_path = _HERE / f"cache_point_cloud_{w}x{h}.npz"
    if not force and cache_path.is_file() and cache_path.stat().st_size > 10_000:
        with np.load(cache_path) as data:
            return {k: np.asarray(data[k]) for k in data.files}

    # Isolate libgomp thread pool in a child process so parent mp.Pool forks never deadlock
    if os.environ.get("_GEOMETOR_PC_SUBPROC") != "1":
        env = os.environ.copy()
        env["_GEOMETOR_PC_SUBPROC"] = "1"
        env.pop("OMP_NUM_THREADS", None)
        cmd = [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(_HERE)!r}); "
                f"sys.path.insert(0, {str(_SRC_DIR)!r}); "
                "from fabric_render import ensure_point_cloud_cache; "
                f"ensure_point_cloud_cache(w={int(w)}, h={int(h)}, force={bool(force)!r})"
            ),
        ]
        subprocess.run(cmd, env=env, check=True)
        with np.load(cache_path) as data:
            return {k: np.asarray(data[k]) for k in data.files}

    ctx = fc if fc is not None else get_fabric_context()
    lib = load_point_cloud_lib()
    la, lb, lc, ccx, ccy, ccr, xmin_c, xmax_c = _pc_unit_arrays(ctx)

    buf_hx18 = np.zeros((h, w), dtype=np.float32)
    buf_hx95 = np.zeros((h, w), dtype=np.float32)
    buf_hx2500 = np.zeros((h, w), dtype=np.float32)
    buf_log = np.zeros((h, w), dtype=np.float32)
    c_log = np.zeros((h, w), dtype=np.float32)
    hist = np.zeros(12, dtype=np.int64)
    max_stats = np.zeros(4, dtype=np.float64)

    lib.sweep_ll_universe(
        la,
        lb,
        lc,
        len(la),
        buf_hx18,
        buf_hx95,
        buf_hx2500,
        buf_log,
        h,
        w,
        PC_R0_LOG,
        PC_LOG_DENOM,
        hist,
        max_stats,
    )
    lc_hits = int(
        lib.sweep_lc_global_and_log(
            la,
            lb,
            lc,
            len(la),
            ccx,
            ccy,
            ccr,
            len(ccx),
            buf_hx18,
            buf_log,
            h,
            w,
            PC_R0_LOG,
            PC_LOG_DENOM,
        )
    )
    cc_hits = int(
        lib.sweep_cc_global_and_log(
            ccx,
            ccy,
            ccr,
            xmin_c,
            xmax_c,
            len(ccx),
            buf_hx18,
            buf_log,
            h,
            w,
            PC_R0_LOG,
            PC_LOG_DENOM,
        )
    )
    lib.accum_circles_log_c99(ccx, ccy, ccr, len(ccx), c_log, h, w, PC_R0_LOG, PC_LOG_DENOM)

    # Collect exact exterior LL points (r >= 13.5; ~8.88M points) for smooth Oort pullback & morph
    max_ext = 9_500_000
    ext_x_tmp = np.empty(max_ext, dtype=np.float32)
    ext_y_tmp = np.empty(max_ext, dtype=np.float32)
    n_ext = int(
        lib.collect_exterior_ll_c99(la, lb, lc, len(la), 13.5, ext_x_tmp, ext_y_tmp, max_ext)
    )
    ext_x = np.ascontiguousarray(ext_x_tmp[:n_ext], dtype=np.float32)
    ext_y = np.ascontiguousarray(ext_y_tmp[:n_ext], dtype=np.float32)
    counts = np.array([int(max_stats[3]), lc_hits, cc_hits, n_ext], dtype=np.int64)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        buf_hx18=buf_hx18,
        buf_hx95=buf_hx95,
        buf_hx2500=buf_hx2500,
        buf_log=buf_log,
        c_log=c_log,
        ext_x=ext_x,
        ext_y=ext_y,
        hist=hist,
        max_stats=max_stats,
        counts=counts,
    )
    return {
        "buf_hx18": buf_hx18,
        "buf_hx95": buf_hx95,
        "buf_hx2500": buf_hx2500,
        "buf_log": buf_log,
        "c_log": c_log,
        "ext_x": ext_x,
        "ext_y": ext_y,
        "hist": hist,
        "max_stats": max_stats,
        "counts": counts,
    }


def _pc_map_channel(buf: np.ndarray, *, gamma: float, floor_pct: float = 12.0) -> np.ndarray:
    nz = buf[buf > 0]
    if nz.size == 0:
        return np.zeros_like(buf)
    lo = float(np.percentile(nz, floor_pct))
    hi = max(lo + 1.0, float(np.percentile(nz, 99.7)))
    scaled = np.maximum(0.0, buf - lo) * (8.8 / (hi - lo))
    return np.clip(np.log1p(scaled) / math.log1p(12.2), 0.0, 1.0) ** gamma


def _pc_tone_cyan(buf: np.ndarray, *, gamma: float = 1.55, floor_pct: float = 12.0) -> np.ndarray:
    v = _pc_map_channel(buf, gamma=gamma, floor_pct=floor_pct)
    rgb = np.empty((buf.shape[0], buf.shape[1], 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + (v**1.45) * 70.0 + (v**3.2) * 145.0
    rgb[:, :, 1] = BG_RGB[1] + (v**0.84) * 204.0 + (v**3.0) * 44.0
    rgb[:, :, 2] = BG_RGB[2] + (v**0.72) * 246.0
    return np.clip(rgb, 0.0, 255.0)


def _pc_tone_magenta(
    buf: np.ndarray, *, gamma: float = 1.55, floor_pct: float = 12.0
) -> np.ndarray:
    v = _pc_map_channel(buf, gamma=gamma, floor_pct=floor_pct)
    rgb = np.empty((buf.shape[0], buf.shape[1], 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + (v**0.78) * 238.0 + (v**3.2) * 12.0
    rgb[:, :, 1] = BG_RGB[1] + (v**1.42) * 96.0 + (v**3.0) * 138.0
    rgb[:, :, 2] = BG_RGB[2] + (v**0.70) * 248.0
    return np.clip(rgb, 0.0, 255.0)


def _pc_tone_dual_curves(
    buf_l: np.ndarray,
    buf_c: np.ndarray,
    *,
    gamma_l: float = 1.52,
    gamma_c: float = 1.50,
    floor_pct: float = 12.0,
    w_l: float = 1.0,
    w_c: float = 1.0,
) -> np.ndarray:
    vl = _pc_map_channel(buf_l, gamma=gamma_l, floor_pct=floor_pct) * w_l
    vc = _pc_map_channel(buf_c, gamma=gamma_c, floor_pct=floor_pct) * w_c
    mx = np.maximum(vl, vc) + 1e-6
    dl = vl * (vl / mx) ** 0.45
    dc = vc * (vc / mx) ** 0.45
    rgb = np.empty((buf_l.shape[0], buf_l.shape[1], 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + dl * 66.0 + dc * 228.0
    rgb[:, :, 1] = BG_RGB[1] + dl * 204.0 + dc * 88.0
    rgb[:, :, 2] = BG_RGB[2] + dl * 246.0 + dc * 248.0
    return np.clip(rgb, 0.0, 255.0)


def tone_map_white_points(
    buf: np.ndarray,
    *,
    scale_hi: float | None = None,
    gamma: float = 0.88,
    min_alpha: float = 0.24,
) -> np.ndarray:
    """HDR pure white/ice-silver point cloud on deep obsidian ``#05070c`` (zero blur)."""
    nz = buf[buf > 0]
    if nz.size == 0:
        return np.full((buf.shape[0], buf.shape[1], 3), BG_RGB, dtype=np.float32)
    hi = float(scale_hi) if scale_hi is not None else max(10.0, float(np.percentile(nz, 99.85)))
    s = np.log1p(buf)
    t = np.clip(s / max(1.0, math.log1p(hi)), 0.0, 1.0) ** gamma
    v = np.zeros_like(buf, dtype=np.float32)
    has = buf > 0.0
    v[has] = min_alpha + (1.0 - min_alpha) * t[has]
    rgb = np.empty((buf.shape[0], buf.shape[1], 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + v * (196.0 + 52.0 * t)
    rgb[:, :, 1] = BG_RGB[1] + v * (214.0 + 35.0 * t)
    rgb[:, :, 2] = BG_RGB[2] + v * (238.0 + 12.0 * t)
    return np.clip(rgb, 0.0, 255.0)


def stamp_isolated_stars(
    rgb: np.ndarray,
    buf: np.ndarray,
    *,
    max_local_sum_ratio: float = 4.5,
    dot_r: float = 1.15,
    max_stars: int = 250_000,
) -> int:
    """Keep isolated outer frontier crossings crisp using D2-preserving full-frame striding."""
    h, w = buf.shape
    if not np.any(buf > 0.0):
        return 0
    pad = np.pad(buf > 0.0, 2, mode="constant")
    local_occ = np.zeros((h, w), dtype=np.uint8)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            local_occ += pad[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
    isolated = (buf > 0.0) & (local_occ <= int(max_local_sum_ratio))
    iys, ixs = np.nonzero(isolated)
    if iys.size > max_stars:
        step = max(1, iys.size // max_stars)
        iys, ixs = iys[::step], ixs[::step]
    yy, xx = np.mgrid[-1:2, -1:2]
    d = np.hypot(xx.astype(np.float32), yy.astype(np.float32))
    kern = np.clip((dot_r + 0.42 - d) / 0.84, 0.0, 1.0)
    wt = np.array(EXPLORER_WHITE, dtype=np.float32)
    k3 = kern[:, :, None] * wt
    for py, px in zip(iys.tolist(), ixs.tolist(), strict=True):
        if py <= 0 or py >= h - 1 or px <= 0 or px >= w - 1:
            continue
        rgb[py - 1 : py + 2, px - 1 : px + 2] = np.maximum(
            rgb[py - 1 : py + 2, px - 1 : px + 2], k3
        )
    return int(iys.size)


def accum_box_intersections_ss(
    fc: FabricContext,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    *,
    ss: int = 2,
    line_mask: np.ndarray | None = None,
    circle_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Accumulate exact ``LL+LC+CC`` crossings inside viewport into an ``ss``-x float32 buffer."""
    lib = load_point_cloud_lib()
    li, ci, (xmin, xmax, ymin, ymax) = fc.active_in_box(
        cx, cy, half_x, w, h, line_mask=line_mask, circle_mask=circle_mask
    )
    sw, sh = w * ss, h * ss
    star_ss = np.zeros((sh, sw), dtype=np.float32)
    hits = int(
        lib.accum_box_intersections_c99(
            np.ascontiguousarray(fc.la[li], dtype=np.float64),
            np.ascontiguousarray(fc.lb[li], dtype=np.float64),
            np.ascontiguousarray(fc.lc[li], dtype=np.float64),
            len(li),
            np.ascontiguousarray(fc.ccx[ci], dtype=np.float64),
            np.ascontiguousarray(fc.ccy[ci], dtype=np.float64),
            np.ascontiguousarray(fc.ccr[ci], dtype=np.float64),
            len(ci),
            star_ss,
            sh,
            sw,
            xmin,
            xmax,
            ymin,
            ymax,
        )
    )
    return star_ss, hits


def apply_c99_separated_dots(
    curve_rgb: np.ndarray,
    star_ss: np.ndarray,
    *,
    min_hits: float,
    r_base: float = 1.02,
    r_gain: float = 0.34,
    w_moat: float = 0.98,
    nms_r: int = 3,
    moat_strength: float = 0.92,
) -> tuple[np.ndarray, int]:
    """Carve tiny dark moats into C99 curves & place razor-sharp white intersection dots."""
    h, w = curve_rgb.shape[:2]
    b = star_ss.reshape(h, 2, w, 2)
    pt_1x = b.sum(axis=(1, 3))

    ox_mat = np.array([[-0.25, 0.25], [-0.25, 0.25]], dtype=np.float32)
    oy_mat = np.array([[-0.25, -0.25], [0.25, 0.25]], dtype=np.float32)
    safe = np.maximum(pt_1x, 1e-6)
    sub_x = (b * ox_mat[None, :, None, :]).sum(axis=(1, 3)) / safe
    sub_y = (b * oy_mat[None, :, None, :]).sum(axis=(1, 3)) / safe

    pad = np.pad(pt_1x, nms_r, mode="constant")
    max_nb = np.zeros_like(pt_1x)
    for dy in range(-nms_r, nms_r + 1):
        for dx in range(-nms_r, nms_r + 1):
            np.maximum(
                max_nb, pad[nms_r + dy : nms_r + dy + h, nms_r + dx : nms_r + dx + w], out=max_nb
            )

    peaks = (pt_1x >= min_hits) & (pt_1x >= max_nb) & (max_nb > 0.0)
    pys, pxs = np.nonzero(peaks)
    if pys.size == 0:
        return curve_rgb, 0

    vals = pt_1x[pys, pxs]
    order = np.argsort(-vals)
    taken = np.zeros((h, w), dtype=bool)
    moat_mask = np.zeros((h, w), dtype=np.float32)
    core_mask = np.zeros((h, w), dtype=np.float32)

    gy, gx = np.mgrid[-3:4, -3:4].astype(np.float32)
    kept = 0
    for idx in order.tolist():
        py = int(pys[idx])
        px = int(pxs[idx])
        if py < 4 or py >= h - 4 or px < 4 or px >= w - 4:
            continue
        if taken[py, px]:
            continue
        taken[py - nms_r : py + nms_r + 1, px - nms_r : px + nms_r + 1] = True
        hv = float(vals[idx])
        rc = r_base + r_gain * min(1.0, math.log1p(hv) / 7.0)
        ro = rc + w_moat
        dx = gx - float(sub_x[py, px])
        dy = gy - float(sub_y[py, px])
        d = np.hypot(dx, dy)
        c_patch = np.clip((rc + 0.40 - d) / 0.80, 0.0, 1.0)
        m_patch = np.clip((ro + 0.40 - d) / 0.80, 0.0, 1.0)
        np.maximum(
            moat_mask[py - 3 : py + 4, px - 3 : px + 4],
            m_patch,
            out=moat_mask[py - 3 : py + 4, px - 3 : px + 4],
        )
        np.maximum(
            core_mask[py - 3 : py + 4, px - 3 : px + 4],
            c_patch,
            out=core_mask[py - 3 : py + 4, px - 3 : px + 4],
        )
        kept += 1

    bg = np.array(BG_RGB, dtype=np.float32)
    wt = np.array(EXPLORER_WHITE, dtype=np.float32)
    rgb = bg + (curve_rgb - bg) * (1.0 - moat_strength * moat_mask[:, :, None])
    rgb = rgb * (1.0 - core_mask[:, :, None]) + wt * core_mask[:, :, None]
    return np.clip(rgb, 0.0, 255.0), kept


def render_c99_elemental_hx18(
    fc: FabricContext,
    pc_cache: dict[str, np.ndarray],
    mode: Literal["lines_only", "circles_only", "points_only", "combined"],
    w: int,
    h: int,
    *,
    l_buf: np.ndarray | None = None,
    c_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Return float32 RGB ``(h, w, 3)`` for one registered ``half_x = 18.0`` elemental mode."""
    if mode == "points_only":
        return tone_map_white_points(
            pc_cache["buf_hx18"], scale_hi=85_000.0, gamma=0.95, min_alpha=0.14
        )
    hy18 = 18.0 * h / w
    if mode == "lines_only":
        lb = l_buf if l_buf is not None else np.zeros((h, w), dtype=np.float32)
        if l_buf is None:
            accum_lines(lb, fc.la, fc.lb, fc.lc, xmin=-18.0, xmax=18.0, ymin=-hy18, ymax=hy18)
        return _pc_tone_cyan(lb, gamma=1.55, floor_pct=12.0)
    if mode == "circles_only":
        cb = c_buf if c_buf is not None else np.zeros((h, w), dtype=np.float32)
        if c_buf is None:
            accum_circles_fast(
                cb, fc.ccx, fc.ccy, fc.ccr, xmin=-18.0, xmax=18.0, ymin=-hy18, ymax=hy18
            )
        return _pc_tone_magenta(cb, gamma=1.42, floor_pct=10.0)
    lb = l_buf if l_buf is not None else np.zeros((h, w), dtype=np.float32)
    cb = c_buf if c_buf is not None else np.zeros((h, w), dtype=np.float32)
    if l_buf is None:
        accum_lines(lb, fc.la, fc.lb, fc.lc, xmin=-18.0, xmax=18.0, ymin=-hy18, ymax=hy18)
    if c_buf is None:
        accum_circles_fast(cb, fc.ccx, fc.ccy, fc.ccr, xmin=-18.0, xmax=18.0, ymin=-hy18, ymax=hy18)
    comb = _pc_tone_dual_curves(
        lb, cb, gamma_l=1.52, gamma_c=1.44, floor_pct=12.0, w_l=0.80, w_c=0.90
    )
    pts = tone_map_white_points(
        pc_cache["buf_hx18"], scale_hi=95_000.0, gamma=1.08, min_alpha=0.09
    )
    return np.maximum(comb, pts * 0.72)


def _pc_log_map_xy(wx: float, wy: float) -> tuple[float, float]:
    r = math.hypot(wx, wy)
    if r <= 1e-15:
        return (0.0, 0.0)
    u = math.log10(1.0 + r / PC_R0_LOG) / PC_LOG_DENOM
    return (0.94 * u * wx / r, 0.94 * u * wy / r)


def _pc_sky_to_px(
    wx: float, wy: float, w: int, h: int, hx_lin: float, u_morph: float
) -> tuple[float, float]:
    hx_log = w / h
    r = math.hypot(wx, wy)
    if r <= 1e-15:
        lx, ly = 0.0, 0.0
    elif u_morph <= 1e-6:
        lx = wx / hx_lin * hx_log
        ly = wy / hx_lin * hx_log
    else:
        u_log = math.log10(1.0 + r / PC_R0_LOG) / PC_LOG_DENOM
        r_log = 0.94 * u_log
        r_lin_ndc = r / hx_lin * hx_log
        r_scr = (1.0 - u_morph) * r_lin_ndc + u_morph * r_log
        sc = r_scr / r
        lx, ly = wx * sc, wy * sc
    px = (lx + hx_log) / (2.0 * hx_log) * (w - 1)
    py = (1.0 - ly) / 2.0 * (h - 1)
    return (px, py)


def render_deep_space_and_log_universe_frame(
    fc: FabricContext,
    pc_cache: dict[str, np.ndarray],
    *,
    hx_lin: float,
    u_log_morph: float,
    w: int,
    h: int,
    show_frontier: bool = True,
) -> Image.Image:
    """Render Stage 1 linear Oort pullback (``u_log_morph=0``) or Stage 2 log sky-map morph."""
    u = clamp01(u_log_morph)
    lib = load_point_cloud_lib()
    ext_x = pc_cache["ext_x"]
    ext_y = pc_cache["ext_y"]
    s = w / 1280.0

    if u >= 0.995:
        # Pure logarithmic full-universe map directly from full 1.747B-slot precomputed buffers!
        c_mag = _pc_tone_magenta(pc_cache["c_log"], gamma=1.55, floor_pct=15.0) * 0.52
        pts_rgb = tone_map_white_points(
            pc_cache["buf_log"], scale_hi=90_000.0, gamma=0.84, min_alpha=0.22
        )
        rgb = np.maximum(c_mag, pts_rgb)
        stamp_isolated_stars(
            rgb, pc_cache["buf_log"], max_local_sum_ratio=5.0, dot_r=1.15, max_stars=75_000
        )
    else:
        hy = hx_lin * h / w
        # 1. Exact exterior LL stars projected live at (hx_lin, u) via C99 (< 10 ms!)
        pbuf = np.zeros((h, w), dtype=np.float32)
        lib.project_points_sky_morph_c99(
            ext_x,
            ext_y,
            len(ext_x),
            pbuf,
            h,
            w,
            float(hx_lin),
            float(u),
            PC_R0_LOG,
            1.0 / PC_LOG_DENOM,
        )
        # 2. Inner core curves + line starburst at linear scale (cross-fading into buf_log on morph)
        l_lin = np.zeros((h, w), dtype=np.float32)
        c_lin = np.zeros((h, w), dtype=np.float32)
        accum_lines(l_lin, fc.la, fc.lb, fc.lc, xmin=-hx_lin, xmax=hx_lin, ymin=-hy, ymax=hy)
        accum_circles_fast(
            c_lin, fc.ccx, fc.ccy, fc.ccr, xmin=-hx_lin, xmax=hx_lin, ymin=-hy, ymax=hy
        )
        l_fade = max(0.08, 0.22 - 0.06 * max(0.0, math.log10(max(hx_lin, 18.0) / 18.0)))
        bg_l = _pc_tone_cyan(l_lin, gamma=1.80, floor_pct=18.0) * l_fade * (1.0 - u)
        bg_c = _pc_tone_magenta(c_lin, gamma=1.35, floor_pct=6.0) * (1.0 - u)
        pts_ext = tone_map_white_points(
            pbuf,
            scale_hi=max(80.0, 8_000.0 * (18.0 / max(hx_lin, 18.0)) ** 0.7),
            gamma=0.78,
            min_alpha=0.28,
        )
        rgb = np.maximum(np.maximum(bg_l, bg_c), pts_ext)
        if hx_lin >= 200.0 and u < 0.7:
            stamp_isolated_stars(rgb, pbuf, max_local_sum_ratio=4.5, dot_r=1.10, max_stars=120_000)
        if u > 0.02:
            c_mag = _pc_tone_magenta(pc_cache["c_log"], gamma=1.55, floor_pct=15.0) * 0.52
            pts_log = tone_map_white_points(
                pc_cache["buf_log"], scale_hi=90_000.0, gamma=0.84, min_alpha=0.22
            )
            log_rgb = np.maximum(c_mag, pts_log)
            um = smoothstep(u)
            rgb = rgb * (1.0 - um) + log_rgb * um

    im = Image.fromarray(np.clip(rgb, 0.0, 255.0).astype(np.uint8), mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")

    # Subtle decade rings in log space (fade in cleanly during morph)
    if u > 0.08:
        dec_al_scale = smoothstep((u - 0.08) / 0.55)
        for rv in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 30_358_813.68):
            px_r, _ = _pc_sky_to_px(rv, 0.0, w, h, hx_lin, u)
            rp = abs(px_r - w * 0.5)
            if 4.0 < rp < w * 0.85:
                al = int(round((115 if rv > 2e7 else 48) * dec_al_scale))
                dr.ellipse(
                    [w * 0.5 - rp, h * 0.5 - rp, w * 0.5 + rp, h * 0.5 + rp],
                    outline=(110, 152, 198, al),
                    width=max(1, int(round(s))),
                )

    # Level 0..3 circle-bound rings in gold (13.5 marks exact circle cliff)
    for rv, al_b, wd_b in ((0.5, 95, 1.0), (1.5, 110, 1.0), (4.5, 130, 1.1), (13.5, 195, 1.6)):
        px_r, _ = _pc_sky_to_px(rv, 0.0, w, h, hx_lin, u)
        rp = abs(px_r - w * 0.5)
        if 3.0 < rp < w * 0.85:
            dr.ellipse(
                [w * 0.5 - rp, h * 0.5 - rp, w * 0.5 + rp, h * 0.5 + rp],
                outline=(*EXPLORER_GOLD, al_b),
                width=max(1, int(round(wd_b * s))),
            )

    # Tiny glowing central pearl when r=13.5 shrinks below ~20 px in linear pullback
    px_135, _ = _pc_sky_to_px(13.5, 0.0, w, h, hx_lin, u)
    r135_px = abs(px_135 - w * 0.5)
    if r135_px < 22.0 and u < 0.35:
        su = smoothstep((22.0 - r135_px) / 18.0) * (1.0 - smoothstep(u / 0.35))
        rr = 3.2 * s
        dr.ellipse(
            [w * 0.5 - rr, h * 0.5 - rr, w * 0.5 + rr, h * 0.5 + rr],
            fill=(*EXPLORER_GOLD, int(round(235 * su))),
        )
        rr2 = 1.6 * s
        dr.ellipse(
            [w * 0.5 - rr2, h * 0.5 - rr2, w * 0.5 + rr2, h * 0.5 + rr2],
            fill=(*EXPLORER_WHITE, int(round(255 * su))),
        )

    if show_frontier and u > 0.15:
        fa = smoothstep((u - 0.15) / 0.55)
        fx, fy = _PC_FRONTIER_XY
        # Curved log trajectories of [Z Z5] (L3883) & [J3 Y7] (L9165)
        for lidx in _PC_FRONTIER_LIDS:
            a, b, c = float(fc.la[lidx]), float(fc.lb[lidx]), float(fc.lc[lidx])
            p0x, p0y = -a * c, -b * c
            dx, dy = fx - p0x, fy - p0y
            dist = math.hypot(dx, dy)
            if dist > 1e-6:
                ux, uy = dx / dist, dy / dist
                ts_neg = -np.geomspace(1e-2, 20.0, 80)[::-1]
                ts_pos = np.concatenate([[0.0], np.geomspace(1e-2, dist, 240)])
                ts = np.concatenate([ts_neg, ts_pos])
                pts = [
                    _pc_sky_to_px(p0x + float(t) * ux, p0y + float(t) * uy, w, h, hx_lin, u)
                    for t in ts
                ]
                dr.line(
                    pts,
                    fill=(*EXPLORER_LINE, int(round(165 * fa))),
                    width=max(1, int(round(1.6 * s))),
                    joint="curve",
                )
        for sx_i, sy_i in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            px_f, py_f = _pc_sky_to_px(sx_i * fx, sy_i * fy, w, h, hx_lin, u)
            rm = 4.6 * s
            rc = 2.6 * s
            dr.ellipse(
                [px_f - rm, py_f - rm, px_f + rm, py_f + rm],
                fill=(*BG_RGB, int(round(245 * fa))),
            )
            dr.ellipse(
                [px_f - rc, py_f - rc, px_f + rc, py_f + rc],
                fill=(*EXPLORER_WHITE, int(round(255 * fa))),
            )

    return Image.alpha_composite(im, ov).convert("RGB")

