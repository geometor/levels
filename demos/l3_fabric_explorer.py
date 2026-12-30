"""Reusable Level-3 Fabric Microscope, Axis-Hub Census & Filtered-Strata Library.

Produces 4 systematic Exploration Sets (12 zero-blur native 3840x2160 4K plates) in
``docsrc/_static/l3_fabric/`` alongside ``l3_fabric_summary.json``.

Visual Guarantees:
  - Zero Gaussian blur on point fields; zero fuzzy star splats.
  - Deep microscopes (<= 1,800 active curves) use 2x supersampled (7680x4320 -> 3840x2160
    LANCZOS) float64-sampled visible line & circle-arc polylines (immune to PIL ellipse
    integer overflow at 600x-2,250x zoom) with tack-sharp ringed Explorer points.
  - Wide/medium HDR fields use native C99 line/circle accumulation with floor-subtracted
    log tone-mapping on obsidian void ``#05070c``.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SERIES_COMMON = REPO_ROOT / "videos" / "series" / "common"
for _p in (str(SRC_DIR), str(SERIES_COMMON)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from explorer_render import (  # noqa: E402
    BG_RGB,
    EXPLORER_GOLD,
    EXPLORER_LINE,
    EXPLORER_SEED,
    EXPLORER_TEAL,
    EXPLORER_WHITE,
    PHI,
    ExplorerCanvas,
    accum_circles_fast,
    accum_lines,
    composite_explorer_over_rgb,
)

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402

OUT_DIR = REPO_ROOT / "docsrc" / "_static" / "l3_fabric"
W, H = 3840, 2160
NEW_L3_PRIMES = (17, 19, 23, 29, 31, 37, 41, 43, 47, 67, 73)
_RAD_PAT = re.compile(r"Pow\(Integer\((\d+)\),\s*Rational\(1,\s*2\)\)")
_THETA_STAR_DEG = math.degrees(math.atan(1.0 / (math.sqrt(3.0) * (PHI**3))))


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


def _clip_line_to_rect(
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
    # Pick the two farthest points to deduplicate corner hits
    best_pair = (pts[0], pts[1])
    best_d2 = -1.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d2 = (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2
            if d2 > best_d2:
                best_d2 = d2
                best_pair = (pts[i], pts[j])
    return best_pair if best_d2 > 1e-18 else None


def _visible_circle_arcs(
    ccx: float,
    ccy: float,
    r: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[tuple[float, float]]:
    """Return angular intervals ``[(t0, t1), ...]`` where a circle lies inside the viewport."""
    if r <= 0.0:
        return []
    # Quick full-outside reject
    if ccx + r < xmin or ccx - r > xmax or ccy + r < ymin or ccy - r > ymax:
        return []
    # Check if full circle fits completely inside viewport
    if ccx - r >= xmin and ccx + r <= xmax and ccy - r >= ymin and ccy + r <= ymax:
        return [(0.0, 2.0 * math.pi)]

    cuts: list[float] = []
    # Vertical boundaries x = xmin, xmax
    for xv in (xmin, xmax):
        dx = xv - ccx
        if abs(dx) < r:
            ang = math.acos(max(-1.0, min(1.0, dx / r)))
            cuts.extend([ang, 2.0 * math.pi - ang])
    # Horizontal boundaries y = ymin, ymax
    for yv in (ymin, ymax):
        dy = yv - ccy
        if abs(dy) < r:
            ang = math.asin(max(-1.0, min(1.0, dy / r)))
            cuts.extend([ang % (2.0 * math.pi), (math.pi - ang) % (2.0 * math.pi)])

    if not cuts:
        return [(0.0, 2.0 * math.pi)]

    cuts = sorted(c % (2.0 * math.pi) for c in cuts)
    # Deduplicate near-identical cuts
    uniq: list[float] = [cuts[0]]
    for c in cuts[1:]:
        if c - uniq[-1] > 1e-10:
            uniq.append(c)
    if (2.0 * math.pi - (uniq[-1] - uniq[0])) < 1e-10 and len(uniq) > 1:
        uniq.pop()

    # Keep only arcs whose midpoint lies inside the padded rectangle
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


def _draw_exact_circle_arcs_ss(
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
    """Draw razor-sharp float64-sampled visible circle arcs onto a supersampled PIL surface."""
    pad = (xmax - xmin) * 0.015
    arcs = _visible_circle_arcs(ccx, ccy, r, xmin - pad, xmax + pad, ymin - pad, ymax + pad)
    if not arcs:
        return
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    r_px = r * sc_x
    for t0, t1 in arcs:
        arc_len_px = max(1.0, (t1 - t0) * r_px)
        # Ensure chord sagitta stays < 0.12 px even for huge radii at 2,250x zoom
        n_seg = max(16, min(1400, int(math.ceil(arc_len_px / 6.0))))
        ths = np.linspace(t0, t1, n_seg + 1, dtype=np.float64)
        pxs = (ccx + r * np.cos(ths) - xmin) * sc_x
        pys = (ymax - (ccy + r * np.sin(ths))) * sc_y
        pts = list(zip(pxs.tolist(), pys.tolist(), strict=True))
        draw.line(pts, fill=color_rgba, width=width_px, joint="curve")


def _tone_map_single_channel(
    buf: np.ndarray,
    hue: Literal["cyan", "magenta"],
    gamma: float = 1.65,
    floor_pct: float = 20.0,
) -> Image.Image:
    nz = buf[buf > 0]
    if nz.size == 0:
        return Image.new("RGB", (W, H), BG_RGB)
    lo = float(np.percentile(nz, floor_pct))
    hi = max(lo + 1.0, float(np.percentile(nz, 99.6)))
    adj = np.maximum(0.0, buf - lo)
    val = np.clip(np.log1p(adj * (8.8 / (hi - lo))) / math.log1p(12.5), 0.0, 1.0) ** gamma
    rgb = np.empty((H, W, 3), dtype=np.float32)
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
    gamma_a: float = 1.72,
    gamma_b: float = 1.78,
    floor_pct: float = 20.0,
) -> Image.Image:
    """Zero-blur dominant-hue dual HDR tone map on deep obsidian ``#05070c``."""
    nz_a = buf_a[buf_a > 0]
    nz_b = buf_b[buf_b > 0]
    if nz_a.size > 0:
        lo_a = float(np.percentile(nz_a, floor_pct))
        hi_a = max(lo_a + 1.0, float(np.percentile(nz_a, 99.6)))
        scaled_a = np.maximum(0.0, buf_a - lo_a) * (8.5 / (hi_a - lo_a))
        va = np.clip(np.log1p(scaled_a) / math.log1p(12.0), 0.0, 1.0) ** gamma_a
    else:
        va = np.zeros_like(buf_a)
    if nz_b.size > 0:
        lo_b = float(np.percentile(nz_b, floor_pct))
        hi_b = max(lo_b + 1.0, float(np.percentile(nz_b, 99.6)))
        scaled_b = np.maximum(0.0, buf_b - lo_b) * (8.5 / (hi_b - lo_b))
        vb = np.clip(np.log1p(scaled_b) / math.log1p(12.0), 0.0, 1.0) ** gamma_b
    else:
        vb = np.zeros_like(buf_b)

    mx = np.maximum(va, vb) + 1e-6
    da = va * (va / mx) ** 0.52
    db = vb * (vb / mx) ** 0.52
    rgb = np.empty((H, W, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + da * rgb_a[0] + db * rgb_b[0]
    rgb[:, :, 1] = BG_RGB[1] + da * rgb_a[1] + db * rgb_b[1]
    rgb[:, :, 2] = BG_RGB[2] + da * rgb_a[2] + db * rgb_b[2]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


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
    offset_px: tuple[float, float] = (34.0, -34.0),
    font_size: int = 58,
) -> None:
    px = (x - xmin) / (xmax - xmin) * sw + offset_px[0]
    py = (ymax - y) / (ymax - ymin) * sh + offset_px[1]
    fnt = _load_font(font_size, bold=True)
    draw.text(
        (px, py),
        text,
        fill=(*color, 255),
        font=fnt,
        stroke_width=14,
        stroke_fill=(*BG_RGB, 250),
    )


class L3FabricLibrary:
    """Reusable analytical & rendering engine for GEOMETOR Level-3 fabric explorations."""

    def __init__(self, repo_root: Path = REPO_ROOT) -> None:
        """Load L3 numeric signatures, symbolic strings, L2 model, and golden-point cache."""
        self.repo_root = repo_root
        sigs = np.load(repo_root / "runs" / "l3_structures_sigs.npz")
        self.lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
        self.csigs = np.asarray(sigs["csigs"], dtype=np.float64)
        self.la = self.lsigs[:, 0]
        self.lb = self.lsigs[:, 1]
        self.lc = self.lsigs[:, 2]
        self.ccx = self.csigs[:, 0]
        self.ccy = self.csigs[:, 1]
        self.ccr = self.csigs[:, 2]

        struct = json.loads((repo_root / "runs" / "l3_structures.json").read_text(encoding="utf-8"))
        self.line_exprs: list[str] = struct["lines"]
        self.circle_exprs: list[str] = struct["circles"]

        self.m2 = build_level(2)
        self.l2_pts: list[tuple[float, float, str, str, str]] = []
        for p in self.m2.points:
            if hasattr(p, "x"):
                self.l2_pts.append(
                    (float(p.x.evalf()), float(p.y.evalf()), self.m2[p].ID, str(p.x), str(p.y))
                )
        self._l2_arr = np.asarray([(r[0], r[1]) for r in self.l2_pts], dtype=np.float64)

        gp = np.load(repo_root / "videos" / "series" / "common" / "cache_golden_points.npz")
        self.gx = np.asarray(gp["x"], dtype=np.float64)
        self.gy = np.asarray(gp["y"], dtype=np.float64)

        self.line_primes: list[frozenset[int]] = []
        self.circle_primes: list[frozenset[int]] = []

    def classify_prime_strata(self) -> dict[str, object]:
        """Classify all 50,281 L3 lines & circles by square-free prime radical factors."""
        self.line_primes = [_expr_prime_set(s) for s in self.line_exprs]
        self.circle_primes = [_expr_prime_set(s) for s in self.circle_exprs]
        counts: dict[str, dict[str, int]] = {}
        for p in (2, 3, 5, 7, 11, 13, *NEW_L3_PRIMES):
            nl = sum(1 for ps in self.line_primes if p in ps)
            nc = sum(1 for ps in self.circle_primes if p in ps)
            counts[str(p)] = {"lines": nl, "circles": nc, "total": nl + nc}
        new_lines = sum(1 for ps in self.line_primes if any(p in ps for p in NEW_L3_PRIMES))
        new_circs = sum(1 for ps in self.circle_primes if any(p in ps for p in NEW_L3_PRIMES))
        q3_lines = sum(1 for ps in self.line_primes if ps <= {3})
        q3_circs = sum(1 for ps in self.circle_primes if ps <= {3})
        return {
            "total_lines": len(self.line_primes),
            "total_circles": len(self.circle_primes),
            "q_sqrt3_backbone": {
                "lines": q3_lines,
                "circles": q3_circs,
                "total": q3_lines + q3_circs,
            },
            "new_l3_primes_compass_only": {"lines": new_lines, "circles": new_circs},
            "by_prime": counts,
        }

    def match_l2_id(self, x: float, y: float, tol: float = 1e-6) -> str | None:
        """Return matching Level-2 point ID if ``(x, y)`` lies within ``tol``."""
        ds = np.hypot(self._l2_arr[:, 0] - x, self._l2_arr[:, 1] - y)
        idx = int(np.argmin(ds))
        return self.l2_pts[idx][2] if ds[idx] < tol else None

    def active_in_box(
        self,
        cx: float,
        cy: float,
        half_x: float,
        *,
        aspect: float = W / H,
        line_mask: np.ndarray | None = None,
        circle_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
        """Return ``(l_idx, c_idx, (xmin, xmax, ymin, ymax))`` of curves hitting the box."""
        half_y = half_x / aspect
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
        *,
        compute_incidences: bool = True,
    ) -> dict[str, object]:
        """Analytically compute 100% of true L3 intersections (LL, LC, CC) inside the box."""
        # Line-Line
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

        # Line-Circle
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

        # Circle-Circle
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
        decimals = max(7, int(math.ceil(-math.log10(half_span / W))) + 2)
        inc_tol = min(1e-6, max(1e-9, (half_span / W) * 0.25))

        all_raw = np.vstack([pts_ll, pts_lc, pts_cc])
        uniq_pts = (
            np.unique(np.round(all_raw, decimals), axis=0)
            if len(all_raw) > 0
            else np.zeros((0, 2))
        )
        q_ll = (
            np.unique(np.round(pts_ll, decimals), axis=0)
            if len(pts_ll) > 0
            else np.zeros((0, 2))
        )
        q_cc = (
            np.unique(np.round(pts_cc, decimals), axis=0)
            if len(pts_cc) > 0
            else np.zeros((0, 2))
        )

        gold_pts = self.golden_points_in_box(xmin, xmax, ymin, ymax)
        is_golden = np.zeros(len(uniq_pts), dtype=bool)
        if len(uniq_pts) > 0 and len(gold_pts) > 0:
            # Fast 1D sorted-x sweep match with tight tolerance (1.5e-5 rounded cache vs 1e-6 exact)
            gx_s = gold_pts[np.argsort(gold_pts[:, 0])]
            gxs = gx_s[:, 0]
            gys = gx_s[:, 1]
            # Cache is float32 rounded to 5 decimals (~5e-6 quantization); keep 1-to-1 nearest match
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
        if compute_incidences and len(uniq_pts) > 0 and len(uniq_pts) <= 30_000:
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
            "n_ll_unique": len(q_ll),
            "n_cc_unique": len(q_cc),
            "n_total_unique": len(uniq_pts),
            "gold_pts": gold_pts,
            "is_golden": is_golden,
            "n_lines": n_lines,
            "n_circles": n_circs,
            "deg": n_lines + n_circs,
        }

    def census_axis_hubs(self) -> dict[str, object]:
        """Compute exact circle & line convergence hubs along x=0 and y=0 + 202-circle check."""
        # Verify 202-circle universal rosette law on all 203 L2 points
        l2_c_counts = [
            int(np.sum(np.abs(np.hypot(x - self.ccx, y - self.ccy) - self.ccr) < 1e-7))
            for x, y, _, _, _ in self.l2_pts
        ]
        # y-axis (x = 0, y >= 0)
        my = np.abs(self.ccx) <= self.ccr + 1e-11
        dy = np.sqrt(np.maximum(0.0, self.ccr[my] ** 2 - self.ccx[my] ** 2))
        yh = []
        for cy_i, dy_i in zip(self.ccy[my], dy, strict=True):
            yh.extend([cy_i] if dy_i < 1e-9 else [cy_i - dy_i, cy_i + dy_i])
        uyc, cyc = np.unique(np.round(np.asarray(yh), 7), return_counts=True)
        mly = np.abs(self.lb) > 1e-11
        uyl, cyl = np.unique(np.round(-self.lc[mly] / self.lb[mly], 7), return_counts=True)
        lmap_y = dict(zip(uyl.tolist(), cyl.tolist(), strict=True))
        y_hubs = []
        for idx in np.argsort(cyc)[::-1]:
            yv = float(uyc[idx])
            if yv < -1e-8:
                continue
            y_hubs.append(
                {
                    "x": 0.0,
                    "y": yv,
                    "circles": int(cyc[idx]),
                    "lines": int(lmap_y.get(yv, 0)),
                    "total": int(cyc[idx]) + int(lmap_y.get(yv, 0)),
                    "l2_id": self.match_l2_id(0.0, yv),
                }
            )
            if len(y_hubs) >= 18:
                break

        # x-axis (y = 0, x >= 0)
        mx = np.abs(self.ccy) <= self.ccr + 1e-11
        dx = np.sqrt(np.maximum(0.0, self.ccr[mx] ** 2 - self.ccy[mx] ** 2))
        xh = []
        for cx_i, dx_i in zip(self.ccx[mx], dx, strict=True):
            xh.extend([cx_i] if dx_i < 1e-9 else [cx_i - dx_i, cx_i + dx_i])
        uxc, cxc = np.unique(np.round(np.asarray(xh), 7), return_counts=True)
        mlx = np.abs(self.la) > 1e-11
        uxl, cxl = np.unique(np.round(-self.lc[mlx] / self.la[mlx], 7), return_counts=True)
        lmap_x = dict(zip(uxl.tolist(), cxl.tolist(), strict=True))
        x_hubs = []
        for idx in np.argsort(cxc)[::-1]:
            xv = float(uxc[idx])
            if xv < -1e-8:
                continue
            x_hubs.append(
                {
                    "x": xv,
                    "y": 0.0,
                    "circles": int(cxc[idx]),
                    "lines": int(lmap_x.get(xv, 0)),
                    "total": int(cxc[idx]) + int(lmap_x.get(xv, 0)),
                    "l2_id": self.match_l2_id(xv, 0.0),
                }
            )
            if len(x_hubs) >= 18:
                break

        return {
            "l2_circle_incidence_min": min(l2_c_counts),
            "l2_circle_incidence_max": max(l2_c_counts),
            "l2_points_verified": len(l2_c_counts),
            "y_axis_top_hubs": y_hubs,
            "x_axis_top_hubs": x_hubs,
        }

    def render_c99_sharp(
        self,
        cx: float,
        cy: float,
        half_x: float,
        *,
        mode: Literal["lines", "circles", "together"] = "together",
        line_mask: np.ndarray | None = None,
        circle_mask: np.ndarray | None = None,
        gamma: float = 1.72,
    ) -> Image.Image:
        """Zero-blur C99 HDR line/circle accumulation at native 3840x2160."""
        hy = half_x * H / W
        xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
        l_buf = np.zeros((H, W), dtype=np.float32)
        c_buf = np.zeros((H, W), dtype=np.float32)
        if mode in ("lines", "together"):
            lm = line_mask if line_mask is not None else np.ones(len(self.la), dtype=bool)
            accum_lines(
                l_buf, self.la[lm], self.lb[lm], self.lc[lm],
                xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
            )
        if mode in ("circles", "together"):
            cm = circle_mask if circle_mask is not None else np.ones(len(self.ccx), dtype=bool)
            accum_circles_fast(
                c_buf, self.ccx[cm], self.ccy[cm], self.ccr[cm],
                xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
            )
        if mode == "lines":
            return _tone_map_single_channel(l_buf, "cyan", gamma=gamma, floor_pct=18.0)
        if mode == "circles":
            return _tone_map_single_channel(c_buf, "magenta", gamma=gamma, floor_pct=18.0)
        return _tone_map_dual_hue(
            l_buf,
            c_buf,
            rgb_a=(68.0, 204.0, 248.0),
            rgb_b=(238.0, 82.0, 252.0),
            gamma_a=gamma,
            gamma_b=gamma + 0.05,
            floor_pct=18.0,
        )

    def render_vector_microscope(
        self,
        cx: float,
        cy: float,
        half_x: float,
        *,
        l_idx: np.ndarray,
        c_idx: np.ndarray,
        line_rgba: tuple[int, int, int, int] = (76, 201, 240, 128),
        circle_rgba: tuple[int, int, int, int] = (232, 121, 249, 138),
        line_w: int = 3,
        circle_w: int = 3,
        points_data: dict[str, object] | None = None,
        show_hub_beacons: (
            list[tuple[float, float, str, tuple[int, int, int], tuple[float, float]]] | None
        ) = None,
        dot_ordinary_r: float = 5.4,
        dot_hub_r: float = 7.8,
        dot_gold_r: float = 9.4,
    ) -> Image.Image:
        """Pure 2x-supersampled float64-arc vector microscope (zero blur, zero ellipse overflow)."""
        ss = 2
        sw, sh = W * ss, H * ss
        hy = half_x * H / W
        xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
        sc_x = sw / (xmax - xmin)
        sc_y = sh / (ymax - ymin)

        im = Image.new("RGBA", (sw, sh), (*BG_RGB, 255))
        draw = ImageDraw.Draw(im, "RGBA")

        # Layer 1: Exact magenta circular arcs (float64-sampled visible intervals only)
        for cid in c_idx:
            _draw_exact_circle_arcs_ss(
                draw,
                float(self.ccx[cid]),
                float(self.ccy[cid]),
                float(self.ccr[cid]),
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                circle_rgba,
                circle_w,
            )

        # Layer 2: Exact cyan lines clipped straight to viewport
        for lid in l_idx:
            seg = _clip_line_to_rect(
                float(self.la[lid]), float(self.lb[lid]), float(self.lc[lid]),
                xmin, xmax, ymin, ymax,
            )
            if seg is not None:
                (x0, y0), (x1, y1) = seg
                draw.line(
                    [
                        ((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                        ((x1 - xmin) * sc_x, (ymax - y1) * sc_y),
                    ],
                    fill=line_rgba,
                    width=line_w,
                )

        # Layer 3: Sharp Explorer points (white ordinary, teal deg>=3, gold golden)
        if points_data is not None:
            pts: np.ndarray = points_data["pts"]  # type: ignore[assignment]
            deg: np.ndarray = points_data["deg"]  # type: ignore[assignment]
            is_g: np.ndarray = points_data["is_golden"]  # type: ignore[assignment]
            # Draw ordinary first, hubs second, golden points on top
            for k in np.where((~is_g) & (deg <= 2))[0]:
                px = (float(pts[k, 0]) - xmin) * sc_x
                py = (ymax - float(pts[k, 1])) * sc_y
                ro = dot_ordinary_r + 2.8
                draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
                draw.ellipse(
                    [
                        px - dot_ordinary_r, py - dot_ordinary_r,
                        px + dot_ordinary_r, py + dot_ordinary_r,
                    ],
                    fill=(*EXPLORER_WHITE, 235),
                )
            for k in np.where((~is_g) & (deg >= 3))[0]:
                px = (float(pts[k, 0]) - xmin) * sc_x
                py = (ymax - float(pts[k, 1])) * sc_y
                ro = dot_hub_r + 3.2
                draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
                draw.ellipse(
                    [px - dot_hub_r, py - dot_hub_r, px + dot_hub_r, py + dot_hub_r],
                    fill=(*EXPLORER_TEAL, 255),
                )
            for k in np.where(is_g)[0]:
                px = (float(pts[k, 0]) - xmin) * sc_x
                py = (ymax - float(pts[k, 1])) * sc_y
                ro = dot_gold_r + 3.8
                draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
                draw.ellipse(
                    [px - dot_gold_r, py - dot_gold_r, px + dot_gold_r, py + dot_gold_r],
                    fill=(*EXPLORER_GOLD, 255),
                )

        # Layer 4: Optional crisp hub beacons & haloed single-token labels
        if show_hub_beacons:
            for hx_p, hy_p, lbl, col, off in show_hub_beacons:
                px = (hx_p - xmin) * sc_x
                py = (ymax - hy_p) * sc_y
                rr = 14.5
                draw.ellipse(
                    [px - rr - 6, py - rr - 6, px + rr + 6, py + rr + 6], fill=(*BG_RGB, 255)
                )
                draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(*col, 255))
                if lbl:
                    _draw_halo_label_ss(
                        draw, hx_p, hy_p, lbl, xmin, xmax, ymin, ymax, sw, sh,
                        col, offset_px=off, font_size=62,
                    )

        return im.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)


def _render_set1_all_vs_golden(lib: L3FabricLibrary) -> dict[str, object]:
    """Set I: All 291k+ L3 points vs golden points (385x) + zero-blur 2,250x microscope at V."""
    vy = math.sqrt(15.0) * 0.5
    stats: dict[str, object] = {}

    # 1A: hx = 0.035 (~385x) — zero-blur sharp 1-px pinpoint map of ALL L3 intersections vs golden
    t0 = time.monotonic()
    hx_a = 0.035
    l_a, c_a, (xmin, xmax, ymin, ymax) = lib.active_in_box(0.0, vy, hx_a)
    sol_a = lib.solve_box_intersections(l_a, c_a, xmin, xmax, ymin, ymax, compute_incidences=False)
    pts_a: np.ndarray = sol_a["pts"]  # type: ignore[assignment]
    is_ga: np.ndarray = sol_a["is_golden"]  # type: ignore[assignment]

    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:, :] = BG_RGB
    # Crisp 1-px pinpoints for ALL 291k+ ordinary L3 intersections (cool silver-cyan, zero blur)
    ord_pts = pts_a[~is_ga]
    px_o = np.clip(((ord_pts[:, 0] - xmin) / (xmax - xmin)) * (W - 1), 0, W - 1).astype(np.int32)
    py_o = np.clip(((ymax - ord_pts[:, 1]) / (ymax - ymin)) * (H - 1), 0, H - 1).astype(np.int32)
    # 2x2 ultra-sharp pixel pinpoints for high-DPI readability without ANY Gaussian blur
    for dy_o in (0, 1):
        for dx_o in (0, 1):
            ix = np.clip(px_o + dx_o, 0, W - 1)
            iy = np.clip(py_o + dy_o, 0, H - 1)
            canvas[iy, ix, 0] = 108
            canvas[iy, ix, 1] = 196
            canvas[iy, ix, 2] = 228

    # Subtle exact 12 Twisted-Star line guides through V in 2x supersampled overlay
    im_a = Image.fromarray(canvas, mode="RGB")
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
    line_ang = (np.degrees(np.arctan2(-lib.la, lib.lb)) + 180.0) % 30.0
    dp = np.abs(((line_ang - _THETA_STAR_DEG) + 15.0) % 30.0 - 15.0)
    dm = np.abs(((line_ang - (30.0 - _THETA_STAR_DEG)) + 15.0) % 30.0 - 15.0)
    star_v = np.where(((dp < 1e-4) | (dm < 1e-4)) & (np.abs(lib.lb * vy + lib.lc) < 1e-5))[0]
    for sid in star_v:
        seg = _clip_line_to_rect(
            float(lib.la[sid]), float(lib.lb[sid]), float(lib.lc[sid]), xmin, xmax, ymin, ymax
        )
        if seg:
            col = EXPLORER_GOLD if dp[sid] < 1e-4 else EXPLORER_LINE
            ec.draw_segment(seg[0], seg[1], 0.0, vy, hx_a, color=col, alpha=110, width_px=1.0)
    # Crisp solid gold ringed discs for golden-participating points (ZERO blur!)
    g_pts = pts_a[is_ga]
    for gx_p, gy_p in g_pts:
        ec.draw_point(
            float(gx_p), float(gy_p), 0.0, vy, hx_a,
            radius_px=2.1, ring_px=0.9, fill_color=EXPLORER_GOLD,
        )
    ec.draw_point(0.0, vy, 0.0, vy, hx_a, radius_px=5.0, ring_px=2.6, fill_color=EXPLORER_WHITE)
    ec.draw_label(
        0.0, vy, "V", 0.0, vy, hx_a, offset_px=(24, -24), size_px=22, color=EXPLORER_WHITE
    )
    out_a = composite_explorer_over_rgb(im_a, ec.finish())
    out_a.save(OUT_DIR / "set1_a_V_all_vs_golden_385x_4k.png", compress_level=3)
    stats["set1_a"] = {
        "half_x": hx_a,
        "active_lines": int(len(l_a)),
        "active_circles": int(len(c_a)),
        "unique_ll": int(sol_a["n_ll_unique"]),
        "unique_cc": int(sol_a["n_cc_unique"]),
        "unique_all": int(sol_a["n_total_unique"]),
        "golden_matched_exact": int(is_ga.sum()),
        "golden_cache_in_box": int(len(sol_a["gold_pts"])),  # type: ignore[arg-type]
        "golden_pct": round(100.0 * int(is_ga.sum()) / max(1, int(sol_a["n_total_unique"])), 2),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set1-A] set1_a_V_all_vs_golden_385x_4k.png ({stats['set1_a']})")

    # 1B & 1C: hx = 0.006 (~2,250x microscope) — curves only + exact resolved points
    t0 = time.monotonic()
    hx_b = 0.006
    l_b, c_b, (xmin_b, xmax_b, ymin_b, ymax_b) = lib.active_in_box(0.0, vy, hx_b)
    sol_b = lib.solve_box_intersections(
        l_b, c_b, xmin_b, xmax_b, ymin_b, ymax_b, compute_incidences=True
    )

    im_b = lib.render_vector_microscope(
        0.0, vy, hx_b, l_idx=l_b, c_idx=c_b,
        line_rgba=(76, 201, 240, 140), circle_rgba=(232, 121, 249, 148),
        line_w=3, circle_w=3,
        show_hub_beacons=[(0.0, vy, "V", EXPLORER_WHITE, (42, -52))],
    )
    im_b.save(OUT_DIR / "set1_b_V_curves_only_2250x_4k.png", compress_level=3)

    im_c = lib.render_vector_microscope(
        0.0, vy, hx_b, l_idx=l_b, c_idx=c_b,
        line_rgba=(76, 201, 240, 108), circle_rgba=(232, 121, 249, 118),
        line_w=2, circle_w=2,
        points_data=sol_b,
        show_hub_beacons=[(0.0, vy, "V", EXPLORER_WHITE, (42, -52))],
        dot_ordinary_r=4.6, dot_hub_r=7.2, dot_gold_r=9.2,
    )
    im_c.save(OUT_DIR / "set1_c_V_resolved_points_2250x_4k.png", compress_level=3)
    deg_b: np.ndarray = sol_b["deg"]  # type: ignore[assignment]
    is_gb: np.ndarray = sol_b["is_golden"]  # type: ignore[assignment]
    stats["set1_bc"] = {
        "half_x": hx_b,
        "active_lines": int(len(l_b)),
        "active_circles": int(len(c_b)),
        "unique_all": int(sol_b["n_total_unique"]),
        "unique_deg_ge3": int(np.sum(deg_b >= 3)),
        "golden_matched_exact": int(is_gb.sum()),
        "golden_pct": round(100.0 * int(is_gb.sum()) / max(1, int(sol_b["n_total_unique"])), 2),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set1-BC] 2,250x microscope ({stats['set1_bc']})")
    return stats


def _render_set2_together_apart(lib: L3FabricLibrary) -> dict[str, object]:
    """Set II: Exact 1:1 registered triplet on the upper Vesica spine (lines / circles / both)."""
    cx, cy, hx = 0.0, 1.02, 0.38
    fy = math.sqrt(3.0) * 0.5
    em_y = 2.0 - fy
    markers = [
        (0.0, fy, "F"),
        (0.0, em_y, "2−√3/2"),
        (0.25, math.sqrt(15.0) * 0.25, "H2"),
        (-0.25, math.sqrt(15.0) * 0.25, ""),
    ]
    out_names = [
        ("lines", "set2_a_vesica_spine_lines_only_4k.png"),
        ("circles", "set2_b_vesica_spine_circles_only_4k.png"),
        ("together", "set2_c_vesica_spine_together_4k.png"),
    ]
    t0 = time.monotonic()
    for mode, fname in out_names:
        base = lib.render_c99_sharp(cx, cy, hx, mode=mode, gamma=1.68)  # type: ignore[arg-type]
        ec = ExplorerCanvas(W, H, ss=2, transparent=True)
        for mx, my, mlbl in markers:
            ec.draw_point(mx, my, cx, cy, hx, radius_px=4.2, ring_px=2.3, fill_color=EXPLORER_WHITE)
            if mlbl:
                ec.draw_label(
                    mx, my, mlbl, cx, cy, hx, offset_px=(32, -24), size_px=19, color=EXPLORER_WHITE
                )
        out = composite_explorer_over_rgb(base, ec.finish())
        out.save(OUT_DIR / fname, compress_level=3)
        print(f"[Set2] {fname}")
    return {"cx": cx, "cy": cy, "half_x": hx, "elapsed_s": round(time.monotonic() - t0, 2)}


def _render_set3_axis_hubs(lib: L3FabricLibrary) -> dict[str, object]:
    """Set III: Deep float64 vector microscopes along y-axis and x-axis convergence hubs."""
    stats: dict[str, object] = {}

    # 3A: Vesica peak F = (0, sqrt(3)/2), 202 circles + 109 lines
    t0 = time.monotonic()
    fy = math.sqrt(3.0) * 0.5
    hx_f = 0.022
    l_f, c_f, (xmin, xmax, ymin, ymax) = lib.active_in_box(0.0, fy, hx_f)
    sol_f = lib.solve_box_intersections(l_f, c_f, xmin, xmax, ymin, ymax, compute_incidences=False)
    im_f = lib.render_vector_microscope(
        0.0, fy, hx_f, l_idx=l_f, c_idx=c_f,
        line_rgba=(76, 201, 240, 128), circle_rgba=(232, 121, 249, 138),
        line_w=2, circle_w=3,
        show_hub_beacons=[(0.0, fy, "F", EXPLORER_WHITE, (42, -52))],
    )
    im_f.save(OUT_DIR / "set3_a_yaxis_F_202circle_rosette_600x_4k.png", compress_level=3)
    stats["F_600x"] = {
        "active_lines": int(len(l_f)),
        "active_circles": int(len(c_f)),
        "unique_all": int(sol_f["n_total_unique"]),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set3-A] F 600x ({stats['F_600x']})")

    # 3B: Emergent L3 y-axis hub (0, 2 - sqrt(3)/2 = 1.1339746), 62 circles + 6 lines!
    t0 = time.monotonic()
    em_y = 2.0 - fy
    hx_e = 0.022
    l_e, c_e, (xmin_e, xmax_e, ymin_e, ymax_e) = lib.active_in_box(0.0, em_y, hx_e)
    sol_e = lib.solve_box_intersections(
        l_e, c_e, xmin_e, xmax_e, ymin_e, ymax_e, compute_incidences=True
    )
    # Emphasize the 62 exact incident circles vs surrounding field
    d_em = np.abs(np.hypot(0.0 - lib.ccx[c_e], em_y - lib.ccy[c_e]) - lib.ccr[c_e])
    c_inc = c_e[d_em < 1e-6]
    c_bg = c_e[d_em >= 1e-6]
    im_e_bg = lib.render_vector_microscope(
        0.0, em_y, hx_e, l_idx=l_e, c_idx=c_bg,
        line_rgba=(76, 201, 240, 88), circle_rgba=(138, 66, 158, 72),
        line_w=2, circle_w=2,
    )
    im_e = _overlay_vector_on_rgb(
        im_e_bg, lib, 0.0, em_y, hx_e,
        np.array([], dtype=np.int64), c_inc, (232, 121, 249, 195), 3, sol_e,
        (0.0, em_y, "62c + 6l", EXPLORER_TEAL, (52, -104)),
    )
    im_e.save(OUT_DIR / "set3_b_yaxis_emergent_hub_1134_600x_4k.png", compress_level=3)
    stats["emergent_y_1134"] = {
        "y": round(em_y, 7),
        "incident_circles": int(len(c_inc)),
        "active_lines": int(len(l_e)),
        "active_circles": int(len(c_e)),
        "unique_all": int(sol_e["n_total_unique"]),
        "golden_matched": int(np.sum(sol_e["is_golden"])),  # type: ignore[arg-type]
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set3-B] Emergent y-hub 1.134 ({stats['emergent_y_1134']})")

    # 3C: Pure-compass x-axis hub (sqrt(6) - 3/2 = 0.94948974, 0), 36 circles + 0 non-axis lines!
    t0 = time.monotonic()
    px_hub = math.sqrt(6.0) - 1.5
    hx_x = 0.015
    l_x, c_x, (xmin_x, xmax_x, ymin_x, ymax_x) = lib.active_in_box(px_hub, 0.0, hx_x)
    sol_x = lib.solve_box_intersections(
        l_x, c_x, xmin_x, xmax_x, ymin_x, ymax_x, compute_incidences=True
    )
    d_xh = np.abs(np.hypot(px_hub - lib.ccx[c_x], 0.0 - lib.ccy[c_x]) - lib.ccr[c_x])
    cx_inc = c_x[d_xh < 1e-6]
    cx_bg = c_x[d_xh >= 1e-6]
    im_x_bg = lib.render_vector_microscope(
        px_hub, 0.0, hx_x, l_idx=l_x, c_idx=cx_bg,
        line_rgba=(76, 201, 240, 82), circle_rgba=(138, 66, 158, 68),
        line_w=2, circle_w=2,
    )
    im_x = _overlay_vector_on_rgb(
        im_x_bg, lib, px_hub, 0.0, hx_x,
        np.array([], dtype=np.int64), cx_inc, (232, 121, 249, 215), 3, sol_x,
        (px_hub, 0.0, "36c · 0l", EXPLORER_GOLD, (52, -104)),
    )
    im_x.save(OUT_DIR / "set3_c_xaxis_pure_compass_sqrt6_900x_4k.png", compress_level=3)
    stats["pure_compass_x"] = {
        "x": round(px_hub, 8),
        "exact_formula": "sqrt(6) - 3/2",
        "incident_circles": int(len(cx_inc)),
        "active_lines": int(len(l_x)),
        "active_circles": int(len(c_x)),
        "unique_all": int(sol_x["n_total_unique"]),
        "golden_matched": int(np.sum(sol_x["is_golden"])),  # type: ignore[arg-type]
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set3-C] Pure-compass x-hub sqrt(6)-3/2 ({stats['pure_compass_x']})")
    return stats


def _overlay_vector_on_rgb(
    base_rgb: Image.Image,
    lib: L3FabricLibrary,
    cx: float,
    cy: float,
    half_x: float,
    l_idx: np.ndarray,
    c_idx: np.ndarray,
    circle_rgba: tuple[int, int, int, int],
    circle_w: int,
    points_data: dict[str, object],
    beacon: tuple[float, float, str, tuple[int, int, int], tuple[float, float]],
) -> Image.Image:
    ss = 2
    sw, sh = W * ss, H * ss
    hy = half_x * H / W
    xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    for cid in c_idx:
        _draw_exact_circle_arcs_ss(
            draw, float(lib.ccx[cid]), float(lib.ccy[cid]), float(lib.ccr[cid]),
            xmin, xmax, ymin, ymax, sw, sh, circle_rgba, circle_w,
        )
    for lid in l_idx:
        seg = _clip_line_to_rect(
            float(lib.la[lid]), float(lib.lb[lid]), float(lib.lc[lid]), xmin, xmax, ymin, ymax
        )
        if seg:
            (x0, y0), (x1, y1) = seg
            draw.line(
                [
                    ((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                    ((x1 - xmin) * sc_x, (ymax - y1) * sc_y),
                ],
                fill=(76, 201, 240, 160),
                width=3,
            )

    pts: np.ndarray = points_data["pts"]  # type: ignore[assignment]
    deg: np.ndarray = points_data["deg"]  # type: ignore[assignment]
    is_g: np.ndarray = points_data["is_golden"]  # type: ignore[assignment]
    for k in np.where((~is_g) & (deg <= 2))[0]:
        px = (float(pts[k, 0]) - xmin) * sc_x
        py = (ymax - float(pts[k, 1])) * sc_y
        draw.ellipse([px - 5.2, py - 5.2, px + 5.2, py + 5.2], fill=(*BG_RGB, 255))
        draw.ellipse([px - 3.0, py - 3.0, px + 3.0, py + 3.0], fill=(*EXPLORER_WHITE, 215))
    for k in np.where((~is_g) & (deg >= 3))[0]:
        px = (float(pts[k, 0]) - xmin) * sc_x
        py = (ymax - float(pts[k, 1])) * sc_y
        draw.ellipse([px - 7.8, py - 7.8, px + 7.8, py + 7.8], fill=(*BG_RGB, 255))
        draw.ellipse([px - 5.2, py - 5.2, px + 5.2, py + 5.2], fill=(*EXPLORER_TEAL, 255))
    for k in np.where(is_g)[0]:
        px = (float(pts[k, 0]) - xmin) * sc_x
        py = (ymax - float(pts[k, 1])) * sc_y
        draw.ellipse([px - 10.6, py - 10.6, px + 10.6, py + 10.6], fill=(*BG_RGB, 255))
        draw.ellipse([px - 7.6, py - 7.6, px + 7.6, py + 7.6], fill=(*EXPLORER_GOLD, 255))

    bx, by, lbl, col, off = beacon
    px = (bx - xmin) * sc_x
    py = (ymax - by) * sc_y
    draw.ellipse([px - 20, py - 20, px + 20, py + 20], fill=(*BG_RGB, 255))
    draw.ellipse([px - 13, py - 13, px + 13, py + 13], fill=(*col, 255))
    _draw_halo_label_ss(
        draw, bx, by, lbl, xmin, xmax, ymin, ymax, sw, sh, col, offset_px=off, font_size=60
    )
    ov_1x = ov.resize((W, H), Image.Resampling.LANCZOS)
    return composite_explorer_over_rgb(base_rgb, ov_1x)


def _render_set4_filtered_strata(lib: L3FabricLibrary) -> dict[str, object]:
    """Set IV: Pure Q(sqrt(3)) backbone, Prime-11 vs Prime-5, and the 294 new-prime circles."""
    stats: dict[str, object] = {}

    # 4A: Pure Q(sqrt(3)) backbone (6,009 structures)
    t0 = time.monotonic()
    lm_q3 = np.asarray([ps <= {3} for ps in lib.line_primes], dtype=bool)
    cm_q3 = np.asarray([ps <= {3} for ps in lib.circle_primes], dtype=bool)
    im_q3 = lib.render_c99_sharp(
        0.0, 0.0, 2.25, mode="together", line_mask=lm_q3, circle_mask=cm_q3, gamma=1.45
    )
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
    ec.draw_point(-0.5, 0.0, 0.0, 0.0, 2.25, radius_px=1.35, ring_px=0.75, is_seed=True)
    ec.draw_point(0.5, 0.0, 0.0, 0.0, 2.25, radius_px=1.35, ring_px=0.75, is_seed=True)
    out_q3 = composite_explorer_over_rgb(im_q3, ec.finish())
    out_q3.save(OUT_DIR / "set4_a_filter_q_sqrt3_backbone_4k.png", compress_level=3)
    stats["q_sqrt3"] = {
        "lines": int(lm_q3.sum()),
        "circles": int(cm_q3.sum()),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set4-A] Q(sqrt(3)) backbone ({stats['q_sqrt3']})")

    # 4B: Prime-11 (17,627, cyan/teal) vs Prime-5 (13,274, gold/amber)
    t0 = time.monotonic()
    hx = 2.25
    hy = hx * H / W
    lm11 = np.asarray([11 in ps for ps in lib.line_primes], dtype=bool)
    cm11 = np.asarray([11 in ps for ps in lib.circle_primes], dtype=bool)
    lm5 = np.asarray([5 in ps for ps in lib.line_primes], dtype=bool)
    cm5 = np.asarray([5 in ps for ps in lib.circle_primes], dtype=bool)
    buf11 = np.zeros((H, W), dtype=np.float32)
    buf5 = np.zeros((H, W), dtype=np.float32)
    accum_lines(
        buf11, lib.la[lm11], lib.lb[lm11], lib.lc[lm11], xmin=-hx, xmax=hx, ymin=-hy, ymax=hy
    )
    accum_circles_fast(
        buf11, lib.ccx[cm11], lib.ccy[cm11], lib.ccr[cm11], xmin=-hx, xmax=hx, ymin=-hy, ymax=hy
    )
    accum_lines(buf5, lib.la[lm5], lib.lb[lm5], lib.lc[lm5], xmin=-hx, xmax=hx, ymin=-hy, ymax=hy)
    accum_circles_fast(
        buf5, lib.ccx[cm5], lib.ccy[cm5], lib.ccr[cm5], xmin=-hx, xmax=hx, ymin=-hy, ymax=hy
    )
    im_11_5 = _tone_map_dual_hue(
        buf11, buf5,
        rgb_a=(46.0, 224.0, 240.0), rgb_b=(255, 198, 72),
        gamma_a=1.65, gamma_b=1.68, floor_pct=18.0,
    )
    ec2 = ExplorerCanvas(W, H, ss=2, transparent=True)
    ec2.draw_point(-0.5, 0.0, 0.0, 0.0, hx, radius_px=1.35, ring_px=0.75, is_seed=True)
    ec2.draw_point(0.5, 0.0, 0.0, 0.0, hx, radius_px=1.35, ring_px=0.75, is_seed=True)
    out_11_5 = composite_explorer_over_rgb(im_11_5, ec2.finish())
    out_11_5.save(OUT_DIR / "set4_b_filter_prime11_vs_prime5_4k.png", compress_level=3)
    stats["p11_vs_p5"] = {
        "prime_11_total": int(lm11.sum() + cm11.sum()),
        "prime_5_total": int(lm5.sum() + cm5.sum()),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set4-B] Prime-11 vs Prime-5 ({stats['p11_vs_p5']})")

    # 4C: All 300 Compass-Only New-Prime Circles ({17,19,23,29,31,37,41,43,47,67,73}, 0 lines!)
    t0 = time.monotonic()
    hx_np = 3.55
    hy_np = hx_np * H / W
    xmin, xmax, ymin, ymax = -hx_np, hx_np, -hy_np, hy_np
    ss = 2
    sw, sh = W * ss, H * ss
    im_np = Image.new("RGBA", (sw, sh), (*BG_RGB, 255))
    draw = ImageDraw.Draw(im_np, "RGBA")
    # Faint Level-1 Vesica reference
    for cc_x in (-0.5, 0.5):
        _draw_exact_circle_arcs_ss(
            draw, cc_x, 0.0, 1.0, xmin, xmax, ymin, ymax, sw, sh, (255, 255, 255, 42), 2
        )

    palette_np: list[tuple[int, tuple[int, int, int, int], int]] = [
        (19, (232, 121, 249, 145), 3),   # orchid (113 circles)
        (31, (76, 201, 240, 175), 3),    # cyan (34 circles)
        (23, (0, 245, 212, 175), 3),     # teal (30 circles)
        (47, (167, 139, 250, 165), 3),   # violet
        (37, (255, 107, 107, 175), 3),   # coral
        (43, (255, 107, 107, 175), 3),
        (73, (255, 107, 107, 175), 3),
        (29, (167, 139, 250, 175), 3),
        (41, (167, 139, 250, 175), 3),
        (67, (167, 139, 250, 175), 3),
        (17, (255, 209, 102, 235), 4),   # Gauss 17-gon (45 circles) ON TOP in bright gold!
    ]
    prime_counts_drawn: dict[str, int] = {}
    for p, rgba, wd in palette_np:
        cids = [i for i, ps in enumerate(lib.circle_primes) if p in ps]
        prime_counts_drawn[str(p)] = len(cids)
        for cid in cids:
            _draw_exact_circle_arcs_ss(
                draw, float(lib.ccx[cid]), float(lib.ccy[cid]), float(lib.ccr[cid]),
                xmin, xmax, ymin, ymax, sw, sh, rgba, wd,
            )
    # Green seeds A, B
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    for sx, lbl in ((-0.5, "A"), (0.5, "B")):
        px, py = (sx - xmin) * sc_x, (ymax - 0.0) * sc_y
        draw.ellipse([px - 8.5, py - 8.5, px + 8.5, py + 8.5], fill=(*BG_RGB, 255))
        draw.ellipse([px - 5.5, py - 5.5, px + 5.5, py + 5.5], fill=(*EXPLORER_SEED, 255))
        _draw_halo_label_ss(
            draw, sx, 0.0, lbl, xmin, xmax, ymin, ymax, sw, sh,
            EXPLORER_SEED, offset_px=(-18 if lbl == "A" else 18, -58), font_size=46,
        )

    out_np = im_np.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    out_np.save(OUT_DIR / "set4_c_filter_300_new_prime_circles_4k.png", compress_level=3)
    stats["new_prime_circles"] = {
        "counts": prime_counts_drawn,
        "total_unique": sum(1 for ps in lib.circle_primes if any(p in ps for p in NEW_L3_PRIMES)),
        "lines_with_new_primes": 0,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set4-C] 300 new-prime circles ({stats['new_prime_circles']})")
    return stats


def main() -> None:
    """Render all 4 exploration sets (or Set IV only with ``--set4-only``)."""
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lib = L3FabricLibrary()
    prime_stats = lib.classify_prime_strata()
    if "--set4-only" in sys.argv:
        s4 = _render_set4_filtered_strata(lib)
        print(f"DONE: Set IV refreshed in {time.monotonic() - t_all:.1f}s -> {s4['q_sqrt3']}")
        return
    axis_stats = lib.census_axis_hubs()
    s1 = _render_set1_all_vs_golden(lib)
    s2 = _render_set2_together_apart(lib)
    s3 = _render_set3_axis_hubs(lib)
    s4 = _render_set4_filtered_strata(lib)

    summary = {
        "resolution": [W, H],
        "prime_strata": prime_stats,
        "axis_hubs": axis_stats,
        "set1_all_vs_golden": s1,
        "set2_together_apart": s2,
        "set3_axis_microscopes": s3,
        "set4_filtered_strata": s4,
        "total_elapsed_s": round(time.monotonic() - t_all, 2),
    }
    sum_path = OUT_DIR / "l3_fabric_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE: 12 crisp 4K plates + summary JSON in {summary['total_elapsed_s']:.1f}s -> {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
