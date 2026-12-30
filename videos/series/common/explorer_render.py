"""Sharp 2x-supersampled Explorer vector & native 1:1 C99 HDR toolkit for Series v2.

Enforces the unified GEOMETOR visual specification with ZERO PNG scaling:
  - Points: ALWAYS white (#f8f9fa) with a slight ring matching the background (#05070c).
  - Lines: Cyan (#4cc9f0) — bidirectional ray strokes from defining pair (P1, P2).
  - Circles: Magenta (#e879f9) — single-beat CCW stroke from outer defining point R.
  - Labels: Layer 5 topmost with thick background-matching halo in unoccupied sectors.
  - Dense HDR zooms/pans: 100% native exact-viewport C99 buffers (zero upscaling).
"""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_HERE = Path(__file__).resolve().parent
_SERIES_DIR = _HERE.parent
_REPO_ROOT = _SERIES_DIR.parents[1]
for _p in (_HERE, _REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from geometor.levels.field_render import (  # noqa: E402
    _load_font,
    accum_circles,
    accum_lines,
    accum_points,
    accum_star_points,
)

# Canonical Explorer dark-obsidian palette
BG_RGB = (5, 7, 12)
EXPLORER_LINE = (76, 201, 240)  # Cyan
EXPLORER_LINE_DIM = (42, 122, 158)
EXPLORER_CIRCLE = (232, 121, 249)  # Magenta
EXPLORER_CIRCLE_DIM = (138, 56, 156)
EXPLORER_POINT = (248, 249, 250)  # Always white (constructed points)
EXPLORER_SEED = (94, 214, 128)  # Given seed points A, B (green)
EXPLORER_GOLD = (255, 209, 102)  # Golden section highlights
EXPLORER_SELECT = (0, 255, 255)  # Canonical Explorer --geom-select (#00ffff)
EXPLORER_TEAL = (0, 245, 212)  # Secondary proof highlights
EXPLORER_CORAL = (255, 107, 107)  # Obstructions / absences
EXPLORER_WHITE = (248, 249, 250)
EXPLORER_AMBER = (247, 138, 18)  # Alternating progressive golden segments
GRAY_LINE = (54, 62, 78)  # Quiet architectural background lines
GRAY_CIRC = (46, 54, 70)  # Quiet architectural background circles
VESICA_GHOST = (132, 62, 146)  # Subtle Level-1 Vesica ghost

# Refined geometor.explorer full-screen 1080p proportions (720p base, scales via w / 1280)
PT_R_720 = 2.7
PT_RING_720 = 1.5
SEED_R_720 = 3.2
SEED_RING_720 = 1.6
SPARK_SCALE_DEFAULT = 0.30
SPARK_DUR_DEFAULT = 0.26

PHI = (1.0 + math.sqrt(5.0)) / 2.0
THETA_STAR_DEG = math.degrees(math.atan(1.0 / (math.sqrt(3.0) * (PHI**3))))

RUNS_DIR = _REPO_ROOT / "runs"
WAVE_DIR = RUNS_DIR / "runpod_l3_waves"
GOLDEN_CACHE_PATH = _HERE / "cache_golden_points.npz"
POLAR_CACHE_PATH = _HERE / "cache_polar_dual.npz"


def clamp01(x: float) -> float:
    """Clamp scalar to ``[0, 1]``."""
    return max(0.0, min(1.0, x))


def smoothstep(t: float) -> float:
    """Cubic Hermite smoothstep easing."""
    x = clamp01(t)
    return x * x * (3.0 - 2.0 * x)


def norm_line(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float, float]:
    """Return unit-normal line equation ``(a, b, c)`` with ``ax + by + c = 0``."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 1e-15:
        return (0.0, 1.0, 0.0)
    a, b = -dy / length, dx / length
    c = -(a * p1[0] + b * p1[1])
    return a, b, c


def world_to_px_xy(
    x: float,
    y: float,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
) -> tuple[float, float]:
    """Map Cartesian world ``(x, y)`` into screen pixel ``(px, py)``."""
    sc = (w * 0.5) / half_x
    return (w * 0.5 + (x - cx) * sc, h * 0.5 - (y - cy) * sc)


def _dist_to_circle_obstacle(
    px: float,
    py: float,
    cx_p: float,
    cy_p: float,
    r_p: float,
) -> float:
    return abs(math.hypot(px - cx_p, py - cy_p) - r_p)


def _dist_to_line_obstacle(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    dx, dy = x2 - x1, y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-9:
        return math.hypot(px - x1, py - y1)
    area2 = abs(dy * px - dx * py + x2 * y1 - y2 * x1)
    return area2 / math.sqrt(len_sq)


class ExplorerCanvas:
    """2x-supersampled Explorer-style vector canvas downsampled cleanly via LANCZOS."""

    def __init__(self, w: int, h: int, ss: int = 2, transparent: bool = False) -> None:
        """Create an internal ``(w*ss, h*ss)`` drawing surface."""
        self.w = int(w)
        self.h = int(h)
        self.ss = max(1, int(ss))
        self.sw = self.w * self.ss
        self.sh = self.h * self.ss
        self.scale = (self.w / 1280.0) * self.ss
        self.transparent = transparent
        if transparent:
            self.img = Image.new("RGBA", (self.sw, self.sh), (0, 0, 0, 0))
        else:
            self.img = Image.new("RGBA", (self.sw, self.sh), (*BG_RGB, 255))
        self.d = ImageDraw.Draw(self.img, "RGBA")

    def to_px(
        self,
        x: float,
        y: float,
        cx: float,
        cy: float,
        half_x: float,
    ) -> tuple[float, float]:
        """Map world coordinates onto the internal supersampled pixel grid."""
        return world_to_px_xy(x, y, cx, cy, half_x, self.sw, self.sh)

    def _px_radius(self, r_world: float, half_x: float) -> float:
        return r_world * ((self.sw * 0.5) / half_x)

    def draw_highlight_point(
        self,
        x: float,
        y: float,
        cx: float,
        cy: float,
        half_x: float,
        *,
        color: tuple[int, int, int] = EXPLORER_SELECT,
        alpha: int = 235,
        outer_radius_px: float = 10.5,
    ) -> None:
        """Draw a Layer-2 solid back-ring disc under a Layer-4 point and its dark moat."""
        if alpha <= 2:
            return
        sx, sy = self.to_px(x, y, cx, cy, half_x)
        if sx < -60 or sx > self.sw + 60 or sy < -60 or sy > self.sh + 60:
            return
        r_hl = max(3.0, outer_radius_px * self.scale)
        self.d.ellipse(
            [sx - r_hl, sy - r_hl, sx + r_hl, sy + r_hl],
            fill=(*color, alpha),
        )

    def draw_highlight_segment(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        cx: float,
        cy: float,
        half_x: float,
        *,
        color: tuple[int, int, int] = EXPLORER_SELECT,
        bar_alpha: int = 175,
        ring_alpha: int = 238,
        width_px: float = 8.4,
        marker_radius_px: float = 10.5,
        progress: float = 1.0,
    ) -> None:
        """Draw a Layer-2 Explorer defining-segment collar and endpoint back-rings.

        Must be called BEFORE Layer-3 elements and Layer-4 points so lines, circles,
        and dark-moated point cores punch cleanly on top. Uses a cropped single-channel
        ``L`` mask so the bar and endpoint discs composite with zero double-alpha seam.
        """
        s = smoothstep(progress)
        if s <= 0.004 or (bar_alpha <= 2 and ring_alpha <= 2):
            return
        a = self.to_px(p1[0], p1[1], cx, cy, half_x)
        b_full = self.to_px(p2[0], p2[1], cx, cy, half_x)
        b = (
            a[0] + (b_full[0] - a[0]) * s,
            a[1] + (b_full[1] - a[1]) * s,
        ) if s < 0.999 else b_full

        wd = max(2, int(round(width_px * self.scale)))
        r_mk = max(3.0, marker_radius_px * self.scale)
        pad = int(math.ceil(max(r_mk, wd) + 4))
        x0 = max(0, int(math.floor(min(a[0], b[0]) - pad)))
        y0 = max(0, int(math.floor(min(a[1], b[1]) - pad)))
        x1 = min(self.sw, int(math.ceil(max(a[0], b[0]) + pad)))
        y1 = min(self.sh, int(math.ceil(max(a[1], b[1]) + pad)))
        if x1 <= x0 or y1 <= y0:
            return

        la = (a[0] - x0, a[1] - y0)
        lb = (b[0] - x0, b[1] - y0)
        mask = Image.new("L", (x1 - x0, y1 - y0), 0)
        md = ImageDraw.Draw(mask)
        if bar_alpha > 2:
            md.line([la, lb], fill=bar_alpha, width=wd)
            rc = wd * 0.5
            for ex, ey in (la, lb):
                md.ellipse([ex - rc, ey - rc, ex + rc, ey + rc], fill=bar_alpha)
        if ring_alpha > 2:
            for ex, ey in (la, lb):
                md.ellipse([ex - r_mk, ey - r_mk, ex + r_mk, ey + r_mk], fill=ring_alpha)

        ov = Image.new("RGBA", (x1 - x0, y1 - y0), (*color, 0))
        ov.putalpha(mask)
        patch = self.img.crop((x0, y0, x1, y1))
        self.img.paste(Image.alpha_composite(patch, ov), (x0, y0))

    def draw_ray_line(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        progress: float,
        cx: float,
        cy: float,
        half_x: float,
        color: tuple[int, int, int] = EXPLORER_LINE,
        alpha: int = 255,
        width_px: float = 2.6,
        tip_glow: bool = True,
    ) -> None:
        """Extend a Euclidean line like rays in BOTH directions simultaneously from (P1, P2)."""
        s = smoothstep(progress)
        if s <= 0.004 or alpha <= 2:
            return
        sp1 = self.to_px(p1[0], p1[1], cx, cy, half_x)
        sp2 = self.to_px(p2[0], p2[1], cx, cy, half_x)
        vx, vy = sp2[0] - sp1[0], sp2[1] - sp1[1]
        seg_len = math.hypot(vx, vy)
        if seg_len < 1e-6:
            return
        ux, uy = vx / seg_len, vy / seg_len
        if s < 0.25:
            u = s / 0.25
            mx, my = 0.5 * (sp1[0] + sp2[0]), 0.5 * (sp1[1] + sp2[1])
            hx, hy = 0.5 * seg_len * u * ux, 0.5 * seg_len * u * uy
            a_pt, b_pt = (mx - hx, my - hy), (mx + hx, my + hy)
        else:
            u = (s - 0.25) / 0.75
            diag = math.hypot(self.sw, self.sh) * 1.25
            a_pt = (sp1[0] - ux * diag * u, sp1[1] - uy * diag * u)
            b_pt = (sp2[0] + ux * diag * u, sp2[1] + uy * diag * u)

        wd = max(1, int(round(width_px * self.scale)))
        self.d.line([a_pt, b_pt], fill=(*color, alpha), width=wd)
        if tip_glow and s < 0.992:
            tr = max(2.5, wd * 1.65)
            for tx, ty in (a_pt, b_pt):
                if -40 <= tx <= self.sw + 40 and -40 <= ty <= self.sh + 40:
                    self.d.ellipse(
                        [tx - tr, ty - tr, tx + tr, ty + tr],
                        fill=(*EXPLORER_WHITE, min(255, alpha)),
                    )

    def draw_ccw_circle(
        self,
        center: tuple[float, float],
        r_pt: tuple[float, float],
        progress: float,
        cx: float,
        cy: float,
        half_x: float,
        color: tuple[int, int, int] = EXPLORER_CIRCLE,
        alpha: int = 255,
        width_px: float = 2.8,
        tip_glow: bool = True,
        steps_n: int = 220,
    ) -> None:
        """One-beat CCW circle stroke starting strictly at outer radius defining point R."""
        s = smoothstep(progress)
        if s <= 0.004 or alpha <= 2:
            return
        pc = self.to_px(center[0], center[1], cx, cy, half_x)
        pr = self.to_px(r_pt[0], r_pt[1], cx, cy, half_x)
        rad = math.hypot(pr[0] - pc[0], pr[1] - pc[1])
        if rad < 0.8:
            return
        # Quick viewport cull
        if (
            pc[0] + rad < -40
            or pc[0] - rad > self.sw + 40
            or pc[1] + rad < -40
            or pc[1] - rad > self.sh + 40
        ):
            return
        th0 = math.atan2(pr[1] - pc[1], pr[0] - pc[0])
        sweep = 2.0 * math.pi * s
        n_seg = max(8, int(round(steps_n * s)))
        pts = [
            (
                pc[0] + rad * math.cos(th0 - sweep * (i / n_seg)),
                pc[1] + rad * math.sin(th0 - sweep * (i / n_seg)),
            )
            for i in range(n_seg + 1)
        ]
        wd = max(1, int(round(width_px * self.scale)))
        self.d.line(pts, fill=(*color, alpha), width=wd, joint="curve")
        if tip_glow and s < 0.992:
            ar = max(2.0, wd * 1.25)
            self.d.ellipse([pr[0] - ar, pr[1] - ar, pr[0] + ar, pr[1] + ar], fill=(*color, alpha))
            tx, ty = pts[-1]
            tr = max(3.0, wd * 1.75)
            self.d.ellipse(
                [tx - tr, ty - tr, tx + tr, ty + tr],
                fill=(*EXPLORER_WHITE, min(255, alpha)),
            )

    def draw_circle_static(
        self,
        center: tuple[float, float],
        r_world: float,
        cx: float,
        cy: float,
        half_x: float,
        color: tuple[int, int, int] = EXPLORER_CIRCLE,
        alpha: int = 255,
        width_px: float = 2.4,
    ) -> None:
        """Draw a full anti-aliased static circle outline."""
        if alpha <= 2:
            return
        pc = self.to_px(center[0], center[1], cx, cy, half_x)
        rad = self._px_radius(r_world, half_x)
        if rad < 0.8:
            return
        if (
            pc[0] + rad < -40
            or pc[0] - rad > self.sw + 40
            or pc[1] + rad < -40
            or pc[1] - rad > self.sh + 40
        ):
            return
        wd = max(1, int(round(width_px * self.scale)))
        self.d.ellipse(
            [pc[0] - rad, pc[1] - rad, pc[0] + rad, pc[1] + rad],
            outline=(*color, alpha),
            width=wd,
        )

    def draw_segment(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        cx: float,
        cy: float,
        half_x: float,
        color: tuple[int, int, int] = EXPLORER_GOLD,
        alpha: int = 255,
        width_px: float = 2.8,
        progress: float = 1.0,
    ) -> None:
        """Draw a crisp segment between ``p1`` and ``p2`` (optionally animated)."""
        s = smoothstep(progress)
        if s <= 0.004 or alpha <= 2:
            return
        a = self.to_px(p1[0], p1[1], cx, cy, half_x)
        b = self.to_px(p2[0], p2[1], cx, cy, half_x)
        if s < 0.999:
            b = (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s)
        wd = max(1, int(round(width_px * self.scale)))
        self.d.line([a, b], fill=(*color, alpha), width=wd)

    def draw_polygon(
        self,
        pts: list[tuple[float, float]],
        cx: float,
        cy: float,
        half_x: float,
        outline: tuple[int, int, int] = EXPLORER_GOLD,
        outline_alpha: int = 255,
        width_px: float = 3.2,
        fill_rgba: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Draw a crisp closed polygon."""
        if len(pts) < 3:
            return
        spts = [self.to_px(x, y, cx, cy, half_x) for x, y in pts]
        if fill_rgba is not None and fill_rgba[3] > 0:
            self.d.polygon(spts, fill=fill_rgba)
        if outline_alpha > 2:
            wd = max(1, int(round(width_px * self.scale)))
            self.d.line([*spts, spts[0]], fill=(*outline, outline_alpha), width=wd, joint="curve")

    def draw_point(
        self,
        x: float,
        y: float,
        cx: float,
        cy: float,
        half_x: float,
        radius_px: float | None = None,
        ring_px: float | None = None,
        alpha: int = 255,
        ring_color: tuple[int, int, int] = BG_RGB,
        is_seed: bool = False,
        fill_color: tuple[int, int, int] | None = None,
    ) -> None:
        """Draw Explorer point: green for seeds A/B, white for all others, dark BG ring."""
        if alpha <= 2:
            return
        sx, sy = self.to_px(x, y, cx, cy, half_x)
        if sx < -40 or sx > self.sw + 40 or sy < -40 or sy > self.sh + 40:
            return
        dot_rgb = (
            fill_color
            if fill_color is not None
            else (EXPLORER_SEED if is_seed else EXPLORER_POINT)
        )
        r_val = (SEED_R_720 if is_seed else PT_R_720) if radius_px is None else radius_px
        ring_val = (SEED_RING_720 if is_seed else PT_RING_720) if ring_px is None else ring_px
        r_core = max(1.4, r_val * self.scale)
        r_out = r_core + max(0.8, ring_val * self.scale)
        self.d.ellipse(
            [sx - r_out, sy - r_out, sx + r_out, sy + r_out],
            fill=(*ring_color, alpha),
        )
        self.d.ellipse(
            [sx - r_core, sy - r_core, sx + r_core, sy + r_core],
            fill=(*dot_rgb, alpha),
        )

    def draw_spark_or_point(
        self,
        x: float,
        y: float,
        age_sec: float,
        cx: float,
        cy: float,
        half_x: float,
        radius_px: float = PT_R_720,
        ring_px: float = PT_RING_720,
        spark_scale: float = SPARK_SCALE_DEFAULT,
        dur_sec: float = SPARK_DUR_DEFAULT,
    ) -> None:
        """Flash a brief mini-supernova on exact crossing, then settle to white + dark ring."""
        if age_sec < 0.0:
            return
        sx, sy = self.to_px(x, y, cx, cy, half_x)
        if sx < -80 or sx > self.sw + 80 or sy < -80 or sy > self.sh + 80:
            return
        if age_sec < dur_sec:
            u = age_sec / dur_sec
            fade = (1.0 - u) ** 1.5
            ring_r = (6.0 + 30.0 * (u**0.62)) * self.scale * spark_scale
            ring_col = (255, int(218 * fade + 36), int(120 * fade + 20), int(235 * fade))
            self.d.ellipse(
                [sx - ring_r, sy - ring_r, sx + ring_r, sy + ring_r],
                outline=ring_col,
                width=max(1, int(round(2.4 * self.scale * spark_scale))),
            )
            ray = (12.0 + 24.0 * (1.0 - u)) * self.scale * spark_scale
            cw = max(1, int(round(2.0 * self.scale * spark_scale)))
            ccol = (255, 246, 220, int(245 * fade))
            self.d.line([(sx - ray, sy), (sx + ray, sy)], fill=ccol, width=cw)
            self.d.line([(sx, sy - ray), (sx, sy + ray)], fill=ccol, width=cw)
            # Core starts slightly larger & pure white, settling seamlessly into Explorer point
            r_core = (radius_px + 3.0 * (1.0 - u)) * self.scale
            r_out = r_core + ring_px * self.scale
            self.d.ellipse([sx - r_out, sy - r_out, sx + r_out, sy + r_out], fill=(*BG_RGB, 255))
            self.d.ellipse(
                [sx - r_core, sy - r_core, sx + r_core, sy + r_core],
                fill=(*EXPLORER_POINT, 255),
            )
        else:
            self.draw_point(x, y, cx, cy, half_x, radius_px=radius_px, ring_px=ring_px)

    def draw_label(
        self,
        x: float,
        y: float,
        text: str,
        cx: float,
        cy: float,
        half_x: float,
        offset_px: tuple[float, float] | None = None,
        circle_obstacles: list[tuple[tuple[float, float], float]] | None = None,
        line_obstacles: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
        size_px: float = 28.0,
        color: tuple[int, int, int] = EXPLORER_WHITE,
        alpha: int = 255,
    ) -> None:
        """Draw Layer-5 label with background-matching dark halo in an unoccupied sector."""
        if not text or alpha <= 2:
            return
        sx, sy = self.to_px(x, y, cx, cy, half_x)
        fnt = _load_font(max(12, int(round(size_px * self.scale))), bold=True)
        bbox = self.d.textbbox((0, 0), text, font=fnt)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        sw_halo = max(2, int(round(4.6 * self.scale)))

        if offset_px is not None:
            lx = sx + offset_px[0] * self.scale - tw * 0.5
            ly = sy + offset_px[1] * self.scale - th * 0.5
        else:
            # Test 12 radial candidate positions (diagonals first) against obstacles
            c_obs = [
                (self.to_px(cc[0], cc[1], cx, cy, half_x), self._px_radius(rr, half_x))
                for cc, rr in (circle_obstacles or [])
            ]
            l_obs = [
                (
                    self.to_px(p1[0], p1[1], cx, cy, half_x),
                    self.to_px(p2[0], p2[1], cx, cy, half_x),
                )
                for p1, p2 in (line_obstacles or [])
            ]
            dist = (size_px * 1.15 + 10.0) * self.scale
            angles_deg = (135, 45, -135, -45, 160, 20, -160, -20, 90, -90, 180, 0)
            best_score = -1.0
            best_xy = (sx - dist * 0.7, sy - dist * 0.7)
            for ang in angles_deg:
                rad = math.radians(ang)
                cand_cx = sx + dist * math.cos(rad)
                cand_cy = sy + dist * math.sin(rad)
                # Keep inside frame & above bottom safe zone (y <= 0.80 * sh)
                if (
                    cand_cx < tw * 0.7
                    or cand_cx > self.sw - tw * 0.7
                    or cand_cy < th * 0.8
                    or cand_cy > self.sh * 0.80
                ):
                    continue
                min_d = 9999.0
                for (ocx, ocy), orad in c_obs:
                    min_d = min(min_d, _dist_to_circle_obstacle(cand_cx, cand_cy, ocx, ocy, orad))
                for (x1, y1), (x2, y2) in l_obs:
                    min_d = min(min_d, _dist_to_line_obstacle(cand_cx, cand_cy, x1, y1, x2, y2))
                if min_d > best_score:
                    best_score = min_d
                    best_xy = (cand_cx, cand_cy)
            lx = best_xy[0] - tw * 0.5
            ly = best_xy[1] - th * 0.5

        self.d.text(
            (lx - bbox[0], ly - bbox[1]),
            text,
            fill=(*color, alpha),
            font=fnt,
            stroke_width=sw_halo,
            stroke_fill=(*BG_RGB, alpha),
        )

    def finish(self) -> Image.Image:
        """Downsample cleanly with LANCZOS to exact target ``(w, h)``."""
        img = self.img if self.transparent else self.img.convert("RGB")
        if self.ss > 1:
            return img.resize((self.w, self.h), Image.Resampling.LANCZOS)
        return img


def composite_explorer_over_rgb(base_rgb: Image.Image, overlay_rgba: Image.Image) -> Image.Image:
    """Alpha-composite a supersampled Explorer RGBA layer over a native 1x HDR RGB frame."""
    return Image.alpha_composite(base_rgb.convert("RGBA"), overlay_rgba).convert("RGB")


def draw_tv_overlay(
    im: Image.Image,
    title: str = "",
    kicker: str = "",
    title_alpha: float = 0.0,
    stats: list[tuple[str, str, tuple[int, int, int], float]] | None = None,
    center_prompt: tuple[str, float] | None = None,
) -> None:
    """Minimal TV-legible floating typography strictly above bottom 18% safe zone.

    Scales cleanly for both 1280x720 look-dev and 2560x1440 masters. Zero bars, zero cards.
    """
    w, h = im.size
    scale = w / 1280.0

    if title and title_alpha > 0.02:
        a = clamp01(title_alpha)
        ov_h = int(176 * scale)
        ov = Image.new("RGBA", (w, ov_h), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for yy in range(ov_h):
            fy = max(0.0, 1.0 - yy / ov_h) ** 1.65
            od.line([(0, yy), (w, yy)], fill=(5, 7, 12, int(190 * fy * a)))
        ia = int(255 * a)
        yt = int(38 * scale)
        if kicker:
            od.text(
                (int(48 * scale), int(28 * scale)),
                kicker,
                fill=(*EXPLORER_LINE, ia),
                font=_load_font(max(12, int(16 * scale)), bold=True),
            )
            yt = int(52 * scale)
        od.text(
            (int(48 * scale), yt),
            title,
            fill=(*EXPLORER_WHITE, ia),
            font=_load_font(max(18, int(31 * scale)), bold=True),
        )
        patch = im.crop((0, 0, w, ov_h)).convert("RGBA")
        im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, 0))

    if stats:
        active = [(v, lbl, col, clamp01(al)) for v, lbl, col, al in stats if al > 0.02]
        if active:
            f_val = _load_font(max(24, int(58 * scale)), bold=True)
            f_lbl = _load_font(max(14, int(21 * scale)), bold=True)
            probe = ImageDraw.Draw(im)
            max_w = max(
                max(probe.textlength(v, font=f_val), probe.textlength(lbl, font=f_lbl))
                for v, lbl, _, _ in active
            )
            x_right = w - int(48 * scale)
            y_top = int(66 * scale)
            pad_x = int(46 * scale)
            row_h = int(86 * scale)
            gap = int(24 * scale)
            tot_h = len(active) * row_h + (len(active) - 1) * gap
            sx0 = max(0, int(x_right - max_w - pad_x))
            sy0 = max(0, y_top - int(26 * scale))
            sy1 = min(int(0.81 * h), y_top + tot_h + int(24 * scale))
            ov = Image.new("RGBA", (w - sx0, sy1 - sy0), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            max_a = max(al for _, _, _, al in active)
            sw = w - sx0
            for lx in range(sw):
                fade = smoothstep((lx / max(1, sw - 1)) / 0.45)
                od.line([(lx, 0), (lx, sy1 - sy0)], fill=(5, 7, 12, int(195 * fade * max_a)))
            cy = y_top - sy0
            for v, lbl, col, al in active:
                ia = int(255 * al)
                lw = od.textlength(lbl, font=f_lbl)
                vw = od.textlength(v, font=f_val)
                od.text(
                    (x_right - sx0 - lw, cy),
                    lbl,
                    fill=(*EXPLORER_WHITE, int(235 * al)),
                    font=f_lbl,
                )
                od.text((x_right - sx0 - vw, cy + int(24 * scale)), v, fill=(*col, ia), font=f_val)
                cy += row_h + gap
            patch = im.crop((sx0, sy0, w, sy1)).convert("RGBA")
            im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (sx0, sy0))

    if center_prompt and center_prompt[1] > 0.02:
        txt, al = center_prompt[0], clamp01(center_prompt[1])
        f_q = _load_font(max(20, int(36 * scale)), bold=True)
        probe = ImageDraw.Draw(im)
        tw = probe.textlength(txt, font=f_q)
        yy = int(0.18 * h)
        bh = int(96 * scale)
        ov = Image.new("RGBA", (w, bh), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for ry in range(bh):
            env = math.sin(math.pi * ry / max(1, bh - 1))
            od.line([(0, ry), (w, ry)], fill=(5, 7, 12, int(195 * env * al)))
        od.text(
            ((w - tw) * 0.5, int(26 * scale)),
            txt,
            fill=(*EXPLORER_WHITE, int(255 * al)),
            font=f_q,
            stroke_width=max(1, int(round(2 * scale))),
            stroke_fill=(*BG_RGB, int(220 * al)),
        )
        patch = im.crop((0, yy, w, yy + bh)).convert("RGBA")
        im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, yy))


def draw_left_tally(
    im: Image.Image,
    points: int | str = 0,
    lines: int | str = 0,
    circles: int | str = 0,
    *,
    alpha: float = 1.0,
    y_top_720: int = 136,
    points_is_seed: bool = False,
    custom_rows: list[tuple[str, str, tuple[int, int, int]]] | None = None,
    extras: list[tuple[str, str, tuple[int, int, int]]] | None = None,
    math_extra: tuple[str, Image.Image] | None = None,
) -> None:
    """Draw a consistent frameless left-hand tally stack: POINTS / LINES / CIRCLES.

    Supports optional ``custom_rows`` (replacing the default 3 rows for filtered strata
    views), optional ``extras`` ``(label, value, color)`` rows, and an optional
    ``math_extra`` ``(label, mathjax_rgba_img)`` block separated by subtle horizontal
    divider rules inside the same feathered left obsidian scrim. Strictly clears the
    bottom 18% safe zone.
    """
    a = clamp01(alpha)
    if a <= 0.02:
        return
    w, h = im.size
    scale = w / 1280.0
    f_lbl = _load_font(max(11, int(round(15 * scale))), bold=True)
    f_val = _load_font(max(20, int(round(38 * scale))), bold=True)

    def _fmt(v: int | str) -> str:
        return f"{v:,}" if isinstance(v, int) else str(v)

    rows = (
        list(custom_rows)
        if custom_rows is not None
        else [
            ("POINTS", _fmt(points), EXPLORER_SEED if points_is_seed else EXPLORER_WHITE),
            ("LINES", _fmt(lines), EXPLORER_LINE),
            ("CIRCLES", _fmt(circles), EXPLORER_CIRCLE),
        ]
    )
    extra_rows = [(lbl, val, col) for lbl, val, col in (extras or [])]
    probe = ImageDraw.Draw(im)
    max_w = max(
        max(probe.textlength(lbl, font=f_lbl), probe.textlength(val, font=f_val))
        for lbl, val, _ in (*rows, *extra_rows)
    )
    if math_extra is not None:
        me_lbl, me_img = math_extra
        max_w = max(max_w, probe.textlength(me_lbl, font=f_lbl), float(me_img.width))

    x_left = int(round(48 * scale))
    y_top = int(round(y_top_720 * scale))
    row_h = int(round(58 * scale))
    gap = int(round(14 * scale))
    div_gap = int(round(12 * scale))
    div_w = int(round(76 * scale))

    tot_h = len(rows) * row_h + (len(rows) - 1) * gap
    if extra_rows:
        tot_h += div_gap * 2 + 1 + len(extra_rows) * row_h + (len(extra_rows) - 1) * gap
    if math_extra is not None:
        tot_h += div_gap * 2 + 1 + int(round(20 * scale)) + math_extra[1].height

    sc_w = min(w, int(round(x_left + max_w + 72 * scale)))
    sy0 = max(0, y_top - int(round(20 * scale)))
    sy1 = min(int(0.82 * h), y_top + tot_h + int(round(24 * scale)))
    sh = max(1, sy1 - sy0)

    xs = np.linspace(0.0, 1.0, sc_w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.42, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy_top = np.clip(ys / 0.10, 0.0, 1.0)
    fy_top = fy_top * fy_top * (3.0 - 2.0 * fy_top)
    fy_bot = np.clip((1.0 - ys) / 0.18, 0.0, 1.0)
    fy_bot = fy_bot * fy_bot * (3.0 - 2.0 * fy_bot)
    fy = np.minimum(fy_top, fy_bot)

    sc_arr = np.zeros((sh, sc_w, 4), dtype=np.uint8)
    sc_arr[..., 0] = BG_RGB[0]
    sc_arr[..., 1] = BG_RGB[1]
    sc_arr[..., 2] = BG_RGB[2]
    sc_arr[..., 3] = (218.0 * a * (fy[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(sc_arr, mode="RGBA")
    od = ImageDraw.Draw(ov)

    ia = int(255 * a)
    lbl_col = (176, 190, 212, int(235 * a))
    div_col = (86, 106, 134, int(165 * a))
    cy = y_top - sy0

    for i, (lbl, val, col) in enumerate(rows):
        od.text((x_left, cy), lbl, fill=lbl_col, font=f_lbl)
        od.text((x_left, cy + int(round(17 * scale))), val, fill=(*col, ia), font=f_val)
        cy += row_h + (gap if i < len(rows) - 1 else 0)

    if extra_rows:
        cy += div_gap
        od.line([(x_left, cy), (x_left + div_w, cy)], fill=div_col, width=max(1, int(round(scale))))
        cy += div_gap + 1
        for i, (lbl, val, col) in enumerate(extra_rows):
            od.text((x_left, cy), lbl, fill=lbl_col, font=f_lbl)
            od.text((x_left, cy + int(round(17 * scale))), val, fill=(*col, ia), font=f_val)
            cy += row_h + (gap if i < len(extra_rows) - 1 else 0)

    if math_extra is not None:
        me_lbl, me_img = math_extra
        cy += div_gap
        od.line([(x_left, cy), (x_left + div_w, cy)], fill=div_col, width=max(1, int(round(scale))))
        cy += div_gap + 1
        od.text((x_left, cy), me_lbl, fill=lbl_col, font=f_lbl)
        cy += int(round(20 * scale))
        if cy + me_img.height <= sh:
            ov.alpha_composite(me_img, (x_left, cy))

    patch = im.crop((0, sy0, sc_w, sy1)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, sy0))


def draw_left_element_panel(
    im: Image.Image,
    blocks: list[dict[str, object]],
    *,
    alpha: float = 1.0,
    y_top_720: int = 36,
) -> None:
    """Draw a frameless left-column canonical element inspector panel.

    Each block supports:
      - ``label`` (``str``) or ``label_img`` (``Image.Image``) bare syntax header
      - ``accent`` (``tuple[int, int, int]``) color for header text
      - ``sub`` (optional ``str``) short context note beside the header
      - ``math_imgs`` (``list[Image.Image]``) stacked left-aligned MathJax parameter rows
      - ``facts`` (optional ``list[tuple[str, str, tuple[int, int, int]]]``) count rows
    """
    a = clamp01(alpha)
    if a <= 0.02 or not blocks:
        return
    w, h = im.size
    scale = w / 1280.0
    f_hdr = _load_font(max(18, int(round(32 * scale))), bold=True)
    f_sub = _load_font(max(11, int(round(15 * scale))), bold=True)
    f_lbl = _load_font(max(11, int(round(15 * scale))), bold=True)
    f_val = _load_font(max(20, int(round(38 * scale))), bold=True)
    probe = ImageDraw.Draw(im)

    x_left = int(round(48 * scale))
    math_gap = int(round(10 * scale))
    hdr_gap = int(round(14 * scale))
    fact_row_h = int(round(58 * scale))
    fact_gap = int(round(14 * scale))
    div_gap = int(round(14 * scale))
    block_gap = int(round(16 * scale))
    div_w = int(round(76 * scale))

    # Pre-measure layout height & width
    max_w = 0.0
    tot_h = 0
    for bi, blk in enumerate(blocks):
        if bi > 0:
            tot_h += block_gap + 1 + block_gap
        hdr_h = 0
        hdr_w = 0.0
        if "label_img" in blk and isinstance(blk["label_img"], Image.Image):
            li = blk["label_img"]
            hdr_h = max(hdr_h, li.height)
            hdr_w = float(li.width)
        elif blk.get("label"):
            lt = str(blk["label"])
            bb = probe.textbbox((0, 0), lt, font=f_hdr)
            hdr_h = max(hdr_h, bb[3] - bb[1] + int(round(6 * scale)))
            hdr_w = float(bb[2] - bb[0])
        sub = str(blk.get("sub") or "")
        if sub:
            sw_sub = float(probe.textlength(sub, font=f_sub))
            hdr_w += int(round(14 * scale)) + sw_sub
        max_w = max(max_w, hdr_w)
        tot_h += hdr_h

        m_imgs: list[Image.Image] = list(blk.get("math_imgs") or [])  # type: ignore[arg-type]
        if m_imgs:
            tot_h += hdr_gap
            for mi, mimg in enumerate(m_imgs):
                max_w = max(max_w, float(mimg.width))
                tot_h += mimg.height + (math_gap if mi < len(m_imgs) - 1 else 0)

        facts: list[tuple[str, str, tuple[int, int, int]]] = list(
            blk.get("facts") or []  # type: ignore[arg-type]
        )
        if facts:
            tot_h += div_gap + 1 + div_gap
            for fi, (fl, fv, _) in enumerate(facts):
                max_w = max(
                    max_w,
                    float(probe.textlength(fl, font=f_lbl)),
                    float(probe.textlength(fv, font=f_val)),
                )
                tot_h += fact_row_h + (fact_gap if fi < len(facts) - 1 else 0)

    y_top = int(round(y_top_720 * scale))
    sc_w = min(w, int(round(x_left + max_w + 68 * scale)))
    sy0 = max(0, y_top - int(round(20 * scale)))
    sy1 = min(int(0.82 * h), y_top + tot_h + int(round(24 * scale)))
    sh = max(1, sy1 - sy0)

    xs = np.linspace(0.0, 1.0, sc_w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.38, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy_bot = np.clip((1.0 - ys) / 0.18, 0.0, 1.0)
    fy_bot = fy_bot * fy_bot * (3.0 - 2.0 * fy_bot)
    sc_arr = np.zeros((sh, sc_w, 4), dtype=np.uint8)
    sc_arr[..., 0] = BG_RGB[0]
    sc_arr[..., 1] = BG_RGB[1]
    sc_arr[..., 2] = BG_RGB[2]
    sc_arr[..., 3] = (232.0 * a * (fy_bot[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(sc_arr, mode="RGBA")
    od = ImageDraw.Draw(ov)

    ia = int(255 * a)
    sub_col = (176, 190, 212, int(235 * a))
    div_col = (86, 106, 134, int(165 * a))
    cy = y_top - sy0

    for bi, blk in enumerate(blocks):
        if bi > 0:
            cy += block_gap
            od.line(
                [(x_left, cy), (x_left + div_w, cy)],
                fill=div_col,
                width=max(1, int(round(scale))),
            )
            cy += 1 + block_gap

        accent: tuple[int, int, int] = blk.get("accent", EXPLORER_GOLD)  # type: ignore[assignment]
        hdr_h = 0
        sub_x = x_left
        if "label_img" in blk and isinstance(blk["label_img"], Image.Image):
            li = blk["label_img"]
            hdr_h = li.height
            ov.alpha_composite(li, (x_left, cy))
            sub_x = x_left + li.width + int(round(14 * scale))
        elif blk.get("label"):
            lt = str(blk["label"])
            bb = od.textbbox((0, 0), lt, font=f_hdr)
            hdr_h = bb[3] - bb[1] + int(round(6 * scale))
            od.text(
                (x_left - bb[0], cy + int(round(2 * scale)) - bb[1]),
                lt,
                fill=(*accent, ia),
                font=f_hdr,
            )
            sub_x = x_left + (bb[2] - bb[0]) + int(round(14 * scale))

        sub = str(blk.get("sub") or "")
        if sub:
            sb = od.textbbox((0, 0), sub, font=f_sub)
            sh_sub = sb[3] - sb[1]
            od.text(
                (sub_x, cy + (hdr_h - sh_sub) // 2 - sb[1]),
                sub,
                fill=sub_col,
                font=f_sub,
            )
        cy += hdr_h

        m_imgs = list(blk.get("math_imgs") or [])  # type: ignore[arg-type]
        if m_imgs:
            cy += hdr_gap
            for mi, mimg in enumerate(m_imgs):
                if cy + mimg.height <= sh:
                    ov.alpha_composite(mimg, (x_left, cy))
                cy += mimg.height + (math_gap if mi < len(m_imgs) - 1 else 0)

        facts = list(blk.get("facts") or [])  # type: ignore[arg-type]
        if facts:
            cy += div_gap
            od.line(
                [(x_left, cy), (x_left + div_w, cy)],
                fill=div_col,
                width=max(1, int(round(scale))),
            )
            cy += 1 + div_gap
            for fi, (fl, fv, fcol) in enumerate(facts):
                od.text((x_left, cy), fl, fill=sub_col, font=f_lbl)
                od.text((x_left, cy + int(round(17 * scale))), fv, fill=(*fcol, ia), font=f_val)
                cy += fact_row_h + (fact_gap if fi < len(facts) - 1 else 0)

    patch = im.crop((0, sy0, sc_w, sy1)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, sy0))


# ---------------------------------------------------------------------------
# Compact Caches & Native Exact-Viewport C99 HDR Renderers (ZERO PNG Scaling)
# ---------------------------------------------------------------------------


def ensure_golden_points_cache() -> Path:
    """Build compact weighted golden-point cache from ``sections/orbit_*.npz`` once."""
    if GOLDEN_CACHE_PATH.is_file() and GOLDEN_CACHE_PATH.stat().st_size > 1_000_000:
        return GOLDEN_CACHE_PATH

    sections_dir = WAVE_DIR / "sections"
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    ws_list: list[np.ndarray] = []
    st_list: list[np.ndarray] = []

    lsigs = np.asarray(np.load(RUNS_DIR / "l3_structures_sigs.npz")["lsigs"], dtype=np.float64)
    line_ang = (np.degrees(np.arctan2(-lsigs[:, 0], lsigs[:, 1])) + 180.0) % 30.0
    d_plus = np.abs(((line_ang - THETA_STAR_DEG) + 15.0) % 30.0 - 15.0)
    d_minus = np.abs(((line_ang - (30.0 - THETA_STAR_DEG)) + 15.0) % 30.0 - 15.0)
    star_line_mask = (d_plus < 1e-4) | (d_minus < 1e-4)

    for npz_path in sorted(sections_dir.glob("orbit_*.npz")):
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            mult = float(int(data["multiplicity"]))
            rep_idx = int(data["rep_line_idx"])
        counts = np.bincount(tri.ravel(), minlength=len(pt_x)).astype(np.float32)
        mask = counts > 0
        if not np.any(mask):
            continue
        # Keep only finite points within r <= 40 to keep zoom cache crisp & tight (~150 MB)
        px = pt_x[mask]
        py = pt_y[mask]
        r_ok = np.isfinite(px) & np.isfinite(py) & (np.abs(px) <= 40.0) & (np.abs(py) <= 40.0)
        if not np.any(r_ok):
            continue
        xs_list.append(px[r_ok].astype(np.float32))
        ys_list.append(py[r_ok].astype(np.float32))
        ws_list.append((counts[mask][r_ok] * (mult / 4.0)).astype(np.float32))
        st_list.append(
            np.full(int(r_ok.sum()), 1 if star_line_mask[rep_idx] else 0, dtype=np.uint8)
        )

    gx = np.concatenate(xs_list)
    gy = np.concatenate(ys_list)
    gw = np.concatenate(ws_list)
    gs = np.concatenate(st_list)
    np.savez(GOLDEN_CACHE_PATH, x=gx, y=gy, w=gw, is_star=gs)
    print(f"Built {GOLDEN_CACHE_PATH.name}: {len(gx):,} weighted golden-point entries")
    return GOLDEN_CACHE_PATH


def ensure_polar_dual_cache() -> Path:
    """Build compact Polar Dual cache (origin & Seed-A centered) for native HDR zooms."""
    if POLAR_CACHE_PATH.is_file() and POLAR_CACHE_PATH.stat().st_size > 100_000:
        return POLAR_CACHE_PATH

    lsigs = np.asarray(np.load(RUNS_DIR / "l3_structures_sigs.npz")["lsigs"], dtype=np.float64)
    nsec = np.zeros(len(lsigs), dtype=np.float64)
    for raw in (WAVE_DIR / "orbit_results.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(raw)
        ns = float(row["n_sections"])
        for li in row["members"]:
            nsec[int(li)] = ns

    a, b, c = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]
    line_ang = (np.degrees(np.arctan2(-a, b)) + 180.0) % 30.0
    d_plus = np.abs(((line_ang - THETA_STAR_DEG) + 15.0) % 30.0 - 15.0)
    d_minus = np.abs(((line_ang - (30.0 - THETA_STAR_DEG)) + 15.0) % 30.0 - 15.0)
    is_star = (d_plus < 1e-4) | (d_minus < 1e-4)
    fold_ang = np.minimum(line_ang, 30.0 - line_ang)
    spread_key = np.round(fold_ang * 1000.0).astype(np.int64)

    ok = np.abs(c) > 1e-9
    ux = np.where(ok, -a / np.where(ok, c, 1.0), np.nan)
    uy = np.where(ok, -b / np.where(ok, c, 1.0), np.nan)

    cp = c - 0.5 * a
    ok_a = np.abs(cp) > 1e-9
    ax = np.where(ok_a, -a / np.where(ok_a, cp, 1.0), np.nan)
    ay = np.where(ok_a, -b / np.where(ok_a, cp, 1.0), np.nan)

    np.savez(
        POLAR_CACHE_PATH,
        ux=ux,
        uy=uy,
        ax=ax,
        ay=ay,
        ok=ok,
        ok_a=ok_a,
        nsec=nsec,
        is_star=is_star,
        spread_key=spread_key,
    )
    print(f"Built {POLAR_CACHE_PATH.name}: {int(ok.sum()):,} origin dual pts")
    return POLAR_CACHE_PATH


_FAST_LIB: ctypes.CDLL | None = None
_FAST_LIB_TRIED = False

_C_FAST_SRC = r"""
#include <math.h>
#include <stdint.h>

static inline void add_px(float *buf, int64_t H, int64_t W, int64_t x, int64_t y, float w) {
    if (x >= 0 && x < W && y >= 0 && y < H) {
        buf[y * W + x] += w;
    }
}

void accum_circles_fast(
    float *buf, int64_t H, int64_t W,
    const double *cx, const double *cy, const double *r,
    int64_t n,
    double xmin, double xmax, double ymin, double ymax,
    float w
) {
    double sx = (double)(W - 1) / (xmax - xmin);
    double sy = (double)(H - 1) / (ymax - ymin);
    double two_pi = 6.28318530717958647692;
    const int N_ARC = 64;
    double arc_dt = two_pi / (double)N_ARC;
    double pad_c = 1.0 / (sx < sy ? sx : sy);
    for (int64_t i = 0; i < n; i++) {
        double cxi = cx[i], cyi = cy[i], ri = r[i];
        if (ri <= 0.0) continue;
        if (cxi + ri < xmin || cxi - ri > xmax || cyi + ri < ymin || cyi - ri > ymax) {
            continue;
        }
        double r_px = ri * (sx > sy ? sx : sy);
        if (r_px < 1.0) continue;
        int64_t total_steps = (int64_t)ceil(two_pi * r_px * 1.08);
        if (total_steps < 32) total_steps = 32;
        if (total_steps > 24000) total_steps = 24000;
        if (r_px <= 110.0) {
            double dtheta = two_pi / (double)total_steps;
            double ct = cos(dtheta), st = sin(dtheta);
            double dx = ri, dy = 0.0;
            for (int64_t k = 0; k < total_steps; k++) {
                double wx = cxi + dx, wy = cyi + dy;
                if (wx >= xmin && wx <= xmax && wy >= ymin && wy <= ymax) {
                    int64_t ix = (int64_t)llround((wx - xmin) * sx);
                    int64_t iy = (int64_t)llround((ymax - wy) * sy);
                    add_px(buf, H, W, ix, iy, w);
                }
                double ndx = dx * ct - dy * st;
                double ndy = dx * st + dy * ct;
                dx = ndx; dy = ndy;
            }
            continue;
        }
        int64_t steps_per_arc = (total_steps + N_ARC - 1) / N_ARC;
        double dtheta = arc_dt / (double)steps_per_arc;
        double ct = cos(dtheta), st = sin(dtheta);
        double chord_pad = ri * (1.0 - cos(arc_dt * 0.5)) + pad_c;
        for (int a = 0; a < N_ARC; a++) {
            double t0 = a * arc_dt;
            double t1 = t0 + arc_dt;
            double x0 = cxi + ri * cos(t0), y0 = cyi + ri * sin(t0);
            double x1 = cxi + ri * cos(t1), y1 = cyi + ri * sin(t1);
            double ax_min = (x0 < x1 ? x0 : x1) - chord_pad;
            double ax_max = (x0 > x1 ? x0 : x1) + chord_pad;
            double ay_min = (y0 < y1 ? y0 : y1) - chord_pad;
            double ay_max = (y0 > y1 ? y0 : y1) + chord_pad;
            if (ax_max < xmin || ax_min > xmax || ay_max < ymin || ay_min > ymax) {
                continue;
            }
            double dx = ri * cos(t0), dy = ri * sin(t0);
            for (int64_t k = 0; k < steps_per_arc; k++) {
                double wx = cxi + dx, wy = cyi + dy;
                if (wx >= xmin && wx <= xmax && wy >= ymin && wy <= ymax) {
                    int64_t ix = (int64_t)llround((wx - xmin) * sx);
                    int64_t iy = (int64_t)llround((ymax - wy) * sy);
                    add_px(buf, H, W, ix, iy, w);
                }
                double ndx = dx * ct - dy * st;
                double ndy = dx * st + dy * ct;
                dx = ndx; dy = ndy;
            }
        }
    }
}

void accum_points_f32_d2(
    float *buf, int64_t H, int64_t W,
    const float *x, const float *y, const float *w,
    int64_t n,
    double xmin, double xmax, double ymin, double ymax,
    float radius_px
) {
    double sx = (double)(W - 1) / (xmax - xmin);
    double sy = (double)(H - 1) / (ymax - ymin);
    double ax_max = fabs(xmin) > fabs(xmax) ? fabs(xmin) : fabs(xmax);
    double ay_max = fabs(ymin) > fabs(ymax) ? fabs(ymin) : fabs(ymax);
    int use_star = (radius_px > 0.65f);
    int rad = use_star ? (int)ceil(radius_px * 2.4) : 0;
    if (rad > 12) rad = 12;
    double inv_2s2 = use_star ? 1.0 / (2.0 * (double)radius_px * (double)radius_px) : 0.0;
    double pad_x = use_star ? (double)rad / sx : 0.0;
    double pad_y = use_star ? (double)rad / sy : 0.0;
    ax_max += pad_x;
    ay_max += pad_y;
    for (int64_t i = 0; i < n; i++) {
        double wx = (double)x[i];
        double wy = (double)y[i];
        double awx = fabs(wx), awy = fabs(wy);
        if (awx > ax_max || awy > ay_max) continue;
        float wi = w[i];
        double xs[4] = {wx, -wx, wx, -wx};
        double ys[4] = {wy, wy, -wy, -wy};
        for (int s = 0; s < 4; s++) {
            double pxw = xs[s], pyw = ys[s];
            if (pxw < xmin - pad_x || pxw > xmax + pad_x ||
                pyw < ymin - pad_y || pyw > ymax + pad_y) continue;
            double fpx = (pxw - xmin) * sx;
            double fpy = (ymax - pyw) * sy;
            int64_t ix = (int64_t)llround(fpx);
            int64_t iy = (int64_t)llround(fpy);
            if (!use_star) {
                add_px(buf, H, W, ix, iy, wi);
            } else {
                for (int dy = -rad; dy <= rad; dy++) {
                    int64_t py = iy + dy;
                    if (py < 0 || py >= H) continue;
                    double ddy = (double)py - fpy;
                    for (int dx = -rad; dx <= rad; dx++) {
                        int64_t px = ix + dx;
                        if (px < 0 || px >= W) continue;
                        double ddx = (double)px - fpx;
                        double r2 = ddx * ddx + ddy * ddy;
                        if (r2 <= (double)(rad * rad)) {
                            buf[py * W + px] += wi * (float)exp(-r2 * inv_2s2);
                        }
                    }
                }
            }
        }
    }
}
"""


def _load_fast_lib() -> ctypes.CDLL | None:
    global _FAST_LIB, _FAST_LIB_TRIED
    if _FAST_LIB_TRIED:
        return _FAST_LIB
    _FAST_LIB_TRIED = True
    c_dir = _HERE / ".c_cache"
    c_dir.mkdir(parents=True, exist_ok=True)
    src_path = c_dir / "fast_render_v2.c"
    so_path = c_dir / "fast_render_v2.so"
    if not so_path.is_file() or not src_path.is_file() or src_path.read_text() != _C_FAST_SRC:
        src_path.write_text(_C_FAST_SRC, encoding="utf-8")
        res = subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", "-o", str(so_path), str(src_path), "-lm"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.accum_circles_fast.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_float,
        ]
        lib.accum_points_f32_d2.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_float,
        ]
        _FAST_LIB = lib
    except OSError:
        _FAST_LIB = None
    return _FAST_LIB


def accum_circles_fast(
    buf: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    r: np.ndarray,
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    w: float = 1.0,
) -> None:
    """Arc-clipped C99 circle accumulator (~6-10x faster on close-up viewports)."""
    n = len(cx)
    if n == 0:
        return
    lib = _load_fast_lib()
    if lib is not None:
        h_b, w_b = buf.shape
        cxa = np.ascontiguousarray(cx, dtype=np.float64)
        cya = np.ascontiguousarray(cy, dtype=np.float64)
        ra = np.ascontiguousarray(r, dtype=np.float64)
        lib.accum_circles_fast(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h_b,
            w_b,
            cxa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cya.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ra.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            float(xmin),
            float(xmax),
            float(ymin),
            float(ymax),
            float(w),
        )
        return
    accum_circles(buf, cx, cy, r, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)


def tone_map_structures_rgb(
    lb_arr: np.ndarray,
    cb_arr: np.ndarray,
    l_sc: float,
    c_sc: float,
    gamma_l: float = 1.9,
    gamma_c: float = 2.0,
) -> Image.Image:
    """Deep-obsidian dominant-hue HDR map: CYAN lines + MAGENTA circles (zero washout)."""
    lv = np.clip(np.log1p(lb_arr * l_sc) / math.log1p(10.0), 0.0, 1.0) ** gamma_l
    cv = np.clip(np.log1p(cb_arr * c_sc) / math.log1p(10.0), 0.0, 1.0) ** gamma_c
    mx = np.maximum(lv, cv) + 1e-6
    dl = lv * (lv / mx) ** 0.55
    dc = cv * (cv / mx) ** 0.55
    rgb = np.empty((*lb_arr.shape, 3), dtype=np.float32)
    rgb[:, :, 0] = BG_RGB[0] + dl * 48.0 + dc * 238.0
    rgb[:, :, 1] = BG_RGB[1] + dl * 204.0 + dc * 68.0
    rgb[:, :, 2] = BG_RGB[2] + dl * 248.0 + dc * 252.0
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def render_l3_structures_native(
    la: np.ndarray,
    lb: np.ndarray,
    lc: np.ndarray,
    ccx: np.ndarray,
    ccy: np.ndarray,
    ccr: np.ndarray,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    mode: Literal["combined", "lines", "circles"] = "combined",
    l_gain: float = 1.0,
    c_gain: float = 1.0,
    gamma: float = 1.85,
) -> Image.Image:
    """Render L3 structures natively at exact ``(w, h)`` viewport pixels (ZERO PNG scaling)."""
    half_y = half_x * h / w
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    l_buf = np.zeros((h, w), dtype=np.float32)
    c_buf = np.zeros((h, w), dtype=np.float32)
    if mode in ("combined", "lines"):
        accum_lines(l_buf, la, lb, lc, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    if mode in ("combined", "circles"):
        accum_circles_fast(c_buf, ccx, ccy, ccr, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    # Subtract background floor (p35) so dense core fog drops cleanly to obsidian #05070c!
    l_nz = l_buf[l_buf > 0]
    c_nz = c_buf[c_buf > 0]
    if l_nz.size > 0:
        l_lo = float(np.percentile(l_nz, 30.0)) if half_x < 4.5 else 0.0
        l_hi = max(l_lo + 1.0, float(np.percentile(l_nz, 99.5)))
        l_adj = np.maximum(0.0, l_buf - l_lo)
        l_sc = l_gain * 5.0 / (l_hi - l_lo)
    else:
        l_adj = l_buf
        l_sc = 1.0
    if c_nz.size > 0:
        c_lo = float(np.percentile(c_nz, 30.0)) if half_x < 4.5 else 0.0
        c_hi = max(c_lo + 1.0, float(np.percentile(c_nz, 99.5)))
        c_adj = np.maximum(0.0, c_buf - c_lo)
        c_sc = c_gain * 5.0 / (c_hi - c_lo)
    else:
        c_adj = c_buf
        c_sc = 1.0
    return tone_map_structures_rgb(
        l_adj, c_adj, l_sc, c_sc, gamma_l=gamma, gamma_c=gamma + 0.05
    )


def render_golden_field_native(
    gx: np.ndarray,
    gy: np.ndarray,
    gw: np.ndarray,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    palette: Literal["gold", "cyan_gold"] = "gold",
    star_radius_px: float | None = None,
) -> Image.Image:
    """Render golden points natively at exact ``(w, h)`` viewport pixels (ZERO PNG scaling)."""
    half_y = half_x * h / w
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    if star_radius_px is None:
        if half_x < 1.2:
            star_radius_px = min(4.2, 1.1 + 1.15 * math.log(max(1.0, 1.2 / half_x))) * (
                w / 1280.0
            )
        else:
            star_radius_px = 0.0

    buf = np.zeros((h, w), dtype=np.float32)
    lib = _load_fast_lib()
    if lib is not None:
        gxa = np.ascontiguousarray(gx, dtype=np.float32)
        gya = np.ascontiguousarray(gy, dtype=np.float32)
        gwa = np.ascontiguousarray(gw, dtype=np.float32)
        lib.accum_points_f32_d2(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h,
            w,
            gxa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gya.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            gwa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(gxa),
            float(xmin),
            float(xmax),
            float(ymin),
            float(ymax),
            float(star_radius_px),
        )
    elif star_radius_px > 0.65:
        accum_star_points(
            buf, gx, gy, gw, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
            radius_px=star_radius_px, reflect_d2=True,
        )
    else:
        accum_points(buf, gx, gy, gw, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, reflect_d2=True)

    nz = buf[buf > 0]
    if nz.size == 0:
        return Image.new("RGB", (w, h), BG_RGB)
    p_hi = max(1.0, float(np.percentile(nz, 99.1)))
    val = np.clip(np.log1p(buf * (12.0 / p_hi)) / math.log1p(18.0), 0.0, 1.0)
    rgb = np.empty((h, w, 3), dtype=np.float32)
    if palette == "gold":
        rgb[:, :, 0] = BG_RGB[0] + (val**0.72) * 250.0
        rgb[:, :, 1] = BG_RGB[1] + (val**1.14) * 208.0 + (val**3.2) * 42.0
        rgb[:, :, 2] = BG_RGB[2] + (val**2.25) * 185.0 + (val**4.2) * 65.0
    else:
        rgb[:, :, 0] = BG_RGB[0] + (val**1.30) * 245.0
        rgb[:, :, 1] = BG_RGB[1] + (val**0.84) * 212.0
        rgb[:, :, 2] = BG_RGB[2] + (val**0.68) * 248.0
    core_im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    if half_x < 2.5:
        return core_im
    # Fast 1/4-res downsample-blur-upsample bloom (~15x faster than full-res blur!)
    small = core_im.resize((max(16, w // 4), max(16, h // 4)), Image.Resampling.BILINEAR)
    halo = small.filter(ImageFilter.GaussianBlur(radius=1.1)).resize(
        (w, h), Image.Resampling.BILINEAR
    )
    out = np.clip(
        np.asarray(core_im, dtype=np.float32) + np.asarray(halo, dtype=np.float32) * 0.30,
        0,
        255,
    )
    return Image.fromarray(out.astype(np.uint8), mode="RGB")


def render_polar_dual_native(
    dx: np.ndarray,
    dy: np.ndarray,
    wt: np.ndarray,
    colors: np.ndarray,
    cx: float,
    cy: float,
    half_x: float,
    w: int,
    h: int,
    dot_radius_px: int = 3,
    show_unit_circle: bool = True,
) -> Image.Image:
    """Render Polar Dual scatter natively at exact ``(w, h)`` viewport pixels."""
    half_y = half_x * h / w
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    mask = (
        np.isfinite(dx)
        & np.isfinite(dy)
        & (dx >= xmin)
        & (dx <= xmax)
        & (dy >= ymin)
        & (dy <= ymax)
    )
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    if np.any(mask):
        px = np.clip(((dx[mask] - xmin) / (xmax - xmin)) * (w - 1), 0, w - 1).astype(np.int32)
        py = np.clip(((ymax - dy[mask]) / (ymax - ymin)) * (h - 1), 0, h - 1).astype(np.int32)
        wv = wt[mask].astype(np.float32)
        cv = colors[mask].astype(np.float32)
        rr = max(1, int(round(dot_radius_px * (w / 1280.0))))
        r2_max = rr * rr
        sigma2 = max(1.2, r2_max * 0.42)
        for dy_o in range(-rr, rr + 1):
            for dx_o in range(-rr, rr + 1):
                r2 = dx_o * dx_o + dy_o * dy_o
                if r2 <= r2_max:
                    kw = math.exp(-r2 / sigma2)
                    px_o = np.clip(px + dx_o, 0, w - 1)
                    py_o = np.clip(py + dy_o, 0, h - 1)
                    wk = wv * kw
                    for ci in range(3):
                        np.add.at(rgb[:, :, ci], (py_o, px_o), wk * cv[:, ci])

    lum = np.max(rgb, axis=2)
    nz = lum[lum > 0.05]
    p90 = float(np.percentile(nz, 90.0)) if nz.size > 0 else 1.0
    sc = 1.25 / max(p90, 1e-6)
    norm_lum = np.clip(lum * sc, 0.0, 12.0)
    disp_lum = np.clip((norm_lum / (1.0 + norm_lum * 0.42)) ** 0.58, 0.0, 1.0)
    hue_rgb = rgb / np.maximum(lum[:, :, None], 1e-6)
    core_f = np.clip(hue_rgb * disp_lum[:, :, None] * 255.0, 0.0, 255.0)
    core_im = Image.fromarray(core_f.astype(np.uint8), mode="RGB")
    halo_im = core_im.filter(ImageFilter.GaussianBlur(radius=1.8 * (w / 1280.0)))
    bg = np.array(BG_RGB, dtype=np.float32)[None, None, :]
    out_f = np.clip(bg + core_f + np.asarray(halo_im, dtype=np.float32) * 0.52, 0, 255)
    im = Image.fromarray(out_f.astype(np.uint8), mode="RGB")
    if show_unit_circle:
        ec = ExplorerCanvas(w, h, ss=2, transparent=True)
        ec.draw_circle_static(
            (0.0, 0.0), 1.0, cx, cy, half_x, EXPLORER_CIRCLE, alpha=210, width_px=2.0
        )
        im = composite_explorer_over_rgb(im, ec.finish())
    return im
