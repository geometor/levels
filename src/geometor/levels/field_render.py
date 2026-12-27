"""High-resolution HDR light-field and distribution renderers for Level 3."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .l3_fast_scan import extract_progressive_ranges_from_triples

__all__ = [
    "SCALE_FAMILY_SPECS",
    "SPREAD_FAMILY_SPECS",
    "accum_circles",
    "accum_lines",
    "accum_points",
    "accum_segments",
    "accum_star_points",
    "classify_scale_family",
    "render_field_distribution_atlas",
    "render_golden_pencils_atlas",
    "render_grouped_by_range_size",
    "render_grouped_by_segment_size",
    "render_lines_by_spread_family",
    "render_ranges_by_scale_family",
    "render_totality_golden_field",
    "render_totality_multiscale",
    "render_totality_structures",
    "render_twisted_star_hdr",
]

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_LOG_PHI = math.log(_PHI)

_C_RENDER_SRC = r"""
#include <math.h>
#include <stdint.h>

static inline void add_px(float *buf, int64_t H, int64_t W, int64_t x, int64_t y, float w) {
    if (x >= 0 && x < W && y >= 0 && y < H) {
        buf[y * W + x] += w;
    }
}

static void draw_seg_px(
    float *buf, int64_t H, int64_t W,
    double sx0, double sy0, double sx1, double sy1, float w
) {
    double dx = sx1 - sx0;
    double dy = sy1 - sy0;
    double steps = fabs(dx) > fabs(dy) ? fabs(dx) : fabs(dy);
    if (steps < 0.5) {
        int64_t ix = (int64_t)llround(sx0);
        int64_t iy = (int64_t)llround(sy0);
        add_px(buf, H, W, ix, iy, w);
        return;
    }
    if (steps > (double)(H + W) * 2.0) {
        return;
    }
    int64_t nsteps = (int64_t)ceil(steps);
    double inc_x = dx / (double)nsteps;
    double inc_y = dy / (double)nsteps;
    double x = sx0;
    double y = sy0;
    for (int64_t k = 0; k <= nsteps; k++) {
        int64_t ix = (int64_t)llround(x);
        int64_t iy = (int64_t)llround(y);
        add_px(buf, H, W, ix, iy, w);
        x += inc_x;
        y += inc_y;
    }
}

static int clip_segment(
    double *x0, double *y0, double *x1, double *y1,
    double xmin, double xmax, double ymin, double ymax
) {
    double dx = *x1 - *x0;
    double dy = *y1 - *y0;
    double t0 = 0.0;
    double t1 = 1.0;
    double p[4] = {-dx, dx, -dy, dy};
    double q[4] = {*x0 - xmin, xmax - *x0, *y0 - ymin, ymax - *y0};
    for (int i = 0; i < 4; i++) {
        if (fabs(p[i]) < 1e-15) {
            if (q[i] < 0.0) return 0;
        } else {
            double t = q[i] / p[i];
            if (p[i] < 0.0) {
                if (t > t1) return 0;
                if (t > t0) t0 = t;
            } else {
                if (t < t0) return 0;
                if (t < t1) t1 = t;
            }
        }
    }
    double nx0 = *x0 + t0 * dx;
    double ny0 = *y0 + t0 * dy;
    double nx1 = *x0 + t1 * dx;
    double ny1 = *y0 + t1 * dy;
    *x0 = nx0; *y0 = ny0; *x1 = nx1; *y1 = ny1;
    return 1;
}

static void draw_world_seg(
    float *buf, int64_t H, int64_t W,
    double x0, double y0, double x1, double y1, float w,
    double xmin, double xmax, double ymin, double ymax,
    double sx, double sy
) {
    if (!clip_segment(&x0, &y0, &x1, &y1, xmin, xmax, ymin, ymax)) {
        return;
    }
    double px0 = (x0 - xmin) * sx;
    double py0 = (ymax - y0) * sy;
    double px1 = (x1 - xmin) * sx;
    double py1 = (ymax - y1) * sy;
    draw_seg_px(buf, H, W, px0, py0, px1, py1, w);
}

void accum_segments(
    float *buf, int64_t H, int64_t W,
    const double *x0, const double *y0,
    const double *x1, const double *y1,
    const float *weights, int64_t n,
    double xmin, double xmax, double ymin, double ymax,
    int32_t reflect_d2
) {
    double sx = (double)(W - 1) / (xmax - xmin);
    double sy = (double)(H - 1) / (ymax - ymin);
    for (int64_t i = 0; i < n; i++) {
        double ax = x0[i], ay = y0[i], bx = x1[i], by = y1[i];
        float w = weights[i];
        if (!reflect_d2) {
            draw_world_seg(buf, H, W, ax, ay, bx, by, w, xmin, xmax, ymin, ymax, sx, sy);
        } else {
            draw_world_seg(buf, H, W, ax, ay, bx, by, w, xmin, xmax, ymin, ymax, sx, sy);
            draw_world_seg(buf, H, W, -ax, ay, -bx, by, w, xmin, xmax, ymin, ymax, sx, sy);
            draw_world_seg(buf, H, W, ax, -ay, bx, -by, w, xmin, xmax, ymin, ymax, sx, sy);
            draw_world_seg(buf, H, W, -ax, -ay, -bx, -by, w, xmin, xmax, ymin, ymax, sx, sy);
        }
    }
}

void accum_lines(
    float *buf, int64_t H, int64_t W,
    const double *a, const double *b, const double *c,
    int64_t n,
    double xmin, double xmax, double ymin, double ymax,
    float w
) {
    double sx = (double)(W - 1) / (xmax - xmin);
    double sy = (double)(H - 1) / (ymax - ymin);
    double cx_w = 0.5 * (xmin + xmax);
    double cy_w = 0.5 * (ymin + ymax);
    double half_span = (xmax - xmin) + (ymax - ymin);
    for (int64_t i = 0; i < n; i++) {
        double ai = a[i], bi = b[i], ci = c[i];
        double norm2 = ai * ai + bi * bi;
        if (norm2 < 1e-30) continue;
        double dist = (ai * cx_w + bi * cy_w + ci) / norm2;
        double p0x = cx_w - ai * dist;
        double p0y = cy_w - bi * dist;
        double norm = sqrt(norm2);
        double ux = -bi / norm;
        double uy = ai / norm;
        double x0 = p0x - ux * half_span;
        double y0 = p0y - uy * half_span;
        double x1 = p0x + ux * half_span;
        double y1 = p0y + uy * half_span;
        draw_world_seg(buf, H, W, x0, y0, x1, y1, w, xmin, xmax, ymin, ymax, sx, sy);
    }
}

void accum_circles(
    float *buf, int64_t H, int64_t W,
    const double *cx, const double *cy, const double *r,
    int64_t n,
    double xmin, double xmax, double ymin, double ymax,
    float w
) {
    double sx = (double)(W - 1) / (xmax - xmin);
    double sy = (double)(H - 1) / (ymax - ymin);
    double two_pi = 6.28318530717958647692;
    for (int64_t i = 0; i < n; i++) {
        double cxi = cx[i], cyi = cy[i], ri = r[i];
        if (ri <= 0.0) continue;
        if (cxi + ri < xmin || cxi - ri > xmax || cyi + ri < ymin || cyi - ri > ymax) {
            continue;
        }
        double r_px = ri * (sx > sy ? sx : sy);
        if (r_px < 1.0) continue;
        int64_t steps = (int64_t)ceil(two_pi * r_px * 1.15);
        if (steps < 32) steps = 32;
        if (steps > 24000) steps = 24000;
        double dtheta = two_pi / (double)steps;
        double ct = cos(dtheta);
        double st = sin(dtheta);
        double dx = ri;
        double dy = 0.0;
        for (int64_t k = 0; k < steps; k++) {
            double wx = cxi + dx;
            double wy = cyi + dy;
            if (wx >= xmin && wx <= xmax && wy >= ymin && wy <= ymax) {
                int64_t ix = (int64_t)llround((wx - xmin) * sx);
                int64_t iy = (int64_t)llround((ymax - wy) * sy);
                add_px(buf, H, W, ix, iy, w);
            }
            double ndx = dx * ct - dy * st;
            double ndy = dx * st + dy * ct;
            dx = ndx;
            dy = ndy;
        }
    }
}

void accum_points(
    float *buf, int64_t H, int64_t W,
    const double *x, const double *y, const float *weights,
    int64_t n,
    double xmin, double xmax, double ymin, double ymax,
    int32_t reflect_d2
) {
    double sx = (double)(W - 1) / (xmax - xmin);
    double sy = (double)(H - 1) / (ymax - ymin);
    for (int64_t i = 0; i < n; i++) {
        double wx = x[i], wy = y[i];
        float w = weights[i];
        if (wx >= xmin && wx <= xmax && wy >= ymin && wy <= ymax) {
            add_px(buf, H, W, (int64_t)llround((wx - xmin) * sx),
                   (int64_t)llround((ymax - wy) * sy), w);
        }
        if (reflect_d2) {
            if (-wx >= xmin && -wx <= xmax && wy >= ymin && wy <= ymax) {
                add_px(buf, H, W, (int64_t)llround((-wx - xmin) * sx),
                       (int64_t)llround((ymax - wy) * sy), w);
            }
            if (wx >= xmin && wx <= xmax && -wy >= ymin && -wy <= ymax) {
                add_px(buf, H, W, (int64_t)llround((wx - xmin) * sx),
                       (int64_t)llround((ymax + wy) * sy), w);
            }
            if (-wx >= xmin && -wx <= xmax && -wy >= ymin && -wy <= ymax) {
                add_px(buf, H, W, (int64_t)llround((-wx - xmin) * sx),
                       (int64_t)llround((ymax + wy) * sy), w);
            }
        }
    }
}

static void splat_star(
    float *buf, int64_t H, int64_t W,
    double px, double py, float w, double sigma, int64_t rad
) {
    double inv2s2 = 0.5 / (sigma * sigma);
    int64_t x0 = (int64_t)floor(px) - rad;
    int64_t x1 = (int64_t)ceil(px) + rad;
    int64_t y0 = (int64_t)floor(py) - rad;
    int64_t y1 = (int64_t)ceil(py) + rad;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= W) x1 = W - 1;
    if (y1 >= H) y1 = H - 1;
    for (int64_t iy = y0; iy <= y1; iy++) {
        double dy = (double)iy - py;
        double dy2 = dy * dy;
        float *row = buf + iy * W;
        for (int64_t ix = x0; ix <= x1; ix++) {
            double dx = (double)ix - px;
            double d2 = dx * dx + dy2;
            double g = exp(-d2 * inv2s2);
            if (g > 1e-4) {
                row[ix] += (float)(w * g);
            }
        }
    }
}

void accum_star_points(
    float *buf, int64_t H, int64_t W,
    const double *x, const double *y, const float *weights,
    int64_t n,
    double xmin, double xmax, double ymin, double ymax,
    double radius_px,
    int32_t reflect_d2
) {
    double sx = (double)(W - 1) / (xmax - xmin);
    double sy = (double)(H - 1) / (ymax - ymin);
    double sigma = radius_px > 0.25 ? radius_px : 0.25;
    int64_t rad = (int64_t)ceil(sigma * 3.0);
    double pad_x = (double)rad / sx;
    double pad_y = (double)rad / sy;
    double xlo = xmin - pad_x, xhi = xmax + pad_x;
    double ylo = ymin - pad_y, yhi = ymax + pad_y;
    for (int64_t i = 0; i < n; i++) {
        double wx = x[i], wy = y[i];
        float w = weights[i];
        if (wx >= xlo && wx <= xhi && wy >= ylo && wy <= yhi) {
            splat_star(buf, H, W, (wx - xmin) * sx, (ymax - wy) * sy, w, sigma, rad);
        }
        if (reflect_d2) {
            if (-wx >= xlo && -wx <= xhi && wy >= ylo && wy <= yhi) {
                splat_star(buf, H, W, (-wx - xmin) * sx, (ymax - wy) * sy, w, sigma, rad);
            }
            if (wx >= xlo && wx <= xhi && -wy >= ylo && -wy <= yhi) {
                splat_star(buf, H, W, (wx - xmin) * sx, (ymax + wy) * sy, w, sigma, rad);
            }
            if (-wx >= xlo && -wx <= xhi && -wy >= ylo && -wy <= yhi) {
                splat_star(buf, H, W, (-wx - xmin) * sx, (ymax + wy) * sy, w, sigma, rad);
            }
        }
    }
}
"""

_RENDER_LIB: ctypes.CDLL | None | bool = False


def _compile_render_kernel() -> ctypes.CDLL | None:
    """Compile and cache the C99 raster accumulation library."""
    global _RENDER_LIB
    if _RENDER_LIB is not False:
        return _RENDER_LIB  # type: ignore[return-value]

    gcc = shutil.which("gcc")
    if gcc is None:
        _RENDER_LIB = None
        return None

    digest = hashlib.sha256(_C_RENDER_SRC.encode("utf-8")).hexdigest()[:16]
    build_dir = Path("/tmp/geometor_l3_kernels")
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"render_kernel_{digest}.so"

    if not so_path.exists():
        pid = os.getpid()
        tmp_src = build_dir / f"render_kernel_{digest}.{pid}.c"
        tmp_so = build_dir / f"render_kernel_{digest}.{pid}.so"
        try:
            tmp_src.write_text(_C_RENDER_SRC, encoding="utf-8")
            proc = subprocess.run(
                [
                    gcc,
                    "-O3",
                    "-march=native",
                    "-shared",
                    "-fPIC",
                    str(tmp_src),
                    "-lm",
                    "-o",
                    str(tmp_so),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                _RENDER_LIB = None
                return None
            tmp_so.replace(so_path)
        finally:
            tmp_src.unlink(missing_ok=True)
            tmp_so.unlink(missing_ok=True)

    lib = ctypes.CDLL(str(so_path))
    dbl_p = ctypes.POINTER(ctypes.c_double)
    flt_p = ctypes.POINTER(ctypes.c_float)

    lib.accum_segments.argtypes = [
        flt_p,
        ctypes.c_int64,
        ctypes.c_int64,
        dbl_p,
        dbl_p,
        dbl_p,
        dbl_p,
        flt_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
    ]
    lib.accum_lines.argtypes = [
        flt_p,
        ctypes.c_int64,
        ctypes.c_int64,
        dbl_p,
        dbl_p,
        dbl_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_float,
    ]
    lib.accum_circles.argtypes = [
        flt_p,
        ctypes.c_int64,
        ctypes.c_int64,
        dbl_p,
        dbl_p,
        dbl_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_float,
    ]
    lib.accum_points.argtypes = [
        flt_p,
        ctypes.c_int64,
        ctypes.c_int64,
        dbl_p,
        dbl_p,
        flt_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
    ]
    lib.accum_star_points.argtypes = [
        flt_p,
        ctypes.c_int64,
        ctypes.c_int64,
        dbl_p,
        dbl_p,
        flt_p,
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
    ]
    _RENDER_LIB = lib
    return lib


def accum_segments(
    buf: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    reflect_d2: bool = False,
) -> None:
    """Accumulate anti-aliased line segments into a ``float32[H, W]`` buffer."""
    n = len(x0)
    if n == 0:
        return
    h, w = buf.shape
    ax = np.ascontiguousarray(x0, dtype=np.float64)
    ay = np.ascontiguousarray(y0, dtype=np.float64)
    bx = np.ascontiguousarray(x1, dtype=np.float64)
    by = np.ascontiguousarray(y1, dtype=np.float64)
    wt = (
        np.ones(n, dtype=np.float32)
        if weights is None
        else np.ascontiguousarray(weights, dtype=np.float32)
    )
    lib = _compile_render_kernel()
    if lib is not None:
        lib.accum_segments(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h,
            w,
            ax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ay.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            by.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            float(xmin),
            float(xmax),
            float(ymin),
            float(ymax),
            1 if reflect_d2 else 0,
        )
        return

    # Pure NumPy fallback
    sx = (w - 1) / (xmax - xmin)
    sy = (h - 1) / (ymax - ymin)
    signs = ((1, 1), (-1, 1), (1, -1), (-1, -1)) if reflect_d2 else ((1, 1),)
    for fx, fy in signs:
        for i in range(n):
            px0, py0 = (fx * ax[i] - xmin) * sx, (ymax - fy * ay[i]) * sy
            px1, py1 = (fx * bx[i] - xmin) * sx, (ymax - fy * by[i]) * sy
            steps = int(max(abs(px1 - px0), abs(py1 - py0), 1.0))
            if steps > 2 * (h + w):
                continue
            xs = np.rint(np.linspace(px0, px1, steps + 1)).astype(np.int64)
            ys = np.rint(np.linspace(py0, py1, steps + 1)).astype(np.int64)
            mask = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            np.add.at(buf, (ys[mask], xs[mask]), wt[i])


def accum_lines(
    buf: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    weight: float = 1.0,
) -> None:
    """Accumulate infinite lines ``a*x + b*y + c = 0`` into a ``float32[H, W]`` buffer."""
    n = len(a)
    if n == 0:
        return
    h, w = buf.shape
    aa = np.ascontiguousarray(a, dtype=np.float64)
    bb = np.ascontiguousarray(b, dtype=np.float64)
    cc = np.ascontiguousarray(c, dtype=np.float64)
    lib = _compile_render_kernel()
    if lib is not None:
        lib.accum_lines(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h,
            w,
            aa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            float(xmin),
            float(xmax),
            float(ymin),
            float(ymax),
            float(weight),
        )
        return

    cx_w = 0.5 * (xmin + xmax)
    cy_w = 0.5 * (ymin + ymax)
    half_span = (xmax - xmin) + (ymax - ymin)
    norm2 = aa * aa + bb * bb
    valid = norm2 > 1e-30
    dist = (aa[valid] * cx_w + bb[valid] * cy_w + cc[valid]) / norm2[valid]
    norm = np.sqrt(norm2[valid])
    p0x = cx_w - aa[valid] * dist
    p0y = cy_w - bb[valid] * dist
    ux = -bb[valid] / norm
    uy = aa[valid] / norm
    wt = np.full(int(valid.sum()), weight, dtype=np.float32)
    accum_segments(
        buf,
        p0x - ux * half_span,
        p0y - uy * half_span,
        p0x + ux * half_span,
        p0y + uy * half_span,
        wt,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
    )


def accum_circles(
    buf: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    r: np.ndarray,
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    weight: float = 1.0,
) -> None:
    """Accumulate circles ``(cx, cy, r)`` into a ``float32[H, W]`` buffer."""
    n = len(cx)
    if n == 0:
        return
    h, w = buf.shape
    cxa = np.ascontiguousarray(cx, dtype=np.float64)
    cya = np.ascontiguousarray(cy, dtype=np.float64)
    ra = np.ascontiguousarray(r, dtype=np.float64)
    lib = _compile_render_kernel()
    if lib is not None:
        lib.accum_circles(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h,
            w,
            cxa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cya.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ra.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            float(xmin),
            float(xmax),
            float(ymin),
            float(ymax),
            float(weight),
        )
        return

    sx = (w - 1) / (xmax - xmin)
    sy = (h - 1) / (ymax - ymin)
    for i in range(n):
        if ra[i] <= 0.0:
            continue
        steps = int(np.clip(2.0 * math.pi * ra[i] * max(sx, sy), 32, 8000))
        ang = np.linspace(0.0, 2.0 * math.pi, steps, endpoint=False)
        wx = cxa[i] + ra[i] * np.cos(ang)
        wy = cya[i] + ra[i] * np.sin(ang)
        mask = (wx >= xmin) & (wx <= xmax) & (wy >= ymin) & (wy <= ymax)
        ix = np.rint((wx[mask] - xmin) * sx).astype(np.int64)
        iy = np.rint((ymax - wy[mask]) * sy).astype(np.int64)
        np.add.at(buf, (iy, ix), weight)


def accum_points(
    buf: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    reflect_d2: bool = False,
) -> None:
    """Accumulate weighted 2D points into a ``float32[H, W]`` buffer."""
    n = len(x)
    if n == 0:
        return
    h, w = buf.shape
    xa = np.ascontiguousarray(x, dtype=np.float64)
    ya = np.ascontiguousarray(y, dtype=np.float64)
    wt = (
        np.ones(n, dtype=np.float32)
        if weights is None
        else np.ascontiguousarray(weights, dtype=np.float32)
    )
    lib = _compile_render_kernel()
    if lib is not None:
        lib.accum_points(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h,
            w,
            xa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ya.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            float(xmin),
            float(xmax),
            float(ymin),
            float(ymax),
            1 if reflect_d2 else 0,
        )
        return

    sx = (w - 1) / (xmax - xmin)
    sy = (h - 1) / (ymax - ymin)
    signs = ((1, 1), (-1, 1), (1, -1), (-1, -1)) if reflect_d2 else ((1, 1),)
    for fx, fy in signs:
        wx = fx * xa
        wy = fy * ya
        mask = (wx >= xmin) & (wx <= xmax) & (wy >= ymin) & (wy <= ymax)
        ix = np.rint((wx[mask] - xmin) * sx).astype(np.int64)
        iy = np.rint((ymax - wy[mask]) * sy).astype(np.int64)
        np.add.at(buf, (iy, ix), wt[mask])


def accum_star_points(
    buf: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    radius_px: float = 2.0,
    reflect_d2: bool = False,
) -> None:
    """Splat sub-pixel Gaussian star-discs into a ``float32[H, W]`` buffer."""
    n = len(x)
    if n == 0:
        return
    h, w = buf.shape
    xa = np.ascontiguousarray(x, dtype=np.float64)
    ya = np.ascontiguousarray(y, dtype=np.float64)
    wt = (
        np.ones(n, dtype=np.float32)
        if weights is None
        else np.ascontiguousarray(weights, dtype=np.float32)
    )
    lib = _compile_render_kernel()
    if lib is not None:
        lib.accum_star_points(
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h,
            w,
            xa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ya.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            wt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            float(xmin),
            float(xmax),
            float(ymin),
            float(ymax),
            float(radius_px),
            1 if reflect_d2 else 0,
        )
        return

    # Pure NumPy fallback
    accum_points(
        buf,
        xa,
        ya,
        wt,
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        reflect_d2=reflect_d2,
    )
    if radius_px > 0.6:
        buf[:] = _gaussian_blur_2d(buf, radius_px)


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 1D Gaussian blur using pure NumPy."""
    if sigma <= 0.0:
        return arr
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= k.sum()

    pad_x = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.empty_like(arr)
    tmp[:] = 0.0
    for i, ki in enumerate(k):
        tmp += ki * pad_x[:, i : i + arr.shape[1]]

    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(arr)
    out[:] = 0.0
    for i, ki in enumerate(k):
        out += ki * pad_y[i : i + arr.shape[0], :]
    return out


def _make_lut(stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    """Build a 1024-entry uint8 RGB colormap lookup table."""
    pos = np.linspace(0.0, 1.0, 1024)
    xs = [s[0] for s in stops]
    r = np.interp(pos, xs, [s[1][0] for s in stops])
    g = np.interp(pos, xs, [s[1][1] for s in stops])
    b = np.interp(pos, xs, [s[1][2] for s in stops])
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


_GOLD_NEBULA_LUT = _make_lut(
    [
        (0.00, (5, 7, 12)),
        (0.18, (48, 12, 30)),
        (0.42, (168, 56, 18)),
        (0.68, (244, 152, 36)),
        (0.86, (255, 214, 102)),
        (1.00, (255, 249, 232)),
    ]
)

_CYAN_EMBER_LUT = _make_lut(
    [
        (0.00, (5, 7, 12)),
        (0.22, (16, 48, 86)),
        (0.50, (36, 148, 198)),
        (0.76, (132, 232, 255)),
        (1.00, (242, 252, 255)),
    ]
)

_VIOLET_GOLD_LUT = _make_lut(
    [
        (0.00, (5, 7, 12)),
        (0.25, (56, 24, 108)),
        (0.55, (158, 54, 148)),
        (0.80, (248, 168, 64)),
        (1.00, (255, 248, 224)),
    ]
)


def _norm_log(
    buf: np.ndarray,
    *,
    p_hi: float = 99.85,
    gamma: float = 0.85,
    gain: float = 1.0,
) -> np.ndarray:
    """Apply smooth log1p HDR normalization returning values in ``[0, 1]``."""
    nz = buf[buf > 0.0]
    if nz.size == 0:
        return np.zeros_like(buf, dtype=np.float32)
    scale = float(np.percentile(nz, 65.0))
    if scale <= 0.0:
        scale = float(nz.mean())
    logged = np.log1p(buf / max(scale * 0.5, 1e-6))
    hi = float(np.percentile(logged[logged > 0.0], p_hi))
    hi = max(hi, 1e-6)
    out = np.clip((logged / hi) * gain, 0.0, 1.0)
    return np.power(out, gamma).astype(np.float32)


def _tonemap_rgb(
    buf: np.ndarray,
    lut: np.ndarray = _GOLD_NEBULA_LUT,
    *,
    p_hi: float = 99.85,
    gamma: float = 0.85,
    gain: float = 1.0,
) -> np.ndarray:
    """Tone-map a scalar ``float32[H, W]`` accumulation buffer into ``uint8[H, W, 3]``."""
    v = _norm_log(buf, p_hi=p_hi, gamma=gamma, gain=gain)
    idx = np.clip((v * (len(lut) - 1)).astype(np.int32), 0, len(lut) - 1)
    return lut[idx]


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp monospace font with Unicode math glyph coverage (no Matplotlib)."""
    candidates = [
        Path(
            "/usr/share/fonts/truetype/dejavu/"
            + ("DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf")
        ),
        Path(
            "/usr/share/fonts/truetype/liberation2/"
            + ("LiberationMono-Bold.ttf" if bold else "LiberationMono-Regular.ttf")
        ),
        Path(
            "/usr/share/fonts/opentype/urw-base35/"
            + ("NimbusMonoPS-Bold.otf" if bold else "NimbusMonoPS-Regular.otf")
        ),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _draw_vesica_overlay(
    draw: ImageDraw.ImageDraw,
    x0_px: int,
    y0_px: int,
    side: int,
    extent: float,
    *,
    color: tuple[int, int, int, int] = (255, 77, 255, 175),
    width: int = 2,
) -> None:
    """Draw the subtle Level-1 Vesica circles centered at ``(+-0.5, 0)``."""
    scale = (side - 1) / (2.0 * extent)
    r_px = 1.0 * scale
    if r_px < 4.0:
        return
    for cx_w in (-0.5, 0.5):
        cx = x0_px + (cx_w + extent) * scale
        cy = y0_px + extent * scale
        draw.ellipse([cx - r_px, cy - r_px, cx + r_px, cy + r_px], outline=color, width=width)


def _draw_plate_header(
    draw: ImageDraw.ImageDraw,
    width: int,
    title: str,
    subtitle: str,
    *,
    y_title: int = 26,
) -> None:
    """Draw a centered dark-canvas plate title and subtitle."""
    f_title = _load_font(28, bold=True)
    f_sub = _load_font(17, bold=False)
    draw.text((width // 2, y_title), title, fill=(248, 249, 250), font=f_title, anchor="mt")
    draw.text((width // 2, y_title + 38), subtitle, fill=(148, 163, 184), font=f_sub, anchor="mt")


def render_totality_structures(
    sigs_path: Path,
    out_path: Path,
    *,
    size: int = 2400,
    extent: float = 5.5,
) -> Path:
    """Render all 17,562 lines (cyan) and 32,719 circles (magenta) as an HDR light field."""
    with np.load(sigs_path) as data:
        lsigs = data["lsigs"]
        csigs = data["csigs"]

    buf_l = np.zeros((size, size), dtype=np.float32)
    buf_c = np.zeros((size, size), dtype=np.float32)
    accum_lines(
        buf_l,
        lsigs[:, 0],
        lsigs[:, 1],
        lsigs[:, 2],
        xmin=-extent,
        xmax=extent,
        ymin=-extent,
        ymax=extent,
    )
    accum_circles(
        buf_c,
        csigs[:, 0],
        csigs[:, 1],
        csigs[:, 2],
        xmin=-extent,
        xmax=extent,
        ymin=-extent,
        ymax=extent,
    )

    vl = _norm_log(buf_l, p_hi=99.98, gamma=1.45, gain=0.95)
    vc = _norm_log(buf_c, p_hi=99.98, gamma=1.45, gain=0.95)
    vl_b = _gaussian_blur_2d(vl, 1.0)
    vc_b = _gaussian_blur_2d(vc, 1.0)

    r = np.clip(5.0 + 215.0 * vc + 28.0 * vc_b + 16.0 * vl, 0, 255)
    g = np.clip(7.0 + 188.0 * vl + 24.0 * vl_b + 28.0 * vc, 0, 255)
    b = np.clip(12.0 + 228.0 * np.maximum(vl, vc) + 26.0 * (vl_b + vc_b) * 0.5, 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    _draw_vesica_overlay(
        odraw, 0, 0, size, extent, color=(255, 224, 130, 175), width=2
    )
    # Header scrim
    odraw.rectangle([0, 0, size, 118], fill=(5, 7, 12, 185))
    odraw.rectangle([0, size - 68, size, size], fill=(5, 7, 12, 185))
    img = Image.alpha_composite(img, overlay).convert("RGB")
    draw = ImageDraw.Draw(img)
    _draw_plate_header(
        draw,
        size,
        "GEOMETOR Level 3 · Totality of Structures",
        "17,562 lines (cyan)  +  32,719 circles (magenta)  =  50,281 exact structures",
    )
    f_foot = _load_font(16)
    draw.text(
        (size // 2, size - 34),
        f"Window: x, y ∈ [−{extent:g}, +{extent:g}]  ·  Gold outline: Level-1 Vesica (A, B)",
        fill=(180, 194, 212),
        font=f_foot,
        anchor="mm",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _accumulate_golden_points_rect(
    sections_dir: Path,
    h: int,
    w: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> np.ndarray:
    """Accumulate golden-participating points into an arbitrary rectangular HDR buffer."""
    buf = np.zeros((h, w), dtype=np.float32)
    for npz_path in sorted(sections_dir.glob("orbit_*.npz")):
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            mult = float(int(data["multiplicity"]))
        counts = np.bincount(tri.ravel(), minlength=len(pt_x)).astype(np.float32)
        mask = counts > 0
        if not np.any(mask):
            continue
        w_arr = counts[mask] * (mult / 4.0)
        accum_points(
            buf,
            pt_x[mask],
            pt_y[mask],
            w_arr,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            reflect_d2=True,
        )
    return buf


def _accumulate_structures_rect(
    sigs_path: Path,
    h: int,
    w: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate all 17,562 lines and 32,719 circles into rectangular HDR buffers."""
    with np.load(sigs_path) as data:
        lsigs = data["lsigs"]
        csigs = data["csigs"]

    buf_l = np.zeros((h, w), dtype=np.float32)
    buf_c = np.zeros((h, w), dtype=np.float32)
    accum_lines(
        buf_l,
        lsigs[:, 0],
        lsigs[:, 1],
        lsigs[:, 2],
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
    )
    accum_circles(
        buf_c,
        csigs[:, 0],
        csigs[:, 1],
        csigs[:, 2],
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
    )
    return buf_l, buf_c


def _accumulate_golden_points(
    sections_dir: Path,
    size: int,
    extent: float,
) -> np.ndarray:
    """Accumulate all golden-participating points weighted by section incidence count."""
    return _accumulate_golden_points_rect(
        sections_dir, size, size, -extent, extent, -extent, extent
    )


def render_totality_golden_field(
    sections_dir: Path,
    out_path: Path,
    *,
    size: int = 2400,
    extent: float = 6.5,
) -> Path:
    """Render all 10.69M golden-participating points weighted by section incidence."""
    buf = _accumulate_golden_points(sections_dir, size, extent)
    bloom = _gaussian_blur_2d(buf, 1.35)
    combined = buf + 0.55 * bloom
    rgb = _tonemap_rgb(combined, _GOLD_NEBULA_LUT, p_hi=99.82, gamma=0.82, gain=1.06)

    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    _draw_vesica_overlay(odraw, 0, 0, size, extent, color=(76, 201, 240, 145), width=2)
    odraw.rectangle([0, 0, size, 118], fill=(5, 7, 12, 185))
    odraw.rectangle([0, size - 68, size, size], fill=(5, 7, 12, 185))
    img = Image.alpha_composite(img, overlay).convert("RGB")
    draw = ImageDraw.Draw(img)
    _draw_plate_header(
        draw,
        size,
        "GEOMETOR Level 3 · Totality of Golden Sections",
        "46,534,968 exact SymPy golden sections · 10,694,683 unique golden points",
    )
    f_foot = _load_font(16)
    draw.text(
        (size // 2, size - 34),
        f"Window: x, y ∈ [−{extent:g}, +{extent:g}]  ·  Weighted by incidence  ·  Cyan: Vesica",
        fill=(180, 194, 212),
        font=f_foot,
        anchor="mm",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def render_totality_multiscale(sections_dir: Path, out_path: Path) -> Path:
    """Render a 3-panel nested-scale triptych of the Level 3 golden field."""
    panel = 760
    pad = 24
    head = 110
    foot = 56
    width = 3 * panel + 4 * pad
    height = head + panel + foot

    panels = [
        (2.5, "Vesica Core", "x, y ∈ [−2.5, +2.5]", None),
        (10.0, "Golden Halo (91.8% of pts)", "x, y ∈ [−10, +10]", 2.5),
        (32.0, "Lucas-29 Horizon", "x, y ∈ [−32, +32]", 10.0),
    ]

    canvas = Image.new("RGB", (width, height), (5, 7, 12))
    draw = ImageDraw.Draw(canvas)
    _draw_plate_header(
        draw,
        width,
        "Golden Field · Multi-Scale Triptych",
        "Nested zoom views from the Level-1 Vesica core out to the twin k=14 Lucas-29 horizon",
        y_title=22,
    )

    f_panel = _load_font(18, bold=True)
    f_sub = _load_font(13)

    for idx, (ext, ptitle, psub, inner_ext) in enumerate(panels):
        buf = _accumulate_golden_points(sections_dir, panel, ext)
        bloom = _gaussian_blur_2d(buf, 1.0)
        rgb = _tonemap_rgb(buf + 0.45 * bloom, _GOLD_NEBULA_LUT, p_hi=99.85, gamma=0.80, gain=1.08)
        px = pad + idx * (panel + pad)
        py = head
        pimg = Image.fromarray(rgb, mode="RGB").convert("RGBA")
        ov = Image.new("RGBA", pimg.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        if ext <= 10.0:
            _draw_vesica_overlay(od, 0, 0, panel, ext, color=(255, 77, 255, 130), width=1)
        if inner_ext is not None:
            sc = (panel - 1) / (2.0 * ext)
            cx = panel / 2.0
            r_box = inner_ext * sc
            od.rectangle(
                [cx - r_box, cx - r_box, cx + r_box, cx + r_box],
                outline=(76, 201, 240, 215),
                width=2,
            )
        pimg = Image.alpha_composite(pimg, ov).convert("RGB")
        canvas.paste(pimg, (px, py))
        draw.rectangle([px, py, px + panel - 1, py + panel - 1], outline=(42, 57, 79), width=1)
        draw.text(
            (px + panel // 2, py + panel + 12),
            ptitle,
            fill=(255, 209, 102),
            font=f_panel,
            anchor="mt",
        )
        draw.text(
            (px + panel // 2, py + panel + 34),
            psub,
            fill=(148, 163, 184),
            font=f_sub,
            anchor="mt",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def render_grouped_by_range_size(sections_dir: Path, out_path: Path) -> Path:
    """Render a 2x3 HDR gallery grouping all 5.65M progressive ranges by segment count k."""
    panel = 760
    pad = 24
    head = 112
    cap = 54
    width = 3 * panel + 4 * pad
    height = head + 2 * (panel + cap) + pad

    specs = [
        ("k = 3 – 4", 8.0, "5,295,504 ranges", _GOLD_NEBULA_LUT),
        ("k = 5 – 6", 10.0, "295,038 ranges", _GOLD_NEBULA_LUT),
        ("k = 7 – 8", 12.0, "44,940 ranges", _VIOLET_GOLD_LUT),
        ("k = 9 – 10", 16.0, "11,080 ranges", _VIOLET_GOLD_LUT),
        ("k = 11 – 12", 22.0, "768 ranges", _CYAN_EMBER_LUT),
        ("k = 13 – 14", 35.0, "32 (k=13) + 4 twin Lucas-29 (k=14)", _GOLD_NEBULA_LUT),
    ]
    bufs = [np.zeros((panel, panel), dtype=np.float32) for _ in specs]
    buf_k14 = np.zeros((panel, panel), dtype=np.float32)

    for npz_path in sorted(sections_dir.glob("orbit_*.npz")):
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_s = data["pt_s"]
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            mult = float(int(data["multiplicity"]))
        _, _, longs, _ = extract_progressive_ranges_from_triples(
            tri, pt_s, min_segments=3, top_min_segments=3
        )
        if not longs:
            continue
        grouped_x0: list[list[float]] = [[] for _ in specs]
        grouped_y0: list[list[float]] = [[] for _ in specs]
        grouped_x1: list[list[float]] = [[] for _ in specs]
        grouped_y1: list[list[float]] = [[] for _ in specs]
        k14_x0: list[float] = []
        k14_y0: list[float] = []
        k14_x1: list[float] = []
        k14_y1: list[float] = []

        for item in longs:
            k_seg = int(item["k_segments"])
            pts = item["point_indices"]
            assert isinstance(pts, list)
            bidx = min((k_seg - 3) // 2, 5)
            p0, p1 = pts[0], pts[-1]
            grouped_x0[bidx].append(float(pt_x[p0]))
            grouped_y0[bidx].append(float(pt_y[p0]))
            grouped_x1[bidx].append(float(pt_x[p1]))
            grouped_y1[bidx].append(float(pt_y[p1]))
            if k_seg == 14:
                k14_x0.append(float(pt_x[p0]))
                k14_y0.append(float(pt_y[p0]))
                k14_x1.append(float(pt_x[p1]))
                k14_y1.append(float(pt_y[p1]))

        wt_val = mult / 4.0
        for bidx, (_, ext, _, _) in enumerate(specs):
            if not grouped_x0[bidx]:
                continue
            w_arr = np.full(len(grouped_x0[bidx]), wt_val, dtype=np.float32)
            accum_segments(
                bufs[bidx],
                np.asarray(grouped_x0[bidx]),
                np.asarray(grouped_y0[bidx]),
                np.asarray(grouped_x1[bidx]),
                np.asarray(grouped_y1[bidx]),
                w_arr,
                xmin=-ext,
                xmax=ext,
                ymin=-ext,
                ymax=ext,
                reflect_d2=True,
            )
        if k14_x0:
            w14 = np.full(len(k14_x0), 1.0, dtype=np.float32)
            accum_segments(
                buf_k14,
                np.asarray(k14_x0),
                np.asarray(k14_y0),
                np.asarray(k14_x1),
                np.asarray(k14_y1),
                w14,
                xmin=-35.0,
                xmax=35.0,
                ymin=-35.0,
                ymax=35.0,
                reflect_d2=True,
            )

    canvas = Image.new("RGB", (width, height), (5, 7, 12))
    draw = ImageDraw.Draw(canvas)
    _draw_plate_header(
        draw,
        width,
        "Level 3 · Grouped by Progressive Range Size (k = 3 … 14)",
        "All 5,647,366 monotonic geometric progressions (1 : φ : … : φᵏ⁻¹) · D2-symmetrized",
        y_title=22,
    )

    f_panel = _load_font(18, bold=True)
    f_sub = _load_font(13)

    for idx, (ptitle, ext, psub, lut) in enumerate(specs):
        row, col = divmod(idx, 3)
        px = pad + col * (panel + pad)
        py = head + row * (panel + cap + pad)
        if idx < 4:
            bloom = _gaussian_blur_2d(bufs[idx], 0.9)
            rgb = _tonemap_rgb(bufs[idx] + 0.4 * bloom, lut, p_hi=99.85, gamma=0.82, gain=1.08)
        elif idx == 4:
            # Make rarer k=11-12 crisp and glowing
            glow = _gaussian_blur_2d(bufs[idx], 1.6)
            rgb = _tonemap_rgb(bufs[idx] + 1.8 * glow, lut, p_hi=99.9, gamma=0.68, gain=1.18)
        else:
            # Panel 6: k=13 in glowing cyan + k=14 twin Lucas-29 blazing white-gold
            g13 = _gaussian_blur_2d(bufs[idx], 1.8)
            g14 = _gaussian_blur_2d(buf_k14, 2.6)
            v13 = np.clip((bufs[idx] * 0.7 + g13 * 1.4) / max(float(g13.max()) * 0.55, 1e-6), 0, 1)
            v14 = np.clip((buf_k14 * 0.8 + g14 * 2.2) / max(float(g14.max()) * 0.45, 1e-6), 0, 1)
            v13 = np.power(v13, 0.70)
            v14 = np.power(v14, 0.62)
            r = np.clip(5.0 + 70.0 * v13 + 255.0 * v14, 0, 255)
            g = np.clip(7.0 + 210.0 * v13 + 235.0 * v14, 0, 255)
            b = np.clip(12.0 + 245.0 * v13 + 175.0 * v14, 0, 255)
            rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)

        pimg = Image.fromarray(rgb, mode="RGB").convert("RGBA")
        ov = Image.new("RGBA", pimg.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        _draw_vesica_overlay(od, 0, 0, panel, ext, color=(255, 77, 255, 130), width=1)
        pimg = Image.alpha_composite(pimg, ov).convert("RGB")
        canvas.paste(pimg, (px, py))
        draw.rectangle([px, py, px + panel - 1, py + panel - 1], outline=(42, 57, 79), width=1)
        draw.text(
            (px + panel // 2, py + panel + 10),
            f"{ptitle}   [±{ext:g}]",
            fill=(255, 209, 102),
            font=f_panel,
            anchor="mt",
        )
        draw.text(
            (px + panel // 2, py + panel + 32),
            psub,
            fill=(148, 163, 184),
            font=f_sub,
            anchor="mt",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def render_grouped_by_segment_size(sections_dir: Path, out_path: Path) -> Path:
    """Render a 2x3 HDR gallery grouping golden sections by major algebraic segment length."""
    panel = 760
    pad = 24
    head = 112
    cap = 54
    width = 3 * panel + 4 * pad
    height = head + 2 * (panel + cap) + pad
    extent = 6.0

    families: list[tuple[str, str, list[float], np.ndarray]] = [
        ("a = √3 ≈ 1.7321", "186,184 sections (#1)", [math.sqrt(3.0)], _GOLD_NEBULA_LUT),
        ("a = √3 · φ ≈ 2.8025", "143,532 sections (#2)", [math.sqrt(3.0) * _PHI], _GOLD_NEBULA_LUT),
        ("a = √3 / φ ≈ 1.0705", "142,736 sections (#3)", [math.sqrt(3.0) / _PHI], _CYAN_EMBER_LUT),
        (
            "a ∈ {φ⁻¹, 1, φ}",
            "131,660 sections  (unit-φ trio)",
            [1.0 / _PHI, 1.0, _PHI],
            _VIOLET_GOLD_LUT,
        ),
        (
            "a ∈ {√6, √15}",
            "139,522 sections  (quadratic roots)",
            [math.sqrt(6.0), math.sqrt(15.0)],
            _CYAN_EMBER_LUT,
        ),
    ]
    fam_bufs = [np.zeros((panel, panel), dtype=np.float32) for _ in families]
    spec_r = np.zeros((panel, panel), dtype=np.float32)
    spec_g = np.zeros((panel, panel), dtype=np.float32)
    spec_b = np.zeros((panel, panel), dtype=np.float32)
    tol = 2e-4

    for npz_path in sorted(sections_dir.glob("orbit_*.npz")):
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_s = data["pt_s"]
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            mult = float(int(data["multiplicity"]))
        d1 = pt_s[tri[:, 1]] - pt_s[tri[:, 0]]
        d2 = pt_s[tri[:, 2]] - pt_s[tri[:, 1]]
        maj = np.maximum(d1, d2)
        wt_val = mult / 4.0

        x0 = pt_x[tri[:, 0]]
        y0 = pt_y[tri[:, 0]]
        x1 = pt_x[tri[:, 2]]
        y1 = pt_y[tri[:, 2]]

        # Spectral 3-band accumulation across ALL sections via C99 kernel
        w_all = np.full(len(tri), wt_val, dtype=np.float32)
        m_small = maj < 0.7
        m_mid = (maj >= 0.7) & (maj <= 2.5)
        m_large = maj > 2.5
        if np.any(m_small):
            accum_points(
                spec_b,
                pt_x[tri[m_small, 1]],
                pt_y[tri[m_small, 1]],
                w_all[m_small],
                xmin=-extent,
                xmax=extent,
                ymin=-extent,
                ymax=extent,
                reflect_d2=True,
            )
        if np.any(m_mid):
            accum_points(
                spec_g,
                pt_x[tri[m_mid, 1]],
                pt_y[tri[m_mid, 1]],
                w_all[m_mid],
                xmin=-extent,
                xmax=extent,
                ymin=-extent,
                ymax=extent,
                reflect_d2=True,
            )
        if np.any(m_large):
            accum_points(
                spec_r,
                pt_x[tri[m_large, 1]],
                pt_y[tri[m_large, 1]],
                w_all[m_large],
                xmin=-extent,
                xmax=extent,
                ymin=-extent,
                ymax=extent,
                reflect_d2=True,
            )

        # Iconic algebraic family segments
        for fidx, (_, _, targets, _) in enumerate(families):
            mask = np.zeros(len(maj), dtype=bool)
            for tgt in targets:
                mask |= np.abs(maj - tgt) < tol
            if np.any(mask):
                accum_segments(
                    fam_bufs[fidx],
                    x0[mask],
                    y0[mask],
                    x1[mask],
                    y1[mask],
                    w_all[mask],
                    xmin=-extent,
                    xmax=extent,
                    ymin=-extent,
                    ymax=extent,
                    reflect_d2=True,
                )

    canvas = Image.new("RGB", (width, height), (5, 7, 12))
    draw = ImageDraw.Draw(canvas)
    _draw_plate_header(
        draw,
        width,
        "Level 3 · Grouped by Golden Major Segment Size (a)",
        "Discrete harmonic families of √3 · φⁿ and full 46.5M-section size-spectrum map  [±6]",
        y_title=22,
    )

    f_panel = _load_font(18, bold=True)
    f_sub = _load_font(13)

    for idx in range(6):
        row, col = divmod(idx, 3)
        px = pad + col * (panel + pad)
        py = head + row * (panel + cap + pad)
        if idx < 5:
            ptitle, psub, _, lut = families[idx]
            bloom = _gaussian_blur_2d(fam_bufs[idx], 0.9)
            rgb = _tonemap_rgb(fam_bufs[idx] + 0.55 * bloom, lut, p_hi=99.85, gamma=0.78, gain=1.12)
        else:
            ptitle = "Full Size Spectrum (46.5M)"
            psub = "Cyan: a<0.7 · Gold: 0.7–2.5 · Crimson: a>2.5"
            vr = _norm_log(spec_r, p_hi=99.96, gamma=1.35, gain=0.88)
            vg = _norm_log(spec_g, p_hi=99.96, gamma=1.35, gain=0.88)
            vb = _norm_log(spec_b, p_hi=99.96, gamma=1.35, gain=0.88)
            r = np.clip(5.0 + 235.0 * vr + 195.0 * vg + 22.0 * vb, 0, 255)
            g = np.clip(7.0 + 48.0 * vr + 175.0 * vg + 195.0 * vb, 0, 255)
            b = np.clip(12.0 + 75.0 * vr + 28.0 * vg + 245.0 * vb, 0, 255)
            rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)

        pimg = Image.fromarray(rgb, mode="RGB").convert("RGBA")
        ov = Image.new("RGBA", pimg.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        _draw_vesica_overlay(od, 0, 0, panel, extent, color=(255, 77, 255, 130), width=1)
        pimg = Image.alpha_composite(pimg, ov).convert("RGB")
        canvas.paste(pimg, (px, py))
        draw.rectangle([px, py, px + panel - 1, py + panel - 1], outline=(42, 57, 79), width=1)
        draw.text(
            (px + panel // 2, py + panel + 10),
            ptitle,
            fill=(255, 209, 102),
            font=f_panel,
            anchor="mt",
        )
        draw.text(
            (px + panel // 2, py + panel + 32),
            psub,
            fill=(148, 163, 184),
            font=f_sub,
            anchor="mt",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def render_field_distribution_atlas(
    jsonl_path: Path,
    sigs_path: Path,
    sections_dir: Path,
    ranges_json_path: Path,
    out_path: Path,
) -> Path:
    """Render the 3-panel analytical atlas: polar angular rose, radial density, size spectrum."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_geometor")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recs = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with np.load(sigs_path) as data:
        lsigs = data["lsigs"]

    # 1. Angular histogram (0.5 deg bins in [0, 90], then D2-reflected to [0, 360])
    n_q_bins = 180  # 0.5 deg each
    ang_q = np.zeros(n_q_bins, dtype=np.float64)
    for rec in recs:
        li = int(rec["rep_line_idx"])
        mult = int(rec["multiplicity"])
        nsec = int(rec["n_sections"])
        a_val, b_val, _ = lsigs[li]
        deg = math.degrees(math.atan2(abs(float(a_val)), abs(float(b_val))))
        idx = min(int(deg * 2.0), n_q_bins - 1)
        ang_q[idx] += mult * nsec

    # Mirror to 360 deg (720 bins of 0.5 deg)
    ang_full = np.concatenate([ang_q, ang_q[::-1], ang_q, ang_q[::-1]])
    theta = np.deg2rad(np.arange(len(ang_full)) * 0.5 + 0.25)

    # 2. Radial profile & log_phi(a) size spectrum across all 4,449 NPZ files
    log_r_bins = np.linspace(-1.0, 6.5, 96)  # 10^-1 to 10^6.5
    r_hist = np.zeros(len(log_r_bins) - 1, dtype=np.float64)
    log_a_bins = np.linspace(-8.0, 8.0, 193)  # log_phi(a)
    a_hist = np.zeros(len(log_a_bins) - 1, dtype=np.float64)

    for rec in recs:
        oid = int(rec["orbit_id"])
        mult = int(rec["multiplicity"])
        npz_path = sections_dir / f"orbit_{oid:04d}.npz"
        if not npz_path.exists():
            continue
        with np.load(npz_path) as dat:
            tri = dat["triples"]
            if len(tri) == 0:
                continue
            pt_x = dat["pt_x"]
            pt_y = dat["pt_y"]
            pt_s = dat["pt_s"]
        rad = np.hypot(pt_x, pt_y)
        valid_r = rad > 1e-6
        if np.any(valid_r):
            h_r, _ = np.histogram(np.log10(rad[valid_r]), bins=log_r_bins)
            r_hist += mult * h_r
        d1 = pt_s[tri[:, 1]] - pt_s[tri[:, 0]]
        d2 = pt_s[tri[:, 2]] - pt_s[tri[:, 1]]
        maj = np.maximum(d1, d2)
        valid_a = maj > 1e-12
        if np.any(valid_a):
            h_a, _ = np.histogram(np.log(maj[valid_a]) / _LOG_PHI, bins=log_a_bins)
            a_hist += mult * h_a

    # Long progressive ranges (k >= 10) radial midpoints
    pr_data = json.loads(ranges_json_path.read_text(encoding="utf-8"))
    long_r_vals: list[float] = []
    for item in pr_data.get("top_ranges", []):
        xs0, ys0 = item["xy_start"]
        xs1, ys1 = item["xy_end"]
        mx, my = 0.5 * (xs0 + xs1), 0.5 * (ys0 + ys1)
        rm = math.hypot(mx, my)
        if rm > 1e-6:
            long_r_vals.append(math.log10(rm))

    # Build figure
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b0e14",
            "axes.facecolor": "#0b0e14",
            "text.color": "#f1f5f9",
            "axes.labelcolor": "#cbd5e1",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "axes.edgecolor": "#334155",
            "font.family": "monospace",
        }
    )
    fig = plt.figure(figsize=(24, 9.2), dpi=100, facecolor="#0b0e14")
    fig.suptitle(
        "GEOMETOR Level 3 · Field Distribution Atlas (46,534,968 Exact Golden Sections)",
        fontsize=20,
        fontweight="bold",
        color="#f8f9fa",
        y=0.965,
    )

    # Panel A: Polar Angular Rose
    ax_p = fig.add_subplot(1, 3, 1, projection="polar")
    ax_p.set_facecolor("#0b0e14")
    ax_p.bar(
        theta, ang_full / 1e6, width=np.deg2rad(0.55), color="#ffd166", alpha=0.88, linewidth=0
    )
    # Highlight twisted golden star rays: 7.761, 22.239, 37.761, 52.239, 67.761, 82.239
    base_star = [7.761244, 22.238756, 37.761244, 52.238756, 67.761244, 82.238756]
    star_angles = sorted({a for q in (0, 180) for s in base_star for a in (q + s, q + 180 - s)})
    rmax_p = float(np.max(ang_full / 1e6)) * 1.12
    for sa in star_angles:
        ax_p.plot(
            [math.radians(sa), math.radians(sa)],
            [0.0, rmax_p],
            color="#4cc9f0",
            lw=0.75,
            alpha=0.45,
            ls="--",
        )
    ax_p.set_ylim(0, rmax_p)
    ax_p.set_rticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax_p.set_yticklabels(["0.5M", "1.0M", "1.5M", "2.0M", "2.5M"], fontsize=8, color="#94a3b8")
    ax_p.grid(color="#1e293b", lw=0.7)
    ax_p.set_title(
        "A · Polar Angular Rose (0.5° bins)\n"
        "Gold: hex axes (20.5%) · Cyan: ±7.761° star (16.0%)",
        fontsize=12,
        color="#ffd166",
        pad=18,
    )
    ax_p.text(
        math.radians(318.0),
        rmax_p * 0.72,
        "θ* = arctan(1/(√3·φ³))\n≈ 7.761°",
        color="#4cc9f0",
        fontsize=8.5,
        ha="center",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#0b0e14",
            "edgecolor": "#4cc9f0",
            "alpha": 0.90,
        },
    )

    # Panel B: Radial Density Profile
    ax_r = fig.add_subplot(1, 3, 2)
    r_centers = 0.5 * (log_r_bins[:-1] + log_r_bins[1:])
    ax_r.fill_between(r_centers, r_hist / 1e3, color="#ff4dff", alpha=0.22)
    ax_r.plot(
        r_centers,
        r_hist / 1e3,
        color="#ff4dff",
        lw=2.0,
        label="Golden-participating pts (10.69M)",
    )
    ax_r.axvline(0.0, color="#4cc9f0", ls="--", lw=1.3, label="r = 1 (Vesica unit circle)")
    ax_r.axvline(
        math.log10(29.2254),
        color="#ffd166",
        ls="--",
        lw=1.5,
        label="r = 29.23 (Lucas-29 tip)",
    )
    if long_r_vals:
        h_long, _ = np.histogram(long_r_vals, bins=log_r_bins)
        scaled = h_long / max(float(h_long.max()), 1.0) * (float(r_hist.max()) / 1e3 * 0.48)
        ax_r.step(
            r_centers,
            scaled,
            where="mid",
            color="#ffd166",
            lw=1.4,
            alpha=0.85,
            label="Top ranges k≥10 (rescaled)",
        )
    ax_r.set_xlim(-1.0, 6.45)
    ax_r.set_xticks([-1, 0, 1, 2, 3, 4, 5, 6])
    ax_r.set_xticklabels(["0.1", "1", "10", "10²", "10³", "10⁴", "10⁵", "10⁶"])
    ax_r.set_xlabel("Radius r = √(x² + y²)  (log scale)", fontsize=11)
    ax_r.set_ylabel("Golden incidences (×1,000 per bin)", fontsize=11)
    ax_r.grid(color="#1e293b", lw=0.7)
    ax_r.legend(fontsize=8.5, facecolor="#0b0e14", edgecolor="#334155", loc="upper right")
    ax_r.set_title(
        "B · Radial Density Profile P(r)\n"
        "Peak halo r ∈ [2, 3] (20.5%) · max reach r = 2.25×10⁶",
        fontsize=12,
        color="#ff4dff",
        pad=14,
    )

    # Panel C: Major Segment Size Spectrum log_phi(a)
    ax_s = fig.add_subplot(1, 3, 3)
    a_centers = 0.5 * (log_a_bins[:-1] + log_a_bins[1:])
    ax_s.fill_between(a_centers, a_hist / 1e6, color="#ffd166", alpha=0.25)
    ax_s.plot(a_centers, a_hist / 1e6, color="#ffd166", lw=1.8)
    spikes = [
        (math.log(math.sqrt(3.0) / _PHI) / _LOG_PHI, "√3/φ", "#4cc9f0", 0.96),
        (math.log(math.sqrt(3.0)) / _LOG_PHI, "√3", "#ffd166", 0.96),
        (math.log(math.sqrt(6.0)) / _LOG_PHI, "√6", "#94a3b8", 0.85),
        (math.log(math.sqrt(3.0) * _PHI) / _LOG_PHI, "√3·φ", "#f77f00", 0.96),
        (math.log(2.0 * math.sqrt(3.0)) / _LOG_PHI, "2√3", "#94a3b8", 0.83),
        (math.log(math.sqrt(15.0)) / _LOG_PHI, "√15", "#ff4dff", 0.96),
    ]
    ymax_s = float(np.max(a_hist / 1e6)) * 1.24
    for x_pos, lbl, col, y_frac in spikes:
        ax_s.axvline(x_pos, color=col, ls=":", lw=1.1, alpha=0.7)
        ax_s.text(
            x_pos,
            ymax_s * y_frac,
            lbl,
            color=col,
            fontsize=8.5,
            ha="center",
            va="top",
            rotation=90,
        )
    ax_s.set_xlim(-8.0, 8.0)
    ax_s.set_ylim(0, ymax_s)
    ax_s.set_xticks(range(-8, 9, 2))
    ax_s.set_xlabel("Golden scale exponent  log_φ(a)", fontsize=11)
    ax_s.set_ylabel("Exact golden sections (millions per bin)", fontsize=11)
    ax_s.grid(color="#1e293b", lw=0.7)
    ax_s.set_title(
        "C · Major Segment Size Spectrum P(log_φ a)\n"
        "Dominated by the harmonic √3 · φⁿ ladder",
        fontsize=12,
        color="#4cc9f0",
        pad=14,
    )

    fig.subplots_adjust(left=0.04, right=0.97, bottom=0.11, top=0.82, wspace=0.30)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, facecolor="#0b0e14")
    plt.close(fig)
    return out_path


def render_twisted_star_hdr(
    jsonl_path: Path,
    sigs_path: Path,
    sections_dir: Path,
    out_path: Path,
    *,
    size: int = 2400,
    extent: float = 6.5,
) -> Path:
    """Render the 38-orbit (150-line) 12-fold twisted golden star as an HDR light-plate.

    Accumulates only the golden-participating points from the exact 38 D2 orbits whose
    representative lines lie on the ``theta* = arctan(1/(sqrt(3)*phi^3)) ~= 7.761 deg``
    12-fold chiral star (7,405,244 exact golden sections, 15.91% of Level 3), layered over
    a subtle cyan/gold trace of the 150 carrier lines and the Level-1 Vesica outline.

    Args:
        jsonl_path: Path to ``orbit_results.jsonl``.
        sigs_path: Path to ``l3_structures_sigs.npz``.
        sections_dir: Directory containing Tier B ``orbit_*.npz`` files.
        out_path: Destination PNG file path.
        size: Square image width/height in pixels (default ``2400``).
        extent: Half-width of the square world viewport (default ``6.5``).

    Returns:
        Path to the written PNG file.
    """
    theta_star = math.degrees(math.atan(1.0 / (math.sqrt(3.0) * _PHI**3)))
    targets = (
        theta_star,
        30.0 - theta_star,
        30.0 + theta_star,
        60.0 - theta_star,
        60.0 + theta_star,
        90.0 - theta_star,
    )
    chiral_a_targets = (
        theta_star,
        30.0 + theta_star,
        60.0 + theta_star,
        90.0 + theta_star,
        120.0 + theta_star,
        150.0 + theta_star,
    )

    with np.load(sigs_path) as data:
        lsigs = data["lsigs"]

    chiral_a_lines: list[tuple[float, float, float]] = []
    chiral_b_lines: list[tuple[float, float, float]] = []
    for a_val, b_val, c_val in lsigs:
        a = float(a_val)
        b = float(b_val)
        c = float(c_val)
        deg_fold = math.degrees(math.atan2(abs(a), abs(b)))
        if not any(abs(deg_fold - tgt) < 0.01 for tgt in targets):
            continue
        ang = math.degrees(math.atan2(a, -b)) % 180.0
        if any(abs(ang - tgt) < 0.05 for tgt in chiral_a_targets):
            chiral_a_lines.append((a, b, c))
        else:
            chiral_b_lines.append((a, b, c))

    # Select exact 38 D2 orbits matching the twisted star
    recs = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    star_orbits: list[tuple[int, float]] = []
    for rec in recs:
        li = int(rec["rep_line_idx"])
        a_val, b_val, _ = lsigs[li]
        deg_fold = math.degrees(math.atan2(abs(float(a_val)), abs(float(b_val))))
        if any(abs(deg_fold - tgt) < 0.01 for tgt in targets):
            star_orbits.append((int(rec["orbit_id"]), float(int(rec["multiplicity"]))))

    buf_pts = np.zeros((size, size), dtype=np.float32)
    for oid, mult in star_orbits:
        npz_path = sections_dir / f"orbit_{oid:04d}.npz"
        if not npz_path.exists():
            continue
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
        counts = np.bincount(tri.ravel(), minlength=len(pt_x)).astype(np.float32)
        mask = counts > 0
        if not np.any(mask):
            continue
        w_arr = counts[mask] * (mult / 4.0)
        accum_points(
            buf_pts,
            pt_x[mask],
            pt_y[mask],
            w_arr,
            xmin=-extent,
            xmax=extent,
            ymin=-extent,
            ymax=extent,
            reflect_d2=True,
        )

    buf_la = np.zeros((size, size), dtype=np.float32)
    buf_lb = np.zeros((size, size), dtype=np.float32)
    if chiral_a_lines:
        arr_a = np.asarray(chiral_a_lines, dtype=np.float64)
        accum_lines(
            buf_la,
            arr_a[:, 0],
            arr_a[:, 1],
            arr_a[:, 2],
            xmin=-extent,
            xmax=extent,
            ymin=-extent,
            ymax=extent,
        )
    if chiral_b_lines:
        arr_b = np.asarray(chiral_b_lines, dtype=np.float64)
        accum_lines(
            buf_lb,
            arr_b[:, 0],
            arr_b[:, 1],
            arr_b[:, 2],
            xmin=-extent,
            xmax=extent,
            ymin=-extent,
            ymax=extent,
        )

    bloom_p = _gaussian_blur_2d(buf_pts, 1.3)
    gold_rgb = _tonemap_rgb(
        buf_pts + 0.55 * bloom_p,
        _GOLD_NEBULA_LUT,
        p_hi=99.85,
        gamma=0.80,
        gain=1.08,
    ).astype(np.float32)
    vla = np.clip(buf_la + 0.45 * _gaussian_blur_2d(buf_la, 0.9), 0.0, 2.0) / 2.0
    vlb = np.clip(buf_lb + 0.45 * _gaussian_blur_2d(buf_lb, 0.9), 0.0, 2.0) / 2.0

    # Layer subtle 22% chiral carrier line trace underneath molten-gold star points
    r_ch = np.clip(gold_rgb[:, :, 0] + 0.22 * (255.0 * vla + 76.0 * vlb), 0, 255)
    g_ch = np.clip(gold_rgb[:, :, 1] + 0.22 * (209.0 * vla + 201.0 * vlb), 0, 255)
    b_ch = np.clip(gold_rgb[:, :, 2] + 0.22 * (102.0 * vla + 240.0 * vlb), 0, 255)
    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    _draw_vesica_overlay(odraw, 0, 0, size, extent, color=(255, 77, 255, 195), width=2)
    odraw.rectangle([0, 0, size, 122], fill=(5, 7, 12, 195))
    odraw.rectangle([0, size - 70, size, size], fill=(5, 7, 12, 195))
    img = Image.alpha_composite(img, overlay).convert("RGB")
    draw = ImageDraw.Draw(img)
    _draw_plate_header(
        draw,
        size,
        "Level 3 · 12-Fold Twisted Golden Star (HDR Field)",
        f"{len(star_orbits)} D2 orbits ({len(chiral_a_lines) + len(chiral_b_lines)} lines, "
        "0.85%) · 7,405,244 exact golden sections (15.91%)",
    )
    f_foot = _load_font(16)
    draw.text(
        (size // 2, size - 35),
        f"Window: x, y ∈ [−{extent:g}, +{extent:g}]  ·  θ* = arctan(1/(√3·φ³)) ≈ 7.761°  "
        "·  Magenta: Level-1 Vesica",
        fill=(180, 194, 212),
        font=f_foot,
        anchor="mm",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


_LOG_PHI = math.log(_PHI)
_SCALE_RATS = (
    1.0,
    0.5,
    2.0,
    3.0,
    1.0 / 3.0,
    1.5,
    2.0 / 3.0,
    4.0,
    0.25,
    5.0,
    0.2,
    2.5,
    5.0 / 3.0,
    4.0 / 3.0,
    0.75,
    6.0,
    1.0 / 6.0,
)

# Canonical algebraic radical scale families mod (Q * phi^Z)
SCALE_FAMILY_SPECS: tuple[dict[str, object], ...] = (
    {
        "key": "Q",
        "label": "Rational  ℚ · φⁿ",
        "short": "ℚ · φⁿ",
        "formula": "α ∈ {1, ½, 2, 3, …} mod φ",
        "rgb": (255, 209, 102),
        "hex": "#ffd166",
        "bases": (1.0,),
    },
    {
        "key": "sqrt3",
        "label": "Hexagonal  √3 · ℚ · φⁿ",
        "short": "√3 · ℚ · φⁿ",
        "formula": "α ∈ √3 · {1, ½, 2, ⅓, …} mod φ",
        "rgb": (46, 213, 155),
        "hex": "#2ed59b",
        "bases": (math.sqrt(3.0),),
    },
    {
        "key": "sqrt2",
        "label": "Diagonal  √2 · ℚ · φⁿ",
        "short": "√2 · ℚ · φⁿ",
        "formula": "α ∈ √2 · {1, ½, 2, ⅓, …} mod φ",
        "rgb": (76, 201, 240),
        "hex": "#4cc9f0",
        "bases": (math.sqrt(2.0),),
    },
    {
        "key": "sqrt6",
        "label": "Hex-Diagonal  √6 · ℚ · φⁿ",
        "short": "√6 · ℚ · φⁿ",
        "formula": "α ∈ {√6, √(3/2), √(2/3), …} mod φ",
        "rgb": (192, 132, 252),
        "hex": "#c084fc",
        "bases": (math.sqrt(6.0),),
    },
    {
        "key": "sqrt5_15",
        "label": "Pentagonal  √5, √15 · ℚ · φⁿ",
        "short": "√5, √15 · φⁿ",
        "formula": "α ∈ {√5, √15, √15/2, …} mod φ",
        "rgb": (251, 146, 60),
        "hex": "#fb923c",
        "bases": (math.sqrt(5.0), math.sqrt(15.0)),
    },
    {
        "key": "golden_hex",
        "label": "Golden-Hex  √(7−3φ) · φⁿ",
        "short": "√(7−3φ) · φⁿ",
        "formula": "α = √(1 + 3φ⁻²) ≈ 1.4649 mod φ",
        "rgb": (255, 77, 255),
        "hex": "#ff4dff",
        "bases": (math.sqrt(7.0 - 3.0 * _PHI),),
    },
)


def _build_scale_target_table() -> tuple[np.ndarray, np.ndarray]:
    """Build sorted canonical log-mod-phi targets mapped to family index."""
    log_targets: list[float] = []
    fam_ids: list[int] = []
    for fidx, spec in enumerate(SCALE_FAMILY_SPECS):
        bases = spec["bases"]
        assert isinstance(bases, tuple)
        rats = _SCALE_RATS if fidx < 5 else (1.0, 0.5, 2.0, 3.0, 1.0 / 3.0, 1.5, 2.0 / 3.0, 4.0)
        seen: set[float] = set()
        for b in bases:
            for r in rats:
                lv = math.log(float(b) * r) % _LOG_PHI
                rlv = round(lv, 7)
                if rlv not in seen:
                    seen.add(rlv)
                    log_targets.append(lv)
                    fam_ids.append(fidx)
    return np.asarray(log_targets, dtype=np.float64), np.asarray(fam_ids, dtype=np.int32)


_SCALE_LOG_TARGETS, _SCALE_FAM_IDS = _build_scale_target_table()


def classify_scale_family(g0: float, *, tol: float = 2e-4) -> int:
    """Classify a positive segment length ``g0`` into one of 6 radical scale families.

    Returns an index ``0..5`` matching :data:`SCALE_FAMILY_SPECS`, or ``-1`` if the scale
    lies outside the six named radical cosets modulo powers of ``phi``.
    """
    if g0 <= 0.0 or not math.isfinite(g0):
        return -1
    lv = math.log(g0) % _LOG_PHI
    diffs = np.abs((lv - _SCALE_LOG_TARGETS + 0.5 * _LOG_PHI) % _LOG_PHI - 0.5 * _LOG_PHI)
    best = int(np.argmin(diffs))
    if float(diffs[best]) <= tol:
        return int(_SCALE_FAM_IDS[best])
    return -1


def _colorize_family_layer(buf: np.ndarray, rgb: tuple[int, int, int]) -> np.ndarray:
    """Tone-map a single HDR accumulation buffer into an additive RGB tint."""
    v = _normalize_family_field(buf)
    if v is None:
        return np.zeros((*buf.shape, 3), dtype=np.float32)
    hot = np.power(np.clip((v - 0.72) / 0.28, 0.0, 1.0), 1.6)
    out = np.empty((*buf.shape, 3), dtype=np.float32)
    out[:, :, 0] = v * rgb[0] + hot * (255.0 - rgb[0]) * 0.65
    out[:, :, 1] = v * rgb[1] + hot * (255.0 - rgb[1]) * 0.65
    out[:, :, 2] = v * rgb[2] + hot * (255.0 - rgb[2]) * 0.65
    return out


def _normalize_family_field(buf: np.ndarray) -> np.ndarray | None:
    """Bloom and log-normalize a single HDR accumulation buffer into ``[0, 1]``."""
    bloom = _gaussian_blur_2d(buf, 1.0)
    field = buf + 0.55 * bloom
    nz = field[field > 0.0]
    if nz.size == 0:
        return None
    hi = float(np.percentile(nz, 99.85))
    hi = max(hi, float(field.max()) * 0.25, 1e-6)
    v = np.log1p(field * (8.0 / hi)) / math.log1p(8.0)
    return np.power(np.clip(v, 0.0, 1.0), 0.80).astype(np.float32)


def _compose_chromatic_dominant(
    layers_rgb: list[np.ndarray],
    norms: list[np.ndarray],
    *,
    hue_gamma: float = 2.4,
    family_boost: tuple[float, ...] = (1.0, 1.08, 1.08, 1.0, 1.0, 1.45),
) -> np.ndarray:
    """Blend multiple scale-family HDR layers via dominant-hue max-luminance."""
    h, w = norms[0].shape
    num = np.zeros((h, w, 3), dtype=np.float32)
    den = np.full((h, w), 1e-6, dtype=np.float32)
    max_lum = np.zeros((h, w), dtype=np.float32)
    for i, spec in enumerate(SCALE_FAMILY_SPECS):
        rgb = spec["rgb"]
        assert isinstance(rgb, tuple)
        ni = np.clip(norms[i] * family_boost[i], 0.0, 1.0)
        wi = np.power(ni, hue_gamma)
        num[:, :, 0] += wi * float(rgb[0])
        num[:, :, 1] += wi * float(rgb[1])
        num[:, :, 2] += wi * float(rgb[2])
        den += wi
        max_lum = np.maximum(max_lum, ni)
    # Use crisp hue weighted by max luminance (never blows out to white!)
    hue = num / den[:, :, None]
    out = np.empty((h, w, 3), dtype=np.float32)
    out[:, :, 0] = 5.0 + hue[:, :, 0] * max_lum
    out[:, :, 1] = 7.0 + hue[:, :, 1] * max_lum
    out[:, :, 2] = 12.0 + hue[:, :, 2] * max_lum
    # Tiny specular gleam only on the brightest intersections
    hot = np.power(np.clip((max_lum - 0.88) / 0.12, 0.0, 1.0), 1.8)
    out += hot[:, :, None] * 60.0
    del layers_rgb
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def render_ranges_by_scale_family(
    sections_dir: Path | str,
    out_path: Path | str,
    *,
    extent: float = 12.0,
) -> Path:
    """Render a 3x2 HDR atlas coloring all Level 3 progressive ranges by radical scale family."""
    sections_dir = Path(sections_dir)
    out_path = Path(out_path)
    panel = 760
    pad = 24
    head = 112
    cap = 54
    width = 3 * panel + 4 * pad
    height = head + 2 * (panel + cap) + pad

    n_fams = len(SCALE_FAMILY_SPECS)
    bufs = [np.zeros((panel, panel), dtype=np.float32) for _ in range(n_fams)]
    counts_exp = [0] * n_fams
    total_exp = 0
    unclassified_exp = 0

    for npz_path in sorted(sections_dir.glob("orbit_*.npz")):
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_s = data["pt_s"]
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            mult = int(data["multiplicity"])
        _, _, longs, _ = extract_progressive_ranges_from_triples(
            tri, pt_s, min_segments=3, top_min_segments=3
        )
        if not longs:
            continue

        gx0: list[list[float]] = [[] for _ in range(n_fams)]
        gy0: list[list[float]] = [[] for _ in range(n_fams)]
        gx1: list[list[float]] = [[] for _ in range(n_fams)]
        gy1: list[list[float]] = [[] for _ in range(n_fams)]
        for item in longs:
            pts = item["point_indices"]
            assert isinstance(pts, list)
            total_exp += mult
            sc = [float(pt_s[i]) for i in pts]
            g0 = min(abs(sc[j + 1] - sc[j]) for j in range(len(sc) - 1))
            fidx = classify_scale_family(g0)
            if fidx < 0:
                unclassified_exp += mult
                continue
            counts_exp[fidx] += mult
            p0, p1 = pts[0], pts[-1]
            gx0[fidx].append(float(pt_x[p0]))
            gy0[fidx].append(float(pt_y[p0]))
            gx1[fidx].append(float(pt_x[p1]))
            gy1[fidx].append(float(pt_y[p1]))

        wt_val = float(mult) / 4.0
        for fidx in range(n_fams):
            if not gx0[fidx]:
                continue
            w_arr = np.full(len(gx0[fidx]), wt_val, dtype=np.float32)
            accum_segments(
                bufs[fidx],
                np.asarray(gx0[fidx]),
                np.asarray(gy0[fidx]),
                np.asarray(gx1[fidx]),
                np.asarray(gy1[fidx]),
                w_arr,
                xmin=-extent,
                xmax=extent,
                ymin=-extent,
                ymax=extent,
                reflect_d2=True,
            )

    canvas = Image.new("RGB", (width, height), (5, 7, 12))
    draw = ImageDraw.Draw(canvas)
    _draw_plate_header(
        draw,
        width,
        "Level 3 · Progressive Ranges by Algebraic Scale Family",
        f"Exact cosets mod ℚ·φⁿ across {total_exp:,} monotonic ranges (k ≥ 3)  ·  "
        f"Window: x, y ∈ [−{extent:g}, +{extent:g}]",
        y_title=22,
    )

    f_panel = _load_font(18, bold=True)
    f_sub = _load_font(13)

    norms: list[np.ndarray] = []
    layers_rgb: list[np.ndarray] = []
    for i in range(n_fams):
        ni = _normalize_family_field(bufs[i])
        if ni is None:
            ni = np.zeros((panel, panel), dtype=np.float32)
        norms.append(ni)
        rgb_t = SCALE_FAMILY_SPECS[i]["rgb"]
        assert isinstance(rgb_t, tuple)
        hot = np.power(np.clip((ni - 0.72) / 0.28, 0.0, 1.0), 1.6)
        lyr = np.empty((panel, panel, 3), dtype=np.float32)
        lyr[:, :, 0] = ni * rgb_t[0] + hot * (255.0 - rgb_t[0]) * 0.65
        lyr[:, :, 1] = ni * rgb_t[1] + hot * (255.0 - rgb_t[1]) * 0.65
        lyr[:, :, 2] = ni * rgb_t[2] + hot * (255.0 - rgb_t[2]) * 0.65
        layers_rgb.append(lyr)

    # Panels 0..4: top 5 radical cosets; Panel 5: Chromatic Composite (all 6 incl. Magenta!)
    for idx in range(6):
        row, col = divmod(idx, 3)
        px = pad + col * (panel + pad)
        py = head + row * (panel + cap + pad)
        if idx < 5:
            spec = SCALE_FAMILY_SPECS[idx]
            accent = spec["rgb"]
            assert isinstance(accent, tuple)
            rgb = np.clip(np.array([5.0, 7.0, 12.0]) + layers_rgb[idx], 0, 255).astype(np.uint8)
            pct = (100.0 * counts_exp[idx] / total_exp) if total_exp else 0.0
            ptitle = str(spec["label"])
            psub = f"{counts_exp[idx]:,} ranges ({pct:.2f}%)  ·  {spec['formula']}"
        else:
            accent = (255, 77, 255)
            comp = _compose_chromatic_dominant(layers_rgb, norms)
            rgb = np.clip(comp, 0, 255).astype(np.uint8)
            sum_six = sum(counts_exp)
            pct_six = (100.0 * sum_six / total_exp) if total_exp else 0.0
            ptitle = "Chromatic Composite  (+ Magenta √(7−3φ))"
            psub = (
                f"{sum_six:,} / {total_exp:,} classified ({pct_six:.1f}%)  ·  "
                f"Magenta: {counts_exp[5]:,} ranges"
            )

        pimg = Image.fromarray(rgb, mode="RGB").convert("RGBA")
        ov = Image.new("RGBA", pimg.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        _draw_vesica_overlay(od, 0, 0, panel, extent, color=(255, 255, 255, 85), width=1)
        pimg = Image.alpha_composite(pimg, ov).convert("RGB")
        canvas.paste(pimg, (px, py))
        draw.rectangle([px, py, px + panel - 1, py + panel - 1], outline=(42, 57, 79), width=1)
        draw.text(
            (px + panel // 2, py + panel + 10),
            ptitle,
            fill=accent,
            font=f_panel,
            anchor="mt",
        )
        draw.text(
            (px + panel // 2, py + panel + 32),
            psub,
            fill=(148, 163, 184),
            font=f_sub,
            anchor="mt",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Scale-family census (total k>=3 expanded: {total_exp:,}):")
    for fidx, spec in enumerate(SCALE_FAMILY_SPECS):
        pct = (100.0 * counts_exp[fidx] / total_exp) if total_exp else 0.0
        print(f"  [{fidx}] {str(spec['short']):16s} {counts_exp[fidx]:10,}  ({pct:5.2f}%)")
    other_pct = (100.0 * unclassified_exp / total_exp) if total_exp else 0.0
    print(f"  [-] {'other cosets':16s} {unclassified_exp:10,}  ({other_pct:5.2f}%)")
    return out_path


_SQRT3 = math.sqrt(3.0)
_SQRT5 = math.sqrt(5.0)

SPREAD_FAMILY_SPECS: tuple[dict[str, object], ...] = (
    {
        "key": "hex",
        "label": "Hexagonal Lattice  {0°, 30°, 60°, 90°}",
        "short": "Hexagonal {0°,30°,60°,90°}",
        "formula": "s ∈ {0, ¼, ¾, 1}",
        "rgb": (255, 209, 102),
        "hex": "#ffd166",
        "spreads": (0.0, 0.25, 0.75, 1.0),
    },
    {
        "key": "twisted_star",
        "label": "Twisted Golden Star  ±7.761°",
        "short": "Twisted Star ±7.761°",
        "formula": "s ∈ {⅜, ⅝, (7±3√5)/16, (9±3√5)/16}",
        "rgb": (0, 245, 212),
        "hex": "#00f5d4",
        "spreads": (
            0.375,
            0.625,
            (7.0 - 3.0 * _SQRT5) / 16.0,
            (7.0 + 3.0 * _SQRT5) / 16.0,
            (9.0 - 3.0 * _SQRT5) / 16.0,
            (9.0 + 3.0 * _SQRT5) / 16.0,
        ),
    },
    {
        "key": "split_dodec",
        "label": "Split-Dodecagon Star  ±14.478°",
        "short": "Split-Dodecagon ±14.478°",
        "formula": "s ∈ {1/16, 15/16, (9±3√5)/32, (23±3√5)/32}",
        "rgb": (255, 77, 255),
        "hex": "#ff4dff",
        "spreads": (
            1.0 / 16.0,
            15.0 / 16.0,
            (9.0 - 3.0 * _SQRT5) / 32.0,
            (9.0 + 3.0 * _SQRT5) / 32.0,
            (23.0 - 3.0 * _SQRT5) / 32.0,
            (23.0 + 3.0 * _SQRT5) / 32.0,
        ),
    },
    {
        "key": "dodec",
        "label": "Dodecagonal Star  {15°, 45°, 75°}",
        "short": "Dodecagonal {15°,45°,75°}",
        "formula": "s ∈ {(2−√3)/4, ½, (2+√3)/4}",
        "rgb": (46, 213, 155),
        "hex": "#2ed59b",
        "spreads": ((2.0 - _SQRT3) / 4.0, 0.5, (2.0 + _SQRT3) / 4.0),
    },
    {
        "key": "spread28",
        "label": "Rational 28-Spread Star  ±10.893°",
        "short": "28-Spread Star ±10.893°",
        "formula": "s ∈ {1/28, 3/28, 3/7, 4/7, 25/28, 27/28}",
        "rgb": (192, 132, 252),
        "hex": "#c084fc",
        "spreads": (1.0 / 28.0, 3.0 / 28.0, 3.0 / 7.0, 4.0 / 7.0, 25.0 / 28.0, 27.0 / 28.0),
    },
)


def _clip_line_to_box(
    a: float, b: float, c: float, extent: float
) -> tuple[float, float, float, float] | None:
    """Clip infinite line ``a*x + b*y + c = 0`` to ``[-extent, extent]^2``."""
    pts: list[tuple[float, float]] = []
    eps = 1e-9
    if abs(b) > 1e-12:
        for xv in (-extent, extent):
            yv = -(a * xv + c) / b
            if -extent - eps <= yv <= extent + eps:
                pts.append((xv, max(-extent, min(extent, yv))))
    if abs(a) > 1e-12:
        for yv in (-extent, extent):
            xv = -(b * yv + c) / a
            if -extent - eps <= xv <= extent + eps:
                pts.append((max(-extent, min(extent, xv)), yv))
    if len(pts) < 2:
        return None
    best_d2 = -1.0
    best = (pts[0][0], pts[0][1], pts[1][0], pts[1][1])
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dx = pts[j][0] - pts[i][0]
            dy = pts[j][1] - pts[i][1]
            d2 = dx * dx + dy * dy
            if d2 > best_d2:
                best_d2 = d2
                best = (pts[i][0], pts[i][1], pts[j][0], pts[j][1])
    return best if best_d2 > 1e-12 else None


def _compose_dominant_specs(
    norms: list[np.ndarray],
    rgb_list: list[tuple[int, int, int]],
    *,
    hue_gamma: float = 2.4,
    boosts: tuple[float, ...] | None = None,
) -> np.ndarray:
    """Blend normalized ``[0, 1]`` HDR layers using dominant-hue max-luminance."""
    h, w = norms[0].shape
    num = np.zeros((h, w, 3), dtype=np.float32)
    den = np.full((h, w), 1e-6, dtype=np.float32)
    max_lum = np.zeros((h, w), dtype=np.float32)
    for i, rgb in enumerate(rgb_list):
        boost = boosts[i] if boosts is not None else 1.0
        ni = np.clip(norms[i] * boost, 0.0, 1.0)
        wi = np.power(ni, hue_gamma)
        num[:, :, 0] += wi * float(rgb[0])
        num[:, :, 1] += wi * float(rgb[1])
        num[:, :, 2] += wi * float(rgb[2])
        den += wi
        max_lum = np.maximum(max_lum, ni)
    hue = num / den[:, :, None]
    out = np.empty((h, w, 3), dtype=np.float32)
    out[:, :, 0] = 5.0 + hue[:, :, 0] * max_lum
    out[:, :, 1] = 7.0 + hue[:, :, 1] * max_lum
    out[:, :, 2] = 12.0 + hue[:, :, 2] * max_lum
    hot = np.power(np.clip((max_lum - 0.88) / 0.12, 0.0, 1.0), 1.8)
    out += hot[:, :, None] * 55.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def render_lines_by_spread_family(
    jsonl_path: Path | str,
    sigs_path: Path | str,
    sections_dir: Path | str,
    out_path: Path | str,
    *,
    extent: float = 7.5,
) -> Path:
    """Render 3x2 HDR atlas of the 5 major D6 spread stars plus a dominant-hue composite."""
    jsonl_path = Path(jsonl_path)
    sigs_path = Path(sigs_path)
    sections_dir = Path(sections_dir)
    out_path = Path(out_path)

    panel = 760
    pad = 24
    head = 112
    cap = 54
    width = 3 * panel + 4 * pad
    height = head + 2 * (panel + cap) + pad

    with np.load(sigs_path) as data:
        lsigs = data["lsigs"]
    a_all = lsigs[:, 0].astype(np.float64)
    b_all = lsigs[:, 1].astype(np.float64)
    c_all = lsigs[:, 2].astype(np.float64)
    spread = (a_all * a_all) / (a_all * a_all + b_all * b_all)

    recs = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    line_goldens = np.zeros(len(lsigs), dtype=np.int64)
    for rec in recs:
        ng = int(rec["n_sections"])
        for li in rec["members"]:
            line_goldens[int(li)] = ng
    total_goldens = int(line_goldens.sum())

    n_fams = len(SPREAD_FAMILY_SPECS)
    line_bufs = [np.zeros((panel, panel), dtype=np.float32) for _ in range(n_fams)]
    pt_bufs = [np.zeros((panel, panel), dtype=np.float32) for _ in range(n_fams)]
    line_counts = [0] * n_fams
    golden_counts = [0] * n_fams
    tol = 1e-7

    for fidx, spec in enumerate(SPREAD_FAMILY_SPECS):
        targets = spec["spreads"]
        assert isinstance(targets, tuple)
        mask = np.zeros(len(lsigs), dtype=bool)
        for sv in targets:
            mask |= np.abs(spread - float(sv)) < tol
        idxs = np.flatnonzero(mask)
        line_counts[fidx] = int(idxs.size)
        golden_counts[fidx] = int(line_goldens[idxs].sum())
        if idxs.size > 0:
            accum_lines(
                line_bufs[fidx],
                a_all[idxs],
                b_all[idxs],
                c_all[idxs],
                xmin=-extent,
                xmax=extent,
                ymin=-extent,
                ymax=extent,
                weight=1.0,
            )
        # Accumulate golden points from orbits whose representative line has matching spread
        for rec in recs:
            rep = int(rec["rep_line_idx"])
            if not mask[rep]:
                continue
            oid = int(rec["orbit_id"])
            mult = float(int(rec["multiplicity"]))
            npz_p = sections_dir / f"orbit_{oid:04d}.npz"
            if not npz_p.exists():
                continue
            with np.load(npz_p) as dat:
                tri = dat["triples"]
                if len(tri) == 0:
                    continue
                pt_x = dat["pt_x"]
                pt_y = dat["pt_y"]
            cnts = np.bincount(tri.ravel(), minlength=len(pt_x)).astype(np.float32)
            nz = cnts > 0
            if np.any(nz):
                accum_points(
                    pt_bufs[fidx],
                    pt_x[nz],
                    pt_y[nz],
                    cnts[nz] * (mult / 4.0),
                    xmin=-extent,
                    xmax=extent,
                    ymin=-extent,
                    ymax=extent,
                    reflect_d2=True,
                )

    combined_norms: list[np.ndarray] = []
    rgb_list: list[tuple[int, int, int]] = []
    for fidx, spec in enumerate(SPREAD_FAMILY_SPECS):
        rgb_t = spec["rgb"]
        assert isinstance(rgb_t, tuple)
        rgb_list.append(rgb_t)
        np_t = _normalize_family_field(pt_bufs[fidx])
        if np_t is None:
            np_t = np.zeros((panel, panel), dtype=np.float32)
        ln_bloom = line_bufs[fidx] + 0.45 * _gaussian_blur_2d(line_bufs[fidx], 0.9)
        ln_n = np.clip(ln_bloom / max(float(np.percentile(ln_bloom[ln_bloom > 0], 99.0))
                                      if np.any(ln_bloom > 0) else 1.0, 1e-6), 0.0, 1.0)
        combined_norms.append(np.clip(np_t * 0.88 + ln_n * 0.34, 0.0, 1.0).astype(np.float32))

    canvas = Image.new("RGB", (width, height), (5, 7, 12))
    draw = ImageDraw.Draw(canvas)
    tot_l = sum(line_counts)
    tot_g = sum(golden_counts)
    _draw_plate_header(
        draw,
        width,
        "Level 3 · Five Major Spread Stars (s = a² / (a² + b²))",
        f"{tot_l:,} lines ({100.0 * tot_l / len(lsigs):.2f}%) carry "
        f"{tot_g:,} exact golden sections ({100.0 * tot_g / total_goldens:.2f}%)  ·  "
        "±θ reflected slopes share identical spread s",
        y_title=22,
    )

    f_panel = _load_font(17, bold=True)
    f_sub = _load_font(12)

    for idx in range(6):
        row, col = divmod(idx, 3)
        px = pad + col * (panel + pad)
        py = head + row * (panel + cap + pad)
        if idx < 5:
            spec = SPREAD_FAMILY_SPECS[idx]
            accent = rgb_list[idx]
            ni = combined_norms[idx]
            hot = np.power(np.clip((ni - 0.72) / 0.28, 0.0, 1.0), 1.6)
            rgb = np.empty((panel, panel, 3), dtype=np.uint8)
            rgb[:, :, 0] = np.clip(
                5.0 + ni * accent[0] + hot * (255.0 - accent[0]) * 0.65, 0, 255
            ).astype(np.uint8)
            rgb[:, :, 1] = np.clip(
                7.0 + ni * accent[1] + hot * (255.0 - accent[1]) * 0.65, 0, 255
            ).astype(np.uint8)
            rgb[:, :, 2] = np.clip(
                12.0 + ni * accent[2] + hot * (255.0 - accent[2]) * 0.65, 0, 255
            ).astype(np.uint8)
            pct = 100.0 * golden_counts[idx] / total_goldens
            ptitle = str(spec["label"])
            psub = (
                f"{line_counts[idx]} lines · {golden_counts[idx]:,} sections "
                f"({pct:.2f}%) · {spec['formula']}"
            )
        else:
            accent = (0, 245, 212)
            rgb = _compose_dominant_specs(
                combined_norms,
                rgb_list,
                hue_gamma=2.4,
                boosts=(1.0, 1.12, 1.18, 1.02, 1.08),
            )
            ptitle = "Chromatic Composite · All 5 Spread Stars"
            psub = (
                f"{tot_l} lines ({100.0 * tot_l / len(lsigs):.2f}%) · "
                f"{tot_g:,} golden sections ({100.0 * tot_g / total_goldens:.2f}%)"
            )

        pimg = Image.fromarray(rgb, mode="RGB")
        od = ImageDraw.Draw(pimg, "RGBA")
        _draw_vesica_overlay(od, 0, 0, panel, extent, color=(255, 255, 255, 88), width=1)
        canvas.paste(pimg, (px, py))
        draw.rectangle([px, py, px + panel - 1, py + panel - 1], outline=(42, 57, 79), width=1)
        draw.text(
            (px + panel // 2, py + panel + 10),
            ptitle,
            fill=accent,
            font=f_panel,
            anchor="mt",
        )
        draw.text(
            (px + panel // 2, py + panel + 33),
            psub,
            fill=(148, 163, 184),
            font=f_sub,
            anchor="mt",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Spread-family census (tot_l={tot_l}, tot_g={tot_g:,}):")
    for fidx, spec in enumerate(SPREAD_FAMILY_SPECS):
        pct = 100.0 * golden_counts[fidx] / total_goldens
        print(
            f"  [{fidx}] {str(spec['short']):28s} lines={line_counts[fidx]:3d}  "
            f"goldens={golden_counts[fidx]:10,} ({pct:5.2f}%)"
        )
    return out_path


def render_golden_pencils_atlas(
    jsonl_path: Path | str,
    sigs_path: Path | str,
    out_path: Path | str,
    *,
    extent: float = 6.5,
) -> Path:
    """Render 3x2 HDR atlas of the top concurrent Level-2 and emergent Level-3 golden pencils."""
    from .levels import build_level

    jsonl_path = Path(jsonl_path)
    sigs_path = Path(sigs_path)
    out_path = Path(out_path)

    panel = 760
    pad = 24
    head = 112
    cap = 54
    width = 3 * panel + 4 * pad
    height = head + 2 * (panel + cap) + pad

    with np.load(sigs_path) as data:
        lsigs = data["lsigs"]
    a_raw = lsigs[:, 0].astype(np.float64)
    b_raw = lsigs[:, 1].astype(np.float64)
    c_raw = lsigs[:, 2].astype(np.float64)
    norm = np.hypot(a_raw, b_raw)
    an, bn, cn = a_raw / norm, b_raw / norm, c_raw / norm

    recs = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    line_goldens = np.zeros(len(lsigs), dtype=np.int64)
    for rec in recs:
        ng = int(rec["n_sections"])
        for li in rec["members"]:
            line_goldens[int(li)] = ng
    line_wt = np.log1p(line_goldens.astype(np.float64)).astype(np.float32)

    m2 = build_level(2)
    l2_xy: dict[str, tuple[float, float]] = {
        m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points
    }

    groups: list[tuple[str, str, list[str], tuple[int, int, int]]] = [
        (
            "Apex Hubs  V, W = (0, ±√15/2)",
            "182 lines each · 2,171,228 sections/hub (#1!)",
            ["V", "W"],
            (255, 209, 102),
        ),
        (
            "Golden-Hex Crown  A6, E7, F8, L4",
            "180 lines each · 2,166,112 sections/hub",
            ["A6", "E7", "F8", "L4"],
            (76, 201, 240),
        ),
        (
            "Lucas-29 Hubs  F7, G8, K4, Z5",
            "180 lines each · 2,165,573 sections/hub",
            ["F7", "G8", "K4", "Z5"],
            (46, 213, 155),
        ),
        (
            "Vesica Vertices  E, F = (0, ±√3/2)",
            "110 lines each (hyper-collinear) · 1,245,386/hub",
            ["E", "F"],
            (192, 132, 252),
        ),
        (
            "Origin Q8 & Seeds A, B",
            "Q8: 88 lines (114 collinearities) · A, B: 130 lines",
            ["Q8", "A", "B"],
            (251, 146, 60),
        ),
    ]

    # Pre-clip all lines once to [-extent, extent]
    clipped: list[tuple[float, float, float, float] | None] = [
        _clip_line_to_box(float(an[i]), float(bn[i]), float(cn[i]), extent)
        for i in range(len(lsigs))
    ]

    bufs = [np.zeros((panel, panel), dtype=np.float32) for _ in groups]
    for gidx, (_, _, pids, _) in enumerate(groups):
        hit = np.zeros(len(lsigs), dtype=bool)
        for pid in pids:
            hx, hy = l2_xy[pid]
            hit |= np.abs(an * hx + bn * hy + cn) < 1e-8
        xs0: list[float] = []
        ys0: list[float] = []
        xs1: list[float] = []
        ys1: list[float] = []
        ws: list[float] = []
        for li in np.flatnonzero(hit):
            seg = clipped[int(li)]
            if seg is None:
                continue
            xs0.append(seg[0])
            ys0.append(seg[1])
            xs1.append(seg[2])
            ys1.append(seg[3])
            ws.append(float(line_wt[int(li)]))
        if xs0:
            accum_segments(
                bufs[gidx],
                np.asarray(xs0),
                np.asarray(ys0),
                np.asarray(xs1),
                np.asarray(ys1),
                np.asarray(ws, dtype=np.float32),
                xmin=-extent,
                xmax=extent,
                ymin=-extent,
                ymax=extent,
            )

    norms: list[np.ndarray] = []
    for buf in bufs:
        bloom = _gaussian_blur_2d(buf, 0.85)
        fld = buf + 0.50 * bloom
        nz = fld[fld > 0.0]
        hi = float(np.percentile(nz, 99.7)) if nz.size > 0 else 1.0
        v = np.log1p(fld * (7.0 / max(hi, 1e-6))) / math.log1p(7.0)
        norms.append(np.power(np.clip(v, 0.0, 1.0), 0.78).astype(np.float32))

    canvas = Image.new("RGB", (width, height), (5, 7, 12))
    draw = ImageDraw.Draw(canvas)
    _draw_plate_header(
        draw,
        width,
        "Level 3 · Concurrent Golden Line Pencils",
        "Weighted by log(1 + golden sections/line)  ·  "
        "Top Level-2 hubs + emergent Level-3 concurrency ring",
        y_title=22,
    )

    f_panel = _load_font(17, bold=True)
    f_sub = _load_font(12)
    f_hub = _load_font(13, bold=True)
    sc = (panel - 1) / (2.0 * extent)

    def _to_px(xw: float, yw: float) -> tuple[float, float]:
        return (xw + extent) * sc, (extent - yw) * sc

    emergent_hubs = [
        (sx * 1.5, sy * (_SQRT3 / _PHI)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
    ] + [
        (sx * 1.5, sy * (_SQRT3 * _PHI)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
    ]

    for idx in range(6):
        row, col = divmod(idx, 3)
        px = pad + col * (panel + pad)
        py = head + row * (panel + cap + pad)
        if idx < 5:
            ptitle, psub, pids, accent = groups[idx]
            ni = norms[idx]
            hot = np.power(np.clip((ni - 0.76) / 0.24, 0.0, 1.0), 1.6)
            rgb = np.empty((panel, panel, 3), dtype=np.uint8)
            rgb[:, :, 0] = np.clip(
                5.0 + ni * accent[0] + hot * (255.0 - accent[0]) * 0.65, 0, 255
            ).astype(np.uint8)
            rgb[:, :, 1] = np.clip(
                7.0 + ni * accent[1] + hot * (255.0 - accent[1]) * 0.65, 0, 255
            ).astype(np.uint8)
            rgb[:, :, 2] = np.clip(
                12.0 + ni * accent[2] + hot * (255.0 - accent[2]) * 0.65, 0, 255
            ).astype(np.uint8)
            pimg = Image.fromarray(rgb, mode="RGB")
            od = ImageDraw.Draw(pimg, "RGBA")
            _draw_vesica_overlay(od, 0, 0, panel, extent, color=(255, 255, 255, 72), width=1)
            for pid in pids:
                hx, hy = _to_px(*l2_xy[pid])
                od.ellipse([hx - 11, hy - 11, hx + 11, hy + 11], outline=(*accent, 245), width=2)
                od.ellipse([hx - 3, hy - 3, hx + 3, hy + 3], fill=(255, 255, 255, 255))
                ox = 15 if l2_xy[pid][0] >= 0 else -15
                oy = -15 if l2_xy[pid][1] >= 0 else 15
                anc = "lm" if ox > 0 else "rm"
                od.text(
                    (hx + ox, hy + oy),
                    pid,
                    fill=(*accent, 255),
                    font=f_hub,
                    anchor=anc,
                    stroke_width=3,
                    stroke_fill=(5, 7, 12, 235),
                )
        else:
            accent = (255, 209, 102)
            rgb = _compose_dominant_specs(
                norms[:3],
                [groups[0][3], groups[1][3], groups[2][3]],
                hue_gamma=2.2,
                boosts=(1.05, 1.0, 1.0),
            )
            pimg = Image.fromarray(rgb, mode="RGB")
            od = ImageDraw.Draw(pimg, "RGBA")
            _draw_vesica_overlay(od, 0, 0, panel, extent, color=(255, 255, 255, 72), width=1)
            for gi in (0, 1, 2):
                col_g = groups[gi][3]
                for pid in groups[gi][2]:
                    hx, hy = _to_px(*l2_xy[pid])
                    od.ellipse([hx - 10, hy - 10, hx + 10, hy + 10], outline=(*col_g, 245), width=2)
                    od.ellipse([hx - 3, hy - 3, hx + 3, hy + 3], fill=(255, 255, 255, 255))
            # Magenta diamond markers at emergent Level-3 concurrency hubs
            for ex, ey in emergent_hubs:
                mx, my = _to_px(ex, ey)
                d_r = 7.0
                od.polygon(
                    [(mx, my - d_r), (mx + d_r, my), (mx, my + d_r), (mx - d_r, my)],
                    fill=(255, 77, 255, 220),
                    outline=(255, 255, 255, 230),
                )
            ptitle = "10-Point Super-Pencil Ring + Emergent Hubs"
            psub = "10 L2 hubs (2.17M/hub) · Magenta ◆: emergent L3 hubs (±3/2, ±√3φ±¹)"

        canvas.paste(pimg, (px, py))
        draw.rectangle([px, py, px + panel - 1, py + panel - 1], outline=(42, 57, 79), width=1)
        draw.text(
            (px + panel // 2, py + panel + 10),
            ptitle,
            fill=accent,
            font=f_panel,
            anchor="mt",
        )
        draw.text(
            (px + panel // 2, py + panel + 33),
            psub,
            fill=(148, 163, 184),
            font=f_sub,
            anchor="mt",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
