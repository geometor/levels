#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline void add_atomic(
    float *buf, int64_t H, int64_t W,
    double wx, double wy,
    double hx, double hy, double sx, double sy
) {
    if (wx < -hx || wx > hx || wy < -hy || wy > hy) return;
    int64_t ix = (int64_t)llround((wx + hx) * sx);
    int64_t iy = (int64_t)llround((hy - wy) * sy);
    if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
        #pragma omp atomic update
        buf[iy * W + ix] += 1.0f;
    }
}

static inline void add_log_atomic(
    float *buf, int64_t H, int64_t W,
    double wx, double wy,
    double r0, double inv_log_denom, double r_fit,
    double hx, double hy, double sx, double sy
) {
    double r = hypot(wx, wy);
    double lx = 0.0;
    double ly = 0.0;
    if (r > 1e-15) {
        double u = log10(1.0 + r / r0) * inv_log_denom;
        if (u > 1.08) return;
        double scale = r_fit * u / r;
        lx = wx * scale;
        ly = wy * scale;
    }
    add_atomic(buf, H, W, lx, ly, hx, hy, sx, sy);
}

static inline int hist_bin(double r) {
    if (r < 0.5) return 0;
    if (r < 1.5) return 1;
    if (r < 4.5) return 2;
    if (r < 13.5) return 3;
    if (r < 30.0) return 4;
    if (r < 100.0) return 5;
    if (r < 1000.0) return 6;
    if (r < 10000.0) return 7;
    if (r < 100000.0) return 8;
    if (r < 1000000.0) return 9;
    if (r < 10000000.0) return 10;
    return 11;
}

void sweep_ll_universe(
    const double *a, const double *b, const double *c, int64_t nl,
    float *buf_hx18, float *buf_hx95, float *buf_hx2500, float *buf_log,
    int64_t H, int64_t W,
    double r0, double log_denom,
    int64_t *hist_out,
    double *max_stats_out
) {
    double hy18 = 18.0 * (double)H / (double)W;
    double sx18 = (double)(W - 1) / 36.0;
    double sy18 = (double)(H - 1) / (2.0 * hy18);

    double hy95 = 95.0 * (double)H / (double)W;
    double sx95 = (double)(W - 1) / 190.0;
    double sy95 = (double)(H - 1) / (2.0 * hy95);

    double hy2500 = 2500.0 * (double)H / (double)W;
    double sx2500 = (double)(W - 1) / 5000.0;
    double sy2500 = (double)(H - 1) / (2.0 * hy2500);

    double hx_log = (double)W / (double)H;
    double hy_log = 1.0;
    double sx_log = (double)(W - 1) / (2.0 * hx_log);
    double sy_log = (double)(H - 1) / (2.0 * hy_log);
    double inv_ld = 1.0 / log_denom;
    double r_fit = 0.94 * hy_log;

    for (int k = 0; k < 12; k++) hist_out[k] = 0;
    double g_max_r = 0.0, g_max_x = 0.0, g_max_y = 0.0;
    int64_t g_total = 0;

    #pragma omp parallel
    {
        int64_t l_hist[12] = {0};
        double l_max_r = 0.0, l_max_x = 0.0, l_max_y = 0.0;
        int64_t l_total = 0;

        #pragma omp for schedule(dynamic, 32)
        for (int64_t i = 0; i < nl; i++) {
            double ai = a[i], bi = b[i], ci = c[i];
            for (int64_t j = i + 1; j < nl; j++) {
                double det = ai * b[j] - bi * a[j];
                if (fabs(det) <= 1e-13) continue;
                double inv_d = 1.0 / det;
                double x = (bi * c[j] - b[j] * ci) * inv_d;
                double y = (ci * a[j] - c[j] * ai) * inv_d;
                double r = hypot(x, y);
                l_hist[hist_bin(r)]++;
                l_total++;
                if (r > l_max_r) {
                    l_max_r = r;
                    l_max_x = x;
                    l_max_y = y;
                }
                add_atomic(buf_hx18, H, W, x, y, 18.0, hy18, sx18, sy18);
                add_atomic(buf_hx95, H, W, x, y, 95.0, hy95, sx95, sy95);
                add_atomic(buf_hx2500, H, W, x, y, 2500.0, hy2500, sx2500, sy2500);
                add_log_atomic(
                    buf_log, H, W, x, y, r0, inv_ld, r_fit, hx_log, hy_log, sx_log, sy_log
                );
            }
        }

        #pragma omp critical
        {
            for (int k = 0; k < 12; k++) hist_out[k] += l_hist[k];
            g_total += l_total;
            if (l_max_r > g_max_r) {
                g_max_r = l_max_r;
                g_max_x = l_max_x;
                g_max_y = l_max_y;
            }
        }
    }

    max_stats_out[0] = g_max_r;
    max_stats_out[1] = g_max_x;
    max_stats_out[2] = g_max_y;
    max_stats_out[3] = (double)g_total;
}

int64_t sweep_lc_global_and_log(
    const double *a, const double *b, const double *c, int64_t nl,
    const double *cx, const double *cy, const double *cr, int64_t nc,
    float *buf_hx18, float *buf_log,
    int64_t H, int64_t W,
    double r0, double log_denom
) {
    double hy18 = 18.0 * (double)H / (double)W;
    double sx18 = (double)(W - 1) / 36.0;
    double sy18 = (double)(H - 1) / (2.0 * hy18);

    double hx_log = (double)W / (double)H;
    double hy_log = 1.0;
    double sx_log = (double)(W - 1) / (2.0 * hx_log);
    double sy_log = (double)(H - 1) / (2.0 * hy_log);
    double inv_ld = 1.0 / log_denom;
    double r_fit = 0.94 * hy_log;

    int64_t g_hits = 0;
    #pragma omp parallel reduction(+:g_hits)
    {
        #pragma omp for schedule(dynamic, 32)
        for (int64_t i = 0; i < nl; i++) {
            double ai = a[i], bi = b[i], ci = c[i];
            double tx = -bi, ty = ai;
            for (int64_t j = 0; j < nc; j++) {
                double cxj = cx[j], cyj = cy[j], rj = cr[j];
                double d = ai * cxj + bi * cyj + ci;
                if (fabs(d) > rj + 1e-11) continue;
                double h2 = rj * rj - d * d;
                double h = h2 > 0.0 ? sqrt(h2) : 0.0;
                double px0 = cxj - ai * d;
                double py0 = cyj - bi * d;
                if (h < 1e-11) {
                    add_atomic(buf_hx18, H, W, px0, py0, 18.0, hy18, sx18, sy18);
                    add_log_atomic(
                        buf_log, H, W, px0, py0, r0, inv_ld, r_fit, hx_log, hy_log, sx_log, sy_log
                    );
                    g_hits += 1;
                } else {
                    double x1 = px0 + tx * h, y1 = py0 + ty * h;
                    double x2 = px0 - tx * h, y2 = py0 - ty * h;
                    add_atomic(buf_hx18, H, W, x1, y1, 18.0, hy18, sx18, sy18);
                    add_atomic(buf_hx18, H, W, x2, y2, 18.0, hy18, sx18, sy18);
                    add_log_atomic(
                        buf_log, H, W, x1, y1, r0, inv_ld, r_fit, hx_log, hy_log, sx_log, sy_log
                    );
                    add_log_atomic(
                        buf_log, H, W, x2, y2, r0, inv_ld, r_fit, hx_log, hy_log, sx_log, sy_log
                    );
                    g_hits += 2;
                }
            }
        }
    }
    return g_hits;
}

int64_t sweep_cc_global_and_log(
    const double *cx, const double *cy, const double *cr,
    const double *xmin_c, const double *xmax_c, int64_t nc,
    float *buf_hx18, float *buf_log,
    int64_t H, int64_t W,
    double r0, double log_denom
) {
    double hy18 = 18.0 * (double)H / (double)W;
    double sx18 = (double)(W - 1) / 36.0;
    double sy18 = (double)(H - 1) / (2.0 * hy18);

    double hx_log = (double)W / (double)H;
    double hy_log = 1.0;
    double sx_log = (double)(W - 1) / (2.0 * hx_log);
    double sy_log = (double)(H - 1) / (2.0 * hy_log);
    double inv_ld = 1.0 / log_denom;
    double r_fit = 0.94 * hy_log;

    int64_t g_hits = 0;
    #pragma omp parallel reduction(+:g_hits)
    {
        #pragma omp for schedule(dynamic, 64)
        for (int64_t i = 0; i < nc; i++) {
            double x1 = cx[i], y1 = cy[i], r1 = cr[i];
            double xmax_i = xmax_c[i] + 1e-11;
            for (int64_t j = i + 1; j < nc; j++) {
                if (xmin_c[j] > xmax_i) break;
                double x2 = cx[j], y2 = cy[j], r2 = cr[j];
                double rsum = r1 + r2;
                double dy = y2 - y1;
                if (fabs(dy) > rsum + 1e-11) continue;
                double dx = x2 - x1;
                double d = hypot(dx, dy);
                double rdiff = fabs(r1 - r2);
                if (d <= 1e-11 || d > rsum + 1e-11 || d < rdiff - 1e-11) continue;
                double a_val = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
                double h2 = r1 * r1 - a_val * a_val;
                double h = h2 > 0.0 ? sqrt(h2) : 0.0;
                double inv_d = 1.0 / d;
                double ux = dx * inv_d, uy = dy * inv_d;
                double mx = x1 + a_val * ux, my = y1 + a_val * uy;
                if (h < 1e-11) {
                    add_atomic(buf_hx18, H, W, mx, my, 18.0, hy18, sx18, sy18);
                    add_log_atomic(
                        buf_log, H, W, mx, my, r0, inv_ld, r_fit, hx_log, hy_log, sx_log, sy_log
                    );
                    g_hits += 1;
                } else {
                    double px1 = mx - uy * h, py1 = my + ux * h;
                    double px2 = mx + uy * h, py2 = my - ux * h;
                    add_atomic(buf_hx18, H, W, px1, py1, 18.0, hy18, sx18, sy18);
                    add_atomic(buf_hx18, H, W, px2, py2, 18.0, hy18, sx18, sy18);
                    add_log_atomic(
                        buf_log, H, W, px1, py1, r0, inv_ld, r_fit, hx_log, hy_log, sx_log, sy_log
                    );
                    add_log_atomic(
                        buf_log, H, W, px2, py2, r0, inv_ld, r_fit, hx_log, hy_log, sx_log, sy_log
                    );
                    g_hits += 2;
                }
            }
        }
    }
    return g_hits;
}

int64_t accum_box_intersections_c99(
    const double *a, const double *b, const double *c, int64_t nl,
    const double *cx, const double *cy, const double *cr, int64_t nc,
    float *buf, int64_t H, int64_t W,
    double xmin, double xmax, double ymin, double ymax
) {
    double sx = (double)(W - 1) / (xmax - xmin);
    double sy = (double)(H - 1) / (ymax - ymin);
    int64_t g_hits = 0;

    #pragma omp parallel reduction(+:g_hits)
    {
        #pragma omp for schedule(dynamic, 32)
        for (int64_t i = 0; i < nl; i++) {
            double ai = a[i], bi = b[i], ci = c[i];
            for (int64_t j = i + 1; j < nl; j++) {
                double det = ai * b[j] - bi * a[j];
                if (fabs(det) <= 1e-11) continue;
                double inv_d = 1.0 / det;
                double x = (bi * c[j] - b[j] * ci) * inv_d;
                double y = (ci * a[j] - c[j] * ai) * inv_d;
                if (x >= xmin && x <= xmax && y >= ymin && y <= ymax) {
                    int64_t ix = (int64_t)llround((x - xmin) * sx);
                    int64_t iy = (int64_t)llround((ymax - y) * sy);
                    if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                        #pragma omp atomic update
                        buf[iy * W + ix] += 1.0f;
                    }
                    g_hits++;
                }
            }
        }

        #pragma omp for schedule(dynamic, 32)
        for (int64_t i = 0; i < nl; i++) {
            double ai = a[i], bi = b[i], ci = c[i];
            double tx = -bi, ty = ai;
            for (int64_t j = 0; j < nc; j++) {
                double cxj = cx[j], cyj = cy[j], rj = cr[j];
                double d = ai * cxj + bi * cyj + ci;
                if (fabs(d) > rj + 1e-11) continue;
                double h2 = rj * rj - d * d;
                double h = h2 > 0.0 ? sqrt(h2) : 0.0;
                double px0 = cxj - ai * d;
                double py0 = cyj - bi * d;
                double x1 = px0 + tx * h, y1 = py0 + ty * h;
                if (x1 >= xmin && x1 <= xmax && y1 >= ymin && y1 <= ymax) {
                    int64_t ix = (int64_t)llround((x1 - xmin) * sx);
                    int64_t iy = (int64_t)llround((ymax - y1) * sy);
                    if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                        #pragma omp atomic update
                        buf[iy * W + ix] += 1.0f;
                    }
                    g_hits++;
                }
                if (h >= 1e-11) {
                    double x2 = px0 - tx * h, y2 = py0 - ty * h;
                    if (x2 >= xmin && x2 <= xmax && y2 >= ymin && y2 <= ymax) {
                        int64_t ix = (int64_t)llround((x2 - xmin) * sx);
                        int64_t iy = (int64_t)llround((ymax - y2) * sy);
                        if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                            #pragma omp atomic update
                            buf[iy * W + ix] += 1.0f;
                        }
                        g_hits++;
                    }
                }
            }
        }

        #pragma omp for schedule(dynamic, 32)
        for (int64_t i = 0; i < nc; i++) {
            double x1 = cx[i], y1 = cy[i], r1 = cr[i];
            for (int64_t j = i + 1; j < nc; j++) {
                double x2 = cx[j], y2 = cy[j], r2 = cr[j];
                double dx = x2 - x1, dy = y2 - y1;
                double rsum = r1 + r2;
                if (fabs(dx) > rsum + 1e-11 || fabs(dy) > rsum + 1e-11) continue;
                double d = hypot(dx, dy);
                double rdiff = fabs(r1 - r2);
                if (d <= 1e-11 || d > rsum + 1e-11 || d < rdiff - 1e-11) continue;
                double a_val = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
                double h2 = r1 * r1 - a_val * a_val;
                double h = h2 > 0.0 ? sqrt(h2) : 0.0;
                double inv_d = 1.0 / d;
                double ux = dx * inv_d, uy = dy * inv_d;
                double mx = x1 + a_val * ux, my = y1 + a_val * uy;
                double px1 = mx - uy * h, py1 = my + ux * h;
                if (px1 >= xmin && px1 <= xmax && py1 >= ymin && py1 <= ymax) {
                    int64_t ix = (int64_t)llround((px1 - xmin) * sx);
                    int64_t iy = (int64_t)llround((ymax - py1) * sy);
                    if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                        #pragma omp atomic update
                        buf[iy * W + ix] += 1.0f;
                    }
                    g_hits++;
                }
                if (h >= 1e-11) {
                    double px2 = mx + uy * h, py2 = my - ux * h;
                    if (px2 >= xmin && px2 <= xmax && py2 >= ymin && py2 <= ymax) {
                        int64_t ix = (int64_t)llround((px2 - xmin) * sx);
                        int64_t iy = (int64_t)llround((ymax - py2) * sy);
                        if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                            #pragma omp atomic update
                            buf[iy * W + ix] += 1.0f;
                        }
                        g_hits++;
                    }
                }
            }
        }
    }
    return g_hits;
}

void accum_circles_log_c99(
    const double *cx, const double *cy, const double *cr, int64_t nc,
    float *buf_log, int64_t H, int64_t W,
    double r0, double log_denom
) {
    double hx_log = (double)W / (double)H;
    double hy_log = 1.0;
    double sx_log = (double)(W - 1) / (2.0 * hx_log);
    double sy_log = (double)(H - 1) / (2.0 * hy_log);
    double inv_ld = 1.0 / log_denom;
    double r_fit = 0.94 * hy_log;
    double two_pi = 6.28318530717958647692;

    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t i = 0; i < nc; i++) {
        double cxi = cx[i], cyi = cy[i], ri = cr[i];
        int64_t steps = 420;
        double dtheta = two_pi / (double)steps;
        double ct = cos(dtheta), st = sin(dtheta);
        double dx = ri, dy = 0.0;
        for (int64_t k = 0; k < steps; k++) {
            double wx = cxi + dx;
            double wy = cyi + dy;
            add_log_atomic(
                buf_log, H, W, wx, wy, r0, inv_ld, r_fit, hx_log, hy_log, sx_log, sy_log
            );
            double ndx = dx * ct - dy * st;
            double ndy = dx * st + dy * ct;
            dx = ndx;
            dy = ndy;
        }
    }
}

int64_t collect_exterior_ll_c99(
    const double *a, const double *b, const double *c, int64_t nl,
    double r_min,
    float *out_x, float *out_y, int64_t max_out
) {
    int64_t count = 0;
    for (int64_t i = 0; i < nl; i++) {
        double ai = a[i], bi = b[i], ci = c[i];
        for (int64_t j = i + 1; j < nl; j++) {
            double det = ai * b[j] - bi * a[j];
            if (fabs(det) <= 1e-13) continue;
            double inv_d = 1.0 / det;
            double x = (bi * c[j] - b[j] * ci) * inv_d;
            double y = (ci * a[j] - c[j] * ai) * inv_d;
            double r = hypot(x, y);
            if (r >= r_min) {
                if (count < max_out) {
                    out_x[count] = (float)x;
                    out_y[count] = (float)y;
                    count++;
                }
            }
        }
    }
    return count;
}

void project_points_sky_morph_c99(
    const float *px, const float *py, int64_t n,
    float *buf, int64_t H, int64_t W,
    double hx_lin, double u_morph,
    double r0, double inv_log_denom
) {
    double hy_lin = hx_lin * (double)H / (double)W;
    double hx_log = (double)W / (double)H;
    double hy_log = 1.0;
    double sx_lin = (double)(W - 1) / (2.0 * hx_lin);
    double sy_lin = (double)(H - 1) / (2.0 * hy_lin);
    double sx_log = (double)(W - 1) / (2.0 * hx_log);
    double sy_log = (double)(H - 1) / (2.0 * hy_log);
    double r_fit = 0.94 * hy_log;
    double om = 1.0 - u_morph;
    double inv_hx_lin = 1.0 / hx_lin;

    for (int64_t i = 0; i < n; i++) {
        double wx = (double)px[i];
        double wy = (double)py[i];
        if (u_morph <= 1e-6) {
            if (wx < -hx_lin || wx > hx_lin || wy < -hy_lin || wy > hy_lin) continue;
            int64_t ix = (int64_t)llround((wx + hx_lin) * sx_lin);
            int64_t iy = (int64_t)llround((hy_lin - wy) * sy_lin);
            if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                buf[iy * W + ix] += 1.0f;
            }
        } else {
            double r = hypot(wx, wy);
            double lx = 0.0, ly = 0.0;
            if (r > 1e-15) {
                double u_log = log10(1.0 + r / r0) * inv_log_denom;
                double r_log = r_fit * u_log;
                double r_lin_ndc = r * inv_hx_lin * hx_log;
                double r_scr = om * r_lin_ndc + u_morph * r_log;
                double sc = r_scr / r;
                lx = wx * sc;
                ly = wy * sc;
            }
            if (lx < -hx_log || lx > hx_log || ly < -hy_log || ly > hy_log) continue;
            int64_t ix = (int64_t)llround((lx + hx_log) * sx_log);
            int64_t iy = (int64_t)llround((hy_log - ly) * sy_log);
            if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                buf[iy * W + ix] += 1.0f;
            }
        }
    }
}
