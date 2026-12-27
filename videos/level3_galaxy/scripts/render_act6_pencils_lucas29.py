"""Act 6: Pure 2D sequential ancestors setting P0->P14 on one side (zero arches)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from qhd_common import (  # noqa: E402
    FPS,
    SECTIONS_DIR,
    SEGMENTS_DIR,
    STRUCTURES_PATH,
    H,
    W,
    clamp01,
    close_ffmpeg_writer,
    draw_hud,
    load_act_timing,
    log_lerp,
    open_ffmpeg_writer,
    save_contact_sheet,
    smoothstep,
)

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

_HUB_COLORS: dict[str, tuple[int, int, int]] = {
    "D": (0, 245, 212),       # Teal — 4-ray pencil P5..P8
    "J": (76, 201, 240),      # Cyan — 2-ray handoff P9..P10
    "M": (192, 132, 252),     # Violet — P11
    "B3": (46, 213, 155),     # Emerald — P13..P14
    "other": (125, 211, 252), # Ice blue — P0..P4, P12
}


def _phi_lbl(power: int) -> str:
    if power == 0:
        return "1"
    if power == 1:
        return "φ"
    return f"φ{str(power).translate(_SUP)}"


def _load_geometry() -> dict[str, object]:
    raw = json.loads(STRUCTURES_PATH.read_text(encoding="utf-8"))
    lines_srepr: list[str] = raw["lines"]
    with np.load(SECTIONS_DIR / "orbit_3265.npz") as dat:
        tri = dat["triples"]
        pt_s = dat["pt_s"]
        pt_x = dat["pt_x"]
        pt_y = dat["pt_y"]
        pt_sid = dat["pt_struct_id"]
        rep_li = int(dat["rep_line_idx"])

    _, _, longs, _ = extract_progressive_ranges_from_triples(
        tri, pt_s, min_segments=3, top_min_segments=14
    )
    exp_pts = next(it for it in longs if it["direction"] == "expanding")["point_indices"]
    assert isinstance(exp_pts, list)
    exp_x = [float(pt_x[i]) for i in exp_pts]
    y0 = float(pt_y[exp_pts[0]])

    m2 = build_level(2)
    l2_xy = {m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points}
    l2_circs = {
        m2[c].ID: ((float(c.center.x.evalf()), float(c.center.y.evalf())), float(c.radius.evalf()))
        for c in m2.circles
    }
    id_list = list(l2_xy.keys())
    arr = np.asarray(list(l2_xy.values()), dtype=np.float64)

    def _match_id(px: float, py: float) -> str:
        dists = np.hypot(arr[:, 0] - px, arr[:, 1] - py)
        return id_list[int(np.argmin(dists))]

    # Exact sequential ancestor record per vertex P0..P14
    # Tuple: (p_ord, hub_tag, id1, id2, p1, p2, origin_pt, target_pt)
    l3_steps: list[dict[str, object]] = []
    l2_used: set[str] = set()
    for p_ord, idx in enumerate(exp_pts):
        sid = int(pt_sid[idx])
        ln: sp.Line = sp.sympify(lines_srepr[sid])
        p1 = (float(ln.p1.x.evalf()), float(ln.p1.y.evalf()))
        p2 = (float(ln.p2.x.evalf()), float(ln.p2.y.evalf()))
        id1 = _match_id(p1[0], p1[1])
        id2 = _match_id(p2[0], p2[1])
        l2_used.add(id1)
        l2_used.add(id2)

        if p_ord in (5, 6, 7, 8):
            hub_tag = "D"
        elif p_ord in (9, 10):
            hub_tag = "J"
        elif p_ord == 11:
            hub_tag = "M"
        elif p_ord in (13, 14):
            hub_tag = "B3"
        else:
            hub_tag = "other"

        tgt = (exp_x[p_ord], y0)
        d1 = math.hypot(p1[0] - tgt[0], p1[1] - tgt[1])
        d2 = math.hypot(p2[0] - tgt[0], p2[1] - tgt[1])
        origin = p1 if d1 >= d2 else p2
        l3_steps.append(
            {
                "p_ord": p_ord,
                "hub_tag": hub_tag,
                "id1": id1,
                "id2": id2,
                "p1": p1,
                "p2": p2,
                "origin": origin,
                "target": tgt,
            }
        )

    car: sp.Line = sp.sympify(lines_srepr[rep_li])
    for pt in (car.p1, car.p2):
        l2_used.add(_match_id(float(pt.x.evalf()), float(pt.y.evalf())))

    anc_circs: list[tuple[tuple[float, float], float]] = []
    l2_by_id = {m2[el].ID: el for el in (*m2.points, *m2.lines, *m2.circles)}
    seen_c: set[str] = set()
    for pid in l2_used:
        el = l2_by_id.get(pid)
        if el is None:
            continue
        for par in (getattr(m2[el], "parents", None) or {}):
            par_id = m2[par].ID
            if par_id in l2_circs and par_id not in seen_c:
                seen_c.add(par_id)
                anc_circs.append(l2_circs[par_id])

    return {
        "exp_x": exp_x,
        "y0": y0,
        "l2_xy": l2_xy,
        "l2_used_xy": [(pid, l2_xy[pid]) for pid in sorted(l2_used)],
        "anc_circs": anc_circs,
        "l3_steps": l3_steps,
    }


def _camera(u: float, y0: float) -> tuple[float, float, float]:
    """Pure 2D pull-out tracking sequential point creation, ending centered on L7=29."""
    if u < 0.33:
        # P0..P4: Vesica + defining hubs + opening golden points
        su = smoothstep(u / 0.33)
        return (0.30 + 0.40 * su, 0.25 - 0.03 * su, log_lerp(2.2, 3.0, su))
    if u < 0.60:
        # P5..P9: D-pencil fan sweeping out across the plane
        su = smoothstep((u - 0.33) / 0.27)
        return (0.70 + 1.10 * su, 0.22 - 0.02 * su, log_lerp(3.0, 5.4, su))
    # P10..P14 + hold: Smooth log pull-out ending squarely on the one-side 2D L7=29 chain!
    su = smoothstep(clamp01((u - 0.60) / 0.32))
    hx = log_lerp(5.4, 17.8, su)
    lin_k = (hx - 5.4) / (17.8 - 5.4)
    cx = 1.80 + (14.2 - 1.80) * lin_k
    cy = 0.20 + (y0 - 0.20) * su
    return (cx, cy, hx)


def main() -> None:
    """Render Act 6 (pure 2D sequential ancestors, zero arches, one side) to 2560x1440 MP4."""
    act = load_act_timing("pencils_and_lucas29")
    n_frames = int(act["n_frames"])
    dur_s = float(act["duration_sec"])
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    contact_path = SEGMENTS_DIR / "act_06_contact.png"

    geom = _load_geometry()
    exp_x: list[float] = geom["exp_x"]  # type: ignore[assignment]
    y0: float = float(geom["y0"])  # type: ignore[arg-type]
    l2_xy: dict[str, tuple[float, float]] = geom["l2_xy"]  # type: ignore[assignment]
    l2_used_xy: list[tuple[str, tuple[float, float]]] = geom["l2_used_xy"]  # type: ignore[assignment]  # noqa: E501
    anc_circs: list[tuple[tuple[float, float], float]] = geom["anc_circs"]  # type: ignore[assignment]  # noqa: E501
    l3_steps: list[dict[str, object]] = geom["l3_steps"]  # type: ignore[assignment]

    f_hub = _load_font(28, bold=True)
    f_pow = _load_font(24, bold=True)
    f_span = _load_font(32, bold=True)

    proc, stdin = open_ffmpeg_writer(mp4_path)
    sample_idxs = {int(n_frames * f) for f in (0.12, 0.32, 0.48, 0.66, 0.80, 0.95)}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(n_frames):
        u = fidx / max(1, n_frames - 1)
        t_s = fidx / FPS
        cx, cy, half_x = _camera(u, y0)
        scale = W / (2.0 * half_x)

        def tx(xw: float) -> float:
            return (xw - cx) * scale + W * 0.5

        def ty(yw: float) -> float:
            return H * 0.5 - (yw - cy) * scale

        canvas = Image.new("RGB", (W, H), (5, 7, 12))
        od = ImageDraw.Draw(canvas, "RGBA")

        a_intro = smoothstep(u / 0.06)
        a_out_fade = 1.0 - 0.58 * smoothstep((u - 0.86) / 0.11)
        a_anc = a_intro * a_out_fade

        # 1. Faint violet Level-2 ancestor circles
        if a_anc > 0.02:
            for (ccx, ccy), cr in anc_circs:
                rp = cr * scale
                if 4.0 < rp < 15000.0:
                    sx_c, sy_c = tx(ccx), ty(ccy)
                    od.ellipse(
                        [sx_c - rp, sy_c - rp, sx_c + rp, sy_c + rp],
                        outline=(123, 97, 255, int(68 * a_anc)),
                        width=2,
                    )

        # 2. Level-1 Vesica (magenta)
        if a_intro > 0.02:
            rp = 1.0 * scale
            if 3.0 < rp < 15000.0:
                for gx in (-0.5, 0.5):
                    sx_v, sy_v = tx(gx), ty(0.0)
                    od.ellipse(
                        [sx_v - rp, sy_v - rp, sx_v + rp, sy_v + rp],
                        outline=(255, 77, 255, int(175 * a_intro * max(a_out_fade, 0.55))),
                        width=3,
                    )

        # Subtle vertical symmetry axis x = 0 & crisp horizontal carrier line y = sqrt(3)/(2*phi)
        od.line([(tx(0.0), 0), (tx(0.0), H)], fill=(76, 201, 240, 82), width=2)
        sy0 = ty(y0)
        od.line([(0, sy0), (W, sy0)], fill=(139, 233, 253, 195), width=3)

        # 3. Sequential 15-step ancestor rays setting P0 -> P1 -> ... -> P14 (ZERO arches!)
        step_f = 0.0 if u < 0.06 else min(15.0, ((u - 0.06) / 0.80) * 15.0)
        active_step: dict[str, object] | None = None

        for step in l3_steps:
            p_ord = int(step["p_ord"])  # type: ignore[arg-type]
            sp_k = clamp01(step_f - p_ord)
            if sp_k <= 0.005:
                continue
            hub_tag = str(step["hub_tag"])
            rgb = _HUB_COLORS[hub_tag]
            ox_w, oy_w = step["origin"]  # type: ignore[misc]
            gx_w, gy_w = step["target"]  # type: ignore[misc]
            is_active = sp_k < 0.999
            if is_active:
                active_step = step

            dx, dy = gx_w - ox_w, gy_w - oy_w
            nm = math.hypot(dx, dy)
            ux, uy = (dx / nm, dy / nm) if nm > 1e-9 else (1.0, 0.0)

            if is_active:
                ray_p = clamp01(sp_k / 0.72)
                # Shoot ray from defining origin directly through carrier target (plus overshoot)
                ex_w = ox_w + dx * ray_p + ux * (1.8 * smoothstep((ray_p - 0.85) / 0.15))
                ey_w = oy_w + dy * ray_p + uy * (1.8 * smoothstep((ray_p - 0.85) / 0.15))
                od.line(
                    [(tx(ox_w), ty(oy_w)), (tx(ex_w), ty(ey_w))],
                    fill=(*rgb, 92),
                    width=10,
                )
                od.line(
                    [(tx(ox_w), ty(oy_w)), (tx(ex_w), ty(ey_w))],
                    fill=(*rgb, 248),
                    width=4,
                )
                # Bright tracing tip while ray approaches carrier line
                if ray_p < 0.99:
                    tip_x, tip_y = tx(ex_w), ty(ey_w)
                    od.ellipse(
                        [tip_x - 12, tip_y - 12, tip_x + 12, tip_y + 12],
                        fill=(*rgb, 110),
                    )
                    od.ellipse(
                        [tip_x - 5, tip_y - 5, tip_x + 5, tip_y + 5],
                        fill=(255, 250, 232, 255),
                    )
                else:
                    # Intersection lock spark!
                    flash = clamp01((sp_k - 0.72) / 0.28)
                    rx_s = 10.0 + 26.0 * flash
                    sx_t, sy_t = tx(gx_w), ty(gy_w)
                    od.ellipse(
                        [sx_t - rx_s, sy_t - rx_s, sx_t + rx_s, sy_t + rx_s],
                        outline=(255, 242, 196, int(235 * (1.0 - flash))),
                        width=3,
                    )
            else:
                # Persisted earlier ancestor ray (subtle pencil relay trace)
                bg_a = int((96 if hub_tag != "other" else 52) * a_out_fade)
                bx_w, by_w = ox_w - ux * 1.4, oy_w - uy * 1.4
                ex_w, ey_w = gx_w + ux * 1.8, gy_w + uy * 1.8
                od.line(
                    [(tx(bx_w), ty(by_w)), (tx(ex_w), ty(ey_w))],
                    fill=(*rgb, bg_a),
                    width=3 if hub_tag == "D" else 2,
                )

        # 4. Flat 2D golden sections along ONE side (NO arches!)
        for k in range(1, 15):
            sp_k = clamp01(step_f - k)
            if sp_k <= 0.72:
                continue
            seg_p = clamp01((sp_k - 0.72) / 0.28)
            sx0 = tx(exp_x[k - 1])
            sx1 = tx(exp_x[k])
            cur_x1 = sx0 + (sx1 - sx0) * seg_p
            col_rgb = (255, 214, 108) if (k - 1) % 2 == 0 else (247, 134, 18)
            # Soft outer flat glow + crisp golden line + neat end ticks
            od.line([(sx0, sy0), (cur_x1, sy0)], fill=(*col_rgb, 68), width=18)
            od.line([(sx0, sy0), (cur_x1, sy0)], fill=(*col_rgb, 255), width=8)
            od.line([(sx0, sy0 - 11), (sx0, sy0 + 11)], fill=(255, 248, 224, 235), width=3)
            if seg_p >= 0.99:
                od.line([(sx1, sy0 - 11), (sx1, sy0 + 11)], fill=(255, 248, 224, 235), width=3)
            seg_w = abs(sx1 - sx0)
            if seg_p >= 0.90 and seg_w >= 46.0:
                mid_x = 0.5 * (sx0 + sx1)
                if 40 < mid_x < W - 40:
                    od.text(
                        (mid_x, sy0 - 26),
                        _phi_lbl(k - 9),
                        fill=(*col_rgb, 245),
                        font=f_pow,
                        anchor="mb",
                        stroke_width=3,
                        stroke_fill=(5, 7, 12, 220),
                    )

        # 5. Faint 24 Level-2 ancestor points
        if a_anc > 0.02:
            for pid, (px, py) in l2_used_xy:
                sx_p, sy_p = tx(px), ty(py)
                if -24 <= sx_p <= W + 24 and -24 <= sy_p <= H + 24:
                    r_d = 6.5 if pid in ("D", "J", "M", "B3") else 4.5
                    od.ellipse(
                        [sx_p - r_d, sy_p - r_d, sx_p + r_d, sy_p + r_d],
                        fill=(12, 16, 26, int(225 * a_anc)),
                        outline=(179, 157, 255, int(190 * a_anc)),
                        width=2,
                    )

        # Highlight the active step's exact two defining Level-2 hubs!
        if active_step is not None:
            rgb_a = _HUB_COLORS[str(active_step["hub_tag"])]
            for id_key in ("id1", "id2"):
                pid_h = str(active_step[id_key])
                hx_w, hy_w = l2_xy[pid_h]
                sx_h, sy_h = tx(hx_w), ty(hy_w)
                if -60 <= sx_h <= W + 60 and -60 <= sy_h <= H + 60:
                    od.ellipse(
                        [sx_h - 15, sy_h - 15, sx_h + 15, sy_h + 15],
                        outline=(*rgb_a, 240),
                        width=3,
                    )
                    od.ellipse(
                        [sx_h - 5, sy_h - 5, sx_h + 5, sy_h + 5],
                        fill=(255, 250, 232, 255),
                    )
                    od.text(
                        (sx_h + 18, sy_h - 10),
                        pid_h,
                        fill=(*rgb_a, 255),
                        font=f_hub,
                        anchor="lm",
                        stroke_width=3,
                        stroke_fill=(5, 7, 12, 235),
                    )

        # 6. Locked golden ladder vertices P0..P14
        for p_ord in range(15):
            sp_k = clamp01(step_f - p_ord)
            if sp_k < 0.72:
                continue
            sx_pt = tx(exp_x[p_ord])
            if -20 <= sx_pt <= W + 20:
                r_p = 7.5 if p_ord in (0, 14) else 5.5
                od.ellipse(
                    [sx_pt - r_p, sy0 - r_p, sx_pt + r_p, sy0 + r_p],
                    fill=(255, 248, 228, 255),
                    outline=(5, 7, 12, 255),
                    width=2,
                )

        # 7. One-side span bracket (L7 = 29) during finale hold
        if u > 0.85:
            ba = smoothstep((u - 0.85) / 0.08)
            by = sy0 + 70
            col_b = (255, 209, 102, int(245 * ba))
            s0, s1 = tx(exp_x[0]), tx(exp_x[-1])
            od.line([(s0, by - 14), (s0, by + 10)], fill=col_b, width=3)
            od.line([(s1, by - 14), (s1, by + 10)], fill=col_b, width=3)
            od.line([(s0, by), (s1, by)], fill=col_b, width=3)
            od.text(
                ((s0 + s1) * 0.5, by + 20),
                "one side · span = L₇ = 29  (×521 from φ⁻⁸ to φ⁵)",
                fill=col_b,
                font=f_span,
                anchor="mt",
            )

        # 8. Minimal museum HUD
        if step_f < 5.0:
            cur_i = min(4, int(step_f))
            step_d = l3_steps[cur_i]
            draw_hud(
                od,
                f"2D Sequential Ancestors · Setting P{cur_i}",
                f"Line through ({step_d['id1']}, {step_d['id2']}) meets y = √3/(2φ)",
                accent=(125, 211, 252),
            )
        elif step_f < 9.0:
            cur_i = min(8, int(step_f))
            draw_hud(
                od,
                f"The D-Pencil · 4 Rays Set P₅–P₈  (P{cur_i})",
                "One hub point D projects four consecutive golden vertices in a row",
                accent=(0, 245, 212),
            )
        elif step_f < 15.0:
            cur_i = min(14, int(step_f))
            step_d = l3_steps[cur_i]
            draw_hud(
                od,
                f"Expanding One-Side 2D Chain · P{cur_i}",
                f"Relay ({step_d['id1']}, {step_d['id2']}) locks φ^{cur_i - 9} on the carrier line",
                accent=(255, 209, 102),
            )
        else:
            draw_hud(
                od,
                "Pure 2D Result · 14 Golden Sections (L₇ = 29)",
                "One side of orbit 3265 — next, lift off the plane into 3D",
                accent=(255, 224, 130),
            )

        stdin.write(canvas.tobytes())
        if fidx in sample_idxs:
            contact_frames.append((t_s, canvas.copy()))

    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet(
        contact_frames,
        contact_path,
        title=f"Act 6 · Pure 2D Sequential Ancestors ({dur_s:.1f}s)",
    )
    print(f"Act 6 complete ({n_frames}f, {dur_s:.1f}s) -> {mp4_path}")


if __name__ == "__main__":
    main()
