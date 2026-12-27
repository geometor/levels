"""Act 1: Genesis (L0 -> L1 -> L2 -> 50 spontaneous golden sections) at native 2560x1440."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from geometor.divine.golden import find_golden_sections_in_model  # noqa: E402
from qhd_common import (  # noqa: E402
    FPS,
    SEGMENTS_DIR,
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


def _draw_arc_poly(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r: float,
    color: tuple[int, int, int, int],
    width: int,
    progress: float,
    start_angle: float = 0.0,
) -> None:
    if progress <= 0.01 or r < 1.5:
        return
    n_seg = 96
    max_a = 2.0 * math.pi * clamp01(progress)
    pts = [
        (
            cx + r * math.cos(start_angle + k * max_a / n_seg),
            cy - r * math.sin(start_angle + k * max_a / n_seg),
        )
        for k in range(n_seg + 1)
    ]
    draw.line(pts, fill=color, width=width, joint="curve")


def main() -> None:
    """Render Act 1 directly to native 2560x1440 MP4."""
    act = load_act_timing("genesis")
    n_frames = int(act["n_frames"])
    dur_s = float(act["duration_sec"])
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    contact_path = SEGMENTS_DIR / "act_01_contact.png"

    m1 = build_level(1)
    m2 = build_level(2)
    l2_pts = [(float(p.x.evalf()), float(p.y.evalf())) for p in m2.points]
    l2_lines = [
        (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        )
        for ln in m2.lines
    ]
    l2_circs = [
        ((float(c.center.x.evalf()), float(c.center.y.evalf())), float(c.radius.evalf()))
        for c in m2.circles
    ]
    l1_line_set = {ln for ln in m1.lines}
    l1_circ_set = {c for c in m1.circles}
    l1_lines = [
        (
            (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
            (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
        )
        for ln in m1.lines
    ]
    l1_circs = [
        ((float(c.center.x.evalf()), float(c.center.y.evalf())), float(c.radius.evalf()))
        for c in m1.circles
    ]
    l1_pts = [(float(p.x.evalf()), float(p.y.evalf())) for p in m1.points]

    # Exact Level 2 golden sections (find_golden_sections_in_model returns (sections, extra))
    sections_raw, _extra_raw = find_golden_sections_in_model(m2)
    gold_segs: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
    for sec in sections_raw:
        pts = getattr(sec, "points", sec)
        if len(pts) == 3:
            gold_segs.append(
                (
                    (float(pts[0].x.evalf()), float(pts[0].y.evalf())),
                    (float(pts[1].x.evalf()), float(pts[1].y.evalf())),
                    (float(pts[2].x.evalf()), float(pts[2].y.evalf())),
                )
            )
    _ = (l1_line_set, l1_circ_set)

    f_lbl = _load_font(34, bold=True)
    proc, stdin = open_ffmpeg_writer(mp4_path)
    sample_idxs = {int(n_frames * f) for f in (0.08, 0.24, 0.42, 0.60, 0.78, 0.94)}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(n_frames):
        u = fidx / max(1, n_frames - 1)
        t_s = fidx / FPS

        # Camera zooms slowly outward from tight seed frame to full L2 golden web
        if u < 0.35:
            half_y = log_lerp(0.85, 1.45, smoothstep(u / 0.35))
        elif u < 0.72:
            half_y = log_lerp(1.45, 2.75, smoothstep((u - 0.35) / 0.37))
        else:
            half_y = log_lerp(2.75, 2.25, smoothstep((u - 0.72) / 0.28))

        scale = H / (2.0 * half_y)

        def tx(x: float) -> float:
            return W / 2.0 + x * scale

        def ty(y: float) -> float:
            return H / 2.0 - y * scale

        canvas = Image.new("RGBA", (W, H), (5, 7, 12, 255))
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        # Level-2 lines & circles sweep in (u: 0.34 -> 0.68)
        a_l2_dim = 1.0 - 0.58 * smoothstep((u - 0.72) / 0.16)
        if u > 0.32:
            for li, (p1, p2) in enumerate(l2_lines):
                p = smoothstep((u - (0.33 + 0.018 * li)) / 0.09)
                if p <= 0.01:
                    continue
                dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                nm = math.hypot(dx, dy)
                if nm == 0:
                    continue
                ux, uy = dx / nm, dy / nm
                mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
                span = 12.0 * p
                od.line(
                    [
                        (tx(mx - ux * span), ty(my - uy * span)),
                        (tx(mx + ux * span), ty(my + uy * span)),
                    ],
                    fill=(76, 201, 240, int(115 * p * a_l2_dim)),
                    width=2,
                )
            for ci, ((ccx, ccy), cr) in enumerate(l2_circs):
                p = smoothstep((u - (0.36 + 0.012 * ci)) / 0.10)
                if p <= 0.01:
                    continue
                _draw_arc_poly(
                    od, tx(ccx), ty(ccy), cr * scale, (123, 97, 255, int(105 * p * a_l2_dim)), 2, p
                )

        # Level-1 Vesica (u: 0.14 -> 0.34)
        p_l1_l = smoothstep((u - 0.13) / 0.08)
        p_l1_c = smoothstep((u - 0.16) / 0.11)
        if p_l1_l > 0.01:
            for p1, p2 in l1_lines:
                od.line(
                    [(tx(-8.0 * p_l1_l), ty(0.0)), (tx(8.0 * p_l1_l), ty(0.0))],
                    fill=(76, 201, 240, int(195 * a_l2_dim)),
                    width=3,
                )
        for ci, ((ccx, ccy), cr) in enumerate(l1_circs):
            p_ci = smoothstep((u - (0.16 + 0.04 * ci)) / 0.10)
            # Compass-origin rotation starts directly at the companion seed point (angle P->Q)
            start_a = 0.0 if ccx < 0.0 else math.pi
            _draw_arc_poly(
                od, tx(ccx), ty(ccy), cr * scale,
                (255, 77, 255, int(220 * max(a_l2_dim, 0.55))), 3, p_ci, start_angle=start_a,
            )
            _ = p_l1_c

        # Level-2 points awaken (u: 0.45 -> 0.68)
        a_pts2 = smoothstep((u - 0.46) / 0.14) * a_l2_dim
        if a_pts2 > 0.02:
            for px, py in l2_pts:
                sx, sy = tx(px), ty(py)
                if -20 <= sx <= W + 20 and -20 <= sy <= H + 20:
                    od.ellipse(
                        [sx - 3.5, sy - 3.5, sx + 3.5, sy + 3.5],
                        fill=(220, 230, 245, int(200 * a_pts2)),
                    )

        # Level-1 points
        a_pts1 = smoothstep((u - 0.25) / 0.09)
        if a_pts1 > 0.02:
            for px, py in l1_pts:
                sx, sy = tx(px), ty(py)
                od.ellipse(
                    [sx - 6, sy - 6, sx + 6, sy + 6],
                    fill=(248, 249, 250, int(235 * a_pts1)),
                    outline=(255, 77, 255, int(230 * a_pts1)),
                    width=2,
                )

        # 50 spontaneous golden sections ignite sequentially with subtle arches (u: 0.69 -> 0.96)
        if u > 0.68:
            n_show = len(gold_segs)
            for si, (pa, pb, pc) in enumerate(gold_segs):
                p = smoothstep((u - (0.69 + 0.18 * (si / max(1, n_show)))) / 0.06)
                if p <= 0.01:
                    continue
                s0x, s0y = tx(pa[0]), ty(pa[1])
                s1x, s1y = tx(pb[0]), ty(pb[1])
                s2x, s2y = tx(pc[0]), ty(pc[1])
                od.line([(s0x, s0y), (s1x, s1y)], fill=(255, 209, 102, int(225 * p)), width=5)
                od.line([(s1x, s1y), (s2x, s2y)], fill=(247, 127, 0, int(225 * p)), width=5)
                # Gentle semicircular golden arc on the major half
                dx_g, dy_g = s1x - s0x, s1y - s0y
                r_g = 0.5 * math.hypot(dx_g, dy_g)
                if 8.0 <= r_g <= 480.0:
                    mx_g, my_g = 0.5 * (s0x + s1x), 0.5 * (s0y + s1y)
                    ang_g = math.atan2(dy_g, dx_g)
                    arc_p = [
                        (
                            mx_g - r_g * math.cos(ang_g + math.pi * k / 20.0)
                            + 0.0,
                            my_g - r_g * math.sin(ang_g + math.pi * k / 20.0),
                        )
                        for k in range(int(20 * p) + 1)
                    ]
                    if len(arc_p) >= 2:
                        od.line(arc_p, fill=(255, 209, 102, int(115 * p)), width=2)
                for qx, qy in (pa, pb, pc):
                    sx, sy = tx(qx), ty(qy)
                    od.ellipse(
                        [sx - 5, sy - 5, sx + 5, sy + 5],
                        fill=(255, 248, 224, int(230 * p)),
                    )

        # Seeds A & B always luminous from opening frame
        a_ab = smoothstep(u / 0.08)
        for pid, gx in (("A", -0.5), ("B", 0.5)):
            sx, sy = tx(gx), ty(0.0)
            od.ellipse([sx - 18, sy - 18, sx + 18, sy + 18], fill=(255, 209, 102, int(48 * a_ab)))
            od.ellipse(
                [sx - 8, sy - 8, sx + 8, sy + 8],
                fill=(11, 14, 20, int(255 * a_ab)),
                outline=(255, 209, 102, int(255 * a_ab)),
                width=3,
            )
            od.ellipse(
                [sx - 3.5, sy - 3.5, sx + 3.5, sy + 3.5],
                fill=(255, 248, 232, int(255 * a_ab)),
            )
            if u < 0.72:
                la = int(250 * a_ab * (1.0 - smoothstep((u - 0.58) / 0.14)))
                od.text((sx, sy + 20), pid, fill=(255, 209, 102, la), font=f_lbl, anchor="mt")

        # Quiet context HUD
        if u < 0.14:
            draw_hud(
                od,
                "Level 0 · Genesis",
                "Two given points: A = (−1/2, 0), B = (1/2, 0)",
                alpha=smoothstep(u / 0.06),
            )
        elif u < 0.36:
            draw_hud(
                od, "Level 1 · Vesica Piscis", "1 line  ·  2 circles  ·  6 exact points", alpha=1.0
            )
        elif u < 0.69:
            draw_hud(
                od,
                "Level 2 · Fifteen Pairs",
                "10 lines  ·  16 circles  ·  203 exact points",
                alpha=1.0,
            )
        else:
            draw_hud(
                od,
                "Level 2 · Spontaneous φ",
                "50 exact golden sections emerge uninvited",
                alpha=1.0,
            )

        comp = Image.alpha_composite(canvas, ov).convert("RGB")
        if fidx in sample_idxs:
            contact_frames.append((t_s, comp.copy()))
        stdin.write(comp.tobytes())

    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet(contact_frames, contact_path, title=f"Act 1 · Genesis ({dur_s:.1f}s)")
    print(f"Act 1 complete ({n_frames}f, {dur_s:.1f}s) -> {mp4_path}")


if __name__ == "__main__":
    main()
