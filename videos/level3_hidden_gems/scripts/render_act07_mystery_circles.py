"""Act 07 (QHD 1440p): All-3-Circle Miracles (Concentric sqrt(15) Bullseye & Integer {2,2,8})."""

from __future__ import annotations

import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_GALAXY_SCRIPTS = _HERE.parents[1] / "level3_galaxy" / "scripts"
for _p in (_HERE, _GALAXY_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hg_common import (  # noqa: E402
    FPS,
    SEGMENTS_DIR,
    H,
    W,
    clamp01,
    close_ffmpeg_writer,
    contact_indices,
    cue_window,
    draw_hud,
    load_act_timing,
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
    worker_count,
)
from render_sample_g_mystery_circles import _draw_arch_pts  # noqa: E402

from geometor.levels.field_render import _load_font  # noqa: E402

_SPLIT_S = 12.0
_DUR_S = 24.0


def _init_worker(split_s: float, dur_s: float) -> None:
    global _SPLIT_S, _DUR_S
    _SPLIT_S = split_s
    _DUR_S = dur_s


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")
    f_lbl = _load_font(30, bold=True)
    f_sm = _load_font(24, bold=False)

    if t_s < _SPLIT_S:
        u = clamp01(t_s / max(_SPLIT_S, 0.5))
        cx, cy = W * 0.5, H * 0.49
        scale = 68.0 * (1.0 + 0.04 * math.sin(u * math.pi))
        r_in, r_mid, r_out = 1.92953373, 5.80251708, 8.19615242

        for d in range(0, 360, 30):
            ar = math.radians(d)
            od.line(
                [(cx, cy), (cx + math.cos(ar) * 9.8 * scale, cy - math.sin(ar) * 9.8 * scale)],
                fill=(30, 42, 62, 70),
                width=1,
            )

        for rr, col_c, lw in (
            (r_out, (255, 77, 255, 225), 4),
            (r_mid, (192, 132, 252, 225), 4),
            (r_in, (76, 201, 240, 235), 4),
        ):
            rp = rr * scale
            od.ellipse([cx - rp, cy - rp, cx + rp, cy + rp], outline=col_c, width=lw)

        cur_deg = 12.0 + 360.0 * smoothstep(u)
        for deg in range(12, int(cur_deg) + 1, 20):
            ar = math.radians(deg)
            ux, uy = math.cos(ar), -math.sin(ar)
            p0 = (cx + ux * r_in * scale, cy + uy * r_in * scale)
            p1 = (cx + ux * r_mid * scale, cy + uy * r_mid * scale)
            p2 = (cx + ux * r_out * scale, cy + uy * r_out * scale)
            fade = max(0.18, 1.0 - (cur_deg - deg) / 140.0)
            _draw_arch_pts(od, p0, p1, (255, 209, 102, int(115 * fade)), int(14 * fade), 2)
            _draw_arch_pts(od, p1, p2, (247, 127, 0, int(115 * fade)), int(14 * fade), 2)
            od.line([p0, p1], fill=(255, 209, 102, int(125 * fade)), width=3)
            od.line([p1, p2], fill=(247, 127, 0, int(125 * fade)), width=3)

        ar = math.radians(cur_deg)
        ux, uy = math.cos(ar), -math.sin(ar)
        p0 = (cx + ux * r_in * scale, cy + uy * r_in * scale)
        p1 = (cx + ux * r_mid * scale, cy + uy * r_mid * scale)
        p2 = (cx + ux * r_out * scale, cy + uy * r_out * scale)
        od.line(
            [(cx, cy), (cx + ux * 9.8 * scale, cy + uy * 9.8 * scale)],
            fill=(76, 201, 240, 210),
            width=3,
        )
        _draw_arch_pts(od, p0, p1, (255, 218, 118, 250), 42, 5)
        _draw_arch_pts(od, p1, p2, (247, 138, 18, 250), 42, 5)
        od.line([p0, p1], fill=(255, 218, 118, 255), width=8)
        od.line([p1, p2], fill=(247, 138, 18, 255), width=8)
        for qx, qy in ((cx, cy), p0, p1, p2):
            od.ellipse([qx - 8, qy - 8, qx + 8, qy + 8], fill=(255, 248, 224, 255))

        od.text(
            (W * 0.5, 40),
            "center = (−4.098, −1.500)   ·   circles 28766, 28893, 29723",
            fill=(203, 213, 225, 220),
            font=f_sm,
            anchor="mt",
        )
        fade_out = 1.0 - smoothstep((t_s - (_SPLIT_S - 0.8)) / 0.8)
        draw_hud(
            od,
            "All-3-Circle Miracle · Concentric √15 Bullseye",
            "Radial gaps identically √15 and √15/φ  ·  every ray cuts span = √15·φ ≈ 6.267",
            alpha=fade_out,
        )
    else:
        u = clamp01((t_s - _SPLIT_S) / max(_DUR_S - _SPLIT_S, 0.5))
        ox, oy = W * 0.42, H * 0.56
        scale = 76.0

        def tx(xw: float) -> float:
            return ox + xw * scale

        def ty(yw: float) -> float:
            return oy - yw * scale

        od.line([(0, ty(0.0)), (W, ty(0.0))], fill=(42, 57, 79, 160), width=2)
        y_target = -math.sqrt(11.0) / 2.0
        drop_p = smoothstep(u / 0.42)
        y_cur = y_target * drop_p

        for ccx, cr, col_c, rlbl in (
            (-4.5, 2.0, (255, 77, 255, 235), "r = 2"),
            (1.5, 2.0, (192, 132, 252, 235), "r = 2"),
            (4.5, 8.0, (76, 201, 240, 235), "r = 8"),
        ):
            rp = cr * scale
            sx, sy = tx(ccx), ty(0.0)
            od.ellipse(
                [sx - rp, sy - rp, sx + rp, sy + rp],
                fill=(col_c[0], col_c[1], col_c[2], 14),
                outline=col_c,
                width=4,
            )
            od.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=col_c)
            od.text((sx, sy - 24), rlbl, fill=col_c, font=f_lbl, anchor="mb")

        sy_cur = ty(y_cur)
        od.line([(0, sy_cur), (W, sy_cur)], fill=(76, 201, 240, 235), width=4)
        od.text(
            (72, sy_cur + 22),
            f"y = {y_cur:+.4f}" if drop_p < 0.99 else "y = −√11 / 2 ≈ −1.6583",
            fill=(139, 233, 253, 235),
            font=f_lbl,
        )

        x0_c = -4.5 + math.sqrt(max(0.0, 4.0 - y_cur * y_cur))
        x1_c = 1.5 + math.sqrt(max(0.0, 4.0 - y_cur * y_cur))
        x2_c = 4.5 + math.sqrt(max(0.0, 64.0 - y_cur * y_cur))

        if drop_p < 0.98:
            p_a, p_b, p_c = (tx(x0_c), sy_cur), (tx(x1_c), sy_cur), (tx(x2_c), sy_cur)
            od.line([p_a, p_b], fill=(255, 209, 102, 165), width=6)
            od.line([p_b, p_c], fill=(247, 127, 0, 165), width=6)
            for qx, qy in (p_a, p_b, p_c):
                od.ellipse([qx - 8, qy - 8, qx + 8, qy + 8], fill=(248, 249, 250, 240))
            ratio_cur = (x2_c - x1_c) / max(x1_c - x0_c, 1e-6)
            draw_hud(
                od,
                "Integer-Radius {2, 2, 8} Miracle · Orbit 4294",
                f"Lowering slice line…  live ratio = {ratio_cur:.5f}  (target φ = 1.61803)",
                accent=(76, 201, 240),
            )
        else:
            hop_g = smoothstep((u - 0.42) / 0.28) * 3.0
            p1 = clamp01(hop_g)
            p2 = clamp01(hop_g - 1.0)
            p3 = clamp01(hop_g - 2.0)
            p_a, p_b, p_c = (tx(x0_c), sy_cur), (tx(x1_c), sy_cur), (tx(x2_c), sy_cur)
            _draw_arch_pts(
                od, p_a, p_b, (255, 214, 110, 250), 38 if p1 >= 0.99 else 0, 5, -1.0, p1
            )
            if p2 > 0.005:
                _draw_arch_pts(
                    od, p_b, p_c, (247, 138, 18, 250), 38 if p2 >= 0.99 else 0, 5, -1.0, p2
                )
            if p3 > 0.005:
                _draw_arch_pts(
                    od, p_a, p_c, (253, 230, 138, 210), 14 if p3 >= 0.99 else 0, 3, -1.0, p3
                )
            od.line(
                [p_a, (p_a[0] + (p_b[0] - p_a[0]) * p1, sy_cur)],
                fill=(255, 214, 110, 255),
                width=10,
            )
            if p2 > 0.005:
                od.line(
                    [p_b, (p_b[0] + (p_c[0] - p_b[0]) * p2, sy_cur)],
                    fill=(247, 138, 18, 255),
                    width=10,
                )
            for qx, qy in (p_a, p_b, p_c):
                od.ellipse([qx - 10, qy - 10, qx + 10, qy + 10], fill=(255, 248, 224, 255))
            r1 = 0.5 * (p_b[0] - p_a[0])
            r2 = 0.5 * (p_c[0] - p_b[0])
            r3 = 0.5 * (p_c[0] - p_a[0])
            if p1 > 0.65:
                la = int(245 * clamp01((p1 - 0.65) / 0.35))
                od.text(
                    (0.5 * (p_a[0] + p_b[0]), sy_cur - r1 - 24),
                    "6",
                    fill=(255, 214, 110, la),
                    font=f_lbl,
                    anchor="mb",
                )
            if p2 > 0.65:
                la = int(245 * clamp01((p2 - 0.65) / 0.35))
                od.text(
                    (0.5 * (p_b[0] + p_c[0]), sy_cur - r2 - 24),
                    "6φ ≈ 9.708",
                    fill=(251, 146, 60, la),
                    font=f_lbl,
                    anchor="mb",
                )
            if p3 > 0.65:
                la = int(245 * clamp01((p3 - 0.65) / 0.35))
                od.text(
                    (0.5 * (p_a[0] + p_c[0]), sy_cur - r3 - 26),
                    "total = 6φ² ≈ 15.708",
                    fill=(253, 230, 138, la),
                    font=f_lbl,
                    anchor="mb",
                )
            draw_hud(
                od,
                "Exact Golden Lock  ·  6 : 6φ : 6φ²",
                "Largest all-3-circle section in Level 3  ·  pure integer radii 2, 2, 8",
                accent=(255, 209, 102),
                alpha=smoothstep((_DUR_S - t_s) / 0.7),
            )

    return canvas.tobytes()


def main() -> None:
    """Render Act 07 (All-3-Circle Miracles) aligned to timeline.json."""
    t0 = time.perf_counter()
    act = load_act_timing("mystery_circles")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_07_mystery_circles_contact.png"

    c_int = cue_window(act, "INTEGER_LOCK", dur * 0.50, dur)
    split_s = c_int[0]

    c_idxs = contact_indices(n_frames)
    c_frames: list[tuple[float, Image.Image]] = []
    proc, stdin = open_ffmpeg_writer(mp4_path)
    with Pool(processes=worker_count(8), initializer=_init_worker, initargs=(split_s, dur)) as pool:
        for fidx, raw in enumerate(pool.imap(_render_frame, range(n_frames), chunksize=6)):
            stdin.write(raw)
            if fidx in c_idxs:
                c_frames.append((fidx / FPS, Image.frombytes("RGB", (W, H), raw)))
    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(c_frames, sheet_path)
    print(f"Act 07 done ({n_frames}f) in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
