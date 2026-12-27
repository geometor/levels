"""Act 7: Coda — Galactic retreat to r=120, return to seeds A and B (2560x1440)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from qhd_common import (  # noqa: E402
    ASPECT,
    FPS,
    RANGES_JSON,
    SEGMENTS_DIR,
    H,
    W,
    close_ffmpeg_writer,
    draw_hud,
    load_act_timing,
    log_lerp,
    open_ffmpeg_writer,
    save_contact_sheet,
    smoothstep,
)

from geometor.levels.field_render import _load_font  # noqa: E402


def main() -> None:
    """Render Act 7 coda directly to native 2560x1440 MP4."""
    act = load_act_timing("coda")
    n_frames = int(act["n_frames"])
    dur_s = float(act["duration_sec"])
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    contact_path = SEGMENTS_DIR / "act_07_contact.png"

    pr = json.loads(RANGES_JSON.read_text(encoding="utf-8"))
    top = [r for r in pr.get("top_ranges", []) if int(r["k_segments"]) >= 13]
    segs_13: list[tuple[float, float, float, float]] = []
    segs_14: list[tuple[float, float, float, float]] = []
    for item in top:
        x0, y0 = float(item["xy_start"][0]), float(item["xy_start"][1])
        x1, y1 = float(item["xy_end"][0]), float(item["xy_end"][1])
        dst = segs_14 if int(item["k_segments"]) == 14 else segs_13
        for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            dst.append((fx * x0, fy * y0, fx * x1, fy * y1))

    f_lbl = _load_font(34, bold=True)
    proc, stdin = open_ffmpeg_writer(mp4_path)
    sample_idxs = {int(n_frames * f) for f in (0.08, 0.25, 0.44, 0.62, 0.80, 0.94)}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(n_frames):
        u = fidx / max(1, n_frames - 1)
        t_s = fidx / FPS

        if u < 0.55:
            half_y = log_lerp(20.0, 72.0, smoothstep(u / 0.55))
        else:
            half_y = log_lerp(72.0, 1.15, smoothstep((u - 0.55) / 0.45))
        half_x = half_y * ASPECT
        scale = W / (2.0 * half_x)

        def tx(xw: float) -> float:
            return W / 2.0 + xw * scale

        def ty(yw: float) -> float:
            return H / 2.0 - yw * scale

        canvas = Image.new("RGBA", (W, H), (5, 7, 12, 255))
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        # Constellation beams drift into the dark
        beam_fade = 1.0 - smoothstep((u - 0.52) / 0.22)
        if beam_fade > 0.02:
            for x0, y0, x1, y1 in segs_13:
                od.line(
                    [(tx(x0), ty(y0)), (tx(x1), ty(y1))],
                    fill=(76, 201, 240, int(195 * beam_fade)), width=3,
                )
            for x0, y0, x1, y1 in segs_14:
                od.line(
                    [(tx(x0), ty(y0)), (tx(x1), ty(y1))],
                    fill=(255, 232, 160, int(245 * beam_fade)), width=6,
                )

        # Soft concentric horizon ring at r = 29.23
        if beam_fade > 0.05 and half_y > 10.0:
            rr = 29.2254 * scale
            if rr < 15000:
                od.ellipse(
                    [W / 2 - rr, H / 2 - rr, W / 2 + rr, H / 2 + rr],
                    outline=(255, 209, 102, int(90 * beam_fade)), width=2,
                )

        # Two lone seed points A and B remain glowing in the obsidian void
        a_ab = smoothstep((u - 0.62) / 0.20)
        if a_ab > 0.01:
            for pid, gx in (("A", -0.5), ("B", 0.5)):
                sx, sy = tx(gx), ty(0.0)
                od.ellipse(
                    [sx - 20, sy - 20, sx + 20, sy + 20],
                    fill=(255, 209, 102, int(52 * a_ab)),
                )
                od.ellipse(
                    [sx - 9, sy - 9, sx + 9, sy + 9],
                    fill=(11, 14, 20, int(255 * a_ab)),
                    outline=(255, 209, 102, int(255 * a_ab)),
                    width=3,
                )
                od.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(255, 248, 232, int(255 * a_ab)))
                od.text(
                    (sx, sy + 22),
                    pid,
                    fill=(255, 209, 102, int(240 * a_ab)),
                    font=f_lbl,
                    anchor="mt",
                )

        if u < 0.54:
            draw_hud(
                od,
                "Deep Field Reach",
                "Outer k=13 wings reach r ≈ 108  ·  golden sections reach r = 2,246,351",
                accent=(76, 201, 240),
            )
        else:
            draw_hud(
                od,
                "Two Seeds in the Void",
                "GEOMETOR · Level 3 Complete  ·  46,534,968 exact golden sections",
                alpha=1.0 - 0.85 * smoothstep((u - 0.90) / 0.10),
                accent=(255, 209, 102),
            )

        comp = Image.alpha_composite(canvas, ov).convert("RGB")
        if fidx in sample_idxs:
            contact_frames.append((t_s, comp.copy()))
        stdin.write(comp.tobytes())

    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet(contact_frames, contact_path, title=f"Act 7 · Coda ({dur_s:.1f}s)")
    print(f"Act 7 complete ({n_frames}f, {dur_s:.1f}s) -> {mp4_path}")


if __name__ == "__main__":
    main()
