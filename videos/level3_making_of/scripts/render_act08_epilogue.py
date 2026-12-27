"""Render Act 8 (epilogue_reproducibility) — Scorecard, Level 4 horizon, glowing Vesica coda."""

from __future__ import annotations

import math
import multiprocessing as mp
import sys
from pathlib import Path

from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from mo_common import (  # noqa: E402
    CYAN,
    GOLD,
    MAGENTA,
    SEGMENTS_DIR,
    SLATE,
    TEAL,
    VIOLET,
    WHITE,
    H,
    W,
    clamp01,
    close_ffmpeg_writer,
    contact_indices,
    cue_window,
    draw_hud,
    draw_stat_card,
    load_act_timing,
    new_canvas,
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
    worker_count,
)

from geometor.levels.field_render import _load_font  # noqa: E402

_CFG: dict[str, object] = {}


def _render_frame(idx: int) -> tuple[int, bytes]:
    n_frames = int(_CFG["n_frames"])
    dur = float(_CFG["dur"])
    t = idx / 30.0
    c1s, c1e = _CFG["c1"]
    c2s, _c2e = _CFG["c2"]

    im = new_canvas()
    if t < c2s:
        u = clamp01((t - c1s) / max(0.5, c1e - c1s))
        draw_hud(
            im,
            "ACT VIII  ·  REPRODUCIBILITY SCORECARD",
            "A Template for Exact Symbolic Discovery at Scale",
            "Every number proven · Every point traceable · Every archive reproducible",
            "ACT 8 / 8",
            progress=t / dur,
        )
        tiles = [
            ("CERTIFIED GOLDEN SECTIONS", "46,534,968", "D₂-expanded exact total", GOLD),
            ("SYMPY FALSE POSITIVES", "0", "Across all 4,449 orbits", TEAL),
            ("TIER B PROVENANCE", "148 MB", "10,694,683 exact points", CYAN),
            ("TANGENT ROOFLINES", "5,647,366", "α = arcsin(φ⁻³) = 13.655°", VIOLET),
            ("CLOUD COMPUTE COST", "240.73 h", "34× faster than naive SymPy", MAGENTA),
            ("SYMBOLIC TRACEABILITY", "100%", "Lazy reconstruction to A, B", WHITE),
        ]
        cw, ch = 768, 300
        for ti, (lbl, val, det, col) in enumerate(tiles):
            r, c = divmod(ti, 3)
            x0 = 72 + c * (cw + 46)
            y0 = 240 + r * (ch + 52)
            a = smoothstep((u - ti * 0.08) / 0.28)
            draw_stat_card(im, (x0, y0, x0 + cw, y0 + ch), lbl, val, det, col, 78, a)

        draw_stat_card(
            im,
            (72, 1004, 2488, 1294),
            "OPEN REPRODUCIBLE PIPELINE",
            "Symmetry Folding  →  C99 Screen  →  mp60 Escalation  →  "
            "SymPy Proof  →  Tier B .npz",
            "Zero approximations traded for speed. "
            "Designed to share with mathematicians and explorers alike.",
            GOLD,
            44,
        )
    else:
        u = clamp01((t - c2s) / max(0.5, dur - c2s))
        # Serene glowing magenta Level-1 Vesica closing shot
        im = Image.new("RGB", (W, H), (4, 6, 11))
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        pulse = 0.85 + 0.15 * math.sin(u * math.pi * 2.0)
        cx, cy = W * 0.5, 620.0
        r = 250.0
        a_x, b_x = cx - r * 0.5, cx + r * 0.5
        # Soft glow rings
        for gw, ga in ((28, 18), (16, 36), (8, 72), (4, 220)):
            col = (255, 77, 255, int(ga * pulse))
            od.ellipse([a_x - r, cy - r, a_x + r, cy + r], outline=col, width=gw)
            od.ellipse([b_x - r, cy - r, b_x + r, cy + r], outline=col, width=gw)
        # Subtle axis line
        od.line([(cx - 640, cy), (cx + 640, cy)], fill=(76, 201, 240, 120), width=2)
        # Seeds A, B
        for px, lbl in ((a_x, "A"), (b_x, "B")):
            od.ellipse(
                [px - 10, cy - 10, px + 10, cy + 10],
                fill=(*GOLD, 255),
                outline=(*WHITE, 255),
                width=2,
            )
            od.text((px - 10, cy + 20), lbl, fill=(*GOLD, 255), font=_load_font(26, bold=True))

        # Level 4 horizon & Trilogy credits
        ta = smoothstep(u / 0.25)
        f_h = _load_font(24, bold=True)
        f_t = _load_font(56, bold=True)
        f_sub = _load_font(28, bold=False)
        f_cred = _load_font(24, bold=True)

        l4 = "AHEAD:  LEVEL 4  (~10¹⁸ INTERSECTIONS)   ·   YET EVERYTHING BEGAN RIGHT HERE"
        w_l4 = od.textbbox((0, 0), l4, font=f_h)[2]
        od.text((cx - w_l4 * 0.5, 160), l4, fill=(*CYAN, int(235 * ta)), font=f_h)

        title = "GEOMETOR  ·  THE LEVEL 3 TRILOGY"
        w_t = od.textbbox((0, 0), title, font=f_t)[2]
        od.text((cx - w_t * 0.5, 974), title, fill=(*WHITE, int(255 * ta)), font=f_t)

        tri = (
            "Part I: Level 3 Galaxy   ·   Part II: Hidden Gems   ·   Part III: Making Of Level 3"
        )
        w_tr = od.textbbox((0, 0), tri, font=f_sub)[2]
        od.text((cx - w_tr * 0.5, 1068), tri, fill=(*GOLD, int(245 * ta)), font=f_sub)

        cr = "geometor.com   ·   Following Joel David Hamkins's Iterative Euclidean Hierarchy"
        w_cr = od.textbbox((0, 0), cr, font=f_cred)[2]
        od.text((cx - w_cr * 0.5, 1146), cr, fill=(*SLATE, int(230 * ta)), font=f_cred)

        im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")

    # Gentle fade-out at very end
    tail_left = n_frames - 1 - idx
    if tail_left < 45:
        im = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), im, max(0.0, tail_left / 45.0))
    return idx, im.tobytes()


def main() -> None:
    """Render Act 8 QHD segment and 6-frame contact sheet."""
    act = load_act_timing("epilogue_reproducibility")
    n_frames = int(act["n_frames"])
    dur = float(act["duration_sec"])
    c1 = cue_window(act, "SCORECARD_METHOD", 0.6, dur * 0.52)
    c2 = cue_window(act, "LEVEL4_AND_VESICA", c1[1], dur)
    _CFG.update({"n_frames": n_frames, "dur": dur, "c1": c1, "c2": c2})

    out_mp4 = SEGMENTS_DIR / "act_08_epilogue.mp4"
    contact_png = SEGMENTS_DIR / "act_08_epilogue_contact.png"
    pick = contact_indices(n_frames)
    cframes: list[tuple[float, Image.Image]] = []

    proc, stdin = open_ffmpeg_writer(out_mp4)
    try:
        with mp.Pool(worker_count(8)) as pool:
            for idx, buf in pool.imap(_render_frame, range(n_frames), chunksize=8):
                stdin.write(buf)
                if idx in pick:
                    cframes.append((idx / 30.0, Image.frombytes("RGB", (W, H), buf)))
    finally:
        close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(cframes, contact_png)
    print(f"Rendered {out_mp4.name} ({n_frames} frames, {dur:.2f}s) -> {contact_png.name}")


if __name__ == "__main__":
    main()
