"""Render Act 1 (the_spark) — Hamkins lecture, L0→L2 exact goldens, and the Level 3 cliff."""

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
    MUTED,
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
    draw_plate_framed,
    draw_stat_card,
    load_act_timing,
    load_plate,
    new_canvas,
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
    worker_count,
)

from geometor.levels.field_render import _load_font  # noqa: E402

_CFG: dict[str, object] = {}


def _draw_vesica(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, p_prog: float) -> None:
    """Draw animated Level-0 seeds A, B and Level-1 Vesica circles."""
    a_x, a_y = cx - r * 0.5, cy
    b_x, b_y = cx + r * 0.5, cy
    # Infinite axis line
    if p_prog > 0.08:
        lf = smoothstep((p_prog - 0.08) / 0.25)
        hw = r * 2.15 * lf
        d.line([(cx - hw, cy), (cx + hw, cy)], fill=(76, 201, 240), width=3)
    # Two circles
    if p_prog > 0.18:
        cf = smoothstep((p_prog - 0.18) / 0.55)
        ang_end = -90.0 + 360.0 * cf
        d.arc([a_x - r, a_y - r, a_x + r, a_y + r], start=-90, end=ang_end, fill=MAGENTA, width=5)
        d.arc([b_x - r, b_y - r, b_x + r, b_y + r], start=-90, end=ang_end, fill=MAGENTA, width=5)
    # Intersection points at L1
    if p_prog > 0.68:
        pf = smoothstep((p_prog - 0.68) / 0.25)
        dy = r * math.sqrt(3.0) * 0.5
        rad = int(6 + 4 * pf)
        for px, py, col in (
            (cx, cy - dy, CYAN),
            (cx, cy + dy, CYAN),
            (cx - 1.5 * r, cy, CYAN),
            (cx + 1.5 * r, cy, CYAN),
        ):
            d.ellipse([px - rad, py - rad, px + rad, py + rad], fill=col)
    # Seeds A, B
    f_lbl = _load_font(26, bold=True)
    for px, py, lbl in ((a_x, a_y, "A"), (b_x, b_y, "B")):
        d.ellipse([px - 10, py - 10, px + 10, py + 10], fill=GOLD, outline=WHITE, width=2)
        d.text((px - 10, py + 16), lbl, fill=GOLD, font=f_lbl)


def _draw_growth_staircase(im: Image.Image, box: tuple[int, int, int, int], prog: float) -> None:
    """Draw animated log10 staircase of Hamkins iterative Euclidean levels L0→L3."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=16,
        fill=(9, 13, 22, 238),
        outline=(55, 76, 110, 200),
        width=2,
    )
    od.text(
        (x0 + 36, y0 + 26),
        "HAMKINS ITERATIVE EUCLIDEAN HIERARCHY  (LOG₁₀ POINTS)",
        fill=CYAN,
        font=_load_font(22, bold=True),
    )

    gx0, gy0, gx1, gy1 = x0 + 110, y0 + 110, x1 - 60, y1 - 110
    od.line([(gx0, gy1), (gx1, gy1)], fill=(90, 110, 145, 220), width=2)
    od.line([(gx0, gy0), (gx0, gy1)], fill=(90, 110, 145, 220), width=2)
    max_log = 10.0
    f_ax = _load_font(20, bold=False)
    for lv in (0, 2, 4, 6, 8, 10):
        yy = gy1 - (lv / max_log) * (gy1 - gy0)
        od.line([(gx0, yy), (gx1, yy)], fill=(28, 38, 58, 180), width=1)
        lbl = f"10^{lv}" if lv > 0 else "1"
        od.text((gx0 - 68, yy - 12), lbl, fill=MUTED, font=f_ax)

    levels = [
        ("L0", "Seeds A, B", 2, math.log10(2), GOLD, 0.08),
        ("L1", "Vesica", 6, math.log10(6), MAGENTA, 0.25),
        ("L2", "203 points", 203, math.log10(203), VIOLET, 0.45),
        ("L3", "~1.72 billion", 1_720_000_000, math.log10(1.72e9), CYAN, 0.65),
    ]
    bw = 170
    gap = (gx1 - gx0 - 4 * bw) / 5.0
    f_lv = _load_font(30, bold=True)
    f_val = _load_font(24, bold=True)
    f_sub = _load_font(20, bold=False)

    for idx, (tag, desc, _val, lg, col, t0) in enumerate(levels):
        u = smoothstep((prog - t0) / 0.22)
        bx0 = gx0 + gap + idx * (bw + gap)
        bx1 = bx0 + bw
        bh = max(4.0, (lg / max_log) * (gy1 - gy0) * u)
        by0 = gy1 - bh
        if u > 0.01:
            od.rounded_rectangle(
                [bx0, by0, bx1, gy1],
                radius=8,
                fill=(*col, int(215 * u)),
                outline=(*WHITE, int(140 * u)),
                width=2,
            )
            num_txt = {"L0": "2", "L1": "6", "L2": "203", "L3": "~1.72B"}[tag]
            tw = od.textbbox((0, 0), num_txt, font=f_val)[2]
            od.text(
                (bx0 + (bw - tw) * 0.5, by0 - 38), num_txt, fill=(*col, int(255 * u)), font=f_val
            )
        tw_l = od.textbbox((0, 0), tag, font=f_lv)[2]
        od.text((bx0 + (bw - tw_l) * 0.5, gy1 + 16), tag, fill=WHITE, font=f_lv)
        tw_s = od.textbbox((0, 0), desc, font=f_sub)[2]
        od.text((bx0 + (bw - tw_s) * 0.5, gy1 + 54), desc, fill=SLATE, font=f_sub)

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _render_frame(idx: int) -> tuple[int, bytes]:
    dur = float(_CFG["dur"])
    t = idx / 30.0
    c1s, c1e = _CFG["c1"]
    c2s, c2e = _CFG["c2"]
    c3s, c3e = _CFG["c3"]

    im = new_canvas()

    if t < c2s:
        u = clamp01((t - c1s) / max(0.5, c1e - c1s))
        fade_out = 1.0 - smoothstep((t - (c2s - 0.6)) / 0.6)
        draw_hud(
            im,
            "ACT I  ·  THE SPARK",
            "Two Points, Two Circles, One Explosive Hierarchy",
            "Joel David Hamkins · Oxford Lecture on Iterative Euclidean Constructions",
            "ACT 1 / 8",
            progress=t / dur,
        )
        d = ImageDraw.Draw(im)
        # Left card: live Vesica construction
        d.rounded_rectangle(
            [72, 210, 1020, 1180], radius=16, fill=(8, 12, 20), outline=(60, 78, 114), width=2
        )
        d.text(
            (108, 240),
            "LEVEL 0 → LEVEL 1: THE VESICA",
            fill=MAGENTA,
            font=_load_font(22, bold=True),
        )
        _draw_vesica(d, 546, 690, 225, u)
        d.text(
            (108, 1106),
            "Every construction begins from unit segment AB and circles (A,B), (B,A).",
            fill=SLATE,
            font=_load_font(21),
        )
        # Right card: growth staircase
        _draw_growth_staircase(im, (1076, 210, 2488, 1180), u)
        # Bottom citation pill
        draw_stat_card(
            im,
            (72, 1216, 2488, 1344),
            "OXFORD LECTURE BENCHMARK",
            "2  →  6  →  203  →  ~1,720,000,000  POINTS",
            "Measured per-line incidences in Level 3: 1,183,443,034  (mean 67,387 points / line)",
            CYAN,
            value_size=40,
            alpha=fade_out,
        )
    elif t < c3s:
        u = clamp01((t - c2s) / max(0.5, c2e - c2s))
        fade = smoothstep((t - c2s) / 0.5)
        draw_hud(
            im,
            "ACT I  ·  LEVEL 2 DISCOVERY",
            "Fifty Exact Golden Sections Hidden Inside 203 Points",
            "Exact symbolic SymPy verification inside GEOMETOR before crossing into Level 3",
            "ACT 1 / 8",
            progress=t / dur,
        )
        p_l2 = load_plate("level2_all_goldens.png")
        draw_plate_framed(
            im,
            p_l2,
            (72, 200, 1730, 1330),
            zoom=1.0 + 0.08 * smoothstep(u),
            caption=(
                "Level 2 complete construction — all 50 exact golden sections traced symbolically"
            ),
            border_rgb=GOLD,
            alpha=fade,
        )
        draw_stat_card(
            im,
            (1780, 220, 2488, 410),
            "TOTAL EXACT GOLDENS (L2)",
            "50",
            "All SymPy zero-tested",
            GOLD,
            74,
            fade,
        )
        draw_stat_card(
            im,
            (1780, 446, 2488, 636),
            "EXPLICIT L2 SECTIONS",
            "34",
            "Direct intersection triples",
            TEAL,
            74,
            fade,
        )
        draw_stat_card(
            im,
            (1780, 672, 2488, 862),
            "LONGEST MONOTONIC RANGE",
            "k = 3",
            "k_max(0)=0 · k_max(1)=0 · k_max(2)=3",
            VIOLET,
            74,
            fade,
        )
        draw_stat_card(
            im,
            (1780, 898, 2488, 1106),
            "L2 → L3 JUMP FACTOR",
            "~8.5M×",
            "From 203 points to ~1.72B intersections",
            CYAN,
            66,
            fade,
        )
        draw_stat_card(
            im,
            (1780, 1142, 2488, 1330),
            "CORE PRINCIPLE",
            "0 Approximations",
            "Every reported section must prove exact.",
            MAGENTA,
            48,
            fade,
        )
    else:
        u = clamp01((t - c3s) / max(0.5, dur - c3s))
        fade = smoothstep((t - c3s) / 0.55)
        draw_hud(
            im,
            "ACT I  ·  THE QUESTION",
            "Crossing Into Level 3 Without Losing Exact Truth",
            "17,562 lines  ·  32,719 circles  ·  50,281 unique Euclidean structures",
            "ACT 1 / 8",
            progress=t / dur,
        )
        p_tot = load_plate("l3_wonders/l3_totality_structures.png")
        draw_plate_framed(
            im,
            p_tot,
            (72, 190, 2488, 1338),
            zoom=1.02 + 0.14 * smoothstep(u),
            caption=(
                "Level 3 complete structure universe — "
                "50,281 unique lines & circles generated from 203 L2 points"
            ),
            border_rgb=CYAN,
            mode="cover",
            alpha=fade,
        )
        # Central question card
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        qa = smoothstep((t - (c3s + 0.6)) / 0.8)
        od.rounded_rectangle(
            [420, 520, 2140, 910],
            radius=22,
            fill=(6, 10, 18, int(228 * qa)),
            outline=(*GOLD, int(220 * qa)),
            width=3,
        )
        f_q = _load_font(54, bold=True)
        f_s = _load_font(30, bold=False)
        q1 = "How do you search 1.72 billion intersections"
        q2 = "with ZERO approximations?"
        w1 = od.textbbox((0, 0), q1, font=f_q)[2]
        w2 = od.textbbox((0, 0), q2, font=f_q)[2]
        od.text((1280 - w1 * 0.5, 598), q1, fill=(*WHITE, int(255 * qa)), font=f_q)
        od.text((1280 - w2 * 0.5, 678), q2, fill=(*GOLD, int(255 * qa)), font=f_q)
        sub = "Decouple geometry from algebra.  Fold by symmetry.  Prove every survivor."
        ws = od.textbbox((0, 0), sub, font=f_s)[2]
        od.text((1280 - ws * 0.5, 796), sub, fill=(*CYAN, int(245 * qa)), font=f_s)
        im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))

    # Gentle fade-in on very first frames
    if idx < 18:
        im = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), im, idx / 18.0)
    return idx, im.tobytes()


def main() -> None:
    """Render Act 1 QHD segment and 6-frame contact sheet."""
    act = load_act_timing("the_spark")
    n_frames = int(act["n_frames"])
    dur = float(act["duration_sec"])
    c1 = cue_window(act, "HAMKINS_LECTURE", 1.2, dur * 0.45)
    c2 = cue_window(act, "L0_TO_L2_GOLDENS", c1[1], dur * 0.72)
    c3 = cue_window(act, "THE_QUESTION", c2[1], dur)
    _CFG.update({"n_frames": n_frames, "dur": dur, "c1": c1, "c2": c2, "c3": c3})

    out_mp4 = SEGMENTS_DIR / "act_01_the_spark.mp4"
    contact_png = SEGMENTS_DIR / "act_01_the_spark_contact.png"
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
