"""Sample L (24s 1440p): Beyond Phi — L2 vs L3 Proportional Spectrum & Near-Misses."""

from __future__ import annotations

import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from discovery_qhd_common import (  # noqa: E402
    FPS,
    SAMPLES_DIR,
    H,
    W,
    draw_hud,
    encode_frames_with_audio,
    smoothstep,
    synth_harmonic_audio,
)

from geometor.levels.field_render import _load_font  # noqa: E402

DURATION_S = 24.0
N_FRAMES = int(FPS * DURATION_S)

# Exact verified rows from docsrc/log/26.361-040000 & export_l3_discoveries_svgs.py
_ROWS: list[tuple[str, int, int, str, tuple[int, int, int]]] = [
    ("Octave 2:1", 120, 21499, "k=7", (56, 189, 248)),
    ("Vesica √3", 110, 13509, "k=6", (76, 201, 240)),
    ("Fifth 3:2", 36, 8812, "k=4", (56, 189, 248)),
    ("Dodecagon 2+√3", 108, 8650, "k=5", (76, 201, 240)),
    ("Golden φ", 34, 5854, "k=8*", (255, 209, 102)),
    ("Bronze (3+√13)/2", 48, 3816, "k=6", (245, 158, 11)),
    ("√6 (√2·√3)", 8, 3781, "k=5", (167, 139, 250)),
    ("Fourth 4:3", 8, 3548, "k=5", (56, 189, 248)),
    ("Copper φ³", 10, 3158, "k=5", (245, 158, 11)),
    ("Double-Sq √5", 18, 2988, "k=5", (167, 139, 250)),
    ("Octagon √2", 8, 2785, "k=6", (167, 139, 250)),
    ("Silver 1+√2", 8, 2535, "k=5", (245, 158, 11)),
    ("Major Third 5:4", 4, 2463, "k=4", (56, 189, 248)),
    ("√7", 0, 371, "k=4", (192, 132, 252)),
    ("√15 (√3·√5)", 0, 278, "k=3", (192, 132, 252)),
    ("17-gon (1+√17)/2", 0, 53, "k=4", (0, 245, 212)),
    ("NULL: Plastic ρ", 0, 6, "k=3", (100, 116, 139)),
    ("NULL: Supergold ψ", 0, 3, "k=3", (100, 116, 139)),
    ("NULL: π/2", 0, 2, "k=3", (100, 116, 139)),
]

_CARDS: list[tuple[float, tuple[int, int, int], str, list[str]]] = [
    (
        13.2,
        (255, 209, 102),
        "Classical \"Impossibles\" — Near-Misses",
        [
            "Heptagon 360°/7 = 51.428571°",
            "  L3 line: 51.426895° (6.04 arcsec!)",
            "π = 3.14159265 → r = 3.141743 (0.0048%)",
            "√π = 1.772454  → r = 1.773368 (0.052%)",
            "2·sin(π/7)     → r = 0.867497 (0.031%)",
        ],
    ),
    (
        15.6,
        (0, 245, 212),
        "Gauss 17-Gon Prime Enters Level 3",
        [
            "22 exact Level-3 circles have radius √17",
            "53 exact (1+√17)/2 sections on x-axis",
            "Null noise floor is only 2–6 hits (10× below!)",
            "Depth-1 √17 opens the Fermat-prime tower",
        ],
    ),
    (
        18.2,
        (245, 158, 11),
        "Why φ Still Reigns in Ladder Depth",
        [
            "Bronze (3,816) beats Silver (2,535) in L2 & L3",
            "√3 (13,509) & 2+√3 (8,650) top raw x-axis",
            "Yet only φ satisfies φⁿ = φⁿ⁻¹ + φⁿ⁻²",
            "Global peak: φ hits k = 14 (L₇ = 29)!",
        ],
    ),
]


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")

    f_title = _load_font(42, bold=True)
    f_sub = _load_font(22, bold=False)
    f_lbl = _load_font(22, bold=True)
    f_val = _load_font(20, bold=True)
    f_c_t = _load_font(25, bold=True)
    f_c_b = _load_font(21, bold=False)

    # Header
    ha = smoothstep(t_s / 0.8)
    od.text(
        (W * 0.5, 42),
        "Beyond Phi · Level 2 → Level 3 Proportional Spectrum",
        fill=(248, 249, 250, int(250 * ha)),
        font=f_title,
        anchor="mt",
    )
    od.text(
        (W * 0.5, 96),
        "Exact hits (tol = 1e-12): all 10 L2 lines (pink) vs. L3 x-axis (|x| ≤ 3, 20,771 pts)",
        fill=(148, 163, 184, int(240 * ha)),
        font=f_sub,
        anchor="mt",
    )

    # Left chart frame & Right callouts frame
    od.rounded_rectangle(
        [48, 146, 1608, 1264], radius=14, fill=(9, 13, 22, 245), outline=(30, 41, 59, 255), width=2
    )
    od.rounded_rectangle(
        [1642, 146, 2512, 1264],
        radius=14,
        fill=(9, 13, 22, 245),
        outline=(30, 41, 59, 255),
        width=2,
    )
    od.text(
        (82, 168), "I. Exact Sections (log₁₀): Level 2 vs. Level 3 x-axis",
        fill=(255, 209, 102, 245), font=f_c_t,
    )
    od.text(
        (1676, 168), "II. Near-Misses & Exact Surprises",
        fill=(255, 209, 102, 245), font=f_c_t,
    )

    # Bars animate sequentially over t = 0.8 .. 13.5s
    bx0 = 376.0
    bw_max = 930.0
    max_log = math.log10(25000.0)
    for idx, (lbl, c2, c3, mk, col) in enumerate(_ROWS):
        yy = 218.0 + idx * 52.5
        if idx == 16:
            od.line([(82, yy - 12), (1574, yy - 12)], fill=(71, 85, 105, 190), width=2)
        rp = smoothstep((t_s - (0.8 + idx * 0.56)) / 1.15)
        od.text(
            (bx0 - 18, yy + 16), lbl, fill=(226, 232, 240, int(245 * max(0.3, rp))),
            font=f_lbl, anchor="rm",
        )
        od.rounded_rectangle([bx0, yy, bx0 + bw_max, yy + 32], radius=5, fill=(17, 24, 39, 255))
        if rp > 0.01:
            w3 = max(8.0, (math.log10(c3 + 1.0) / max_log) * bw_max) * rp
            od.rounded_rectangle(
                [bx0, yy, bx0 + w3, yy + 20], radius=4, fill=(*col, 230)
            )
            if c2 > 0:
                w2 = (math.log10(c2 + 1.0) / max_log) * bw_max * rp
                od.rounded_rectangle(
                    [bx0, yy + 22, bx0 + w2, yy + 31], radius=3, fill=(255, 77, 255, 220)
                )
            od.text(
                (bx0 + bw_max + 18, yy + 15),
                f"{c3:,} ({mk})",
                fill=(*col, int(250 * rp)),
                font=f_val,
                anchor="lm",
            )
            od.text(
                (bx0 + bw_max + 168, yy + 15),
                f"L2:{c2}",
                fill=(255, 122, 255, int(230 * rp)),
                font=f_val,
                anchor="lm",
            )

    # Right callout cards glide in cleanly
    y_cur = 224.0
    for t0_c, acc, ctitle, lines_c in _CARDS:
        cp = smoothstep((t_s - t0_c) / 1.1)
        ch = 74 + 44 * len(lines_c)
        if cp > 0.02:
            dy_slide = (1.0 - cp) * 28.0
            y0 = y_cur + dy_slide
            od.rounded_rectangle(
                [1676, y0, 2478, y0 + ch],
                radius=12,
                fill=(13, 19, 33, int(245 * cp)),
                outline=(*acc, int(190 * cp)),
                width=2,
            )
            od.text(
                (1706, y0 + 22), ctitle, fill=(*acc, int(255 * cp)), font=f_c_t
            )
            for li, ln_txt in enumerate(lines_c):
                od.text(
                    (1706, y0 + 66 + li * 42),
                    ln_txt,
                    fill=(216, 224, 236, int(245 * cp)),
                    font=f_c_b,
                )
        y_cur += ch + 30

    if t_s < 6.0:
        draw_hud(
            od,
            "Proportional Spectrum · Musical & Hexagonal Foundations",
            "Octave 2:1 (21,499) and √3 (13,509) tower along the x-axis",
            accent=(76, 201, 240),
        )
    elif t_s < 13.0:
        draw_hud(
            od,
            "Metallic Means, Radicals & Gauss 17-Gon",
            "Bronze (3,816) beats Silver (2,535)  ·  53 exact 17-gon vs. 2–6 null floor",
            accent=(0, 245, 212),
        )
    else:
        draw_hud(
            od,
            "Near-Misses & Why φ Still Reigns",
            "6.04 arcsec heptagon line  ·  0.0048% π circle  ·  φ hits k = 14 globally",
            accent=(255, 209, 102),
        )

    return canvas.tobytes()


def main() -> None:
    """Render Sample L (Beyond Phi Proportional Spectrum 1440p)."""
    t0 = time.perf_counter()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    mp4 = SAMPLES_DIR / "sample_l_beyond_phi_1440p.mp4"
    wav = SAMPLES_DIR / "sample_l_beyond_phi_audio.wav"
    sheet = SAMPLES_DIR / "sample_l_beyond_phi_contact.png"

    chimes = [
        (0.8, 293.66, 0.10), (3.8, 369.99, 0.10), (6.8, 440.00, 0.11),
        (9.8, 523.25, 0.11), (13.4, 587.33, 0.11), (15.8, 659.25, 0.11),
        (18.4, 783.99, 0.12),
    ]
    synth_harmonic_audio(wav, DURATION_S, 55.00, chimes)
    n_workers = min(8, len(os.sched_getaffinity(0)))
    c_idxs = {60, 180, 300, 420, 540, 660}
    with Pool(processes=n_workers) as pool:
        encode_frames_with_audio(
            mp4, wav, sheet,
            lambda: pool.imap(_render_frame, range(N_FRAMES), chunksize=6),
            N_FRAMES, c_idxs,
        )
    print(f"Beyond Phi vignette done in {time.perf_counter() - t0:.1f}s -> {mp4}")


if __name__ == "__main__":
    main()
