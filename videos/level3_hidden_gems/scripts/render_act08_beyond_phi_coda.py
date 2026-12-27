"""Act 08 (QHD 1440p): Beyond Phi Proportional Spectrum & Closing Vesica Coda."""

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

from discovery_qhd_common import draw_l1_vesica  # noqa: E402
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
from render_sample_l_beyond_phi import _CARDS, _ROWS  # noqa: E402

from geometor.levels.field_render import _load_font  # noqa: E402

_TIMING: tuple[float, float, float] = (24.0, 11.0, 18.0)


def _init_worker(dur: float, t_cards: float, t_coda: float) -> None:
    global _TIMING
    _TIMING = (dur, t_cards, t_coda)


def _render_frame(fidx: int) -> bytes:
    dur, t_cards, t_coda = _TIMING
    t_s = fidx / FPS
    t_vesica = max(t_coda + 2.5, dur - 5.2)

    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")

    f_title = _load_font(42, bold=True)
    f_sub = _load_font(22, bold=False)
    f_lbl = _load_font(22, bold=True)
    f_val = _load_font(20, bold=True)
    f_c_t = _load_font(25, bold=True)
    f_c_b = _load_font(21, bold=False)

    # Fade out spectrum smoothly into serene Vesica coda
    spec_alpha = 1.0 - smoothstep((t_s - (t_vesica - 1.2)) / 1.4)
    if spec_alpha > 0.01:
        ha = smoothstep(t_s / 0.8) * spec_alpha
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

        od.rounded_rectangle(
            [48, 146, 1608, 1264],
            radius=14,
            fill=(9, 13, 22, int(245 * spec_alpha)),
            outline=(30, 41, 59, int(255 * spec_alpha)),
            width=2,
        )
        od.rounded_rectangle(
            [1642, 146, 2512, 1264],
            radius=14,
            fill=(9, 13, 22, int(245 * spec_alpha)),
            outline=(30, 41, 59, int(255 * spec_alpha)),
            width=2,
        )
        od.text(
            (82, 168),
            "I. Exact Sections (log₁₀): Level 2 vs. Level 3 x-axis",
            fill=(255, 209, 102, int(245 * spec_alpha)),
            font=f_c_t,
        )
        od.text(
            (1676, 168),
            "II. Near-Misses & Exact Surprises",
            fill=(255, 209, 102, int(245 * spec_alpha)),
            font=f_c_t,
        )

        bx0 = 376.0
        bw_max = 930.0
        max_log = math.log10(25000.0)
        bar_span = max(t_cards - 1.2, 6.0)
        row_dt = bar_span / max(1, len(_ROWS))
        for idx, (lbl, c2, c3, mk, col) in enumerate(_ROWS):
            yy = 218.0 + idx * 52.5
            if idx == 16:
                od.line(
                    [(82, yy - 12), (1574, yy - 12)],
                    fill=(71, 85, 105, int(190 * spec_alpha)),
                    width=2,
                )
            rp = smoothstep((t_s - (0.6 + idx * row_dt)) / 1.1)
            od.text(
                (bx0 - 18, yy + 16),
                lbl,
                fill=(226, 232, 240, int(245 * max(0.3, rp) * spec_alpha)),
                font=f_lbl,
                anchor="rm",
            )
            od.rounded_rectangle(
                [bx0, yy, bx0 + bw_max, yy + 32],
                radius=5,
                fill=(17, 24, 39, int(255 * spec_alpha)),
            )
            if rp > 0.01:
                w3 = max(8.0, (math.log10(c3 + 1.0) / max_log) * bw_max) * rp
                od.rounded_rectangle(
                    [bx0, yy, bx0 + w3, yy + 20],
                    radius=4,
                    fill=(*col, int(230 * spec_alpha)),
                )
                if c2 > 0:
                    w2 = (math.log10(c2 + 1.0) / max_log) * bw_max * rp
                    od.rounded_rectangle(
                        [bx0, yy + 22, bx0 + w2, yy + 31],
                        radius=3,
                        fill=(255, 77, 255, int(220 * spec_alpha)),
                    )
                od.text(
                    (bx0 + bw_max + 18, yy + 15),
                    f"{c3:,} ({mk})",
                    fill=(*col, int(250 * rp * spec_alpha)),
                    font=f_val,
                    anchor="lm",
                )
                od.text(
                    (bx0 + bw_max + 168, yy + 15),
                    f"L2:{c2}",
                    fill=(255, 122, 255, int(230 * rp * spec_alpha)),
                    font=f_val,
                    anchor="lm",
                )

        y_cur = 224.0
        card_times = (t_cards + 0.1, t_cards + 2.2, t_coda)
        for (_, acc, ctitle, lines_c), t0_c in zip(_CARDS, card_times, strict=True):
            cp = smoothstep((t_s - t0_c) / 1.1) * spec_alpha
            ch = 74 + 44 * len(lines_c)
            if cp > 0.02:
                dy_slide = (1.0 - clamp01((t_s - t0_c) / 1.1)) * 28.0
                y0 = y_cur + dy_slide
                od.rounded_rectangle(
                    [1676, y0, 2478, y0 + ch],
                    radius=12,
                    fill=(13, 19, 33, int(245 * cp)),
                    outline=(*acc, int(190 * cp)),
                    width=2,
                )
                od.text((1706, y0 + 22), ctitle, fill=(*acc, int(255 * cp)), font=f_c_t)
                for li, ln_txt in enumerate(lines_c):
                    od.text(
                        (1706, y0 + 66 + li * 42),
                        ln_txt,
                        fill=(216, 224, 236, int(245 * cp)),
                        font=f_c_b,
                    )
            y_cur += ch + 30

        if t_s < t_cards:
            draw_hud(
                od,
                "Proportional Spectrum · Musical & Hexagonal Foundations",
                "Octave 2:1 (21,499) and √3 (13,509) tower along the x-axis  ·  Bronze > Silver",
                accent=(76, 201, 240),
                alpha=spec_alpha,
            )
        elif t_s < t_coda:
            draw_hud(
                od,
                "Gauss 17-Gon Prime & Classical Near-Misses",
                "53 exact 17-gon vs. 2–6 null floor  ·  6.04 arcsec heptagon  ·  0.0048% π circle",
                accent=(0, 245, 212),
                alpha=spec_alpha,
            )
        else:
            draw_hud(
                od,
                "Why φ Still Reigns · k = 14 (L₇ = 29)",
                "Only φ satisfies φⁿ = φⁿ⁻¹ + φⁿ⁻² across 14 progressive steps",
                accent=(255, 209, 102),
                alpha=spec_alpha,
            )

    # Closing Coda: serene luminous Level-1 Vesica (A, B)
    coda_a = smoothstep((t_s - (t_vesica - 0.6)) / 1.4)
    if coda_a > 0.01:
        end_fade = 1.0 - smoothstep((t_s - (dur - 1.2)) / 1.2)
        va = coda_a * end_fade
        sc_v = 270.0 * (1.0 - 0.05 * smoothstep((t_s - t_vesica) / max(dur - t_vesica, 1.0)))

        def vtx(xw: float) -> float:
            return W * 0.5 + xw * sc_v

        def vty(yw: float) -> float:
            return H * 0.45 - yw * sc_v

        draw_l1_vesica(od, vtx, vty, sc_v, alpha=va, show_labels=True)
        f_ct = _load_font(54, bold=True)
        f_cs = _load_font(28, bold=False)
        od.text(
            (W * 0.5, H * 0.78),
            "GEOMETOR  ·  Level 3: Hidden Gems",
            fill=(248, 249, 250, int(250 * va)),
            font=f_ct,
            anchor="mm",
        )
        od.text(
            (W * 0.5, H * 0.84),
            "All of it was sleeping inside two points.",
            fill=(255, 209, 102, int(240 * va)),
            font=f_cs,
            anchor="mm",
        )

    return canvas.tobytes()


def main() -> None:
    """Render Act 08 (Beyond Phi Spectrum & Closing Vesica Coda)."""
    t0 = time.perf_counter()
    act = load_act_timing("beyond_phi_coda")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_08_beyond_phi_coda_contact.png"

    c_cards = cue_window(act, "GAUSS_17_AND_NEARMISS", dur * 0.36, dur * 0.68)
    c_coda = cue_window(act, "PHI_REIGNS_CODA", c_cards[1], dur)

    c_idxs = contact_indices(n_frames)
    c_frames: list[tuple[float, Image.Image]] = []
    proc, stdin = open_ffmpeg_writer(mp4_path)
    with Pool(
        processes=worker_count(8),
        initializer=_init_worker,
        initargs=(dur, c_cards[0], c_coda[0]),
    ) as pool:
        for fidx, raw in enumerate(pool.imap(_render_frame, range(n_frames), chunksize=6)):
            stdin.write(raw)
            if fidx in c_idxs:
                c_frames.append((fidx / FPS, Image.frombytes("RGB", (W, H), raw)))
    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(c_frames, sheet_path)
    print(f"Act 08 done ({n_frames}f) in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
