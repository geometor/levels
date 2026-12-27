"""Render Act 2 (why_naive_fails) — Combinatorial cliff, naive SymPy blowup, decoupled 1D pivot."""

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
    CORAL,
    CYAN,
    GOLD,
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


def _draw_radical_tree(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Draw animated branching nested-radical blowup schematic."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=16,
        fill=(10, 13, 22, 238),
        outline=(*CORAL, 160),
        width=2,
    )
    od.text(
        (x0 + 32, y0 + 24),
        "NAIVE 2D SYMPY POINT: NESTED RADICAL TREE EXPLOSION",
        fill=CORAL,
        font=_load_font(22, bold=True),
    )
    cx = (x0 + x1) * 0.5
    depth_max = 5
    nodes_prev = [(cx, y0 + 128)]
    f_nd = _load_font(18, bold=True)
    for d_lv in range(depth_max):
        step_u = smoothstep((u - d_lv * 0.14) / 0.22)
        if step_u <= 0.01:
            break
        nodes_next: list[tuple[float, float]] = []
        span = (x1 - x0 - 110) / (2 ** (d_lv + 1))
        ny = y0 + 128 + (d_lv + 1) * 110
        for px, py in nodes_prev:
            for sgn in (-1, 1):
                nx = px + sgn * span * 0.5
                od.line(
                    [(px, py), (px + (nx - px) * step_u, py + (ny - py) * step_u)],
                    fill=(*CORAL, int(190 * step_u)),
                    width=max(1, 4 - d_lv),
                )
                nodes_next.append((nx, ny))
        for nx, ny in nodes_next:
            r = max(4, 14 - d_lv * 2)
            od.ellipse([nx - r, ny - r, nx + r, ny + r], fill=(*CORAL, int(230 * step_u)))
        nodes_prev = nodes_next
    # Sample nested expression at bottom
    expr_a = clamp01((u - 0.35) / 0.35)
    if expr_a > 0.01:
        od.rounded_rectangle(
            [x0 + 32, y1 - 122, x1 - 32, y1 - 30],
            radius=10,
            fill=(24, 12, 18, int(235 * expr_a)),
            outline=(*CORAL, int(160 * expr_a)),
            width=2,
        )
        od.text(
            (x0 + 52, y1 - 92),
            "Point2D( sqrt(3 + 2*sqrt(5 + sqrt(15 - sqrt(3 + ...)))),  ... )   × 1.72B",
            fill=(*WHITE, int(240 * expr_a)),
            font=f_nd,
        )
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _draw_cost_bars(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Draw animated comparison bars: Naive 2D SymPy vs Decoupled 1D pipeline."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=16,
        fill=(9, 13, 22, 238),
        outline=(*CYAN, 150),
        width=2,
    )
    od.text(
        (x0 + 32, y0 + 24),
        "NAIVE 2D SYMPY  VS.  DECOUPLED 1D ARCHITECTURE",
        fill=CYAN,
        font=_load_font(22, bold=True),
    )

    f_lbl = _load_font(24, bold=True)
    f_val = _load_font(26, bold=True)
    bw_max = x1 - x0 - 140
    items = [
        (
            "COMPUTE TIME  (CPU-HOURS)",
            "Naive 2D: ~8,180 hrs",
            1.0,
            CORAL,
            "Decoupled 1D: 240.7 hrs  (34× faster)",
            240.7 / 8180.0,
            TEAL,
            y0 + 130,
        ),
        (
            "STORAGE FOOTPRINT  (LOG SCALE)",
            "Naive Trees: ~2,000,000 MB (2 TB)",
            1.0,
            CORAL,
            "Tier B .npz: 148 MB  (13,500× smaller)",
            math.log10(148) / math.log10(2_000_000),
            GOLD,
            y0 + 420,
        ),
    ]
    for title, n_txt, n_fr, n_col, d_txt, d_fr, d_col, yy in items:
        od.text((x0 + 36, yy), title, fill=SLATE, font=f_lbl)
        # Naive bar
        od.rectangle([x0 + 36, yy + 48, x0 + 36 + bw_max, yy + 104], fill=(22, 28, 42, 220))
        nw = int(bw_max * n_fr * smoothstep(u / 0.55))
        if nw > 2:
            od.rectangle([x0 + 36, yy + 48, x0 + 36 + nw, yy + 104], fill=(*n_col, 230))
        od.text((x0 + 50, yy + 59), n_txt, fill=WHITE, font=f_val)
        # Decoupled bar
        od.rectangle([x0 + 36, yy + 126, x0 + 36 + bw_max, yy + 182], fill=(22, 28, 42, 220))
        dw = int(max(18, bw_max * d_fr) * smoothstep((u - 0.18) / 0.55))
        if dw > 2:
            od.rectangle([x0 + 36, yy + 126, x0 + 36 + dw, yy + 182], fill=(*d_col, 235))
        od.text((x0 + 50 + min(dw + 16, bw_max - 540), yy + 137), d_txt, fill=d_col, font=f_val)

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _draw_1d_slice_diagram(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Animate slicing one cyan carrier line through circles to a sorted 1D array."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=16,
        fill=(8, 12, 20, 240),
        outline=(*TEAL, 160),
        width=2,
    )
    od.text(
        (x0 + 36, y0 + 28),
        "THE 1D PIVOT: SCAN ONE CARRIER LINE AT A TIME",
        fill=TEAL,
        font=_load_font(24, bold=True),
    )

    cx = (x0 + x1) * 0.5
    cy = y0 + 340
    # Background faint circles
    circles = [
        (cx - 560, cy - 60, 220),
        (cx - 280, cy + 90, 260),
        (cx - 10, cy - 40, 290),
        (cx + 260, cy + 75, 250),
        (cx + 560, cy - 55, 230),
        (cx - 120, cy + 20, 390),
        (cx + 150, cy - 10, 350),
    ]
    for ccx, ccy, rr in circles:
        od.ellipse([ccx - rr, ccy - rr, ccx + rr, ccy + rr], outline=(105, 86, 195, 130), width=3)

    # Carrier line sweeping across
    lf = smoothstep(u / 0.45)
    lx0, lx1 = x0 + 90, x1 - 90
    cur_x1 = lx0 + (lx1 - lx0) * lf
    od.line([(lx0, cy), (cur_x1, cy)], fill=(*CYAN, 255), width=6)

    # Intersection ticks projected onto 1D line below
    arr_y = y0 + 700
    od.text(
        (x0 + 60, arr_y - 54),
        "SORTED 1D COORDINATE ARRAY   t₀ < t₁ < t₂ < … < tₙ   (mean n = 67,387 points / line)",
        fill=GOLD,
        font=_load_font(22, bold=True),
    )
    od.line([(lx0, arr_y), (lx1, arr_y)], fill=(90, 120, 165, 220), width=4)

    hits: list[float] = []
    for ccx, ccy, rr in circles:
        dy = cy - ccy
        if abs(dy) <= rr:
            dx = math.sqrt(rr * rr - dy * dy)
            hits.extend([ccx - dx, ccx + dx])
    hits.sort()
    golden_idxs = {2, 5, 8}
    for hi, hx in enumerate(hits):
        if hx > cur_x1 or hx < lx0 or hx > lx1:
            continue
        is_g = hi in golden_idxs
        col = GOLD if is_g else TEAL
        od.ellipse([hx - 9, cy - 9, hx + 9, cy + 9], fill=(*col, 255), outline=WHITE, width=2)
        pf = smoothstep((u - 0.35 - hi * 0.02) / 0.25)
        if pf > 0.02:
            ty = cy + (arr_y - cy) * pf
            od.line([(hx, cy + 12), (hx, ty)], fill=(*col, int(110 * pf)), width=2)
            od.ellipse([hx - 7, arr_y - 7, hx + 7, arr_y + 7], fill=(*col, int(255 * pf)))
            if is_g and pf > 0.7:
                od.text((hx - 14, arr_y + 18), f"t{hi}", fill=GOLD, font=_load_font(20, bold=True))

    # Highlight golden segment ratio along 1D array
    if u > 0.65 and len(hits) > 8:
        ga = smoothstep((u - 0.65) / 0.25)
        p0, p1, p2 = hits[2], hits[5], hits[8]
        od.line([(p0, arr_y), (p1, arr_y)], fill=(*GOLD, int(255 * ga)), width=10)
        od.line([(p1, arr_y), (p2, arr_y)], fill=(*VIOLET, int(255 * ga)), width=10)
        msg = (
            "Golden check in 1D:  (t₂ − t₁) / (t₁ − t₀) = φ (or 1/φ)  →  99.4% clutter discarded"
        )
        tw = od.textbbox((0, 0), msg, font=_load_font(28, bold=True))[2]
        od.text(
            ((x0 + x1 - tw) * 0.5, arr_y + 78),
            msg,
            fill=(*WHITE, int(255 * ga)),
            font=_load_font(28, bold=True),
        )

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _render_frame(idx: int) -> tuple[int, bytes]:
    dur = float(_CFG["dur"])
    t = idx / 30.0
    c1s, c1e = _CFG["c1"]
    c2s, c2e = _CFG["c2"]
    c3s, _c3e = _CFG["c3"]

    im = new_canvas()
    if t < c2s:
        u = clamp01((t - c1s) / max(0.5, c1e - c1s))
        draw_hud(
            im,
            "ACT II  ·  WHY NAIVE FAILS",
            "The Combinatorial Cliff of Level 3",
            "203 points → 20,503 pairs → 50,281 unique structures → "
            "2.37 billion pairwise slots",
            "ACT 2 / 8",
            progress=t / dur,
        )
        # Pipeline KPI row
        cards = [
            ("L2 POINTS", "203", "Exact SymPy", VIOLET),
            ("UNORDERED PAIRS", "20,503", "C(203, 2)", CYAN),
            ("UNIQUE STRUCTURES", "50,281", "17,562 L + 32,719 C", GOLD),
            ("PAIRWISE SLOTS", "2.37B", "1.18B line incidences", CORAL),
        ]
        cw = 582
        for ci, (lbl, val, det, col) in enumerate(cards):
            a = smoothstep((u - ci * 0.14) / 0.22)
            x0 = 72 + ci * (cw + 24)
            draw_stat_card(im, (x0, 196, x0 + cw, 376), lbl, val, det, col, 62, a)

        draw_plate_framed(
            im,
            load_plate("l3_wonders/l3_totality_structures.png"),
            (72, 412, 1260, 1324),
            zoom=1.02 + 0.06 * u,
            caption="All 50,281 unique structures — deduplicated in 111.5 s (14.6× spatial grid)",
            border_rgb=CYAN,
        )
        draw_plate_framed(
            im,
            load_plate("rr70_all_goldens.png"),
            (1296, 412, 2488, 1324),
            zoom=1.0 + 0.08 * u,
            caption="Early 70-round-robin probe showing dense golden interplay on the plane",
            border_rgb=GOLD,
        )
    elif t < c3s:
        u = clamp01((t - c2s) / max(0.5, c2e - c2s))
        draw_hud(
            im,
            "ACT II  ·  THE NAIVE WALL",
            "Why Materializing 2D SymPy Points Collapses",
            "Deeply nested square-root expression trees blow past memory and CPU budgets",
            "ACT 2 / 8",
            progress=t / dur,
        )
        _draw_radical_tree(im, (72, 200, 1260, 1180), u)
        _draw_cost_bars(im, (1296, 200, 2488, 1180), u)
        draw_stat_card(
            im,
            (72, 1212, 2488, 1340),
            "BOTTLENECK DIAGNOSIS",
            "~8,180 CPU-Hours   ·   ~2 Terabytes of Nested Radicals",
            "99.4% of those 1.72 billion intersections never participate "
            "in a single golden section.",
            CORAL,
            value_size=40,
        )
    else:
        u = clamp01((t - c3s) / max(0.5, dur - c3s))
        draw_hud(
            im,
            "ACT II  ·  THE PIVOT",
            "Decouple Structures From Scanning — Think in 1D",
            "Golden sections live strictly on single carrier lines: discard clutter before SymPy",
            "ACT 2 / 8",
            progress=t / dur,
        )
        _draw_1d_slice_diagram(im, (72, 200, 2488, 1138), u)
        draw_stat_card(
            im,
            (72, 1172, 856, 1336),
            "STEP 1",
            "Generate Once",
            "l3_structures.json (18 MB)",
            CYAN,
            44,
        )
        draw_stat_card(
            im,
            (888, 1172, 1672, 1336),
            "STEP 2",
            "Scan Per Line",
            "Sorted 1D coords t₀ < t₁ < …",
            TEAL,
            44,
        )
        draw_stat_card(
            im,
            (1704, 1172, 2488, 1336),
            "STEP 3",
            "Prove Survivors",
            "Exact SymPy 1D zero_test",
            GOLD,
            44,
        )

    return idx, im.tobytes()


def main() -> None:
    """Render Act 2 QHD segment and 6-frame contact sheet."""
    act = load_act_timing("why_naive_fails")
    n_frames = int(act["n_frames"])
    dur = float(act["duration_sec"])
    c1 = cue_window(act, "COMBINATORIAL_CLIFF", 0.6, dur * 0.42)
    c2 = cue_window(act, "NAIVE_SYMPY_BLOWUP", c1[1], dur * 0.72)
    c3 = cue_window(act, "DECOUPLED_INSIGHT", c2[1], dur)
    _CFG.update({"n_frames": n_frames, "dur": dur, "c1": c1, "c2": c2, "c3": c3})

    out_mp4 = SEGMENTS_DIR / "act_02_why_naive_fails.mp4"
    contact_png = SEGMENTS_DIR / "act_02_why_naive_fails_contact.png"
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
