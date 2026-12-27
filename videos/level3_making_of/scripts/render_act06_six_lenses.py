"""Render Act 6 (six_lenses) — How we uncovered hidden gems inside 46.5M exact sections."""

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


def _draw_angle_spike_chart(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Draw schematic angular histogram showing the sharp +/-7.761 deg twisted-star spike."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1], radius=16, fill=(9, 13, 22, 238), outline=(*CYAN, 160), width=2
    )
    od.text(
        (x0 + 28, y0 + 22),
        "ANGLE HISTOGRAM  (mod 30°)  ·  SHARP SPIKE AT ±7.761°",
        fill=CYAN,
        font=_load_font(20, bold=True),
    )
    gx0, gy0, gx1, gy1 = x0 + 50, y0 + 88, x1 - 40, y1 - 74
    od.line([(gx0, gy1), (gx1, gy1)], fill=(90, 110, 145, 220), width=2)
    nbins = 60
    bw = (gx1 - gx0) / nbins
    grow = smoothstep(u / 0.5)
    for bi in range(nbins):
        ang = -15.0 + (bi + 0.5) * (30.0 / nbins)
        base = 0.08 + 0.05 * math.cos(bi * 0.7) ** 2
        if abs(abs(ang) - 7.761) < 0.75:
            h_fr = 0.96
            col = GOLD
        elif abs(abs(ang) - 0.0) < 0.8 or abs(abs(ang) - 15.0) < 0.8:
            h_fr = 0.42
            col = VIOLET
        else:
            h_fr = base
            col = CYAN
        bh = (gy1 - gy0) * h_fr * grow
        bx0 = gx0 + bi * bw + 1
        od.rectangle([bx0, gy1 - bh, bx0 + bw - 2, gy1], fill=(*col, 225))
    f_l = _load_font(19, bold=True)
    od.text((gx0, gy1 + 14), "−15°", fill=MUTED, font=f_l)
    od.text((gx0 + (gx1 - gx0) * 0.21, gy1 + 14), "−7.761°", fill=GOLD, font=f_l)
    od.text((gx0 + (gx1 - gx0) * 0.48, gy1 + 14), "0°", fill=SLATE, font=f_l)
    od.text((gx0 + (gx1 - gx0) * 0.70, gy1 + 14), "+7.761°", fill=GOLD, font=f_l)
    od.text((gx1 - 44, gy1 + 14), "+15°", fill=MUTED, font=f_l)
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _draw_null_control_chart(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Draw animated x-axis proportional spectrum: null controls (2-6) vs Gauss 17-gon (53)."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1], radius=16, fill=(9, 13, 22, 240), outline=(*TEAL, 165), width=2
    )
    od.text(
        (x0 + 34, y0 + 24),
        "L3 x-AXIS PROPORTIONAL SPECTRUM  (tol = 1e-12)  —  SIGNAL VS. NULL FLOOR",
        fill=TEAL,
        font=_load_font(22, bold=True),
    )

    bars = [
        ("Plastic ρ  (cubic NULL)", 2, CORAL),
        ("Supergold ψ  (cubic NULL)", 4, CORAL),
        ("π / 2  (transc. NULL)", 6, CORAL),
        ("Gauss 17-gon  (1+√17)/2", 53, TEAL),
        ("Silver  1+√2", 2535, CYAN),
        ("Bronze  (3+√13)/2", 3816, VIOLET),
        ("Golden  φ = (1+√5)/2", 5854, GOLD),
        ("Hexagonal  √3", 13509, MAGENTA),
    ]
    bx0 = x0 + 430
    bw_max = x1 - bx0 - 190
    max_lg = math.log10(20000)
    f_l = _load_font(22, bold=True)
    f_v = _load_font(22, bold=True)
    for bi, (lbl, cnt, col) in enumerate(bars):
        yy = y0 + 96 + bi * 74
        bu = smoothstep((u - bi * 0.07) / 0.25)
        od.text((x0 + 34, yy + 10), lbl, fill=WHITE if bi >= 3 else CORAL, font=f_l)
        od.rectangle([bx0, yy + 6, bx0 + bw_max, yy + 50], fill=(18, 26, 40, 220))
        bw = int(max(12, bw_max * (math.log10(max(1, cnt)) / max_lg)) * bu)
        od.rounded_rectangle([bx0, yy + 6, bx0 + bw, yy + 50], radius=6, fill=(*col, 235))
        od.text((bx0 + bw + 18, yy + 12), f"{cnt:,}", fill=col, font=f_v)

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _render_frame(idx: int) -> tuple[int, bytes]:
    dur = float(_CFG["dur"])
    t = idx / 30.0
    c1s, c1e = _CFG["c1"]
    c2s, c2e = _CFG["c2"]
    c3s, c3e = _CFG["c3"]
    c4s, c4e = _CFG["c4"]
    c5s, _c5e = _CFG["c5"]

    im = new_canvas()
    if t < c2s:
        u = clamp01((t - c1s) / max(0.5, c1e - c1s))
        draw_hud(
            im,
            "ACT VI  ·  LENS 1 OF 6: DIRECTIONALITY",
            "Dissolving 18.64 Quadrillion Paths Into 5.65M Ladders",
            "Separating monotonic progressive ranges from alternating zigzags "
            "reveals the Lucas-29 twins",
            "ACT 6 / 8",
            progress=t / dur,
        )
        draw_stat_card(
            im,
            (72, 204, 1140, 412),
            "ALTERNATING ZIGZAG CHAINS",
            "18.64Q",
            "18,642,613,567,863,732 paths (max 140)",
            CORAL,
            66,
        )
        draw_stat_card(
            im,
            (72, 448, 1140, 656),
            "UNBRANCHED MONOTONIC LADDERS",
            "5,647,366",
            "0 branch vertices · clean progressive scaling",
            GOLD,
            66,
        )
        draw_stat_card(
            im,
            (72, 692, 1140, 900),
            "LONGEST LADDER (ORBIT 3265)",
            "k = 14",
            "Twin Lucas-29 wings  (L₇ = 29)",
            TEAL,
            74,
        )
        draw_stat_card(
            im,
            (72, 936, 1140, 1144),
            "BINET–LUCAS CANCELLATION",
            "2, 1, 3, 4, 7, 11, 18, 29",
            "φⁿ + (−φ)⁻ⁿ = Lₙ exact integer radii",
            VIOLET,
            48,
        )
        draw_stat_card(
            im,
            (72, 1180, 1140, 1326),
            "FILTER QUERY",
            "strictly monotonic ratios only",
            "Same sign:  t_m+1 − t_m = φ · (t_m − t_m−1)",
            CYAN,
            36,
        )
        draw_plate_framed(
            im,
            load_plate("l3_wonders/l3_grouped_by_range_size.png"),
            (1184, 204, 2488, 1326),
            zoom=1.02 + 0.08 * u,
            caption="All 5,647,366 progressive monotonic ladders grouped by depth k",
            border_rgb=GOLD,
        )
    elif t < c3s:
        u = clamp01((t - c2s) / max(0.5, c2e - c2s))
        draw_hud(
            im,
            "ACT VI  ·  LENS 2 OF 6: SLOPE & RATIONAL SPREAD",
            "The Hidden 12-Fold Twisted Star & 5 Spread Stars",
            "Angle binning and rational spread s = a²/(a²+b²) find 47.27% of L3 "
            "on just 4.84% of lines",
            "ACT 6 / 8",
            progress=t / dur,
        )
        _draw_angle_spike_chart(im, (72, 200, 1256, 760), u)
        draw_stat_card(
            im,
            (72, 792, 1256, 1030),
            "TWISTED 12-FOLD STAR  (±7.761°)",
            "15.91% on 0.85% of lines",
            "150 lines · arctan(1 / (√3 · φ³)) · 7,405,244 sections (18.7×)",
            GOLD,
            44,
        )
        draw_stat_card(
            im,
            (72, 1066, 1256, 1326),
            "5 D₆ RATIONAL SPREAD STARS",
            "47.27% on 4.84% of lines",
            "850 lines · s ∈ {3/8, 5/8, 1/16, …} · 22.0M sections",
            VIOLET,
            44,
        )
        if u < 0.52:
            draw_plate_framed(
                im,
                load_plate("l3_wonders/l3_twisted_12fold_star_hdr.png"),
                (1296, 200, 2488, 1326),
                zoom=1.02 + 0.08 * (u / 0.52),
                caption="150-line 12-Fold Twisted Golden Star (38 D₂ orbits, HDR)",
                border_rgb=GOLD,
            )
        else:
            draw_plate_framed(
                im,
                load_plate("l3_wonders/l3_lines_by_spread_family.png"),
                (1296, 200, 2488, 1326),
                zoom=1.02 + 0.08 * ((u - 0.52) / 0.48),
                caption="Level 3 lines grouped by exact rational spread family",
                border_rgb=VIOLET,
            )
    elif t < c4s:
        u = clamp01((t - c3s) / max(0.5, c3e - c3s))
        draw_hud(
            im,
            "ACT VI  ·  LENSES 3 & 4 OF 6: SCALES & PROVENANCE",
            "Radical Scale Cosets & 10-Point Super-Pencil Ring",
            "Factoring g₀ mod ℚ·φⁿ · Golden-weighted incidence · Filtering kind == CIRCLE",
            "ACT 6 / 8",
            progress=t / dur,
        )
        draw_plate_framed(
            im,
            load_plate("l3_wonders/l3_ranges_by_scale_family.png"),
            (72, 200, 1256, 1140),
            zoom=1.02 + 0.06 * u,
            caption="Lens 3: 6 radical scale families — hexagonal √3 dominates",
            border_rgb=CYAN,
        )
        draw_plate_framed(
            im,
            load_plate("l3_wonders/l3_golden_pencils_atlas.png"),
            (1296, 200, 2488, 1140),
            zoom=1.02 + 0.06 * u,
            caption="Lens 4: Super-Pencil Ring (V, W: 2.171M sections / hub)",
            border_rgb=MAGENTA,
        )
        draw_stat_card(
            im,
            (72, 1172, 2488, 1326),
            "PROVENANCE FILTER:  pt_kind == CIRCLE ON ALL 3 VERTICES",
            "360° Concentric √15 Bullseye   ·   Integer {2, 2, 8} Circle Lock",
            "8 emergent L3 hubs at (±3/2, ±√3·φ^±1) uncovered via "
            "golden-weighted |ax+by+c| < 1e-8.",
            TEAL,
            40,
        )
    elif t < c5s:
        u = clamp01((t - c4s) / max(0.5, c4e - c4s))
        draw_hud(
            im,
            "ACT VI  ·  LENS 5 OF 6: SIGNATURES & NULL CONTROLS",
            "Polygons, Descartes Kisses & Proving the Gauss 17-gon",
            "1.2 MB structure signatures + impossible null controls separate exact hits from noise",
            "ACT 6 / 8",
            progress=t / dur,
        )
        _draw_null_control_chart(im, (72, 204, 1620, 960), u)
        draw_stat_card(
            im,
            (1664, 204, 2488, 430),
            "EXACT POLYGONS (L3)",
            "96 · 4 · 15-gon",
            "96 pentagons · 4 decagons · C13",
            GOLD,
            54,
        )
        draw_stat_card(
            im,
            (1664, 466, 2488, 692),
            "DESCARTES 4-KISSES",
            "8 Exact",
            "Soddy r = 2 − √3  ·  err = 0",
            MAGENTA,
            58,
        )
        draw_stat_card(
            im,
            (1664, 728, 2488, 960),
            "GAUSS 17-GON SIGNAL",
            "53 Hits (10×)",
            "22 exact √17 circles on L3",
            TEAL,
            54,
        )
        draw_stat_card(
            im,
            (72, 1004, 2488, 1320),
            "HOW NULL CONTROLS RULE OUT ILLUSIONS",
            "Plastic ρ: 2  ·  Supergold ψ: 4  ·  π/2: 6  |  "
            "Heptagon: 6.04″ miss  ·  π: 0.0048% miss",
            "At tol = 1e-12, cubic & transcendental ratios hit the noise floor (2–6). "
            "The 17-gon jumps 10× higher because it is constructible.",
            CYAN,
            36,
        )
    else:
        u = clamp01((t - c5s) / max(0.5, dur - c5s))
        draw_hud(
            im,
            "ACT VI  ·  LENS 6 OF 6: 3D ELEVATION",
            "Universal 13.655° Tangent Rooflines Across All 5.65M Ladders",
            "Perpendicular arches turn nested golden progressions into "
            "straight rays meeting at P_∞",
            "ACT 6 / 8",
            progress=t / dur,
        )
        if u < 0.34:
            plate = "l3_wonders/l3_elevation_single_range_proof.png"
            cap = (
                "Single k = 14 range: universal tangent α = arcsin(φ⁻³) = 13.655°  (spread 9 − 4√5)"
            )
            col = GOLD
        elif u < 0.68:
            plate = "l3_wonders/l3_elevation_all_565m_orthographic.png"
            cap = "Dead-on 1:1 orthographic elevation of all 5,647,366 rays (24.3 MB cached)"
            col = CYAN
        else:
            plate = "l3_wonders/l3_all_tangent_rooflines_hero.png"
            cap = "Full 3D starburst: 2,544-ray vanishing-apex cone hubs at V and W"
            col = TEAL
        draw_plate_framed(
            im,
            load_plate(plate),
            (72, 198, 2488, 1328),
            zoom=1.01 + 0.06 * ((u * 3.0) % 1.0),
            caption=cap,
            border_rgb=col,
        )

    return idx, im.tobytes()


def main() -> None:
    """Render Act 6 QHD segment and 6-frame contact sheet."""
    act = load_act_timing("six_lenses")
    n_frames = int(act["n_frames"])
    dur = float(act["duration_sec"])
    c1 = cue_window(act, "LENS_DIRECTIONALITY", 0.6, dur * 0.20)
    c2 = cue_window(act, "LENS_SPREADS_STARS", c1[1], dur * 0.40)
    c3 = cue_window(act, "LENS_SCALES_PENCILS", c2[1], dur * 0.60)
    c4 = cue_window(act, "LENS_SIGNATURES_NULL", c3[1], dur * 0.80)
    c5 = cue_window(act, "LENS_3D_ELEVATION", c4[1], dur)
    _CFG.update(
        {"n_frames": n_frames, "dur": dur, "c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5}
    )

    out_mp4 = SEGMENTS_DIR / "act_06_six_lenses.mp4"
    contact_png = SEGMENTS_DIR / "act_06_six_lenses_contact.png"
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
