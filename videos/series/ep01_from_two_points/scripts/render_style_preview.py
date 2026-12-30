"""Render 6-frame QHD Style & Flow Storyboard for Episode 0 (From Two Points).

Uses ``videos/series/common/series_common.py``, live exact ``build_level(1)`` / ``build_level(2)``
geometry, and verified Phase 3 JSON summaries to produce:
``videos/series/ep01_from_two_points/style_preview.png`` (3x2 storyboard of all 6 planned acts).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

_EP_DIR = Path(__file__).resolve().parents[1]
_SERIES_DIR = _EP_DIR.parent
_REPO_ROOT = _SERIES_DIR.parents[1]
for _p in (_SERIES_DIR / "common", _REPO_ROOT / "src", _REPO_ROOT / "demos"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from series_common import (  # noqa: E402
    CORAL,
    CYAN,
    GOLD,
    MAGENTA,
    SLATE,
    TEAL,
    VIOLET,
    WAVE_DIR,
    WHITE,
    draw_kpi_card,
    draw_legend_strip,
    draw_plate_framed,
    draw_series_hud,
    load_plate,
    new_series_canvas,
    save_contact_sheet_from_frames,
)

from analyze_regular_polygons_all_levels import _find_pointset_ngons  # noqa: E402
from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402


def _frame_act1_seed() -> Image.Image:
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 1: THE SEED",
        "From Two Points to One Point Seven Billion",
        "Joel David Hamkins's Oxford Hierarchy of Iterative Euclidean Constructions",
        "EP 0 · ACT 1 / 6",
        progress=0.10,
    )
    d = ImageDraw.Draw(im)
    # Left live Vesica canvas
    d.rounded_rectangle(
        [72, 200, 1260, 1180], radius=16, fill=(8, 12, 20), outline=(56, 74, 108), width=2
    )
    cx, cy, r = 666, 690, 260
    d.line([(160, cy), (1172, cy)], fill=CYAN, width=4)
    d.ellipse([cx - 1.5 * r, cy - r, cx + 0.5 * r, cy + r], outline=MAGENTA, width=6)
    d.ellipse([cx - 0.5 * r, cy - r, cx + 1.5 * r, cy + r], outline=MAGENTA, width=6)
    for px, lbl in ((cx - 0.5 * r, "A"), (cx + 0.5 * r, "B")):
        d.ellipse([px - 11, cy - 11, px + 11, cy + 11], fill=GOLD, outline=WHITE, width=2)
        d.text((px - 12, cy + 20), lbl, fill=GOLD, font=_load_font(28, bold=True))

    # Right log staircase
    d.rounded_rectangle(
        [1308, 200, 2488, 1180], radius=16, fill=(8, 12, 20), outline=(56, 74, 108), width=2
    )
    d.text(
        (1348, 236),
        "ITERATIVE EUCLIDEAN HIERARCHY (LOG₁₀ POINTS)",
        fill=CYAN,
        font=_load_font(24, bold=True),
    )
    bars = [
        ("L0", "2", math.log10(2), GOLD),
        ("L1", "6", math.log10(6), MAGENTA),
        ("L2", "203", math.log10(203), VIOLET),
        ("L3", "~1.72B", math.log10(1.72e9), CYAN),
    ]
    gy1, gh = 1040, 680
    for i, (tag, val, lg, col) in enumerate(bars):
        bx0 = 1400 + i * 255
        bh = max(14, int(gh * (lg / 10.0)))
        d.rounded_rectangle([bx0, gy1 - bh, bx0 + 160, gy1], radius=8, fill=col)
        d.text((bx0 + 36, gy1 - bh - 46), val, fill=col, font=_load_font(28, bold=True))
        d.text((bx0 + 54, gy1 + 20), tag, fill=WHITE, font=_load_font(30, bold=True))

    draw_kpi_card(
        im,
        (72, 1212, 2488, 1344),
        "SERIES PREMISE",
        "Zero Approximations  ·  Exact SymPy Proofs  ·  L0 → L1 → L2 → L3",
        "Every line, circle, triangle, polygon, and golden ratio is symbolically certified.",
        GOLD,
        value_size=40,
    )
    return im


def _frame_act2_l1() -> Image.Image:
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 2: LEVEL 1",
        "Six Points, Four Equilaterals & Four Right Triangles",
        "One prime radical (√3) governs everything inside the Level-1 Vesica Piscis",
        "EP 0 · ACT 2 / 6",
        progress=0.28,
    )
    m1 = build_level(1)
    by_id = {m1[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m1.points}
    d = ImageDraw.Draw(im)

    def _draw_l1_box(
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        title: str,
        polys: list[tuple[list[str], tuple[int, int, int]]],
    ) -> None:
        d.rounded_rectangle(
            [x0, y0, x1, y1], radius=16, fill=(8, 12, 20), outline=(56, 74, 108), width=2
        )
        d.text((x0 + 32, y0 + 26), title, fill=GOLD, font=_load_font(24, bold=True))
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5 + 24
        sc = 270.0
        # Draw Vesica circles in magenta
        for vx in (-0.5, 0.5):
            px, py = cx + vx * sc, cy
            d.ellipse([px - sc, py - sc, px + sc, py + sc], outline=MAGENTA, width=4)
        for vids, col in polys:
            pts = [(cx + by_id[v][0] * sc, cy - by_id[v][1] * sc) for v in vids]
            d.polygon(pts, outline=col, width=7)
        for vid, (px, py) in by_id.items():
            sx, sy = cx + px * sc, cy - py * sc
            d.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], fill=WHITE)
            d.text((sx + 12, sy - 14), vid, fill=WHITE, font=_load_font(22, bold=True))

    _draw_l1_box(
        72,
        200,
        1252,
        1140,
        "ALL 4 EQUILATERAL TRIANGLES IN LEVEL 1",
        [
            (["A", "B", "E"], CYAN),
            (["A", "B", "F"], CYAN),
            (["C", "E", "F"], GOLD),
            (["D", "F", "E"], GOLD),
        ],
    )
    _draw_l1_box(
        1308,
        200,
        2488,
        1140,
        "ALL 4 THALES RIGHT TRIANGLES (30°–60°–90°)",
        [
            (["E", "A", "D"], TEAL),
            (["F", "A", "D"], TEAL),
            (["E", "B", "C"], GOLD),
            (["F", "B", "C"], GOLD),
        ],
    )
    draw_legend_strip(
        im,
        72,
        1176,
        [
            (MAGENTA, "L1 Vesica circles (A B), (B A)"),
            (CYAN, "2 free-standing equilaterals (side = 1): △ABE, △ABF"),
            (GOLD, "2 inscribed equilaterals (side = √3): △CEF, △DFE"),
            (TEAL, "4 Thales 30°–60°–90° right △ (1:√3:2)"),
        ],
    )
    draw_kpi_card(
        im,
        (72, 1222, 2488, 1344),
        "LEVEL 1 EXACT COUNTS",
        "6 Points  ·  1 Line  ·  2 Circles  ·  4 Equilaterals  ·  4 Right △  ·  0 Goldens",
        "100% SymPy verified — √3 is the sole irrational radical in Level 1.",
        MAGENTA,
        value_size=40,
    )
    return im


def _frame_act3_l2_polygons() -> Image.Image:
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 3: LEVEL 2 POLYGONS",
        "Complete Regular Polygons of Level 2 (203 Points)",
        "Exhaustive point-set census (free-standing + inscribed): "
        "{3, 4, 6, 12} — zero 5, 8, 10, 15",
        "EP 0 · ACT 3 / 6",
        progress=0.46,
    )
    m2 = build_level(2)
    pts_xy = [(float(p.x.evalf()), float(p.y.evalf())) for p in m2.points]
    pts_ids = [m2[p].ID for p in m2.points]
    circs_xyr = [
        (float(c.center.x.evalf()), float(c.center.y.evalf()), float(c.radius.evalf()), m2[c].ID)
        for c in m2.circles
    ]
    polys = _find_pointset_ngons(pts_xy, pts_ids, circs_xyr, (3, 4, 6, 12))
    d = ImageDraw.Draw(im)
    specs = [
        (3, "3-GONS: 564 EXACT", "36 inscribed · 528 free-standing", CYAN, 36),
        (4, "4-GONS: 26 SQUARES", "16 inscribed · 10 free-standing", TEAL, 26),
        (6, "6-GONS: 15 HEXAGONS", "14 inscribed · 1 free-standing", GOLD, 15),
        (12, "12-GONS: 2 DODECAGONS", "2 inscribed · 0 free-standing", VIOLET, 2),
    ]
    cw, ch = 582, 920
    for idx, (ns, title, sub, col, lim) in enumerate(specs):
        x0 = 72 + idx * (cw + 24)
        y0 = 200
        d.rounded_rectangle(
            [x0, y0, x0 + cw, y0 + ch], radius=16, fill=(8, 12, 20), outline=col, width=2
        )
        d.text((x0 + 24, y0 + 24), title, fill=col, font=_load_font(24, bold=True))
        d.text((x0 + 24, y0 + 58), sub, fill=SLATE, font=_load_font(19))
        cx, cy = x0 + cw * 0.5, y0 + 500
        # Fit polygon bounding box comfortably inside the 582x920 card
        all_pts = [p for poly in polys[ns][:lim] for p in poly["pts_xy"]]  # type: ignore[index]
        max_abs = max((max(abs(p[0]), abs(p[1])) for p in all_pts), default=2.0)
        sc = min(235.0 / max(1.0, max_abs), 82.0)
        for vx in (-0.5, 0.5):
            d.ellipse(
                [cx + vx * sc - sc, cy - sc, cx + vx * sc + sc, cy + sc],
                outline=(110, 50, 120),
                width=2,
            )
        for poly in polys[ns][:lim]:
            p_xy: list[list[float]] = poly["pts_xy"]  # type: ignore[assignment]
            screen_pts = [(cx + p[0] * sc, cy - p[1] * sc) for p in p_xy]
            d.polygon(screen_pts, outline=col, width=2)
        d.text(
            (x0 + 24, y0 + ch - 46),
            "Rendered from live build_level(2)",
            fill=SLATE,
            font=_load_font(18),
        )

    draw_kpi_card(
        im,
        (72, 1160, 2488, 1340),
        "HARD CEILING AT LEVEL 2 (EVEN FREE-STANDING)",
        "Pentagons (5): 0   ·   Octagons (8): 0   ·   Decagons (10): 0   ·   15-gons: 0",
        "Level 2 contains only {3, 4, 6, 12}-gons. The pentagonal family waits for Level 3.",
        CORAL,
        value_size=44,
    )
    return im


def _frame_act4_l2_right_tri() -> Image.Image:
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 4: RIGHT TRIANGLES",
        "7,332 Exact Right Triangles — And a Pentagon Whisper",
        "Level 2 holds 448 distinct spreads, including 1:2:√5 and the pentagon half-triangle",
        "EP 0 · ACT 4 / 6",
        progress=0.64,
    )
    data = json.loads((WAVE_DIR / "right_triangles_triples_summary.json").read_text())
    top_sh = data["L2"]["top_shapes"][:8]
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(
        [72, 200, 1460, 1150], radius=16, fill=(8, 12, 20), outline=(56, 74, 108), width=2
    )
    d.text(
        (108, 236),
        "TOP RIGHT-TRIANGLE SHAPES IN LEVEL 2",
        fill=CYAN,
        font=_load_font(24, bold=True),
    )
    max_c = int(top_sh[0][1])
    for i, (lbl, cnt) in enumerate(top_sh):
        yy = 316 + i * 96
        bw = int(680 * (int(cnt) / max_c))
        d.text((108, yy), str(lbl), fill=WHITE, font=_load_font(24, bold=True))
        d.rectangle([660, yy + 2, 1340, yy + 38], fill=(22, 30, 46))
        d.rounded_rectangle([660, yy + 2, 660 + max(12, bw), yy + 38], radius=6, fill=GOLD)
        d.text((1356, yy + 2), f"{int(cnt):,}", fill=GOLD, font=_load_font(24, bold=True))

    draw_kpi_card(
        im,
        (1508, 200, 2488, 490),
        "TOTAL RIGHT △ (L2)",
        "7,332",
        "1,248 Thales-inscribed · 6,084 free-standing",
        CYAN,
        92,
    )
    draw_kpi_card(
        im,
        (1508, 530, 2488, 820),
        "PENTAGON WHISPER (BEFORE L3!)",
        "1 : φ : √(2+φ)",
        "Exact pentagon half-triangle already in L2!",
        MAGENTA,
        58,
    )
    draw_kpi_card(
        im,
        (1508, 860, 2488, 1150),
        "GOLDEN CONSTRUCTOR",
        "1 : 2 : √5",
        "Zero regular pentagons — yet their DNA exists.",
        GOLD,
        70,
    )
    draw_kpi_card(
        im,
        (72, 1188, 2488, 1340),
        "ABSENT INTEGER PYTHAGOREANS",
        "3:4:5 = 0   ·   5:12:13 = 0   ·   8:15:17 = 0   ·   Kepler (1:√φ:φ) = 0",
        "The Vesica speaks first in nested radicals — not integer Pythagorean triples.",
        CORAL,
        value_size=40,
    )
    return im


def _frame_act5_harmonics() -> Image.Image:
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 5: HARMONY & GOLD",
        "84 Harmonic Bundles vs. 50 Golden Sections in Level 2",
        "Projective cross-ratio −1 actually outnumbers φ before entering Level 3",
        "EP 0 · ACT 5 / 6",
        progress=0.82,
    )
    draw_plate_framed(
        im,
        load_plate("level2_all_goldens.png"),
        (72, 200, 1660, 1330),
        caption="Level 2 complete construction — all 50 exact golden sections (k_max = 3)",
        border_rgb=GOLD,
    )
    draw_kpi_card(
        im,
        (1708, 200, 2488, 540),
        "EXACT HARMONIC BUNDLES (L2)",
        "84",
        "(A, C; B, D) = −1  ·  SymPy zero_test = True",
        TEAL,
        96,
    )
    draw_kpi_card(
        im,
        (1708, 586, 2488, 926),
        "EXACT GOLDEN SECTIONS (L2)",
        "50",
        "34 explicit · max progressive range k = 3",
        GOLD,
        96,
    )
    draw_kpi_card(
        im,
        (1708, 972, 2488, 1330),
        "RATIO ON [ A B ] ALONE",
        "22 Harmonics",
        "Every Vesica line already resonates projectively.",
        VIOLET,
        58,
    )
    return im


def _frame_act6_cliff() -> Image.Image:
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 6: THE CLIFF",
        "Next: 50,281 Structures & 1.72 Billion Intersections",
        "One more step erupts into the Golden Galaxy of Level 3 — Episode 1",
        "EP 0 · ACT 6 / 6",
        progress=1.0,
    )
    draw_plate_framed(
        im,
        load_plate("l3_wonders/l3_totality_structures.png"),
        (72, 196, 2488, 1170),
        caption=(
            "Level 3 complete structure universe — 17,562 lines & 32,719 circles from 203 L2 pts"
        ),
        border_rgb=CYAN,
        mode="cover",
    )
    draw_kpi_card(
        im,
        (72, 1200, 2488, 1344),
        "UP NEXT  ·  EPISODE 1",
        "The Golden Galaxy & The Derivative Sieve  →  46,534,968 Exact Sections",
        "Peeling Thales parallel strips & pencils to isolate 576,830 φ-free first births.",
        GOLD,
        value_size=40,
    )
    return im


def main() -> None:
    """Render 6-frame QHD style & flow storyboard for Episode 0."""
    frames = [
        ("ACT 1 · SEED & HIERARCHY", _frame_act1_seed()),
        ("ACT 2 · L1 (4 EQUIL + 4 RIGHT)", _frame_act2_l1()),
        ("ACT 3 · L2 POLYGONS (564/26/15/2)", _frame_act3_l2_polygons()),
        ("ACT 4 · L2 RIGHT △ (7,332)", _frame_act4_l2_right_tri()),
        ("ACT 5 · 84 HARMONICS vs 50 φ", _frame_act5_harmonics()),
        ("ACT 6 · CLIFF TO LEVEL 3", _frame_act6_cliff()),
    ]
    out_png = _EP_DIR / "style_preview.png"
    save_contact_sheet_from_frames(frames, out_png)
    print(f"Wrote {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
