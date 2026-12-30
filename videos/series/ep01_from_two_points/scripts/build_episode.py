"""Build & assemble Episode 0: From Two Points (L0 -> L1 -> L2 Foundations)."""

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
    PANEL_RGB,
    SLATE,
    TEAL,
    VIOLET,
    WAVE_DIR,
    WHITE,
    assemble_episode_master,
    clamp01,
    draw_bullet_panel,
    draw_callout_banner,
    draw_hbar_chart,
    draw_kpi_card,
    draw_legend_strip,
    draw_plate_panzoom,
    draw_series_hud,
    draw_vbar_chart,
    load_act_timing,
    load_plate,
    new_series_canvas,
    rasterize_svg_plate,
    render_act_parallel,
    segment_is_valid,
    smoothstep,
)

from analyze_regular_polygons_all_levels import _find_pointset_ngons  # noqa: E402
from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402

SLUG = "ep01_from_two_points"
TL_PATH = _EP_DIR / "timeline.json"
SEG_DIR = _EP_DIR / "segments"

# Shared worker state initialized once per pool process
_STATE: dict[str, object] = {}


def _init_worker() -> None:
    if _STATE:
        return
    m1 = build_level(1)
    pts1 = [(float(p.x.evalf()), float(p.y.evalf())) for p in m1.points]
    m2 = build_level(2)
    pts2 = [(float(p.x.evalf()), float(p.y.evalf())) for p in m2.points]
    pts_ids = [m2[p].ID for p in m2.points]
    circs_xyr = [
        (float(c.center.x.evalf()), float(c.center.y.evalf()), float(c.radius.evalf()), m2[c].ID)
        for c in m2.circles
    ]
    polys2 = _find_pointset_ngons(pts2, pts_ids, circs_xyr, (3, 4, 6, 12))
    rt_sum = json.loads((WAVE_DIR / "right_triangles_triples_summary.json").read_text())
    _STATE["pts1"] = pts1
    _STATE["pts2"] = pts2
    _STATE["polys2"] = polys2
    _STATE["rt_sum"] = rt_sum
    _STATE["tl"] = json.loads(TL_PATH.read_text(encoding="utf-8"))
    _STATE["l2_showcase"] = rasterize_svg_plate(
        "l3_wonders/l2_regular_polygons_showcase.svg", width=2400
    )
    _STATE["l2_goldens"] = load_plate("level2_all_goldens.png")
    _STATE["l3_harm"] = rasterize_svg_plate("l3_wonders/l3_harmonics_towers.svg", width=2400)
    _STATE["l3_structs"] = load_plate("l3_wonders/l3_totality_structures.png")
    _STATE["l3_field"] = load_plate("l3_wonders/l3_totality_golden_field.png")


def _glob_prog(act_idx: int, frac: float) -> float:
    tl = _STATE["tl"]
    total = max(1.0, float(tl["total_frames"]))
    prev = sum(float(a["n_frames"]) for a in tl["acts"][:act_idx])
    cur = float(tl["acts"][act_idx]["n_frames"])
    return clamp01((prev + frac * cur) / total)


def _draw_arc_circle(
    d: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r: float,
    frac: float,
    color: tuple[int, int, int],
    width: int = 4,
) -> None:
    if frac <= 0.01:
        return
    if frac >= 0.999:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=width)
        return
    d.arc(
        [cx - r, cy - r, cx + r, cy + r],
        start=-90,
        end=-90 + 360.0 * clamp01(frac),
        fill=color,
        width=width,
    )


def _render_act1(args: tuple[int, int]) -> bytes:
    fi, nf = args
    frac = fi / max(1, nf - 1)
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 1: THE SEED",
        "From Two Points to One Point Seven Billion",
        "Joel David Hamkins's Oxford Hierarchy of Iterative Euclidean Constructions",
        "EP 0 · ACT 1 / 6",
        progress=_glob_prog(0, frac),
    )
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(
        [72, 184, 1340, 1180], radius=16, fill=PANEL_RGB, outline=(46, 62, 92), width=2
    )
    cx, cy, sc = 706.0, 682.0, 265.0

    # Progressive stroke of line AB and the two unit Vesica circles
    t_line = smoothstep((frac - 0.04) / 0.14)
    t_c1 = smoothstep((frac - 0.14) / 0.22)
    t_c2 = smoothstep((frac - 0.24) / 0.22)
    t_pts = smoothstep((frac - 0.40) / 0.16)

    if t_line > 0.01:
        span = 590.0 * t_line
        d.line([(cx - span, cy), (cx + span, cy)], fill=CYAN, width=3)
    ax, bx = cx - 0.5 * sc, cx + 0.5 * sc
    _draw_arc_circle(d, ax, cy, sc, t_c1, MAGENTA, width=5)
    _draw_arc_circle(d, bx, cy, sc, t_c2, MAGENTA, width=5)

    pts1: list[tuple[float, float]] = _STATE["pts1"]  # type: ignore[assignment]
    for i, (px, py) in enumerate(pts1):
        sx, sy = cx + px * sc, cy - py * sc
        if i < 2:
            d.ellipse([sx - 10, sy - 10, sx + 10, sy + 10], fill=GOLD)
            lbl = "A" if i == 0 else "B"
            d.text((sx - 8, sy + 18), lbl, fill=GOLD, font=_load_font(26, bold=True))
        elif t_pts > 0.05:
            r = 7.0 * t_pts
            d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=CYAN)

    draw_vbar_chart(
        im,
        (1388, 184, 2488, 1180),
        "ITERATIVE EUCLIDEAN HIERARCHY  (LOG₁₀ POINTS)",
        [
            ("L0", 2.0, "2", GOLD),
            ("L1", 6.0, "6", MAGENTA),
            ("L2", 203.0, "203", VIOLET),
            ("L3", 1.72e9, "~1.72B", CYAN),
        ],
        t_anim=max(0.0, (frac - 0.36) * 2.2),
        log_scale=True,
    )
    draw_callout_banner(
        im,
        (72, 1220, 2488, 1344),
        "SERIES PREMISE",
        "Zero Approximations   ·   Exact SymPy Proofs   ·   L0 → L1 → L2 → L3",
        border_rgb=GOLD,
        accent=GOLD,
        alpha=smoothstep(frac / 0.18),
    )
    return im.tobytes()


def _render_act2(args: tuple[int, int]) -> bytes:
    fi, nf = args
    frac = fi / max(1, nf - 1)
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 2: LEVEL 1",
        "Six Points, Four Equilaterals & Four Right Triangles",
        "One prime radical (√3) governs everything inside the Level-1 Vesica Piscis",
        "EP 0 · ACT 2 / 6",
        progress=_glob_prog(1, frac),
    )
    d = ImageDraw.Draw(im)
    pts1: list[tuple[float, float]] = _STATE["pts1"]  # type: ignore[assignment]
    # Build coordinate lookup by approximate coordinates
    p_a = (-0.5, 0.0)
    p_b = (0.5, 0.0)
    p_c = (-1.5, 0.0)
    p_d = (1.5, 0.0)
    h3 = math.sqrt(3.0) / 2.0
    p_e = (0.0, h3)
    p_f = (0.0, -h3)

    t_eq = smoothstep((frac - 0.24) / 0.24)
    t_rt = smoothstep((frac - 0.56) / 0.24)

    for side, title, accent in (
        (0, "ALL 4 EQUILATERAL TRIANGLES IN LEVEL 1", GOLD),
        (1, "ALL 4 THALES RIGHT TRIANGLES (30°–60°–90°)", TEAL),
    ):
        x0 = 72 if side == 0 else 1304
        x1 = 1256 if side == 0 else 2488
        d.rounded_rectangle(
            [x0, 184, x1, 1110], radius=16, fill=PANEL_RGB, outline=(46, 62, 92), width=2
        )
        d.text((x0 + 30, 210), title, fill=accent, font=_load_font(22, bold=True))
        cx, cy, sc = (x0 + x1) / 2.0, 672.0, 315.0
        ax, bx = cx - 0.5 * sc, cx + 0.5 * sc
        d.ellipse([ax - sc, cy - sc, ax + sc, cy + sc], outline=MAGENTA, width=3)
        d.ellipse([bx - sc, cy - sc, bx + sc, cy + sc], outline=MAGENTA, width=3)

        def _xy(
            pt: tuple[float, float], cx_: float = cx, cy_: float = cy, sc_: float = sc
        ) -> tuple[float, float]:
            return (cx_ + pt[0] * sc_, cy_ - pt[1] * sc_)

        if side == 0:
            # 2 free-standing side-1 cyan equilaterals: ABE, ABF
            for i, tri in enumerate(((p_a, p_b, p_e), (p_a, p_b, p_f))):
                if t_eq > i * 0.2:
                    d.polygon([_xy(p) for p in tri], outline=CYAN, width=5)
            # 2 inscribed side-sqrt(3) gold equilaterals: CEF, DFE
            for i, tri in enumerate(((p_c, p_e, p_f), (p_d, p_f, p_e))):
                if t_eq > 0.4 + i * 0.2:
                    d.polygon([_xy(p) for p in tri], outline=GOLD, width=5)
        else:
            # 4 Thales 30-60-90 right triangles inscribed on diameters of (A,B) and (B,A)
            tris = (
                (p_c, p_b, p_e, TEAL),
                (p_c, p_b, p_f, TEAL),
                (p_a, p_d, p_e, GOLD),
                (p_a, p_d, p_f, GOLD),
            )
            for i, (u, v, w, col) in enumerate(tris):
                if t_rt > i * 0.18:
                    d.polygon([_xy(u), _xy(v), _xy(w)], outline=col, width=5)

        for px, py in pts1:
            sx, sy = _xy((px, py))
            d.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=WHITE)

    draw_legend_strip(
        im,
        72,
        1140,
        [
            (MAGENTA, "L1 Vesica circles (A B), (B A)"),
            (CYAN, "2 free-standing equilaterals (side = 1): ABE, ABF"),
            (GOLD, "2 inscribed equilaterals (side = √3): CEF, DFE"),
            (TEAL, "4 Thales 30°–60°–90° right triangles"),
        ],
    )
    draw_callout_banner(
        im,
        (72, 1212, 2488, 1344),
        "LEVEL 1 EXACT COUNTS",
        "6 Points   ·   1 Line   ·   2 Circles   ·   4 Equilaterals  "
        " ·   4 Right △   ·   0 Goldens",
        border_rgb=MAGENTA,
        accent=MAGENTA,
    )
    return im.tobytes()


def _render_act3(args: tuple[int, int]) -> bytes:
    fi, nf = args
    frac = fi / max(1, nf - 1)
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 3: LEVEL 2 POLYGONS",
        "Complete Regular Polygons of Level 2 (203 Points)",
        "Exhaustive point-set census (free-standing + inscribed): "
        "{3, 4, 6, 12} — zero 5, 8, 10, 15",
        "EP 0 · ACT 3 / 6",
        progress=_glob_prog(2, frac),
    )
    d = ImageDraw.Draw(im)
    polys2: dict[int, dict[str, object]] = _STATE["polys2"]  # type: ignore[assignment]
    if frac < 0.72:
        specs = (
            (3, "3-GONS: 564 EXACT", "36 inscribed · 528 free-standing", CYAN),
            (4, "4-GONS: 26 SQUARES", "16 inscribed · 10 free-standing", TEAL),
            (6, "6-GONS: 15 HEXAGONS", "14 inscribed · 1 free-standing", GOLD),
            (12, "12-GONS: 2 DODECAGONS", "2 inscribed · 0 free-standing", VIOLET),
        )
        cw, gap = 582, 29
        for idx, (n, title, sub, col) in enumerate(specs):
            x0 = 72 + idx * (cw + gap)
            x1 = x0 + cw
            y0, y1 = 186, 1144
            d.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=PANEL_RGB, outline=col, width=2)
            d.text((x0 + 24, y0 + 22), title, fill=col, font=_load_font(22, bold=True))
            d.text((x0 + 24, y0 + 56), sub, fill=SLATE, font=_load_font(18))

            items = list(polys2[n])  # type: ignore[index]
            show_n = int(round(len(items) * smoothstep((frac - idx * 0.08) / 0.34)))
            cap_n = 36 if n == 3 else (26 if n == 4 else (15 if n == 6 else 2))
            shown = items[: min(show_n, cap_n)]
            all_pts = [p for poly in items[:cap_n] for p in poly["pts_xy"]]  # type: ignore[index]
            if all_pts:
                max_abs = max((max(abs(p[0]), abs(p[1])) for p in all_pts), default=2.0)
                sc = min(235.0 / max(1.0, max_abs), 82.0)
                cx, cy = (x0 + x1) / 2.0, y0 + 500.0
                for vx in (-0.5, 0.5):
                    d.ellipse(
                        [cx + vx * sc - sc, cy - sc, cx + vx * sc + sc, cy + sc],
                        outline=(110, 50, 120),
                        width=2,
                    )
                for p_entry in shown:
                    p_xy: list[list[float]] = p_entry["pts_xy"]  # type: ignore[assignment]
                    pts_px = [(cx + p[0] * sc, cy - p[1] * sc) for p in p_xy]
                    d.polygon(pts_px, outline=col, width=2 if n <= 4 else 3)
            d.text(
                (x0 + 24, y1 - 38),
                "Rendered from live build_level(2)",
                fill=SLATE,
                font=_load_font(16),
            )
    else:
        plate: Image.Image = _STATE["l2_showcase"]  # type: ignore[assignment]
        t_p = smoothstep((frac - 0.72) / 0.28)
        draw_plate_panzoom(
            im,
            plate,
            (72, 184, 2488, 1146),
            zoom=1.0 + 0.06 * t_p,
            caption="Complete Level-2 Regular Polygon Atlas — inscribed vs. free-standing",
            border_rgb=VIOLET,
            mode="fit",
        )

    draw_callout_banner(
        im,
        (72, 1200, 2488, 1344),
        "HARD CEILING AT LEVEL 2  (EVEN FREE-STANDING)",
        "Pentagons (5): 0    ·    Octagons (8): 0    ·    Decagons (10): 0    ·    15-gons: 0",
        border_rgb=CORAL,
        accent=CORAL,
    )
    return im.tobytes()


def _render_act4(args: tuple[int, int]) -> bytes:
    fi, nf = args
    frac = fi / max(1, nf - 1)
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 4: RIGHT TRIANGLES",
        "7,332 Exact Right Triangles — And a Pentagon Whisper",
        "Level 2 holds 448 distinct spreads, including 1:2:√5 and the pentagon half-triangle",
        "EP 0 · ACT 4 / 6",
        progress=_glob_prog(3, frac),
    )
    rt = _STATE["rt_sum"]
    l2_shapes = rt["L2"]["top_shapes"][:8]
    rows: list[tuple[str, float, str]] = [
        (str(lbl), float(cnt), str(int(cnt))) for lbl, cnt in l2_shapes
    ]

    draw_hbar_chart(
        im,
        (72, 184, 1590, 1170),
        "TOP RIGHT-TRIANGLE SHAPES IN LEVEL 2",
        rows,
        t_anim=max(0.0, frac * 2.0),
        accent=GOLD,
    )
    draw_kpi_card(
        im,
        (1628, 184, 2488, 464),
        "TOTAL RIGHT △  (L2)",
        "7,332",
        "1,248 Thales-inscribed  ·  6,084 free-standing",
        accent=CYAN,
        value_size=76,
        alpha=smoothstep((frac - 0.05) / 0.2),
    )
    draw_kpi_card(
        im,
        (1628, 496, 2488, 816),
        "PENTAGON WHISPER (BEFORE L3!)",
        "1 : φ : √(2+φ)",
        "Exact pentagon half-triangle already in L2!",
        accent=MAGENTA,
        value_size=54,
        alpha=smoothstep((frac - 0.42) / 0.24),
    )
    draw_kpi_card(
        im,
        (1628, 848, 2488, 1170),
        "GOLDEN CONSTRUCTOR",
        "1 : 2 : √5",
        "Zero regular pentagons — yet their DNA exists.",
        accent=GOLD,
        value_size=58,
        alpha=smoothstep((frac - 0.56) / 0.24),
    )
    draw_callout_banner(
        im,
        (72, 1206, 2488, 1344),
        "ABSENT INTEGER PYTHAGOREANS",
        "3:4:5 = 0   ·   5:12:13 = 0   ·   8:15:17 = 0   ·   Kepler (1:√φ:φ) = 0",
        border_rgb=CORAL,
        accent=CORAL,
    )
    return im.tobytes()


def _render_act5(args: tuple[int, int]) -> bytes:
    fi, nf = args
    frac = fi / max(1, nf - 1)
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 5: HARMONY & GOLD",
        "84 Harmonic Bundles vs. 50 Golden Sections in Level 2",
        "Projective cross-ratio −1 actually outnumbers φ before entering Level 3",
        "EP 0 · ACT 5 / 6",
        progress=_glob_prog(4, frac),
    )
    if frac < 0.68:
        plate: Image.Image = _STATE["l2_goldens"]  # type: ignore[assignment]
        draw_plate_panzoom(
            im,
            plate,
            (72, 184, 1660, 1344),
            zoom=1.0 + 0.14 * smoothstep(frac / 0.68),
            caption=(
                "GEOMETOR Level 2 — All 50 Exact Golden Sections (203 pts · 10 lines · 16 circles)"
            ),
            border_rgb=GOLD,
            mode="fit",
        )
    else:
        plate = _STATE["l3_harm"]  # type: ignore[assignment]
        draw_plate_panzoom(
            im,
            plate,
            (72, 184, 1660, 1344),
            zoom=1.0 + 0.08 * smoothstep((frac - 0.68) / 0.32),
            caption="Harmonic Bundles & Concentric Polygon Towers (SymPy zero_test = True)",
            border_rgb=TEAL,
            mode="fit",
        )

    draw_kpi_card(
        im,
        (1700, 184, 2488, 536),
        "EXACT HARMONIC BUNDLES (L2)",
        "84",
        "(A, C; B, D) = −1  ·  SymPy zero_test = True",
        accent=TEAL,
        value_size=92,
        alpha=smoothstep((frac - 0.06) / 0.2),
    )
    draw_kpi_card(
        im,
        (1700, 568, 2488, 920),
        "EXACT GOLDEN SECTIONS (L2)",
        "50",
        "34 explicit · max progressive range k = 3",
        accent=GOLD,
        value_size=92,
        alpha=smoothstep((frac - 0.28) / 0.22),
    )
    draw_kpi_card(
        im,
        (1700, 952, 2488, 1344),
        "HARMONICS ON [A B] ALONE",
        "22 Harmonics",
        "Every Vesica line already resonates projectively.",
        accent=VIOLET,
        value_size=62,
        alpha=smoothstep((frac - 0.44) / 0.22),
    )
    return im.tobytes()


def _render_act6(args: tuple[int, int]) -> bytes:
    fi, nf = args
    frac = fi / max(1, nf - 1)
    im = new_series_canvas()
    draw_series_hud(
        im,
        "EPISODE 0  ·  ACT 6: THE CLIFF",
        "Next: 50,281 Structures & 1.72 Billion Intersections",
        "One more step erupts into the Golden Galaxy of Level 3 — Episode 1",
        "EP 0 · ACT 6 / 6",
        progress=_glob_prog(5, frac),
    )
    structs: Image.Image = _STATE["l3_structs"]  # type: ignore[assignment]
    field: Image.Image = _STATE["l3_field"]  # type: ignore[assignment]
    if frac < 0.48:
        draw_plate_panzoom(
            im,
            structs,
            (72, 184, 2488, 1184),
            zoom=1.0 + 0.22 * smoothstep(frac / 0.48),
            caption=(
                "Level 3 complete structure universe — 17,562 lines & "
                "32,719 circles from 203 L2 pts"
            ),
            border_rgb=MAGENTA,
            mode="cover",
        )
    else:
        t = smoothstep((frac - 0.48) / 0.52)
        draw_plate_panzoom(
            im,
            field,
            (72, 184, 2488, 1184),
            zoom=1.0 + 0.18 * t,
            caption=(
                "Level 3 certified Golden Galaxy — 46,534,968 exact sections (0 false positives)"
            ),
            border_rgb=GOLD,
            mode="cover",
        )

    draw_bullet_panel(
        im,
        (72, 1212, 2488, 1348),
        "UP NEXT  ·  EPISODE 1",
        [
            (
                "The Golden Galaxy & The Derivative Sieve  —  46,534,968 Exact "
                "Sections  ·  Zero False Positives",
                GOLD,
            )
        ],
        font_size=26,
    )
    return im.tobytes()


ACTS = (
    ("hamkins_seed", _render_act1),
    ("level1_vesica_awakens", _render_act2),
    ("level2_regular_polygons", _render_act3),
    ("level2_right_triangles", _render_act4),
    ("level2_harmonics_and_goldens", _render_act5),
    ("cliff_to_level3", _render_act6),
)


def main() -> None:
    """Render all 6 Episode 0 acts (skipping valid existing segments) and assemble master MP4."""
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    for idx, (aid, fn) in enumerate(ACTS):
        act = load_act_timing(TL_PATH, aid)
        out_mp4 = SEG_DIR / str(act["mp4"])
        contact_png = SEG_DIR / f"act_{idx + 1:02d}_{aid}_contact.png"
        n_frames = int(act["n_frames"])
        if segment_is_valid(out_mp4, n_frames) and contact_png.is_file():
            print(f"SKIP valid {out_mp4.name} ({n_frames}f)")
            continue
        print(f"RENDER {out_mp4.name} ({n_frames}f)...")
        render_act_parallel(out_mp4, contact_png, n_frames, fn, init_fn=_init_worker)

    hero = load_plate("level2_all_goldens.png")
    assemble_episode_master(
        ep_dir=_EP_DIR,
        slug=SLUG,
        title="GEOMETOR Levels — Ep 0: From Two Points (L0 → L1 → L2)",
        ep_num=0,
        chapter_titles={
            "hamkins_seed": "Hamkins's Oxford Hierarchy — Two Seeds (A, B)",
            "level1_vesica_awakens": "Level 1 Vesica — 4 Equilaterals & 4 Thales Right △",
            "level2_regular_polygons": "Level 2 Regular Polygons (564 / 26 / 15 / 2)",
            "level2_right_triangles": "7,332 Right Triangles & The Pentagon Whisper",
            "level2_harmonics_and_goldens": "84 Harmonic Bundles vs. 50 Golden Sections",
            "cliff_to_level3": "The Cliff to Level 3 — 50,281 Structures",
        },
        description_intro=(
            "Before leaping into Level 3's 1.72-billion-point Golden Galaxy, Episode 0 explores "
            "the astonishing richness already alive inside Levels 0, 1, and 2 — all exact SymPy."
        ),
        key_metrics=[
            "2 → 6 → 203 → ~1.72B intersections (Hamkins iterative Euclidean hierarchy)",
            "Level 1: 4 equilateral triangles + 4 Thales 30°–60°–90° right triangles",
            "Level 2 polygons: 564 triangles, 26 squares, 15 hexagons, 2 dodecagons (0 pentagons)",
            "Level 2 right triangles: 7,332 across 448 spreads (incl. 1:2:√5 & 1:φ:√(2+φ))",
            "Level 2 harmony & gold: 84 exact harmonic bundles vs. 50 golden sections (k_max = 3)",
        ],
        tags=[
            "GEOMETOR",
            "Euclidean geometry",
            "Vesica Piscis",
            "regular polygons",
            "golden ratio",
            "SymPy",
            "Joel David Hamkins",
        ],
        hero_img=hero,
        thumb_kicker="GEOMETOR LEVELS  ·  EPISODE 0",
        thumb_title="FROM TWO POINTS",
        thumb_sub="L0 → L1 → L2 Foundations  ·  564/26/15/2 Polygons  ·  84 Harmonics",
    )


if __name__ == "__main__":
    main()
