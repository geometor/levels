"""Render Act 4 (tier_b_provenance) — 148 MB .npz schema & lazy exact SymPy reconstruction."""

from __future__ import annotations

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
    draw_code_card,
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

_RECON_SNIPPET = [
    "def reconstruct_section_points(npz_path, section_idx, lines, circles):",
    "    data = np.load(npz_path)",
    "    line_obj = sp.sympify(lines[int(data['rep_line_idx'])])",
    "    for raw_idx in data['triples'][section_idx]:",
    "        k, sid = int(data['pt_kind'][raw_idx]), int(data['pt_struct_id'][raw_idx])",
    "        sobj = sp.sympify(lines[sid] if k == 0 else circles[sid])",
    "        pt = _exact_point_for_record(line_obj, sobj, data['pt_branch'][raw_idx])",
    "    return (P0, P1, P2)  # exact closed-form SymPy Point2D",
]


def _draw_schema_table(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Draw crisp Tier B .npz binary schema table."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1], radius=16, fill=(9, 13, 22, 240), outline=(*CYAN, 165), width=2
    )
    od.text(
        (x0 + 34, y0 + 26),
        "TIER B PROVENANCE  ·  sections/orbit_0000..4448.npz",
        fill=CYAN,
        font=_load_font(23, bold=True),
    )
    rows = [
        ("pt_kind", "int8", "0 = Line  ·  1 = Circle", TEAL),
        ("pt_struct_id", "int32", "Index into l3_structures.json (50,281)", GOLD),
        ("pt_branch", "int8", "Which of 2 circle intersections (±1)", VIOLET),
        ("pt_s", "float64", "Sorted 1D coordinate along carrier line", CYAN),
        ("pt_x, pt_y", "float64", "Fast HDR plotting coordinates", SLATE),
        ("triples", "int32[N,3]", "Certified (i, j, k) golden section rows", MAGENTA),
    ]
    f_k = _load_font(25, bold=True)
    f_t = _load_font(22, bold=True)
    f_d = _load_font(22)
    for ri, (name, dtype, desc, col) in enumerate(rows):
        ra = smoothstep((u - ri * 0.09) / 0.25)
        yy = y0 + 96 + ri * 98
        od.rounded_rectangle(
            [x0 + 30, yy, x1 - 30, yy + 78],
            radius=10,
            fill=(16, 22, 36, int(235 * ra)),
            outline=(*col, int(130 * ra)),
            width=2,
        )
        od.text((x0 + 54, yy + 22), name, fill=(*col, int(255 * ra)), font=f_k)
        od.text((x0 + 320, yy + 24), dtype, fill=(*WHITE, int(225 * ra)), font=f_t)
        od.text((x0 + 510, yy + 24), desc, fill=(*SLATE, int(245 * ra)), font=f_d)

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _draw_lineage_flow(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Animate integer pointer record expanding into exact SymPy radical and Vesica seeds."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    steps = [
        ("INTEGER POINTER", "(L 12288, C 28766, br +1)", "6 bytes on disk", CYAN),
        ("LAZY SYMPY SOLVE", "intersect_2d(carrier, struct)", "Exact radical algebra", VIOLET),
        ("CLOSED-FORM PROOF", "y = √3/(2φ) · err = 0.00e+00", "100% exact Point2D", GOLD),
        ("ANCESTOR DAG", "→ L2 circles → seeds A, B", "Full Euclidean lineage", MAGENTA),
    ]
    cw = 520
    gap = (x1 - x0 - 4 * cw) / 3.0
    yy = (y0 + y1) * 0.5 - 108
    for i, (k, v, d, col) in enumerate(steps):
        a = smoothstep((u - i * 0.17) / 0.28)
        bx0 = x0 + i * (cw + gap)
        od.rounded_rectangle(
            [bx0, yy, bx0 + cw, yy + 216],
            radius=16,
            fill=(11, 16, 28, int(240 * a)),
            outline=(*col, int(210 * a)),
            width=3,
        )
        od.text((bx0 + 26, yy + 24), k, fill=(*col, int(255 * a)), font=_load_font(20, bold=True))
        od.text((bx0 + 26, yy + 84), v, fill=(*WHITE, int(255 * a)), font=_load_font(21, bold=True))
        od.text((bx0 + 26, yy + 150), d, fill=(*SLATE, int(240 * a)), font=_load_font(20))
        if i < 3:
            ax0 = bx0 + cw + 8
            ax1 = bx0 + cw + gap - 8
            ay = yy + 108
            od.line([(ax0, ay), (ax1, ay)], fill=(*GOLD, int(220 * a)), width=4)
            od.polygon(
                [(ax1, ay), (ax1 - 14, ay - 10), (ax1 - 14, ay + 10)], fill=(*GOLD, int(220 * a))
            )
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _render_frame(idx: int) -> tuple[int, bytes]:
    dur = float(_CFG["dur"])
    t = idx / 30.0
    c1s, c1e = _CFG["c1"]
    c2s, _c2e = _CFG["c2"]

    im = new_canvas()
    if t < c2s:
        u = clamp01((t - c1s) / max(0.5, c1e - c1s))
        draw_hud(
            im,
            "ACT IV  ·  TIER B PROVENANCE",
            "10.69 Million Exact Points in Just 148 Megabytes",
            "Exact integer pointers replace 2 TB of expanded nested-radical expression trees",
            "ACT 4 / 8",
            progress=t / dur,
        )
        _draw_schema_table(im, (72, 200, 1340, 916), u)
        draw_stat_card(
            im, (72, 956, 690, 1140), "DISK FOOTPRINT", "148 MB", "4,449 .npz archives", TEAL, 66
        )
        draw_stat_card(
            im,
            (722, 956, 1340, 1140),
            "COMPRESSION RATIO",
            "13,500×",
            "vs ~2 TB SymPy trees",
            GOLD,
            66,
        )
        draw_stat_card(
            im,
            (72, 1168, 1340, 1330),
            "UNIQUE GOLDEN POINTS STORED",
            "10,694,683",
            "0.62% of Level 3's ~1.72B intersections",
            VIOLET,
            52,
        )
        draw_plate_framed(
            im,
            load_plate("l3_wonders/l3_totality_golden_field.png"),
            (1384, 200, 2488, 1330),
            zoom=1.02 + 0.1 * u,
            caption=(
                "All 10.69M unique golden points rendered directly "
                "from 148 MB of Tier B archives"
            ),
            border_rgb=GOLD,
        )
    else:
        u = clamp01((t - c2s) / max(0.5, dur - c2s))
        draw_hud(
            im,
            "ACT IV  ·  LAZY EXACTNESS",
            "Resolve Any Point Back to Exact SymPy On Demand",
            "Compact on disk · Infinite precision whenever inspected · "
            "Complete ancestor DAG to A, B",
            "ACT 4 / 8",
            progress=t / dur,
        )
        _draw_lineage_flow(im, (72, 200, 2488, 520), u)
        draw_code_card(
            im,
            (72, 560, 2488, 1152),
            "src/geometor/levels/l3_fast_scan.py  ·  reconstruct_section_points()",
            _RECON_SNIPPET,
            highlight_rows=(4, 6),
            reveal_frac=smoothstep(u / 0.45),
            font_size=26,
        )
        draw_stat_card(
            im,
            (72, 1188, 2488, 1330),
            "VERIFICATION GUARANTEE",
            "100% Symbolically Reconstructable  ·  err = 0.00e+00",
            "Every star, polygon vertex, kiss point, and tangent hub traces "
            "all the way back to Level 0 seeds A and B.",
            GOLD,
            40,
        )

    return idx, im.tobytes()


def main() -> None:
    """Render Act 4 QHD segment and 6-frame contact sheet."""
    act = load_act_timing("tier_b_provenance")
    n_frames = int(act["n_frames"])
    dur = float(act["duration_sec"])
    c1 = cue_window(act, "NPZ_SCHEMA", 0.6, dur * 0.55)
    c2 = cue_window(act, "LAZY_RECONSTRUCTION", c1[1], dur)
    _CFG.update({"n_frames": n_frames, "dur": dur, "c1": c1, "c2": c2})

    out_mp4 = SEGMENTS_DIR / "act_04_tier_b_provenance.mp4"
    contact_png = SEGMENTS_DIR / "act_04_tier_b_provenance_contact.png"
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
