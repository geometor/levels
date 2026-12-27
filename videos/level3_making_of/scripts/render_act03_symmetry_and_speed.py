"""Render Act 3 (symmetry_and_speed) — D2 orbits, NumPy/mp60, live C99 sweep & SymPy proof."""

from __future__ import annotations

import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from mo_common import (  # noqa: E402
    CYAN,
    GOLD,
    MAGENTA,
    PHI,
    SECTIONS_DIR,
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

_C99_SNIPPET = [
    "// src/geometor/levels/l3_fast_scan.py  (compiled C99 -O3)",
    "double gap = ratio * d1;          // ratio = phi or 1/phi",
    "double tol = rel_tol * gap + abs_tol;",
    "double tgt_lo = sj + gap - tol, tgt_hi = sj + gap + tol;",
    "while (lo < n && s[lo] < tgt_lo) lo++;   // monotonic!",
    "while (hi < n && s[hi] <= tgt_hi) hi++;",
    "for (int64_t k = lo; k < hi; k++)",
    "    emit_triple(i, j, k);         // O(n^2) amortized",
]


def _load_orbit_3265_window() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Load real sorted 1D coordinates & sample golden triples from orbit_3265.npz."""
    with np.load(SECTIONS_DIR / "orbit_3265.npz") as z:
        pts = np.asarray(z["pt_s"], dtype=np.float64)
        triples = np.asarray(z["triples"], dtype=np.int32)
    # Pick a crisp central window of ~42 distinct well-spaced points with real golden hits
    med = float(np.median(pts))
    span = 2.6
    mask = (pts >= med - span) & (pts <= med + span)
    idxs = np.nonzero(mask)[0]
    if len(idxs) > 48:
        idxs = idxs[:48]
    idx_map = {int(old): new for new, old in enumerate(idxs.tolist())}
    sub_pts = pts[idxs]
    sub_triples: list[tuple[int, int, int]] = []
    for row in triples:
        i0, i1, i2 = int(row[0]), int(row[1]), int(row[2])
        if i0 in idx_map and i1 in idx_map and i2 in idx_map:
            sub_triples.append((idx_map[i0], idx_map[i1], idx_map[i2]))
            if len(sub_triples) >= 24:
                break
    return sub_pts, sub_triples


def _draw_d2_folding(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Animate Klein D2 symmetry folding 4 quadrants into 1 canonical orbit."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1], radius=16, fill=(9, 13, 22, 238), outline=(*MAGENTA, 160), width=2
    )
    od.text(
        (x0 + 36, y0 + 26),
        "EXACT KLEIN D₂ SYMMETRY  —  (x, ±y), (−x, ±y)",
        fill=MAGENTA,
        font=_load_font(23, bold=True),
    )

    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5 + 24
    rad = 310
    od.line([(cx - rad - 50, cy), (cx + rad + 50, cy)], fill=(80, 100, 135, 200), width=2)
    od.line([(cx, cy - rad - 50), (cx, cy + rad + 50)], fill=(80, 100, 135, 200), width=2)
    # Vesica ghost
    vr = 110
    od.ellipse(
        [cx - 1.5 * vr, cy - vr, cx + 0.5 * vr, cy + vr], outline=(255, 77, 255, 90), width=2
    )
    od.ellipse(
        [cx - 0.5 * vr, cy - vr, cx + 1.5 * vr, cy + vr], outline=(255, 77, 255, 90), width=2
    )

    fold = smoothstep((u - 0.25) / 0.55)
    # Canonical line in Q1 + 3 mirrors
    angles = [24, 39, 53, 68, 14]
    for ai, ang_deg in enumerate(angles):
        ang = math.radians(ang_deg)
        p0x, p0y = 40 + ai * 26, 20 + ai * 18
        p1x, p1y = p0x + math.cos(ang) * 240, p0y + math.sin(ang) * 240
        # Canonical (solid gold)
        od.line([(cx + p0x, cy - p0y), (cx + p1x, cy - p1y)], fill=(*GOLD, 255), width=5)
        # 3 mirrored copies folding inward toward canonical Q1
        for sx, sy, col in ((-1, 1, CYAN), (1, -1, VIOLET), (-1, -1, TEAL)):
            mx0 = p0x * (sx * (1.0 - fold) + 1.0 * fold)
            my0 = p0y * (sy * (1.0 - fold) + 1.0 * fold)
            mx1 = p1x * (sx * (1.0 - fold) + 1.0 * fold)
            my1 = p1y * (sy * (1.0 - fold) + 1.0 * fold)
            a_m = int(215 * (1.0 - 0.65 * fold))
            od.line([(cx + mx0, cy - my0), (cx + mx1, cy - my1)], fill=(*col, a_m), width=3)

    od.text(
        (cx + 120, cy - rad - 34),
        "Canonical Orbit  (solve 1×)",
        fill=GOLD,
        font=_load_font(22, bold=True),
    )
    od.text((cx - rad - 30, cy - rad - 34), "Mirror −x", fill=CYAN, font=_load_font(20))
    od.text((cx + 120, cy + rad + 10), "Mirror −y", fill=VIOLET, font=_load_font(20))
    od.text((cx - rad - 30, cy + rad + 10), "Rotate 180°", fill=TEAL, font=_load_font(20))

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _draw_two_pointer_sweep(
    im: Image.Image,
    box: tuple[int, int, int, int],
    pts: np.ndarray,
    triples: list[tuple[int, int, int]],
    u: float,
) -> None:
    """Animate live monotonic two-pointer scan over real sorted points from orbit_3265.npz."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1], radius=16, fill=(8, 12, 20, 240), outline=(*GOLD, 180), width=2
    )
    od.text(
        (x0 + 36, y0 + 24),
        "LIVE C99 MONOTONIC TWO-POINTER SWEEP  ·  REAL DATA: orbit_3265.npz",
        fill=GOLD,
        font=_load_font(22, bold=True),
    )

    lx0, lx1 = x0 + 70, x1 - 70
    ay = y0 + 260
    pmin, pmax = float(pts.min()), float(pts.max())
    span = max(1e-9, pmax - pmin)

    def to_x(v: float) -> float:
        return lx0 + ((v - pmin) / span) * (lx1 - lx0)

    # Number line
    od.line([(lx0, ay), (lx1, ay)], fill=(80, 104, 142, 220), width=4)
    for pv in pts:
        xx = to_x(float(pv))
        od.ellipse([xx - 5, ay - 5, xx + 5, ay + 5], fill=(120, 145, 185, 220))

    # Pick current active golden triple based on u
    if triples:
        t_pos = clamp01(u) * len(triples)
        active_idx = min(len(triples) - 1, int(t_pos))
        # Draw already discovered golden spans softly
        for k_prev in range(active_idx):
            pi, pj, pk = triples[k_prev]
            xi, xj, xk = to_x(float(pts[pi])), to_x(float(pts[pj])), to_x(float(pts[pk]))
            od.arc([xi, ay - 75, xk, ay + 75], 180, 360, fill=(255, 209, 102, 55), width=2)
            od.ellipse([xj - 4, ay - 4, xj + 4, ay + 4], fill=(255, 209, 102, 120))

        ai, aj, ak = triples[active_idx]
        si, sj, sk = float(pts[ai]), float(pts[aj]), float(pts[ak])
        xi, xj, xk = to_x(si), to_x(sj), to_x(sk)
        d1 = sj - si
        d2 = sk - sj
        ratio = d2 / d1 if d1 > 1e-12 else PHI
        # Target window band around xk
        band_w = 24
        od.rectangle(
            [xk - band_w, ay - 38, xk + band_w, ay + 38],
            fill=(0, 245, 212, 55),
            outline=(*TEAL, 200),
            width=2,
        )
        od.line([(xi, ay), (xj, ay)], fill=(*CYAN, 255), width=8)
        od.line([(xj, ay), (xk, ay)], fill=(*GOLD, 255), width=8)
        for xx, lbl, col, dy in (
            (xi, f"i={ai}", CYAN, -82),
            (xj, f"j={aj}", WHITE, 32),
            (xk, f"k={ak} (HIT)", GOLD, -82),
        ):
            od.ellipse(
                [xx - 10, ay - 10, xx + 10, ay + 10], fill=(*col, 255), outline=WHITE, width=2
            )
            od.text((xx - 26, ay + dy), lbl, fill=col, font=_load_font(21, bold=True))

        f_m = _load_font(23, bold=True)
        ratio_lbl = "φ" if abs(ratio - PHI) < 0.1 else "1/φ"
        od.text(
            (x0 + 70, y0 + 368),
            f"d₁ = {d1:.6f}  ·  d₂ = {d2:.6f}  ·  d₂ / d₁ = {ratio:.6f}  (target: {ratio_lbl})",
            fill=TEAL,
            font=f_m,
        )
        od.text(
            (x0 + 70, y0 + 412),
            "orbit_3265 total:  7,387 sorted pts  →  139,814 exact golden triples",
            fill=SLATE,
            font=_load_font(21),
        )

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _draw_waterfall(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Draw animated 4-stage timing waterfall built from exact orbit_results.jsonl means."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1], radius=16, fill=(9, 13, 22, 238), outline=(*CYAN, 150), width=2
    )
    od.text(
        (x0 + 36, y0 + 26),
        "MEASURED MEAN TIME PER ORBIT  (4,449 ORBITS · 194.79 s TOTAL)",
        fill=CYAN,
        font=_load_font(23, bold=True),
    )

    stages = [
        ("STAGE 1–2  NumPy + mp60 Intersect", 3.31, 1.7, CYAN, "1.18B incidences"),
        ("STAGE 3    C99 Two-Pointer Screen", 36.08, 18.5, TEAL, "O(n²) monotonic sweep"),
        ("STAGE 4a   60-digit mpmath Filter", 47.06, 24.2, VIOLET, "1e-35 tolerance"),
        ("STAGE 4b   Exact 1D SymPy zero_test", 108.19, 55.5, GOLD, "0 false positives"),
    ]
    bx0 = x0 + 540
    bw_max = x1 - bx0 - 250
    max_s = 120.0
    f_l = _load_font(24, bold=True)
    f_v = _load_font(24, bold=True)
    f_s = _load_font(20)
    for si, (lbl, sec, pct, col, note) in enumerate(stages):
        yy = y0 + 130 + si * 150
        su = smoothstep((u - si * 0.14) / 0.28)
        od.text((x0 + 36, yy + 6), lbl, fill=WHITE, font=f_l)
        od.text((x0 + 36, yy + 42), note, fill=SLATE, font=f_s)
        od.rectangle([bx0, yy + 8, bx0 + bw_max, yy + 66], fill=(20, 28, 44, 220))
        bw = int(max(12, bw_max * (sec / max_s)) * su)
        od.rounded_rectangle([bx0, yy + 8, bx0 + bw, yy + 66], radius=6, fill=(*col, 235))
        od.text((bx0 + bw + 20, yy + 20), f"{sec:6.2f} s   ({pct:4.1f}%)", fill=col, font=f_v)

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _render_frame(idx: int) -> tuple[int, bytes]:
    dur = float(_CFG["dur"])
    t = idx / 30.0
    c1s, c1e = _CFG["c1"]
    c2s, c2e = _CFG["c2"]
    c3s, c3e = _CFG["c3"]
    c4s, _c4e = _CFG["c4"]
    pts: np.ndarray = _CFG["pts"]
    triples: list[tuple[int, int, int]] = _CFG["triples"]

    im = new_canvas()
    if t < c2s:
        u = clamp01((t - c1s) / max(0.5, c1e - c1s))
        draw_hud(
            im,
            "ACT III  ·  SYMMETRY & SPEED",
            "Exact Klein D₂ Folding: Nearly 4× Free Speedup",
            "Zero approximation — every canonical orbit maps bijectively onto 1, 2, or 4 lines",
            "ACT 3 / 8",
            progress=t / dur,
        )
        _draw_d2_folding(im, (72, 200, 1520, 1320), u)
        draw_stat_card(
            im,
            (1564, 220, 2488, 470),
            "FULL LEVEL 3 LINES",
            "17,562",
            "All unique carrier lines",
            CYAN,
            86,
        )
        draw_stat_card(
            im,
            (1564, 514, 2488, 764),
            "CANONICAL D₂ ORBITS",
            "4,449",
            "Bijective exact quotient",
            GOLD,
            86,
        )
        draw_stat_card(
            im,
            (1564, 808, 2488, 1058),
            "EXACT REDUCTION",
            "3.95×",
            "Zero geometry discarded",
            TEAL,
            86,
        )
        draw_stat_card(
            im,
            (1564, 1102, 2488, 1320),
            "MULTIPLICITY CHECK",
            "Σ m = 17,562",
            "100% lossless expansion",
            MAGENTA,
            56,
        )
    elif t < c3s:
        u = clamp01((t - c2s) / max(0.5, c2e - c2s))
        draw_hud(
            im,
            "ACT III  ·  STAGES 1 & 2",
            "Vectorized NumPy + 60-Digit mpmath Escalation",
            "Fast float64 intersections with automatic high-precision guards "
            "near tangencies & clusters",
            "ACT 3 / 8",
            progress=t / dur,
        )
        # Funnel stage cards
        draw_stat_card(
            im,
            (72, 230, 820, 560),
            "VECTORIZED NUMPY",
            "3.31 s",
            "Mean per orbit (1.7% total)",
            CYAN,
            86,
        )
        draw_stat_card(
            im,
            (900, 230, 1656, 560),
            "NEAR-TANGENCY GUARD",
            "disc < 1e-7",
            "Escalated straight to mp60",
            VIOLET,
            62,
        )
        draw_stat_card(
            im,
            (1736, 230, 2488, 560),
            "CLUSTER GUARD",
            "gap < 1e-8",
            "60-digit exact resolution",
            TEAL,
            62,
        )
        draw_code_card(
            im,
            (72, 620, 2488, 1260),
            "src/geometor/levels/l3_fast_scan.py  ·  Precision Constants",
            [
                "_MP_DPS               = 60        # 60 decimal digits for escalation",
                "_MP_ZERO_TOL          = '1e-35'   # exactness cutoff inside mpmath",
                "_DISC_NEAR_TOL        = 1e-7      # circle-line near-tangency trigger",
                "_CLUSTER_GAP          = 1e-8      # tight 1D root cluster trigger",
                "_SYMPY_CLUSTER_TOL    = '1e-12'   # promote ambiguous clusters to SymPy",
            ],
            highlight_rows=(0, 2, 3),
            reveal_frac=smoothstep(u / 0.5),
            font_size=28,
        )
    elif t < c4s:
        u = clamp01((t - c3s) / max(0.5, c3e - c3s))
        draw_hud(
            im,
            "ACT III  ·  STAGE 3",
            "Compiled C99 Monotonic Two-Pointer Kernel",
            "Sweeping 67,387 sorted points per line in O(n²) amortized time (36.08 s / orbit)",
            "ACT 3 / 8",
            progress=t / dur,
        )
        _draw_two_pointer_sweep(im, (72, 196, 2488, 690), pts, triples, u)
        draw_code_card(
            im,
            (72, 728, 2488, 1326),
            "l3_fast_scan.py  ·  _C_KERNEL_SRC  ·  emit_window()",
            _C99_SNIPPET,
            highlight_rows=(4, 5),
            reveal_frac=1.0,
            font_size=28,
        )
    else:
        u = clamp01((t - c4s) / max(0.5, dur - c4s))
        draw_hud(
            im,
            "ACT III  ·  STAGE 4",
            "100% Exact SymPy Certification — Zero False Positives",
            "Every surviving candidate passes 60-digit mpmath and exact 1D algebraic zero testing",
            "ACT 3 / 8",
            progress=t / dur,
        )
        _draw_waterfall(im, (72, 200, 2488, 980), u)
        draw_stat_card(
            im,
            (72, 1024, 980, 1318),
            "CERTIFIED GOLDEN SECTIONS (FULL L3)",
            "46,534,968",
            "12,818,291 unique orbit sections",
            GOLD,
            74,
        )
        draw_stat_card(
            im,
            (1016, 1024, 1736, 1318),
            "SYMPY FALSE POSITIVES",
            "0",
            "Across all 4,449 orbits",
            TEAL,
            88,
        )
        draw_stat_card(
            im,
            (1772, 1024, 2488, 1318),
            "TOTAL COMPUTE TIME",
            "240.73 h",
            "vs ~8,180 h naive SymPy",
            CYAN,
            74,
        )

    return idx, im.tobytes()


def main() -> None:
    """Render Act 3 QHD segment and 6-frame contact sheet."""
    act = load_act_timing("symmetry_and_speed")
    n_frames = int(act["n_frames"])
    dur = float(act["duration_sec"])
    c1 = cue_window(act, "D2_FOLDING", 0.6, dur * 0.25)
    c2 = cue_window(act, "NUMPY_AND_MP60", c1[1], dur * 0.50)
    c3 = cue_window(act, "C99_TWO_POINTER", c2[1], dur * 0.74)
    c4 = cue_window(act, "SYMPY_CERTIFICATION", c3[1], dur)
    pts, triples = _load_orbit_3265_window()
    _CFG.update(
        {
            "n_frames": n_frames,
            "dur": dur,
            "c1": c1,
            "c2": c2,
            "c3": c3,
            "c4": c4,
            "pts": pts,
            "triples": triples,
        }
    )

    out_mp4 = SEGMENTS_DIR / "act_03_symmetry_and_speed.mp4"
    contact_png = SEGMENTS_DIR / "act_03_symmetry_and_speed_contact.png"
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
