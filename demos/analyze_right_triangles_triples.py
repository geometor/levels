"""Topic 9 — Right Triangles & Triple Relations Across Levels 1, 2, and 3.

Asks: "What exact right triangles and classic triples awaken at each level?"
1. Exhaustive vertex-based right-triangle census across L1 (6 pts) and L2 (203 pts),
   classifying every right triangle by its exact similarity spread s = min(Q1, Q2) / Q3
   (30-60-90, 45-45-90, 1:2:sqrt(5), 3:4:5, 5:12:13, 8:15:17, 7:24:25, Kepler 1:sqrt(phi):phi,
   1:sqrt(2):sqrt(3), etc.), tagged as inscribed on a level circle (Thales diameter!) vs free.
2. Level 3 line-spread census across all 17,562 lines checking which exact Pythagorean and
   Kepler right-triangle spreads awaken in Level 3 lines (and orthogonal line pairs), with
   SymPy zero_test verification of representative right triangles.

Outputs:
- ``runs/runpod_l3_waves/right_triangles_triples_summary.json``
- ``docsrc/_static/l3_wonders/right_triangles_triples_atlas.svg``
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
import sympy as sp

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels import build_level  # noqa: E402

_PHI = (1.0 + math.sqrt(5.0)) / 2.0

_NAMED_SPREADS: list[tuple[float, str, str]] = [
    (0.25, "1 : √3 : 2", "30°–60°–90°"),
    (0.5, "1 : 1 : √2", "45°–45°–90°"),
    (1.0 / 5.0, "1 : 2 : √5", "Golden constructor"),
    (1.0 / 3.0, "1 : √2 : √3", "Cube-diagonal"),
    (2.0 / 5.0, "√2 : √3 : √5", "Radicals 2-3-5"),
    (1.0 / 7.0, "1 : √6 : √7", "Radicals 1-6-7"),
    (2.0 / 7.0, "√2 : √5 : √7", "Radicals 2-5-7"),
    (3.0 / 7.0, "√3 : 2 : √7", "Eisenstein 3-4-7"),
    (1.0 / 10.0, "1 : 3 : √10", "1-3-√10"),
    (1.0 / 13.0, "2 : 3 : √13", "Bronze constructor"),
    (4.0 / 13.0, "2 : 3 : √13", "Bronze (2:3:√13)"),
    (1.0 / 17.0, "1 : 4 : √17", "17-gon constructor"),
    (9.0 / 25.0, "3 : 4 : 5", "Pythagorean 3-4-5"),
    (25.0 / 169.0, "5 : 12 : 13", "Pythagorean 5-12-13"),
    (64.0 / 289.0, "8 : 15 : 17", "Pythagorean 8-15-17"),
    (49.0 / 625.0, "7 : 24 : 25", "Pythagorean 7-24-25"),
    (2.0 - _PHI, "1 : √φ : φ", "Kepler triangle"),
    (1.0 / (2.0 + _PHI), "1 : φ : √(2+φ)", "Pentagon half"),
    ((2.0 - math.sqrt(3.0)) / 4.0, "1 : (2+√3) : …", "15°–75°–90°"),
    (1.0 / 16.0, "1 : √15 : 4", "1-√15-4"),
    (3.0 / 8.0, "√3 : √5 : 2√2", "Twisted-Hex"),
    (1.0 / 28.0, "1 : 3√3 : 2√7", "28-Spread"),
    (1.0 / 4.0, "1 : √3 : 2", "30°–60°–90°"),
]


def _classify_spread(s: float) -> tuple[str, str]:
    """Match spread ``s in (0, 0.5]`` against named right-triangle families."""
    for val, ratio, name in _NAMED_SPREADS:
        if abs(s - val) < 1e-7:
            return ratio, name
    return f"s≈{s:.5f}", "emergent"


def _census_right_triangles(
    pts_xy: np.ndarray,
    pts_ids: list[str],
    sym_pts: list[sp.Point2D],
    circs_xyr: list[tuple[float, float, float]],
) -> dict[str, object]:
    """Exhaustively enumerate all right triangles in a point set."""
    n = len(pts_xy)
    total = 0
    inscribed = 0
    by_shape: Counter[str] = Counter()
    spread_buckets: Counter[int] = Counter()
    examples: dict[str, dict[str, object]] = {}

    for p in range(n):
        dv = pts_xy - pts_xy[p]  # (n, 2)
        lens = np.hypot(dv[:, 0], dv[:, 1])
        ok = lens > 1e-9
        idxs = np.nonzero(ok)[0]
        if len(idxs) < 2:
            continue
        u = dv[idxs] / lens[idxs, None]
        # Pairwise dot products among unit rays from vertex P
        dots = u @ u.T
        ii, jj = np.nonzero(np.triu(np.abs(dots) < 1e-9, k=1))
        if len(ii) == 0:
            continue
        for a_i, b_i in zip(ii.tolist(), jj.tolist(), strict=True):
            q = int(idxs[a_i])
            r = int(idxs[b_i])
            lq = float(lens[q])
            lr = float(lens[r])
            q1 = min(lq, lr) ** 2
            q2 = max(lq, lr) ** 2
            s_val = q1 / (q1 + q2)
            total += 1
            spread_buckets[int(round(s_val * 1e6))] += 1
            ratio, name = _classify_spread(s_val)
            key = f"{name}  ({ratio})"
            by_shape[key] += 1
            # Thales semicircle check: midpoint of hypotenuse QR matches a circle center
            mx = 0.5 * (float(pts_xy[q, 0]) + float(pts_xy[r, 0]))
            my = 0.5 * (float(pts_xy[q, 1]) + float(pts_xy[r, 1]))
            rad = 0.5 * math.hypot(
                float(pts_xy[q, 0] - pts_xy[r, 0]),
                float(pts_xy[q, 1] - pts_xy[r, 1]),
            )
            is_thales = any(
                abs(cx - mx) < 1e-7 and abs(cy - my) < 1e-7 and abs(cr - rad) < 1e-7
                for cx, cy, cr in circs_xyr
            )
            if is_thales:
                inscribed += 1
            if key not in examples and name != "emergent":
                examples[key] = {
                    "verts": [pts_ids[p], pts_ids[q], pts_ids[r]],
                    "spread": round(s_val, 8),
                    "thales_circle": is_thales,
                }

    # Exact SymPy dot-product check on first up-to-6 named examples
    sym_map = dict(zip(pts_ids, sym_pts, strict=True))
    sym_verified = 0
    for rec in list(examples.values())[:6]:
        vp, vq, vr = (sym_map[vid] for vid in rec["verts"])  # type: ignore[union-attr]
        dot = (vq.x - vp.x) * (vr.x - vp.x) + (vq.y - vp.y) * (vr.y - vp.y)
        if sp.simplify(dot) == 0:
            sym_verified += 1

    return {
        "n_points": n,
        "total_right_triangles": total,
        "thales_inscribed": inscribed,
        "free_standing": total - inscribed,
        "n_distinct_spreads": len(spread_buckets),
        "top_shapes": [[k, int(v)] for k, v in by_shape.most_common(14)],
        "named_examples": examples,
        "sympy_verified_examples": sym_verified,
    }


def _svg_right_triangles(out_svg: Path, summary: dict[str, object]) -> None:
    """Write dark-obsidian SVG atlas of right triangles & Pythagorean/Kepler triple awakening."""
    w, h = 1480, 900
    l1 = summary["L1"]  # type: ignore[assignment]
    l2 = summary["L2"]  # type: ignore[assignment]
    l3_sp: list[dict[str, object]] = summary["l3_named_spread_lines"]  # type: ignore[assignment]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="DejaVu Sans, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#070b14"/>',
        '<text x="44" y="48" fill="#f8f9fa" font-size="26" font-weight="bold">'
        "Right Triangles &amp; Triple Relations Across Levels 1, 2 &amp; 3</text>",
        '<text x="44" y="76" fill="#94a3b8" font-size="14">'
        "Exhaustive vertex right-triangle census (L1, L2) classified by rational spread "
        "s = Q₁/Q₃ &amp; Level 3 Pythagorean / Kepler triple awakening</text>",
        '<line x1="44" y1="92" x2="1436" y2="92" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    # Left: L1 & L2 exhaustive right-triangle shapes
    parts.append(
        '<rect x="44" y="114" width="690" height="742" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="68" y="146" fill="#ffd166" font-size="15" font-weight="bold">'
        "I. EXHAUSTIVE L1 &amp; L2 RIGHT-TRIANGLE CENSUS</text>"
    )
    hdr = (
        f"L1 (6 pts):  {l1['total_right_triangles']} right △   "
        f"({l1['thales_inscribed']} Thales · {l1['free_standing']} free)   ·   "
        f"{l1['n_distinct_spreads']} shape(s)"
    )
    hdr2 = (
        f"L2 (203 pts):  {l2['total_right_triangles']:,} right △   "
        f"({l2['thales_inscribed']:,} Thales · {l2['free_standing']:,} free)   ·   "
        f"{l2['n_distinct_spreads']} shapes"
    )
    parts.append(f'<text x="68" y="178" fill="#ff4dff" font-size="13">{escape(hdr)}</text>')
    parts.append(f'<text x="68" y="204" fill="#4cc9f0" font-size="13">{escape(hdr2)}</text>')
    parts.append(
        '<text x="68" y="240" fill="#00f5d4" font-size="13" font-weight="bold">'
        "TOP RIGHT-TRIANGLE SIMILARITY SHAPES IN LEVEL 2</text>"
    )
    top_sh: list[list[object]] = l2["top_shapes"]  # type: ignore[assignment]
    max_sc = max((int(r[1]) for r in top_sh), default=1)
    for si, (sh, cnt) in enumerate(top_sh[:13]):
        yy = 266 + si * 43
        bw = max(6.0, 290.0 * (math.log10(max(1, int(cnt))) / math.log10(max(10, max_sc))))
        parts.append(
            f'<text x="68" y="{yy + 18}" fill="#e2e8f0" font-size="12">{escape(str(sh))}</text>'
        )
        parts.append(f'<rect x="352" y="{yy + 4}" width="290" height="18" rx="4" fill="#162033"/>')
        parts.append(
            f'<rect x="352" y="{yy + 4}" width="{bw:.1f}" height="18" rx="4" fill="#ffd166"/>'
        )
        parts.append(
            f'<text x="654" y="{yy + 18}" fill="#ffd166" font-size="12" font-weight="bold">'
            f"{int(cnt):,}</text>"
        )

    # Right: Classic Triples Awakening Table (L1 vs L2 vs L3 lines)
    parts.append(
        '<rect x="756" y="114" width="680" height="742" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="780" y="146" fill="#00f5d4" font-size="15" font-weight="bold">'
        "II. FAMOUS TRIPLE FAMILIES  —  LEVEL 3 LINE SPREADS (17,562 LINES)</text>"
    )
    for ti, rec in enumerate(l3_sp[:16]):
        yy = 180 + ti * 40
        n_l = int(rec["n_l3_lines"])  # type: ignore[arg-type]
        in_l2 = bool(rec["in_l2_right_tri"])
        col = "#00f5d4" if n_l > 0 else "#475569"
        badge = "L2" if in_l2 else ("L3!" if n_l > 0 else "—")
        bcol = "#ffd166" if in_l2 else ("#ff4dff" if n_l > 0 else "#475569")
        parts.append(
            f'<rect x="780" y="{yy}" width="632" height="32" rx="5" fill="#111a2e"/>'
        )
        parts.append(
            f'<text x="794" y="{yy + 21}" fill="{col}" font-size="12" font-weight="bold">'
            f"{escape(str(rec['name']))}  ({escape(str(rec['ratio']))})</text>"
        )
        parts.append(
            f'<text x="1186" y="{yy + 21}" fill="#94a3b8" font-size="11">'
            f"s = {rec['spread']:.6f}</text>"
        )
        parts.append(
            f'<text x="1338" y="{yy + 21}" text-anchor="end" fill="{col}" font-size="12" '
            f'font-weight="bold">{n_l:,} L</text>'
        )
        parts.append(
            f'<text x="1398" y="{yy + 21}" text-anchor="end" fill="{bcol}" font-size="11" '
            f'font-weight="bold">{badge}</text>'
        )

    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    """Run right-triangle & triple relations census across Levels 1, 2, and 3."""
    t0 = time.perf_counter()
    runs = _REPO / "runs"
    wave = runs / "runpod_l3_waves"

    level_res: dict[str, dict[str, object]] = {}
    for lv in (1, 2):
        m = build_level(lv)
        pts_xy = np.asarray(
            [(float(p.x.evalf()), float(p.y.evalf())) for p in m.points], dtype=np.float64
        )
        pts_ids = [m[p].ID for p in m.points]
        circs_xyr = [
            (float(c.center.x.evalf()), float(c.center.y.evalf()), float(c.radius.evalf()))
            for c in m.circles
        ]
        res = _census_right_triangles(pts_xy, pts_ids, list(m.points), circs_xyr)
        level_res[f"L{lv}"] = res
        print(
            f"L{lv}: {res['total_right_triangles']:,} right triangles "
            f"({res['n_distinct_spreads']} spreads, {res['sympy_verified_examples']} SymPy OK)",
            flush=True,
        )

    # Check Level 3 line spreads (17,562 lines) folded into (0, 0.5]
    lsigs = np.asarray(np.load(runs / "l3_structures_sigs.npz")["lsigs"], dtype=np.float64)
    a, b = lsigs[:, 0], lsigs[:, 1]
    s_raw = (a * a) / (a * a + b * b)
    s_fold = np.minimum(s_raw, 1.0 - s_raw)

    l2_named = level_res["L2"]["named_examples"]  # type: ignore[assignment]
    # Unique named spreads table
    seen_sp: set[int] = set()
    l3_named: list[dict[str, object]] = []
    for val, ratio, name in _NAMED_SPREADS:
        rk = int(round(val * 1e6))
        if rk in seen_sp:
            continue
        seen_sp.add(rk)
        cnt = int(np.sum(np.abs(s_fold - val) < 1e-9))
        in_l2 = f"{name}  ({ratio})" in l2_named
        l3_named.append(
            {
                "name": name,
                "ratio": ratio,
                "spread": round(val, 8),
                "n_l3_lines": cnt,
                "in_l2_right_tri": in_l2,
            }
        )
    l3_named.sort(key=lambda d: (-int(d["n_l3_lines"]), str(d["name"])))

    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "elapsed_s": round(elapsed, 2),
        "L1": level_res["L1"],
        "L2": level_res["L2"],
        "l3_named_spread_lines": l3_named,
    }
    out_json = wave / "right_triangles_triples_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    out_svg = _REPO / "docsrc" / "_static" / "l3_wonders" / "right_triangles_triples_atlas.svg"
    _svg_right_triangles(out_svg, summary)
    print(f"Done in {elapsed:.1f}s -> {out_json.name}, {out_svg.name}")


if __name__ == "__main__":
    main()
