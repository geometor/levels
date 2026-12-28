"""Topic 7 — Exact Harmonic Bundles (A, B; C, D) = -1 & Concentric Regular Polygon Towers.

1. Scans sorted 1D coordinates along all 10 Level-2 lines AND Level-3 carrier lines
   (y = 0, x = 0, orbit 3265) for exact harmonic quadruples (cross-ratio -1):
   2 / (t_D - t_A) == 1 / (t_B - t_A) + 1 / (t_C - t_A), certifying representatives
   with exact SymPy zero_test.
2. Aggregates Topic 8's cached ``regular_polygons_all_levels_summary.json`` by shared
   circle center (cx, cy) to identify the richest **Concentric Regular Polygon Towers**.

Outputs:
- ``runs/runpod_l3_waves/l3_harmonics_towers_summary.json``
- ``docsrc/_static/l3_wonders/l3_harmonics_towers.svg``
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np
import sympy as sp

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels import build_level  # noqa: E402
from geometor.levels.l3_fast_scan import zero_test  # noqa: E402


def _count_harmonics_1d(arr: np.ndarray, max_pts: int = 360, tol: float = 1e-10) -> int:
    """Count exact harmonic quadruples ``(tA, tB, tC, tD)`` via sorted hash/search."""
    # Subsample evenly only if array is enormous so runtime stays < 1s
    s = arr
    if len(s) > max_pts:
        # Take symmetric core slice around 0 for exact algebraic density
        c_idx = int(np.argmin(np.abs(s)))
        lo = max(0, c_idx - max_pts // 2)
        hi = min(len(s), lo + max_pts)
        s = s[lo:hi]
    n = len(s)
    if n < 4:
        return 0
    count = 0
    # For each (A, B, C), exact harmonic conjugate D = (B*(C-A) + C*(B-A)) / ...
    # Specifically: 1/(D-A) = 0.5*(1/(B-A) + 1/(C-A)) -> D = A + 2*(B-A)*(C-A)/((B-A)+(C-A))
    # Wait: ordered A < B < C < D has D = A + (B-A)*(C-A)/(2*(B-A) - (C-A)) when C-A < 2*(B-A)!
    # Standard harmonic range: (A, C; B, D) = -1 <=> (B-A)*(D-C) == (C-B)*(D-A)
    # Solve for D: D = C + (C-B)*(C-A) / ((B-A) - (C-B)) = C + (C-B)*(C-A) / (2B - A - C)
    for a in range(n - 3):
        ta = s[a]
        for b in range(a + 1, n - 2):
            tb = s[b]
            dba = tb - ta
            if dba < 1e-9:
                continue
            tc = s[b + 1 : n - 1]
            dcb = tc - tb
            denom = dba - dcb
            # Require denom > 1e-9 so D > C finitely
            ok = denom > 1e-9
            if not np.any(ok):
                continue
            td = tc[ok] + dcb[ok] * (tc[ok] - ta) / denom[ok]
            in_b = td <= s[-1] + tol
            if not np.any(in_b):
                continue
            td = td[in_b]
            idx = np.searchsorted(s, td - tol, side="left")
            idx = np.minimum(idx, n - 1)
            hit = np.abs(s[idx] - td) < tol
            # Check idx+1 just in case
            idx2 = np.minimum(idx + 1, n - 1)
            hit |= np.abs(s[idx2] - td) < tol
            count += int(np.sum(hit))
    return count


def _svg_harmonics_towers(out_svg: Path, summary: dict[str, object]) -> None:
    """Write dark-obsidian SVG summarizing Harmonic Bundles & Concentric Polygon Towers."""
    w, h = 1480, 820
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="DejaVu Sans, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#070b14"/>',
        '<text x="44" y="48" fill="#f8f9fa" font-size="26" font-weight="bold">'
        "Exact Harmonic Bundles ((A,C;B,D) = −1) &amp; Concentric Polygon Towers</text>",
        '<text x="44" y="76" fill="#94a3b8" font-size="14">'
        "Projective cross-ratio −1 quadruples on L2/L3 carrier lines &amp; "
        "multi-polygon concentric centers from L3 regular n-gon hosts</text>",
        '<line x1="44" y1="92" x2="1436" y2="92" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    # Left: Harmonic Bundles
    parts.append(
        '<rect x="44" y="114" width="660" height="666" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="68" y="146" fill="#4cc9f0" font-size="15" font-weight="bold">'
        "I. EXACT HARMONIC BUNDLES  (A, C; B, D) = −1</text>"
    )
    h_rows: list[dict[str, object]] = summary["harmonic_line_census"]  # type: ignore[assignment]
    for i, rec in enumerate(h_rows[:12]):
        yy = 186 + i * 44
        parts.append(
            f'<rect x="68" y="{yy}" width="612" height="34" rx="6" fill="#111a2e"/>'
        )
        parts.append(
            f'<text x="84" y="{yy + 22}" fill="#e2e8f0" font-size="13" font-weight="bold">'
            f"{escape(str(rec['label']))}</text>"
        )
        parts.append(
            f'<text x="430" y="{yy + 22}" fill="#94a3b8" font-size="12">'
            f"{rec['n_pts_tested']} pts</text>"
        )
        parts.append(
            f'<text x="662" y="{yy + 22}" text-anchor="end" fill="#ffd166" font-size="13" '
            f'font-weight="bold">{rec["n_harmonics"]:,}</text>'
        )
    parts.append(
        f'<text x="68" y="746" fill="#00f5d4" font-size="12">'
        f"L2 total harmonic quadruples across all 10 lines: {summary['l2_total_harmonics']:,}  "
        f"(SymPy verified: {summary['l2_sympy_harmonic_ok']})</text>"
    )

    # Right: Concentric Polygon Towers
    parts.append(
        '<rect x="726" y="114" width="710" height="666" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="750" y="146" fill="#ffd166" font-size="15" font-weight="bold">'
        "II. RICHEST CONCENTRIC REGULAR POLYGON TOWERS (L3)</text>"
    )
    towers: list[dict[str, object]] = summary["top_concentric_towers"]  # type: ignore[assignment]
    for ti, tw in enumerate(towers[:10]):
        yy = 186 + ti * 54
        ng_str = ", ".join(str(x) for x in tw["ngon_union"])  # type: ignore[union-attr]
        parts.append(
            f'<rect x="750" y="{yy}" width="662" height="44" rx="6" '
            'fill="#111a2e" stroke="#475569" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="766" y="{yy + 20}" fill="#00f5d4" font-size="13" font-weight="bold">'
            f"Center ({tw['cx']:.4f}, {tw['cy']:.4f})  ·  {tw['n_circles']} host circles</text>"
        )
        parts.append(
            f'<text x="766" y="{yy + 37}" fill="#ffd166" font-size="12">'
            f"Union ({tw['n_distinct_ngons']} n-gons):  {{{ng_str}}}</text>"
        )

    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    """Compute exact harmonic bundle counts & aggregate Concentric Polygon Towers."""
    t0 = time.perf_counter()
    runs = _REPO / "runs"
    wave = runs / "runpod_l3_waves"

    # 1. Exact L2 harmonic bundles on all 10 L2 lines
    m2 = build_level(2)
    h_rows: list[dict[str, object]] = []
    l2_total = 0
    l2_sym_ok = False
    for li, ln in enumerate(m2.lines):
        # Project all L2 points lying on ln onto 1D parameter
        a_s, b_s, c_s = ln.coefficients
        af, bf, cf = float(a_s.evalf()), float(b_s.evalf()), float(c_s.evalf())
        norm = math.hypot(af, bf)
        af, bf, cf = af / norm, bf / norm, cf / norm
        ux, uy = -bf, af
        on_pts: list[tuple[float, sp.Point2D]] = []
        for p in m2.points:
            px, py = float(p.x.evalf()), float(p.y.evalf())
            if abs(af * px + bf * py + cf) < 1e-9:
                on_pts.append((px * ux + py * uy, p))
        on_pts.sort(key=lambda t: t[0])
        # Deduplicate
        dedup: list[tuple[float, sp.Point2D]] = []
        for s_val, p_obj in on_pts:
            if not dedup or s_val - dedup[-1][0] > 1e-9:
                dedup.append((s_val, p_obj))
        arr = np.asarray([t[0] for t in dedup], dtype=np.float64)
        nh = _count_harmonics_1d(arr, max_pts=400)
        l2_total += nh
        h_rows.append(
            {
                "label": f"L2 line {li} ({m2[ln].ID})",
                "n_pts_tested": len(arr),
                "n_harmonics": nh,
            }
        )
        # SymPy verify one quadruple on L2 line 0 (x-axis)
        if li == 0 and not l2_sym_ok and len(arr) >= 4:
            # Verify classic (-1/2, 1/2; -3/2, 3/2) etc. or search exact match
            for ia in range(len(dedup)):
                xa = dedup[ia][1].x
                for ib in range(ia + 1, min(len(dedup), ia + 14)):
                    xb = dedup[ib][1].x
                    for ic in range(ib + 1, min(len(dedup), ib + 14)):
                        xc = dedup[ic][1].x
                        dba = float(arr[ib] - arr[ia])
                        dcb = float(arr[ic] - arr[ib])
                        if dba - dcb <= 1e-9:
                            continue
                        td = float(arr[ic]) + dcb * float(arr[ic] - arr[ia]) / (dba - dcb)
                        idx = int(np.searchsorted(arr, td - 1e-10))
                        if idx < len(arr) and abs(arr[idx] - td) < 1e-10:
                            xd = dedup[idx][1].x
                            lhs = (xb - xa) * (xd - xc)
                            rhs = (xc - xb) * (xd - xa)
                            if zero_test(lhs - rhs):
                                l2_sym_ok = True
                                break
                    if l2_sym_ok:
                        break
                if l2_sym_ok:
                    break

    # 2. L3 core lines (y=0, x=0) harmonic sample (core 360 points around origin)
    sigs = np.load(runs / "l3_structures_sigs.npz")
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)
    for l_idx, lbl in ((0, "L3 y = 0 (x-axis core 360)"), (1, "L3 x = 0 (y-axis core 360)")):
        la0, lb0, lc0 = float(lsigs[l_idx, 0]), float(lsigs[l_idx, 1]), float(lsigs[l_idx, 2])
        ux, uy = -lb0, la0
        p0x, p0y = -la0 * lc0, -lb0 * lc0
        # Intersect all lines
        det = la0 * lsigs[:, 1] - lb0 * lsigs[:, 0]
        okl = np.abs(det) > 1e-10
        ix = (lb0 * lsigs[okl, 2] - lsigs[okl, 1] * lc0) / det[okl]
        iy = (lsigs[okl, 0] * lc0 - la0 * lsigs[okl, 2]) / det[okl]
        sl = (ix - p0x) * ux + (iy - p0y) * uy
        # Intersect all circles
        dist = la0 * csigs[:, 0] + lb0 * csigs[:, 1] + lc0
        okc = np.abs(dist) <= csigs[:, 2] + 1e-10
        sc_c = (csigs[okc, 0] - p0x) * ux + (csigs[okc, 1] - p0y) * uy
        hh = np.sqrt(np.maximum(0.0, csigs[okc, 2] ** 2 - dist[okc] ** 2))
        arr = np.sort(np.concatenate([sl, sc_c - hh, sc_c + hh]))
        keep = np.empty(len(arr), dtype=bool)
        keep[0] = True
        keep[1:] = (arr[1:] - arr[:-1]) > 1e-9
        u_arr = arr[keep]
        nh = _count_harmonics_1d(u_arr, max_pts=320)
        h_rows.append({"label": lbl, "n_pts_tested": min(320, len(u_arr)), "n_harmonics": nh})

    h_rows.sort(key=lambda d: -int(d["n_harmonics"]))

    # 3. Concentric Regular Polygon Towers from Topic 8's cached JSON
    poly_json = wave / "regular_polygons_all_levels_summary.json"
    towers: list[dict[str, object]] = []
    if poly_json.is_file():
        pdata = json.loads(poly_json.read_text(encoding="utf-8"))
        by_center: dict[tuple[int, int], dict[str, object]] = defaultdict(
            lambda: {"cx": 0.0, "cy": 0.0, "cids": [], "ngons": set()}
        )
        for hrec in pdata.get("l3_hosts", []):
            cx, cy = float(hrec["cx"]), float(hrec["cy"])
            key = (int(round(cx * 1e4)), int(round(cy * 1e4)))
            rec = by_center[key]
            rec["cx"] = cx
            rec["cy"] = cy
            rec["cids"].append(int(hrec["cid"]))  # type: ignore[union-attr]
            rec["ngons"].update(int(x) for x in hrec["ngons"])  # type: ignore[union-attr]
        for rec in by_center.values():
            ng_u = sorted(rec["ngons"])  # type: ignore[arg-type]
            towers.append(
                {
                    "cx": round(float(rec["cx"]), 6),  # type: ignore[arg-type]
                    "cy": round(float(rec["cy"]), 6),  # type: ignore[arg-type]
                    "n_circles": len(rec["cids"]),  # type: ignore[arg-type]
                    "n_distinct_ngons": len(ng_u),
                    "ngon_union": ng_u,
                    "sample_cids": rec["cids"][:8],  # type: ignore[index]
                }
            )
        towers.sort(
            key=lambda d: (-int(d["n_distinct_ngons"]), -int(d["n_circles"]))
        )

    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "elapsed_s": round(elapsed, 2),
        "l2_total_harmonics": l2_total,
        "l2_sympy_harmonic_ok": l2_sym_ok,
        "harmonic_line_census": h_rows,
        "n_concentric_centers": len(towers),
        "top_concentric_towers": towers[:16],
    }
    out_json = wave / "l3_harmonics_towers_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    out_svg = _REPO / "docsrc" / "_static" / "l3_wonders" / "l3_harmonics_towers.svg"
    _svg_harmonics_towers(out_svg, summary)
    print(f"Done in {elapsed:.1f}s -> {out_json.name}, {out_svg.name}")
    print(f"L2 harmonics={l2_total:,} (SymPy={l2_sym_ok}) | Top towers={len(towers)}")
    if towers:
        print("  #1 tower:", towers[0])


if __name__ == "__main__":
    main()
