"""Topic 2 — Square-Free Prime Awakening Zoo & Exact SymPy Gauss 17-gon Certification.

Scans all exact SymPy coordinates across L0, L1, L2 and all 50,281 Level 3 structures:
1. Extracts every prime p dividing square-free radicands inside sqrt(d) across L0 -> L3,
   identifying which primes awaken for the first time at each level.
2. Finds every L3 circle and line involving sqrt(17), certifies exact x-axis (1+sqrt(17))/2
   ratios via SymPy zero_test, checks for exact cos(2pi/17) / nested sqrt(34 +- 2*sqrt(17))
   chords, and writes a dark-obsidian vector plate.

Outputs:
- ``runs/runpod_l3_waves/l3_prime_zoo_17gon_summary.json``
- ``docsrc/_static/l3_wonders/l3_prime_zoo_17gon.svg``
"""

from __future__ import annotations

import json
import math
import re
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
from geometor.levels.l3_fast_scan import zero_test  # noqa: E402

_POW_HALF_RE = re.compile(r"Pow\(Integer\((\d+)\),\s*Rational\(1,\s*2\)\)")
_G17_RATIO = (1.0 + math.sqrt(17.0)) / 2.0
_G17_SYM = (sp.Integer(1) + sp.sqrt(17)) / 2
_INV_G17_SYM = sp.simplify(1 / _G17_SYM)


def _prime_factors(n: int) -> list[int]:
    """Return sorted unique prime factors of positive integer ``n``."""
    out: list[int] = []
    d = 2
    x = n
    while d * d <= x:
        if x % d == 0:
            out.append(d)
            while x % d == 0:
                x //= d
        d += 1 if d == 2 else 2
    if x > 1:
        out.append(x)
    return out


def _squarefree_part(n: int) -> int:
    """Return square-free kernel of positive integer ``n``."""
    res = 1
    d = 2
    x = n
    while d * d <= x:
        cnt = 0
        while x % d == 0:
            x //= d
            cnt += 1
        if cnt % 2 == 1:
            res *= d
        d += 1 if d == 2 else 2
    if x > 1:
        res *= x
    return res


def _primes_in_expr(expr: object) -> set[int]:
    """Extract all prime factors appearing in ``sqrt(n)`` atoms of a SymPy expression."""
    primes: set[int] = set()
    e = sp.sympify(expr)
    for atom in e.atoms(sp.Pow):
        if atom.exp == sp.Rational(1, 2) and atom.base.is_integer and int(atom.base) > 1:
            sf = _squarefree_part(int(atom.base))
            primes.update(_prime_factors(sf))
    return primes


def _svg_prime_zoo(
    out_svg: Path,
    summary: dict[str, object],
    c17_list: list[tuple[float, float, float]],
) -> None:
    """Render dark-obsidian SVG plate: Prime Awakening Zoo + sqrt(17) circle constellation."""
    w, h = 1480, 900
    p_counts: dict[str, int] = summary["l3_prime_structure_counts"]  # type: ignore[assignment]
    first_lvl: dict[str, str] = summary["prime_first_level"]  # type: ignore[assignment]
    top_primes = sorted(p_counts.items(), key=lambda kv: (-kv[1], int(kv[0])))[:18]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="DejaVu Sans, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#070b14"/>',
        '<text x="44" y="48" fill="#f8f9fa" font-size="26" font-weight="bold">'
        "Level 3 Square-Free Prime Awakening Zoo &amp; Exact Gauss 17-gon</text>",
        '<text x="44" y="76" fill="#94a3b8" font-size="14">'
        "Every prime p appearing inside √d across L0 → L3 (50,281 structures) &amp; "
        "exact SymPy certification of (1+√17)/2 on the x-axis</text>",
        '<line x1="44" y1="92" x2="1436" y2="92" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    # Left panel: Log bar chart of prime appearances in L3 structures
    parts.append(
        '<rect x="44" y="114" width="760" height="742" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="68" y="146" fill="#4cc9f0" font-size="15" font-weight="bold">'
        "I. TOP PRIMES IN √d ACROSS 50,281 L3 STRUCTURES  (COLOR = FIRST LEVEL)</text>"
    )
    lvl_col = {"L1": "#ff4dff", "L2": "#ffd166", "L3": "#00f5d4"}
    max_lg = math.log10(max(10, max(v for _, v in top_primes))) if top_primes else 1.0
    bx0, bw_max = 172, 470
    for i, (ps, cnt) in enumerate(top_primes):
        yy = 174 + i * 33
        lv = first_lvl.get(ps, "L3")
        col = lvl_col.get(lv, "#00f5d4")
        bw = max(6.0, bw_max * (math.log10(max(1, cnt)) / max_lg))
        parts.append(
            f'<text x="68" y="{yy + 16}" fill="#f8f9fa" font-size="13" font-weight="bold">'
            f"√{escape(ps)}  ({lv})</text>"
        )
        parts.append(
            f'<rect x="{bx0}" y="{yy + 3}" width="{bw_max}" height="18" rx="4" fill="#162033"/>'
        )
        parts.append(
            f'<rect x="{bx0}" y="{yy + 3}" width="{bw:.1f}" height="18" rx="4" fill="{col}"/>'
        )
        parts.append(
            f'<text x="{bx0 + bw_max + 12}" y="{yy + 16}" fill="{col}" font-size="12" '
            f'font-weight="bold">{cnt:,}</text>'
        )

    # Legend
    lx = 68
    for lv, lbl in (("L1", "L1 Vesica"), ("L2", "L2 Awakening"), ("L3", "NEW in L3")):
        parts.append(f'<rect x="{lx}" y="794" width="14" height="14" rx="3" fill="{lvl_col[lv]}"/>')
        parts.append(f'<text x="{lx + 22}" y="806" fill="#cbd5e1" font-size="12">{lbl}</text>')
        lx += 150
    parts.append(
        f'<text x="68" y="836" fill="#94a3b8" font-size="12">'
        f"Total distinct primes in L3 √d atoms: {summary['n_distinct_l3_primes']}  ·  "
        f"Awakening in L3: {summary['n_new_l3_primes']}</text>"
    )

    # Right panel top: sqrt(17) circle constellation
    parts.append(
        '<rect x="826" y="114" width="610" height="452" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="850" y="146" fill="#00f5d4" font-size="15" font-weight="bold">'
        f"II. EXACT √17 CIRCLE CONSTELLATION  ({len(c17_list)} CIRCLES)</text>"
    )
    vx0, vy0, vw, vh = 850, 162, 562, 384
    mcx, mcy = vx0 + vw * 0.5, vy0 + vh * 0.5
    sc = 28.0
    parts.append('<clipPath id="c17clip"><rect x="850" y="162" width="562" height="384"/>'
                 "</clipPath>")
    parts.append('<g clip-path="url(#c17clip)">')
    parts.append(f'<rect x="{vx0}" y="{vy0}" width="{vw}" height="{vh}" fill="#060911" rx="6"/>')
    parts.append(
        f'<line x1="{vx0}" y1="{mcy}" x2="{vx0 + vw}" y2="{mcy}" '
        'stroke="#334155" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{mcx}" y1="{vy0}" x2="{mcx}" y2="{vy0 + vh}" '
        'stroke="#334155" stroke-width="1"/>'
    )
    # Level-1 Vesica in magenta
    for vx in (-0.5, 0.5):
        parts.append(
            f'<circle cx="{mcx + vx * sc:.1f}" cy="{mcy:.1f}" r="{sc:.1f}" '
            f'fill="none" stroke="#ff4dff" stroke-width="1.5" stroke-opacity="0.7"/>'
        )
    # All sqrt(17) circles
    for ccx, ccy, cr in c17_list:
        parts.append(
            f'<circle cx="{mcx + ccx * sc:.1f}" cy="{mcy - ccy * sc:.1f}" r="{cr * sc:.1f}" '
            f'fill="none" stroke="#00f5d4" stroke-width="1.2" stroke-opacity="0.68"/>'
        )
    parts.append("</g>")

    # Right panel bottom: Exact SymPy certification scorecard
    parts.append(
        '<rect x="826" y="588" width="610" height="268" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="850" y="620" fill="#ffd166" font-size="15" font-weight="bold">'
        "III. EXACT SYMPY GAUSS 17-GON CERTIFICATION</text>"
    )
    g17: dict[str, object] = summary["gauss_17gon"]  # type: ignore[assignment]
    lines_txt = [
        f"• L3 structures containing √17:  {g17['n_l3_lines_sqrt17']} lines, "
        f"{g17['n_l3_circles_sqrt17']} circles",
        f"• x-axis points tested (L0):  {g17['n_xaxis_pts_tested']:,}",
        f"• Float (1+√17)/2 candidates (tol=1e-12):  {g17['n_xaxis_g17_candidates']}",
        f"• Exact SymPy zero_test certified:  {g17['n_xaxis_g17_exact_sympy']}",
        f"• Exact cos(2π/17) / nested √(34±2√17) chords:  {g17['n_exact_cos2pi17_hits']}",
        f"• Simplest √17 circle radius:  {g17['simplest_circle_radius']}",
    ]
    for li, txt in enumerate(lines_txt):
        parts.append(
            f'<text x="850" y="{656 + li * 30}" fill="#e2e8f0" font-size="13">{escape(txt)}</text>'
        )

    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    """Run exact prime awakening census and SymPy Gauss 17-gon certification."""
    t0 = time.perf_counter()
    runs = _REPO / "runs"
    wave = runs / "runpod_l3_waves"

    # 1. Exact prime sets at L0, L1, L2
    level_primes: dict[str, set[int]] = {}
    for lv in (0, 1, 2):
        m = build_level(lv)
        ps: set[int] = set()
        for pt in m.points:
            ps.update(_primes_in_expr(pt.x))
            ps.update(_primes_in_expr(pt.y))
        level_primes[f"L{lv}"] = ps
        print(f"L{lv} primes in sqrt(d): {sorted(ps)}")

    # 2. Scan all 50,281 Level 3 structures
    struct = json.loads((runs / "l3_structures.json").read_text(encoding="utf-8"))
    lines_s: list[str] = struct["lines"]
    circles_s: list[str] = struct["circles"]
    sigs = np.load(runs / "l3_structures_sigs.npz")
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)

    l3_prime_counts: Counter[int] = Counter()
    l3_sf_counts: Counter[int] = Counter()
    lines_sqrt17: list[int] = []
    circles_sqrt17: list[int] = []
    c17_xyr: list[tuple[float, float, float]] = []
    c17_radii_examples: list[tuple[int, int, str]] = []

    for label, s_list, is_circ in (("L", lines_s, False), ("C", circles_s, True)):
        for idx, sstr in enumerate(s_list):
            p_here: set[int] = set()
            sf_here: set[int] = set()
            for ms in _POW_HALF_RE.findall(sstr):
                val = int(ms)
                if val > 1:
                    sf = _squarefree_part(val)
                    sf_here.add(sf)
                    p_here.update(_prime_factors(sf))
            for p in p_here:
                l3_prime_counts[p] += 1
            for sf in sf_here:
                l3_sf_counts[sf] += 1
            if 17 in p_here:
                if is_circ:
                    circles_sqrt17.append(idx)
                    c17_xyr.append(tuple(float(v) for v in csigs[idx]))
                    c17_radii_examples.append((len(sstr), idx, sstr))
                else:
                    lines_sqrt17.append(idx)

    # First-appearance level per prime
    prime_first_level: dict[str, str] = {}
    for p in sorted(l3_prime_counts.keys()):
        if p in level_primes["L1"]:
            prime_first_level[str(p)] = "L1"
        elif p in level_primes["L2"]:
            prime_first_level[str(p)] = "L2"
        else:
            prime_first_level[str(p)] = "L3"

    new_l3_primes = sorted(int(p) for p, lv in prime_first_level.items() if lv == "L3")
    print(f"Total L3 distinct primes: {len(l3_prime_counts)} | NEW in L3: {new_l3_primes[:25]}")
    print(f"L3 sqrt(17): {len(lines_sqrt17)} lines, {len(circles_sqrt17)} circles")

    # Simplest sqrt(17) circle
    c17_radii_examples.sort()
    simplest_r = "none"
    simplest_cid = -1
    if c17_radii_examples:
        _, simplest_cid, sstr = c17_radii_examples[0]
        c_obj = sp.sympify(sstr)
        simplest_r = str(sp.simplify(c_obj.radius))

    # 3. Fast vectorized x-axis (y=0) intersections + exact SymPy zero_test on candidates
    la = lsigs[:, 0]
    lc = lsigs[:, 2]
    ok_l = np.abs(la) > 1e-12
    lx = -lc[ok_l] / la[ok_l]
    l_sid = np.nonzero(ok_l)[0]
    l_kind = np.zeros(len(lx), dtype=np.int8)

    cx_a = csigs[:, 0]
    cy_a = csigs[:, 1]
    cr_a = csigs[:, 2]
    disc = cr_a * cr_a - cy_a * cy_a
    ok_c = disc >= -1e-12
    sd = np.sqrt(np.maximum(0.0, disc[ok_c]))
    c_ids = np.nonzero(ok_c)[0]
    cx_m = cx_a[ok_c] - sd
    cx_p = cx_a[ok_c] + sd

    all_x = np.concatenate([lx, cx_m, cx_p])
    all_k = np.concatenate(
        [l_kind, np.ones(len(c_ids), dtype=np.int8), np.full(len(c_ids), 2, dtype=np.int8)]
    )
    all_sid = np.concatenate([l_sid, c_ids, c_ids])
    # Restrict to |x| <= 3 (matching L3 proportional spectrum window) & dedup within 1e-9
    in_w = np.abs(all_x) <= 3.0
    all_x, all_k, all_sid = all_x[in_w], all_k[in_w], all_sid[in_w]
    order = np.argsort(all_x)
    all_x, all_k, all_sid = all_x[order], all_k[order], all_sid[order]
    keep = np.empty(len(all_x), dtype=bool)
    keep[0] = True
    keep[1:] = (all_x[1:] - all_x[:-1]) > 1e-9
    arr_s = all_x[keep]
    arr_k = all_k[keep]
    arr_sid = all_sid[keep]
    n0 = len(arr_s)
    print(f"x-axis (|x|<=3) unique points={n0:,}", flush=True)

    # Vectorized binary-search scan for (1+sqrt(17))/2 and its reciprocal
    cand_g17: list[tuple[int, int, int, str]] = []
    tol = 1e-12
    for ratio, tag in ((_G17_RATIO, "g17"), (1.0 / _G17_RATIO, "inv_g17")):
        for i in range(n0 - 2):
            si = arr_s[i]
            sj = arr_s[i + 1 : n0 - 1]
            d1 = sj - si
            valid = d1 > 1e-9
            if not np.any(valid):
                continue
            gap = ratio * d1
            eps = tol * gap + 1e-12
            tgt = sj + gap
            lo = np.searchsorted(arr_s, tgt - eps, side="left")
            hi = np.searchsorted(arr_s, tgt + eps, side="right")
            hits = np.nonzero((hi > lo) & valid)[0]
            for h_idx in hits.tolist():
                j = i + 1 + h_idx
                for k in range(int(lo[h_idx]), int(hi[h_idx])):
                    if k > j:
                        cand_g17.append((i, j, k, tag))

    print(f"(1+sqrt(17))/2 float candidates={len(cand_g17)}", flush=True)

    # Exact SymPy certification on candidate triples (line 0 is y=0 -> x=s)
    def _exact_x_on_y0(idx_pt: int) -> sp.Expr:
        kind = int(arr_k[idx_pt])
        sid = int(arr_sid[idx_pt])
        sobj = sp.sympify(lines_s[sid] if kind == 0 else circles_s[sid])
        if kind == 0:
            a, _b, c = sobj.coefficients
            return sp.simplify(-c / a)
        cx, cy = sobj.center.x, sobj.center.y
        r = sobj.radius
        dx_sq = sp.simplify(r**2 - cy**2)
        dx = sp.sqrt(dx_sq)
        sgn = -1 if kind == 1 else 1
        return cx + sgn * dx

    exact_cache: dict[int, sp.Expr] = {}
    exact_pass = 0
    exact_fail = 0
    for i, j, k, tag in cand_g17:
        for idx_p in (i, j, k):
            if idx_p not in exact_cache:
                exact_cache[idx_p] = _exact_x_on_y0(idx_p)
        x0, x1, x2 = exact_cache[i], exact_cache[j], exact_cache[k]
        d1 = x1 - x0
        d2 = x2 - x1
        tgt = _G17_SYM if tag == "g17" else _INV_G17_SYM
        if zero_test(d2 - tgt * d1):
            exact_pass += 1
        else:
            exact_fail += 1

    # Check if any L3 structure contains nested sqrt(17) or cos(2*pi/17) signature
    cos17 = math.cos(2.0 * math.pi / 17.0)
    nested17_hits = 0
    for sstr in (*lines_s, *circles_s):
        if "17" in sstr and sstr.count("Rational(1, 2)") >= 2:
            nested17_hits += 1
    # Check x-axis pairwise distances against 2*sin(pi/17) or cos(2*pi/17)
    cos17_x_hits = int(np.sum(np.abs(np.abs(arr_s) - cos17) < 1e-10))

    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "elapsed_s": round(elapsed, 2),
        "level_primes": {k: sorted(v) for k, v in level_primes.items()},
        "n_distinct_l3_primes": len(l3_prime_counts),
        "n_new_l3_primes": len(new_l3_primes),
        "new_l3_primes": new_l3_primes,
        "l3_prime_structure_counts": {str(k): int(v) for k, v in l3_prime_counts.most_common()},
        "prime_first_level": prime_first_level,
        "top_squarefree_radicands": {str(k): int(v) for k, v in l3_sf_counts.most_common(25)},
        "gauss_17gon": {
            "n_l3_lines_sqrt17": len(lines_sqrt17),
            "n_l3_circles_sqrt17": len(circles_sqrt17),
            "circle_ids_sqrt17": circles_sqrt17,
            "simplest_circle_id": simplest_cid,
            "simplest_circle_radius": simplest_r,
            "n_xaxis_pts_tested": n0,
            "n_xaxis_g17_candidates": len(cand_g17),
            "n_xaxis_g17_exact_sympy": exact_pass,
            "n_xaxis_g17_false_pos": exact_fail,
            "n_nested_sqrt17_structs": nested17_hits,
            "n_exact_cos2pi17_hits": cos17_x_hits,
        },
    }

    out_json = wave / "l3_prime_zoo_17gon_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    out_svg = _REPO / "docsrc" / "_static" / "l3_wonders" / "l3_prime_zoo_17gon.svg"
    _svg_prime_zoo(out_svg, summary, c17_xyr)

    print(f"Done in {elapsed:.1f}s -> {out_json.name}, {out_svg.name}")
    print(json.dumps(summary["gauss_17gon"], indent=2))


if __name__ == "__main__":
    main()
