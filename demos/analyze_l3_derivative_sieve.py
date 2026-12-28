"""Topic 1 — 6-Layer Derivative Sieve & Minimal Golden Basis across all 46.5M Level 3 sections.

Decomposes all 46,534,968 exact Level 3 golden sections (4,449 D2 orbits) into:
1. Provenance class (LLL, LLC, LCC, CCC), same-circle chord cuts, and 3-L2-cutter subsets.
2. Layer A — Thales parallel-strip peel on LLL (3-parallel, 2-parallel, 0-parallel).
3. Layer B — Concurrent 3-ray projective pencil peel on 0-parallel LLL (|det| < 1e-9).
4. Layer C — phi-free-ancestor first births (zero sqrt(5) / radicand divisible by 5 in carrier
   AND all three cutting structures).
5. Layer D — Scale-invariant similarity clustering & parsimony ranking for minimal primitives.

Outputs:
- ``runs/runpod_l3_waves/l3_derivative_sieve_summary.json``
- ``docsrc/_static/l3_wonders/l3_derivative_sieve_primitives.svg``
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
from geometor.levels.l3_fast_scan import (  # noqa: E402
    reconstruct_section_points,
    zero_test,
)

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_PHI_SYM = sp.Rational(1, 2) + sp.sqrt(5) / 2
_POW_HALF_RE = re.compile(r"Pow\(Integer\((\d+)\),\s*Rational\(1,\s*2\)\)")


def _has_rad5_srepr(srepr_str: str) -> bool:
    """Return True if any ``sqrt(n)`` atom in ``srepr_str`` has ``5 | n``."""
    return any(int(m) % 5 == 0 for m in _POW_HALF_RE.findall(srepr_str))


def _line_has_rad5_expr(expr: object) -> bool:
    """Return True if any exact SymPy square-root atom in ``expr`` has radicand divisible by 5."""
    e = sp.sympify(expr)
    for atom in e.atoms(sp.Pow):
        if atom.exp == sp.Rational(1, 2) and atom.base.is_integer and int(atom.base) % 5 == 0:
            return True
    return False


def _pt_key(pt: tuple[float, float], tol: float = 1e-6) -> tuple[int, int]:
    return (int(round(pt[0] / tol)), int(round(pt[1] / tol)))


def _svg_sieve_plate(
    out_svg: Path,
    summary: dict[str, object],
    verified_examples: list[dict[str, object]],
) -> None:
    """Write dark-obsidian SVG plate showing the 6-layer sieve waterfall + minimal primitives."""
    w, h = 1480, 960
    prov: dict[str, int] = summary["provenance_expanded"]  # type: ignore[assignment]
    lll_split: dict[str, int] = summary["lll_peel_expanded"]  # type: ignore[assignment]
    phi_free: dict[str, int] = summary["phi_free_expanded"]  # type: ignore[assignment]
    total = int(summary["total_sections_expanded"])

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="DejaVu Sans, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#070b14"/>',
        '<text x="44" y="48" fill="#f8f9fa" font-size="26" font-weight="bold">'
        "Level 3 Golden Section Derivative Sieve &amp; φ-Free First Births</text>",
        '<text x="44" y="76" fill="#94a3b8" font-size="14">'
        "Separating Thales parallel strips, concurrent 3-ray pencils, and √5-inheriting "
        "clones from irreducible Level 3 constructions</text>",
        '<line x1="44" y1="92" x2="1436" y2="92" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    # Left panel: Log-scale waterfall funnel
    parts.append(
        '<rect x="44" y="114" width="760" height="470" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="68" y="146" fill="#4cc9f0" font-size="15" font-weight="bold">'
        "I. DERIVATIVE SIEVE WATERFALL  (D₂-EXPANDED EXACT COUNTS, LOG₁₀ SCALE)</text>"
    )
    rows = [
        ("All Certified Level 3 Sections", total, "#ffd166"),
        ("LLL (0 circles · 3 lines)", prov["LLL"], "#f77f00"),
        ("  ↳ 3-Parallel (Thales strips)", lll_split["parallel_3"], "#ff6b6b"),
        ("  ↳ 2-Parallel + 1 oblique", lll_split["parallel_2"], "#fb923c"),
        ("  ↳ 3-Ray Concurrent Pencil", lll_split["concurrent_pencil"], "#c084fc"),
        ("  ↳ General Non-Concurrent LLL", lll_split["non_concurrent_triangle"], "#a78bfa"),
        ("LLC / LCC / CCC (≥1 circle)", prov["LLC"] + prov["LCC"] + prov["CCC"], "#4cc9f0"),
        ("Same-Circle Internal Chord (0–2)", int(summary["same_circle_internal_02"]), "#00f5d4"),
        ("All 3 Cutters in L1/L2 Only", int(summary["l2_cutters_only_expanded"]), "#38bdf8"),
        (
            "φ-Free Ancestors (0 √5 in all 4!)",
            sum(phi_free.values()),
            "#ff4dff",
        ),
    ]
    bx0, bw_max = 336, 336
    max_lg = math.log10(max(10, total))
    for i, (lbl, cnt, col) in enumerate(rows):
        yy = 172 + i * 38
        lg = math.log10(cnt) if cnt > 0 else 0.0
        bw = (bw_max * (lg / max_lg)) if cnt > 0 else 0.0
        parts.append(
            f'<text x="68" y="{yy + 18}" fill="#e2e8f0" font-size="13">{escape(lbl)}</text>'
        )
        parts.append(
            f'<rect x="{bx0}" y="{yy + 4}" width="{bw_max}" height="20" rx="4" fill="#162033"/>'
        )
        if bw > 1.0:
            parts.append(
                f'<rect x="{bx0}" y="{yy + 4}" width="{bw:.1f}" height="20" rx="4" fill="{col}"/>'
            )
        pct = 100.0 * cnt / total if total else 0.0
        parts.append(
            f'<text x="{bx0 + bw_max + 12}" y="{yy + 18}" fill="{col}" font-size="12" '
            f'font-weight="bold">{cnt:,} ({pct:.2f}%)</text>'
        )

    # Right panel: Provenance + phi-free breakdown table
    parts.append(
        '<rect x="826" y="114" width="610" height="470" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="850" y="146" fill="#ff4dff" font-size="15" font-weight="bold">'
        "II. φ-FREE FIRST BIRTHS (ZERO √5 IN CARRIER &amp; CUTTERS)</text>"
    )
    pf_rows = [
        ("LLL (rational/√3 lines only)", phi_free.get("LLL", 0), "Sanity check = 0!"),
        ("LLC (1 circle, 2 lines)", phi_free.get("LLC", 0), "Pure √3/√2 circle birth"),
        ("LCC (2 circles, 1 line)", phi_free.get("LCC", 0), "Two-circle golden birth"),
        ("CCC (3 circles, 0 lines)", phi_free.get("CCC", 0), "Pure circle triplet"),
    ]
    for ri, (lbl, cnt, note) in enumerate(pf_rows):
        yy = 178 + ri * 54
        parts.append(
            f'<rect x="850" y="{yy}" width="562" height="44" rx="6" '
            f'fill="#111a2e" stroke="#334155" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="868" y="{yy + 27}" fill="#e2e8f0" font-size="13" font-weight="bold">'
            f"{escape(lbl)}</text>"
        )
        parts.append(
            f'<text x="1152" y="{yy + 27}" fill="#ffd166" font-size="14" font-weight="bold">'
            f"{cnt:,}</text>"
        )
        parts.append(
            f'<text x="1250" y="{yy + 27}" fill="#94a3b8" font-size="12">{escape(note)}</text>'
        )

    pf_uniq = summary["unique_similarity_blueprints"]
    parts.append(
        '<text x="850" y="424" fill="#00f5d4" font-size="15" font-weight="bold">'
        "III. SCALE-INVARIANT BLUEPRINT COUNTS</text>"
    )
    bp_lines = [
        f"• Unique 3-parallel LLL strips (D₂-orbit):  {summary['unique_parallel_3_strips']:,}",
        f"• φ-free blueprint classes (4-sig tol 1e-4):  {pf_uniq['phi_free_classes']:,}",
        f"• 3-L2-cutter blueprint classes:  {pf_uniq['l2_only_classes']:,}",
        f"• Same-circle internal chord classes:  {pf_uniq['chord_02_classes']:,}",
        f"• √5-free L3 lines / circles:  {summary['rad5_free_lines']:,} / "
        f"{summary['rad5_free_circles']:,}",
    ]
    for bi, txt in enumerate(bp_lines):
        parts.append(
            f'<text x="854" y="{456 + bi * 25}" fill="#cbd5e1" font-size="13">{escape(txt)}</text>'
        )

    # Bottom row: up to 3 exact verified primitive geometry diagrams
    parts.append(
        '<text x="44" y="618" fill="#ffd166" font-size="15" font-weight="bold">'
        "IV. REPRESENTATIVE SYMPY-CERTIFIED MINIMAL PRIMITIVES (EXACT ZERO_TEST)</text>"
    )
    cw = 452
    for idx, ex in enumerate(verified_examples[:3]):
        x0 = 44 + idx * (cw + 18)
        y0 = 632
        ch = 296
        parts.append(
            f'<rect x="{x0}" y="{y0}" width="{cw}" height="{ch}" rx="10" '
            f'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x0 + 16}" y="{y0 + 24}" fill="#4cc9f0" font-size="13" font-weight="bold">'
            f"{escape(str(ex['label']))}</text>"
        )
        parts.append(
            f'<text x="{x0 + 16}" y="{y0 + 44}" fill="#94a3b8" font-size="11">'
            f"{escape(str(ex['subtitle']))}</text>"
        )
        pts_xy: list[tuple[float, float]] = ex["pts_xy"]  # type: ignore[assignment]
        circs: list[tuple[float, float, float]] = ex["circles"]  # type: ignore[assignment]
        # Compute framing bbox around the 3 section points (plus modest margin)
        xs = [p[0] for p in pts_xy]
        ys = [p[1] for p in pts_xy]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        span = max(0.8, max(max(xs) - min(xs), max(ys) - min(ys)) * 1.9)
        vx0, vy0, vw, vh = x0 + 18, y0 + 56, cw - 36, ch - 82
        sc = min(vw / span, vh / span)
        mcx, mcy = vx0 + vw * 0.5, vy0 + vh * 0.5

        def _tx(wx: float, _cx: float = cx, _sc: float = sc, _mcx: float = mcx) -> float:
            return _mcx + (wx - _cx) * _sc

        def _ty(wy: float, _cy: float = cy, _sc: float = sc, _mcy: float = mcy) -> float:
            return _mcy - (wy - _cy) * _sc

        clip_id = f"clip_ex_{idx}"
        parts.append(
            f'<clipPath id="{clip_id}"><rect x="{vx0}" y="{vy0}" width="{vw}" height="{vh}"/>'
            f"</clipPath>"
        )
        parts.append(f'<g clip-path="url(#{clip_id})">')
        parts.append(
            f'<rect x="{vx0}" y="{vy0}" width="{vw}" height="{vh}" fill="#060911" rx="6"/>'
        )
        # Draw circles
        for ccx, ccy, cr in circs:
            parts.append(
                f'<circle cx="{_tx(ccx):.2f}" cy="{_ty(ccy):.2f}" r="{cr * sc:.2f}" '
                f'fill="none" stroke="#8b5cf6" stroke-width="1.6" stroke-opacity="0.85"/>'
            )
        # Draw golden carrier segment P0 -> P1 -> P2
        p0, p1, p2 = pts_xy
        dx, dy = p2[0] - p0[0], p2[1] - p0[1]
        norm = max(1e-9, math.hypot(dx, dy))
        ux, uy = dx / norm, dy / norm
        parts.append(
            f'<line x1="{_tx(p0[0] - ux * span):.2f}" y1="{_ty(p0[1] - uy * span):.2f}" '
            f'x2="{_tx(p2[0] + ux * span):.2f}" y2="{_ty(p2[1] + uy * span):.2f}" '
            f'stroke="#4cc9f0" stroke-width="1.2" stroke-opacity="0.5"/>'
        )
        parts.append(
            f'<line x1="{_tx(p0[0]):.2f}" y1="{_ty(p0[1]):.2f}" '
            f'x2="{_tx(p1[0]):.2f}" y2="{_ty(p1[1]):.2f}" '
            f'stroke="#ffd166" stroke-width="3.2"/>'
        )
        parts.append(
            f'<line x1="{_tx(p1[0]):.2f}" y1="{_ty(p1[1]):.2f}" '
            f'x2="{_tx(p2[0]):.2f}" y2="{_ty(p2[1]):.2f}" '
            f'stroke="#00f5d4" stroke-width="3.2"/>'
        )
        for pi, (px, py) in enumerate(pts_xy):
            col = "#ffd166" if pi == 1 else "#f8f9fa"
            parts.append(
                f'<circle cx="{_tx(px):.2f}" cy="{_ty(py):.2f}" r="4.5" '
                f'fill="{col}" stroke="#060911" stroke-width="1"/>'
            )
        parts.append("</g>")
        parts.append(
            f'<text x="{x0 + 16}" y="{y0 + ch - 10}" fill="#00f5d4" font-size="11">'
            f"{escape(str(ex['footer']))}</text>"
        )

    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    """Run full 6-layer derivative sieve over all 4,449 Level 3 orbits and emit summary + SVG."""
    t0 = time.perf_counter()
    runs = _REPO / "runs"
    wave = runs / "runpod_l3_waves"
    sec_dir = wave / "sections"

    # Cross-check L2 rad5-free count
    m2 = build_level(2)
    l2_rad5_pts = sum(
        1 for p in m2.points if _line_has_rad5_expr(p.x) or _line_has_rad5_expr(p.y)
    )
    print(f"L2 points with sqrt(5k): {l2_rad5_pts} / {len(m2.points)}")

    struct = json.loads((runs / "l3_structures.json").read_text(encoding="utf-8"))
    lines_s: list[str] = struct["lines"]
    circles_s: list[str] = struct["circles"]
    sigs = np.load(runs / "l3_structures_sigs.npz")
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)  # (17562, 3) normalized (a,b,c)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)  # (32719, 3) (cx,cy,r)

    l_rad5 = np.asarray([_has_rad5_srepr(s) for s in lines_s], dtype=bool)
    c_rad5 = np.asarray([_has_rad5_srepr(s) for s in circles_s], dtype=bool)
    print(
        f"L3 rad5-free lines: {int((~l_rad5).sum()):,} / {len(l_rad5):,}  |  "
        f"circles: {int((~c_rad5).sum()):,} / {len(c_rad5):,}"
    )

    # Precompute canonical angle mod pi for parallel-strip classification
    ang = np.mod(np.arctan2(lsigs[:, 1], lsigs[:, 0]), math.pi)
    # Canonical bucket for fast parallel checks (check exact angular diff < 1e-8)

    prov_exp: Counter[str] = Counter()
    lll_peel: Counter[str] = Counter()
    phi_free_exp: Counter[str] = Counter()
    phi_free_orbits: Counter[str] = Counter()
    same_circ_internal = 0
    same_circ_external = 0
    l2_only_exp = 0
    total_exp = 0

    parallel3_set: set[tuple[int, int, int]] = set()
    phi_free_bps: set[tuple[object, ...]] = set()
    l2_only_bps: set[tuple[object, ...]] = set()
    chord02_bps: set[tuple[object, ...]] = set()

    sample_phi_free: list[dict[str, object]] = []
    sample_l2_only: list[dict[str, object]] = []
    sample_chord02: list[dict[str, object]] = []

    kind_names = {0: "LLL", 1: "LLC", 2: "LCC", 3: "CCC"}

    for npz_path in sorted(sec_dir.glob("orbit_*.npz")):
        with np.load(npz_path) as z:
            oid = int(z["orbit_id"])
            rep = int(z["rep_line_idx"])
            mult = int(z["multiplicity"])
            tr = z["triples"]
            if len(tr) == 0:
                continue
            pt_kind = z["pt_kind"]
            pt_sid = z["pt_struct_id"]
            pt_x = z["pt_x"]
            pt_y = z["pt_y"]

        n = len(tr)
        total_exp += n * mult
        k = pt_kind[tr]  # (N, 3) 0=line, 1/2=circle
        sid = pt_sid[tr]  # (N, 3)
        is_c = k != 0
        nc = is_c.sum(axis=1)

        for cval in (0, 1, 2, 3):
            prov_exp[kind_names[cval]] += int(np.sum(nc == cval)) * mult

        # Same-circle chords
        s01 = is_c[:, 0] & is_c[:, 1] & (sid[:, 0] == sid[:, 1])
        s02 = is_c[:, 0] & is_c[:, 2] & (sid[:, 0] == sid[:, 2])
        s12 = is_c[:, 1] & is_c[:, 2] & (sid[:, 1] == sid[:, 2])
        same_circ_internal += int(np.sum(s02)) * mult
        same_circ_external += int(np.sum((s01 | s12) & ~s02)) * mult

        # 3 L2 cutters (lines < 10, circles < 16)
        is_l2 = np.where(is_c, sid < 16, sid < 10)
        mask_l2_all = is_l2.all(axis=1)
        l2_cnt = int(np.sum(mask_l2_all))
        l2_only_exp += l2_cnt * mult

        # Layer A + B: Peel LLL
        mask_lll = nc == 0
        if np.any(mask_lll):
            s_lll = sid[mask_lll]
            a0 = ang[s_lll[:, 0]]
            a1 = ang[s_lll[:, 1]]
            a2 = ang[s_lll[:, 2]]

            def _par(u: np.ndarray, v: np.ndarray) -> np.ndarray:
                d = np.abs(u - v)
                return np.minimum(d, math.pi - d) < 1e-8

            p01 = _par(a0, a1)
            p02 = _par(a0, a2)
            p12 = _par(a1, a2)
            par3 = p01 & p02 & p12
            par2 = (p01 | p02 | p12) & ~par3
            par0 = ~(p01 | p02 | p12)

            lll_peel["parallel_3"] += int(np.sum(par3)) * mult
            lll_peel["parallel_2"] += int(np.sum(par2)) * mult
            lll_peel["zero_parallel"] += int(np.sum(par0)) * mult

            if np.any(par3):
                for row in np.sort(s_lll[par3], axis=1):
                    parallel3_set.add((int(row[0]), int(row[1]), int(row[2])))

            if np.any(par0):
                sp0 = s_lll[par0]
                l0 = lsigs[sp0[:, 0]]
                l1 = lsigs[sp0[:, 1]]
                l2 = lsigs[sp0[:, 2]]
                # 3x3 determinant on normalized homogeneous lines (a,b,c)
                det = (
                    l0[:, 0] * (l1[:, 1] * l2[:, 2] - l1[:, 2] * l2[:, 1])
                    - l0[:, 1] * (l1[:, 0] * l2[:, 2] - l1[:, 2] * l2[:, 0])
                    + l0[:, 2] * (l1[:, 0] * l2[:, 1] - l1[:, 1] * l2[:, 0])
                )
                conc = np.abs(det) < 1e-9
                lll_peel["concurrent_pencil"] += int(np.sum(conc)) * mult
                lll_peel["non_concurrent_triangle"] += int(np.sum(~conc)) * mult

        # Layer C: phi-free ancestors (carrier line AND all 3 cutters have zero sqrt(5k))
        if not l_rad5[rep]:
            sid_c = np.where(is_c, sid, 0)
            sid_l = np.where(is_c, 0, sid)
            cut_rad5 = np.where(is_c, c_rad5[sid_c], l_rad5[sid_l])
            mask_pf = ~cut_rad5.any(axis=1)
            if np.any(mask_pf):
                pf_idxs = np.nonzero(mask_pf)[0]
                for ri in pf_idxs.tolist():
                    nm = kind_names[int(nc[ri])]
                    phi_free_exp[nm] += mult
                    phi_free_orbits[nm] += 1
                    # Scale-invariant similarity signature
                    px0, py0 = float(pt_x[tr[ri, 0]]), float(pt_y[tr[ri, 0]])
                    px1, py1 = float(pt_x[tr[ri, 1]]), float(pt_y[tr[ri, 1]])
                    px2, py2 = float(pt_x[tr[ri, 2]]), float(pt_y[tr[ri, 2]])
                    d1 = math.hypot(px1 - px0, py1 - py0)
                    d2 = math.hypot(px2 - px1, py2 - py1)
                    d_unit = max(1e-12, min(d1, d2))
                    r_norm = tuple(
                        sorted(
                            round(float(csigs[int(sid[ri, j]), 2]) / d_unit, 2)
                            for j in range(3)
                            if bool(is_c[ri, j])
                        )
                    )
                    same_flag = int(bool(s01[ri] or s02[ri] or s12[ri]))
                    bp = (nm, same_flag, r_norm)
                    phi_free_bps.add(bp)
                    if len(sample_phi_free) < 30 and (
                        bool(s02[ri]) or int(nc[ri]) in (1, 2, 3)
                    ):
                        # Score parsimony: prefer lower cutter IDs & internal chords
                        score = (
                            -1000 if bool(s02[ri]) else 0,
                            sum(int(sid[ri, j]) for j in range(3)),
                        )
                        sample_phi_free.append(
                            {
                                "score": score,
                                "orbit_id": oid,
                                "rep_line_idx": rep,
                                "section_idx": ri,
                                "kind": nm,
                                "same_circle_02": bool(s02[ri]),
                                "cutters": [
                                    ("C" if bool(is_c[ri, j]) else "L", int(sid[ri, j]))
                                    for j in range(3)
                                ],
                                "pts_xy": [(px0, py0), (px1, py1), (px2, py2)],
                                "circles": [
                                    tuple(float(v) for v in csigs[int(sid[ri, j])])
                                    for j in range(3)
                                    if bool(is_c[ri, j])
                                ],
                            }
                        )

        # Sample L2-cutter-only blueprints
        if l2_cnt > 0:
            for ri in np.nonzero(mask_l2_all)[0].tolist():
                nm = kind_names[int(nc[ri])]
                px0, py0 = float(pt_x[tr[ri, 0]]), float(pt_y[tr[ri, 0]])
                px1, py1 = float(pt_x[tr[ri, 1]]), float(pt_y[tr[ri, 1]])
                px2, py2 = float(pt_x[tr[ri, 2]]), float(pt_y[tr[ri, 2]])
                d_unit = max(
                    1e-12,
                    min(math.hypot(px1 - px0, py1 - py0), math.hypot(px2 - px1, py2 - py1)),
                )
                r_norm = tuple(
                    sorted(
                        round(float(csigs[int(sid[ri, j]), 2]) / d_unit, 2)
                        for j in range(3)
                        if bool(is_c[ri, j])
                    )
                )
                l2_only_bps.add((nm, int(bool(s02[ri])), r_norm))
                if len(sample_l2_only) < 12 and int(nc[ri]) >= 2:
                    sample_l2_only.append(
                        {
                            "orbit_id": oid,
                            "rep_line_idx": rep,
                            "section_idx": ri,
                            "kind": nm,
                            "cutters": [
                                ("C" if bool(is_c[ri, j]) else "L", int(sid[ri, j]))
                                for j in range(3)
                            ],
                            "pts_xy": [(px0, py0), (px1, py1), (px2, py2)],
                            "circles": [
                                tuple(float(v) for v in csigs[int(sid[ri, j])])
                                for j in range(3)
                                if bool(is_c[ri, j])
                            ],
                        }
                    )

        # Sample internal chord (0-2) blueprints
        if np.any(s02):
            for ri in np.nonzero(s02)[0].tolist():
                px0, py0 = float(pt_x[tr[ri, 0]]), float(pt_y[tr[ri, 0]])
                px1, py1 = float(pt_x[tr[ri, 1]]), float(pt_y[tr[ri, 1]])
                px2, py2 = float(pt_x[tr[ri, 2]]), float(pt_y[tr[ri, 2]])
                d_chord = max(1e-12, math.hypot(px2 - px0, py2 - py0))
                rad = float(csigs[int(sid[ri, 0]), 2])
                chord02_bps.add((round(rad / d_chord, 3), int(is_c[ri, 1])))
                if len(sample_chord02) < 10 and int(sid[ri, 0]) < 30:
                    sample_chord02.append(
                        {
                            "orbit_id": oid,
                            "rep_line_idx": rep,
                            "section_idx": ri,
                            "kind": kind_names[int(nc[ri])],
                            "cutters": [
                                ("C" if bool(is_c[ri, j]) else "L", int(sid[ri, j]))
                                for j in range(3)
                            ],
                            "pts_xy": [(px0, py0), (px1, py1), (px2, py2)],
                            "circles": [
                                tuple(float(v) for v in csigs[int(sid[ri, j])])
                                for j in range(3)
                                if bool(is_c[ri, j])
                            ],
                        }
                    )

    # Pick & SymPy-verify 3 diverse representative primitives
    sample_phi_free.sort(key=lambda d: d["score"])  # type: ignore[arg-type, return-value]
    candidates: list[tuple[str, dict[str, object]]] = []
    if sample_phi_free:
        candidates.append(("φ-Free First Birth", sample_phi_free[0]))
    if sample_chord02:
        candidates.append(("Internal Chord Cut (0–2)", sample_chord02[0]))
    if sample_l2_only:
        candidates.append(("All 3 Cutters in L1/L2", sample_l2_only[0]))

    verified_examples: list[dict[str, object]] = []
    for title, item in candidates:
        oid = int(item["orbit_id"])  # type: ignore[arg-type]
        sidx = int(item["section_idx"])  # type: ignore[arg-type]
        npz_p = sec_dir / f"orbit_{oid:04d}.npz"
        p0, p1, p2 = reconstruct_section_points(npz_p, sidx, lines_s, circles_s)
        d01_sq = (p1.x - p0.x) ** 2 + (p1.y - p0.y) ** 2
        d12_sq = (p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2
        ok = bool(
            zero_test(d12_sq - (_PHI_SYM**2) * d01_sq)
            or zero_test(d01_sq - (_PHI_SYM**2) * d12_sq)
        )
        cut_str = " · ".join(f"{t}{i}" for t, i in item["cutters"])  # type: ignore[union-attr]
        verified_examples.append(
            {
                "label": f"{title}  ({item['kind']})",
                "subtitle": f"orbit {oid} / L{item['rep_line_idx']}  ·  cutters: {cut_str}",
                "footer": f"SymPy zero_test: {'EXACT PASS (err=0)' if ok else 'CHECK'}",
                "sympy_exact": ok,
                "pts_xy": item["pts_xy"],
                "circles": item["circles"],
            }
        )
        print(f"Verified {title}: orbit={oid} sec={sidx} cutters={cut_str} exact={ok}")

    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "elapsed_s": round(elapsed, 2),
        "total_sections_expanded": total_exp,
        "l2_rad5_points": l2_rad5_pts,
        "rad5_free_lines": int((~l_rad5).sum()),
        "rad5_free_circles": int((~c_rad5).sum()),
        "provenance_expanded": dict(prov_exp),
        "lll_peel_expanded": dict(lll_peel),
        "same_circle_internal_02": same_circ_internal,
        "same_circle_external_01_12": same_circ_external,
        "l2_cutters_only_expanded": l2_only_exp,
        "phi_free_expanded": dict(phi_free_exp),
        "phi_free_orbits": dict(phi_free_orbits),
        "unique_parallel_3_strips": len(parallel3_set),
        "unique_similarity_blueprints": {
            "phi_free_classes": len(phi_free_bps),
            "l2_only_classes": len(l2_only_bps),
            "chord_02_classes": len(chord02_bps),
        },
        "verified_examples": [
            {k: v for k, v in ex.items() if k not in ("circles",)} for ex in verified_examples
        ],
    }

    out_json = wave / "l3_derivative_sieve_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    out_svg = _REPO / "docsrc" / "_static" / "l3_wonders" / "l3_derivative_sieve_primitives.svg"
    _svg_sieve_plate(out_svg, summary, verified_examples)

    print(f"Done in {elapsed:.1f}s -> {out_json.name}, {out_svg.name}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
