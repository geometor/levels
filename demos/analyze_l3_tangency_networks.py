"""Topic 4 — Exact Tangency Networks: Descartes K4, Steiner Chains, Pappus Chains & Kiss Hubs.

Scans all 32,719 Level 3 circles for exact external (|d - (r1+r2)| < 1e-9) and internal
(d > 1e-9 and |d - |r1-r2|| < 1e-9) tangency edges, builds the kiss graph, extracts:
- Kiss-degree leaderboard (top hub circles)
- All exact Descartes 4-cliques K4 (both all-external and Apollonian enclosing 1+3)
- Exact Steiner & Pappus chains sandwiched between nested/internally-tangent circle pairs
- SymPy zero_test verification on representative newly found tangency hits

Outputs:
- ``runs/runpod_l3_waves/l3_tangency_networks_summary.json``
- ``docsrc/_static/l3_wonders/l3_tangency_networks.svg``
"""

from __future__ import annotations

import json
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

from geometor.levels.l3_fast_scan import zero_test  # noqa: E402


def _find_chains(adj: dict[int, set[int]], nodes: list[int]) -> tuple[int, list[list[int]]]:
    """Return ``(max_chain_len, sample_closed_cycles)`` in external-kiss subgraph."""
    nset = set(nodes)
    sub = {u: [v for v in adj[u] if v in nset] for u in nodes}
    best_len = 0
    cycles: list[list[int]] = []

    # Connected components & simple chain/cycle detection
    seen: set[int] = set()
    for start in nodes:
        if start in seen:
            continue
        stack = [start]
        comp: list[int] = []
        seen.add(start)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in sub[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(comp) > best_len:
            best_len = len(comp)
        if len(comp) >= 3 and all(len(sub[u]) >= 2 for u in comp):
            # Walk a cycle if present
            cycles.append(sorted(comp))
    return best_len, cycles


def _svg_tangency(
    out_svg: Path,
    summary: dict[str, object],
    csigs: np.ndarray,
    hero_chain: dict[str, object] | None,
    hero_apoll: list[int] | None,
) -> None:
    """Write dark-obsidian SVG plate summarizing L3 tangency networks."""
    w, h = 1480, 900
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="DejaVu Sans, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#070b14"/>',
        '<text x="44" y="48" fill="#f8f9fa" font-size="26" font-weight="bold">'
        "Level 3 Exact Tangency Networks: Descartes, Apollonian &amp; Steiner/Pappus Chains</text>",
        '<text x="44" y="76" fill="#94a3b8" font-size="14">'
        "Full pairwise scan of 32,719 circles (535.2M pairs) for exact external and internal "
        "mutual tangencies</text>",
        '<line x1="44" y1="92" x2="1436" y2="92" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    # Left panel: KPI & Top Kiss Hubs
    parts.append(
        '<rect x="44" y="114" width="600" height="742" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="68" y="146" fill="#4cc9f0" font-size="15" font-weight="bold">'
        "I. EXACT TANGENCY GRAPH CENSUS  (32,719 CIRCLES)</text>"
    )
    rows = [
        ("External kiss edges (d = r₁+r₂)", f"{summary['n_external_edges']:,}"),
        ("Internal kiss edges (d = |r₁−r₂|)", f"{summary['n_internal_edges']:,}"),
        ("Total tangency edges", f"{summary['n_total_edges']:,}"),
        ("Circles with ≥1 exact kiss", f"{summary['n_connected_circles']:,}"),
        ("External-only Descartes K₄", f"{summary['n_descartes_ext_k4']:,}"),
        ("Apollonian mixed K₄ (1 encloses 3)", f"{summary['n_apollonian_mixed_k4']:,}"),
        ("Nested pairs with ≥3 tangent beads", f"{summary['n_annulus_pairs_ge3']:,}"),
        ("Closed Steiner/Pappus rings found", f"{summary['n_closed_steiner_rings']:,}"),
        ("Max tangent beads in one annulus", f"{summary['max_annulus_beads']}"),
        ("SymPy zero_test on hero kiss", "EXACT PASS" if summary["sympy_verified"] else "N/A"),
    ]
    for ri, (k, v) in enumerate(rows):
        yy = 178 + ri * 38
        parts.append(
            f'<text x="68" y="{yy + 18}" fill="#cbd5e1" font-size="13">{escape(k)}</text>'
        )
        parts.append(
            f'<text x="580" y="{yy + 18}" text-anchor="end" fill="#ffd166" font-size="14" '
            f'font-weight="bold">{escape(v)}</text>'
        )

    parts.append(
        '<text x="68" y="582" fill="#00f5d4" font-size="14" font-weight="bold">'
        "TOP KISS-DEGREE HUB CIRCLES</text>"
    )
    top_hubs: list[dict[str, object]] = summary["top_kiss_hubs"]  # type: ignore[assignment]
    for hi, hrec in enumerate(top_hubs[:8]):
        yy = 610 + hi * 28
        parts.append(
            f'<text x="68" y="{yy + 16}" fill="#e2e8f0" font-size="12">'
            f"C{hrec['cid']}  (r={hrec['r']:.3f}, ext={hrec['ext']}, int={hrec['int']})</text>"
        )
        parts.append(
            f'<text x="580" y="{yy + 16}" text-anchor="end" fill="#00f5d4" font-size="12" '
            f'font-weight="bold">{hrec["deg"]} kisses</text>'
        )

    # Right panel top: Hero Apollonian / Descartes K4
    def _draw_circ_box(
        x0: int, y0: int, bw: int, bh: int, title: str, cids: list[int], cols: dict[int, str],
        clip_id: str,
    ) -> None:
        parts.append(
            f'<rect x="{x0}" y="{y0}" width="{bw}" height="{bh}" rx="12" '
            f'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x0 + 22}" y="{y0 + 30}" fill="#ffd166" font-size="14" font-weight="bold">'
            f"{escape(title)}</text>"
        )
        if not cids:
            parts.append(
                f'<text x="{x0 + 22}" y="{y0 + 80}" fill="#94a3b8" font-size="13">'
                "None detected in this class.</text>"
            )
            return
        sub = csigs[cids]
        xmin = float(np.min(sub[:, 0] - sub[:, 2]))
        xmax = float(np.max(sub[:, 0] + sub[:, 2]))
        ymin = float(np.min(sub[:, 1] - sub[:, 2]))
        ymax = float(np.max(sub[:, 1] + sub[:, 2]))
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        span = max(0.5, max(xmax - xmin, ymax - ymin) * 1.15)
        vx0, vy0, vw, vh = x0 + 18, y0 + 44, bw - 36, bh - 62
        sc = min(vw / span, vh / span)
        mcx, mcy = vx0 + vw * 0.5, vy0 + vh * 0.5
        parts.append(
            f'<clipPath id="{clip_id}"><rect x="{vx0}" y="{vy0}" width="{vw}" height="{vh}"/>'
            "</clipPath>"
        )
        parts.append(f'<g clip-path="url(#{clip_id})">')
        parts.append(
            f'<rect x="{vx0}" y="{vy0}" width="{vw}" height="{vh}" fill="#060911" rx="6"/>'
        )
        for cid in cids:
            ccx, ccy, cr = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
            col = cols.get(cid, "#00f5d4")
            parts.append(
                f'<circle cx="{mcx + (ccx - cx) * sc:.2f}" cy="{mcy - (ccy - cy) * sc:.2f}" '
                f'r="{max(1.5, cr * sc):.2f}" fill="none" stroke="{col}" stroke-width="2" '
                f'stroke-opacity="0.9"/>'
            )
        parts.append("</g>")

    apoll_cols = {}
    if hero_apoll:
        apoll_cols = {
            hero_apoll[0]: "#ff4dff",
            hero_apoll[1]: "#ffd166",
            hero_apoll[2]: "#4cc9f0",
            hero_apoll[3]: "#00f5d4",
        }
    _draw_circ_box(
        668, 114, 768, 360,
        f"II. HERO APOLLONIAN / DESCARTES K₄  {hero_apoll or ''}",
        hero_apoll or [],
        apoll_cols,
        "apoll_clip",
    )

    chain_cids: list[int] = []
    chain_cols: dict[int, str] = {}
    chain_title = "III. RICHEST ANNULUS TANGENCY CHAIN"
    if hero_chain:
        outer = int(hero_chain["outer"])  # type: ignore[arg-type]
        inner = int(hero_chain["inner"])  # type: ignore[arg-type]
        beads: list[int] = hero_chain["beads"]  # type: ignore[assignment]
        chain_cids = [outer, inner, *beads]
        chain_cols = {outer: "#ff4dff", inner: "#ffd166"}
        for b in beads:
            chain_cols[b] = "#00f5d4"
        chain_title = (
            f"III. ANNULUS (C{outer} / C{inner}) — {len(beads)} TANGENT BEADS"
        )
    _draw_circ_box(668, 496, 768, 360, chain_title, chain_cids, chain_cols, "chain_clip")

    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    """Scan all 32,719 Level 3 circles for exact external/internal tangency networks."""
    t0 = time.perf_counter()
    runs = _REPO / "runs"
    wave = runs / "runpod_l3_waves"
    csigs = np.asarray(np.load(runs / "l3_structures_sigs.npz")["csigs"], dtype=np.float64)
    n = len(csigs)
    cx = csigs[:, 0]
    cy = csigs[:, 1]
    cr = csigs[:, 2]

    ext_adj: dict[int, set[int]] = defaultdict(set)
    int_adj: dict[int, set[int]] = defaultdict(set)  # undirected
    encloses: dict[int, set[int]] = defaultdict(set)  # outer -> inner (r_outer > r_inner)

    bs = 512
    tol = 1e-9
    n_ext = 0
    n_int = 0
    for i0 in range(0, n, bs):
        i1 = min(n, i0 + bs)
        dx = cx[i0:i1, None] - cx[None, :]
        dy = cy[i0:i1, None] - cy[None, :]
        dist = np.hypot(dx, dy)
        rsum = cr[i0:i1, None] + cr[None, :]
        rdif = np.abs(cr[i0:i1, None] - cr[None, :])

        # Upper triangle mask only
        jj = np.arange(n)[None, :]
        ii = np.arange(i0, i1)[:, None]
        upper = jj > ii

        m_ext = upper & (np.abs(dist - rsum) < tol)
        m_int = upper & (dist > 1e-9) & (np.abs(dist - rdif) < tol)

        for a_loc, b in zip(*np.nonzero(m_ext), strict=True):
            u, v = i0 + int(a_loc), int(b)
            ext_adj[u].add(v)
            ext_adj[v].add(u)
            n_ext += 1
        for a_loc, b in zip(*np.nonzero(m_int), strict=True):
            u, v = i0 + int(a_loc), int(b)
            int_adj[u].add(v)
            int_adj[v].add(u)
            n_int += 1
            if cr[u] > cr[v]:
                encloses[u].add(v)
            elif cr[v] > cr[u]:
                encloses[v].add(u)

    print(f"Tangency graph: {n_ext:,} external edges, {n_int:,} internal edges", flush=True)

    # All-external Descartes K4
    ext_k4: set[tuple[int, int, int, int]] = set()
    ext_nodes = sorted(u for u, nbrs in ext_adj.items() if len(nbrs) >= 3)
    for u in ext_nodes:
        nu = sorted(v for v in ext_adj[u] if v > u)
        for iv, v in enumerate(nu):
            nv = ext_adj[v]
            cand_w = [w for w in nu[iv + 1 :] if w in nv]
            for iw, w in enumerate(cand_w):
                nw = ext_adj[w]
                for x in cand_w[iw + 1 :]:
                    if x in nw:
                        ext_k4.add((u, v, w, x))

    # Apollonian mixed K4: outer circle enclosing 3 mutually externally tangent inner circles
    apoll_k4: list[tuple[int, int, int, int]] = []
    for outer, inners in encloses.items():
        if len(inners) < 3:
            continue
        il = sorted(inners)
        for ia, a in enumerate(il):
            na = ext_adj[a]
            cb = [b for b in il[ia + 1 :] if b in na]
            for ib, b in enumerate(cb):
                nb = ext_adj[b]
                for c in cb[ib + 1 :]:
                    if c in nb:
                        apoll_k4.append((outer, a, b, c))

    print(
        f"Descartes K4 (all-ext)={len(ext_k4):,} | Apollonian mixed K4={len(apoll_k4):,}",
        flush=True,
    )

    # Steiner / Pappus chains between internally-tangent pair (outer, inner)
    annulus_pairs_ge3 = 0
    closed_rings: list[dict[str, object]] = []
    best_annulus: dict[str, object] | None = None
    best_beads = 0

    for outer, inners in encloses.items():
        for inner in inners:
            # Common beads: tangent internally to outer AND externally to inner
            common = sorted(inners & ext_adj[inner])
            if len(common) >= 3:
                annulus_pairs_ge3 += 1
                mx_len, cycs = _find_chains(ext_adj, common)
                if len(common) > best_beads:
                    best_beads = len(common)
                    best_annulus = {
                        "outer": int(outer),
                        "inner": int(inner),
                        "beads": [int(b) for b in common],
                        "max_ext_chain": int(mx_len),
                        "n_closed_cycles": len(cycs),
                    }
                for cyc in cycs:
                    closed_rings.append(
                        {"outer": int(outer), "inner": int(inner), "cycle": [int(x) for x in cyc]}
                    )

    print(
        f"Pappus/Steiner annulus pairs >=3 beads: {annulus_pairs_ge3:,} | "
        f"closed rings: {len(closed_rings):,} | max beads: {best_beads}",
        flush=True,
    )

    # Kiss-degree leaderboard
    all_connected = set(ext_adj.keys()) | set(int_adj.keys())
    deg_list = []
    for u in all_connected:
        de = len(ext_adj[u])
        di = len(int_adj[u])
        deg_list.append((de + di, u, de, di))
    deg_list.sort(reverse=True)
    top_hubs = [
        {"cid": int(u), "r": round(float(cr[u]), 6), "ext": int(de), "int": int(di), "deg": int(dt)}
        for dt, u, de, di in deg_list[:15]
    ]

    # SymPy zero_test verification on one hero kiss pair (from ext_k4 or apoll_k4)
    sympy_ok = False
    verified_pair: list[int] = []
    if ext_k4 or apoll_k4:
        circles_s: list[str] = json.loads((runs / "l3_structures.json").read_text())["circles"]
        if ext_k4:
            q = sorted(ext_k4)[0]
            u, v = q[0], q[1]
            c1 = sp.sympify(circles_s[u])
            c2 = sp.sympify(circles_s[v])
            dsq = (c1.center.x - c2.center.x) ** 2 + (c1.center.y - c2.center.y) ** 2
            sympy_ok = bool(zero_test(dsq - (c1.radius + c2.radius) ** 2))
            verified_pair = [u, v]
        elif apoll_k4:
            q = apoll_k4[0]
            u, v = q[0], q[1]
            c1 = sp.sympify(circles_s[u])
            c2 = sp.sympify(circles_s[v])
            dsq = (c1.center.x - c2.center.x) ** 2 + (c1.center.y - c2.center.y) ** 2
            sympy_ok = bool(zero_test(dsq - (c1.radius - c2.radius) ** 2))
            verified_pair = [u, v]

    hero_apoll = list(apoll_k4[0]) if apoll_k4 else (list(sorted(ext_k4)[0]) if ext_k4 else None)
    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "elapsed_s": round(elapsed, 2),
        "n_circles_scanned": n,
        "n_external_edges": n_ext,
        "n_internal_edges": n_int,
        "n_total_edges": n_ext + n_int,
        "n_connected_circles": len(all_connected),
        "n_descartes_ext_k4": len(ext_k4),
        "n_apollonian_mixed_k4": len(apoll_k4),
        "sample_ext_k4": [list(q) for q in sorted(ext_k4)[:10]],
        "sample_apoll_k4": [list(q) for q in apoll_k4[:10]],
        "n_annulus_pairs_ge3": annulus_pairs_ge3,
        "n_closed_steiner_rings": len(closed_rings),
        "sample_closed_rings": closed_rings[:10],
        "max_annulus_beads": best_beads,
        "best_annulus": best_annulus,
        "top_kiss_hubs": top_hubs,
        "sympy_verified": sympy_ok,
        "sympy_verified_pair": verified_pair,
    }

    out_json = wave / "l3_tangency_networks_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    out_svg = _REPO / "docsrc" / "_static" / "l3_wonders" / "l3_tangency_networks.svg"
    _svg_tangency(out_svg, summary, csigs, best_annulus, hero_apoll)
    print(f"Done in {elapsed:.1f}s -> {out_json.name}, {out_svg.name}")


if __name__ == "__main__":
    main()
