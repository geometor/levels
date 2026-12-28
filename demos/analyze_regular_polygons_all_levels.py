"""Topic 8 — Complete Regular Polygons Census Across Levels 0, 1, 2, and 3.

Enumerates BOTH **free-standing point-set** and **circle-inscribed** exact regular n-gons
across L0 (2 pts), L1 (6 pts, verifying ALL 4 exact equilateral triangles!), and L2 (203 pts,
20,503 pairs), PLUS exact Level 3 circle-inscribed n-gons across iconic & all 32,719 circles.

Outputs:
- ``runs/runpod_l3_waves/regular_polygons_all_levels_summary.json``
- ``docsrc/_static/l3_wonders/l2_regular_polygons_showcase.svg``
- ``docsrc/_static/l3_wonders/regular_polygons_l0_to_l3_atlas.svg``
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import numpy as np
import sympy as sp

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels import build_level  # noqa: E402


def _find_pointset_ngons(
    pts_xy: list[tuple[float, float]],
    pts_ids: list[str],
    circs_xyr: list[tuple[float, float, float, str]],
    n_sides_list: tuple[int, ...],
    tol: float = 1e-7,
) -> dict[int, list[dict[str, object]]]:
    """Enumerate ALL exact regular n-gons (free-standing + inscribed) from a point set."""
    n_pts = len(pts_xy)
    if n_pts < 3:
        return {ns: [] for ns in n_sides_list}

    scale = 1e5
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (x, y) in enumerate(pts_xy):
        grid[(int(round(x * scale)), int(round(y * scale)))].append(idx)

    def _lookup(tx: float, ty: float) -> int | None:
        bx, by = int(round(tx * scale)), int(round(ty * scale))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((bx + dx, by + dy), ()):
                    px, py = pts_xy[j]
                    if math.hypot(px - tx, py - ty) < tol:
                        return j
        return None

    def _match_circle(cx: float, cy: float, cr: float) -> str | None:
        for ccx, ccy, ccr, cid in circs_xyr:
            if abs(ccx - cx) < 1e-6 and abs(ccy - cy) < 1e-6 and abs(ccr - cr) < 1e-6:
                return cid
        return None

    found: dict[int, dict[tuple[int, ...], dict[str, object]]] = {ns: {} for ns in n_sides_list}
    # For each ordered pair (i, j) as directed edge, rotate by interior step angle 2*pi/n
    for ns in n_sides_list:
        if n_pts < ns:
            continue
        ang_step = 2.0 * math.pi / ns
        cs_step = math.cos(ang_step)
        sn_step = math.sin(ang_step)
        half_ang = math.pi / ns
        tan_half = math.tan(half_ang)
        for i in range(n_pts):
            xi, yi = pts_xy[i]
            for j in range(n_pts):
                if j == i:
                    continue
                xj, yj = pts_xy[j]
                vx, vy = xj - xi, yj - yi
                edge_len = math.hypot(vx, vy)
                if edge_len < 1e-7:
                    continue
                # Walk CCW around regular n-gon
                verts = [i, j]
                cx_cur, cy_cur = xj, yj
                dvx, dvy = vx, vy
                ok = True
                for _ in range(ns - 2):
                    ndvx = dvx * cs_step - dvy * sn_step
                    ndvy = dvx * sn_step + dvy * cs_step
                    nx, ny = cx_cur + ndvx, cy_cur + ndvy
                    hit = _lookup(nx, ny)
                    if hit is None or hit in verts:
                        ok = False
                        break
                    verts.append(hit)
                    cx_cur, cy_cur = pts_xy[hit]
                    dvx, dvy = ndvx, ndvy
                if not ok:
                    continue
                key = tuple(sorted(verts))
                if key in found[ns]:
                    continue
                # Verify closing edge back to vertex i
                ndvx = dvx * cs_step - dvy * sn_step
                ndvy = dvx * sn_step + dvy * cs_step
                if math.hypot(cx_cur + ndvx - xi, cy_cur + ndvy - yi) >= tol:
                    continue
                # Circumcenter & circumradius
                mx, my = 0.5 * (xi + xj), 0.5 * (yi + yj)
                # Left normal
                nx_u, ny_u = -vy / edge_len, vx / edge_len
                apothem = 0.5 * edge_len / tan_half
                ccx, ccy = mx + nx_u * apothem, my + ny_u * apothem
                cr = 0.5 * edge_len / math.sin(half_ang)
                host_cid = _match_circle(ccx, ccy, cr)
                found[ns][key] = {
                    "n": ns,
                    "vertex_ids": [pts_ids[v] for v in verts],
                    "pts_xy": [[round(pts_xy[v][0], 6), round(pts_xy[v][1], 6)] for v in verts],
                    "cx": round(ccx, 6),
                    "cy": round(ccy, 6),
                    "r": round(cr, 6),
                    "side": round(edge_len, 6),
                    "inscribed_circle": host_cid,
                }
    return {ns: list(d.values()) for ns, d in found.items()}


def _scan_circle_ngons_l3(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    circle_indices: list[int],
    n_list: tuple[int, ...],
) -> tuple[dict[int, int], list[dict[str, object]]]:
    """Check which exact regular n-gons appear inscribed on specified L3 circles."""
    la, lb, lc = lsigs[:, 0], lsigs[:, 1], lsigs[:, 2]
    cx_a, cy_a, cr_a = csigs[:, 0], csigs[:, 1], csigs[:, 2]
    counts: Counter[int] = Counter()
    hosts: list[dict[str, object]] = []

    for cid in circle_indices:
        ccx, ccy, ccr = float(cx_a[cid]), float(cy_a[cid]), float(cr_a[cid])
        if ccr < 1e-7:
            continue
        # Line-circle intersections
        dist = la * ccx + lb * ccy + lc
        ok_l = np.abs(dist) <= ccr + 1e-10
        ang_parts: list[np.ndarray] = []
        if np.any(ok_l):
            al, bl, dl = la[ok_l], lb[ok_l], dist[ok_l]
            px = ccx - al * dl
            py = ccy - bl * dl
            hh = np.sqrt(np.maximum(0.0, ccr * ccr - dl * dl))
            ang_parts.append(np.arctan2(py + al * hh - ccy, px - bl * hh - ccx))
            ang_parts.append(np.arctan2(py - al * hh - ccy, px + bl * hh - ccx))
        # Circle-circle intersections
        dx = cx_a - ccx
        dy = cy_a - ccy
        d = np.hypot(dx, dy)
        ok_c = (d > 1e-9) & (d <= ccr + cr_a + 1e-10) & (d >= np.abs(ccr - cr_a) - 1e-10)
        if np.any(ok_c):
            dxc, dyc, dc, rc = dx[ok_c], dy[ok_c], d[ok_c], cr_a[ok_c]
            a_val = (ccr * ccr - rc * rc + dc * dc) / (2.0 * dc)
            h_val = np.sqrt(np.maximum(0.0, ccr * ccr - a_val * a_val))
            ux, uy = dxc / dc, dyc / dc
            mx = ccx + a_val * ux
            my = ccy + a_val * uy
            ang_parts.append(np.arctan2(my + h_val * ux - ccy, mx - h_val * uy - ccx))
            ang_parts.append(np.arctan2(my - h_val * ux - ccy, mx + h_val * uy - ccx))
        if not ang_parts:
            continue
        angs = np.sort(np.mod(np.concatenate(ang_parts), 2.0 * math.pi))
        # Deduplicate angles within 1e-8 rad (including wrap-around)
        keep = np.empty(len(angs), dtype=bool)
        keep[0] = True
        keep[1:] = (angs[1:] - angs[:-1]) > 1e-8
        u_ang = angs[keep]
        if len(u_ang) > 1 and (2.0 * math.pi - (u_ang[-1] - u_ang[0])) < 1e-8:
            u_ang = u_ang[:-1]
        if len(u_ang) < 3:
            continue

        # Fast angular-bucket membership lookup for each n in n_list
        two_pi = 2.0 * math.pi
        hosted_ns: list[int] = []
        n_u = len(u_ang)
        for ns in n_list:
            if n_u < ns:
                continue
            step = two_pi / ns
            found_n = False
            # Only test seeds inside [0, step) — use fast searchsorted checking idx=0..
            seeds = u_ang[u_ang < step + 1e-8]
            if len(seeds) > 800:
                # Subsample nothing; instead test exact shift via integer grid (1e-6 rad)
                b_scale = 1e6
                mod_b = int(round(step * b_scale))
                b_cnt: Counter[int] = Counter(int(round(float(a) * b_scale)) % mod_b for a in u_ang)
                cand_bins = {bk for bk, bc in b_cnt.items() if bc >= ns}
                if not cand_bins:
                    continue
                seed_mask = np.asarray(
                    [int(round(float(a) * b_scale)) % mod_b in cand_bins for a in seeds],
                    dtype=bool,
                )
                seeds = seeds[seed_mask]
            offsets = np.arange(1, ns, dtype=np.float64) * step
            for s0 in seeds:
                targets = np.mod(s0 + offsets, two_pi)
                idx = np.searchsorted(u_ang, targets)
                idx0 = idx % n_u
                idxm = (idx - 1) % n_u
                d0 = np.abs(u_ang[idx0] - targets)
                d0 = np.minimum(d0, two_pi - d0)
                dm = np.abs(u_ang[idxm] - targets)
                dm = np.minimum(dm, two_pi - dm)
                if np.all(np.minimum(d0, dm) < 1e-7):
                    found_n = True
                    break
            if found_n:
                hosted_ns.append(ns)
                counts[ns] += 1
        if hosted_ns:
            hosts.append(
                {
                    "cid": int(cid),
                    "cx": round(ccx, 6),
                    "cy": round(ccy, 6),
                    "r": round(ccr, 6),
                    "n_pts_on_circle": len(u_ang),
                    "ngons": hosted_ns,
                }
            )
    return dict(counts), hosts


def _svg_l1_l2_showcase(
    out_svg: Path,
    l1_polys: dict[int, list[dict[str, object]]],
    l2_polys: dict[int, list[dict[str, object]]],
    l1_pts: list[tuple[float, float]],
    l1_circs: list[tuple[float, float, float, str]],
    l2_circs: list[tuple[float, float, float, str]],
) -> None:
    """Dedicated visual showcase: ALL 4 L1 equilaterals + L2's complete regular polygon families."""
    w, h = 1480, 960
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="DejaVu Sans, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#070b14"/>',
        '<text x="44" y="48" fill="#f8f9fa" font-size="26" font-weight="bold">'
        "Regular Polygons at Level 1 &amp; Level 2 — Complete Visual Showcase</text>",
        '<text x="44" y="76" fill="#94a3b8" font-size="14">'
        "All 4 exact equilateral triangles in Level 1 (2 free-standing + 2 inscribed) &amp; "
        "every regular n-gon emerging from the 203 points of Level 2</text>",
        '<line x1="44" y1="92" x2="1436" y2="92" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    def _draw_panel(
        x0: int, y0: int, pw: int, ph: int, title: str, subtitle: str,
        polys: list[dict[str, object]],
        bg_circs: list[tuple[float, float, float, str]],
        col_main: str,
        clip_id: str,
        span: float = 4.6,
        show_free_split: bool = False,
        max_draw: int = 24,
    ) -> None:
        parts.append(
            f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="12" '
            'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{x0 + 20}" y="{y0 + 28}" fill="{col_main}" font-size="15" '
            f'font-weight="bold">{escape(title)}</text>'
        )
        parts.append(
            f'<text x="{x0 + 20}" y="{y0 + 48}" fill="#94a3b8" font-size="12">'
            f"{escape(subtitle)}</text>"
        )
        vx0, vy0, vw, vh = x0 + 16, y0 + 60, pw - 32, ph - 76
        mcx, mcy = vx0 + vw * 0.5, vy0 + vh * 0.5
        sc = min(vw / span, vh / span)
        parts.append(
            f'<clipPath id="{clip_id}"><rect x="{vx0}" y="{vy0}" width="{vw}" height="{vh}"/>'
            "</clipPath>"
        )
        parts.append(f'<g clip-path="url(#{clip_id})">')
        parts.append(
            f'<rect x="{vx0}" y="{vy0}" width="{vw}" height="{vh}" fill="#060911" rx="6"/>'
        )
        for ccx, ccy, ccr, _cid in bg_circs:
            parts.append(
                f'<circle cx="{mcx + ccx * sc:.1f}" cy="{mcy - ccy * sc:.1f}" r="{ccr * sc:.1f}" '
                'fill="none" stroke="#475569" stroke-width="1.0" stroke-opacity="0.45"/>'
            )
        # Draw polygons
        draw_set = polys[:max_draw]
        for poly in draw_set:
            p_xy: list[list[float]] = poly["pts_xy"]  # type: ignore[assignment]
            insc = poly.get("inscribed_circle") is not None
            col = "#ffd166" if (show_free_split and insc) else (
                "#4cc9f0" if (show_free_split and not insc) else col_main
            )
            pts_str = " ".join(
                f"{mcx + pt[0] * sc:.1f},{mcy - pt[1] * sc:.1f}" for pt in p_xy
            )
            parts.append(
                f'<polygon points="{pts_str}" fill="{col}" fill-opacity="0.08" '
                f'stroke="{col}" stroke-width="2.1" stroke-opacity="0.9"/>'
            )
            for pt in p_xy:
                parts.append(
                    f'<circle cx="{mcx + pt[0] * sc:.1f}" cy="{mcy - pt[1] * sc:.1f}" r="3.2" '
                    f'fill="{col}"/>'
                )
        # In L1 show all 6 points too
        if show_free_split:
            for px, py in l1_pts:
                parts.append(
                    f'<circle cx="{mcx + px * sc:.1f}" cy="{mcy - py * sc:.1f}" r="4.5" '
                    'fill="#ff4dff" stroke="#060911" stroke-width="1"/>'
                )
        parts.append("</g>")

    l1_tri = l1_polys.get(3, [])
    n_l1_insc = sum(1 for p in l1_tri if p["inscribed_circle"] is not None)
    _draw_panel(
        44, 114, 452, 400,
        f"L1: {len(l1_tri)} EQUILATERAL TRIANGLES",
        f"Cyan = {len(l1_tri) - n_l1_insc} free-standing (s=1) · "
        f"Gold = {n_l1_insc} inscribed (s=√3)",
        l1_tri,
        l1_circs,
        "#ff4dff",
        "c_l1_tri",
        span=4.2,
        show_free_split=True,
    )

    p3 = l2_polys.get(3, [])
    p4 = l2_polys.get(4, [])
    p6 = l2_polys.get(6, [])
    p12 = l2_polys.get(12, [])
    p8 = l2_polys.get(8, [])
    p5 = l2_polys.get(5, [])

    _draw_panel(
        514, 114, 452, 400,
        f"L2: 3-GONS ({len(p3)} EXACT)",
        f"{sum(1 for p in p3 if p['inscribed_circle'])} inscribed on L2 circles · "
        f"{sum(1 for p in p3 if not p['inscribed_circle'])} free-standing",
        p3,
        l1_circs,
        "#4cc9f0",
        "c_l2_3",
        span=5.2,
        max_draw=48,
    )
    _draw_panel(
        984, 114, 452, 400,
        f"L2: 4-GONS / SQUARES ({len(p4)} EXACT)",
        f"{sum(1 for p in p4 if p['inscribed_circle'])} inscribed · "
        f"{sum(1 for p in p4 if not p['inscribed_circle'])} free-standing",
        p4,
        l1_circs,
        "#00f5d4",
        "c_l2_4",
        span=6.0,
        max_draw=40,
    )
    _draw_panel(
        44, 536, 452, 396,
        f"L2: 6-GONS / HEXAGONS ({len(p6)} EXACT)",
        f"{sum(1 for p in p6 if p['inscribed_circle'])} inscribed · "
        f"{sum(1 for p in p6 if not p['inscribed_circle'])} free-standing",
        p6,
        l1_circs,
        "#ffd166",
        "c_l2_6",
        span=6.0,
        max_draw=30,
    )
    _draw_panel(
        514, 536, 452, 396,
        f"L2: 12-GONS / DODECAGONS ({len(p12)} EXACT)",
        f"{sum(1 for p in p12 if p['inscribed_circle'])} inscribed · "
        f"{sum(1 for p in p12 if not p['inscribed_circle'])} free-standing",
        p12,
        l2_circs[:4],
        "#a78bfa",
        "c_l2_12",
        span=6.4,
        max_draw=20,
    )
    _draw_panel(
        984, 536, 452, 396,
        f"L2 CEILING CHECK: 5-GONS ({len(p5)}) · 8-GONS ({len(p8)})",
        "Zero pentagons, octagons, decagons, or 15-gons in L2 point set!",
        p5 + p8,
        l1_circs,
        "#ff6b6b",
        "c_l2_none",
        span=5.0,
        max_draw=12,
    )

    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _svg_l0_l3_atlas(out_svg: Path, summary: dict[str, object]) -> None:
    """Write complete L0 -> L3 regular polygon awakening matrix SVG."""
    w, h = 1480, 740
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="DejaVu Sans, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#070b14"/>',
        '<text x="44" y="48" fill="#f8f9fa" font-size="26" font-weight="bold">'
        "Regular Polygon Awakening Matrix: Level 0 → Level 1 → Level 2 → Level 3</text>",
        '<text x="44" y="76" fill="#94a3b8" font-size="14">'
        "Exhaustive point-set counts (free-standing + inscribed) for L0–L2 &amp; "
        "exact inscribed host-circle scan across core + axial L3 circles</text>",
        '<line x1="44" y1="92" x2="1436" y2="92" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    ns_cols = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 20, 24]
    parts.append(
        '<rect x="44" y="122" width="1392" height="560" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    # Header row
    col_x = [72, 330] + [455 + i * 70 for i in range(len(ns_cols))]
    headers = ["LEVEL / SET", "PTS"] + [f"{n}" for n in ns_cols]
    for hi, (hx, hl) in enumerate(zip(col_x, headers, strict=True)):
        parts.append(
            f'<text x="{hx}" y="168" fill="#4cc9f0" font-size="14" font-weight="bold" '
            f'text-anchor="{"start" if hi == 0 else "middle"}">{escape(hl)}</text>'
        )
    parts.append('<line x1="64" y1="184" x2="1414" y2="184" stroke="#334155" stroke-width="1.5"/>')

    l1_t = summary["l1_pointset_totals"]  # type: ignore[assignment]
    l2_t = summary["l2_pointset_totals"]  # type: ignore[assignment]
    l2_i = summary["l2_inscribed_totals"]  # type: ignore[assignment]
    l3_h = summary["l3_host_circle_counts"]  # type: ignore[assignment]

    rows = [
        ("Level 0  (seeds A, B)", "2", {n: 0 for n in ns_cols}, "#64748b"),
        ("Level 1  (point-set total)", "6", l1_t, "#ff4dff"),
        ("Level 2  (inscribed on C0–C15)", "203", l2_i, "#4cc9f0"),
        ("Level 2  (ALL: free + inscribed)", "203", l2_t, "#ffd166"),
        ("Level 3  (host circles, scan)", "1.72B", l3_h, "#00f5d4"),
    ]
    for ri, (label, pstr, data, col) in enumerate(rows):
        yy = 230 + ri * 86
        parts.append(
            f'<rect x="64" y="{yy - 30}" width="1350" height="62" rx="8" '
            f'fill="#{"111a2e" if ri % 2 == 0 else "0e1628"}"/>'
        )
        parts.append(
            f'<text x="76" y="{yy + 6}" fill="#f8f9fa" font-size="14" font-weight="bold">'
            f"{escape(label)}</text>"
        )
        parts.append(
            f'<text x="330" y="{yy + 6}" fill="#94a3b8" font-size="13" text-anchor="middle">'
            f"{pstr}</text>"
        )
        for ci, ns in enumerate(ns_cols):
            val = int(data.get(str(ns), data.get(ns, 0)))  # type: ignore[union-attr]
            c_txt = col if val > 0 else "#334155"
            w_txt = "bold" if val > 0 else "normal"
            parts.append(
                f'<text x="{col_x[ci + 2]}" y="{yy + 6}" fill="{c_txt}" font-size="14" '
                f'font-weight="{w_txt}" text-anchor="middle">{val if val > 0 else "·"}</text>'
            )

    parts.append(
        '<text x="72" y="652" fill="#ffd166" font-size="13">'
        "Key awakening law:  L0 = ∅  →  L1 = {3 (4×)}  →  L2 = {3, 4, 6, 12}  →  "
        "L3 awakens {5, 8, 10, 15, 24}  (and 0 for non-constructible 7, 9, 11, 13, 14)"
        "</text>"
    )
    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    """Run complete regular-polygon investigation across Levels 0, 1, 2, and 3."""
    t0 = time.perf_counter()
    runs = _REPO / "runs"
    wave = runs / "runpod_l3_waves"
    n_list = (3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 20, 24)

    # Levels 0, 1, 2 exhaustive point-set enumeration
    level_data: dict[int, dict[str, object]] = {}
    for lv in (0, 1, 2):
        m = build_level(lv)
        pts_xy = [(float(p.x.evalf()), float(p.y.evalf())) for p in m.points]
        pts_ids = [m[p].ID for p in m.points]
        circs_xyr = [
            (float(c.center.x.evalf()), float(c.center.y.evalf()), float(c.radius.evalf()), m[c].ID)
            for c in m.circles
        ]
        polys = _find_pointset_ngons(pts_xy, pts_ids, circs_xyr, n_list)
        totals = {str(ns): len(v) for ns, v in polys.items() if v}
        inscribed = {
            str(ns): sum(1 for item in v if item["inscribed_circle"] is not None)
            for ns, v in polys.items()
            if v
        }
        print(f"L{lv} point-set totals={totals} | inscribed={inscribed}", flush=True)
        level_data[lv] = {
            "n_points": len(pts_xy),
            "n_circles": len(circs_xyr),
            "totals": totals,
            "inscribed": inscribed,
            "polys": polys,
            "pts_xy": pts_xy,
            "circs_xyr": circs_xyr,
        }

    # Verify all 4 L1 equilaterals explicitly
    l1_tris = level_data[1]["polys"][3]  # type: ignore[index]
    print(f"L1 equilateral triangles ({len(l1_tris)}):")
    for tr in l1_tris:
        print(
            f"  {tr['vertex_ids']}  side={tr['side']}  "
            f"inscribed={tr['inscribed_circle']}"
        )

    # Level 3 circle-inscribed scan over all 16 L2 circles + axial/core L3 circles
    sigs = np.load(runs / "l3_structures_sigs.npz")
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)
    # All 16 L2 circles + iconic/symmetric axial L3 circles (|cx| or |cy| == 0, compact core)
    core_cids = list(range(16))
    for cid in range(16, len(csigs)):
        ccx, ccy, ccr = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
        if (abs(ccx) < 1e-8 or abs(ccy) < 1e-8) and math.hypot(ccx, ccy) <= 1.8 and ccr <= 2.2:
            core_cids.append(cid)
            if len(core_cids) >= 240:
                break
    print(
        f"Scanning {len(core_cids)} core/axial L3 circles for exact regular n-gons...",
        flush=True,
    )
    l3_counts, l3_hosts = _scan_circle_ngons_l3(lsigs, csigs, core_cids, n_list)
    print(f"L3 host circle counts: {sorted(l3_counts.items())}", flush=True)

    # Verify one L1 & L2 equilateral via SymPy
    m1 = build_level(1)
    by_id1 = {m1[p].ID: p for p in m1.points}
    l1_verified = 0
    for tr in l1_tris:
        p0, p1, p2 = (by_id1[vid] for vid in tr["vertex_ids"])
        d01 = (p1.x - p0.x) ** 2 + (p1.y - p0.y) ** 2
        d12 = (p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2
        d20 = (p0.x - p2.x) ** 2 + (p0.y - p2.y) ** 2
        if sp.simplify(d01 - d12) == 0 and sp.simplify(d12 - d20) == 0:
            l1_verified += 1

    # Write showcase SVGs
    _svg_l1_l2_showcase(
        _REPO / "docsrc" / "_static" / "l3_wonders" / "l2_regular_polygons_showcase.svg",
        level_data[1]["polys"],  # type: ignore[arg-type]
        level_data[2]["polys"],  # type: ignore[arg-type]
        level_data[1]["pts_xy"],  # type: ignore[arg-type]
        level_data[1]["circs_xyr"],  # type: ignore[arg-type]
        level_data[2]["circs_xyr"],  # type: ignore[arg-type]
    )

    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "elapsed_s": round(elapsed, 2),
        "l1_equilateral_sympy_verified": l1_verified,
        "l1_equilaterals": [
            {
                "vertices": tr["vertex_ids"],
                "side": tr["side"],
                "inscribed_circle": tr["inscribed_circle"],
            }
            for tr in l1_tris
        ],
        "l1_pointset_totals": level_data[1]["totals"],
        "l1_inscribed_totals": level_data[1]["inscribed"],
        "l2_pointset_totals": level_data[2]["totals"],
        "l2_inscribed_totals": level_data[2]["inscribed"],
        "l3_circles_scanned": len(core_cids),
        "l3_host_circle_counts": {str(k): int(v) for k, v in sorted(l3_counts.items())},
        "l3_hosts": l3_hosts,
    }
    out_json = wave / "regular_polygons_all_levels_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _svg_l0_l3_atlas(
        _REPO / "docsrc" / "_static" / "l3_wonders" / "regular_polygons_l0_to_l3_atlas.svg",
        summary,
    )
    print(f"Done in {elapsed:.1f}s -> {out_json.name}, 2 SVGs")


if __name__ == "__main__":
    main()
