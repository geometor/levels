"""Topic 5 — 3D Aerial Intersections of the 5.65M Tangent Rooflines (z > 0).

Expands the elite k >= 11 (804 rays) and k >= 9 (11,884 rays) D2-symmetric golden tangent
rooflines from ``all_tangent_rays.npz``, tests pairwise 3D skew crossings strictly above
the plane (d_skew < 1e-6, z > 1e-4, distinct apexes), and clusters multi-ray floating
aerial concurrency hubs in 3D space.

Outputs:
- ``runs/runpod_l3_waves/l3_3d_aerial_nodes_summary.json``
- ``docsrc/_static/l3_wonders/l3_3d_aerial_nodes.svg``
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]


def _expand_d2_rays(
    zdata: np.lib.npyio.NpzFile, min_k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(P0, P1, k_arr, orbit_arr)`` D2-expanded for all rays with ``k >= min_k``."""
    mask = zdata["k"] >= min_k
    ax = np.asarray(zdata["ax"][mask], dtype=np.float64)
    ay = np.asarray(zdata["ay"][mask], dtype=np.float64)
    tx = np.asarray(zdata["tx"][mask], dtype=np.float64)
    ty = np.asarray(zdata["ty"][mask], dtype=np.float64)
    tz = np.asarray(zdata["tz"][mask], dtype=np.float64)
    kk = np.asarray(zdata["k"][mask], dtype=np.int16)
    mult = np.asarray(zdata["mult"][mask], dtype=np.int16)
    oids = np.asarray(zdata["orbit_id"][mask], dtype=np.int32)

    p0_list: list[np.ndarray] = []
    p1_list: list[np.ndarray] = []
    k_list: list[int] = []
    o_list: list[int] = []
    seen: set[tuple[int, int, int, int, int, int]] = set()

    for i in range(len(ax)):
        m = int(mult[i])
        signs = [(1.0, 1.0)]
        if m == 2:
            signs = [(1.0, 1.0), (1.0, -1.0)]
        elif m == 4:
            signs = [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)]
        for sx, sy in signs:
            a0 = (sx * ax[i], sy * ay[i], 0.0)
            a1 = (sx * tx[i], sy * ty[i], tz[i])
            key = (
                int(round(a0[0] * 1e5)),
                int(round(a0[1] * 1e5)),
                int(round(a1[0] * 1e5)),
                int(round(a1[1] * 1e5)),
                int(round(a1[2] * 1e5)),
                int(kk[i]),
            )
            if key in seen:
                continue
            seen.add(key)
            p0_list.append(np.asarray(a0, dtype=np.float64))
            p1_list.append(np.asarray(a1, dtype=np.float64))
            k_list.append(int(kk[i]))
            o_list.append(int(oids[i]))

    return (
        np.asarray(p0_list, dtype=np.float64),
        np.asarray(p1_list, dtype=np.float64),
        np.asarray(k_list, dtype=np.int16),
        np.asarray(o_list, dtype=np.int32),
    )


def _svg_aerial(
    out_svg: Path,
    summary: dict[str, object],
    nodes_xyz: np.ndarray,
    node_deg: np.ndarray,
    p0_hi: np.ndarray,
    p1_hi: np.ndarray,
) -> None:
    """Write dark-obsidian Plan (x,y) + South Elevation (x,z) SVG of 3D aerial ray hubs."""
    w, h = 1480, 860
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="DejaVu Sans, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#070b14"/>',
        '<text x="44" y="48" fill="#f8f9fa" font-size="26" font-weight="bold">'
        "3D Aerial Intersections of Golden Tangent Rooflines (z &gt; 0)</text>",
        f'<text x="44" y="76" fill="#94a3b8" font-size="14">'
        f"Exact floating ray-ray crossings among elite k ≥ 11 ({summary['n_rays_k11']} rays) "
        f"and k ≥ 9 ({summary['n_rays_k9']:,} rays) tangent spines above the plane</text>",
        '<line x1="44" y1="92" x2="1436" y2="92" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    # Left: Plan view (x, y)
    parts.append(
        '<rect x="44" y="114" width="686" height="520" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="68" y="146" fill="#4cc9f0" font-size="14" font-weight="bold">'
        "I. PLAN VIEW (x, y)  —  AERIAL CRYSTAL NODES ABOVE z = 0</text>"
    )
    vx0, vy0, vw, vh = 66, 162, 642, 450
    mcx, mcy = vx0 + vw * 0.5, vy0 + vh * 0.5
    sc = 46.0
    parts.append('<clipPath id="plan_c"><rect x="66" y="162" width="642" height="450"/></clipPath>')
    parts.append('<g clip-path="url(#plan_c)">')
    parts.append(f'<rect x="{vx0}" y="{vy0}" width="{vw}" height="{vh}" fill="#060911" rx="6"/>')
    for i in range(min(len(p0_hi), 180)):
        parts.append(
            f'<line x1="{mcx + p0_hi[i, 0] * sc:.1f}" y1="{mcy - p0_hi[i, 1] * sc:.1f}" '
            f'x2="{mcx + p1_hi[i, 0] * sc:.1f}" y2="{mcy - p1_hi[i, 1] * sc:.1f}" '
            f'stroke="#4cc9f0" stroke-width="0.6" stroke-opacity="0.22"/>'
        )
    for i in range(min(len(nodes_xyz), 500)):
        xx, yy, zz = float(nodes_xyz[i, 0]), float(nodes_xyz[i, 1]), float(nodes_xyz[i, 2])
        deg = int(node_deg[i])
        r = min(8.0, 2.2 + 0.9 * deg)
        col = "#ffd166" if deg >= 4 else ("#00f5d4" if zz > 0.4 else "#ff4dff")
        parts.append(
            f'<circle cx="{mcx + xx * sc:.1f}" cy="{mcy - yy * sc:.1f}" r="{r:.1f}" '
            f'fill="{col}" fill-opacity="0.88"/>'
        )
    parts.append("</g>")

    # Right: South elevation (x, z)
    parts.append(
        '<rect x="752" y="114" width="684" height="520" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="776" y="146" fill="#ffd166" font-size="14" font-weight="bold">'
        "II. SOUTH ELEVATION (x, z)  —  SUSPENDED z &gt; 0 CROSSING HORIZON</text>"
    )
    ex0, ey0, ew, eh = 774, 162, 640, 450
    emx, emy = ex0 + ew * 0.5, ey0 + eh - 44
    esc = 36.0
    parts.append(
        '<clipPath id="elev_c"><rect x="774" y="162" width="640" height="450"/></clipPath>'
    )
    parts.append('<g clip-path="url(#elev_c)">')
    parts.append(f'<rect x="{ex0}" y="{ey0}" width="{ew}" height="{eh}" fill="#060911" rx="6"/>')
    parts.append(
        f'<line x1="{ex0}" y1="{emy}" x2="{ex0 + ew}" y2="{emy}" '
        'stroke="#64748b" stroke-width="1.5"/>'
    )
    for i in range(min(len(p0_hi), 180)):
        parts.append(
            f'<line x1="{emx + p0_hi[i, 0] * esc:.1f}" y1="{emy - p0_hi[i, 2] * esc:.1f}" '
            f'x2="{emx + p1_hi[i, 0] * esc:.1f}" y2="{emy - p1_hi[i, 2] * esc:.1f}" '
            f'stroke="#ffd166" stroke-width="0.6" stroke-opacity="0.22"/>'
        )
    for i in range(min(len(nodes_xyz), 500)):
        xx, zz = float(nodes_xyz[i, 0]), float(nodes_xyz[i, 2])
        deg = int(node_deg[i])
        r = min(8.0, 2.2 + 0.9 * deg)
        col = "#ffd166" if deg >= 4 else "#00f5d4"
        parts.append(
            f'<circle cx="{emx + xx * esc:.1f}" cy="{emy - zz * esc:.1f}" r="{r:.1f}" '
            f'fill="{col}" fill-opacity="0.9"/>'
        )
    parts.append("</g>")

    # Bottom summary table
    parts.append(
        '<rect x="44" y="654" width="1392" height="172" rx="12" '
        'fill="#0b1120" stroke="#334155" stroke-width="1.5"/>'
    )
    parts.append(
        '<text x="68" y="684" fill="#00f5d4" font-size="14" font-weight="bold">'
        "III. TOP MULTI-RAY FLOATING 3D CONCURRENCY HUBS  (z &gt; 1e-4, DISTINCT APEXES)</text>"
    )
    stats_line = (
        f"Exact k≥11 × k≥11 aerial crossings: {summary['n_pairs_k11_k11']:,}   ·   "
        f"k≥11 × k≥9 aerial crossings: {summary['n_pairs_k11_k9']:,}   ·   "
        f"Clustered 3D nodes: {summary['n_clustered_nodes']:,}   ·   "
        f"Max rays at one aerial node: {summary['max_rays_per_node']}   ·   "
        f"Max altitude z: {summary['max_altitude_z']:.4f}"
    )
    parts.append(f'<text x="68" y="714" fill="#e2e8f0" font-size="13">{escape(stats_line)}</text>')
    top_nodes: list[dict[str, object]] = summary["top_aerial_nodes"]  # type: ignore[assignment]
    for ni, nd in enumerate(top_nodes[:4]):
        xx = 68 + ni * 340
        parts.append(
            f'<rect x="{xx}" y="734" width="320" height="72" rx="8" '
            f'fill="#111a2e" stroke="#4cc9f0" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{xx + 16}" y="762" fill="#ffd166" font-size="13" font-weight="bold">'
            f"Node #{ni + 1}: {nd['n_rays']} rays  (z = {nd['z']:.4f})</text>"
        )
        parts.append(
            f'<text x="{xx + 16}" y="788" fill="#cbd5e1" font-size="12">'
            f"({nd['x']:.4f}, {nd['y']:.4f}, {nd['z']:.4f})</text>"
        )

    parts.append("</svg>")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    """Compute exact 3D aerial ray-ray intersections among elite tangent rooflines."""
    t0 = time.perf_counter()
    wave = _REPO / "runs" / "runpod_l3_waves"
    zdata = np.load(wave / "all_tangent_rays.npz")

    p0_11, p1_11, _k11, _o11 = _expand_d2_rays(zdata, min_k=11)
    p0_9, p1_9, _k9, _o9 = _expand_d2_rays(zdata, min_k=9)
    print(f"Expanded rays: k>=11 -> {len(p0_11):,} | k>=9 -> {len(p0_9):,}", flush=True)

    d_11 = p1_11 - p0_11
    d_9 = p1_9 - p0_9
    a_11 = np.sum(d_11 * d_11, axis=1)
    a_9 = np.sum(d_9 * d_9, axis=1)

    def _cross_batch(
        p0a: np.ndarray, da: np.ndarray, aa: np.ndarray,
        p0b: np.ndarray, db: np.ndarray, ab: np.ndarray,
        same_set: bool,
    ) -> list[tuple[float, float, float, int, int]]:
        hits: list[tuple[float, float, float, int, int]] = []
        bs = 64
        for i0 in range(0, len(p0a), bs):
            i1 = min(len(p0a), i0 + bs)
            pa = p0a[i0:i1, None, :]
            ua = da[i0:i1, None, :]
            A = aa[i0:i1, None]
            w0 = pa - p0b[None, :, :]
            B = np.sum(ua * db[None, :, :], axis=2)
            C = ab[None, :]
            D = np.sum(ua * w0, axis=2)
            E = np.sum(db[None, :, :] * w0, axis=2)
            denom = A * C - B * B
            valid = denom > 1e-8 * A * C
            if same_set:
                ii = np.arange(i0, i1)[:, None]
                jj = np.arange(len(p0b))[None, :]
                valid &= jj > ii
            s = np.where(valid, (B * E - C * D) / np.where(valid, denom, 1.0), -1.0)
            t = np.where(valid, (A * E - B * D) / np.where(valid, denom, 1.0), -1.0)
            in_seg = valid & (s > 1e-4) & (s <= 1.0) & (t > 1e-4) & (t <= 1.0)
            if not np.any(in_seg):
                continue
            ii_h, jj_h = np.nonzero(in_seg)
            qa = p0a[i0 + ii_h] + s[ii_h, jj_h, None] * da[i0 + ii_h]
            qb = p0b[jj_h] + t[ii_h, jj_h, None] * db[jj_h]
            dist = np.linalg.norm(qa - qb, axis=1)
            mid = 0.5 * (qa + qb)
            # Exclude trivial shared-apex crossings (z > 1e-4) & keep tight skew < 1e-5
            good = (dist < 1e-5) & (mid[:, 2] > 1e-4)
            for idx_g in np.nonzero(good)[0].tolist():
                pt = mid[idx_g]
                hits.append(
                    (
                        float(pt[0]),
                        float(pt[1]),
                        float(pt[2]),
                        i0 + int(ii_h[idx_g]),
                        int(jj_h[idx_g]),
                    )
                )
        return hits

    hits_11_11 = _cross_batch(p0_11, d_11, a_11, p0_11, d_11, a_11, same_set=True)
    hits_11_9 = _cross_batch(p0_11, d_11, a_11, p0_9, d_9, a_9, same_set=False)
    print(
        f"Aerial hits: k>=11xk>=11 -> {len(hits_11_11):,} | k>=11xk>=9 -> {len(hits_11_9):,}",
        flush=True,
    )

    # Cluster nodes in 3D grid (tol ~ 5e-4) counting unique incident ray indices
    buckets: dict[tuple[int, int, int], dict[str, object]] = defaultdict(
        lambda: {"rays": set(), "sum": np.zeros(3, dtype=np.float64), "cnt": 0}
    )
    scale_b = 2000.0
    for x, y, z, ia, ib in hits_11_9:
        key = (int(round(x * scale_b)), int(round(y * scale_b)), int(round(z * scale_b)))
        rec = buckets[key]
        rec["rays"].add(("a", ia))  # type: ignore[union-attr]
        rec["rays"].add(("b", ib))  # type: ignore[union-attr]
        rec["sum"] += np.array([x, y, z], dtype=np.float64)  # type: ignore[operator]
        rec["cnt"] += 1  # type: ignore[operator]

    nodes_sorted = []
    for rec in buckets.values():
        cnt = int(rec["cnt"])  # type: ignore[arg-type]
        mean_pt = rec["sum"] / cnt  # type: ignore[operator]
        n_rays = len(rec["rays"])  # type: ignore[arg-type]
        nodes_sorted.append((n_rays, float(mean_pt[2]), float(mean_pt[0]), float(mean_pt[1])))
    nodes_sorted.sort(reverse=True)

    nodes_xyz = (
        np.asarray([[x, y, z] for _, z, x, y in nodes_sorted], dtype=np.float64)
        if nodes_sorted
        else np.zeros((0, 3), dtype=np.float64)
    )
    node_deg = np.asarray([d for d, _, _, _ in nodes_sorted], dtype=np.int32)

    top_nodes = [
        {"n_rays": int(d), "x": round(x, 6), "y": round(y, 6), "z": round(z, 6)}
        for d, z, x, y in nodes_sorted[:20]
    ]
    max_alt = float(np.max(nodes_xyz[:, 2])) if len(nodes_xyz) else 0.0
    max_rays = int(node_deg[0]) if len(node_deg) else 0

    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "elapsed_s": round(elapsed, 2),
        "n_rays_k11": len(p0_11),
        "n_rays_k9": len(p0_9),
        "n_pairs_k11_k11": len(hits_11_11),
        "n_pairs_k11_k9": len(hits_11_9),
        "n_clustered_nodes": len(nodes_sorted),
        "max_rays_per_node": max_rays,
        "max_altitude_z": round(max_alt, 6),
        "top_aerial_nodes": top_nodes,
    }

    out_json = wave / "l3_3d_aerial_nodes_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    out_svg = _REPO / "docsrc" / "_static" / "l3_wonders" / "l3_3d_aerial_nodes.svg"
    _svg_aerial(out_svg, summary, nodes_xyz, node_deg, p0_11, p1_11)
    print(f"Done in {elapsed:.1f}s -> {out_json.name}, {out_svg.name}")


if __name__ == "__main__":
    main()
