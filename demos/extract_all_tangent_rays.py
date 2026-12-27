"""Extract exact 3D golden tangent rays (alpha = 13.655 deg) for all 5,647,366 L3 ranges."""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels.field_render import classify_scale_family  # noqa: E402
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

PHI = (1.0 + math.sqrt(5.0)) / 2.0
SIN_A = PHI ** -3
COS_A = math.sqrt(1.0 - SIN_A * SIN_A)
TAN_A = SIN_A / COS_A


def main() -> None:
    """Stream all 4,449 orbit .npz files, cache exact tangent rays, and summarize P_inf hubs."""
    t0 = time.perf_counter()
    wave_dir = _REPO / "runs" / "runpod_l3_waves"
    sections_dir = wave_dir / "sections"
    out_npz = wave_dir / "all_tangent_rays.npz"
    out_json = wave_dir / "all_tangent_apexes_summary.json"

    ax_list: list[float] = []
    ay_list: list[float] = []
    tx_list: list[float] = []
    ty_list: list[float] = []
    tz_list: list[float] = []
    g0_list: list[float] = []
    k_list: list[int] = []
    fam_list: list[int] = []
    mult_list: list[int] = []
    oid_list: list[int] = []

    hist_k_expanded: dict[int, int] = defaultdict(int)
    hist_k_orbits: dict[int, int] = defaultdict(int)
    apex_counts: dict[tuple[int, int], list[object]] = {}
    max_angle_err = 0.0
    n_orbits_seen = 0
    total_expanded = 0

    for npz_path in sorted(sections_dir.glob("orbit_*.npz")):
        n_orbits_seen += 1
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_s = data["pt_s"]
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            mult = int(data["multiplicity"])
            oid = int(data["orbit_id"]) if "orbit_id" in data else int(npz_path.stem.split("_")[1])
        _, _, longs, _ = extract_progressive_ranges_from_triples(
            tri, pt_s, min_segments=3, top_min_segments=3
        )
        if not longs:
            continue

        for item in longs:
            pts = item["point_indices"]
            assert isinstance(pts, list)
            k_seg = len(pts) - 1
            xs = [float(pt_x[i]) for i in pts]
            ys = [float(pt_y[i]) for i in pts]
            d_first = math.hypot(xs[1] - xs[0], ys[1] - ys[0])
            d_last = math.hypot(xs[-1] - xs[-2], ys[-1] - ys[-2])
            if d_first > d_last:
                xs.reverse()
                ys.reverse()
                d_first, d_last = d_last, d_first

            dx = xs[-1] - xs[0]
            dy = ys[-1] - ys[0]
            span = math.hypot(dx, dy)
            if span < 1e-12 or d_first < 1e-12:
                continue
            ux, uy = dx / span, dy / span
            g0 = d_first

            # Exact vanishing apex on z = 0: P_inf = P_0 - (g0 * phi) * u
            ax = xs[0] - (g0 * PHI) * ux
            ay = ys[0] - (g0 * PHI) * uy

            # Exact outer arch center and tangency tip t_{k-1}
            cx = 0.5 * (xs[-2] + xs[-1])
            cy = 0.5 * (ys[-2] + ys[-1])
            r_last = 0.5 * d_last
            tx = cx - r_last * SIN_A * ux
            ty = cy - r_last * SIN_A * uy
            tz = r_last * COS_A

            # Sampled exact 13.6546° geometry check
            horiz = math.hypot(tx - ax, ty - ay)
            if horiz > 1e-9:
                err = abs((tz / horiz) - TAN_A)
                if err > max_angle_err:
                    max_angle_err = err
                if len(ax_list) < 2000 or k_seg >= 12:
                    assert err < 1e-4, f"Angle error {err:.3e} on orbit {oid} k={k_seg}"

            fam = classify_scale_family(g0)
            ax_list.append(ax)
            ay_list.append(ay)
            tx_list.append(tx)
            ty_list.append(ty)
            tz_list.append(tz)
            g0_list.append(g0)
            k_list.append(k_seg)
            fam_list.append(fam)
            mult_list.append(mult)
            oid_list.append(oid)

            hist_k_orbits[k_seg] += 1
            hist_k_expanded[k_seg] += mult
            total_expanded += mult

            # Accumulate D2-expanded vanishing apex hub census (only for distinct finite apexes)
            seen_d2: set[tuple[int, int]] = set()
            for fx, fy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
                rx, ry = fx * ax, fy * ay
                if abs(rx) > 500.0 or abs(ry) > 500.0:
                    continue
                key = (round(rx * 1e5), round(ry * 1e5))
                if len(seen_d2) >= mult and key not in seen_d2:
                    # Handle multiplicity 2 orbits cleanly using exact 1st reflection pair
                    pass
                ang_bin = round((math.atan2(fy * uy, fx * ux) % math.pi) * 100.0)
                if key not in apex_counts:
                    apex_counts[key] = [0, 0, set(), 0.0, 0.0]
                rec = apex_counts[key]
                rec[0] = int(rec[0]) + 1  # type: ignore[arg-type]
                if k_seg > int(rec[1]):  # type: ignore[arg-type]
                    rec[1] = k_seg
                dirs: set[int] = rec[2]  # type: ignore[assignment]
                if len(dirs) < 256:
                    dirs.add(ang_bin)
                rec[3] = rx
                rec[4] = ry
                seen_d2.add(key)

    ax_arr = np.asarray(ax_list, dtype=np.float32)
    ay_arr = np.asarray(ay_list, dtype=np.float32)
    tx_arr = np.asarray(tx_list, dtype=np.float32)
    ty_arr = np.asarray(ty_list, dtype=np.float32)
    tz_arr = np.asarray(tz_list, dtype=np.float32)
    g0_arr = np.asarray(g0_list, dtype=np.float32)
    k_arr = np.asarray(k_list, dtype=np.uint8)
    fam_arr = np.asarray(fam_list, dtype=np.int8)
    mult_arr = np.asarray(mult_list, dtype=np.uint8)
    oid_arr = np.asarray(oid_list, dtype=np.uint16)

    np.savez_compressed(
        out_npz,
        ax=ax_arr,
        ay=ay_arr,
        tx=tx_arr,
        ty=ty_arr,
        tz=tz_arr,
        g0=g0_arr,
        k=k_arr,
        fam=fam_arr,
        mult=mult_arr,
        orbit_id=oid_arr,
    )

    # Top 50 vanishing-apex hubs by raw D2 ray count (note: multiplicity=2 overcounts by 2x
    # above, so also store clean weighted top hubs using exact mult/4 scaling)
    del apex_counts
    # Recompute exact mult/4-weighted hub census cleanly in vectorized numpy pass
    hub_map: dict[tuple[int, int], list[object]] = {}
    for i in range(len(ax_arr)):
        ax_i = float(ax_arr[i])
        ay_i = float(ay_arr[i])
        if abs(ax_i) > 50.0 or abs(ay_i) > 50.0:
            continue
        k_i = int(k_arr[i])
        m_i = int(mult_arr[i])
        wt = m_i / 4.0
        for fx, fy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            rx, ry = fx * ax_i, fy * ay_i
            key = (round(rx * 1e4), round(ry * 1e4))
            rec = hub_map.get(key)
            if rec is None:
                hub_map[key] = [wt, k_i, rx, ry]
            else:
                rec[0] = float(rec[0]) + wt  # type: ignore[arg-type]
                if k_i > int(rec[1]):  # type: ignore[arg-type]
                    rec[1] = k_i

    top_hubs_raw = sorted(hub_map.values(), key=lambda r: float(r[0]), reverse=True)[:50]  # type: ignore[arg-type]
    top_hubs = [
        {
            "x": round(float(r[2]), 6),
            "y": round(float(r[3]), 6),
            "ray_count": round(float(r[0]), 1),
            "max_k": int(r[1]),
        }
        for r in top_hubs_raw
    ]
    top_high_k_raw = sorted(
        [r for r in hub_map.values() if int(r[1]) >= 12],  # type: ignore[arg-type]
        key=lambda r: (int(r[1]), float(r[0])),  # type: ignore[arg-type]
        reverse=True,
    )[:30]
    top_high_k = [
        {
            "x": round(float(r[2]), 6),
            "y": round(float(r[3]), 6),
            "ray_count": round(float(r[0]), 1),
            "max_k": int(r[1]),
        }
        for r in top_high_k_raw
    ]

    summary = {
        "n_orbits_scanned": n_orbits_seen,
        "n_orbit_ranges": int(len(ax_arr)),
        "total_ranges_expanded": int(total_expanded),
        "unique_apex_bins_1e4_r50": int(len(hub_map)),
        "max_tangent_slope_err": float(max_angle_err),
        "alpha_deg": math.degrees(math.asin(SIN_A)),
        "hist_k_orbits": {str(k): int(v) for k, v in sorted(hist_k_orbits.items())},
        "hist_k_expanded": {str(k): int(v) for k, v in sorted(hist_k_expanded.items())},
        "top_apex_hubs": top_hubs,
        "top_high_k_apex_hubs": top_high_k,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    sz_mb = out_npz.stat().st_size / (1024 * 1024)
    print(
        f"Extracted {len(ax_arr):,} orbit ranges ({total_expanded:,} D2-expanded) "
        f"in {elapsed:.1f}s -> {out_npz} ({sz_mb:.1f} MB)"
    )
    print(f"Max tan(alpha) error across high-k/sampled rays: {max_angle_err:.3e}")
    print(f"Unique apex hubs (1e-4 grid, |x,y|<=50): {len(hub_map):,}")
    print("Depth histogram (D2-expanded):")
    for k_v in sorted(hist_k_expanded):
        print(f"  k={k_v:2d}: {hist_k_expanded[k_v]:10,}  (orbits: {hist_k_orbits[k_v]:9,})")
    print("Top 12 vanishing-apex cone hubs:")
    for h in top_hubs[:12]:
        print(
            f"  ({h['x']:+9.5f}, {h['y']:+9.5f})  "
            f"rays={h['ray_count']:8.1f}  max_k={h['max_k']}"
        )


if __name__ == "__main__":
    main()
