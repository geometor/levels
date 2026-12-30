"""Ultra-deep Level-3 axis microscope explorations (Sets V-VIII, 12 crisp 4K plates).

Imports ``L3FabricLibrary`` and exact float64 arc helpers from ``demos/l3_fabric_explorer.py``.
Renders strictly zero-blur native 3840x2160 4K plates into ``docsrc/_static/l3_fabric/``:
  - Set V:   Into the Origin Q8=(0,0) (123x -> 1,125x -> 18,000x inner sanctum diamond)
  - Set VI:  Three-Prime Radical Collisions ("Orion's Belt") on y=0 and x=0 (1,125x-1,260x)
  - Set VII: Soddy Kiss X4 -> Seed B x-axis corridor & 15,000x compass graze
  - Set VIII: Orthogonal axis-centered (1,277 x vs 1,163 y) & 66 axis-tangent circles
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parents[0]
SERIES_COMMON = REPO_ROOT / "videos" / "series" / "common"
for _p in (str(DEMO_DIR), str(REPO_ROOT / "src"), str(SERIES_COMMON)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from explorer_render import (  # noqa: E402
    BG_RGB,
    EXPLORER_CORAL,
    EXPLORER_GOLD,
    EXPLORER_SEED,
    EXPLORER_TEAL,
    EXPLORER_WHITE,
    ExplorerCanvas,
    accum_circles_fast,
    composite_explorer_over_rgb,
)

from l3_fabric_explorer import (  # noqa: E402
    OUT_DIR,
    H,
    L3FabricLibrary,
    W,
    _clip_line_to_rect,
    _draw_exact_circle_arcs_ss,
    _draw_halo_label_ss,
    _tone_map_dual_hue,
    _tone_map_single_channel,
)

BeaconSpec = tuple[float, float, str, tuple[int, int, int], tuple[float, float]]


def _draw_points_ss(
    draw: ImageDraw.ImageDraw,
    pts_data: dict[str, object],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
    *,
    r_ord: float = 2.8,
    r_hub: float = 4.6,
    r_gold: float = 6.2,
) -> None:
    """Draw delicate jewel-sharp Explorer intersection dots (zero blur)."""
    pts: np.ndarray = pts_data["pts"]  # type: ignore[assignment]
    deg: np.ndarray = pts_data["deg"]  # type: ignore[assignment]
    is_g: np.ndarray = pts_data["is_golden"]  # type: ignore[assignment]
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    for k in np.where((~is_g) & (deg <= 2))[0]:
        px = (float(pts[k, 0]) - xmin) * sc_x
        py = (ymax - float(pts[k, 1])) * sc_y
        ro = r_ord + 1.8
        draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
        draw.ellipse([px - r_ord, py - r_ord, px + r_ord, py + r_ord], fill=(*EXPLORER_WHITE, 225))
    for k in np.where((~is_g) & (deg >= 3))[0]:
        px = (float(pts[k, 0]) - xmin) * sc_x
        py = (ymax - float(pts[k, 1])) * sc_y
        ro = r_hub + 2.2
        draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
        draw.ellipse([px - r_hub, py - r_hub, px + r_hub, py + r_hub], fill=(*EXPLORER_TEAL, 255))
    for k in np.where(is_g)[0]:
        px = (float(pts[k, 0]) - xmin) * sc_x
        py = (ymax - float(pts[k, 1])) * sc_y
        ro = r_gold + 2.6
        draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
        draw.ellipse(
            [px - r_gold, py - r_gold, px + r_gold, py + r_gold], fill=(*EXPLORER_GOLD, 255)
        )


def _draw_beacons_ss(
    draw: ImageDraw.ImageDraw,
    beacons: list[BeaconSpec],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    sw: int,
    sh: int,
    *,
    rr: float = 6.5,
    font_size: int = 50,
) -> None:
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    for bx, by, lbl, col, off in beacons:
        px = (bx - xmin) * sc_x
        py = (ymax - by) * sc_y
        ro = rr + 3.5
        draw.ellipse([px - ro, py - ro, px + ro, py + ro], fill=(*BG_RGB, 255))
        draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(*col, 255))
        if lbl:
            _draw_halo_label_ss(
                draw, bx, by, lbl, xmin, xmax, ymin, ymax, sw, sh,
                col, offset_px=off, font_size=font_size,
            )


def _render_vector_highlight(
    lib: L3FabricLibrary,
    cx: float,
    cy: float,
    half_x: float,
    *,
    l_idx: np.ndarray,
    c_idx: np.ndarray,
    hi_lines: list[tuple[int, tuple[int, int, int, int], int]] | None = None,
    hi_circles: list[tuple[int, tuple[int, int, int, int], int]] | None = None,
    line_rgba: tuple[int, int, int, int] = (76, 201, 240, 108),
    circle_rgba: tuple[int, int, int, int] = (232, 121, 249, 118),
    line_w: int = 2,
    circle_w: int = 2,
    pts_data: dict[str, object] | None = None,
    beacons: list[BeaconSpec] | None = None,
    dot_radii: tuple[float, float, float] = (2.8, 4.6, 6.2),
    beacon_r: float = 6.5,
    axis_guides: tuple[bool, bool] = (False, False),
) -> Image.Image:
    ss = 2
    sw, sh = W * ss, H * ss
    hy = half_x * H / W
    xmin, xmax, ymin, ymax = cx - half_x, cx + half_x, cy - hy, cy + hy
    sc_x = sw / (xmax - xmin)
    sc_y = sh / (ymax - ymin)
    im = Image.new("RGBA", (sw, sh), (*BG_RGB, 255))
    draw = ImageDraw.Draw(im, "RGBA")

    if axis_guides[0] and ymin <= 0.0 <= ymax:
        py0 = (ymax - 0.0) * sc_y
        draw.line([(0.0, py0), (float(sw), py0)], fill=(255, 255, 255, 62), width=2)
    if axis_guides[1] and xmin <= 0.0 <= xmax:
        px0 = (0.0 - xmin) * sc_x
        draw.line([(px0, 0.0), (px0, float(sh))], fill=(255, 255, 255, 62), width=2)

    for cid in c_idx:
        _draw_exact_circle_arcs_ss(
            draw, float(lib.ccx[cid]), float(lib.ccy[cid]), float(lib.ccr[cid]),
            xmin, xmax, ymin, ymax, sw, sh, circle_rgba, circle_w,
        )
    for lid in l_idx:
        seg = _clip_line_to_rect(
            float(lib.la[lid]), float(lib.lb[lid]), float(lib.lc[lid]), xmin, xmax, ymin, ymax
        )
        if seg is not None:
            (x0, y0), (x1, y1) = seg
            draw.line(
                [((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                 ((x1 - xmin) * sc_x, (ymax - y1) * sc_y)],
                fill=line_rgba, width=line_w,
            )

    if hi_circles:
        for cid, rgba, wd in hi_circles:
            _draw_exact_circle_arcs_ss(
                draw, float(lib.ccx[cid]), float(lib.ccy[cid]), float(lib.ccr[cid]),
                xmin, xmax, ymin, ymax, sw, sh, rgba, wd,
            )
    if hi_lines:
        for lid, rgba, wd in hi_lines:
            seg = _clip_line_to_rect(
                float(lib.la[lid]), float(lib.lb[lid]), float(lib.lc[lid]), xmin, xmax, ymin, ymax
            )
            if seg is not None:
                (x0, y0), (x1, y1) = seg
                draw.line(
                    [((x0 - xmin) * sc_x, (ymax - y0) * sc_y),
                     ((x1 - xmin) * sc_x, (ymax - y1) * sc_y)],
                    fill=rgba, width=wd,
                )

    if pts_data is not None:
        _draw_points_ss(
            draw, pts_data, xmin, xmax, ymin, ymax, sw, sh,
            r_ord=dot_radii[0], r_hub=dot_radii[1], r_gold=dot_radii[2],
        )
    if beacons:
        _draw_beacons_ss(draw, beacons, xmin, xmax, ymin, ymax, sw, sh, rr=beacon_r)
    return im.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)


def _render_set5_origin_sanctum(lib: L3FabricLibrary) -> dict[str, object]:
    """Set V: Origin Q8=(0,0) from 123x horn-angle wings down to 18,000x inner diamond."""
    stats: dict[str, object] = {}

    # 5A: 123x horn-angle osculating wings around (0, 0)
    t0 = time.monotonic()
    hx_a = 0.11
    hy_a = hx_a * H / W
    xmin, xmax, ymin, ymax = -hx_a, hx_a, -hy_a, hy_a
    base = lib.render_c99_sharp(0.0, 0.0, hx_a, mode="together", gamma=1.78)
    base_dim = Image.fromarray(
        np.clip(np.asarray(base, dtype=np.float32) * 0.56, 0, 255).astype(np.uint8), mode="RGB"
    )
    ss = 2
    sw, sh = W * ss, H * ss
    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")

    tx_orig = np.where((np.abs(np.abs(lib.ccy) - lib.ccr) < 1e-8) & (np.abs(lib.ccx) < 1e-8))[0]
    ty_orig = np.where((np.abs(np.abs(lib.ccx) - lib.ccr) < 1e-8) & (np.abs(lib.ccy) < 1e-8))[0]
    ox_orig = np.where((np.abs(lib.ccy) < 1e-8) & (np.abs(np.abs(lib.ccx) - lib.ccr) < 1e-8))[0]
    oy_orig = np.where((np.abs(lib.ccx) < 1e-8) & (np.abs(np.abs(lib.ccy) - lib.ccr) < 1e-8))[0]

    for cid in ox_orig:
        _draw_exact_circle_arcs_ss(
            draw, float(lib.ccx[cid]), float(lib.ccy[cid]), float(lib.ccr[cid]),
            xmin, xmax, ymin, ymax, sw, sh, (232, 121, 249, 175), 3,
        )
    for cid in oy_orig:
        _draw_exact_circle_arcs_ss(
            draw, float(lib.ccx[cid]), float(lib.ccy[cid]), float(lib.ccr[cid]),
            xmin, xmax, ymin, ymax, sw, sh, (232, 121, 249, 175), 3,
        )
    for cid in tx_orig:
        _draw_exact_circle_arcs_ss(
            draw, float(lib.ccx[cid]), float(lib.ccy[cid]), float(lib.ccr[cid]),
            xmin, xmax, ymin, ymax, sw, sh, (*EXPLORER_GOLD, 215), 3,
        )
    for cid in ty_orig:
        _draw_exact_circle_arcs_ss(
            draw, float(lib.ccx[cid]), float(lib.ccy[cid]), float(lib.ccr[cid]),
            xmin, xmax, ymin, ymax, sw, sh, (*EXPLORER_TEAL, 215), 3,
        )
    _draw_beacons_ss(
        draw, [(0.0, 0.0, "Q8", EXPLORER_WHITE, (24, -64))],
        xmin, xmax, ymin, ymax, sw, sh, rr=8.0, font_size=46,
    )
    out_5a = composite_explorer_over_rgb(base_dim, ov.resize((W, H), Image.Resampling.LANCZOS))
    out_5a.save(OUT_DIR / "set5_a_origin_horn_angles_120x_4k.png", compress_level=3)
    stats["horn_angles_123x"] = {
        "tangent_x_circles": int(len(tx_orig)),
        "tangent_y_circles": int(len(ty_orig)),
        "orth_x_centered": int(len(ox_orig)),
        "orth_y_centered": int(len(oy_orig)),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set5-A] Origin horn angles ({stats['horn_angles_123x']})")

    # 5B: 1,125x lattice around (0, 0)
    t0 = time.monotonic()
    hx_b = 0.012
    l_b, c_b, (xmin_b, xmax_b, ymin_b, ymax_b) = lib.active_in_box(0.0, 0.0, hx_b)
    sol_b = lib.solve_box_intersections(l_b, c_b, xmin_b, xmax_b, ymin_b, ymax_b)
    im_5b = _render_vector_highlight(
        lib, 0.0, 0.0, hx_b, l_idx=l_b, c_idx=c_b,
        line_rgba=(76, 201, 240, 118), circle_rgba=(232, 121, 249, 124),
        pts_data=sol_b,
        beacons=[(0.0, 0.0, "Q8", EXPLORER_WHITE, (28, -68))],
        dot_radii=(2.6, 4.4, 6.2), beacon_r=7.0, axis_guides=(True, True),
    )
    im_5b.save(OUT_DIR / "set5_b_origin_lattice_1125x_4k.png", compress_level=3)
    stats["origin_1125x"] = {
        "active_lines": int(len(l_b)),
        "active_circles": int(len(c_b)),
        "unique_all": int(sol_b["n_total_unique"]),
        "golden_matched": int(np.sum(sol_b["is_golden"])),  # type: ignore[arg-type]
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set5-B] Origin 1,125x ({stats['origin_1125x']})")

    # 5C: 18,000x inner sanctum diamond around (0, 0)
    t0 = time.monotonic()
    hx_c = 0.00075
    l_c, c_c, (xmin_c, xmax_c, ymin_c, ymax_c) = lib.active_in_box(0.0, 0.0, hx_c)
    sol_c = lib.solve_box_intersections(l_c, c_c, xmin_c, xmax_c, ymin_c, ymax_c)
    # Find the exact 4 innermost non-origin lines cutting x-axis around +/-0.00013504
    mlx = np.abs(lib.la) > 1e-11
    xl = np.abs(-lib.lc / np.where(mlx, lib.la, 1.0))
    inner_x = np.where(mlx & (np.abs(xl - 0.00013504) < 3e-6))[0]
    hi_l = [(int(lid), (*EXPLORER_GOLD, 235), 4) for lid in inner_x]
    # Next ring cutting y-axis near +/-0.00034347
    mly = np.abs(lib.lb) > 1e-11
    yl = np.abs(-lib.lc / np.where(mly, lib.lb, 1.0))
    inner_y = np.where(mly & (np.abs(yl - 0.00034347) < 3e-6))[0]
    hi_l.extend([(int(lid), (*EXPLORER_TEAL, 200), 3) for lid in inner_y])

    im_5c = _render_vector_highlight(
        lib, 0.0, 0.0, hx_c, l_idx=l_c, c_idx=c_c,
        hi_lines=hi_l,
        line_rgba=(76, 201, 240, 128), circle_rgba=(232, 121, 249, 138),
        line_w=3, circle_w=3,
        pts_data=sol_c,
        beacons=[
            (0.0, 0.0, "Q8 (0,0)", EXPLORER_WHITE, (28, -74)),
            (0.00013504, 0.0, "+1.35×10⁻⁴", EXPLORER_GOLD, (20, 22)),
            (-0.00013504, 0.0, "−1.35×10⁻⁴", EXPLORER_GOLD, (-318, 22)),
        ],
        dot_radii=(3.4, 5.4, 7.2), beacon_r=7.0, axis_guides=(True, True),
    )
    im_5c.save(OUT_DIR / "set5_c_origin_inner_sanctum_18000x_4k.png", compress_level=3)
    stats["origin_18000x"] = {
        "half_x": hx_c,
        "active_lines": int(len(l_c)),
        "active_circles": int(len(c_c)),
        "unique_all": int(sol_c["n_total_unique"]),
        "inner_x_lines": [int(i) for i in inner_x],
        "inner_y_lines": [int(i) for i in inner_y],
        "golden_matched": int(np.sum(sol_c["is_golden"])),  # type: ignore[arg-type]
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set5-C] Origin 18,000x ({stats['origin_18000x']})")
    return stats


def _render_set6_prime_triplets(lib: L3FabricLibrary) -> dict[str, object]:
    """Set VI: Three-prime radical collisions ('Orion's Belt') along y-axis & x-axis."""
    stats: dict[str, object] = {}

    # 6A: y-axis triplet (0.3961435, 0.4019238, 0.4091752)
    t0 = time.monotonic()
    cy_a, hx_a = 0.4026, 0.019
    l_a, c_a, (xmin_a, xmax_a, ymin_a, ymax_a) = lib.active_in_box(0.0, cy_a, hx_a)
    sol_a = lib.solve_box_intersections(l_a, c_a, xmin_a, xmax_a, ymin_a, ymax_a)
    y_trip = [
        (0.3961435, "0.3961 · 12", (232, 121, 249), (34, 16)),
        (0.4019238, "0.4019 · 67", EXPLORER_TEAL, (-380, -32)),
        (0.4091752, "0.4092 · 45", EXPLORER_GOLD, (34, -52)),
    ]
    hi_ca: list[tuple[int, tuple[int, int, int, int], int]] = []
    for yv, _, col, _ in y_trip:
        hits = np.where(
            np.abs(np.hypot(0.0 - lib.ccx[c_a], yv - lib.ccy[c_a]) - lib.ccr[c_a]) < 1e-6
        )[0]
        for idx in hits:
            hi_ca.append((int(c_a[idx]), (*col, 130), 2))
    im_6a = _render_vector_highlight(
        lib, 0.0, cy_a, hx_a, l_idx=l_a, c_idx=c_a,
        hi_circles=hi_ca,
        line_rgba=(76, 201, 240, 72), circle_rgba=(130, 80, 160, 48),
        pts_data=sol_a,
        beacons=[(0.0, yv, lbl, col, off) for yv, lbl, col, off in y_trip],
        dot_radii=(2.4, 4.0, 5.6), beacon_r=7.5, axis_guides=(False, True),
    )
    im_6a.save(OUT_DIR / "set6_a_yaxis_prime_triplet_11_3_7_1260x_4k.png", compress_level=3)
    stats["y_triplet_0402"] = {
        "active_lines": int(len(l_a)),
        "active_circles": int(len(c_a)),
        "unique_all": int(sol_a["n_total_unique"]),
        "golden_matched": int(np.sum(sol_a["is_golden"])),  # type: ignore[arg-type]
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set6-A] y-axis prime triplet ({stats['y_triplet_0402']})")

    # 6B & 6C: Orion's Belt on x-axis at x=0.9568 and x=1.9568
    configs = [
        (
            "set6_b_xaxis_orions_belt_0957_1125x_4k.png",
            "x_belt_0957",
            0.9568,
            [
                (math.sqrt(6.0) - 1.5, "0.9495 · 36c/0l", EXPLORER_GOLD, (-240, -110)),
                (math.sqrt(33.0) / 6.0, "0.9574 · 13", (232, 121, 249), (-110, 62)),
                (2.0 * math.sqrt(3.0) - 2.5, "0.9641 · 16", EXPLORER_TEAL, (22, -110)),
            ],
        ),
        (
            "set6_c_xaxis_orions_belt_1957_1125x_4k.png",
            "x_belt_1957",
            1.9568,
            [
                (math.sqrt(6.0) - 0.5, "1.9495 · 13", EXPLORER_GOLD, (-220, -110)),
                (1.0 + math.sqrt(33.0) / 6.0, "1.9574 · 24", (232, 121, 249), (-110, 62)),
                (2.0 * math.sqrt(3.0) - 1.5, "1.9641 · 39", EXPLORER_TEAL, (22, -110)),
            ],
        ),
    ]
    for fname, key, cx_b, x_trip in configs:
        t0 = time.monotonic()
        hx_b = 0.012
        l_b, c_b, (xmin_b, xmax_b, ymin_b, ymax_b) = lib.active_in_box(cx_b, 0.0, hx_b)
        sol_b = lib.solve_box_intersections(l_b, c_b, xmin_b, xmax_b, ymin_b, ymax_b)
        hi_cb: list[tuple[int, tuple[int, int, int, int], int]] = []
        for xv, _, col, _ in x_trip:
            hits = np.where(
                np.abs(np.hypot(xv - lib.ccx[c_b], 0.0 - lib.ccy[c_b]) - lib.ccr[c_b]) < 1e-6
            )[0]
            for idx in hits:
                hi_cb.append((int(c_b[idx]), (*col, 155), 3))
        im_b = _render_vector_highlight(
            lib, cx_b, 0.0, hx_b, l_idx=l_b, c_idx=c_b,
            hi_circles=hi_cb,
            line_rgba=(76, 201, 240, 74), circle_rgba=(130, 80, 160, 48),
            pts_data=sol_b,
            beacons=[(xv, 0.0, lbl, col, off) for xv, lbl, col, off in x_trip],
            dot_radii=(2.6, 4.4, 6.2), beacon_r=7.5, axis_guides=(True, False),
        )
        im_b.save(OUT_DIR / fname, compress_level=3)
        stats[key] = {
            "cx": cx_b,
            "active_lines": int(len(l_b)),
            "active_circles": int(len(c_b)),
            "unique_all": int(sol_b["n_total_unique"]),
            "golden_matched": int(np.sum(sol_b["is_golden"])),  # type: ignore[arg-type]
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        print(f"[Set6] {fname} ({stats[key]})")
    return stats


def _render_set7_x4_to_b(lib: L3FabricLibrary) -> dict[str, object]:
    """Set VII: Corridor from Soddy Kiss X4=(sqrt(3)-3/2,0) to Seed B=(1/2,0) down to 15,000x."""
    stats: dict[str, object] = {}
    x4 = math.sqrt(3.0) - 1.5

    # 7A: 73x corridor interferometer X4 <-> B
    t0 = time.monotonic()
    cx_a, hx_a = 0.366, 0.185
    base = lib.render_c99_sharp(cx_a, 0.0, hx_a, mode="together", gamma=1.74)
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
    ec.draw_point(x4, 0.0, cx_a, 0.0, hx_a, radius_px=1.6, ring_px=0.9, fill_color=EXPLORER_GOLD)
    ec.draw_label(
        x4, 0.0, "X4", cx_a, 0.0, hx_a, offset_px=(-16, -24), size_px=20, color=EXPLORER_GOLD
    )
    ec.draw_point(0.5, 0.0, cx_a, 0.0, hx_a, radius_px=1.35, ring_px=0.75, is_seed=True)
    ec.draw_label(
        0.5, 0.0, "B", cx_a, 0.0, hx_a, offset_px=(18, -22), size_px=20, color=EXPLORER_SEED
    )
    composite_explorer_over_rgb(base, ec.finish()).save(
        OUT_DIR / "set7_a_xaxis_corridor_X4_to_B_73x_4k.png", compress_level=3
    )
    stats["corridor_73x"] = {"elapsed_s": round(time.monotonic() - t0, 2)}
    print("[Set7-A] X4 <-> B corridor")

    # 7B: 6,136x Soddy Kiss X4 microscope
    t0 = time.monotonic()
    hx_b = 0.0022
    l_b, c_b, (xmin_b, xmax_b, ymin_b, ymax_b) = lib.active_in_box(x4, 0.0, hx_b)
    sol_b = lib.solve_box_intersections(l_b, c_b, xmin_b, xmax_b, ymin_b, ymax_b)
    hi_cb = [
        (12, (*EXPLORER_TEAL, 235), 4),
        (404, (*EXPLORER_GOLD, 245), 4),
    ]
    im_7b = _render_vector_highlight(
        lib, x4, 0.0, hx_b, l_idx=l_b, c_idx=c_b,
        hi_circles=hi_cb,
        line_rgba=(76, 201, 240, 122), circle_rgba=(232, 121, 249, 130),
        line_w=3, circle_w=3,
        pts_data=sol_b,
        beacons=[(x4, 0.0, "X4  C12↔C404", EXPLORER_GOLD, (32, -88))],
        dot_radii=(3.4, 5.2, 7.0), beacon_r=7.0, axis_guides=(True, False),
    )
    im_7b.save(OUT_DIR / "set7_b_soddy_kiss_X4_6100x_4k.png", compress_level=3)
    stats["soddy_X4_6100x"] = {
        "x": round(x4, 8),
        "active_lines": int(len(l_b)),
        "active_circles": int(len(c_b)),
        "unique_all": int(sol_b["n_total_unique"]),
        "golden_matched": int(np.sum(sol_b["is_golden"])),  # type: ignore[arg-type]
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set7-B] Soddy kiss X4 6,100x ({stats['soddy_X4_6100x']})")

    # 7C: 15,000x Seed B compass graze (C5394 & C5674 missing B by 1.37e-4!)
    t0 = time.monotonic()
    hx_c = 0.00090
    l_c, c_c, (xmin_c, xmax_c, ymin_c, ymax_c) = lib.active_in_box(0.5, 0.0, hx_c)
    sol_c = lib.solve_box_intersections(l_c, c_c, xmin_c, xmax_c, ymin_c, ymax_c)
    hi_cc = [
        (5394, (*EXPLORER_CORAL, 240), 4),
        (5674, (*EXPLORER_CORAL, 240), 4),
    ]
    im_7c = _render_vector_highlight(
        lib, 0.5, 0.0, hx_c, l_idx=l_c, c_idx=c_c,
        hi_circles=hi_cc,
        line_rgba=(76, 201, 240, 125), circle_rgba=(232, 121, 249, 134),
        line_w=3, circle_w=3,
        pts_data=sol_c,
        beacons=[
            (0.5, 0.0, "B", EXPLORER_SEED, (24, -74)),
            (0.49986267, 0.0, "−1.37×10⁻⁴", EXPLORER_CORAL, (-365, 28)),
        ],
        dot_radii=(3.4, 5.4, 7.2), beacon_r=6.8, axis_guides=(True, False),
    )
    im_7c.save(OUT_DIR / "set7_c_seed_B_compass_graze_15000x_4k.png", compress_level=3)
    stats["seed_B_15000x"] = {
        "half_x": hx_c,
        "graze_x": 0.49986267,
        "graze_dist": round(0.5 - 0.49986267, 8),
        "graze_circles": [5394, 5674],
        "active_lines": int(len(l_c)),
        "active_circles": int(len(c_c)),
        "unique_all": int(sol_c["n_total_unique"]),
        "golden_matched": int(np.sum(sol_c["is_golden"])),  # type: ignore[arg-type]
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set7-C] Seed B 15,000x ({stats['seed_B_15000x']})")
    return stats


def _render_set8_orthogonal_axes(lib: L3FabricLibrary) -> dict[str, object]:
    """Set VIII: 1,277 x-centered vs 1,163 y-centered circles + 66 axis-tangent circles."""
    stats: dict[str, object] = {}
    mx_c = np.abs(lib.ccy) < 1e-8
    my_c = np.abs(lib.ccx) < 1e-8
    tx_c = np.abs(np.abs(lib.ccy) - lib.ccr) < 1e-8
    ty_c = np.abs(np.abs(lib.ccx) - lib.ccr) < 1e-8

    # 8A: x-axis centered only (1,277)
    t0 = time.monotonic()
    hx = 2.40
    hy = hx * H / W
    bx = np.zeros((H, W), dtype=np.float32)
    accum_circles_fast(
        bx, lib.ccx[mx_c], lib.ccy[mx_c], lib.ccr[mx_c], xmin=-hx, xmax=hx, ymin=-hy, ymax=hy
    )
    im_8a = _tone_map_single_channel(bx, "cyan", gamma=1.48, floor_pct=14.0)
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
    ec.draw_point(-0.5, 0.0, 0.0, 0.0, hx, radius_px=1.35, ring_px=0.75, is_seed=True)
    ec.draw_point(0.5, 0.0, 0.0, 0.0, hx, radius_px=1.35, ring_px=0.75, is_seed=True)
    composite_explorer_over_rgb(im_8a, ec.finish()).save(
        OUT_DIR / "set8_a_xaxis_centered_1277_circles_4k.png", compress_level=3
    )
    print(f"[Set8-A] 1,277 x-centered circles ({time.monotonic() - t0:.1f}s)")

    # 8B: y-axis centered only (1,163)
    t0 = time.monotonic()
    by = np.zeros((H, W), dtype=np.float32)
    accum_circles_fast(
        by, lib.ccx[my_c], lib.ccy[my_c], lib.ccr[my_c], xmin=-hx, xmax=hx, ymin=-hy, ymax=hy
    )
    im_8b = _tone_map_single_channel(by, "magenta", gamma=1.48, floor_pct=14.0)
    ec2 = ExplorerCanvas(W, H, ss=2, transparent=True)
    ec2.draw_point(-0.5, 0.0, 0.0, 0.0, hx, radius_px=1.35, ring_px=0.75, is_seed=True)
    ec2.draw_point(0.5, 0.0, 0.0, 0.0, hx, radius_px=1.35, ring_px=0.75, is_seed=True)
    composite_explorer_over_rgb(im_8b, ec2.finish()).save(
        OUT_DIR / "set8_b_yaxis_centered_1163_circles_4k.png", compress_level=3
    )
    print(f"[Set8-B] 1,163 y-centered circles ({time.monotonic() - t0:.1f}s)")

    # 8C: Orthogonal weave zoom (cx=0, cy=0.433, hx=0.96 -> y in [-0.107, 0.973], framing A, B, F)
    t0 = time.monotonic()
    cz_y, hz_x = math.sqrt(3.0) * 0.25, 0.96
    hz_y = hz_x * H / W
    xmin, xmax, ymin, ymax = -hz_x, hz_x, cz_y - hz_y, cz_y + hz_y
    bx_z = np.zeros((H, W), dtype=np.float32)
    by_z = np.zeros((H, W), dtype=np.float32)
    accum_circles_fast(
        bx_z, lib.ccx[mx_c], lib.ccy[mx_c], lib.ccr[mx_c],
        xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
    )
    accum_circles_fast(
        by_z, lib.ccx[my_c], lib.ccy[my_c], lib.ccr[my_c],
        xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
    )
    base_z = _tone_map_dual_hue(
        bx_z, by_z,
        rgb_a=(56.0, 206.0, 248.0), rgb_b=(236.0, 86.0, 252.0),
        gamma_a=1.30, gamma_b=1.32, floor_pct=8.0,
    )
    ss = 2
    sw, sh = W * ss, H * ss
    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov, "RGBA")
    tang_ids = np.where(tx_c | ty_c)[0]
    for cid in tang_ids:
        _draw_exact_circle_arcs_ss(
            draw, float(lib.ccx[cid]), float(lib.ccy[cid]), float(lib.ccr[cid]),
            xmin, xmax, ymin, ymax, sw, sh, (*EXPLORER_GOLD, 165), 2,
        )
    # Jewel-tiny seeds A, B and Vesica peak F
    _draw_beacons_ss(
        draw,
        [
            (-0.5, 0.0, "A", EXPLORER_SEED, (-44, -52)),
            (0.5, 0.0, "B", EXPLORER_SEED, (20, -52)),
            (0.0, math.sqrt(3.0) * 0.5, "F", EXPLORER_WHITE, (20, -52)),
        ],
        xmin, xmax, ymin, ymax, sw, sh, rr=5.5, font_size=42,
    )
    out_8c = composite_explorer_over_rgb(base_z, ov.resize((W, H), Image.Resampling.LANCZOS))
    out_8c.save(OUT_DIR / "set8_c_orthogonal_axis_weave_zoom_4k.png", compress_level=3)
    stats = {
        "x_centered_circles": int(mx_c.sum()),
        "y_centered_circles": int(my_c.sum()),
        "tangent_to_x_axis": int(tx_c.sum()),
        "tangent_to_y_axis": int(ty_c.sum()),
        "tangent_union": int(len(tang_ids)),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    print(f"[Set8-C] Orthogonal weave + 66 tangent circles ({stats})")
    return stats


def main() -> None:
    """Render all 12 deep-dive axis plates (Sets V-VIII) and write l3_axis_deep_summary.json."""
    t_all = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lib = L3FabricLibrary()
    s5 = _render_set5_origin_sanctum(lib)
    s6 = _render_set6_prime_triplets(lib)
    s7 = _render_set7_x4_to_b(lib)
    s8 = _render_set8_orthogonal_axes(lib)
    summary = {
        "resolution": [W, H],
        "set5_origin_sanctum": s5,
        "set6_prime_triplets": s6,
        "set7_x4_to_b": s7,
        "set8_orthogonal_axes": s8,
        "total_elapsed_s": round(time.monotonic() - t_all, 2),
    }
    (OUT_DIR / "l3_axis_deep_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"DONE: 12 deep-dive 4K plates in {summary['total_elapsed_s']:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
