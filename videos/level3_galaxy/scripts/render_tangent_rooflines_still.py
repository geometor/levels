"""Render 2560x1440 3D preview plate of Golden Tangent Rooflines & Vanishing-Apex Cones."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from export_cathedral_3d import _build_ladder_roof  # noqa: E402
from render_cathedral_3d_wow_1440p import (  # noqa: E402
    FOV_DEG,
    H_OUT,
    W_OUT,
    _arch_pts_3d,
    _build_camera,
    _load_scene,
    _project_polyline,
    _render_background_and_floor,
)

from geometor.levels.field_render import _load_font  # noqa: E402

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_SIN_A = _PHI ** -3
_COS_A = math.sqrt(1.0 - _SIN_A * _SIN_A)
_TAN_A = _SIN_A / _COS_A


def _hex_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def main() -> None:
    """Render 2560x1440 3D Golden Tangent Rooflines & Cones plate."""
    repo = Path(__file__).resolve().parents[3]
    out_path = repo / "docsrc" / "_static" / "l3_wonders" / "l3_3d_tangent_rooflines.png"
    scene = _load_scene()
    base = repo / "runs" / "runpod_l3_waves"
    sec_dir = base / "sections"
    pr = json.loads((base / "progressive_ranges_summary.json").read_text(encoding="utf-8"))

    y0 = float(scene["y0"])  # type: ignore[arg-type]
    exp_x: list[float] = scene["exp_x"]  # type: ignore[assignment]
    con_out_x: list[float] = scene["con_out_x"]  # type: ignore[assignment]
    k13_ladders: list[list[tuple[tuple[float, float], tuple[float, float]]]] = (
        scene["k13_ladders"]  # type: ignore[assignment]
    )

    # Collect all 36 exact ladder rooflines (2 twin k=14 + 32 scale-colored k=13)
    ladders: list[dict[str, object]] = [
        _build_ladder_roof(exp_x, [y0] * len(exp_x), 14, 3265),
        _build_ladder_roof(con_out_x, [y0] * len(con_out_x), 14, 3265),
    ]
    seen_k13: set[tuple[int, int, int, int]] = set()
    for item in pr.get("top_ranges", []):
        if int(item["k_segments"]) != 13:
            continue
        oid = int(item["orbit_id"])
        pts = list(item["point_indices"])
        with np.load(sec_dir / f"orbit_{oid:04d}.npz") as d_k:
            xs = [float(d_k["pt_x"][i]) for i in pts]
            ys = [float(d_k["pt_y"][i]) for i in pts]
        for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            p_a = (round(fx * xs[0] * 100), round(fy * ys[0] * 100))
            p_b = (round(fx * xs[-1] * 100), round(fy * ys[-1] * 100))
            key = (p_a[0], p_a[1], p_b[0], p_b[1]) if p_a <= p_b else (
                p_b[0], p_b[1], p_a[0], p_a[1]
            )
            if key in seen_k13:
                continue
            seen_k13.add(key)
            ladders.append(
                _build_ladder_roof([fx * v for v in xs], [fy * v for v in ys], 13, oid)
            )

    # Elevated front-3/4 camera framing the twin k=14 V-gable + cones + 32 k=13 tangent spines
    eye_t = (10.5, -49.0, 14.5)
    tgt_t = (0.0, y0, 2.8)
    eye, right, up, fwd = _build_camera(eye_t, tgt_t)
    focal = (H_OUT * 0.5) / math.tan(math.radians(FOV_DEG * 0.5))

    canvas = _render_background_and_floor(
        scene, eye, right, up, fwd, a_floor_gold=1.05, a_floor_star=0.85, w=W_OUT, h=H_OUT
    )
    od = ImageDraw.Draw(canvas, "RGBA")

    # Floor reference rings + Vesica + axes
    ang_r = np.linspace(0.0, 2.0 * math.pi, 97)
    for rr, col in (
        (10.0, (44, 62, 88, 92)),
        (29.2254, (255, 209, 102, 108)),
    ):
        rw = np.stack([rr * np.cos(ang_r), rr * np.sin(ang_r), np.zeros_like(ang_r)], axis=-1)
        poly = _project_polyline(rw, eye, right, up, fwd, focal, W_OUT, H_OUT)
        if len(poly) >= 2:
            od.line(poly, fill=col, width=2)
    for gx_v in (-0.5, 0.5):
        vw = np.stack([gx_v + np.cos(ang_r), np.sin(ang_r), np.zeros_like(ang_r)], axis=-1)
        poly = _project_polyline(vw, eye, right, up, fwd, focal, W_OUT, H_OUT)
        if len(poly) >= 2:
            od.line(poly, fill=(255, 77, 255, 195), width=2)

    # Translucent vanishing-apex cones (alpha = 13.655 deg) for twin k=14 apexes
    for sx_a in (-1.0, 1.0):
        ax = sx_a / (2.0 * _PHI * _PHI)
        ay = y0
        r_cone = 30.0
        h_cone = r_cone * _TAN_A
        for z_sgn, op_rib, op_rim in ((1.0, 52, 92), (-0.80, 22, 38)):
            for k in range(16):
                a_k = 2.0 * math.pi * k / 16.0
                rib = np.asarray(
                    [(ax, ay, 0.0), (ax + r_cone * math.cos(a_k), ay + r_cone * math.sin(a_k),
                                     z_sgn * h_cone)]
                )
                poly = _project_polyline(rib, eye, right, up, fwd, focal, W_OUT, H_OUT)
                if len(poly) >= 2:
                    od.line(poly, fill=(255, 228, 160, op_rib), width=2)
            rim_w = np.stack(
                [
                    ax + r_cone * np.cos(ang_r),
                    ay + r_cone * np.sin(ang_r),
                    np.full_like(ang_r, z_sgn * h_cone),
                ],
                axis=-1,
            )
            poly = _project_polyline(rim_w, eye, right, up, fwd, focal, W_OUT, H_OUT)
            if len(poly) >= 2:
                od.line(poly, fill=(255, 218, 118, op_rim), width=2)

    # Faint cyan k=13 arches + primary gold k=14 arches (underneath the bright tangent spines)
    for ladder in k13_ladders:
        for p0, p1 in ladder:
            arch = _arch_pts_3d(p0, p1, n_seg=18)
            poly = _project_polyline(arch, eye, right, up, fwd, focal, W_OUT, H_OUT)
            if len(poly) >= 2:
                od.line(poly, fill=(76, 201, 240, 48), width=1)
    for xs_w in (exp_x, con_out_x):
        for m in range(len(xs_w) - 1):
            arch = _arch_pts_3d((xs_w[m], y0), (xs_w[m + 1], y0), n_seg=42)
            bc = (255, 214, 108) if m % 2 == 0 else (247, 134, 18)
            poly = _project_polyline(arch, eye, right, up, fwd, focal, W_OUT, H_OUT)
            if len(poly) >= 3:
                od.polygon(poly, fill=(*bc, 26))
                od.line(poly, fill=(*bc, 165), width=3)

    # All 36 exact tangent rooflines + z < 0 reflections + exact kiss beads t_m!
    for lad in ladders:
        is14 = int(lad["k"]) == 14  # type: ignore[arg-type]
        rgb = _hex_rgb(str(lad["color"]))
        ax, ay = lad["apex"]  # type: ignore[misc]
        tx, ty, tz = lad["tip"]  # type: ignore[misc]
        # Mirror reflection below z = 0
        seg_r = _project_polyline(
            np.asarray([(ax, ay, 0.0), (tx, ty, -0.80 * tz)]),
            eye, right, up, fwd, focal, W_OUT, H_OUT,
        )
        if len(seg_r) >= 2:
            od.line(seg_r, fill=(*rgb, 96 if is14 else 44), width=4 if is14 else 2)
        # Main spine ray P_inf -> t_{k-1}
        seg = _project_polyline(
            np.asarray([(ax, ay, 0.0), (tx, ty, tz)]),
            eye, right, up, fwd, focal, W_OUT, H_OUT,
        )
        if len(seg) >= 2:
            od.line(seg, fill=(*rgb, 110 if is14 else 58), width=12 if is14 else 5)
            od.line(seg, fill=(*rgb, 255 if is14 else 218), width=5 if is14 else 2)
        # Exact kiss beads t_m
        beads: list[list[float]] = lad["beads"]  # type: ignore[assignment]
        for bx, by, bz in beads:
            bp = _project_polyline(np.asarray([(bx, by, bz)]), eye, right, up, fwd, focal,
                                   W_OUT, H_OUT)
            if len(bp) == 1:
                px_b, py_b = bp[0]
                if -12 <= px_b <= W_OUT + 12 and -12 <= py_b <= H_OUT + 12:
                    rr = 6 if is14 else 3
                    od.ellipse(
                        [px_b - rr, py_b - rr, px_b + rr, py_b + rr],
                        fill=(255, 250, 232, 255) if is14 else (*rgb, 235),
                    )
        # Vanishing apex marker P_inf on z = 0
        ap = _project_polyline(np.asarray([(ax, ay, 0.0)]), eye, right, up, fwd, focal,
                               W_OUT, H_OUT)
        if len(ap) == 1:
            px_a, py_a = ap[0]
            rr = 10 if is14 else 4
            od.ellipse([px_a - rr, py_a - rr, px_a + rr, py_a + rr],
                       outline=(*rgb, 245), width=2)

    # Crisp museum header & bottom-left HUD + callout
    f_t = _load_font(38, bold=True)
    f_s = _load_font(24, bold=False)
    f_lbl = _load_font(22, bold=True)
    title = "Golden Tangent Rooflines  ·  Universal Elevation α = 13.655°"
    sub = (
        "sin α = φ⁻³  ·  spread s = φ⁻⁶ = 9 − 4√5  ·  "
        "Twin k = 14 V-gable + 32 scale-family k = 13 spines"
    )
    tw = max(od.textlength(title, font=f_t), od.textlength(sub, font=f_s))
    od.rectangle([48, H_OUT - 146, 84 + int(tw) + 42, H_OUT - 44], fill=(5, 7, 12, 200))
    od.rectangle([48, H_OUT - 146, 54, H_OUT - 44], fill=(255, 218, 118, 255))
    od.text((76, H_OUT - 132), title, fill=(248, 249, 250, 250), font=f_t)
    od.text((76, H_OUT - 82), sub, fill=(255, 218, 118, 240), font=f_s)

    # Top-right compact legend badge (sized cleanly so zero text clips!)
    lx_box = W_OUT - 610
    od.rectangle([lx_box, 40, W_OUT - 44, 174], fill=(5, 7, 12, 200))
    for i, (col, txt) in enumerate(
        (
            ((255, 244, 209), "White-Gold: k = 14 V-gable (P∞ ≈ ±0.191)"),
            ((46, 213, 155), "Emerald: √3 · k = 13 (orbit 1170)"),
            ((76, 201, 240), "Cyan: √2 · k = 13 (217, 273, 741)"),
            ((255, 77, 255), "Magenta: √(7−3φ) · k = 13 (275, 804)"),
        )
    ):
        yy = 56 + i * 28
        od.rectangle([lx_box + 18, yy + 5, lx_box + 40, yy + 21], fill=(*col, 245))
        od.text((lx_box + 52, yy), txt, fill=(232, 238, 246, 240), font=f_lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved 3D Tangent Rooflines plate -> {out_path}")


if __name__ == "__main__":
    main()
