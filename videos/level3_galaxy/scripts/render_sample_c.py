"""Render Sample C: Pencil from D & Logarithmic Glide P0->P14 (15s, 450 frames, 1280x720)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import sympy as sp
from PIL import Image, ImageDraw

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

W, H = 1280, 720
SS = 2  # 2x supersampling -> 2560x1440 downsampled to 1280x720
SW, SH = W * SS, H * SS
FPS = 30
DURATION_S = 15.0
N_FRAMES = int(FPS * DURATION_S)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _smoothstep(t: float) -> float:
    x = _clamp01(t)
    return x * x * (3.0 - 2.0 * x)


def _save_contact_sheet(frames: list[tuple[float, Image.Image]], out_path: Path) -> None:
    tw, th = 640, 360
    pad = 12
    sheet = Image.new("RGB", (3 * tw + 4 * pad, 2 * th + 3 * pad), (5, 7, 12))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(16, bold=True)
    for idx, (t_s, frm) in enumerate(frames[:6]):
        row, col = divmod(idx, 3)
        px = pad + col * (tw + pad)
        py = pad + row * (th + pad)
        sheet.paste(frm.resize((tw, th), Image.Resampling.LANCZOS), (px, py))
        draw.text((px + 14, py + 12), f"t = {t_s:4.1f}s", fill=(255, 209, 102), font=font)
    sheet.save(out_path)


def _prepare_geometry() -> dict[str, object]:
    """Load exact orbit 3265 k=14 ladders, L3 parent lines, and minimal L2 ancestors."""
    base = _REPO / "runs" / "runpod_l3_waves"
    raw = json.loads((_REPO / "runs" / "l3_structures.json").read_text(encoding="utf-8"))
    lines_srepr: list[str] = raw["lines"]

    with np.load(base / "sections" / "orbit_3265.npz") as data:
        tri = data["triples"]
        pt_s = data["pt_s"]
        pt_x = data["pt_x"]
        pt_y = data["pt_y"]
        pt_sid = data["pt_struct_id"]
        rep_li = int(data["rep_line_idx"])

    _, _, longs, _ = extract_progressive_ranges_from_triples(
        tri, pt_s, min_segments=3, top_min_segments=14
    )
    exp_pts = next(item for item in longs if item["direction"] == "expanding")["point_indices"]
    con_pts = next(item for item in longs if item["direction"] == "contracting")["point_indices"]
    assert isinstance(exp_pts, list) and isinstance(con_pts, list)
    exp_x = [float(pt_x[i]) for i in exp_pts]
    con_x = [float(pt_x[i]) for i in con_pts]
    y0 = float(pt_y[exp_pts[0]])

    m2 = build_level(2)
    l2_xy = {m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points}
    l2_circles = {
        m2[c].ID: ((float(c.center.x.evalf()), float(c.center.y.evalf())), float(c.radius.evalf()))
        for c in m2.circles
    }
    l2_id_list = list(l2_xy.keys())
    l2_arr = np.asarray(list(l2_xy.values()), dtype=np.float64)

    l3_parents: list[tuple[int, bool, tuple[float, float], tuple[float, float]]] = []
    l2_used: set[str] = set()
    for p_ord, idx in enumerate(exp_pts):
        sid = int(pt_sid[idx])
        line_obj: sp.Line = sp.sympify(lines_srepr[sid])
        p1 = (float(line_obj.p1.x.evalf()), float(line_obj.p1.y.evalf()))
        p2 = (float(line_obj.p2.x.evalf()), float(line_obj.p2.y.evalf()))
        is_d = False
        for px, py in (p1, p2):
            dists = np.hypot(l2_arr[:, 0] - px, l2_arr[:, 1] - py)
            bi = int(np.argmin(dists))
            if dists[bi] < 1e-8:
                pid = l2_id_list[bi]
                l2_used.add(pid)
                if pid == "D" and p_ord in (5, 6, 7, 8):
                    is_d = True
        l3_parents.append((p_ord, is_d, p1, p2))

    # Carrier defining points
    carrier: sp.Line = sp.sympify(lines_srepr[rep_li])
    for pt in (carrier.p1, carrier.p2):
        px, py = float(pt.x.evalf()), float(pt.y.evalf())
        dists = np.hypot(l2_arr[:, 0] - px, l2_arr[:, 1] - py)
        bi = int(np.argmin(dists))
        if dists[bi] < 1e-8:
            l2_used.add(l2_id_list[bi])

    l2_anc_circles: list[tuple[tuple[float, float], float]] = []
    l2_by_id = {m2[el].ID: el for el in (*m2.points, *m2.lines, *m2.circles)}
    seen_c: set[str] = set()
    for pid in l2_used:
        el = l2_by_id.get(pid)
        if el is None:
            continue
        parents = getattr(m2[el], "parents", None) or {}
        for par in parents:
            par_id = m2[par].ID
            if par_id in l2_circles and par_id not in seen_c:
                seen_c.add(par_id)
                l2_anc_circles.append(l2_circles[par_id])

    return {
        "exp_x": exp_x,
        "con_x": con_x,
        "y0": y0,
        "d_xy": l2_xy["D"],
        "l2_used_xy": [(pid, l2_xy[pid]) for pid in sorted(l2_used)],
        "l2_anc_circles": l2_anc_circles,
        "l3_parents": l3_parents,
    }


def _camera_at_time(t_s: float, y0: float) -> tuple[float, float, float]:
    """Return ``(cx, cy, half_x)`` for smooth continuous galactic choreography."""
    if t_s < 7.0:
        # Frame Vesica + D-pencil cleanly (x in [-2.6, 5.2])
        u = _smoothstep(t_s / 7.0)
        return (1.1 + 0.25 * u, 0.35, 3.8 + 0.2 * u)
    if t_s < 8.1:
        # Gentle logarithmic dive toward P0 (start of expanding wing)
        u = _smoothstep((t_s - 7.0) / 1.1)
        cx = 1.35 + (0.62 - 1.35) * u
        cy = 0.35 + (y0 + 0.16 - 0.35) * u
        half_x = 4.0 * ((0.55 / 4.0) ** u)
        return (cx, cy, half_x)
    if t_s < 12.6:
        # Telescopic logarithmic glide across x521 scale from P0 to P14
        u = _smoothstep((t_s - 8.1) / 4.5)
        half_x = 0.55 * ((17.5 / 0.55) ** u)
        cx = 0.62 + (15.5 - 0.62) * (u**1.08)
        cy = y0 + 0.16 + (half_x * 0.22 - 0.16) * u
        return (cx, cy, half_x)
    # Final pullback framing BOTH twin Lucas-29 wings
    u = _smoothstep((t_s - 12.6) / 2.4)
    cx = 15.5 * (1.0 - u)
    cy = (y0 + 17.5 * 0.22) * (1.0 - u) + (y0 + 3.2) * u
    half_x = 17.5 * ((34.0 / 17.5) ** u)
    return (cx, cy, half_x)


def _draw_arch(
    draw: ImageDraw.ImageDraw,
    sx0: float,
    sx1: float,
    base_y: float,
    color: tuple[int, int, int, int],
    fill_alpha: int,
    width: int,
    progress: float = 1.0,
) -> None:
    """Draw a smooth semicircular golden arch using 48 polyline segments."""
    if progress <= 0.0:
        return
    r = (sx1 - sx0) / 2.0
    if r < 1.5:
        return
    cx = (sx0 + sx1) / 2.0
    n_seg = 48
    max_ang = math.pi * _clamp01(progress)
    pts: list[tuple[float, float]] = []
    for k in range(n_seg + 1):
        ang = math.pi - (k / n_seg) * max_ang
        pts.append((cx + r * math.cos(ang), base_y - r * math.sin(ang)))
    if fill_alpha > 0 and progress >= 0.999:
        draw.polygon(
            [*pts, (sx1, base_y), (sx0, base_y)],
            fill=(color[0], color[1], color[2], fill_alpha),
        )
    draw.line(pts, fill=color, width=width, joint="curve")


def main() -> None:
    """Render 2x supersampled Sample C directly to FFmpeg."""
    t0 = time.perf_counter()
    geom = _prepare_geometry()
    exp_x: list[float] = geom["exp_x"]  # type: ignore[assignment]
    con_x: list[float] = geom["con_x"]  # type: ignore[assignment]
    y0: float = float(geom["y0"])  # type: ignore[arg-type]
    d_xy: tuple[float, float] = geom["d_xy"]  # type: ignore[assignment]
    l2_used_xy: list[tuple[str, tuple[float, float]]] = geom["l2_used_xy"]  # type: ignore[assignment]
    l2_anc_circles: list[tuple[tuple[float, float], float]] = geom["l2_anc_circles"]  # type: ignore[assignment]
    l3_parents: list[tuple[int, bool, tuple[float, float], tuple[float, float]]] = (
        geom["l3_parents"]  # type: ignore[assignment]
    )

    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_c_pencil_and_ladder.mp4"
    contact_path = out_dir / "sample_c_contact.png"

    f_lbl = _load_font(22 * SS, bold=True)
    f_hud = _load_font(20 * SS, bold=True)
    f_sub = _load_font(14 * SS)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    contact_idx = {25, 100, 175, 270, 345, 440}
    contact_frames: list[tuple[float, Image.Image]] = []
    for fidx in range(N_FRAMES):
        t_s = fidx / FPS
        cx, cy, half_x = _camera_at_time(t_s, y0)
        scale = SW / (2.0 * half_x)

        def tx(x: float) -> float:
            return (x - cx) * scale + SW / 2.0

        def ty(y: float) -> float:
            return SH / 2.0 - (y - cy) * scale

        canvas = Image.new("RGBA", (SW, SH), (5, 7, 12, 255))
        ov = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        # Opacity envelopes
        a_l1 = _smoothstep(t_s / 1.4)
        a_l2 = _smoothstep((t_s - 2.0) / 1.6) * (1.0 - 0.85 * _smoothstep((t_s - 10.0) / 2.5))
        a_other_l3 = _smoothstep((t_s - 5.4) / 1.4) * (1.0 - 0.88 * _smoothstep((t_s - 10.2) / 2.0))
        a_d_pencil_fade = 1.0 - 0.78 * _smoothstep((t_s - 11.2) / 2.2)

        # Layer 1: Violet minimal Level-2 ancestor circles
        if a_l2 > 0.01:
            for (ccx, ccy), cr in l2_anc_circles:
                rp = cr * scale
                if 2.0 < rp < 12000.0:
                    sx_c, sy_c = tx(ccx), ty(ccy)
                    od.ellipse(
                        [sx_c - rp, sy_c - rp, sx_c + rp, sy_c + rp],
                        outline=(123, 97, 255, int(92 * a_l2)),
                        width=max(1, SS),
                    )

        # Layer 0: Magenta Level-1 Vesica circles
        if a_l1 > 0.01:
            rp = 1.0 * scale
            if rp > 2.0:
                for gx in (-0.5, 0.5):
                    sx_v, sy_v = tx(gx), ty(0.0)
                    od.ellipse(
                        [sx_v - rp, sy_v - rp, sx_v + rp, sy_v + rp],
                        outline=(255, 77, 255, int(185 * a_l1)),
                        width=2 * SS,
                    )

        # Symmetry axis y-axis (subtle)
        od.line([(tx(0.0), 0), (tx(0.0), SH)], fill=(42, 57, 79, 130), width=SS)

        # Horizontal carrier line y = sqrt(3)/(2*phi)
        a_carrier = _smoothstep((t_s - 3.6) / 1.0)
        sy0 = ty(y0)
        if a_carrier > 0.01:
            od.line([(0, sy0), (SW, sy0)], fill=(139, 233, 253, int(190 * a_carrier)), width=2 * SS)

        # Layer 2: Other 11 Level-3 cyan parent lines
        if a_other_l3 > 0.01:
            for _p_ord, is_d, p1, p2 in l3_parents:
                if is_d:
                    continue
                dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                nm = math.hypot(dx, dy)
                if nm == 0.0:
                    continue
                ux, uy = dx / nm, dy / nm
                mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
                od.line(
                    [(tx(mx - ux * 40), ty(my - uy * 40)), (tx(mx + ux * 40), ty(my + uy * 40))],
                    fill=(76, 201, 240, int(120 * a_other_l3)),
                    width=max(1, int(1.4 * SS)),
                )

        # Bright teal 4-ray pencil shooting from D (P5, P6, P7, P8)!
        d_ord = 0
        for p_ord, is_d, p1, p2 in l3_parents:
            if not is_d:
                continue
            ray_t = _smoothstep((t_s - (4.2 + 0.35 * d_ord)) / 0.65)
            d_ord += 1
            if ray_t <= 0.01:
                continue
            target_x = exp_x[p_ord]
            dx, dy = target_x - d_xy[0], y0 - d_xy[1]
            cur_end_x = d_xy[0] + dx * (1.0 + 4.0 * ray_t) * ray_t
            cur_end_y = d_xy[1] + dy * (1.0 + 4.0 * ray_t) * ray_t
            back_x = d_xy[0] - dx * 2.5 * ray_t
            back_y = d_xy[1] - dy * 2.5 * ray_t
            al = int(235 * a_d_pencil_fade)
            od.line(
                [(tx(back_x), ty(back_y)), (tx(cur_end_x), ty(cur_end_y))],
                fill=(0, 245, 212, al),
                width=int(2.4 * SS),
            )

        # L2 defining points
        if a_l2 > 0.01:
            for pid, (px, py) in l2_used_xy:
                sx_p, sy_p = tx(px), ty(py)
                if -20 <= sx_p <= SW + 20 and -20 <= sy_p <= SH + 20:
                    col = (
                        (0, 245, 212, int(245 * a_l2))
                        if pid == "D"
                        else (179, 157, 255, int(205 * a_l2))
                    )
                    r_d = 5.5 * SS if pid in ("A", "B", "D") else 3.2 * SS
                    od.ellipse(
                        [sx_p - r_d, sy_p - r_d, sx_p + r_d, sy_p + r_d],
                        fill=(11, 14, 20, 230),
                        outline=col,
                        width=2 * SS,
                    )
                    if pid == "D":
                        od.text((sx_p, sy_p + 12 * SS), "D", fill=col, font=f_lbl, anchor="mt")

        # Always show A and B while close
        if a_l1 > 0.01 and half_x < 12.0:
            ab_al = int(240 * a_l1 * _clamp01((12.0 - half_x) / 6.0))
            for pid, gx in (("A", -0.5), ("B", 0.5)):
                sx_a, sy_a = tx(gx), ty(0.0)
                r_a = 5.5 * SS
                od.ellipse(
                    [sx_a - r_a, sy_a - r_a, sx_a + r_a, sy_a + r_a],
                    fill=(11, 14, 20, 240),
                    outline=(255, 77, 255, ab_al),
                    width=2 * SS,
                )
                od.text(
                    (sx_a, sy_a + 12 * SS),
                    pid,
                    fill=(255, 77, 255, ab_al),
                    font=f_lbl,
                    anchor="mt",
                )

        # Expanding golden ladder (sequentially blooms P0->P14 during glide)
        for m in range(14):
            seg_t = 4.6 + 0.16 * (m - 5) if m in (5, 6, 7, 8) else 7.4 + 0.30 * m
            if t_s < seg_t:
                continue
            prog = _smoothstep((t_s - seg_t) / 0.55)
            sx0, sx1 = tx(exp_x[m]), tx(exp_x[m + 1])
            col = (255, 209, 102, 245) if m % 2 == 0 else (247, 127, 0, 245)
            _draw_arch(od, sx0, sx1, sy0, col, fill_alpha=24, width=int(2.6 * SS), progress=prog)
            od.line([(sx0, sy0), (sx0 + (sx1 - sx0) * prog, sy0)], fill=col, width=int(4.5 * SS))

        # Mirror contracting wing illuminates during pullback (12.4 - 14.5s)
        a_mirror = _smoothstep((t_s - 12.2) / 1.4)
        if a_mirror > 0.01:
            for m in range(14):
                sx0, sx1 = tx(con_x[m]), tx(con_x[m + 1])
                base_c = (255, 209, 102) if m % 2 == 0 else (247, 127, 0)
                col_m = (base_c[0], base_c[1], base_c[2], int(245 * a_mirror))
                _draw_arch(
                    od,
                    sx0,
                    sx1,
                    sy0,
                    col_m,
                    fill_alpha=int(24 * a_mirror),
                    width=int(2.6 * SS),
                    progress=a_mirror,
                )
                od.line([(sx0, sy0), (sx1, sy0)], fill=col_m, width=int(4.5 * SS))

        # Ladder vertices
        if t_s > 4.2:
            for idx, x in enumerate(exp_x):
                sx_pt = tx(x)
                if -20 <= sx_pt <= SW + 20:
                    r_p = 4.2 * SS if idx in (0, 14) or half_x < 10.0 else 3.0 * SS
                    od.ellipse(
                        [sx_pt - r_p, sy0 - r_p, sx_pt + r_p, sy0 + r_p],
                        fill=(248, 249, 250, 255),
                        outline=(11, 14, 20, 255),
                        width=SS,
                    )

        # Quiet context captions
        if t_s < 4.0:
            cap_t = "Orbit 3265 · Minimal Lineage"
            cap_s = "24 of 203 Level-2 points support the entire 15-point ladder"
        elif t_s < 7.2:
            cap_t = "The 4-Ray Pencil from D"
            cap_s = "Four rays through one Level-1 point snap P₅, P₆, P₇, P₈"
        elif t_s < 12.6:
            cap_t = "Telescopic Glide  P₀ → P₁₄"
            cap_s = "14 consecutive golden arches · ×521 from smallest step to largest"
        else:
            cap_t = "Twin Lucas-29 Ladders"
            cap_s = "y = √3 / (2φ)  ·  both wings span exact L₇ = 29"

        od.rectangle([24 * SS, SH - 90 * SS, 670 * SS, SH - 20 * SS], fill=(5, 7, 12, 185))
        od.text((40 * SS, SH - 82 * SS), cap_t, fill=(255, 209, 102, 240), font=f_hud)
        od.text((40 * SS, SH - 48 * SS), cap_s, fill=(203, 213, 225, 230), font=f_sub)

        comp = Image.alpha_composite(canvas, ov).convert("RGB")
        small = comp.resize((W, H), Image.Resampling.LANCZOS)
        if fidx in contact_idx:
            contact_frames.append((t_s, small.copy()))
        proc.stdin.write(small.tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed (rc={rc}): {stderr[-500:]}")

    _save_contact_sheet(contact_frames, contact_path)
    print(f"Sample C done in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
