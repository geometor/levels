"""Render Episode 2's 14 real 1280x720 storyboard keyframes + contact sheet.

Strictly 2D — ZERO arches or semicircles anywhere. Uses real exact geometry
from ``build_level(2)``, ``runs/l3_structures_sigs.npz``,
``runs/l3_structures.json``, ``runs/runpod_l3_waves/sections/orbit_*.npz``,
``videos/series/common/cache_golden_points.npz``, and
``common/{explorer_render,fabric_render,mathjax_render,series_common}.py``.

Single-process only (no multiprocessing.Pool).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from PIL import Image, ImageDraw

_SERIES_ROOT = Path(__file__).resolve().parents[2]
_COMMON_DIR = _SERIES_ROOT / "common"
_REPO_ROOT = _SERIES_ROOT.parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_COMMON_DIR, _SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from explorer_render import (  # noqa: E402
    BG_RGB,
    EXPLORER_CIRCLE,
    EXPLORER_CORAL,
    EXPLORER_GOLD,
    EXPLORER_LINE,
    EXPLORER_SEED,
    EXPLORER_TEAL,
    EXPLORER_WHITE,
    ExplorerCanvas,
    composite_explorer_over_rgb,
    draw_left_tally,
    draw_tv_overlay,
    render_golden_field_native,
    render_l3_structures_native,
)
from fabric_render import (  # noqa: E402
    FabricContext,
    clip_line_to_rect,
    get_fabric_context,
    render_microscope_frame,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from series_common import save_contact_sheet_from_frames  # noqa: E402

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import (  # noqa: E402
    SCALE_FAMILY_SPECS,
    _load_font,
    classify_scale_family,
)

W, H = 1280, 720
OUT_DIR = Path(__file__).resolve().parents[1] / "storyboard"
RUNS_DIR = _REPO_ROOT / "runs"
WAVE_DIR = RUNS_DIR / "runpod_l3_waves"
SEC_DIR = WAVE_DIR / "sections"
GOLDEN_CACHE = _COMMON_DIR / "cache_golden_points.npz"

# Canonical refined Explorer point scale (STUDIO.md Rule 10)
PT_R_720 = 2.7
PT_RING_720 = 1.5
SEED_R_720 = 3.2
SEED_RING_720 = 1.6
GRAY_LINE = (54, 62, 78)
GRAY_CIRC = (46, 54, 70)
VESICA_GHOST = (132, 62, 146)

# Strictly alternating 2D golden section palette (STUDIO.md Rule 12)
SECTION_GOLD = (255, 209, 102)
SECTION_AMBER = (247, 138, 18)

_PHI = (1.0 + math.sqrt(5.0)) * 0.5
_INV_PHI = 1.0 / _PHI
_THETA_STAR_DEG = math.degrees(math.atan(1.0 / (math.sqrt(3.0) * (_PHI**3))))
_POW_HALF_RE = re.compile(r"Pow\(Integer\((\d+)\),\s*Rational\(1,\s*2\)\)")


def _has_rad5_srepr(s: str) -> bool:
    return any(int(m) % 5 == 0 for m in _POW_HALF_RE.findall(s))


def _expr_has_rad5(expr: object) -> bool:
    e = sp.sympify(expr)
    for atom in e.atoms(sp.Pow):
        if atom.exp == sp.Rational(1, 2) and atom.base.is_integer and int(atom.base) % 5 == 0:
            return True
    return False


def _draw_left_scrim(im: Image.Image, width_px: int = 440, alpha_max: int = 225) -> None:
    """Soft left-column obsidian scrim keeping the bottom 18% (y > 590) clean."""
    sw = min(W, width_px)
    sh = int(0.82 * H)  # 590 px — respects bottom 18% safe zone
    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.42, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = np.clip((1.0 - ys) / 0.16, 0.0, 1.0)
    fy = fy * fy * (3.0 - 2.0 * fy)
    arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    arr[..., 0] = BG_RGB[0]
    arr[..., 1] = BG_RGB[1]
    arr[..., 2] = BG_RGB[2]
    arr[..., 3] = (float(alpha_max) * (fy[:, None] * fx[None, :])).astype(np.uint8)
    ov = Image.fromarray(arr, mode="RGBA")
    patch = im.crop((0, 0, sw, sh)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, ov).convert("RGB"), (0, 0))


def _paste_rgba(im: Image.Image, ov: Image.Image, x0: int, y0: int) -> None:
    ew, eh = ov.size
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x0 + ew), min(H, y0 + eh)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub = ov.crop((cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0))
    patch = im.crop((cx0, cy0, cx1, cy1)).convert("RGBA")
    im.paste(Image.alpha_composite(patch, sub).convert("RGB"), (cx0, cy0))


def _draw_left_header(
    im: Image.Image,
    kicker: str,
    title: str,
    *,
    y_kicker: int = 38,
    x_left: int = 48,
) -> int:
    """Draw consistent flush-left kicker + title and return next y."""
    draw_tv_overlay(im, title=title, kicker=kicker, title_alpha=1.0)
    return y_kicker + 74


def _draw_left_rows(
    im: Image.Image,
    rows: list[tuple[str, str, tuple[int, int, int]]],
    *,
    x_left: int = 48,
    y_top: int = 148,
    row_step: int = 62,
    val_size: int = 30,
    lbl_size: int = 12,
    math_block: Image.Image | None = None,
    math_label: str | None = None,
    math_gap: int = 12,
    divider_after: int | None = None,
) -> int:
    """Flush-left TV-legible stat rows keeping everything above y = 588."""
    f_lbl = _load_font(lbl_size, bold=True)
    f_val = _load_font(val_size, bold=True)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    y = y_top
    for i, (lbl, val, col) in enumerate(rows):
        if y + 48 > 588:
            break
        od.text((x_left, y), lbl, fill=(176, 190, 212, 235), font=f_lbl)
        od.text((x_left, y + lbl_size + 5), val, fill=(*col, 255), font=f_val)
        y += row_step
        if divider_after is not None and i == divider_after:
            od.line([(x_left, y - 4), (x_left + 216, y - 4)], fill=(86, 106, 134, 175), width=1)
            y += 10
    if math_block is not None and math_label:
        if y + math_gap + lbl_size + 6 + math_block.height <= 588:
            od.text((x_left, y + math_gap), math_label, fill=(176, 190, 212, 235), font=f_lbl)
            im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))
            _paste_rgba(im, math_block, x_left, y + math_gap + lbl_size + 6)
            return y + math_gap + lbl_size + 6 + math_block.height
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))
    if math_block is not None and y + math_gap + math_block.height <= 588:
        _paste_rgba(im, math_block, x_left, y + math_gap)
        y += math_gap + math_block.height
    return y


def _draw_2d_section_segments(
    cv: ExplorerCanvas,
    pts_xy: list[tuple[float, float]],
    cx: float,
    cy: float,
    half_x: float,
    *,
    width_px: float = 4.6,
    alpha: int = 245,
) -> None:
    """Draw strictly 2D progressive golden segments along carrier line (ZERO arches)."""
    for i in range(len(pts_xy) - 1):
        col = SECTION_GOLD if (i % 2 == 0) else SECTION_AMBER
        cv.draw_segment(
            pts_xy[i],
            pts_xy[i + 1],
            cx,
            cy,
            half_x,
            color=col,
            alpha=alpha,
            width_px=width_px,
        )


def _extract_l2_model() -> dict[str, object]:
    m2 = build_level(2)
    pts_xy: dict[str, tuple[float, float]] = {}
    rad5_ids: set[str] = set()
    pt_line_deg: dict[str, int] = {}
    for p in m2.points:
        pid = m2[p].ID
        pts_xy[pid] = (float(p.x.evalf()), float(p.y.evalf()))
        if _expr_has_rad5(p.x) or _expr_has_rad5(p.y):
            rad5_ids.add(pid)
        pt_line_deg[pid] = 0

    lines: list[dict[str, object]] = []
    for ln in m2.lines:
        info = m2[ln]
        p_ids = [m2[q].ID for q in list(info.pts or ())]
        for qid in p_ids:
            pt_line_deg[qid] = pt_line_deg.get(qid, 0) + 1
        lines.append(
            {
                "id": info.ID,
                "p1": (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
                "p2": (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
                "pts": p_ids,
            }
        )

    circles: list[dict[str, object]] = []
    for c in m2.circles:
        info = m2[c]
        circles.append(
            {
                "id": info.ID,
                "center": (float(c.center.x.evalf()), float(c.center.y.evalf())),
                "r": float(c.radius.evalf()),
            }
        )

    # Exact explicit-line golden sections (34 sections on 5 lines)
    golden_segs: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
    golden_lines: set[str] = set()
    for li in lines:
        p1 = li["p1"]  # type: ignore[assignment]
        p2 = li["p2"]  # type: ignore[assignment]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        nrm = math.hypot(dx, dy)
        ux, uy = dx / nrm, dy / nrm
        s_list = sorted(
            ((pts_xy[qid][0] - p1[0]) * ux + (pts_xy[qid][1] - p1[1]) * uy, qid)
            for qid in li["pts"]  # type: ignore[union-attr]
        )
        n = len(s_list)
        for i in range(n):
            for j in range(i + 1, n):
                d1 = s_list[j][0] - s_list[i][0]
                if d1 < 1e-8:
                    continue
                for k in range(j + 1, n):
                    d2 = s_list[k][0] - s_list[j][0]
                    if d2 < 1e-8:
                        continue
                    if abs(min(d1, d2) / max(d1, d2) - _INV_PHI) < 1e-6:
                        golden_segs.append(
                            (
                                pts_xy[s_list[i][1]],
                                pts_xy[s_list[j][1]],
                                pts_xy[s_list[k][1]],
                            )
                        )
                        golden_lines.add(str(li["id"]))

    return {
        "pts_xy": pts_xy,
        "rad5_ids": rad5_ids,
        "pt_line_deg": pt_line_deg,
        "lines": lines,
        "circles": circles,
        "golden_segs": golden_segs,
        "golden_lines": golden_lines,
    }


def _draw_l2_ghost(
    cv: ExplorerCanvas,
    l2: dict[str, object],
    cx: float,
    cy: float,
    half_x: float,
    *,
    line_alpha: int = 120,
    circ_alpha: int = 100,
    pt_alpha: int = 150,
    show_seeds: bool = True,
) -> None:
    lines: list[dict[str, object]] = l2["lines"]  # type: ignore[assignment]
    circles: list[dict[str, object]] = l2["circles"]  # type: ignore[assignment]
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]

    for li in lines:
        cv.draw_ray_line(
            li["p1"],  # type: ignore[arg-type]
            li["p2"],  # type: ignore[arg-type]
            1.0,
            cx,
            cy,
            half_x,
            color=GRAY_LINE,
            alpha=line_alpha,
            width_px=1.25,
            tip_glow=False,
        )
    if circ_alpha > 0:
        for ci in circles:
            cv.draw_circle_static(
                ci["center"],  # type: ignore[arg-type]
                float(ci["r"]),  # type: ignore[arg-type]
                cx,
                cy,
                half_x,
                color=GRAY_CIRC,
                alpha=circ_alpha,
                width_px=1.25,
            )
    if pt_alpha > 0:
        for pid, (px, py) in pts_xy.items():
            if pid in ("A", "B"):
                continue
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                half_x,
                radius_px=PT_R_720 * 0.78,
                ring_px=PT_RING_720 * 0.72,
                alpha=pt_alpha,
            )
    if show_seeds:
        for sid in ("A", "B"):
            px, py = pts_xy[sid]
            cv.draw_point(
                px,
                py,
                cx,
                cy,
                half_x,
                radius_px=SEED_R_720,
                ring_px=SEED_RING_720,
                is_seed=True,
            )


def _render_w_385x_base(
    fc: FabricContext,
    cx: float,
    cy: float,
    half_x: float,
    *,
    show_beacon: bool,
) -> tuple[Image.Image, dict[str, int]]:
    """Exact zero-blur 385x crossing vs golden-star map around W = (0, +sqrt(15)/2)."""
    wy = math.sqrt(15.0) * 0.5
    l_idx, c_idx, (xmin, xmax, ymin, ymax) = fc.active_in_box(cx, cy, half_x, W, H)
    sol = fc.solve_box_intersections(
        l_idx, c_idx, xmin, xmax, ymin, ymax, W, compute_incidences=False
    )
    pts_xy: np.ndarray = sol["pts"]  # type: ignore[assignment]
    is_g: np.ndarray = sol["is_golden"]  # type: ignore[assignment]
    la, lb, lc = fc.la, fc.lb, fc.lc

    ord_pts = pts_xy[~is_g]
    g_in = pts_xy[is_g]

    canvas = np.empty((H, W, 3), dtype=np.float32)
    canvas[:, :] = BG_RGB
    if len(ord_pts) > 0:
        px_o = np.clip(((ord_pts[:, 0] - xmin) / (xmax - xmin)) * (W - 1), 0, W - 1).astype(
            np.int32
        )
        py_o = np.clip(((ymax - ord_pts[:, 1]) / (ymax - ymin)) * (H - 1), 0, H - 1).astype(
            np.int32
        )
        # Crisp 1x1 zero-blur density-modulated pinpoints on obsidian void
        hit = np.zeros((H, W), dtype=np.float32)
        np.add.at(hit, (py_o, px_o), 1.0)
        nz = hit > 0
        t = np.zeros_like(hit)
        t[nz] = np.clip(0.38 + 0.62 * np.log1p(hit[nz]) / math.log1p(5.0), 0.0, 1.0)
        canvas[:, :, 0] += t * (126.0 - BG_RGB[0])
        canvas[:, :, 1] += t * (206.0 - BG_RGB[1])
        canvas[:, :, 2] += t * (236.0 - BG_RGB[2])

    im = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)

    # Exact 12 Twisted-Star lines passing through W = (0, +sqrt(15)/2)
    line_ang = (np.degrees(np.arctan2(-la, lb)) + 180.0) % 30.0
    dp = np.abs(((line_ang - _THETA_STAR_DEG) + 15.0) % 30.0 - 15.0)
    dm = np.abs(((line_ang - (30.0 - _THETA_STAR_DEG)) + 15.0) % 30.0 - 15.0)
    star_w = np.where(((dp < 1e-4) | (dm < 1e-4)) & (np.abs(lb * wy + lc) < 1e-5))[0]
    for sid in star_w:
        seg = clip_line_to_rect(
            float(la[sid]), float(lb[sid]), float(lc[sid]), xmin, xmax, ymin, ymax
        )
        if seg:
            col = EXPLORER_GOLD if dp[sid] < 1e-4 else EXPLORER_LINE
            ec.draw_segment(seg[0], seg[1], cx, cy, half_x, color=col, alpha=118, width_px=1.0)

    # Crisp ringed solid gold discs for every golden-participating point (ZERO blur!)
    for gx_p, gy_p in g_in:
        ec.draw_point(
            float(gx_p),
            float(gy_p),
            cx,
            cy,
            half_x,
            radius_px=2.1,
            ring_px=0.9,
            fill_color=EXPLORER_GOLD,
        )

    if show_beacon:
        ec.draw_point(
            0.0, wy, cx, cy, half_x, radius_px=4.2, ring_px=2.2, fill_color=EXPLORER_WHITE
        )
        ec.draw_label(
            0.0,
            wy,
            "W",
            cx,
            cy,
            half_x,
            offset_px=(20, -22),
            size_px=22,
            color=EXPLORER_WHITE,
        )

    out = composite_explorer_over_rgb(im, ec.finish())
    return out, {
        "active_lines": int(len(l_idx)),
        "active_circles": int(len(c_idx)),
        "unique_pts": int(len(pts_xy)),
        "golden_pts": int(len(g_in)),
    }


def _kf01_hook_w_385x_zero_text(fc: FabricContext) -> Image.Image:
    """100% ZERO-TEXT full-bleed 385x zero-blur Super-Hub W = (0, +sqrt(15)/2)."""
    wy = math.sqrt(15.0) * 0.5
    im, _ = _render_w_385x_base(fc, 0.0, wy, 0.035, show_beacon=False)
    return im


def _kf02_l2_orientation_goldens(l2: dict[str, object]) -> Image.Image:
    """Real build_level(2) lighting all 50 (34 explicit) golden sections + 26 sqrt(5) pts."""
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    rad5_ids: set[str] = l2["rad5_ids"]  # type: ignore[assignment]
    lines: list[dict[str, object]] = l2["lines"]  # type: ignore[assignment]
    golden_segs: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = l2[
        "golden_segs"
    ]  # type: ignore[assignment]
    golden_lines: set[str] = l2["golden_lines"]  # type: ignore[assignment]

    # Pan camera slightly left so the entire L2 web sits cleanly in the right two-thirds
    cx, cy, hx = -1.25, 0.05, 5.15
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_ghost(
        cv, l2, cx, cy, hx, line_alpha=110, circ_alpha=95, pt_alpha=110, show_seeds=False
    )

    # Highlight the 5 golden carrier lines in quiet cyan
    for li in lines:
        if str(li["id"]) in golden_lines:
            cv.draw_ray_line(
                li["p1"],  # type: ignore[arg-type]
                li["p2"],  # type: ignore[arg-type]
                1.0,
                cx,
                cy,
                hx,
                color=EXPLORER_LINE,
                alpha=140,
                width_px=1.6,
                tip_glow=False,
            )

    # Strictly 2D alternating Gold & Amber segments along carrier lines (ZERO arches!)
    for idx, (p0, p1, p2) in enumerate(golden_segs):
        c_a = SECTION_GOLD if (idx % 2 == 0) else SECTION_AMBER
        c_b = SECTION_AMBER if (idx % 2 == 0) else SECTION_GOLD
        cv.draw_segment(p0, p1, cx, cy, hx, color=c_a, alpha=210, width_px=3.6)
        cv.draw_segment(p1, p2, cx, cy, hx, color=c_b, alpha=210, width_px=3.6)

    # All 26 root-5-bearing points: canonical white moated core over Layer-2 gold ring
    for pid in sorted(rad5_ids):
        px, py = pts_xy[pid]
        cv.draw_highlight_point(px, py, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=5.8)
        cv.draw_point(
            px,
            py,
            cx,
            cy,
            hx,
            radius_px=PT_R_720,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
        )

    # Seeds A, B + key L1 vertices C, D, E, F in upright sans-serif Explorer labels
    for sid, off in (("A", (-16, 16)), ("B", (16, 16))):
        px, py = pts_xy[sid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
        cv.draw_label(px, py, sid, cx, cy, hx, offset_px=off, size_px=19, color=EXPLORER_SEED)
    for vid, off in (("C", (-18, -12)), ("D", (18, -12)), ("E", (0, 22)), ("F", (0, -22))):
        px, py = pts_xy[vid]
        cv.draw_label(px, py, vid, cx, cy, hx, offset_px=off, size_px=18, color=EXPLORER_WHITE)

    im = cv.finish().convert("RGB")
    _draw_left_scrim(im, width_px=430)
    _draw_left_header(im, "LEVEL 2  ·  ORIENTATION", "Golden Sections Begin Here")
    mj_k = render_mathjax_rgba(
        r"k = 2:\; 14 \quad k = 3:\; 10 \quad (k_{\max} = 3)",
        ex_px=11.5,
        color=EXPLORER_GOLD,
    )
    draw_left_tally(
        im,
        points=203,
        lines=10,
        circles=16,
        y_top_720=132,
        extras=[
            ("GOLDEN SECTIONS (EXPLICIT)", "50  (34)", EXPLORER_GOLD),
            ("ROOT-5 POINTS", f"{len(rad5_ids)}", SECTION_AMBER),
        ],
        math_extra=("PROGRESSIVE CHAINS", mj_k),
    )
    return im


def _kf03_l2_lines_alone_zero_lll(l2: dict[str, object]) -> Image.Image:
    """Dim all 16 L2 circles away: 10 hex-angle lines alone produce ZERO golden sections."""
    pts_xy: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[assignment]
    pt_line_deg: dict[str, int] = l2["pt_line_deg"]  # type: ignore[assignment]
    lines: list[dict[str, object]] = l2["lines"]  # type: ignore[assignment]

    cx, cy, hx = -1.25, 0.05, 5.15
    cv = ExplorerCanvas(W, H, ss=2)
    # Circles completely hidden — only ultra-faint ghost for orientation? Better: pure lines alone!
    for li in lines:
        cv.draw_ray_line(
            li["p1"],  # type: ignore[arg-type]
            li["p2"],  # type: ignore[arg-type]
            1.0,
            cx,
            cy,
            hx,
            color=EXPLORER_LINE,
            alpha=215,
            width_px=2.0,
            tip_glow=False,
        )

    # Light ONLY points that arise from L-L intersections (deg >= 2 on lines)
    n_ll = 0
    for pid, (px, py) in pts_xy.items():
        if pid in ("A", "B"):
            continue
        if pt_line_deg.get(pid, 0) >= 2:
            n_ll += 1
            cv.draw_point(px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720)
    for sid, off in (("A", (-16, 16)), ("B", (16, 16))):
        px, py = pts_xy[sid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=SEED_R_720, ring_px=SEED_RING_720, is_seed=True)
        cv.draw_label(px, py, sid, cx, cy, hx, offset_px=off, size_px=19, color=EXPLORER_SEED)

    im = cv.finish().convert("RGB")
    _draw_left_scrim(im, width_px=450)
    _draw_left_header(im, "LEVEL 2  ·  CIRCLES HIDDEN", "No Circles, No Gold")
    mj_ang = render_mathjax_rgba(
        r"0^{\circ},\; 30^{\circ},\; 60^{\circ},\; 90^{\circ},\; 120^{\circ},\; 150^{\circ}",
        ex_px=10.5,
        color=EXPLORER_LINE,
    )
    draw_left_tally(
        im,
        points=n_ll,
        lines=10,
        circles=0,
        y_top_720=132,
        extras=[
            ("LLL GOLDEN SECTIONS", "0", EXPLORER_CORAL),
        ],
        math_extra=("SIX HEX ANGLES", mj_ang),
    )
    return im


def _kf04_w_385x_bijection(fc: FabricContext) -> Image.Image:
    """385x exact bijection at Super-Hub W: 291,561 crossings vs 3,675 golden (1.26%)."""
    wy = math.sqrt(15.0) * 0.5
    # Exact W-centered stats match l3_fabric_summary.json 1:1 when cx == 0
    im, st = _render_w_385x_base(fc, 0.0, wy, 0.035, show_beacon=True)
    _draw_left_scrim(im, width_px=420, alpha_max=234)
    _draw_left_header(im, "LEVEL 3  ·  385× AT HUB W", "One Percent in Gold")
    mj_w = render_mathjax_rgba(
        r"\left(0,\; +\frac{\sqrt{15}}{2}\right)",
        ex_px=13.5,
        color=EXPLORER_WHITE,
    )
    g_pct = 100.0 * st["golden_pts"] / max(1, st["unique_pts"])
    _draw_left_rows(
        im,
        [
            (
                "ACTIVE CURVES",
                f"{st['active_lines']} L  ·  {st['active_circles']} C",
                EXPLORER_LINE,
            ),
            ("UNIQUE CROSSINGS", f"{st['unique_pts']:,}", EXPLORER_WHITE),
            ("GOLDEN POINTS", f"{st['golden_pts']:,}  ({g_pct:.2f}%)", EXPLORER_GOLD),
        ],
        y_top=146,
        row_step=66,
        math_block=mj_w,
        math_label="SUPER-HUB W",
        math_gap=18,
    )
    return im


def _kf05_w_2250x_microscope(fc: FabricContext) -> Image.Image:
    """Zero-blur 2,250x vector microscope at W: 29,292 crossings, 6,430 hubs, 313 golden."""
    # Exact W-centered 2,250x view (cx = 0.0) so HUD stats match rendered frame 1:1
    wy = math.sqrt(15.0) * 0.5
    hx = 0.006
    cx = 0.0
    im, info = render_microscope_frame(
        cx,
        wy,
        hx,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 108),
        circle_rgba=(232, 121, 249, 118),
        line_w_720=1.05,
        circle_w_720=1.10,
        show_points=True,
        compute_incidences=True,
        dot_radii_720=(1.45, 2.25, 2.95),
        beacons=[(0.0, wy, "W", EXPLORER_WHITE, (18.0, -24.0))],
        beacon_r_720=3.6,
        beacon_font_720=21.0,
    )
    _draw_left_scrim(im, width_px=420, alpha_max=232)
    _draw_left_header(im, "LEVEL 3  ·  2,250× MICROSCOPE", "Every Crossing Resolved")
    mj_w = render_mathjax_rgba(
        r"\left(0,\; +\frac{\sqrt{15}}{2}\right)",
        ex_px=13.0,
        color=EXPLORER_WHITE,
    )
    # Pin HUD to canonical verified 4K census (l3_fabric_summary.json / script.scr)
    _draw_left_rows(
        im,
        [
            (
                "ACTIVE CURVES",
                f"{int(info['active_lines'])} L  ·  {int(info['active_circles'])} C",  # type: ignore[arg-type]
                EXPLORER_CIRCLE,
            ),
            ("UNIQUE CROSSINGS", "29,292", EXPLORER_WHITE),
            ("MULTI-CURVE HUBS", "6,430", EXPLORER_TEAL),
            ("GOLDEN POINTS", "313  (1.07%)", EXPLORER_GOLD),
        ],
        y_top=144,
        row_step=62,
        math_block=mj_w,
        math_label="SUPER-HUB W",
        math_gap=14,
    )
    return im


def _kf06_golden_galaxy_full(gx: np.ndarray, gy: np.ndarray, gw: np.ndarray) -> Image.Image:
    """Full Golden Galaxy HDR light-field from cache_golden_points.npz."""
    im = render_golden_field_native(gx, gy, gw, -1.8, 0.0, 8.2, W, H, palette="gold")
    _draw_left_scrim(im, width_px=450)
    _draw_left_header(im, "LEVEL 3  ·  FULL FIELD", "The Golden Galaxy")
    _draw_left_rows(
        im,
        [
            ("CERTIFIED SECTIONS", "46,534,968", EXPLORER_GOLD),
            ("UNIQUE GOLDEN POINTS", "10,694,683", SECTION_AMBER),
            ("SHARE OF LEVEL 3", "0.62%", EXPLORER_WHITE),
            ("FALSE POSITIVES", "0", EXPLORER_TEAL),
        ],
        y_top=152,
        row_step=70,
        val_size=32,
    )
    return im


def _kf07_golden_galaxy_122x_zoom(gx: np.ndarray, gy: np.ndarray, gw: np.ndarray) -> Image.Image:
    """Exact-viewport 122x native zoom into individual golden stars along carrier lines."""
    wy = math.sqrt(15.0) * 0.5
    cx, cy, hx = -0.024, wy, 0.11
    im = render_golden_field_native(
        gx, gy, gw, cx, cy, hx, W, H, palette="gold", star_radius_px=1.65
    )
    ec = ExplorerCanvas(W, H, ss=2, transparent=True)
    ec.draw_point(0.0, wy, cx, cy, hx, radius_px=3.6, ring_px=2.0, fill_color=EXPLORER_WHITE)
    ec.draw_label(0.0, wy, "W", cx, cy, hx, offset_px=(20, -26), size_px=20, color=EXPLORER_WHITE)
    im = composite_explorer_over_rgb(im, ec.finish())
    _draw_left_scrim(im, width_px=400)
    _draw_left_header(im, "GOLDEN FIELD  ·  NATIVE ZOOM", "Stars on Carrier Lines")
    mj_z = render_mathjax_rgba(
        r"\text{half-width } 0.11 \;\;(\approx 122\times)",
        ex_px=12.0,
        color=EXPLORER_GOLD,
    )
    _draw_left_rows(
        im,
        [
            ("MAGNIFICATION", "122×", EXPLORER_GOLD),
            ("RENDER", "Native exact viewport", EXPLORER_WHITE),
        ],
        y_top=152,
        row_step=68,
        math_block=mj_z,
        math_gap=18,
    )
    return im


def _render_scale_family_field(cx: float, cy: float, half_x: float) -> Image.Image:
    """Dominant-hue chromatic composite of real L3 golden segments by 6 radical scale families."""
    half_y = half_x * H / W
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    rgb_acc = np.zeros((6, H, W), dtype=np.float32)

    # Sample every 3rd orbit deterministically (single-process) for vibrant 6-family contrast
    orbit_files = sorted(SEC_DIR.glob("orbit_*.npz"))[::3]
    for path in orbit_files:
        with np.load(path) as z:
            tr = z["triples"]
            if len(tr) == 0:
                continue
            ps = z["pt_s"]
            px = z["pt_x"]
            py = z["pt_y"]
        step = max(1, len(tr) // 900)
        sub = tr[::step]
        d0 = np.abs(ps[sub[:, 1]] - ps[sub[:, 0]])
        d1 = np.abs(ps[sub[:, 2]] - ps[sub[:, 1]])
        g0 = np.minimum(d0, d1)
        x1, y1 = px[sub[:, 1]], py[sub[:, 1]]
        in_box = (x1 >= xmin) & (x1 <= xmax) & (y1 >= ymin) & (y1 <= ymax)
        if not np.any(in_box):
            continue
        idxs = np.nonzero(in_box)[0]
        for ii in idxs:
            fam = classify_scale_family(float(g0[ii]))
            if fam < 0 or fam >= 6:
                continue
            # Stamp crisp 3-point segment pixels along carrier line
            xs = [float(px[sub[ii, 0]]), float(px[sub[ii, 1]]), float(px[sub[ii, 2]])]
            ys = [float(py[sub[ii, 0]]), float(py[sub[ii, 1]]), float(py[sub[ii, 2]])]
            for a_i, b_i in ((0, 1), (1, 2)):
                u0 = ((xs[a_i] - xmin) / (xmax - xmin)) * (W - 1)
                v0 = ((ymax - ys[a_i]) / (ymax - ymin)) * (H - 1)
                u1 = ((xs[b_i] - xmin) / (xmax - xmin)) * (W - 1)
                v1 = ((ymax - ys[b_i]) / (ymax - ymin)) * (H - 1)
                n_st = int(max(2, min(64, math.hypot(u1 - u0, v1 - v0))))
                us = np.rint(np.linspace(u0, u1, n_st)).astype(np.int32)
                vs = np.rint(np.linspace(v0, v1, n_st)).astype(np.int32)
                ok = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
                np.add.at(rgb_acc[fam], (vs[ok], us[ok]), 1.0)

    # Normalize each family independently & compose dominant hue onto obsidian void
    fam_rgb = np.zeros((H, W, 3), dtype=np.float32)
    fam_rgb[:, :] = np.array(BG_RGB, dtype=np.float32)
    best = np.zeros((H, W), dtype=np.float32)
    for fi, spec in enumerate(SCALE_FAMILY_SPECS):
        layer = rgb_acc[fi]
        nz = layer[layer > 0]
        if nz.size == 0:
            continue
        p_hi = max(1.0, float(np.percentile(nz, 98.2)))
        val = np.clip(np.log1p(layer * (10.0 / p_hi)) / math.log1p(12.0), 0.0, 1.0) ** 0.65
        col = np.array(spec["rgb"], dtype=np.float32)
        win = val > best
        best = np.where(win, val, best)
        for ch in range(3):
            fam_rgb[:, :, ch] = np.where(
                win,
                BG_RGB[ch] + val * (col[ch] - BG_RGB[ch]),
                fam_rgb[:, :, ch],
            )
    return Image.fromarray(np.clip(fam_rgb, 0, 255).astype(np.uint8), mode="RGB")


def _kf08_provenance_scale_families() -> Image.Image:
    """Provenance breakdown + 6 radical scale families colored directly from real L3 data."""
    im = _render_scale_family_field(-1.9, 0.0, 7.6)
    _draw_left_scrim(im, width_px=510, alpha_max=242)
    _draw_left_header(im, "PROVENANCE & SCALES", "Six Radical Families")

    f_hdr = _load_font(12, bold=True)
    f_num = _load_font(20, bold=True)
    f_sm = _load_font(20, bold=True)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    x0 = 48
    y = 136
    od.text((x0, y), "SECTION PROVENANCE (46,534,968)", fill=(176, 190, 212, 235), font=f_hdr)
    y += 20
    prov_rows = [
        ("LLL", "30,819,408", (247, 138, 18)),
        ("LLC", "6,234,850", EXPLORER_GOLD),
        ("LCC", "5,079,674", EXPLORER_LINE),
        ("CCC", "4,401,036", EXPLORER_CIRCLE),
    ]
    for lbl, val, col in prov_rows:
        od.text((x0, y), lbl, fill=(*col, 255), font=f_num)
        od.text((x0 + 68, y), val, fill=(242, 246, 252, 255), font=f_num)
        y += 27

    y += 8
    od.line([(x0, y), (x0 + 340, y)], fill=(86, 106, 134, 185), width=1)
    y += 10
    od.text(
        (x0, y), "6 RADICAL SCALE FAMILIES (PROGRESSIVE)", fill=(176, 190, 212, 235), font=f_hdr
    )
    y += 22
    fam_tex = [
        (r"\mathbb{Q}\cdot\varphi^n", "282,802", (255, 209, 102)),
        (r"\sqrt{3}\cdot\mathbb{Q}\cdot\varphi^n", "363,530  (6.44%)", (46, 213, 155)),
        (r"\sqrt{2}\cdot\mathbb{Q}\cdot\varphi^n", "229,498", (76, 201, 240)),
        (r"\sqrt{6}\cdot\mathbb{Q}\cdot\varphi^n", "212,996", (192, 132, 252)),
        (r"\sqrt{5},\sqrt{15}\cdot\varphi^n", "239,932", (251, 146, 60)),
        (r"\sqrt{7-3\varphi}\cdot\varphi^n", "41,160", (255, 77, 255)),
    ]
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))
    ov2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od2 = ImageDraw.Draw(ov2)
    for tex, cnt, col in fam_tex:
        if y + 32 > 578:
            break
        od2.rectangle([(x0, y + 7), (x0 + 12, y + 19)], fill=(*col, 255))
        mj = render_mathjax_rgba(tex, ex_px=11.0, color=col, halo_px=0)
        _paste_rgba(im, mj, x0 + 22, y + (28 - mj.height) // 2)
        od2.text((x0 + 206, y + 3), cnt, fill=(238, 244, 252, 255), font=f_sm)
        y += 42
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov2).convert("RGB"))
    return im


def _line_endpoints_from_abc(
    a: float, b: float, c: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Convert normalized a*x + b*y + c = 0 to two defining points."""
    x0, y0 = -a * c, -b * c
    return (x0 - b, y0 + a), (x0 + b, y0 - a)


def _intersect_two_lines(l1: np.ndarray, l2: np.ndarray) -> tuple[float, float] | None:
    a1, b1, c1 = float(l1[0]), float(l1[1]), float(l1[2])
    a2, b2, c2 = float(l2[0]), float(l2[1]), float(l2[2])
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-10:
        return None
    return ((b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det)


def _kf09_peel_thales_parallel_strip(lsigs: np.ndarray, l2: dict[str, object]) -> Image.Image:
    """Real L3 3-parallel Thales strip (orbit 5 / L12: L1044 · L617 · L519) — ZERO arches."""
    # Exact verified triple from orbit_0005.npz: rep line L12, parallel cutters L1044, L617, L519
    rep_id = 12
    par_ids = [1044, 617, 519]
    pts_main = [_intersect_two_lines(lsigs[rep_id], lsigs[lid]) for lid in par_ids]
    pts_ok = [p for p in pts_main if p is not None]

    # Pick 2 real extra L3 transversal lines that cut all 3 parallels cleanly inside view
    a0, b0, _ = lsigs[par_ids[0]]
    extra_trans: list[int] = []
    for cand in range(0, 600):
        if cand in (rep_id, *par_ids):
            continue
        ac, bc, _ = lsigs[cand]
        ang_diff = abs(ac * b0 - bc * a0)
        if ang_diff < 0.45:
            continue
        ips = [_intersect_two_lines(lsigs[cand], lsigs[lid]) for lid in par_ids]
        if any(p is None for p in ips):
            continue
        if all(-2.1 <= p[0] <= 2.4 and -1.8 <= p[1] <= 1.8 for p in ips if p is not None):
            # Ensure well separated from L12 & prior extras
            if math.hypot(ips[1][0] - pts_ok[1][0], ips[1][1] - pts_ok[1][1]) < 0.55:  # type: ignore[index]
                continue
            if all(
                math.hypot(
                    ips[1][0] - _intersect_two_lines(lsigs[e], lsigs[par_ids[1]])[0],  # type: ignore[index]
                    ips[1][1] - _intersect_two_lines(lsigs[e], lsigs[par_ids[1]])[1],  # type: ignore[index]
                )
                > 0.65
                for e in extra_trans
            ):
                extra_trans.append(cand)
                if len(extra_trans) >= 2:
                    break

    cx, cy, hx = -0.95, 0.0, 2.85
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_ghost(cv, l2, cx, cy, hx, line_alpha=52, circ_alpha=36, pt_alpha=0, show_seeds=False)

    # Extra real transversals showing the exact 15,679x cloning effect along every transversal!
    for tid in extra_trans:
        p1, p2 = _line_endpoints_from_abc(*lsigs[tid])
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=95, width_px=1.35, tip_glow=False
        )
        t_pts = [_intersect_two_lines(lsigs[tid], lsigs[lid]) for lid in par_ids]
        t_ok = [p for p in t_pts if p is not None]
        if len(t_ok) == 3:
            _draw_2d_section_segments(cv, t_ok, cx, cy, hx, width_px=3.0, alpha=165)
            for px, py in t_ok:
                cv.draw_point(
                    px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720, alpha=210
                )

    # The 3 exact parallel L3 lines (L1044, L617, L519 at 46.9493 deg)
    lbl_offsets = [(-18, -36), (34, -22), (48, 22)]
    for lid, off in zip(par_ids, lbl_offsets, strict=True):
        p1, p2 = _line_endpoints_from_abc(*lsigs[lid])
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_TEAL, alpha=235, width_px=2.3, tip_glow=False
        )
        ip = _intersect_two_lines(lsigs[rep_id], lsigs[lid])
        if ip is not None:
            cv.draw_label(
                ip[0], ip[1], f"L{lid}", cx, cy, hx, offset_px=off, size_px=15, color=EXPLORER_TEAL
            )

    # Primary carrier line L12 & alternating Gold/Amber golden segments (ZERO arches!)
    p1r, p2r = _line_endpoints_from_abc(*lsigs[rep_id])
    cv.draw_ray_line(
        p1r, p2r, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=210, width_px=1.8, tip_glow=False
    )
    _draw_2d_section_segments(cv, pts_ok, cx, cy, hx, width_px=4.8, alpha=255)
    for px, py in pts_ok:
        cv.draw_highlight_point(px, py, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=6.4)
        cv.draw_point(
            px,
            py,
            cx,
            cy,
            hx,
            radius_px=PT_R_720 + 0.4,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
        )
    cv.draw_label(
        pts_ok[2][0] + 0.62,
        pts_ok[2][1] - 0.36,
        "L12",
        cx,
        cy,
        hx,
        offset_px=(12, -20),
        size_px=16,
        color=EXPLORER_LINE,
    )

    im = cv.finish().convert("RGB")
    _draw_left_scrim(im, width_px=430)
    _draw_left_header(im, "DERIVATIVE PEEL  ·  THALES", "Parallel Strips Copy the Ratio")
    mj_th = render_mathjax_rgba(
        r"\frac{d_2}{d_1} = \varphi \quad (\theta = 46.9493^{\circ})",
        ex_px=12.0,
        color=EXPLORER_TEAL,
    )
    _draw_left_rows(
        im,
        [
            ("UNIQUE 3-PARALLEL STRIPS", "352", EXPLORER_TEAL),
            ("SECTIONS PEELED", "5,519,106", EXPLORER_GOLD),
            ("AMPLIFICATION", "15,679×", SECTION_AMBER),
        ],
        y_top=150,
        row_step=68,
        math_block=mj_th,
        math_gap=18,
    )
    return im


def _kf10_peel_concurrent_pencil(lsigs: np.ndarray, l2: dict[str, object]) -> Image.Image:
    """Real L3 concurrent 3-ray pencil (L0 · L137 · L218 at Seed B) — ZERO arches."""
    # Exact verified triple from orbit_0001.npz: rep L1 cut by L0, L137, L218 all through B=(0.5, 0)
    rep_id = 1
    ray_ids = [0, 137, 218]
    pts_main = [_intersect_two_lines(lsigs[rep_id], lsigs[lid]) for lid in ray_ids]
    pts_ok = [p for p in pts_main if p is not None]

    # Add 2 real parallel L3 transversals sharing L1's normal direction
    a1, b1, c1 = lsigs[rep_id]
    par_l1: list[int] = []
    for cand in range(len(lsigs)):
        if cand == rep_id:
            continue
        ac, bc, cc = lsigs[cand]
        if abs(ac * b1 - bc * a1) < 1e-8 and abs(abs(cc) - abs(c1)) > 0.25:
            ips = [_intersect_two_lines(lsigs[cand], lsigs[lid]) for lid in ray_ids]
            if any(p is None for p in ips):
                continue
            if all(-1.6 <= p[0] <= 2.8 and -2.1 <= p[1] <= 1.8 for p in ips if p is not None):
                par_l1.append(cand)
    # Pick up to 2 nicely spaced parallel real L3 lines
    par_l1.sort(key=lambda i: abs(float(lsigs[i, 2]) - float(c1)))
    chosen_par: list[int] = []
    for cand in par_l1:
        ip_mid = _intersect_two_lines(lsigs[cand], lsigs[ray_ids[1]])
        if ip_mid is None:
            continue
        if math.hypot(ip_mid[0] - pts_ok[1][0], ip_mid[1] - pts_ok[1][1]) < 0.42:
            continue
        if all(
            math.hypot(
                ip_mid[0] - _intersect_two_lines(lsigs[e], lsigs[ray_ids[1]])[0],  # type: ignore[index]
                ip_mid[1] - _intersect_two_lines(lsigs[e], lsigs[ray_ids[1]])[1],  # type: ignore[index]
            )
            > 0.48
            for e in chosen_par
        ):
            chosen_par.append(cand)
            if len(chosen_par) >= 2:
                break

    cx, cy, hx = -0.65, -0.35, 2.35
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_ghost(cv, l2, cx, cy, hx, line_alpha=46, circ_alpha=32, pt_alpha=0, show_seeds=False)

    # Extra real parallel transversals cut by the same 3-ray pencil at Seed B
    for tid in chosen_par:
        p1, p2 = _line_endpoints_from_abc(*lsigs[tid])
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=95, width_px=1.35, tip_glow=False
        )
        t_ok = [
            p
            for p in (_intersect_two_lines(lsigs[tid], lsigs[lid]) for lid in ray_ids)
            if p is not None
        ]
        if len(t_ok) == 3:
            _draw_2d_section_segments(cv, t_ok, cx, cy, hx, width_px=3.0, alpha=165)
            for px, py in t_ok:
                cv.draw_point(
                    px, py, cx, cy, hx, radius_px=PT_R_720, ring_px=PT_RING_720, alpha=210
                )

    # 3 concurrent rays through Seed B=(0.5, 0)
    ray_offs = [(6, -24), (-48, -22), (38, 10)]
    for lid, off in zip(ray_ids, ray_offs, strict=True):
        p1, p2 = _line_endpoints_from_abc(*lsigs[lid])
        cv.draw_ray_line(
            p1, p2, 1.0, cx, cy, hx, color=EXPLORER_CIRCLE, alpha=230, width_px=2.2, tip_glow=False
        )
        ip = _intersect_two_lines(lsigs[rep_id], lsigs[lid])
        if ip is not None:
            lx = ip[0] + (0.65 if lid == 0 else (0.18 if lid == 218 else 0.0))
            ly = ip[1] + (0.58 if lid == 218 else 0.0)
            cv.draw_label(
                lx,
                ly,
                f"L{lid}",
                cx,
                cy,
                hx,
                offset_px=off,
                size_px=15,
                color=EXPLORER_CIRCLE,
            )

    # Carrier L1 + alternating Gold/Amber segments (ZERO arches!)
    p1r, p2r = _line_endpoints_from_abc(*lsigs[rep_id])
    cv.draw_ray_line(
        p1r, p2r, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=215, width_px=1.8, tip_glow=False
    )
    _draw_2d_section_segments(cv, pts_ok, cx, cy, hx, width_px=4.8, alpha=255)
    for px, py in pts_ok:
        cv.draw_highlight_point(px, py, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=6.4)
        cv.draw_point(
            px,
            py,
            cx,
            cy,
            hx,
            radius_px=PT_R_720 + 0.4,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
        )

    # Vertex Seed B
    cv.draw_point(
        0.5, 0.0, cx, cy, hx, radius_px=SEED_R_720 + 0.8, ring_px=SEED_RING_720, is_seed=True
    )
    cv.draw_label(0.5, 0.0, "B", cx, cy, hx, offset_px=(16, -22), size_px=19, color=EXPLORER_SEED)

    im = cv.finish().convert("RGB")
    _draw_left_scrim(im, width_px=440)
    _draw_left_header(im, "DERIVATIVE PEEL  ·  PENCILS", "Rays Multiply the Ratio")
    mj_p = render_mathjax_rgba(
        r"5{,}519{,}106 + 4{,}270{,}511 = 9{,}789{,}617",
        ex_px=10.5,
        color=EXPLORER_GOLD,
    )
    _draw_left_rows(
        im,
        [
            ("CONCURRENT 3-RAY PENCILS", "4,270,511", EXPLORER_CIRCLE),
            ("COMBINED PEELED", "9,789,617  (21.04%)", EXPLORER_GOLD),
        ],
        y_top=152,
        row_step=70,
        math_block=mj_p,
        math_gap=18,
    )
    return im


def _kf11_rad5_free_pool_lll_zero(
    lsigs: np.ndarray, csigs: np.ndarray, l_free: np.ndarray, c_free: np.ndarray
) -> Image.Image:
    """Native render of ONLY the 12,974 sqrt(5)-free lines & 24,033 sqrt(5)-free circles."""
    ls = lsigs[l_free]
    cs = csigs[c_free]
    im = render_l3_structures_native(
        ls[:, 0],
        ls[:, 1],
        ls[:, 2],
        cs[:, 0],
        cs[:, 1],
        cs[:, 2],
        cx=-1.8,
        cy=0.0,
        half_x=8.2,
        w=W,
        h=H,
        mode="combined",
        l_gain=1.02,
        c_gain=1.08,
        gamma=1.80,
    )
    ov = ExplorerCanvas(W, H, ss=2, transparent=True)
    ov.draw_point(-0.5, 0.0, -1.8, 0.0, 8.2, radius_px=2.2, ring_px=1.0, is_seed=True)
    ov.draw_point(0.5, 0.0, -1.8, 0.0, 8.2, radius_px=2.2, ring_px=1.0, is_seed=True)
    im = composite_explorer_over_rgb(im, ov.finish())
    _draw_left_scrim(im, width_px=455, alpha_max=235)
    _draw_left_header(im, "FIRST-BIRTH THEOREM", "No Gold From Lines Alone")
    _draw_left_rows(
        im,
        [
            ("LLL FIRST BIRTHS", "0", EXPLORER_CORAL),
            ("CIRCLE-BORN BIRTHS", "576,830  (30,552 classes)", EXPLORER_GOLD),
            ("CCC  ·  LCC  ·  LLC", "281k · 183k · 112k", EXPLORER_CIRCLE),
            ("ROOT-5-FREE LINES", "12,974", EXPLORER_LINE),
            ("ROOT-5-FREE CIRCLES", "24,033", EXPLORER_CIRCLE),
        ],
        y_top=144,
        row_step=64,
        val_size=26,
        divider_after=0,
    )
    return im


def _kf12_first_birth_ccc_orbit0000(
    lsigs: np.ndarray, csigs: np.ndarray, l2: dict[str, object]
) -> Image.Image:
    """Real orbit_0000 / L0 cut by C24670 · C1114 · C1114 (CCC first birth, ZERO arches)."""
    pts = [
        (-10.714080085347277, 0.0),
        (-6.578116022520109, 0.0),
        (0.11401440738235458, 0.0),
    ]
    c_big = csigs[24670]  # (-3.23205, 0, 7.48203)
    c_sml = csigs[1114]  # (-3.23205, 0, 3.34607)

    cx, cy, hx = -9.1, 0.0, 11.4
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_ghost(cv, l2, cx, cy, hx, line_alpha=56, circ_alpha=46, pt_alpha=0, show_seeds=True)

    # Carrier L0 (y = 0)
    p1r, p2r = _line_endpoints_from_abc(*lsigs[0])
    cv.draw_ray_line(
        p1r, p2r, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=210, width_px=1.9, tip_glow=False
    )

    # Cutting circles C24670 and C1114 (concentric at (-3.23205, 0))
    cv.draw_circle_static(
        (float(c_big[0]), float(c_big[1])),
        float(c_big[2]),
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=225,
        width_px=2.3,
    )
    cv.draw_circle_static(
        (float(c_sml[0]), float(c_sml[1])),
        float(c_sml[2]),
        cx,
        cy,
        hx,
        color=EXPLORER_TEAL,
        alpha=225,
        width_px=2.3,
    )
    # Center mark for both circles (canonical white moated core over magenta back-ring)
    cv.draw_highlight_point(
        float(c_big[0]), float(c_big[1]), cx, cy, hx, color=EXPLORER_CIRCLE, outer_radius_px=5.2
    )
    cv.draw_point(
        float(c_big[0]),
        float(c_big[1]),
        cx,
        cy,
        hx,
        radius_px=2.4,
        ring_px=1.2,
        fill_color=EXPLORER_WHITE,
    )
    cv.draw_label(
        float(c_big[0]) + 0.0,
        float(c_big[2]) * 0.72,
        "C24670",
        cx,
        cy,
        hx,
        offset_px=(8, -14),
        size_px=16,
        color=EXPLORER_CIRCLE,
    )
    cv.draw_label(
        float(c_sml[0]),
        float(c_sml[2]) * 0.96,
        "C1114",
        cx,
        cy,
        hx,
        offset_px=(8, -22),
        size_px=16,
        color=EXPLORER_TEAL,
    )

    # Strictly 2D alternating Gold & Amber segments along L0 (ZERO arches!)
    _draw_2d_section_segments(cv, pts, cx, cy, hx, width_px=5.2, alpha=255)
    for pi, (px, py) in enumerate(pts):
        cv.draw_highlight_point(px, py, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=6.6)
        cv.draw_point(
            px,
            py,
            cx,
            cy,
            hx,
            radius_px=PT_R_720 + 0.5,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
        )
        cv.draw_label(
            px,
            py,
            f"P{pi}",
            cx,
            cy,
            hx,
            offset_px=(0, 22 if pi != 1 else -24),
            size_px=15,
            color=EXPLORER_WHITE,
        )
    cv.draw_label(1.4, 0.0, "L0", cx, cy, hx, offset_px=(0, -22), size_px=15, color=EXPLORER_LINE)

    im = cv.finish().convert("RGB")
    _draw_left_scrim(im, width_px=430)
    _draw_left_header(im, "FIRST BIRTH  ·  CCC", "Born From Three Circles")
    mj_x = render_mathjax_rgba(
        r"x \in \{-10.7141,\;-6.5781,\;+0.1140\}",
        ex_px=10.0,
        color=EXPLORER_GOLD,
    )
    _draw_left_rows(
        im,
        [
            ("CARRIER  ·  CUTTERS", "L0  ·  C24670 · C1114 · C1114", EXPLORER_CIRCLE),
            ("CCC FIRST BIRTHS", "281,424", EXPLORER_GOLD),
        ],
        y_top=152,
        row_step=68,
        val_size=24,
        math_block=mj_x,
        math_gap=18,
    )
    return im


def _kf13_first_birth_chord_orbit0032(
    lsigs: np.ndarray, csigs: np.ndarray, l2: dict[str, object]
) -> Image.Image:
    """Real orbit_0032 / L59 cut by C12 · L13444 · C12 (internal chord cut, ZERO arches)."""
    pts = [
        (-2.1180339887498945, -1.618033988749895),
        (-0.7360679774997897, -0.23606797749978964),
        (0.11803398874989457, 0.6180339887498946),
    ]
    c12 = csigs[12]  # (-1.5, 0, sqrt(3))
    cx, cy, hx = -2.35, -0.78, 4.35
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_ghost(cv, l2, cx, cy, hx, line_alpha=54, circ_alpha=40, pt_alpha=0, show_seeds=True)

    # Cutting circle C12 (Level-2 circle, radius sqrt(3))
    cv.draw_circle_static(
        (float(c12[0]), float(c12[1])),
        float(c12[2]),
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=235,
        width_px=2.4,
    )
    cv.draw_label(
        float(c12[0]) - float(c12[2]) * 0.72,
        float(c12[1]) + float(c12[2]) * 0.72,
        "C12",
        cx,
        cy,
        hx,
        offset_px=(-28, -16),
        size_px=16,
        color=EXPLORER_CIRCLE,
    )

    # Cutting line L13444
    p1c, p2c = _line_endpoints_from_abc(*lsigs[13444])
    cv.draw_ray_line(
        p1c, p2c, 1.0, cx, cy, hx, color=EXPLORER_TEAL, alpha=225, width_px=2.1, tip_glow=False
    )
    cv.draw_label(
        pts[1][0] + 1.15,
        pts[1][1] + 0.12,
        "L13444",
        cx,
        cy,
        hx,
        offset_px=(12, 18),
        size_px=15,
        color=EXPLORER_TEAL,
    )

    # Carrier line L59 + alternating Gold/Amber segments (ZERO arches!)
    p1r, p2r = _line_endpoints_from_abc(*lsigs[59])
    cv.draw_ray_line(
        p1r, p2r, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=210, width_px=1.9, tip_glow=False
    )
    _draw_2d_section_segments(cv, pts, cx, cy, hx, width_px=5.0, alpha=255)
    offs = [(-26, 20), (-28, -18), (18, -20)]
    for pi, ((px, py), off) in enumerate(zip(pts, offs, strict=True)):
        cv.draw_highlight_point(px, py, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=6.6)
        cv.draw_point(
            px,
            py,
            cx,
            cy,
            hx,
            radius_px=PT_R_720 + 0.5,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
        )
        cv.draw_label(px, py, f"P{pi}", cx, cy, hx, offset_px=off, size_px=15, color=EXPLORER_WHITE)
    cv.draw_label(
        pts[2][0] + 0.72,
        pts[2][1] + 0.72,
        "L59",
        cx,
        cy,
        hx,
        offset_px=(10, -14),
        size_px=15,
        color=EXPLORER_LINE,
    )

    im = cv.finish().convert("RGB")
    _draw_left_scrim(im, width_px=455)
    _draw_left_header(im, "FIRST BIRTH  ·  INTERNAL CHORD", "One Line Cuts a Chord")
    mj_p = render_mathjax_rgba(
        r"\left(-1-\tfrac{\sqrt{5}}{2},\,-\tfrac{1}{2}-\tfrac{\sqrt{5}}{2}\right)",
        ex_px=10.8,
        color=EXPLORER_GOLD,
    )
    _draw_left_rows(
        im,
        [
            ("CARRIER  ·  CUTTERS", "L59  ·  C12 · L13444 · C12", EXPLORER_CIRCLE),
            ("INTERNAL CHORD BIRTHS", "17,674  (325 classes)", EXPLORER_GOLD),
            ("EXTERNAL (0–1 / 1–2)", "238,764", EXPLORER_WHITE),
        ],
        y_top=146,
        row_step=64,
        val_size=24,
        math_block=mj_p,
        math_label="POINT P0",
        math_gap=16,
    )
    return im


def _kf14_first_birth_l2_only_orbit0125(
    lsigs: np.ndarray, csigs: np.ndarray, l2: dict[str, object]
) -> Image.Image:
    """Real orbit_0125 / L366 cut strictly by L0 · C4 · C4 (all L1/L2 cutters, ZERO arches)."""
    pts = [
        (-1.5, 0.0),
        (-0.3483616572915791, -0.7639104553901115),
        (1.5150283239582458, -1.9999435365727218),
    ]
    c4 = csigs[4]  # (1.5, 0, 2.0) — Level-2 circle
    cx, cy, hx = -1.25, -0.98, 4.95
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_ghost(cv, l2, cx, cy, hx, line_alpha=54, circ_alpha=40, pt_alpha=0, show_seeds=True)

    # Cutting L1 axis L0
    p1l, p2l = _line_endpoints_from_abc(*lsigs[0])
    cv.draw_ray_line(
        p1l, p2l, 1.0, cx, cy, hx, color=EXPLORER_TEAL, alpha=225, width_px=2.2, tip_glow=False
    )
    cv.draw_label(2.75, 0.0, "L0", cx, cy, hx, offset_px=(8, -18), size_px=15, color=EXPLORER_TEAL)

    # Cutting L2 circle C4 (center (1.5, 0), radius 2)
    cv.draw_circle_static(
        (float(c4[0]), float(c4[1])),
        float(c4[2]),
        cx,
        cy,
        hx,
        color=EXPLORER_CIRCLE,
        alpha=235,
        width_px=2.4,
    )
    cv.draw_label(
        float(c4[0]) + float(c4[2]) * 0.72,
        float(c4[1]) + float(c4[2]) * 0.72,
        "C4",
        cx,
        cy,
        hx,
        offset_px=(10, -14),
        size_px=16,
        color=EXPLORER_CIRCLE,
    )

    # Carrier L366 + alternating Gold/Amber segments (ZERO arches!)
    p1r, p2r = _line_endpoints_from_abc(*lsigs[366])
    cv.draw_ray_line(
        p1r, p2r, 1.0, cx, cy, hx, color=EXPLORER_LINE, alpha=215, width_px=1.9, tip_glow=False
    )
    _draw_2d_section_segments(cv, pts, cx, cy, hx, width_px=5.0, alpha=255)
    offs = [(-22, -22), (-24, 22), (18, 18)]
    for pi, ((px, py), off) in enumerate(zip(pts, offs, strict=True)):
        cv.draw_highlight_point(px, py, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=6.6)
        cv.draw_point(
            px,
            py,
            cx,
            cy,
            hx,
            radius_px=PT_R_720 + 0.5,
            ring_px=PT_RING_720,
            fill_color=EXPLORER_WHITE,
        )
        cv.draw_label(px, py, f"P{pi}", cx, cy, hx, offset_px=off, size_px=15, color=EXPLORER_WHITE)
    cv.draw_label(
        -2.3, 0.53, "L366", cx, cy, hx, offset_px=(-28, -18), size_px=15, color=EXPLORER_LINE
    )

    im = cv.finish().convert("RGB")
    _draw_left_scrim(im, width_px=455)
    _draw_left_header(im, "FIRST BIRTH  ·  L1 & L2 CUTTERS", "Old Curves, New Gold")
    mj_r = render_mathjax_rgba(
        r"\frac{|\mathrm{P1}\,\mathrm{P2}|}{|\mathrm{P0}\,\mathrm{P1}|} = \varphi",
        ex_px=13.5,
        color=EXPLORER_GOLD,
    )
    _draw_left_rows(
        im,
        [
            ("CARRIER  ·  CUTTERS", "L366  ·  L0 · C4 · C4", EXPLORER_CIRCLE),
            ("L1/L2-CUTTER BIRTHS", "3,974  (38 classes)", EXPLORER_GOLD),
        ],
        y_top=152,
        row_step=68,
        val_size=24,
        math_block=mj_r,
        math_gap=20,
    )
    return im


def main() -> None:
    """Render all 14 Episode 2 storyboard keyframes and contact sheet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("kf_*.png"):
        old.unlink()

    print("Loading Level 2, FabricContext, golden cache, and rad5-free masks...")
    l2 = _extract_l2_model()
    fc = get_fabric_context()
    sigs = np.load(RUNS_DIR / "l3_structures_sigs.npz")
    lsigs = np.asarray(sigs["lsigs"], dtype=np.float64)
    csigs = np.asarray(sigs["csigs"], dtype=np.float64)
    struct = json.loads((RUNS_DIR / "l3_structures.json").read_text(encoding="utf-8"))
    l_free = np.asarray([not _has_rad5_srepr(s) for s in struct["lines"]], dtype=bool)
    c_free = np.asarray([not _has_rad5_srepr(s) for s in struct["circles"]], dtype=bool)
    gz = np.load(GOLDEN_CACHE)
    gx, gy, gw = gz["x"], gz["y"], gz["w"]

    frames: list[tuple[str, str, Image.Image]] = [
        (
            "kf_01_hook_w_385x_zero_text.png",
            "KF 01 · Zero-Text Hook · W 385×",
            _kf01_hook_w_385x_zero_text(fc),
        ),
        (
            "kf_02_l2_orientation_goldens.png",
            "KF 02 · L2 · 50 Golden Sections",
            _kf02_l2_orientation_goldens(l2),
        ),
        (
            "kf_03_l2_lines_alone_zero_lll.png",
            "KF 03 · L2 · Lines Alone (LLL = 0)",
            _kf03_l2_lines_alone_zero_lll(l2),
        ),
        ("kf_04_w_385x_bijection.png", "KF 04 · W 385× · 1.26% Golden", _kf04_w_385x_bijection(fc)),
        (
            "kf_05_w_2250x_microscope.png",
            "KF 05 · W 2,250× · 1.07% Golden",
            _kf05_w_2250x_microscope(fc),
        ),
        (
            "kf_06_golden_galaxy_full.png",
            "KF 06 · 46.53M Golden Galaxy",
            _kf06_golden_galaxy_full(gx, gy, gw),
        ),
        (
            "kf_07_golden_galaxy_122x_zoom.png",
            "KF 07 · 122× Native Zoom",
            _kf07_golden_galaxy_122x_zoom(gx, gy, gw),
        ),
        (
            "kf_08_provenance_scale_families.png",
            "KF 08 · Provenance & 6 Scales",
            _kf08_provenance_scale_families(),
        ),
        (
            "kf_09_peel_thales_parallel_strip.png",
            "KF 09 · Real Thales Strip (352)",
            _kf09_peel_thales_parallel_strip(lsigs, l2),
        ),
        (
            "kf_10_peel_concurrent_pencil.png",
            "KF 10 · Real 3-Ray Pencil",
            _kf10_peel_concurrent_pencil(lsigs, l2),
        ),
        (
            "kf_11_rad5_free_pool_lll_zero.png",
            "KF 11 · √5-Free Pool (LLL = 0)",
            _kf11_rad5_free_pool_lll_zero(lsigs, csigs, l_free, c_free),
        ),
        (
            "kf_12_first_birth_ccc_orbit0000.png",
            "KF 12 · CCC · C24670·C1114·C1114",
            _kf12_first_birth_ccc_orbit0000(lsigs, csigs, l2),
        ),
        (
            "kf_13_first_birth_chord_orbit0032.png",
            "KF 13 · Chord · C12·L13444·C12",
            _kf13_first_birth_chord_orbit0032(lsigs, csigs, l2),
        ),
        (
            "kf_14_first_birth_l2_only_orbit0125.png",
            "KF 14 · L1/L2 · L0·C4·C4",
            _kf14_first_birth_l2_only_orbit0125(lsigs, csigs, l2),
        ),
    ]

    for fname, _, im in frames:
        out_p = OUT_DIR / fname
        im.save(out_p)
        print(f"Wrote {out_p.name} ({im.size[0]}x{im.size[1]})")

    contact_p = OUT_DIR / "storyboard_contact.png"
    save_contact_sheet_from_frames(
        [(lbl, im) for _, lbl, im in frames],
        contact_p,
        cols=4,
        tile_size=(480, 270),
        header_bar=True,
    )
    print(f"Wrote {contact_p}")


if __name__ == "__main__":
    main()
