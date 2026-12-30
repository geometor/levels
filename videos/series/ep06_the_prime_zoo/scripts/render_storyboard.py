"""Render Episode 6's 14 native 1280x720 storyboard keyframes + contact sheet.

Strictly uses real exact geometry from ``build_level(1..2)``,
``runs/l3_structures_sigs.npz``, ``runs/l3_structures.json``,
``runs/runpod_l3_waves/l3_prime_zoo_17gon_summary.json``, and
``common/fabric_render.py`` rendered in canonical Explorer style (2x supersampled
``LANCZOS``) and native exact-viewport HDR strata. Single-process, zero Gaussian
blur, zero Matplotlib, zero synthetic cartoons, zero uncoupled growing bars.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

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
    draw_left_element_panel,
    draw_left_tally,
    draw_tv_overlay,
)
from fabric_render import (  # noqa: E402
    FabricContext,
    draw_exact_circle_arcs_ss,
    get_fabric_context,
    render_microscope_frame,
    render_strata_frame,
)
from mathjax_render import render_mathjax_rgba  # noqa: E402
from series_common import save_contact_sheet_from_frames  # noqa: E402

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402

W, H = 1280, 720
OUT_DIR = Path(__file__).resolve().parents[1] / "storyboard"
PRIME_ZOO_JSON = _REPO_ROOT / "runs" / "runpod_l3_waves" / "l3_prime_zoo_17gon_summary.json"
FABRIC_JSON = _REPO_ROOT / "docsrc" / "_static" / "l3_fabric" / "l3_fabric_summary.json"
AXIS_JSON = _REPO_ROOT / "docsrc" / "_static" / "l3_fabric" / "l3_axis_deep_summary.json"
STRUCT_JSON = _REPO_ROOT / "runs" / "l3_structures.json"

_RAD_PAT = re.compile(r"Pow\(Integer\((\d+)\),\s*Rational\(1,\s*2\)\)")


def _prime_factors(n: int) -> set[int]:
    out: set[int] = set()
    d = 2
    while d * d <= n:
        while n % d == 0:
            out.add(d)
            n //= d
        d += 1
    if n > 1:
        out.add(n)
    return out


def _expr_prime_set(expr_str: str) -> frozenset[int]:
    ps: set[int] = set()
    for match in _RAD_PAT.findall(expr_str):
        ps |= _prime_factors(int(match))
    return frozenset(ps)


def _load_extra_masks(
    prime_zoo: dict[str, object],
) -> dict[str, np.ndarray]:
    """Compute exact L3 boolean masks for primes 2, 13, and 17 from l3_structures.json."""
    st = json.loads(STRUCT_JSON.read_text(encoding="utf-8"))
    l_ps = [_expr_prime_set(s) for s in st["lines"]]
    c_ps = [_expr_prime_set(s) for s in st["circles"]]

    g17_ids = list(prime_zoo["gauss_17gon"]["circle_ids_sqrt17"])  # type: ignore[index]
    g17_mask = np.zeros(len(c_ps), dtype=bool)
    g17_mask[g17_ids] = True

    return {
        "p13_l": np.asarray([13 in ps for ps in l_ps], dtype=bool),
        "p13_c": np.asarray([13 in ps for ps in c_ps], dtype=bool),
        "p2_l": np.asarray([2 in ps for ps in l_ps], dtype=bool),
        "p2_c": np.asarray([2 in ps for ps in c_ps], dtype=bool),
        "sqrt17_c": g17_mask,
    }


def _extract_l1_l2_data() -> dict[str, object]:
    """Load real Level 1 and Level 2 models dynamically."""
    m1 = build_level(1)
    m2 = build_level(2)

    def _pack(m: object) -> dict[str, object]:
        pts_xy: dict[str, tuple[float, float]] = {}
        for p in m.points:  # type: ignore[attr-defined]
            pts_xy[m[p].ID] = (float(p.x.evalf()), float(p.y.evalf()))  # type: ignore[index]
        lines = [
            (
                (float(ln.p1.x.evalf()), float(ln.p1.y.evalf())),
                (float(ln.p2.x.evalf()), float(ln.p2.y.evalf())),
                m[ln].ID,
            )  # type: ignore[index]
            for ln in m.lines  # type: ignore[attr-defined]
        ]
        circles = [
            (
                (float(c.center.x.evalf()), float(c.center.y.evalf())),
                float(c.radius.evalf()),
                m[c].ID,
            )  # type: ignore[index]
            for c in m.circles  # type: ignore[attr-defined]
        ]
        return {"pts_xy": pts_xy, "lines": lines, "circles": circles}

    return {"m1": m1, "m2": m2, "l1": _pack(m1), "l2": _pack(m2)}


def _draw_left_scrim(
    im: Image.Image,
    x_right_720: int,
    y_top_720: int,
    y_bot_720: int,
    peak_alpha: float = 216.0,
) -> None:
    """Apply a smooth obsidian gradient scrim on the left column, strictly above y=590."""
    y0 = max(0, y_top_720)
    y1 = min(int(0.82 * H), y_bot_720)
    sw = min(W, x_right_720)
    sh = max(1, y1 - y0)

    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    fx = np.clip((1.0 - xs) / 0.36, 0.0, 1.0)
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy_top = np.clip(ys / 0.08, 0.0, 1.0)
    fy_top = fy_top * fy_top * (3.0 - 2.0 * fy_top)
    fy_bot = np.clip((1.0 - ys) / 0.14, 0.0, 1.0)
    fy_bot = fy_bot * fy_bot * (3.0 - 2.0 * fy_bot)
    fy = np.minimum(fy_top, fy_bot)

    arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    arr[..., 0] = BG_RGB[0]
    arr[..., 1] = BG_RGB[1]
    arr[..., 2] = BG_RGB[2]
    arr[..., 3] = (peak_alpha * (fy[:, None] * fx[None, :])).astype(np.uint8)
    patch = im.crop((0, y0, sw, y1)).convert("RGBA")
    im.paste(
        Image.alpha_composite(patch, Image.fromarray(arr, mode="RGBA")).convert("RGB"), (0, y0)
    )


def _paste_rgba(im: Image.Image, ov: Image.Image, x: int, y: int) -> None:
    ow, oh = ov.size
    cx0, cy0 = max(0, x), max(0, y)
    cx1, cy1 = min(W, x + ow), min(H, y + oh)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub = ov.crop((cx0 - x, cy0 - y, cx1 - x, cy1 - y))
    base = im.crop((cx0, cy0, cx1, cy1)).convert("RGBA")
    im.paste(Image.alpha_composite(base, sub).convert("RGB"), (cx0, cy0))


def _draw_left_math_list(
    im: Image.Image,
    items: list[tuple[str, tuple[int, int, int], str]],
    *,
    y_top_720: int = 128,
    ex_px: float = 12.5,
    row_step_720: int = 38,
    scrim_w_720: int = 445,
) -> None:
    """Draw a clean flush-left column of MathJax expressions paired with upright labels."""
    y_bot = y_top_720 + len(items) * row_step_720 + 28
    _draw_left_scrim(im, scrim_w_720, y_top_720 - 16, y_bot, peak_alpha=232.0)
    f_note = _load_font(15, bold=True)
    d = ImageDraw.Draw(im)
    y = y_top_720
    note_x = 48
    imgs = [render_mathjax_rgba(tex, ex_px=ex_px, color=col, halo_px=2) for tex, col, _ in items]
    max_mw = max((m.width for m in imgs), default=0)
    note_x = 48 + max_mw + 18
    for (tex, col, note), mj in zip(items, imgs, strict=True):
        _paste_rgba(im, mj, 48, y + (row_step_720 - mj.height) // 2)
        if note:
            ny = y + (row_step_720 - 18) // 2
            d.text((note_x, ny), note, fill=(214, 224, 238), font=f_note)
        y += row_step_720


def _draw_l2_lines_circles(
    cv: ExplorerCanvas,
    packed: dict[str, object],
    cx: float,
    cy: float,
    hx: float,
    *,
    line_alpha: int = 165,
    circ_alpha: int = 155,
    line_w: float = 1.45,
    circ_w: float = 1.45,
    line_col: tuple[int, int, int] = EXPLORER_LINE,
    circ_col: tuple[int, int, int] = EXPLORER_CIRCLE,
) -> None:
    for p1, p2, _ in packed["lines"]:  # type: ignore[index]
        cv.draw_ray_line(
            p1,
            p2,
            1.0,
            cx,
            cy,
            hx,
            color=line_col,
            alpha=line_alpha,
            width_px=line_w,
            tip_glow=False,
        )
    for center, rad, _ in packed["circles"]:  # type: ignore[index]
        cv.draw_circle_static(
            center,
            rad,
            cx,
            cy,
            hx,
            color=circ_col,
            alpha=circ_alpha,
            width_px=circ_w,
        )


def _draw_l2_points(
    cv: ExplorerCanvas,
    packed: dict[str, object],
    cx: float,
    cy: float,
    hx: float,
    *,
    pt_r: float = 2.7,
    pt_ring: float = 1.5,
    seed_r: float = 3.2,
    seed_ring: float = 1.6,
    pt_alpha: int = 255,
) -> None:
    pts_xy: dict[str, tuple[float, float]] = packed["pts_xy"]  # type: ignore[index]
    for pid, (px, py) in pts_xy.items():
        if pid in ("A", "B"):
            continue
        cv.draw_point(px, py, cx, cy, hx, radius_px=pt_r, ring_px=pt_ring, alpha=pt_alpha)
    for sid in ("A", "B"):
        px, py = pts_xy[sid]
        cv.draw_point(px, py, cx, cy, hx, radius_px=seed_r, ring_px=seed_ring, is_seed=True)


def _render_circles_overlay_ss(
    base_rgb: Image.Image,
    fc: FabricContext,
    circle_ids: np.ndarray | list[int],
    cx: float,
    cy: float,
    half_x: float,
    rgba: tuple[int, int, int, int],
    width_720: float,
    *,
    hi_ids: list[tuple[int, tuple[int, int, int, int], float]] | None = None,
    ss: int = 2,
) -> Image.Image:
    """Draw exact float64 visible circle arcs supersampled cleanly over an RGB field."""
    half_y = half_x * H / W
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    sw, sh = W * ss, H * ss
    ov = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")
    wd = max(1, int(round(width_720 * ss)))
    for cid in circle_ids:
        i = int(cid)
        draw_exact_circle_arcs_ss(
            od,
            float(fc.ccx[i]),
            float(fc.ccy[i]),
            float(fc.ccr[i]),
            xmin,
            xmax,
            ymin,
            ymax,
            sw,
            sh,
            rgba,
            wd,
        )
    if hi_ids:
        for cid, hcol, hw in hi_ids:
            i = int(cid)
            draw_exact_circle_arcs_ss(
                od,
                float(fc.ccx[i]),
                float(fc.ccy[i]),
                float(fc.ccr[i]),
                xmin,
                xmax,
                ymin,
                ymax,
                sw,
                sh,
                hcol,
                max(1, int(round(hw * ss))),
            )
    ov_1x = ov.resize((W, H), Image.Resampling.LANCZOS)
    return Image.alpha_composite(base_rgb.convert("RGBA"), ov_1x).convert("RGB")


# ---------------------------------------------------------------------------
# Act 1: Zero-Text Hook & L0–L2 Orientation
# ---------------------------------------------------------------------------


def _kf01_hook_p11_vs_p5(fc: FabricContext) -> Image.Image:
    """KF 01: 100% ZERO-TEXT full-bleed dual-hue sqrt(11) vs sqrt(5) filtered strata."""
    p11_l, p11_c = fc.masks["p11_l"], fc.masks["p11_c"]
    p5_l, p5_c = fc.masks["p5_l"], fc.masks["p5_c"]
    return render_strata_frame(
        0.0,
        0.0,
        2.45,
        W,
        H,
        ctx=fc,
        line_mask_a=p11_l,
        circle_mask_a=p11_c,
        line_mask_b=p5_l,
        circle_mask_b=p5_c,
        rgb_a=(46.0, 224.0, 240.0),
        rgb_b=(255.0, 198.0, 72.0),
        gamma_a=1.50,
        gamma_b=1.54,
        floor_pct=15.0,
        show_seeds=True,
        seed_radius_720=2.3,
    )


def _kf02_l0_l1_prime_3(data: dict[str, object]) -> Image.Image:
    """KF 02: L0 -> L1 orientation on real build_level(1): empty set -> {3}."""
    l1 = data["l1"]  # type: ignore[assignment]
    pts: dict[str, tuple[float, float]] = l1["pts_xy"]  # type: ignore[index]
    cx, cy, hx = -0.35, -0.25, 2.65
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_lines_circles(
        cv, l1, cx, cy, hx, line_alpha=235, circ_alpha=225, line_w=2.0, circ_w=2.0
    )

    e_pt = pts["E"]
    cv.draw_highlight_point(*e_pt, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=8.8)
    _draw_l2_points(cv, l1, cx, cy, hx, pt_r=3.6, pt_ring=1.8, seed_r=4.2, seed_ring=2.0)

    offsets = {
        "A": (-22, 22),
        "B": (22, 22),
        "C": (-22, -22),
        "D": (22, -22),
        "E": (22, -4),
        "F": (22, -22),
    }
    for pid, (px, py) in pts.items():
        col = (
            EXPLORER_SEED
            if pid in ("A", "B")
            else (EXPLORER_GOLD if pid == "E" else EXPLORER_WHITE)
        )
        cv.draw_label(px, py, pid, cx, cy, hx, offset_px=offsets[pid], size_px=21, color=col)

    im = cv.finish().convert("RGB")
    draw_tv_overlay(im, title="The First Prime", kicker="LEVEL 0 → LEVEL 1", title_alpha=1.0)
    mj_p3 = render_mathjax_rgba(
        r"\mathrm{L0}\!:\;\varnothing \;\longrightarrow\; \mathrm{L1}\!:\;\{\sqrt{3}\}",
        ex_px=13.5,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    draw_left_tally(
        im,
        points=6,
        lines=1,
        circles=2,
        math_extra=("ACTIVE PRIMES", mj_p3),
    )
    mj_e = render_mathjax_rgba(
        r"\left(0,\;-\frac{\sqrt{3}}{2}\right)", ex_px=13.5, color=EXPLORER_WHITE, halo_px=2
    )
    _draw_left_scrim(im, 310, 444, 558, peak_alpha=218.0)
    d = ImageDraw.Draw(im)
    d.text((48, 456), "VESICA PEAK E", fill=(176, 190, 212), font=_load_font(15, bold=True))
    _paste_rgba(im, mj_e, 48, 480)
    return im


def _kf03_l2_six_primes(data: dict[str, object]) -> Image.Image:
    """KF 03: L2 orientation on real build_level(2): 6 primes {2,3,5,7,11,13}, 0 >= 17."""
    l2 = data["l2"]  # type: ignore[assignment]
    pts: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[index]
    cx, cy, hx = -1.25, -0.30, 5.55
    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_lines_circles(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=105,
        circ_alpha=95,
        line_w=1.15,
        circ_w=1.15,
    )

    # Real representative L2 point for each of the 6 primes {2, 3, 5, 7, 11, 13}
    reps = [
        ("D3", r"\sqrt{2}", EXPLORER_LINE, (18, 12)),
        ("E", r"\sqrt{3}", EXPLORER_CIRCLE, (18, -10)),
        ("K", r"\sqrt{5}", EXPLORER_GOLD, (-40, 12)),
        ("K2", r"\sqrt{7}", EXPLORER_TEAL, (18, 10)),
        ("F3", r"\sqrt{11}", EXPLORER_WHITE, (-36, -24)),
        ("Z", r"\sqrt{13}", EXPLORER_CORAL, (-38, -16)),
    ]
    for pid, _, col, _ in reps:
        cv.draw_highlight_point(*pts[pid], cx, cy, hx, color=col, outer_radius_px=7.2)

    _draw_l2_points(cv, l2, cx, cy, hx, pt_r=2.7, pt_ring=1.5, seed_r=3.2, seed_ring=1.6)

    for pid, _, col, off in reps:
        cv.draw_label(*pts[pid], pid, cx, cy, hx, offset_px=off, size_px=18, color=col)
    for sid, off in (("A", (-16, -18)), ("B", (14, -18))):
        cv.draw_label(*pts[sid], sid, cx, cy, hx, offset_px=off, size_px=17, color=EXPLORER_SEED)

    im = cv.finish().convert("RGB")
    draw_tv_overlay(
        im, title="Six Primes at Level 2", kicker="LEVEL 2  ·  ORIENTATION", title_alpha=1.0
    )
    mj_set = render_mathjax_rgba(
        r"\{2,\,3,\,5,\,7,\,11,\,13\}", ex_px=13.5, color=EXPLORER_GOLD, halo_px=2
    )
    draw_left_tally(
        im,
        points=203,
        lines=10,
        circles=16,
        extras=[("PRIMES 17 AND ABOVE", "0", EXPLORER_CORAL)],
        math_extra=("L2 PRIME RADICALS", mj_set),
    )
    return im


# ---------------------------------------------------------------------------
# Act 2: Pure Q(sqrt(3)) Backbone & sqrt(11) vs sqrt(5)
# ---------------------------------------------------------------------------


def _kf04_q_sqrt3_backbone(fc: FabricContext) -> Image.Image:
    """KF 04: Pure Q(sqrt(3)) Eisenstein backbone (6,009 = 2,244l + 3,765c, 11.95%)."""
    q3_l, q3_c = fc.masks["q_sqrt3_l"], fc.masks["q_sqrt3_c"]
    im = render_strata_frame(
        -0.52,
        0.0,
        3.25,
        W,
        H,
        ctx=fc,
        line_mask_a=q3_l,
        circle_mask_a=q3_c,
        single_hue="cyan",
        gamma_a=1.42,
        floor_pct=10.0,
        show_seeds=True,
        seed_radius_720=1.7,
    )
    draw_tv_overlay(
        im,
        title="The Eisenstein Backbone",
        kicker="LEVEL 3  ·  FILTERED STRATA",
        title_alpha=1.0,
    )
    mj_q3 = render_mathjax_rgba(
        r"\mathbb{Q}(\sqrt{3})\;\text{only}", ex_px=13.0, color=EXPLORER_LINE, halo_px=2
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("LINES", f"{int(q3_l.sum()):,}", EXPLORER_LINE),
            ("CIRCLES", f"{int(q3_c.sum()):,}", EXPLORER_CIRCLE),
            ("TOTAL", f"{int(q3_l.sum() + q3_c.sum()):,}", EXPLORER_WHITE),
        ],
        extras=[("SHARE OF L3", "11.95%", EXPLORER_GOLD)],
        math_extra=("SUBFIELD", mj_q3),
    )
    return im


def _kf05_p11_beats_p5(fc: FabricContext) -> Image.Image:
    """KF 05: Dual-hue filtered strata proving sqrt(11) outweighs sqrt(5)."""
    p11_l, p11_c = fc.masks["p11_l"], fc.masks["p11_c"]
    p5_l, p5_c = fc.masks["p5_l"], fc.masks["p5_c"]
    im = render_strata_frame(
        -0.55,
        0.0,
        2.85,
        W,
        H,
        ctx=fc,
        line_mask_a=p11_l,
        circle_mask_a=p11_c,
        line_mask_b=p5_l,
        circle_mask_b=p5_c,
        rgb_a=(46.0, 224.0, 240.0),
        rgb_b=(255.0, 198.0, 72.0),
        gamma_a=1.50,
        gamma_b=1.54,
        floor_pct=15.0,
        show_seeds=True,
        seed_radius_720=1.6,
    )
    draw_tv_overlay(
        im,
        title="Eleven Outweighs Five",
        kicker="LEVEL 3  ·  PRIME STRATA",
        title_alpha=1.0,
    )
    mj_11 = render_mathjax_rgba(
        r"\sqrt{11}\;\text{vs.}\;\sqrt{5}", ex_px=13.5, color=EXPLORER_WHITE, halo_px=2
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("ROOT 11  (35.1%)", f"{int(p11_l.sum() + p11_c.sum()):,}", EXPLORER_TEAL),
            ("ROOT 5   (26.4%)", f"{int(p5_l.sum() + p5_c.sum()):,}", EXPLORER_GOLD),
        ],
        extras=[("DIFFERENCE", "+4,353", EXPLORER_WHITE)],
        math_extra=("COMPARISON", mj_11),
    )
    return im


# ---------------------------------------------------------------------------
# Act 3: Compass-Only New-Prime Theorem & Axis Collisions
# ---------------------------------------------------------------------------


def _kf06_300_new_prime_circles(
    fc: FabricContext,
    extra_masks: dict[str, np.ndarray],
    prime_zoo: dict[str, object],
) -> Image.Image:
    """KF 06: All 11 new L3 primes -> 300 circles, 0 lines."""
    np_mask = fc.masks["new_prime_c"]
    g17_mask = extra_masks["sqrt17_c"]
    other_np = np.where(np_mask & ~g17_mask)[0]
    g17_ids = np.where(g17_mask)[0]

    # Dimmed full L3 context so the 300 new-prime circles read like luminous orbitals
    all_l = np.ones(len(fc.la), dtype=bool)
    all_c = np.ones(len(fc.ccr), dtype=bool)
    cx, cy, hx = -2.4, 0.0, 14.5
    bg = render_strata_frame(
        cx,
        cy,
        hx,
        W,
        H,
        ctx=fc,
        line_mask_a=all_l,
        circle_mask_a=all_c,
        rgb_a=(28.0, 48.0, 74.0),
        gamma_a=2.10,
        floor_pct=18.0,
        show_seeds=True,
        seed_radius_720=1.6,
    )
    im = _render_circles_overlay_ss(
        bg,
        fc,
        other_np,
        cx,
        cy,
        hx,
        (232, 121, 249, 152),
        1.00,
        hi_ids=[(int(i), (*EXPLORER_GOLD, 198), 1.25) for i in g17_ids],
    )
    draw_tv_overlay(
        im,
        title="Compass-Only New Primes",
        kicker="LEVEL 3  ·  11 NEW PRIMES",
        title_alpha=1.0,
    )
    counts: dict[str, int] = prime_zoo["l3_prime_structure_counts"]  # type: ignore[assignment]
    draw_left_tally(
        im,
        custom_rows=[
            ("NEW-PRIME LINES", "0", EXPLORER_CORAL),
            ("NEW-PRIME CIRCLES", f"{int(np_mask.sum()):,}", EXPLORER_CIRCLE),
            ("ROOT-17 CIRCLES", f"{int(len(g17_ids)):,}", EXPLORER_GOLD),
        ],
    )
    # TV-legible two-column static breakdown strictly above y = 575 (Rule 4)
    top_y = 386
    _draw_left_scrim(im, 324, top_y - 10, 578, peak_alpha=226.0)
    d = ImageDraw.Draw(im)
    f_hdr = _load_font(14, bold=True)
    f_row = _load_font(19, bold=True)
    d.text((48, top_y), "CIRCLES BY PRIME", fill=(176, 190, 212), font=f_hdr)
    ordered = [19, 17, 31, 23, 37, 47, 43, 73, 29, 41, 67]
    for idx, p in enumerate(ordered):
        col_i = idx % 2
        row_i = idx // 2
        px = 48 + col_i * 116
        py = top_y + 24 + row_i * 26
        col = EXPLORER_GOLD if p == 17 else EXPLORER_CIRCLE
        d.text((px, py), f"{p}: {counts[str(p)]}", fill=col, font=f_row)
    return im


def _kf07_pure_compass_hub_900x(fc: FabricContext) -> Image.Image:
    """KF 07: 900x zero-blur microscope on pure-compass hub x = sqrt(6) - 3/2."""
    px_hub = math.sqrt(6.0) - 1.5
    hx = 0.015
    cx = px_hub - 0.0038
    l_idx, c_idx, _ = fc.active_in_box(cx, 0.0, hx, W, H)
    d_xh = np.abs(np.hypot(px_hub - fc.ccx[c_idx], 0.0 - fc.ccy[c_idx]) - fc.ccr[c_idx])
    inc_c = c_idx[d_xh < 1e-6]
    hi_c = [(int(i), (*EXPLORER_CIRCLE, 205), 1.45) for i in inc_c]

    im, info = render_microscope_frame(
        cx,
        0.0,
        hx,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 74),
        circle_rgba=(126, 62, 146, 56),
        line_w_720=0.95,
        circle_w_720=0.95,
        hi_circles=hi_c,
        show_points=True,
        compute_incidences=True,
        dot_radii_720=(1.35, 2.05, 2.85),
        beacons=[(px_hub, 0.0, "36c · 0l", EXPLORER_GOLD, (24.0, -56.0))],
        beacon_r_720=3.4,
        beacon_font_720=19.0,
        axis_guides=(True, False),
    )
    draw_tv_overlay(
        im,
        title="A Pure-Compass Starburst",
        kicker="X-AXIS  ·  900× MICROSCOPE",
        title_alpha=1.0,
    )
    mj_x = render_mathjax_rgba(
        r"x = \sqrt{6} - \frac{3}{2} \approx 0.9495",
        ex_px=13.0,
        color=EXPLORER_GOLD,
        halo_px=2,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("INCIDENT CIRCLES", f"{int(len(inc_c))}", EXPLORER_CIRCLE),
            ("NON-AXIS LINES", "0", EXPLORER_CORAL),
        ],
        extras=[("WINDOW CROSSINGS", f"{int(info['unique_pts']):,}", EXPLORER_WHITE)],
        math_extra=("EXACT COORDINATE", mj_x),
    )
    return im


def _kf08_yaxis_triplet_1260x(fc: FabricContext, axis_json: dict[str, object]) -> Image.Image:
    """KF 08: 1,260x y-axis sqrt(11)·sqrt(3)·sqrt(7) collision (51,602 crossings, 246 golden)."""
    cy = 0.4026
    hx = 0.019
    cx = -0.0062
    l_idx, c_idx, _ = fc.active_in_box(cx, cy, hx, W, H)
    trip = [
        (0.39614350, (232, 121, 249), "12", (20.0, 6.0)),
        (0.40192379, EXPLORER_TEAL, "67", (22.0, -10.0)),
        (0.40917515, EXPLORER_GOLD, "45", (20.0, -24.0)),
    ]
    hi_c: list[tuple[int, tuple[int, int, int, int], float]] = []
    for yv, col, _, _ in trip:
        hits = np.where(
            np.abs(np.hypot(0.0 - fc.ccx[c_idx], yv - fc.ccy[c_idx]) - fc.ccr[c_idx]) < 1e-6
        )[0]
        for idx in hits:
            hi_c.append((int(c_idx[idx]), (*col, 132), 1.10))

    im, _ = render_microscope_frame(
        cx,
        cy,
        hx,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 72),
        circle_rgba=(120, 74, 148, 48),
        line_w_720=0.90,
        circle_w_720=0.85,
        hi_circles=hi_c,
        show_points=True,
        compute_incidences=True,
        dot_radii_720=(1.25, 1.95, 2.75),
        beacons=[(0.0, yv, lbl, col, off) for yv, col, lbl, off in trip],
        beacon_r_720=3.4,
        beacon_font_720=17.0,
        axis_guides=(False, True),
    )
    yt = axis_json["set6_prime_triplets"]["y_triplet_0402"]  # type: ignore[index]
    draw_tv_overlay(
        im,
        title="Three Primes Collide",
        kicker="Y-AXIS  ·  1,260× MICROSCOPE",
        title_alpha=1.0,
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("CROSSINGS", f"{int(yt['unique_all']):,}", EXPLORER_WHITE),
            ("GOLDEN SECTIONS", f"{int(yt['golden_matched']):,}", EXPLORER_GOLD),
        ],
        extras=[("SPAN", "0.0130", EXPLORER_TEAL)],
    )
    _draw_left_math_list(
        im,
        [
            (r"\sqrt{3} - \frac{\sqrt{7}}{2}", EXPLORER_GOLD, "4l + 41c"),
            (r"3 - \frac{3\sqrt{3}}{2}", EXPLORER_TEAL, "18l + 49c"),
            (r"\frac{\sqrt{11} - \sqrt{3}}{4}", EXPLORER_CIRCLE, "8l + 4c"),
        ],
        y_top_720=374,
        ex_px=11.5,
        row_step_720=62,
        scrim_w_720=390,
    )
    return im


def _render_orion_belt(
    fc: FabricContext,
    axis_json: dict[str, object],
    *,
    key: str,
    title: str,
    kicker: str,
    cx_raw: float,
    hubs: list[tuple[float, tuple[int, int, int], str, tuple[float, float]]],
    math_items: list[tuple[str, tuple[int, int, int], str]],
) -> Image.Image:
    """Shared 1,125x renderer for Orion's Belt at x = 0.957 and +1 shifted x = 1.957."""
    hx = 0.0155
    cx = cx_raw - 0.0042
    l_idx, c_idx, _ = fc.active_in_box(cx, 0.0, hx, W, H)
    hi_c: list[tuple[int, tuple[int, int, int, int], float]] = []
    for xv, col, _, _ in hubs:
        hits = np.where(
            np.abs(np.hypot(xv - fc.ccx[c_idx], 0.0 - fc.ccy[c_idx]) - fc.ccr[c_idx]) < 1e-6
        )[0]
        for idx in hits:
            hi_c.append((int(c_idx[idx]), (*col, 148), 1.25))

    im, _ = render_microscope_frame(
        cx,
        0.0,
        hx,
        W,
        H,
        ctx=fc,
        ss=2,
        line_rgba=(76, 201, 240, 74),
        circle_rgba=(120, 74, 148, 48),
        line_w_720=0.95,
        circle_w_720=0.90,
        hi_circles=hi_c,
        show_points=True,
        compute_incidences=True,
        dot_radii_720=(1.3, 2.0, 2.8),
        beacons=[(xv, 0.0, lbl, col, off) for xv, col, lbl, off in hubs],
        beacon_r_720=3.4,
        beacon_font_720=17.0,
        axis_guides=(True, False),
    )
    st = axis_json["set6_prime_triplets"][key]  # type: ignore[index]
    draw_tv_overlay(im, title=title, kicker=kicker, title_alpha=1.0)
    draw_left_tally(
        im,
        custom_rows=[
            ("CROSSINGS", f"{int(st['unique_all']):,}", EXPLORER_WHITE),
            ("GOLDEN SECTIONS", f"{int(st['golden_matched']):,}", EXPLORER_GOLD),
        ],
    )
    _draw_left_math_list(
        im,
        math_items,
        y_top_720=304,
        ex_px=11.5,
        row_step_720=62,
        scrim_w_720=380,
    )
    return im


def _kf09_orions_belt_0957(fc: FabricContext, axis_json: dict[str, object]) -> Image.Image:
    return _render_orion_belt(
        fc,
        axis_json,
        key="x_belt_0957",
        title="Orion's Belt at 0.957",
        kicker="X-AXIS  ·  1,125× MICROSCOPE",
        cx_raw=0.9568,
        hubs=[
            (math.sqrt(6.0) - 1.5, EXPLORER_GOLD, "36c · 0l", (-62.0, -42.0)),
            (math.sqrt(33.0) / 6.0, EXPLORER_CIRCLE, "13", (-16.0, 24.0)),
            (2.0 * math.sqrt(3.0) - 2.5, EXPLORER_TEAL, "16", (12.0, -42.0)),
        ],
        math_items=[
            (r"\sqrt{6} - \frac{3}{2}", EXPLORER_GOLD, "0l + 36c"),
            (r"\frac{\sqrt{33}}{6}", EXPLORER_CIRCLE, "1l + 12c"),
            (r"2\sqrt{3} - \frac{5}{2}", EXPLORER_TEAL, "6l + 10c"),
        ],
    )


def _kf10_orions_belt_1957(fc: FabricContext, axis_json: dict[str, object]) -> Image.Image:
    return _render_orion_belt(
        fc,
        axis_json,
        key="x_belt_1957",
        title="The +1 Unit-Shift Flip",
        kicker="X-AXIS  ·  1,125× MICROSCOPE",
        cx_raw=1.9568,
        hubs=[
            (math.sqrt(6.0) - 0.5, EXPLORER_GOLD, "13", (-32.0, -42.0)),
            (1.0 + math.sqrt(33.0) / 6.0, EXPLORER_CIRCLE, "24", (-16.0, 24.0)),
            (2.0 * math.sqrt(3.0) - 1.5, EXPLORER_TEAL, "39", (12.0, -42.0)),
        ],
        math_items=[
            (r"\sqrt{6} - \frac{1}{2}", EXPLORER_GOLD, "0l + 13c"),
            (r"\frac{\sqrt{33}}{6} + 1", EXPLORER_CIRCLE, "4l + 20c"),
            (r"2\sqrt{3} - \frac{3}{2}", EXPLORER_TEAL, "10l + 29c"),
        ],
    )


# ---------------------------------------------------------------------------
# Act 4: Gauss 17-gon Halfway Awakening
# ---------------------------------------------------------------------------


def _kf11_gauss_45_sqrt17_circles(
    fc: FabricContext,
    extra_masks: dict[str, np.ndarray],
) -> Image.Image:
    """KF 11: All 45 exact sqrt(17) circles (0 lines), C5259 highlighted in gold."""
    g17_ids = np.where(extra_masks["sqrt17_c"])[0]
    cx, cy, hx = -2.2, 0.0, 12.6
    bg = render_strata_frame(
        cx,
        cy,
        hx,
        W,
        H,
        ctx=fc,
        line_mask_a=np.ones(len(fc.la), dtype=bool),
        circle_mask_a=np.ones(len(fc.ccr), dtype=bool),
        rgb_a=(24.0, 42.0, 68.0),
        gamma_a=2.15,
        floor_pct=18.0,
        show_seeds=True,
        seed_radius_720=1.6,
    )
    im = _render_circles_overlay_ss(
        bg,
        fc,
        g17_ids,
        cx,
        cy,
        hx,
        (76, 201, 240, 155),
        1.10,
        hi_ids=[(5259, (*EXPLORER_GOLD, 245), 2.15)],
    )
    # Mark C5259 center R3 = (9/2, 0) cleanly
    ov = ExplorerCanvas(W, H, ss=2, transparent=True)
    ov.draw_highlight_point(4.5, 0.0, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=6.2)
    ov.draw_point(4.5, 0.0, cx, cy, hx, radius_px=2.9, ring_px=1.4)
    ov.draw_label(
        4.5, 0.0, "C5259", cx, cy, hx, offset_px=(14, -18), size_px=18, color=EXPLORER_GOLD
    )
    im = Image.alpha_composite(im.convert("RGBA"), ov.finish()).convert("RGB")

    draw_tv_overlay(
        im,
        title="Opening the 17-Gon Door",
        kicker="LEVEL 3  ·  EXACT ROOT-17 STRATA",
        title_alpha=1.0,
    )
    mj_17 = render_mathjax_rgba(
        r"\sqrt{17}\;\text{circles}", ex_px=13.0, color=EXPLORER_GOLD, halo_px=2
    )
    draw_left_tally(
        im,
        custom_rows=[
            ("ROOT-17 CIRCLES", "45", EXPLORER_GOLD),
            ("ROOT-17 LINES", "0", EXPLORER_CORAL),
            ("NESTED ROOT-17", "389", EXPLORER_LINE),
        ],
        math_extra=("FIRST-ORDER CARRIER", mj_17),
    )
    return im


def _kf12_gauss_c5259_17gon(data: dict[str, object]) -> Image.Image:
    """KF 12: Single-element inspector of simplest sqrt(17) circle C5259 = (R3 U), r=sqrt(34)."""
    l2 = data["l2"]  # type: ignore[assignment]
    pts: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[index]
    r3_pt = pts["R3"]
    u_pt = pts["U"]
    rad = math.sqrt(34.0)
    cx, cy, hx = 0.65, 0.0, 11.4

    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_lines_circles(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=44,
        circ_alpha=42,
        line_w=0.95,
        circ_w=0.95,
    )
    # Layer 2 highlight segment strictly between defining center R3 and rim point U
    cv.draw_highlight_segment(
        r3_pt, u_pt, cx, cy, hx, color=EXPLORER_CIRCLE, width_px=5.8, marker_radius_px=8.4
    )
    cv.draw_segment(r3_pt, u_pt, cx, cy, hx, color=EXPLORER_GOLD, width_px=2.2, alpha=245)
    # Layer 3 circle C5259
    cv.draw_circle_static(r3_pt, rad, cx, cy, hx, color=EXPLORER_GOLD, alpha=245, width_px=2.4)
    # Real L2 rim anchors
    for pid in ("T", "U", "I2", "J2"):
        cv.draw_highlight_point(*pts[pid], cx, cy, hx, color=EXPLORER_CIRCLE, outer_radius_px=6.0)
    cv.draw_highlight_point(*r3_pt, cx, cy, hx, color=EXPLORER_GOLD, outer_radius_px=6.8)
    _draw_l2_points(
        cv, l2, cx, cy, hx, pt_r=2.1, pt_ring=1.1, seed_r=2.9, seed_ring=1.4, pt_alpha=205
    )

    for pid, off in (
        ("R3", (14, -18)),
        ("U", (-26, -16)),
        ("T", (-26, 16)),
        ("J2", (14, -18)),
        ("I2", (14, 16)),
    ):
        cv.draw_label(
            *pts[pid],
            pid,
            cx,
            cy,
            hx,
            offset_px=off,
            size_px=18,
            color=EXPLORER_GOLD if pid == "R3" else EXPLORER_WHITE,
        )

    im = cv.finish().convert("RGB")
    draw_left_element_panel(
        im,
        [
            {
                "label": "( R3 U )",
                "sub": "C5259",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    render_mathjax_rgba(
                        r"h = \frac{9}{2},\;\;k = 0", ex_px=13.5, color=EXPLORER_WHITE, halo_px=2
                    ),
                    render_mathjax_rgba(
                        r"r = \sqrt{34} = \sqrt{2}\cdot\sqrt{17}",
                        ex_px=13.5,
                        color=EXPLORER_GOLD,
                        halo_px=2,
                    ),
                    render_mathjax_rgba(
                        r"\frac{1+\sqrt{17}}{2}\!:\;52\,/\,54\text{ exact}",
                        ex_px=12.5,
                        color=EXPLORER_TEAL,
                        halo_px=2,
                    ),
                    render_mathjax_rgba(
                        r"\cos\frac{2\pi}{17}\!:\;0\text{ hits}",
                        ex_px=12.5,
                        color=EXPLORER_CORAL,
                        halo_px=2,
                    ),
                ],
                "facts": [
                    ("NESTED ROOT-17", "389", EXPLORER_LINE),
                    ("ROOT-17 CIRCLES", "45", EXPLORER_GOLD),
                ],
            }
        ],
        y_top_720=42,
    )
    return im


# ---------------------------------------------------------------------------
# Act 5: Proportional Spectrum & Classical Near-Misses
# ---------------------------------------------------------------------------


def _kf13_metallic_spectrum(
    fc: FabricContext,
    extra_masks: dict[str, np.ndarray],
) -> Image.Image:
    """KF 13: Static proportional spectrum over Bronze (sqrt(13)) vs Silver (sqrt(2)) strata."""
    p13_l, p13_c = extra_masks["p13_l"], extra_masks["p13_c"]
    p2_l, p2_c = extra_masks["p2_l"], extra_masks["p2_c"]
    im = render_strata_frame(
        -0.85,
        0.0,
        3.15,
        W,
        H,
        ctx=fc,
        line_mask_a=p13_l,
        circle_mask_a=p13_c,
        line_mask_b=p2_l,
        circle_mask_b=p2_c,
        rgb_a=(255.0, 198.0, 72.0),
        rgb_b=(56.0, 206.0, 248.0),
        gamma_a=1.55,
        gamma_b=1.58,
        floor_pct=16.0,
        show_seeds=True,
        seed_radius_720=1.6,
    )
    draw_tv_overlay(
        im,
        title="Bronze Beats Silver",
        kicker="X-AXIS EXACT RATIOS  ·  L2 → L3",
        title_alpha=1.0,
    )
    # Single flush-left crisp static table (zero uncoupled growing bars per Rule 8!)
    rows = [
        (r"2 : 1", "120", "21,499", EXPLORER_WHITE),
        (r"\sqrt{3}", "110", "13,509", EXPLORER_LINE),
        (r"2 + \sqrt{3}", "108", "8,650", EXPLORER_LINE),
        (r"\varphi", "34", "5,854", EXPLORER_GOLD),
        (r"\frac{3+\sqrt{13}}{2}", "48", "3,816", EXPLORER_GOLD),
        (r"1 + \sqrt{2}", "8", "2,535", EXPLORER_TEAL),
        (r"\rho,\;\psi,\;\pi/2", "0", "2–6", EXPLORER_CORAL),
    ]
    top_y = 128
    step = 55
    _draw_left_scrim(im, 476, top_y - 16, top_y + 34 + len(rows) * step + 16, peak_alpha=226.0)
    d = ImageDraw.Draw(im)
    f_hdr = _load_font(14, bold=True)
    f_val = _load_font(23, bold=True)
    f_l2 = _load_font(21, bold=True)
    d.text((48, top_y), "RATIO", fill=(176, 190, 212), font=f_hdr)
    d.text((224, top_y), "L2", fill=(176, 190, 212), font=f_hdr)
    d.text((314, top_y), "L3 X-AXIS", fill=(176, 190, 212), font=f_hdr)
    d.line([(48, top_y + 22), (420, top_y + 22)], fill=(86, 106, 134), width=1)

    y = top_y + 32
    for tex, v_l2, v_l3, col in rows:
        mj = render_mathjax_rgba(tex, ex_px=12.5, color=col, halo_px=1)
        _paste_rgba(im, mj, 48, y + (step - 10 - mj.height) // 2)
        d.text((224, y + 10), v_l2, fill=(214, 224, 238), font=f_l2)
        d.text((314, y + 9), v_l3, fill=col, font=f_val)
        y += step
    return im


def _kf14_nearmiss_heptagon_pi(
    fc: FabricContext,
    data: dict[str, object],
) -> Image.Image:
    """KF 14: Real L8829 (6.04'' heptagon) and C19445 (0.0048% pi circle) over L2."""
    l2 = data["l2"]  # type: ignore[assignment]
    pts: dict[str, tuple[float, float]] = l2["pts_xy"]  # type: ignore[index]
    h3, b5 = pts["H3"], pts["B5"]
    h6, u3 = pts["H6"], pts["U3"]
    r_pi_act = float(fc.ccr[19445])
    cx, cy, hx = -2.45, -0.15, 9.60

    cv = ExplorerCanvas(W, H, ss=2)
    _draw_l2_lines_circles(
        cv,
        l2,
        cx,
        cy,
        hx,
        line_alpha=46,
        circ_alpha=42,
        line_w=1.0,
        circ_w=1.0,
    )

    # Dashed exact target pi circle centered on H6 (coral) vs real C19445 (gold)
    n_dash = 72
    half_y = hx * H / W
    sc_x = (W * 2) / (2.0 * hx)
    sc_y = (H * 2) / (2.0 * half_y)
    od = cv.d
    for k in range(n_dash):
        t0 = 2.0 * math.pi * k / n_dash
        t1 = t0 + 2.0 * math.pi / (n_dash * 1.9)
        ts = np.linspace(t0, t1, 8)
        pxs = (h6[0] + math.pi * np.cos(ts) - (cx - hx)) * sc_x
        pys = ((cy + half_y) - (h6[1] + math.pi * np.sin(ts))) * sc_y
        od.line(
            list(zip(pxs.tolist(), pys.tolist(), strict=True)), fill=(*EXPLORER_CORAL, 195), width=3
        )

    # Real C19445 circle and defining radius H6-U3
    cv.draw_highlight_segment(
        h6, u3, cx, cy, hx, color=EXPLORER_CIRCLE, width_px=5.2, marker_radius_px=7.8
    )
    cv.draw_segment(h6, u3, cx, cy, hx, color=EXPLORER_GOLD, width_px=2.0, alpha=235)
    cv.draw_circle_static(h6, r_pi_act, cx, cy, hx, color=EXPLORER_GOLD, alpha=245, width_px=2.3)

    # Real L8829 heptagon near-miss line through H3 and B5 (teal)
    cv.draw_highlight_segment(
        h3, b5, cx, cy, hx, color=EXPLORER_TEAL, width_px=5.2, marker_radius_px=7.8
    )
    cv.draw_ray_line(
        h3, b5, 1.0, cx, cy, hx, color=EXPLORER_TEAL, alpha=245, width_px=2.2, tip_glow=False
    )

    # Exact 360/7 deg dashed reference through B5 (coral)
    ang_tgt = math.radians(360.0 / 7.0)
    dx, dy = math.cos(ang_tgt), math.sin(ang_tgt)
    for k in range(-10, 10):
        s0, s1 = k * 0.55, k * 0.55 + 0.30
        p0 = ((b5[0] + s0 * dx - (cx - hx)) * sc_x, ((cy + half_y) - (b5[1] + s0 * dy)) * sc_y)
        p1 = ((b5[0] + s1 * dx - (cx - hx)) * sc_x, ((cy + half_y) - (b5[1] + s1 * dy)) * sc_y)
        od.line([p0, p1], fill=(*EXPLORER_CORAL, 195), width=3)

    _draw_l2_points(
        cv, l2, cx, cy, hx, pt_r=2.3, pt_ring=1.2, seed_r=3.0, seed_ring=1.5, pt_alpha=215
    )
    for pid, off, col in (
        ("H3", (16, -20), EXPLORER_TEAL),
        ("B5", (14, 16), EXPLORER_TEAL),
        ("H6", (14, -20), EXPLORER_GOLD),
        ("U3", (-32, 14), EXPLORER_GOLD),
    ):
        cv.draw_label(*pts[pid], pid, cx, cy, hx, offset_px=off, size_px=18, color=col)

    im = cv.finish().convert("RGB")
    draw_tv_overlay(
        im,
        title="Classical Near-Misses",
        kicker="LEVEL 3  ·  IMPOSSIBLE TARGETS",
        title_alpha=1.0,
    )
    draw_left_element_panel(
        im,
        [
            {
                "label": "L8829",
                "sub": "HEPTAGON",
                "accent": EXPLORER_TEAL,
                "math_imgs": [
                    render_mathjax_rgba(
                        r"\theta = 51.426895^\circ", ex_px=13.0, color=EXPLORER_WHITE, halo_px=2
                    ),
                    render_mathjax_rgba(
                        r"\left|\theta - \frac{360^\circ}{7}\right| = 6.04''",
                        ex_px=12.5,
                        color=EXPLORER_TEAL,
                        halo_px=2,
                    ),
                ],
            },
            {
                "label": "C19445",
                "sub": "PI CIRCLE",
                "accent": EXPLORER_GOLD,
                "math_imgs": [
                    render_mathjax_rgba(
                        r"r = 3.141743", ex_px=13.0, color=EXPLORER_WHITE, halo_px=2
                    ),
                    render_mathjax_rgba(
                        r"\Delta\pi = 0.0048\%", ex_px=12.5, color=EXPLORER_GOLD, halo_px=2
                    ),
                    render_mathjax_rgba(
                        r"\Delta\sqrt{\pi} = 0.052\%", ex_px=12.0, color=EXPLORER_CORAL, halo_px=2
                    ),
                ],
            },
        ],
        y_top_720=126,
    )
    return im


def main() -> None:
    """Render all 14 Episode 6 storyboard keyframes and the 4x4 contact sheet."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prime_zoo = json.loads(PRIME_ZOO_JSON.read_text(encoding="utf-8"))
    axis_json = json.loads(AXIS_JSON.read_text(encoding="utf-8"))
    extra_masks = _load_extra_masks(prime_zoo)
    data = _extract_l1_l2_data()
    fc = get_fabric_context()

    # Quick sanity prints against authoritative JSON
    assert int(fc.masks["q_sqrt3_l"].sum()) == 2244
    assert int(fc.masks["q_sqrt3_c"].sum()) == 3765
    assert int(fc.masks["new_prime_c"].sum()) == 300
    assert int(extra_masks["sqrt17_c"].sum()) == 45
    assert sp.simplify(sp.Integer(34)) == 34

    frames: list[tuple[str, str, Image.Image]] = [
        (
            "kf_01_hook_p11_vs_p5.png",
            "KF 01 · Zero-Text Hook · √11 vs √5 Strata",
            _kf01_hook_p11_vs_p5(fc),
        ),
        (
            "kf_02_l0_l1_prime_3.png",
            "KF 02 · L0→L1 Orientation · ∅ → {√3}",
            _kf02_l0_l1_prime_3(data),
        ),
        (
            "kf_03_l2_six_primes.png",
            "KF 03 · L2 Orientation · {2,3,5,7,11,13}",
            _kf03_l2_six_primes(data),
        ),
        (
            "kf_04_q_sqrt3_backbone.png",
            "KF 04 · Pure Q(√3) Backbone · 6,009 (11.95%)",
            _kf04_q_sqrt3_backbone(fc),
        ),
        (
            "kf_05_p11_beats_p5.png",
            "KF 05 · √11 (17,627) > √5 (13,274)",
            _kf05_p11_beats_p5(fc),
        ),
        (
            "kf_06_300_new_prime_circles.png",
            "KF 06 · 11 New Primes · 300 Circles, 0 Lines",
            _kf06_300_new_prime_circles(fc, extra_masks, prime_zoo),
        ),
        (
            "kf_07_pure_compass_hub_900x.png",
            "KF 07 · Pure-Compass Hub √6−3/2 (900×)",
            _kf07_pure_compass_hub_900x(fc),
        ),
        (
            "kf_08_yaxis_triplet_1260x.png",
            "KF 08 · y-Axis √11·√3·√7 Triplet (1,260×)",
            _kf08_yaxis_triplet_1260x(fc, axis_json),
        ),
        (
            "kf_09_orions_belt_0957_1125x.png",
            "KF 09 · Orion's Belt 0.957 (1,125×)",
            _kf09_orions_belt_0957(fc, axis_json),
        ),
        (
            "kf_10_orions_belt_1957_1125x.png",
            "KF 10 · Orion's Belt +1 Flip 1.957 (1,125×)",
            _kf10_orions_belt_1957(fc, axis_json),
        ),
        (
            "kf_11_gauss_45_sqrt17_circles.png",
            "KF 11 · 45 Exact √17 Circles (0 Lines)",
            _kf11_gauss_45_sqrt17_circles(fc, extra_masks),
        ),
        (
            "kf_12_gauss_c5259_17gon.png",
            "KF 12 · C5259 (R3 U), r=√34 · 52/54",
            _kf12_gauss_c5259_17gon(data),
        ),
        (
            "kf_13_metallic_spectrum.png",
            "KF 13 · Bronze (3,816) > Silver (2,535)",
            _kf13_metallic_spectrum(fc, extra_masks),
        ),
        (
            "kf_14_nearmiss_heptagon_pi.png",
            "KF 14 · Near-Misses · 6.04″ & 0.0048% π",
            _kf14_nearmiss_heptagon_pi(fc, data),
        ),
    ]

    for old in OUT_DIR.glob("kf_*.png"):
        old.unlink()

    for fname, _, im in frames:
        p = OUT_DIR / fname
        im.save(p)
        print(f"Wrote {p.name} ({im.size[0]}x{im.size[1]})")

    contact = OUT_DIR / "storyboard_contact.png"
    save_contact_sheet_from_frames(
        [(lbl, im) for _, lbl, im in frames],
        contact,
        cols=4,
        tile_size=(640, 360),
        header_bar=True,
    )
    print(f"Wrote {contact}")


if __name__ == "__main__":
    main()
