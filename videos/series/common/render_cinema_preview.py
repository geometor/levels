"""Render 6-frame QHD proof sheet demonstrating the new TV-legible Cinema & Construction Grammar.

Output: ``videos/series/common/cinema_grammar_preview.png``
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from series_common import (  # noqa: E402
    BG_RGB,
    CYAN,
    GOLD,
    MAGENTA,
    SAFE_BOTTOM_Y,
    WHITE,
    H,
    W,
    draw_ccw_circle_stroke,
    draw_ephemeral_title,
    draw_fullbleed_plate,
    draw_ray_line_stroke,
    draw_tv_stat_stack,
    load_plate,
    save_contact_sheet_from_frames,
)

from geometor.levels.field_render import _load_font  # noqa: E402


def _draw_seed_pts(d: ImageDraw.ImageDraw, ax: float, bx: float, cy: float) -> None:
    for px, lbl in ((ax, "A"), (bx, "B")):
        d.ellipse([px - 10, cy - 10, px + 10, cy + 10], fill=GOLD)
        d.text((px - 12, cy + 20), lbl, fill=GOLD, font=_load_font(42, bold=True))


def main() -> None:
    """Build 3x2 visual proof sheet validating all 7 Visual & Motion Design Laws."""
    galaxy = load_plate("l3_wonders/l3_totality_golden_field.png")
    frames: list[tuple[str, Image.Image]] = []

    # 1. Full-bleed Galaxy + Ephemeral Title ONLY (zero dashboard, zero repetition, bottom clear)
    f1 = Image.new("RGB", (W, H), BG_RGB)
    draw_fullbleed_plate(f1, galaxy, zoom=1.08)
    draw_ephemeral_title(f1, "The Golden Galaxy", kicker="LEVEL 3", alpha=1.0)
    frames.append(("1. FULL-BLEED + TITLE", f1))

    # 2. Single active bold TV stat while Galaxy dominates 100% of frame
    f2 = Image.new("RGB", (W, H), BG_RGB)
    draw_fullbleed_plate(f2, galaxy, zoom=1.18)
    draw_tv_stat_stack(
        f2,
        [("46.5M", "GOLDEN SECTIONS", GOLD, 1.0)],
        y_top=460,
        value_size=136,
        label_size=44,
    )
    frames.append(("2. ONE ACTIVE TV STAT", f2))

    # 3. Clean 2-number stacked comparison (zero tiny blurbs, bottom 260 px dead clear)
    f3 = Image.new("RGB", (W, H), BG_RGB)
    draw_fullbleed_plate(f3, galaxy, zoom=1.10)
    draw_tv_stat_stack(
        f3,
        [
            ("50,281", "STRUCTURES", CYAN, 1.0),
            ("46,534,968", "GOLDEN SECTIONS", GOLD, 1.0),
        ],
        y_top=320,
        value_size=116,
        label_size=42,
        gap=88,
    )
    frames.append(("3. STACKED COMPARISON", f3))

    # 4-6. Canonical Euclidean Construction Animation Proof
    cx, cy, r = W / 2.0, H / 2.0 - 40.0, 340.0
    ax, bx = cx - 0.5 * r, cx + 0.5 * r

    # 4. Line extends like rays in BOTH directions simultaneously from (A, B)
    f4 = Image.new("RGB", (W, H), BG_RGB)
    d4 = ImageDraw.Draw(f4)
    draw_ray_line_stroke(d4, (ax, cy), (bx, cy), progress=0.62, color=CYAN, width=6)
    _draw_seed_pts(d4, ax, bx, cy)
    draw_ephemeral_title(f4, "Bidirectional Ray Line", kicker="CONSTRUCTION BEAT 1", alpha=1.0)
    frames.append(("4. RAY LINE (BOTH WAYS)", f4))

    # 5. Circle (A, B) starts at outer point B and sweeps CCW (UPWARD first!)
    f5 = Image.new("RGB", (W, H), BG_RGB)
    d5 = ImageDraw.Draw(f5)
    draw_ray_line_stroke(d5, (ax, cy), (bx, cy), progress=1.0, color=CYAN, width=4)
    draw_ccw_circle_stroke(d5, (ax, cy), (bx, cy), progress=0.35, color=MAGENTA, width=7)
    _draw_seed_pts(d5, ax, bx, cy)
    d5.text(
        (bx + 24, cy - 64),
        "START AT B → CCW",
        fill=WHITE,
        font=_load_font(36, bold=True),
    )
    draw_ephemeral_title(f5, "Circle (A, B) — CCW from B", kicker="CONSTRUCTION BEAT 2", alpha=1.0)
    frames.append(("5. (A,B) CCW FROM B", f5))

    # 6. Circle (B, A) starts at outer point A and sweeps CCW (DOWNWARD first!)
    f6 = Image.new("RGB", (W, H), BG_RGB)
    d6 = ImageDraw.Draw(f6)
    draw_ray_line_stroke(d6, (ax, cy), (bx, cy), progress=1.0, color=CYAN, width=4)
    draw_ccw_circle_stroke(d6, (ax, cy), (bx, cy), progress=1.0, color=MAGENTA, width=6)
    draw_ccw_circle_stroke(d6, (bx, cy), (ax, cy), progress=0.40, color=GOLD, width=7)
    _draw_seed_pts(d6, ax, bx, cy)
    d6.text(
        (ax - 356, cy + 28),
        "START AT A → CCW",
        fill=WHITE,
        font=_load_font(36, bold=True),
    )
    # Subtle faint dashed safe-zone line ONLY in proof sheet to confirm bottom 260 px clear
    d6.line([(0, SAFE_BOTTOM_Y), (W, SAFE_BOTTOM_Y)], fill=(65, 80, 105), width=2)
    draw_ephemeral_title(f6, "Circle (B, A) — CCW from A", kicker="CONSTRUCTION BEAT 3", alpha=1.0)
    frames.append(("6. (B,A) CCW FROM A", f6))

    out_png = _HERE / "cinema_grammar_preview.png"
    save_contact_sheet_from_frames(frames, out_png)
    print(f"Wrote {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
