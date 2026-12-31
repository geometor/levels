"""Unified native 2560x1440 QHD visual toolkit for the GEOMETOR Levels Master Series."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from geometor.levels.field_render import _load_font  # noqa: E402

SERIES_DIR = REPO_ROOT / "videos" / "series"
RASTER_CACHE_DIR = SERIES_DIR / "common" / "raster_cache"
PLATES_ROOT = REPO_ROOT / "docsrc" / "_static"
WONDERS_DIR = PLATES_ROOT / "l3_wonders"
RUNS_DIR = REPO_ROOT / "runs"
WAVE_DIR = RUNS_DIR / "runpod_l3_waves"

W, H = 2560, 1440
FPS = 30
PHI = (1.0 + math.sqrt(5.0)) / 2.0
SAFE_BOTTOM_Y = 1180  # Hard YouTube CC / controls clearance (bottom 260 px clear)

# Unified 4-layer ancestor & obsidian palette
BG_RGB = (5, 7, 12)
PANEL_RGB = (9, 13, 22)
GRID_RGB = (12, 17, 28)
MAGENTA = (255, 77, 255)  # L1 Vesica
VIOLET = (167, 139, 250)  # L2 structures & polygons
CYAN = (76, 201, 240)  # L3 structures / free-standing
TEAL = (0, 245, 212)  # Exact proof highlights
GOLD = (255, 209, 102)  # Golden sections & focal heroes
CORAL = (255, 107, 107)  # Ceilings / null floors / obstructions
WHITE = (248, 249, 250)
SLATE = (148, 163, 184)
MUTED = (100, 116, 139)

_PLATE_CACHE: dict[str, Image.Image] = {}


def worker_count(cap: int = 64) -> int:
    """Cap multiprocessing workers by ``sched_getaffinity``."""
    try:
        avail = len(os.sched_getaffinity(0))
    except AttributeError:
        avail = os.cpu_count() or 4
    return max(1, min(cap, avail))


def clamp01(x: float) -> float:
    """Clamp scalar into ``[0, 1]``."""
    return max(0.0, min(1.0, x))


def smoothstep(t: float) -> float:
    """Cubic Hermite smoothstep easing."""
    x = clamp01(t)
    return x * x * (3.0 - 2.0 * x)


def load_plate(rel_path: str) -> Image.Image:
    """Load and cache an RGB plate from ``docsrc/_static/``."""
    if rel_path not in _PLATE_CACHE:
        p = PLATES_ROOT / rel_path
        if not p.is_file():
            raise FileNotFoundError(f"Missing plate: {p}")
        _PLATE_CACHE[rel_path] = Image.open(p).convert("RGB")
    return _PLATE_CACHE[rel_path]


def rasterize_svg_plate(svg_rel_path: str, width: int = 2400) -> Image.Image:
    """Rasterize ``docsrc/_static/<svg_rel_path>`` via Inkscape and cache as RGB PNG."""
    cache_key = f"svg:{svg_rel_path}@{width}"
    if cache_key in _PLATE_CACHE:
        return _PLATE_CACHE[cache_key]

    svg_path = PLATES_ROOT / svg_rel_path
    if not svg_path.is_file():
        raise FileNotFoundError(f"Missing SVG plate: {svg_path}")

    RASTER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = svg_rel_path.replace("/", "__").removesuffix(".svg") + f"_{width}.png"
    out_png = RASTER_CACHE_DIR / safe_name

    if not out_png.is_file() or out_png.stat().st_mtime < svg_path.stat().st_mtime:
        env = {
            "HOME": "/tmp",
            "XDG_CONFIG_HOME": "/tmp",
            "XDG_CACHE_HOME": "/tmp",
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        }
        cmd = [
            "inkscape",
            str(svg_path),
            "--export-type=png",
            f"--export-width={width}",
            f"--export-filename={out_png}",
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_png.is_file():
            raise RuntimeError(
                f"Inkscape failed for {svg_rel_path} (rc={res.returncode}): {res.stderr[-800:]}"
            )

    raw = Image.open(out_png)
    if raw.mode in ("RGBA", "LA") or "transparency" in raw.info:
        rgba = raw.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (*BG_RGB, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        img = raw.convert("RGB")
    _PLATE_CACHE[cache_key] = img
    return img


def _paste_rgba(im: Image.Image, ov: Image.Image, x0: int, y0: int) -> None:
    """Alpha-composite a local RGBA patch onto ``im`` without copying the full 2560x1440 frame."""
    ow, oh = ov.size
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x0 + ow), min(H, y0 + oh)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub_ov = ov.crop((cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0))
    base = im.crop((cx0, cy0, cx1, cy1)).convert("RGBA")
    im.paste(Image.alpha_composite(base, sub_ov).convert("RGB"), (cx0, cy0))


def new_series_canvas() -> Image.Image:
    """Return a clean dark-obsidian QHD canvas with faint observatory coordinate grid."""
    im = Image.new("RGB", (W, H), BG_RGB)
    d = ImageDraw.Draw(im)
    for gx in range(160, W, 160):
        d.line([(gx, 148), (gx, H - 54)], fill=GRID_RGB, width=1)
    for gy in range(200, H - 54, 160):
        d.line([(0, gy), (W, gy)], fill=GRID_RGB, width=1)
    return im


def draw_series_hud(
    im: Image.Image,
    kicker: str,
    title: str,
    subtitle: str,
    badge: str,
    progress: float = 0.0,
    alpha: float = 1.0,
) -> None:
    """Draw unified obsidian header ribbon and bottom progress bar across all 6 episodes."""
    a = int(255 * clamp01(alpha))
    if a <= 4:
        return
    top = Image.new("RGBA", (W, 148), (0, 0, 0, 0))
    od = ImageDraw.Draw(top)
    od.rectangle([0, 0, W, 146], fill=(6, 9, 16, int(236 * clamp01(alpha))))
    od.line([(0, 146), (W, 146)], fill=(42, 56, 84, int(215 * clamp01(alpha))), width=2)
    od.rectangle([72, 28, 80, 118], fill=(*GOLD, a))

    f_kick = _load_font(20, bold=True)
    f_title = _load_font(42, bold=True)
    f_sub = _load_font(22, bold=False)
    f_badge = _load_font(20, bold=True)

    od.text((100, 26), kicker, fill=(*CYAN, a), font=f_kick)
    od.text((100, 52), title, fill=(*WHITE, a), font=f_title)
    if subtitle:
        od.text((100, 102), subtitle, fill=(*SLATE, a), font=f_sub)

    tw = od.textbbox((0, 0), badge, font=f_badge)[2]
    px0 = W - 72 - tw - 36
    od.rounded_rectangle(
        [px0, 48, W - 72, 96],
        radius=10,
        fill=(14, 21, 36, int(238 * clamp01(alpha))),
        outline=(*CYAN, int(170 * clamp01(alpha))),
        width=2,
    )
    od.text((px0 + 18, 60), badge, fill=(*GOLD, a), font=f_badge)
    _paste_rgba(im, top, 0, 0)

    bot = Image.new("RGBA", (W, 52), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bot)
    bd.rectangle([0, 0, W, 52], fill=(6, 9, 16, int(228 * clamp01(alpha))))
    bd.line([(0, 0), (W, 0)], fill=(34, 46, 70, int(185 * clamp01(alpha))), width=1)
    bd.text(
        (72, 14),
        "GEOMETOR LEVELS  ·  EXACT SYMBOLIC EUCLID",
        fill=(*MUTED, a),
        font=_load_font(18, bold=True),
    )
    bar_x0, bar_x1 = 820, W - 72
    bd.rectangle([bar_x0, 24, bar_x1, 30], fill=(24, 34, 54, a))
    px = int(bar_x0 + (bar_x1 - bar_x0) * clamp01(progress))
    if px > bar_x0:
        bd.rectangle([bar_x0, 24, px, 30], fill=(*GOLD, a))
    _paste_rgba(im, bot, 0, H - 52)


def draw_kpi_card(
    im: Image.Image,
    box: tuple[int, int, int, int],
    label: str,
    value: str,
    detail: str = "",
    accent: tuple[int, int, int] = GOLD,
    value_size: int = 48,
    alpha: float = 1.0,
) -> None:
    """Draw a clean obsidian KPI callout tile using local-bbox compositing."""
    x0, y0, x1, y1 = box
    a = int(255 * clamp01(alpha))
    if a <= 4:
        return
    cw, ch = x1 - x0, y1 - y0
    ov = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [0, 0, cw - 1, ch - 1],
        radius=14,
        fill=(10, 15, 26, int(236 * clamp01(alpha))),
        outline=(*accent, int(165 * clamp01(alpha))),
        width=2,
    )
    od.rectangle([18, 0, 118, 5], fill=(*accent, a))
    od.text((24, 16), label, fill=(*SLATE, a), font=_load_font(18, bold=True))
    # Auto-shrink value slightly if it would clip the card width
    f_val = _load_font(value_size, bold=True)
    max_tw = max(40, cw - 48)
    while value_size > 20 and od.textlength(value, font=f_val) > max_tw:
        value_size -= 2
        f_val = _load_font(value_size, bold=True)
    od.text((24, 46), value, fill=(*accent, a), font=f_val)
    if detail:
        od.text(
            (24, ch - 34),
            detail,
            fill=(*WHITE, int(220 * clamp01(alpha))),
            font=_load_font(19),
        )
    _paste_rgba(im, ov, x0, y0)


def draw_plate_framed(
    im: Image.Image,
    plate_img: Image.Image,
    box: tuple[int, int, int, int],
    zoom: float = 1.0,
    caption: str = "",
    border_rgb: tuple[int, int, int] = CYAN,
    mode: str = "fit",
    alpha: float = 1.0,
) -> None:
    """Draw a framed high-resolution PNG plate with opaque fast-path."""
    draw_plate_panzoom(
        im,
        plate_img,
        box,
        zoom=zoom,
        cx_norm=0.5,
        cy_norm=0.5,
        caption=caption,
        border_rgb=border_rgb,
        mode=mode,
        alpha=alpha,
    )


def draw_plate_panzoom(
    im: Image.Image,
    plate_img: Image.Image,
    box: tuple[int, int, int, int],
    zoom: float = 1.0,
    cx_norm: float = 0.5,
    cy_norm: float = 0.5,
    caption: str = "",
    border_rgb: tuple[int, int, int] = CYAN,
    mode: str = "cover",
    alpha: float = 1.0,
) -> None:
    """Draw a framed plate with smooth focal-point zoom/pan and opaque fast-path."""
    x0, y0, x1, y1 = box
    cap_h = 44 if caption else 0
    bw, bh = max(16, x1 - x0 - 8), max(16, y1 - y0 - 8 - cap_h)
    pw, ph = plate_img.size
    z = max(1.0, zoom)
    if mode == "cover":
        scale = max(bw / pw, bh / ph) * z
        cw = min(pw, max(16, int(round(bw / scale))))
        ch = min(ph, max(16, int(round(bh / scale))))
        ox = int(round(clamp01(cx_norm) * pw - cw / 2.0))
        oy = int(round(clamp01(cy_norm) * ph - ch / 2.0))
        ox = max(0, min(pw - cw, ox))
        oy = max(0, min(ph - ch, oy))
        crop = plate_img.crop((ox, oy, ox + cw, oy + ch)).resize(
            (bw, bh), Image.Resampling.BILINEAR
        )
        px, py = x0 + 4, y0 + 4
    else:
        if z > 1.001:
            cw = max(16, int(round(pw / z)))
            ch = max(16, int(round(ph / z)))
            ox = max(0, min(pw - cw, int(round(clamp01(cx_norm) * pw - cw / 2.0))))
            oy = max(0, min(ph - ch, int(round(clamp01(cy_norm) * ph - ch / 2.0))))
            src = plate_img.crop((ox, oy, ox + cw, oy + ch))
        else:
            src = plate_img
        sw, sh = src.size
        scale = min(bw / sw, bh / sh)
        nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
        crop = src.resize((nw, nh), Image.Resampling.BILINEAR)
        px, py = x0 + 4 + (bw - nw) // 2, y0 + 4 + (bh - nh) // 2

    a = clamp01(alpha)
    if a <= 0.01:
        return
    if a >= 0.995:
        d = ImageDraw.Draw(im)
        d.rounded_rectangle(
            [x0, y0, x1, y1], radius=14, fill=(7, 10, 17), outline=border_rgb, width=2
        )
        im.paste(crop, (px, py))
        if caption:
            d.rectangle([x0 + 2, y1 - cap_h, x1 - 2, y1 - 2], fill=(10, 14, 24))
            d.line([(x0 + 2, y1 - cap_h), (x1 - 2, y1 - cap_h)], fill=(36, 48, 72), width=1)
            d.text((x0 + 18, y1 - cap_h + 10), caption, fill=SLATE, font=_load_font(20))
    else:
        base = im.crop((x0, y0, x1 + 1, y1 + 1))
        d = ImageDraw.Draw(base)
        d.rounded_rectangle(
            [0, 0, x1 - x0, y1 - y0], radius=14, fill=(7, 10, 17), outline=border_rgb, width=2
        )
        base.paste(crop, (px - x0, py - y0))
        if caption:
            d.rectangle([2, y1 - y0 - cap_h, x1 - x0 - 2, y1 - y0 - 2], fill=(10, 14, 24))
            d.text((18, y1 - y0 - cap_h + 10), caption, fill=SLATE, font=_load_font(20))
        im.paste(Image.blend(im.crop((x0, y0, x1 + 1, y1 + 1)), base, a), (x0, y0))


def draw_hbar_chart(
    im: Image.Image,
    box: tuple[int, int, int, int],
    title: str,
    rows: list[tuple[str, float, str]],
    t_anim: float,
    accent: tuple[int, int, int] = GOLD,
    max_val: float | None = None,
    log_scale: bool = False,
    border_rgb: tuple[int, int, int] = (46, 62, 92),
    row_colors: list[tuple[int, int, int]] | None = None,
) -> None:
    """Draw a staggered smoothstep-animated horizontal bar chart card."""
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=PANEL_RGB, outline=border_rgb, width=2)
    d.text((x0 + 30, y0 + 24), title, fill=CYAN, font=_load_font(21, bold=True))
    if not rows:
        return

    vals = [max(0.0, float(v)) for _, v, _ in rows]
    hi = max_val if max_val is not None else max(vals + [1.0])
    denom = math.log10(hi + 1.0) if log_scale else max(hi, 1e-9)

    f_lbl = _load_font(21, bold=False)
    f_val = _load_font(20, bold=True)
    max_lbl_w = min(int((x1 - x0) * 0.42), max(int(d.textlength(r[0], font=f_lbl)) for r in rows))
    bar_x0 = x0 + 30 + max_lbl_w + 24
    bar_x1 = x1 - 165
    avail_h = (y1 - y0) - 96
    step_y = avail_h / max(1, len(rows))
    bar_h = max(18, min(40, int(step_y * 0.56)))

    for idx, (lbl, val, val_str) in enumerate(rows):
        ry = int(y0 + 72 + idx * step_y)
        delay = idx * 0.06
        ease = smoothstep((t_anim - delay) / max(0.001, 0.55))
        frac = (math.log10(val + 1.0) / denom) if log_scale else (val / denom)
        frac = clamp01(frac) * ease
        col = row_colors[idx] if row_colors and idx < len(row_colors) else accent
        d.text((x0 + 30, ry + (bar_h - 22) // 2), lbl, fill=WHITE, font=f_lbl)
        d.rounded_rectangle([bar_x0, ry, bar_x1, ry + bar_h], radius=6, fill=(18, 25, 42))
        bx = int(bar_x0 + (bar_x1 - bar_x0) * frac)
        if bx > bar_x0 + 4:
            d.rounded_rectangle([bar_x0, ry, bx, ry + bar_h], radius=6, fill=col)
        d.text((bar_x1 + 16, ry + (bar_h - 21) // 2), val_str, fill=col, font=f_val)


def draw_vbar_chart(
    im: Image.Image,
    box: tuple[int, int, int, int],
    title: str,
    bars: list[tuple[str, float, str, tuple[int, int, int]]],
    t_anim: float,
    log_scale: bool = True,
    border_rgb: tuple[int, int, int] = (46, 62, 92),
) -> None:
    """Draw a staggered smoothstep-animated vertical bar chart card."""
    x0, y0, x1, y1 = box
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=PANEL_RGB, outline=border_rgb, width=2)
    d.text((x0 + 30, y0 + 24), title, fill=CYAN, font=_load_font(21, bold=True))
    if not bars:
        return

    hi = max([float(v) for _, v, _, _ in bars] + [1.0])
    denom = math.log10(hi + 1.0) if log_scale else max(hi, 1e-9)
    base_y = y1 - 82
    top_y = y0 + 108
    usable_h = max(40, base_y - top_y)
    inner_w = (x1 - x0) - 96
    slot_w = inner_w / len(bars)
    bar_w = max(24, min(140, int(slot_w * 0.58)))

    d.line([(x0 + 48, base_y), (x1 - 48, base_y)], fill=(52, 68, 98), width=2)
    f_lbl = _load_font(22, bold=True)
    f_val = _load_font(22, bold=True)

    for idx, (lbl, val, val_str, col) in enumerate(bars):
        ease = smoothstep((t_anim - idx * 0.09) / 0.55)
        frac = (math.log10(max(0.0, val) + 1.0) / denom) if log_scale else (val / denom)
        bh = int(usable_h * clamp01(frac) * ease)
        cx = int(x0 + 48 + slot_w * (idx + 0.5))
        bx0, bx1 = cx - bar_w // 2, cx + bar_w // 2
        if bh > 2:
            d.rounded_rectangle([bx0, base_y - bh, bx1, base_y], radius=8, fill=col)
        vw = d.textlength(val_str, font=f_val)
        d.text((cx - vw / 2, base_y - bh - 34), val_str, fill=WHITE, font=f_val)
        lw = d.textlength(lbl, font=f_lbl)
        d.text((cx - lw / 2, base_y + 18), lbl, fill=SLATE, font=f_lbl)


def draw_callout_banner(
    im: Image.Image,
    box: tuple[int, int, int, int],
    kicker: str,
    items: str,
    border_rgb: tuple[int, int, int] = CORAL,
    accent: tuple[int, int, int] = CORAL,
    alpha: float = 1.0,
) -> None:
    """Draw a clean obsidian bottom callout strip above the progress bar."""
    x0, y0, x1, y1 = box
    a = int(255 * clamp01(alpha))
    if a <= 4:
        return
    cw, ch = x1 - x0, y1 - y0
    ov = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [0, 0, cw - 1, ch - 1],
        radius=12,
        fill=(10, 14, 24, int(238 * clamp01(alpha))),
        outline=(*border_rgb, int(190 * clamp01(alpha))),
        width=2,
    )
    od.rectangle([0, 14, 6, ch - 14], fill=(*accent, a))
    od.text((28, 16), kicker, fill=(*SLATE, a), font=_load_font(18, bold=True))
    f_items = _load_font(28, bold=True)
    sz = 28
    max_tw = max(80, cw - 56)
    while sz > 18 and od.textlength(items, font=f_items) > max_tw:
        sz -= 2
        f_items = _load_font(sz, bold=True)
    od.text((28, 44), items, fill=(*accent, a), font=f_items)
    _paste_rgba(im, ov, x0, y0)


def draw_centered_text(
    im: Image.Image,
    cx: int,
    y: int,
    text: str,
    size: int = 32,
    color: tuple[int, int, int] = WHITE,
    bold: bool = True,
) -> None:
    """Draw horizontally centered text at ``(cx, y)``."""
    d = ImageDraw.Draw(im)
    f = _load_font(size, bold=bold)
    tw = d.textlength(text, font=f)
    d.text((cx - tw / 2, y), text, fill=color, font=f)


def draw_bullet_panel(
    im: Image.Image,
    box: tuple[int, int, int, int],
    kicker: str,
    bullets: list[tuple[str, tuple[int, int, int]]],
    alpha: float = 1.0,
    font_size: int = 23,
) -> None:
    """Draw an obsidian card listing crisp color-accented bullet rows."""
    x0, y0, x1, y1 = box
    a = int(255 * clamp01(alpha))
    if a <= 4:
        return
    cw, ch = x1 - x0, y1 - y0
    ov = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [0, 0, cw - 1, ch - 1],
        radius=14,
        fill=(10, 15, 26, int(236 * clamp01(alpha))),
        outline=(54, 72, 108, int(190 * clamp01(alpha))),
        width=2,
    )
    od.text((26, 20), kicker, fill=(*CYAN, a), font=_load_font(19, bold=True))
    f = _load_font(font_size, bold=False)
    cy = 62
    step = min(58, max(34, (ch - 80) // max(1, len(bullets))))
    for text, col in bullets:
        od.ellipse([26, cy + 8, 38, cy + 20], fill=(*col, a))
        od.text((52, cy), text, fill=(*WHITE, a), font=f)
        cy += step
    _paste_rgba(im, ov, x0, y0)


def draw_legend_strip(
    im: Image.Image,
    x0: int,
    y0: int,
    items: list[tuple[tuple[int, int, int], str]],
) -> None:
    """Draw a compact horizontal color-swatch legend strip."""
    d = ImageDraw.Draw(im)
    f = _load_font(20, bold=True)
    cx = x0
    for col, lbl in items:
        d.rounded_rectangle([cx, y0 + 3, cx + 18, y0 + 21], radius=4, fill=col)
        d.text((cx + 26, y0), lbl, fill=SLATE, font=f)
        cx += int(d.textlength(lbl, font=f)) + 64


def open_ffmpeg_writer(mp4_path: Path) -> tuple[subprocess.Popen[bytes], BinaryIO]:
    """Launch canonical YouTube 1440p30 rawvideo -> H.264 High@L5.1 CFR writer."""
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-vf",
        "setsar=1:1,format=yuv420p",
        "-vsync",
        "cfr",
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-profile:v",
        "high",
        "-level:v",
        "5.1",
        "-crf",
        "18",
        "-maxrate",
        "16M",
        "-bufsize",
        "32M",
        "-g",
        "60",
        "-keyint_min",
        "60",
        "-sc_threshold",
        "0",
        "-bf",
        "2",
        "-flags",
        "+cgop",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    return proc, proc.stdin


def close_ffmpeg_writer(proc: subprocess.Popen[bytes], stdin: BinaryIO) -> None:
    """Flush and assert clean FFmpeg exit."""
    stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed (rc={rc}): {stderr[-800:]}")


class ClipFrameStream:
    """Zero-``-vf`` streaming rawvideo reader for a 2560x1440@30fps MP4 with O(1) RAM."""

    def __init__(
        self,
        mp4_path: Path,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        crop_box: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Configure streaming reader bounds and optional crop box."""
        self.mp4_path = mp4_path
        self.start_sec = max(0.0, float(start_sec))
        self.end_sec = end_sec
        self.crop_box = crop_box
        self._proc: subprocess.Popen[bytes] | None = None
        self._frame_bytes = W * H * 3
        self._cur_idx = -1
        self._cur_img: Image.Image | None = None
        self._eof = False
        self._total_src_frames = 0

    def __enter__(self) -> ClipFrameStream:
        """Spawn FFmpeg rawvideo decoder process for the configured time window."""
        if not self.mp4_path.is_file():
            raise FileNotFoundError(f"Missing source clip: {self.mp4_path}")
        dur = probe_duration_sec(self.mp4_path)
        end = dur if self.end_sec is None else min(dur, float(self.end_sec))
        self._total_src_frames = max(1, int(round((end - self.start_sec) * FPS)))
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-ss",
            f"{self.start_sec:.3f}",
            "-i",
            str(self.mp4_path),
            "-t",
            f"{max(0.1, end - self.start_sec):.3f}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def __exit__(self, *_: object) -> None:
        """Terminate and reap the FFmpeg decoder process cleanly."""
        if self._proc is not None:
            if self._proc.stdout:
                self._proc.stdout.close()
            if self._proc.stderr:
                self._proc.stderr.close()
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def _read_next(self) -> Image.Image | None:
        if self._eof or self._proc is None or self._proc.stdout is None:
            return None
        chunks: list[bytes] = []
        rem = self._frame_bytes
        while rem > 0:
            buf = self._proc.stdout.read(rem)
            if not buf:
                self._eof = True
                return None
            chunks.append(buf)
            rem -= len(buf)
        raw = b"".join(chunks) if len(chunks) > 1 else chunks[0]
        im = Image.frombytes("RGB", (W, H), raw)
        if self.crop_box is not None:
            im = im.crop(self.crop_box)
        self._cur_idx += 1
        self._cur_img = im
        return im

    def frame_at_fraction(self, frac: float) -> Image.Image:
        """Return source frame mapped monotonically at ``frac`` in ``[0, 1]``."""
        target = int(round(clamp01(frac) * (self._total_src_frames - 1)))
        if self._cur_img is None:
            self._read_next()
        while self._cur_idx < target and not self._eof:
            if self._read_next() is None:
                break
        if self._cur_img is None:
            return Image.new("RGB", (W, H), BG_RGB)
        return self._cur_img


def _short_cue_label(action: str) -> str:
    """Shorten a cue action string for compact contact-sheet headers."""
    text = action.strip()
    for prefix in ("OVERTURE_", "INSPECT_"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return text.replace("_", " ")


def _fmt_mmss_tenths(sec: float) -> str:
    mm, ss = divmod(max(0.0, sec), 60.0)
    return f"{int(mm):02d}:{ss:04.1f}"


def compute_act_beat_frames(
    act: dict[str, object],
    extra_cue_fracs: dict[str, tuple[float, ...]] | None = None,
    *,
    fps: int = FPS,
) -> list[tuple[int, str]]:
    """Return beat-synced ``(act_local_frame_idx, label)`` pairs covering every cue in ``act``."""
    nf = max(1, int(act["n_frames"]))  # type: ignore[arg-type]
    act_start = float(act.get("start_sec", 0.0))  # type: ignore[arg-type]
    cues: list[dict[str, object]] = list(act.get("cues", []))  # type: ignore[arg-type]
    if not cues:
        return [(idx, f"f{idx:04d}") for idx in contact_indices(nf)]

    default_multi: dict[str, tuple[float, ...]] = {
        "L1_VESICA_BUILD": (0.35, 0.72, 0.94),
        "L2_CASCADE_BUILD": (0.28, 0.65, 0.94),
        "L3_PAIRS_FIRST": (0.35, 0.88),
        "L3_SYMMETRIC_BANG": (0.18, 0.58, 0.90),
        "BOUNDS_AND_REACH": (0.18, 0.35, 0.41, 0.56, 0.72, 0.92),
    }
    overrides = {**default_multi, **(extra_cue_fracs or {})}

    beats: list[tuple[int, str]] = []
    seen_frames: set[int] = set()
    for cue in cues:
        action = str(cue.get("action", "BEAT"))
        c0 = float(cue["local_start"])  # type: ignore[arg-type]
        c1 = float(cue["local_end"])  # type: ignore[arg-type]
        span = max(0.05, c1 - c0)
        short = _short_cue_label(action)
        if action in overrides:
            fracs = overrides[action]
        elif action == "OVERTURE_KF09_COLLAPSE_AB":
            # Sample both mid-collapse (+0.95s) and settled lone seeds (+2.4s)
            fracs = (min(0.95, 0.95 / span), min(0.96, 2.40 / span))
        elif len(cues) >= 4:
            fracs = (0.56,)
        elif len(cues) == 3:
            fracs = (0.45, 0.88)
        else:
            fracs = (0.35, 0.78)
        for frac in fracs:
            t_local = c0 + span * clamp01(frac)
            fi = min(nf - 1, max(0, int(round(t_local * fps))))
            if fi in seen_frames:
                continue
            seen_frames.add(fi)
            ts = _fmt_mmss_tenths(act_start + fi / fps)
            beats.append((fi, f"{ts} · {short}"))

    beats.sort(key=lambda pair: pair[0])
    return beats


def save_contact_sheet_from_frames(
    frames: list[tuple[str, Image.Image]],
    out_png: Path,
    *,
    cols: int | None = None,
    tile_size: tuple[int, int] = (640, 360),
    header_bar: bool = False,
) -> Path:
    """Save auto-grid labeled contact sheet via Pillow (zero FFmpeg ``-vf``)."""
    n = max(1, len(frames))
    if cols is None:
        if n <= 4:
            cols = 2
        elif n <= 9:
            cols = 3
        else:
            cols = 4
    rows = math.ceil(n / cols)
    tw, th = tile_size
    pad = 12
    hdr_h = 30 if header_bar else 0
    sheet = Image.new(
        "RGB",
        (cols * tw + (cols + 1) * pad, rows * (th + hdr_h) + (rows + 1) * pad),
        BG_RGB,
    )
    sd = ImageDraw.Draw(sheet)
    fn = _load_font(16, bold=True)
    for i, (label, im) in enumerate(frames):
        r, c = divmod(i, cols)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + hdr_h + pad)
        if header_bar:
            sd.text((x0 + 4, y0 + 6), label, fill=GOLD, font=fn)
        thumb = im.resize(
            (tw, th), Image.Resampling.LANCZOS if header_bar else Image.Resampling.BILINEAR
        )
        sheet.paste(thumb, (x0, y0 + hdr_h))
        if header_bar:
            sd.rectangle([x0, y0 + hdr_h, x0 + tw - 1, y0 + hdr_h + th - 1], outline=(38, 52, 78))
        else:
            bw = int(sd.textlength(label, font=fn)) + 20
            sd.rectangle([x0 + 8, y0 + th - 34, x0 + 8 + bw, y0 + th - 8], fill=(8, 12, 20))
            sd.text((x0 + 18, y0 + th - 30), label, fill=GOLD, font=fn)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def build_episode_master_contact_sheet(
    mp4_path: Path,
    timeline_path: Path,
    out_png: Path,
    *,
    extra_cue_fracs: dict[str, tuple[float, ...]] | None = None,
) -> Path:
    """Extract beat-synced key frames across every act in ``mp4_path`` -> 4-col QHD contact PNG."""
    tl = json.loads(timeline_path.read_text(encoding="utf-8"))
    fps = int(tl.get("fps", FPS))
    items: list[tuple[int, str]] = []
    for act in tl.get("acts", []):
        a_start_f = int(round(float(act.get("start_sec", 0.0)) * fps))
        for local_fi, lbl in compute_act_beat_frames(act, extra_cue_fracs=extra_cue_fracs, fps=fps):
            items.append((a_start_f + local_fi, lbl))

    # Extract each frame exactly via ffmpeg fast-seek (-ss before -i) -> raw RGB bytes
    tw, th = 640, 360
    frames: list[tuple[str, Image.Image]] = []
    for global_fi, lbl in items:
        t_sec = global_fi / fps
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-ss",
            f"{t_sec:.3f}",
            "-i",
            str(mp4_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={tw}:{th}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode == 0 and len(res.stdout) == tw * th * 3:
            frames.append((lbl, Image.frombytes("RGB", (tw, th), res.stdout)))
        else:
            frames.append((lbl, Image.new("RGB", (tw, th), BG_RGB)))
    return save_contact_sheet_from_frames(
        frames, out_png, cols=4, tile_size=(tw, th), header_bar=True
    )


def contact_indices(n_frames: int) -> list[int]:
    """Return 6 evenly spaced frame indices for a 3x2 contact sheet."""
    pcts = (0.05, 0.22, 0.40, 0.58, 0.76, 0.94)
    return [min(max(0, n_frames - 1), int(round(p * (n_frames - 1)))) for p in pcts]


def render_act_parallel(
    out_mp4: Path,
    contact_png: Path,
    n_frames: int,
    render_fn: Callable[[tuple[int, int]], bytes],
    init_fn: Callable[[], None] | None = None,
    workers: int | None = None,
) -> None:
    """Render an act in parallel with ``Pool`` straight into H.264 MP4 + 6-frame contact sheet."""
    nw = workers if workers is not None else worker_count(8)
    c_idxs = contact_indices(n_frames)
    c_set = set(c_idxs)
    captured: dict[int, Image.Image] = {}
    tasks = [(fi, n_frames) for fi in range(n_frames)]

    proc, stdin = open_ffmpeg_writer(out_mp4)
    try:
        with mp.Pool(processes=nw, initializer=init_fn) as pool:
            for fi, raw_bytes in enumerate(pool.imap(render_fn, tasks, chunksize=4)):
                stdin.write(raw_bytes)
                if fi in c_set and fi not in captured:
                    captured[fi] = Image.frombytes("RGB", (W, H), raw_bytes)
    finally:
        close_ffmpeg_writer(proc, stdin)

    frames = [(f"f{fi:04d} ({fi / FPS:.1f}s)", captured[fi]) for fi in c_idxs if fi in captured]
    if frames:
        save_contact_sheet_from_frames(frames, contact_png)


def render_clip_act(
    out_mp4: Path,
    contact_png: Path,
    n_frames: int,
    clip_specs: list[dict[str, object]],
    frame_composer: Callable[[int, int, Image.Image], Image.Image],
) -> None:
    """Stream one or more 2560x1440 clips sequentially through ``frame_composer`` into MP4."""
    total_w = sum(float(s.get("weight", 1.0)) for s in clip_specs)
    ranges: list[tuple[int, int, dict[str, object]]] = []
    cursor = 0
    for idx, spec in enumerate(clip_specs):
        if idx == len(clip_specs) - 1:
            end_f = n_frames
        else:
            span = max(1, int(round(n_frames * (float(spec.get("weight", 1.0)) / total_w))))
            end_f = min(n_frames, cursor + span)
        ranges.append((cursor, end_f, spec))
        cursor = end_f

    c_idxs = contact_indices(n_frames)
    c_set = set(c_idxs)
    captured: dict[int, Image.Image] = {}

    proc, stdin = open_ffmpeg_writer(out_mp4)
    try:
        for f0, f1, spec in ranges:
            span = max(1, f1 - f0)
            with ClipFrameStream(
                Path(str(spec["path"])),
                start_sec=float(spec.get("start_sec", 0.0)),
                end_sec=float(spec["end_sec"]) if "end_sec" in spec else None,
                crop_box=spec.get("crop_box"),  # type: ignore[arg-type]
            ) as stream:
                for fi in range(f0, f1):
                    frac = (fi - f0) / max(1, span - 1)
                    src_im = stream.frame_at_fraction(frac)
                    out_im = frame_composer(fi, n_frames, src_im)
                    stdin.write(out_im.tobytes())
                    if fi in c_set and fi not in captured:
                        captured[fi] = out_im.copy()
    finally:
        close_ffmpeg_writer(proc, stdin)

    frames = [(f"f{fi:04d} ({fi / FPS:.1f}s)", captured[fi]) for fi in c_idxs if fi in captured]
    if frames:
        save_contact_sheet_from_frames(frames, contact_png)


def probe_nb_frames(mp4_path: Path) -> int:
    """Return exact packet count of video stream 0 via ``ffprobe``."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(res.stdout.strip())


def probe_duration_sec(mp4_path: Path) -> float:
    """Return duration in seconds of video stream 0 via ``ffprobe``."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(res.stdout.strip())


def segment_is_valid(mp4_path: Path, expected_frames: int) -> bool:
    """Return True if ``mp4_path`` exists and matches ``expected_frames`` exactly."""
    if not mp4_path.is_file() or mp4_path.stat().st_size < 8192:
        return False
    try:
        return probe_nb_frames(mp4_path) == expected_frames
    except (subprocess.CalledProcessError, ValueError):
        return False


def _fmt_chapter(sec: float) -> str:
    total = int(round(sec))
    mm, ss = divmod(total, 60)
    return f"{mm}:{ss:02d}"


def build_series_thumbnail(
    hero_img: Image.Image,
    out_path: Path,
    kicker: str,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int] = GOLD,
) -> Path:
    """Generate a crisp 1280x720 PNG thumbnail strictly under 2 MiB."""
    pw, ph = hero_img.size
    tw, th = 1280, 720
    scale = max(tw / pw, th / ph)
    cw, ch = int(round(tw / scale)), int(round(th / scale))
    ox, oy = max(0, (pw - cw) // 2), max(0, (ph - ch) // 2)
    base = hero_img.crop((ox, oy, ox + cw, oy + ch)).resize((tw, th), Image.Resampling.LANCZOS)

    ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for y in range(420, 596):
        t = (y - 420) / 176.0
        od.line([(0, y), (tw, y)], fill=(5, 7, 12, int(255 * (t**1.2))))
    od.rectangle([0, 596, tw, th], fill=(5, 7, 12, 255))
    od.rectangle([44, 540, 52, 686], fill=(*accent, 255))

    f_kick = _load_font(22, bold=True)
    f_title = _load_font(56, bold=True)
    sz = 56
    while sz > 34 and od.textlength(title, font=f_title) > tw - 120:
        sz -= 2
        f_title = _load_font(sz, bold=True)
    f_sub = _load_font(22, bold=False)

    od.text((74, 534), kicker, fill=(*CYAN, 250), font=f_kick)
    od.text((74, 568), title, fill=(*WHITE, 255), font=f_title)
    od.text((74, 650), subtitle, fill=(*accent, 248), font=f_sub)

    comp = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comp.save(out_path, optimize=True)
    if out_path.stat().st_size >= 2 * 1024 * 1024:
        comp.save(out_path, optimize=True, compress_level=9)
    if out_path.stat().st_size >= 2 * 1024 * 1024:
        q = comp.quantize(colors=256).convert("RGB")
        q.save(out_path, optimize=True, compress_level=9)
    size_bytes = out_path.stat().st_size
    if size_bytes >= 2 * 1024 * 1024:
        raise RuntimeError(f"Thumbnail exceeds 2 MiB: {size_bytes} bytes")
    return out_path


def assemble_episode_master(
    ep_dir: Path,
    slug: str,
    title: str,
    ep_num: int,
    chapter_titles: dict[str, str],
    description_intro: str,
    key_metrics: list[str],
    tags: list[str],
    hero_img: Image.Image,
    thumb_kicker: str,
    thumb_title: str,
    thumb_sub: str,
) -> dict[str, object]:
    """Verify segments, concat master MP4 with audio, write thumbnail and youtube.json."""
    tl_path = ep_dir / "timeline.json"
    tl = json.loads(tl_path.read_text(encoding="utf-8"))
    acts: list[dict[str, object]] = tl["acts"]
    seg_dir = ep_dir / "segments"
    concat_path = seg_dir / "concat_list.txt"
    wav_path = ep_dir / f"{slug}.wav"
    out_mp4 = ep_dir / f"{slug}_1440p.mp4"
    thumb_path = ep_dir / f"{slug}_thumb.png"
    yt_path = ep_dir / "youtube.json"

    lines: list[str] = []
    for act in acts:
        seg_mp4 = seg_dir / str(act["mp4"])
        if not seg_mp4.is_file():
            raise FileNotFoundError(f"Missing segment: {seg_mp4}")
        got = probe_nb_frames(seg_mp4)
        exp = int(act["n_frames"])
        print(f"  {act['id']:28s}: {got:4d}/{exp:4d} frames ({seg_mp4.name})")
        if got != exp:
            raise RuntimeError(f"Frame mismatch for {act['id']}: got {got}, expected {exp}")
        lines.append(f"file '{seg_mp4.name}'")

    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tmp_mp4 = out_mp4.with_name(f".{out_mp4.name}.rendering.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_path),
        "-i",
        str(wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        "setsar=1:1,format=yuv420p",
        "-vsync",
        "cfr",
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-profile:v",
        "high",
        "-level:v",
        "5.1",
        "-crf",
        "18",
        "-maxrate",
        "16M",
        "-bufsize",
        "32M",
        "-g",
        "60",
        "-keyint_min",
        "60",
        "-sc_threshold",
        "0",
        "-bf",
        "2",
        "-flags",
        "+cgop",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if tmp_mp4.is_file():
            tmp_mp4.unlink()
        raise RuntimeError(f"FFmpeg master concat failed:\n{proc.stderr[-1200:]}")
    tmp_mp4.replace(out_mp4)

    build_series_thumbnail(hero_img, thumb_path, thumb_kicker, thumb_title, thumb_sub)

    chapters = [
        f"{_fmt_chapter(float(a['start_sec']))} {chapter_titles.get(str(a['id']), str(a['id']))}"
        for a in acts
    ]
    metrics_block = "\n".join(f"• {m}" for m in key_metrics)
    description = (
        f"{description_intro}\n\n"
        f"GEOMETOR Levels — Master Documentary Series (Episode {ep_num} of 9)\n"
        "• Playlist: https://www.youtube.com/playlist?list=PLfJeqyhODE3s\n\n"
        "Chapters:\n"
        + "\n".join(chapters)
        + "\n\nKey Verified Facts:\n"
        + metrics_block
        + "\n\nhttps://geometor.com"
    )
    yt_data: dict[str, object] = {
        "title": title,
        "channel": "@geometor",
        "categoryId": "27",
        "privacyStatus": "unlisted",
        "episode": ep_num,
        "video_file": out_mp4.name,
        "thumbnail_file": thumb_path.name,
        "files": {
            "wide_1080p_mp4": out_mp4.name,
            "thumbnail": thumb_path.name,
            "thumbnail_16x9_png": thumb_path.name,
        },
        "duration_sec": float(tl["total_duration_sec"]),
        "resolution": "2560x1440",
        "fps": 30,
        "chapters": chapters,
        "tags": tags,
        "description": description,
        "playlist_id": "PLfJeqyhODE3s",
        "status": "master_ready",
    }
    if yt_path.is_file():
        existing = json.loads(yt_path.read_text(encoding="utf-8"))
        for keep_key in ("uploads", "history"):
            if keep_key in existing:
                yt_data[keep_key] = existing[keep_key]
    yt_path.write_text(json.dumps(yt_data, indent=2) + "\n", encoding="utf-8")

    mb = out_mp4.stat().st_size / (1024 * 1024)
    tb = thumb_path.stat().st_size / 1024
    print(
        f"Master ready: {out_mp4.name} ({mb:.2f} MB, {tl['total_duration_sec']}s, "
        f"{tl['total_frames']}f) | thumb {tb:.1f} KB"
    )
    return {
        "mp4": str(out_mp4),
        "mb": round(mb, 2),
        "thumb_kb": round(tb, 1),
        "frames": int(tl["total_frames"]),
        "duration_sec": float(tl["total_duration_sec"]),
    }


def load_act_timing(timeline_path: Path, act_id: str) -> dict[str, object]:
    """Read exact frame count and screen cue offsets for ``act_id`` from ``timeline.json``."""
    tl = json.loads(timeline_path.read_text(encoding="utf-8"))
    for act in tl["acts"]:
        if act["id"] == act_id:
            return act
    raise KeyError(f"Act {act_id!r} not found in {timeline_path}")


def act_progress_global(tl_path: Path, act_idx: int, local_frac: float) -> float:
    """Map local act fraction ``[0, 1]`` into global episode progress bar ``[0, 1]``."""
    tl = json.loads(tl_path.read_text(encoding="utf-8"))
    total = max(1.0, float(tl["total_frames"]))
    prev = sum(float(a["n_frames"]) for a in tl["acts"][:act_idx])
    cur = float(tl["acts"][act_idx]["n_frames"])
    return clamp01((prev + local_frac * cur) / total)


# ---------------------------------------------------------------------------
# Cinema Grammar & Canonical Euclidean Construction Primitives (TV-Legible)
# ---------------------------------------------------------------------------


def draw_fullbleed_plate(
    im: Image.Image,
    plate_img: Image.Image,
    zoom: float = 1.0,
    cx_norm: float = 0.5,
    cy_norm: float = 0.5,
    alpha: float = 1.0,
) -> None:
    """Render an edge-to-edge full-bleed 2560x1440 cover frame with zero borders or chrome."""
    pw, ph = plate_img.size
    z = max(1.0, zoom)
    scale = max(W / pw, H / ph) * z
    cw = min(pw, max(16, int(round(W / scale))))
    ch = min(ph, max(16, int(round(H / scale))))
    ox = max(0, min(pw - cw, int(round(clamp01(cx_norm) * pw - cw / 2.0))))
    oy = max(0, min(ph - ch, int(round(clamp01(cy_norm) * ph - ch / 2.0))))
    crop = plate_img.crop((ox, oy, ox + cw, oy + ch)).resize((W, H), Image.Resampling.BILINEAR)
    a = clamp01(alpha)
    if a <= 0.01:
        return
    if a >= 0.995:
        im.paste(crop, (0, 0))
    else:
        im.paste(Image.blend(im, crop, a), (0, 0))


def draw_ephemeral_title(
    im: Image.Image,
    title: str,
    kicker: str = "",
    alpha: float = 1.0,
) -> None:
    """Draw a minimal upper-left floating title (58 px bold, no bar, no badge, fades cleanly)."""
    a = clamp01(alpha)
    if a <= 0.02:
        return
    ov = Image.new("RGBA", (W, 290), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    # Soft feathered top-left obsidian scrim so title reads crisply over blazing HDR fields
    for yy in range(290):
        fy = max(0.0, 1.0 - yy / 290.0) ** 1.6
        od.line([(0, yy), (W, yy)], fill=(5, 7, 12, int(195 * fy * a)))

    ia = int(255 * a)
    y_title = 74
    if kicker:
        od.text((88, 62), kicker, fill=(*CYAN, ia), font=_load_font(28, bold=True))
        y_title = 104
    od.rectangle([62, y_title + 6, 70, y_title + 64], fill=(*GOLD, ia))
    od.text((88, y_title), title, fill=(*WHITE, ia), font=_load_font(58, bold=True))
    _paste_rgba(im, ov, 0, 0)


def draw_tv_stat_stack(
    im: Image.Image,
    items: list[tuple[str, str, tuple[int, int, int], float]],
    x_anchor: int = 2456,
    y_top: int = 220,
    align: str = "right",
    value_size: int = 112,
    label_size: int = 40,
    gap: int = 62,
) -> None:
    """Draw 1-3 bold TV-legible floating stat rows strictly above ``SAFE_BOTTOM_Y`` (1180 px).

    Each tuple is ``(value_text, short_label_2_to_5_words, accent_rgb, alpha)``.
    No boxes, no borders, no tiny footnote blurbs — only a soft dark gradient scrim for contrast.
    """
    active = [(v, lbl, col, clamp01(al)) for v, lbl, col, al in items if al > 0.02]
    if not active:
        return
    f_val = _load_font(value_size, bold=True)
    f_lbl = _load_font(label_size, bold=True)

    # Measure max text width so the feathered backing scrim fits tightly
    probe = ImageDraw.Draw(im)
    max_w = max(
        max(probe.textlength(v, font=f_val), probe.textlength(lbl, font=f_lbl))
        for v, lbl, _, _ in active
    )
    row_h = value_size + label_size + 14
    total_h = len(active) * row_h + (len(active) - 1) * gap
    y_bot = min(SAFE_BOTTOM_Y - 24, y_top + total_h)
    eff_top = max(84, y_bot - total_h)

    pad_x = 84
    if align == "right":
        sx0 = max(0, int(x_anchor - max_w - pad_x))
        sx1 = W
    else:
        sx0 = 0
        sx1 = min(W, int(x_anchor + max_w + pad_x))

    # Feathered horizontal scrim behind active stats only (never a boxed dashboard card)
    sc_h = min(H, y_bot + 72) - max(0, eff_top - 56)
    sc_y0 = max(0, eff_top - 56)
    sc_w = sx1 - sx0
    max_a = max(al for _, _, _, al in active)
    ov = Image.new("RGBA", (sc_w, sc_h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for lx in range(sc_w):
        u = lx / max(1, sc_w - 1)
        fade = smoothstep(u / 0.45) if align == "right" else smoothstep((1.0 - u) / 0.45)
        od.line([(lx, 0), (lx, sc_h)], fill=(5, 7, 12, int(205 * fade * max_a)))

    cy = eff_top - sc_y0
    for val, lbl, col, al in active:
        ia = int(255 * al)
        vw = od.textlength(val, font=f_val)
        lw = od.textlength(lbl, font=f_lbl)
        if align == "right":
            vx = (x_anchor - sx0) - vw
            lx = (x_anchor - sx0) - lw
        else:
            vx = x_anchor - sx0
            lx = x_anchor - sx0
        od.text((lx, cy), lbl, fill=(*WHITE, int(235 * al)), font=f_lbl)
        od.text((vx, cy + label_size + 8), val, fill=(*col, ia), font=f_val)
        cy += row_h + gap
    _paste_rgba(im, ov, sx0, sc_y0)


def _clip_ray_to_bounds(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    bounds: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Return distance along unit ray ``(ox, oy) + t*(dx, dy)`` to exit ``bounds``."""
    bx0, by0, bx1, by1 = bounds
    ts: list[float] = []
    if abs(dx) > 1e-9:
        ts.append(((bx1 - ox) / dx) if dx > 0 else ((bx0 - ox) / dx))
    if abs(dy) > 1e-9:
        ts.append(((by1 - oy) / dy) if dy > 0 else ((by0 - oy) / dy))
    return max(0.0, min(ts)) if ts else 0.0


def draw_ray_line_stroke(
    d: ImageDraw.ImageDraw,
    p1_px: tuple[float, float],
    p2_px: tuple[float, float],
    progress: float,
    bounds: tuple[float, float, float, float] = (0.0, 0.0, float(W), float(H)),
    color: tuple[int, int, int] = CYAN,
    width: int = 4,
    tip_glow: bool = True,
) -> None:
    """Animate a Euclidean line: light ``P1-P2`` then extend rays in both directions equally."""
    s = smoothstep(progress)
    if s <= 0.005:
        return
    x1, y1 = p1_px
    x2, y2 = p2_px
    vx, vy = x2 - x1, y2 - y1
    seg_len = math.hypot(vx, vy)
    if seg_len < 1e-6:
        return
    ux, uy = vx / seg_len, vy / seg_len

    # First 0.25 of beat lights the span between P1 and P2; remaining 0.75 shoots both rays out
    if s < 0.25:
        u = s / 0.25
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        hx, hy = 0.5 * seg_len * u * ux, 0.5 * seg_len * u * uy
        a_pt = (mx - hx, my - hy)
        b_pt = (mx + hx, my + hy)
    else:
        u = (s - 0.25) / 0.75
        t_back = _clip_ray_to_bounds(x1, y1, -ux, -uy, bounds)
        t_fwd = _clip_ray_to_bounds(x2, y2, ux, uy, bounds)
        a_pt = (x1 - ux * t_back * u, y1 - uy * t_back * u)
        b_pt = (x2 + ux * t_fwd * u, y2 + uy * t_fwd * u)

    d.line([a_pt, b_pt], fill=color, width=width)
    if tip_glow and s < 0.995:
        tr = max(4.0, width * 1.9)
        for tx, ty in (a_pt, b_pt):
            d.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=WHITE)


def draw_ccw_circle_stroke(
    d: ImageDraw.ImageDraw,
    center_px: tuple[float, float],
    radius_pt_px: tuple[float, float],
    progress: float,
    color: tuple[int, int, int] = MAGENTA,
    width: int = 5,
    tip_glow: bool = True,
    steps: int = 180,
) -> None:
    """One-beat CCW circle stroke starting strictly at outer radius defining point ``R``.

    In screen coordinates (y downward), counter-clockwise mathematical rotation decreases angle.
    """
    s = smoothstep(progress)
    if s <= 0.005:
        return
    cx, cy = center_px
    rx, ry = radius_pt_px
    radius = math.hypot(rx - cx, ry - cy)
    if radius < 1.0:
        return
    theta0 = math.atan2(ry - cy, rx - cx)
    sweep = 2.0 * math.pi * s
    n_seg = max(2, int(round(steps * s)))
    pts = [
        (
            cx + radius * math.cos(theta0 - sweep * (i / n_seg)),
            cy + radius * math.sin(theta0 - sweep * (i / n_seg)),
        )
        for i in range(n_seg + 1)
    ]
    d.line(pts, fill=color, width=width, joint="curve")
    if tip_glow and s < 0.995:
        # Mark anchor start R subtly and draw glowing moving stylus tip
        d.ellipse([rx - 5, ry - 5, rx + 5, ry + 5], fill=color)
        tx, ty = pts[-1]
        tr = max(5.0, width * 2.0)
        d.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=WHITE)


# ---------------------------------------------------------------------------
# Pod-Native Closed-GOP Act Encoding, M4A Stream-Copy Mux & Promotion Helpers
# ---------------------------------------------------------------------------


def open_act_video_writer(
    out_mp4: Path,
    w: int,
    h: int,
    fps: int = 30,
) -> tuple[subprocess.Popen[bytes], object]:
    """Open a video-only FFmpeg writer with canonical YouTube closed-GOP encoding."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    level = "5.1" if (w >= 2560 or h >= 1440) else "4.1"
    maxrate = "16M" if level == "5.1" else "10M"
    bufsize = "32M" if level == "5.1" else "20M"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        "setsar=1:1,format=yuv420p",
        "-vsync",
        "cfr",
        "-r",
        str(fps),
        "-video_track_timescale",
        "15360",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-profile:v",
        "high",
        "-level:v",
        level,
        "-crf",
        "18",
        "-maxrate",
        maxrate,
        "-bufsize",
        bufsize,
        "-g",
        "60",
        "-keyint_min",
        "60",
        "-sc_threshold",
        "0",
        "-bf",
        "2",
        "-flags",
        "+cgop",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-an",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    return proc, proc.stdin


def concat_acts_and_mux_audio(
    seg_mp4s: list[Path],
    out_mp4: Path,
    wav_path: Path,
    m4a_path: Path,
) -> None:
    """Losslessly concat closed-GOP act segments and mux M4A (stream-copy) or WAV."""
    missing = [p for p in seg_mp4s if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing act segment(s) for mux: {missing}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    concat_txt = seg_mp4s[0].parent / "concat_list_series.txt"
    concat_txt.write_text(
        "".join(f"file '{p.resolve()}'\n" for p in seg_mp4s),
        encoding="utf-8",
    )
    if wav_path.is_file() and (
        not m4a_path.is_file() or wav_path.stat().st_mtime >= m4a_path.stat().st_mtime
    ):
        audio_path = wav_path
        audio_args = ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"]
    elif m4a_path.is_file():
        audio_path = m4a_path
        audio_args = ["-c:a", "copy"]
    else:
        raise FileNotFoundError(f"Missing episode audio: neither {wav_path} nor {m4a_path} found.")
    tmp_mp4 = out_mp4.with_name(f".{out_mp4.stem}.tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_txt),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        *audio_args,
        "-shortest",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tmp_mp4.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg concat/mux failed: {res.stderr[-800:]}")
    tmp_mp4.replace(out_mp4)


WEBSITE_URL = "https://geometor.github.io/levels/"
OBSERVATIONS_URL = "https://geometor.github.io/levels/observations/"
GITHUB_URL = "https://github.com/geometor/levels"
ISSUES_URL = "https://github.com/geometor/levels/issues"
GEOMETOR_URL = "https://geometor.com"

EPISODE_OBSERVATION_LINKS: dict[int, list[tuple[str, str]]] = {
    1: [
        (
            "01. Combinatorial Explosion & Oort-Cloud Reach",
            f"{OBSERVATIONS_URL}01-combinatorial-explosion-and-oort-reach/",
        ),
        (
            "08. 202-Circle Rosette Law & Coaxial Skeleton",
            f"{OBSERVATIONS_URL}08-rosette-law-and-coaxial-skeleton/",
        ),
    ],
    2: [
        (
            "02. Golden Galaxy & Derivative Sieve",
            f"{OBSERVATIONS_URL}02-golden-galaxy-and-derivative-sieve/",
        ),
        (
            "03. √5-Free First-Birth Theorem (LLL = 0)",
            f"{OBSERVATIONS_URL}03-sqrt5-free-first-birth-theorem/",
        ),
    ],
    3: [
        (
            "04. Monotonic Ladders & Twin k = 14 Wings",
            f"{OBSERVATIONS_URL}04-monotonic-ladders-and-lucas-29-wings/",
        ),
        (
            "05. Universal 13.655° Rooflines & Aerial Nodes",
            f"{OBSERVATIONS_URL}05-universal-rooflines-and-aerial-nodes/",
        ),
    ],
    4: [
        (
            "06. Regular Polygons & Circumscribed One-Level Lag",
            f"{OBSERVATIONS_URL}06-regular-polygons-and-circumscribed-lag/",
        ),
    ],
    5: [
        (
            "07. Exact Flower of Life Reach (17/19 & 16/19)",
            f"{OBSERVATIONS_URL}07-flower-of-life-reach/",
        ),
        (
            "08. 202-Circle Rosette Law & Coaxial Skeleton",
            f"{OBSERVATIONS_URL}08-rosette-law-and-coaxial-skeleton/",
        ),
        (
            "09. Tangency Webs & Descartes K4 Quads",
            f"{OBSERVATIONS_URL}09-tangency-webs-and-descartes-quads/",
        ),
    ],
    6: [
        (
            "10. Algebraic Prime Zoo & Compass-Only Theorem",
            f"{OBSERVATIONS_URL}10-algebraic-prime-zoo-and-compass-theorem/",
        ),
    ],
    7: [
        (
            "11. Rational Spread Triads & Classic Zero Wall",
            f"{OBSERVATIONS_URL}11-rational-spread-triads-and-zero-wall/",
        ),
    ],
    8: [
        (
            "12. Twisted Golden Star, Polar Duality & Living Form",
            f"{OBSERVATIONS_URL}12-twisted-golden-star-and-polar-duality/",
        ),
    ],
    9: [
        (
            "01. Combinatorial Explosion & Oort-Cloud Reach",
            f"{OBSERVATIONS_URL}01-combinatorial-explosion-and-oort-reach/",
        ),
        (
            "02. Golden Galaxy & Derivative Sieve",
            f"{OBSERVATIONS_URL}02-golden-galaxy-and-derivative-sieve/",
        ),
        (
            "04. Monotonic Ladders & Twin k = 14 Wings",
            f"{OBSERVATIONS_URL}04-monotonic-ladders-and-lucas-29-wings/",
        ),
    ],
}


def build_episode_youtube_description(
    ep_num: int,
    description_intro: str,
    chapters: list[str],
    playlist_id: str = "PLfJeqyhODE3s",
) -> str:
    """Build a canonical YouTube description with catalog and GitHub links.

    Args:
        ep_num: One-indexed series episode number (1..9).
        description_intro: Opening summary paragraph for the episode.
        chapters: Formatted ``MM:SS Title`` chapter lines.
        playlist_id: Target YouTube playlist ID.

    Returns:
        Full YouTube video description string.
    """
    obs_lines = [
        f"• {label}: {url}" for label, url in EPISODE_OBSERVATION_LINKS.get(ep_num, [])
    ]
    sections = [
        description_intro.strip(),
        (
            f"GEOMETOR Levels — Master Series (Episode {ep_num} of 9)\n"
            f"• Playlist: https://www.youtube.com/playlist?list={playlist_id}\n"
            f"• Website: {WEBSITE_URL}\n"
            f"• Observations Catalog: {OBSERVATIONS_URL}\n"
            f"• Source & Open Research (GitHub): {GITHUB_URL}\n"
            f"• Discuss & Contribute: {ISSUES_URL}"
        ),
    ]
    if obs_lines:
        sections.append("Companion Data Records:\n" + "\n".join(obs_lines))
    if chapters:
        sections.append("Chapters:\n" + "\n".join(chapters))
    sections.append(GEOMETOR_URL)
    return "\n\n".join(sections)


def apply_series_thumbnail_overlay(
    base: Image.Image,
    ep_num: int,
    title_upper: str,
    subtitle: str,
    *,
    top_scrim_h: int = 240,
    top_scrim_alpha: int = 220,
) -> Image.Image:
    """Composite unified flush-left bar-free series title block over a 1280x720 thumbnail."""
    tw, th = 1280, 720
    rgba = (
        base.resize((tw, th), Image.Resampling.LANCZOS) if base.size != (tw, th) else base
    ).convert("RGBA")
    scrim = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for y in range(top_scrim_h):
        fy = max(0.0, 1.0 - y / float(top_scrim_h)) ** 1.40
        sd.line([(0, y), (tw, y)], fill=(*BG_RGB, int(round(top_scrim_alpha * fy))))
    tx_ov = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx_ov)
    td.text(
        (56, 38),
        f"GEOMETOR LEVELS  ·  EPISODE {ep_num}",
        fill=(*CYAN, 250),
        font=_load_font(22, bold=True),
    )
    td.text(
        (56, 70),
        title_upper,
        fill=(*WHITE, 255),
        font=_load_font(58, bold=True),
    )
    td.text(
        (56, 142),
        subtitle,
        fill=(*GOLD, 250),
        font=_load_font(24, bold=True),
    )
    return Image.alpha_composite(Image.alpha_composite(rgba, scrim), tx_ov).convert("RGB")


def promote_series_package(
    ep_dir: Path,
    slug: str,
    ep_num: int,
    title: str,
    description_intro: str,
    chapters: list[str],
    tags: list[str],
    thumb_img: Image.Image,
    tl: dict[str, object],
    *,
    playlist_id: str = "PLfJeqyhODE3s",
    privacy: str | None = None,
) -> Path:
    """Write ``<slug>_thumb.png`` (< 2 MiB) and update ``youtube.json`` in-place."""
    tw, th = 1280, 720
    if thumb_img.size != (tw, th):
        thumb_img = thumb_img.resize((tw, th), Image.Resampling.LANCZOS)
    thumb_rgb = thumb_img.convert("RGB")
    thumb_png = ep_dir / f"{slug}_thumb.png"
    thumb_rgb.save(thumb_png, optimize=True)
    if thumb_png.stat().st_size >= 2 * 1024 * 1024:
        thumb_rgb.save(thumb_png, optimize=True, compress_level=9)
    if thumb_png.stat().st_size >= 2 * 1024 * 1024:
        for n_col in (256, 128, 64):
            thumb_rgb.quantize(colors=n_col, method=Image.Quantize.MEDIANCUT).save(
                thumb_png, optimize=True, compress_level=9
            )
            if thumb_png.stat().st_size < 2 * 1024 * 1024:
                break
    if thumb_png.stat().st_size >= 2 * 1024 * 1024:
        raise RuntimeError(f"Thumbnail exceeds 2 MiB: {thumb_png.stat().st_size} bytes")

    stale_jpg = ep_dir / f"{slug}_thumb.jpg"
    if stale_jpg.exists():
        stale_jpg.unlink()

    yt_path = ep_dir / "youtube.json"
    yt: dict[str, object] = (
        json.loads(yt_path.read_text(encoding="utf-8")) if yt_path.exists() else {}
    )
    yt["title"] = title
    yt["channel"] = "@geometor"
    yt["categoryId"] = "27"
    yt["privacyStatus"] = privacy if privacy is not None else yt.get("privacyStatus", "public")
    yt["episode"] = ep_num
    yt["video_file"] = f"{slug}_1440p.mp4"
    yt["thumbnail_file"] = thumb_png.name
    yt["files"] = {
        "wide_1080p_mp4": f"{slug}_1440p.mp4",
        "thumbnail": thumb_png.name,
        "thumbnail_16x9_png": thumb_png.name,
    }
    yt["duration_sec"] = round(float(tl["total_duration_sec"]), 3)  # type: ignore[arg-type]
    yt["resolution"] = "2560x1440"
    yt["fps"] = 30
    yt["chapters"] = chapters
    yt["tags"] = tags
    yt["description"] = build_episode_youtube_description(
        ep_num=ep_num,
        description_intro=description_intro,
        chapters=chapters,
        playlist_id=playlist_id,
    )
    yt["playlist_id"] = playlist_id
    yt["status"] = "master_ready"
    yt_path.write_text(json.dumps(yt, indent=2) + "\n", encoding="utf-8")
    print(
        f"Promoted {thumb_png.name} ({thumb_png.stat().st_size / 1024:.1f} KB) "
        f"& updated {yt_path.name} in-place (version={yt.get('version')})"
    )
    return thumb_png
