"""Shared native 2560x1440 QHD helpers for Making Of GEOMETOR Level 3."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
DEMOS_DIR = REPO_ROOT / "demos"
GALAXY_SCRIPTS_DIR = REPO_ROOT / "videos" / "level3_galaxy" / "scripts"
for _p in (SRC_DIR, DEMOS_DIR, GALAXY_SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from geometor.levels.field_render import _load_font  # noqa: E402

VIDEO_DIR = REPO_ROOT / "videos" / "level3_making_of"
SEGMENTS_DIR = VIDEO_DIR / "segments"
TIMELINE_PATH = VIDEO_DIR / "timeline.json"
PLATES_ROOT = REPO_ROOT / "docsrc" / "_static"
WONDERS_DIR = PLATES_ROOT / "l3_wonders"
RUNS_DIR = REPO_ROOT / "runs"
WAVE_DIR = RUNS_DIR / "runpod_l3_waves"
SECTIONS_DIR = WAVE_DIR / "sections"
SIGS_PATH = RUNS_DIR / "l3_structures_sigs.npz"
ORBITS_JSONL = WAVE_DIR / "orbit_results.jsonl"
RANGES_JSON = WAVE_DIR / "progressive_ranges_summary.json"
APEXES_JSON = WAVE_DIR / "all_tangent_apexes_summary.json"

W, H = 2560, 1440
FPS = 30
PHI = (1.0 + math.sqrt(5.0)) / 2.0

BG_RGB = (5, 7, 12)
PANEL_RGB = (10, 14, 24)
CARD_RGB = (11, 15, 24)
MAGENTA = (255, 77, 255)
VIOLET = (167, 139, 250)
CYAN = (76, 201, 240)
TEAL = (0, 245, 212)
GOLD = (255, 209, 102)
AMBER = (247, 127, 0)
CORAL = (255, 107, 107)
WHITE = (248, 249, 250)
SLATE = (148, 163, 184)
MUTED = (100, 116, 139)

ACT_ORDER: list[tuple[str, str]] = [
    ("the_spark", "act_01_the_spark.mp4"),
    ("why_naive_fails", "act_02_why_naive_fails.mp4"),
    ("symmetry_and_speed", "act_03_symmetry_and_speed.mp4"),
    ("tier_b_provenance", "act_04_tier_b_provenance.mp4"),
    ("cloud_and_storms", "act_05_cloud_and_storms.mp4"),
    ("six_lenses", "act_06_six_lenses.mp4"),
    ("native_vision", "act_07_native_vision.mp4"),
    ("epilogue_reproducibility", "act_08_epilogue.mp4"),
]

_MONO_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_PLATE_CACHE: dict[str, Image.Image] = {}


def load_mono_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load crisp monospace font for code cards with safe fallback."""
    key = (size, bold)
    if key in _MONO_CACHE:
        return _MONO_CACHE[key]
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ]
    )
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
    for path in candidates:
        if Path(path).is_file():
            font = ImageFont.truetype(path, size=size)
            break
    if font is None:
        font = _load_font(size, bold=bold)
    _MONO_CACHE[key] = font
    return font


def load_plate(rel_path: str) -> Image.Image:
    """Load and cache an RGB plate from ``docsrc/_static/``."""
    if rel_path not in _PLATE_CACHE:
        p = PLATES_ROOT / rel_path
        if not p.is_file():
            raise FileNotFoundError(f"Missing plate: {p}")
        _PLATE_CACHE[rel_path] = Image.open(p).convert("RGB")
    return _PLATE_CACHE[rel_path]


def worker_count(cap: int = 8) -> int:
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


def log_lerp(a: float, b: float, u: float) -> float:
    """Logarithmic interpolation between positive scales ``a`` and ``b``."""
    return a * ((b / a) ** u)


def open_ffmpeg_writer(mp4_path: Path) -> tuple[subprocess.Popen[bytes], BinaryIO]:
    """Launch clean FFmpeg rawvideo -> H.264 yuv420p CFR 30 fps writer (zero ``-vf`` filters)."""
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
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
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


def load_act_timing(act_id: str) -> dict[str, object]:
    """Read exact frame count and screen beat offsets for ``act_id`` from ``timeline.json``."""
    tl = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
    for act in tl["acts"]:
        if act["id"] == act_id:
            return act
    raise KeyError(f"Act {act_id!r} not found in {TIMELINE_PATH}")


def cue_window(
    act: dict[str, object],
    action: str,
    default_s: float,
    default_e: float,
) -> tuple[float, float]:
    """Look up ``(local_start, local_end)`` for a named screen cue, with fallback."""
    cues = act.get("cues", [])
    if isinstance(cues, list):
        for cue in cues:
            if isinstance(cue, dict) and str(cue.get("action", "")).upper() == action.upper():
                return float(cue["local_start"]), float(cue["local_end"])
    return default_s, default_e


def contact_indices(n_frames: int) -> set[int]:
    """Return 6 evenly spaced frame indices across ``[0, n_frames)``."""
    if n_frames <= 6:
        return set(range(n_frames))
    return {int(round((k + 0.5) * (n_frames - 1) / 6.0)) for k in range(6)}


def save_contact_sheet_from_frames(
    frames: list[tuple[float, Image.Image]],
    out_png: Path,
) -> Path:
    """Save 3x2 contact sheet directly via Pillow without FFmpeg ``-vf``."""
    tw, th, pad = 640, 360, 12
    sheet = Image.new("RGB", (3 * tw + 4 * pad, 2 * th + 3 * pad), BG_RGB)
    sd = ImageDraw.Draw(sheet)
    fn = _load_font(16, bold=True)
    for i, (ts, im) in enumerate(frames[:6]):
        r, c = divmod(i, 3)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + pad)
        thumb = im.resize((tw, th), Image.Resampling.BILINEAR)
        sheet.paste(thumb, (x0, y0))
        sd.rectangle([x0 + 8, y0 + th - 34, x0 + 132, y0 + th - 8], fill=(8, 12, 20))
        sd.text((x0 + 16, y0 + th - 30), f"t = {ts:5.1f}s", fill=GOLD, font=fn)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def new_canvas() -> Image.Image:
    """Return a clean dark-obsidian QHD RGB canvas with subtle vertical gradient glow."""
    im = Image.new("RGB", (W, H), BG_RGB)
    d = ImageDraw.Draw(im)
    # Subtle faint observatory grid for technical documentary feel
    for gx in range(160, W, 160):
        d.line([(gx, 148), (gx, H - 54)], fill=(12, 17, 28), width=1)
    for gy in range(200, H - 54, 160):
        d.line([(0, gy), (W, gy)], fill=(12, 17, 28), width=1)
    return im


def _paste_rgba(im: Image.Image, ov: Image.Image, x0: int, y0: int) -> None:
    """Alpha-composite a small RGBA patch onto ``im`` at ``(x0, y0)`` without copying 2560x1440."""
    ow, oh = ov.size
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x0 + ow), min(H, y0 + oh)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub_ov = ov.crop((cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0))
    base = im.crop((cx0, cy0, cx1, cy1)).convert("RGBA")
    im.paste(Image.alpha_composite(base, sub_ov).convert("RGB"), (cx0, cy0))


def draw_hud(
    im: Image.Image,
    kicker: str,
    title: str,
    subtitle: str,
    act_tag: str,
    progress: float = 0.0,
    alpha: float = 1.0,
) -> None:
    """Draw consistent obsidian top ribbon and bottom progress bar with safe margins."""
    a = int(255 * clamp01(alpha))
    if a <= 4:
        return
    # Top header band (148 px tall only)
    top = Image.new("RGBA", (W, 148), (0, 0, 0, 0))
    od = ImageDraw.Draw(top)
    od.rectangle([0, 0, W, 146], fill=(6, 9, 16, int(232 * clamp01(alpha))))
    od.line([(0, 146), (W, 146)], fill=(38, 52, 78, int(210 * clamp01(alpha))), width=2)
    od.rectangle([72, 28, 80, 118], fill=(*GOLD, a))

    f_kick = _load_font(20, bold=True)
    f_title = _load_font(42, bold=True)
    f_sub = _load_font(22, bold=False)
    f_tag = _load_font(20, bold=True)

    od.text((100, 26), kicker, fill=(*CYAN, a), font=f_kick)
    od.text((100, 52), title, fill=(*WHITE, a), font=f_title)
    if subtitle:
        od.text((100, 102), subtitle, fill=(*SLATE, a), font=f_sub)

    tw = od.textbbox((0, 0), act_tag, font=f_tag)[2]
    px0 = W - 72 - tw - 36
    od.rounded_rectangle(
        [px0, 48, W - 72, 96],
        radius=10,
        fill=(14, 21, 36, int(235 * clamp01(alpha))),
        outline=(*CYAN, int(165 * clamp01(alpha))),
        width=2,
    )
    od.text((px0 + 18, 60), act_tag, fill=(*GOLD, a), font=f_tag)
    _paste_rgba(im, top, 0, 0)

    # Bottom bar (52 px tall only)
    bot = Image.new("RGBA", (W, 52), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bot)
    bd.rectangle([0, 0, W, 52], fill=(6, 9, 16, int(225 * clamp01(alpha))))
    bd.line([(0, 0), (W, 0)], fill=(30, 42, 66, int(180 * clamp01(alpha))), width=1)
    bd.text(
        (72, 14),
        "GEOMETOR  ·  MAKING OF LEVEL 3  ·  EXACT SYMBOLIC COMPUTING",
        fill=(*MUTED, a),
        font=_load_font(18, bold=True),
    )
    bar_x0, bar_x1 = 980, W - 72
    bd.rectangle([bar_x0, 24, bar_x1, 30], fill=(24, 34, 54, a))
    px = int(bar_x0 + (bar_x1 - bar_x0) * clamp01(progress))
    if px > bar_x0:
        bd.rectangle([bar_x0, 24, px, 30], fill=(*GOLD, a))
    _paste_rgba(im, bot, 0, H - 52)


_TOKEN_RE = re.compile(
    r"(//.*$|#.*$|\"[^\"]*\"|'[^']*'"
    r"|\b(?:for|while|if|else|return|def|const|static|inline|double|int64_t|int32_t|int|try|except)\b"
    r"|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b"
    r"|[A-Za-z_][A-Za-z0-9_]*|.)",
)
_KEYWORDS = {
    "for",
    "while",
    "if",
    "else",
    "return",
    "def",
    "const",
    "static",
    "inline",
    "double",
    "int64_t",
    "int32_t",
    "int",
    "try",
    "except",
}


def draw_code_card(
    im: Image.Image,
    box: tuple[int, int, int, int],
    filename: str,
    lines: list[str],
    highlight_rows: tuple[int, ...] = (),
    reveal_frac: float = 1.0,
    font_size: int = 23,
    alpha: float = 1.0,
) -> None:
    """Draw a crisp dark-obsidian syntax-highlighted code excerpt card."""
    x0, y0, x1, y1 = box
    a = int(255 * clamp01(alpha))
    if a <= 4:
        return
    cw, ch = x1 - x0, y1 - y0
    ov = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    od.rounded_rectangle(
        [0, 0, cw - 1, ch - 1],
        radius=16,
        fill=(9, 13, 22, int(242 * clamp01(alpha))),
        outline=(*CYAN, int(140 * clamp01(alpha))),
        width=2,
    )
    hdr_h = 46
    od.rounded_rectangle(
        [0, 0, cw - 1, hdr_h],
        radius=16,
        fill=(16, 23, 38, int(245 * clamp01(alpha))),
    )
    od.rectangle(
        [0, hdr_h - 16, cw - 1, hdr_h], fill=(16, 23, 38, int(245 * clamp01(alpha)))
    )
    od.line([(0, hdr_h), (cw - 1, hdr_h)], fill=(45, 62, 92, a), width=1)

    for idx_dot, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        cx = 24 + idx_dot * 22
        cy = hdr_h // 2
        od.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(*col, a))

    f_hdr = load_mono_font(19, bold=True)
    od.text((100, 12), filename, fill=(*SLATE, a), font=f_hdr)

    f_code = load_mono_font(font_size, bold=False)
    f_lnum = load_mono_font(max(16, font_size - 4), bold=False)
    line_h = int(font_size * 1.48)
    n_vis = max(0, min(len(lines), int(math.ceil(len(lines) * clamp01(reveal_frac)))))
    tx_base = 68
    ty_base = hdr_h + 22

    for i in range(n_vis):
        ly = ty_base + i * line_h
        if ly + line_h > ch - 8:
            break
        if i in highlight_rows:
            od.rectangle(
                [8, ly - 3, cw - 8, ly + line_h - 5],
                fill=(255, 209, 102, int(36 * clamp01(alpha))),
            )
            od.rectangle([8, ly - 3, 14, ly + line_h - 5], fill=(*GOLD, a))
        od.text((20, ly + 2), f"{i + 1:2d}", fill=(*MUTED, a), font=f_lnum)

        cx = tx_base
        raw = lines[i]
        for tok in _TOKEN_RE.findall(raw):
            if tok.startswith(("//", "#")):
                col = (124, 139, 161)
            elif tok.startswith(('"', "'")):
                col = TEAL
            elif tok in _KEYWORDS:
                col = VIOLET
            elif tok[0].isdigit():
                col = GOLD
            else:
                col = (230, 237, 243)
            od.text((cx, ly), tok, fill=(*col, a), font=f_code)
            cx += od.textlength(tok, font=f_code)
            if cx > cw - 18:
                break

    _paste_rgba(im, ov, x0, y0)


def draw_stat_card(
    im: Image.Image,
    box: tuple[int, int, int, int],
    label: str,
    value: str,
    detail: str = "",
    accent_rgb: tuple[int, int, int] = GOLD,
    value_size: int = 44,
    alpha: float = 1.0,
) -> None:
    """Draw a clean dark-obsidian KPI callout card."""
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
        outline=(*accent_rgb, int(155 * clamp01(alpha))),
        width=2,
    )
    od.rectangle([18, 0, 118, 5], fill=(*accent_rgb, a))
    od.text((24, 16), label, fill=(*SLATE, a), font=_load_font(18, bold=True))
    od.text((24, 44), value, fill=(*accent_rgb, a), font=_load_font(value_size, bold=True))
    if detail:
        od.text(
            (24, ch - 34),
            detail,
            fill=(*WHITE, int(215 * clamp01(alpha))),
            font=_load_font(19),
        )
    _paste_rgba(im, ov, x0, y0)


def draw_plate_framed(
    im: Image.Image,
    plate_img: Image.Image,
    box: tuple[int, int, int, int],
    zoom: float = 1.0,
    pan_xy: tuple[float, float] = (0.0, 0.0),
    caption: str = "",
    border_rgb: tuple[int, int, int] = CYAN,
    mode: str = "fit",
    alpha: float = 1.0,
) -> None:
    """Draw a framed high-resolution PNG plate with optional subtle zoom/pan and caption."""
    x0, y0, x1, y1 = box
    cap_h = 44 if caption else 0
    bw, bh = max(16, x1 - x0 - 8), max(16, y1 - y0 - 8 - cap_h)
    pw, ph = plate_img.size

    if mode == "cover":
        scale = max(bw / pw, bh / ph) * max(1.0, zoom)
        cw = int(round(bw / scale))
        ch = int(round(bh / scale))
        max_ox = max(0, pw - cw)
        max_oy = max(0, ph - ch)
        ox = max(0, min(max_ox, int(round(max_ox * 0.5 + pan_xy[0] * max_ox * 0.5))))
        oy = max(0, min(max_oy, int(round(max_oy * 0.5 + pan_xy[1] * max_oy * 0.5))))
        crop = plate_img.crop((ox, oy, ox + cw, oy + ch)).resize(
            (bw, bh), Image.Resampling.BILINEAR
        )
        px, py = x0 + 4, y0 + 4
    else:
        scale = min(bw / pw, bh / ph)
        nw = max(1, int(round(pw * scale)))
        nh = max(1, int(round(ph * scale)))
        if zoom > 1.001:
            cw = max(1, int(round(pw / zoom)))
            ch = max(1, int(round(ph / zoom)))
            ox = max(0, min(pw - cw, int(round((pw - cw) * 0.5 + pan_xy[0] * (pw - cw) * 0.5))))
            oy = max(0, min(ph - ch, int(round((ph - ch) * 0.5 + pan_xy[1] * (ph - ch) * 0.5))))
            src = plate_img.crop((ox, oy, ox + cw, oy + ch))
        else:
            src = plate_img
        crop = src.resize((nw, nh), Image.Resampling.BILINEAR)
        px = x0 + 4 + (bw - nw) // 2
        py = y0 + 4 + (bh - nh) // 2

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
            f_cap = _load_font(20, bold=False)
            d.text((x0 + 18, y1 - cap_h + 10), caption, fill=SLATE, font=f_cap)
    else:
        base = im.crop((x0, y0, x1 + 1, y1 + 1))
        d = ImageDraw.Draw(base)
        d.rounded_rectangle(
            [0, 0, x1 - x0, y1 - y0], radius=14, fill=(7, 10, 17), outline=border_rgb, width=2
        )
        base.paste(crop, (px - x0, py - y0))
        if caption:
            d.rectangle([2, y1 - y0 - cap_h, x1 - x0 - 2, y1 - y0 - 2], fill=(10, 14, 24))
            d.line(
                [(2, y1 - y0 - cap_h), (x1 - x0 - 2, y1 - y0 - cap_h)],
                fill=(36, 48, 72),
                width=1,
            )
            f_cap = _load_font(20, bold=False)
            d.text((18, y1 - y0 - cap_h + 10), caption, fill=SLATE, font=f_cap)
        im.paste(Image.blend(im.crop((x0, y0, x1 + 1, y1 + 1)), base, a), (x0, y0))
