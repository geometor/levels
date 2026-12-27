"""Shared native 2560x1440 QHD video helpers for GEOMETOR Level 3 film."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from geometor.levels.field_render import _load_font  # noqa: E402

VIDEO_DIR = REPO_ROOT / "videos" / "level3_galaxy"
SEGMENTS_DIR = VIDEO_DIR / "segments"
TIMELINE_PATH = VIDEO_DIR / "timeline.json"
RUNS_DIR = REPO_ROOT / "runs"
WAVE_DIR = RUNS_DIR / "runpod_l3_waves"
SECTIONS_DIR = WAVE_DIR / "sections"
SIGS_PATH = RUNS_DIR / "l3_structures_sigs.npz"
STRUCTURES_PATH = RUNS_DIR / "l3_structures.json"
RANGES_JSON = WAVE_DIR / "progressive_ranges_summary.json"

W, H = 2560, 1440
FPS = 30
ASPECT = W / H

ACT_ORDER = [
    ("genesis", "act_01_genesis.mp4"),
    ("explosion", "act_02_explosion.mp4"),
    ("discernment", "act_03_discernment.mp4"),
    ("golden_galaxy", "act_04_golden_galaxy.mp4"),
    ("range_sweep", "act_05_range_sweep.mp4"),
    ("pencils_and_lucas29", "act_06_pencils_lucas29.mp4"),
    ("cathedral_3d", "act_06b_cathedral_3d.mp4"),
    ("coda", "act_07_coda.mp4"),
]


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
    """Launch clean FFmpeg rawvideo -> H.264 yuv420p CFR 30 fps writer."""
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


def draw_hud(
    draw: ImageDraw.ImageDraw,
    title: str,
    subtitle: str,
    *,
    alpha: float = 1.0,
    accent: tuple[int, int, int] = (255, 209, 102),
) -> None:
    """Draw a minimal, quiet obsidian lower-left context HUD at native 1440p scale."""
    a = int(255 * clamp01(alpha))
    if a < 6:
        return
    f_t = _load_font(34, bold=True)
    f_s = _load_font(24, bold=False)
    tw = max(draw.textlength(title, font=f_t), draw.textlength(subtitle, font=f_s))
    box_r = int(min(W - 48, 84 + tw + 40))
    draw.rectangle([48, H - 154, box_r, H - 44], fill=(5, 7, 12, int(182 * clamp01(alpha))))
    draw.rectangle([48, H - 154, 54, H - 44], fill=(*accent, a))
    draw.text((76, H - 140), title, fill=(248, 249, 250, a), font=f_t)
    draw.text((76, H - 90), subtitle, fill=(*accent, int(235 * clamp01(alpha))), font=f_s)


def save_contact_sheet(
    frames: list[tuple[float, Image.Image]],
    out_path: Path,
    *,
    title: str = "",
) -> None:
    """Save a crisp 3x2 6-frame storyboard contact sheet."""
    tw, th = 640, 360
    pad = 12
    head = 40 if title else 0
    sheet = Image.new("RGB", (3 * tw + 4 * pad, head + 2 * th + 3 * pad), (5, 7, 12))
    draw = ImageDraw.Draw(sheet)
    if title:
        f_h = _load_font(20, bold=True)
        draw.text((sheet.width // 2, 10), title, fill=(248, 249, 250), font=f_h, anchor="mt")
    f_t = _load_font(16, bold=True)
    for idx, (t_s, frm) in enumerate(frames[:6]):
        row, col = divmod(idx, 3)
        px = pad + col * (tw + pad)
        py = head + pad + row * (th + pad)
        sheet.paste(frm.resize((tw, th), Image.Resampling.LANCZOS), (px, py))
        draw.rectangle([px + 10, py + 8, px + 118, py + 34], fill=(5, 7, 12))
        draw.text((px + 18, py + 12), f"t = {t_s:5.1f}s", fill=(255, 209, 102), font=f_t)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
