"""Shared native 2560x1440 QHD helpers for GEOMETOR Level 3: Hidden Gems."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
DEMOS_DIR = REPO_ROOT / "demos"
GALAXY_SCRIPTS_DIR = REPO_ROOT / "videos" / "level3_galaxy" / "scripts"
for _p in (SRC_DIR, DEMOS_DIR, GALAXY_SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from geometor.levels.field_render import _load_font  # noqa: E402

VIDEO_DIR = REPO_ROOT / "videos" / "level3_hidden_gems"
SEGMENTS_DIR = VIDEO_DIR / "segments"
TIMELINE_PATH = VIDEO_DIR / "timeline.json"
RUNS_DIR = REPO_ROOT / "runs"
WAVE_DIR = RUNS_DIR / "runpod_l3_waves"
SECTIONS_DIR = WAVE_DIR / "sections"
SIGS_PATH = RUNS_DIR / "l3_structures_sigs.npz"
ORBITS_JSONL = WAVE_DIR / "orbit_results.jsonl"
RANGES_JSON = WAVE_DIR / "progressive_ranges_summary.json"

W, H = 2560, 1440
FPS = 30
PHI = (1.0 + math.sqrt(5.0)) / 2.0

ACT_ORDER: list[tuple[str, str]] = [
    ("elevation_proof", "act_00_elevation_proof.mp4"),
    ("tangent_rooflines", "act_01_tangent_rooflines.mp4"),
    ("rooflines_flyin", "act_01b_rooflines_flyin.mp4"),
    ("scale_families", "act_02_scale_families.mp4"),
    ("spreads_pencils", "act_03_spreads_pencils.mp4"),
    ("pentagons", "act_04_pentagons.mp4"),
    ("iconic_circles", "act_05_iconic_circles.mp4"),
    ("descartes_soddy", "act_06_descartes_soddy.mp4"),
    ("mystery_circles", "act_07_mystery_circles.mp4"),
    ("beyond_phi_coda", "act_08_beyond_phi_coda.mp4"),
]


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
    """Save 3x2 contact sheet (1920x720 + padding) directly via Pillow without FFmpeg ``-vf``."""
    tw, th, pad = 640, 360, 12
    sheet = Image.new("RGB", (3 * tw + 4 * pad, 2 * th + 3 * pad), (5, 7, 12))
    sd = ImageDraw.Draw(sheet)
    fn = _load_font(16, bold=True)
    for i, (ts, im) in enumerate(frames[:6]):
        r, c = divmod(i, 3)
        px, py = pad + c * (tw + pad), pad + r * (th + pad)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py))
        sd.rectangle([px + 10, py + 8, px + 118, py + 34], fill=(5, 7, 12))
        sd.text((px + 18, py + 12), f"t = {ts:4.1f}s", fill=(255, 209, 102), font=fn)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def draw_hud(
    od: ImageDraw.ImageDraw,
    title: str,
    subtitle: str,
    *,
    accent: tuple[int, int, int] = (255, 209, 102),
    alpha: float = 1.0,
) -> None:
    """Draw minimal lower-left obsidian HUD at 1440p scale."""
    a = int(255 * clamp01(alpha))
    if a < 8:
        return
    f_t = _load_font(36, bold=True)
    f_s = _load_font(24, bold=False)
    tw = max(od.textlength(title, font=f_t), od.textlength(subtitle, font=f_s))
    r_box = min(W - 48, 84 + int(tw) + 46)
    od.rectangle([48, H - 148, r_box, H - 44], fill=(5, 7, 12, int(196 * clamp01(alpha))))
    od.rectangle([48, H - 148, 54, H - 44], fill=(*accent, a))
    od.text((76, H - 134), title, fill=(248, 249, 250, a), font=f_t)
    od.text((76, H - 84), subtitle, fill=(*accent, int(235 * clamp01(alpha))), font=f_s)


def draw_layer_legend(
    od: ImageDraw.ImageDraw,
    items: list[tuple[tuple[int, int, int], str]],
    alpha: float = 1.0,
    width_px: int = 440,
) -> None:
    """Draw compact top-right swatch legend."""
    a = int(255 * clamp01(alpha))
    if a < 8:
        return
    f_l = _load_font(20, bold=True)
    h_box = 24 + 32 * len(items)
    x0, y0 = W - width_px - 44, 40
    od.rectangle([x0, y0, x0 + width_px, y0 + h_box], fill=(5, 7, 12, int(192 * clamp01(alpha))))
    for i, (col, lbl) in enumerate(items):
        yy = y0 + 14 + i * 32
        od.rectangle([x0 + 16, yy + 4, x0 + 36, yy + 22], fill=(*col, a))
        od.text((x0 + 48, yy), lbl, fill=(235, 240, 248, a), font=f_l)
