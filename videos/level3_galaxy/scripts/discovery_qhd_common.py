"""Shared QHD 2560x1440 helpers for the 4 Level 2 -> Level 3 discovery vignettes."""

from __future__ import annotations

import math
import subprocess
import sys
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
DEMOS_DIR = REPO_ROOT / "demos"
for _p in (SRC_DIR, DEMOS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import export_l3_discoveries_svgs as disc  # noqa: E402
from geometor.levels.field_render import _load_font  # noqa: E402

W, H = 2560, 1440
FPS = 30
PHI = (1.0 + math.sqrt(5.0)) / 2.0
SAMPLES_DIR = REPO_ROOT / "videos" / "level3_galaxy" / "samples"
_SEED_IDS = {"A", "B"}


def clamp01(x: float) -> float:
    """Clamp scalar into ``[0, 1]``."""
    return max(0.0, min(1.0, x))


def smoothstep(t: float) -> float:
    """Cubic Hermite smoothstep easing."""
    x = clamp01(t)
    return x * x * (3.0 - 2.0 * x)


def log_lerp(a: float, b: float, u: float) -> float:
    """Logarithmic interpolation between positive values ``a`` and ``b``."""
    return a * ((b / a) ** u)


def draw_hud(
    od: ImageDraw.ImageDraw,
    title: str,
    subtitle: str,
    *,
    accent: tuple[int, int, int] = (255, 209, 102),
    alpha: float = 1.0,
) -> None:
    """Draw a minimal lower-left obsidian context HUD at 1440p scale."""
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
) -> None:
    """Draw a compact top-right swatch legend for ancestor DAG layers."""
    a = int(255 * clamp01(alpha))
    if a < 8:
        return
    f_l = _load_font(20, bold=True)
    w_box = 420
    h_box = 24 + 32 * len(items)
    x0, y0 = W - w_box - 44, 40
    od.rectangle([x0, y0, x0 + w_box, y0 + h_box], fill=(5, 7, 12, int(192 * clamp01(alpha))))
    for i, (col, lbl) in enumerate(items):
        yy = y0 + 14 + i * 32
        od.rectangle([x0 + 16, yy + 4, x0 + 36, yy + 22], fill=(*col, a))
        od.text((x0 + 48, yy), lbl, fill=(235, 240, 248, a), font=f_l)


def draw_ext_line(
    od: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    tx: Callable[[float], float],
    ty: Callable[[float], float],
    rgba: tuple[int, int, int, int],
    width: int = 2,
    span: float = 28.0,
) -> None:
    """Draw an infinite line through ``p1, p2`` extended by ``span`` world units."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    nm = math.hypot(dx, dy)
    if nm < 1e-12:
        return
    ux, uy = dx / nm, dy / nm
    mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
    od.line(
        [(tx(mx - ux * span), ty(my - uy * span)), (tx(mx + ux * span), ty(my + uy * span))],
        fill=rgba,
        width=width,
    )


def draw_l1_vesica(
    od: ImageDraw.ImageDraw,
    tx: Callable[[float], float],
    ty: Callable[[float], float],
    scale: float,
    *,
    alpha: float = 1.0,
    show_labels: bool = True,
) -> None:
    """Draw the Level-1 magenta Vesica circles and seeds ``A, B``."""
    a = clamp01(alpha)
    if a <= 0.01:
        return
    rp = 1.0 * scale
    for gx in (-0.5, 0.5):
        cx, cy = tx(gx), ty(0.0)
        od.ellipse(
            [cx - rp, cy - rp, cx + rp, cy + rp],
            outline=(255, 77, 255, int(210 * a)),
            width=3,
        )
    f_lbl = _load_font(22, bold=True)
    for gx, pid in ((-0.5, "A"), (0.5, "B")):
        sx, sy = tx(gx), ty(0.0)
        od.ellipse([sx - 7, sy - 7, sx + 7, sy + 7], fill=(255, 77, 255, int(255 * a)))
        if show_labels:
            od.text(
                (sx, sy + 18),
                pid,
                fill=(255, 122, 255, int(250 * a)),
                font=f_lbl,
                anchor="mt",
                stroke_width=3,
                stroke_fill=(5, 7, 12, int(225 * a)),
            )


def draw_ancestor_dag_layers(
    ctx: dict[str, object],
    od: ImageDraw.ImageDraw,
    l2_seeds: set[str],
    l3_lids: list[int],
    tx: Callable[[float], float],
    ty: Callable[[float], float],
    scale: float,
    *,
    a_l1: float = 1.0,
    a_l2: float = 1.0,
    a_l3: float = 1.0,
    cx_w: float = 0.0,
    cy_w: float = 0.0,
    max_label_dist: float = 4.5,
) -> tuple[int, int, int]:
    """Animate Layers 1-3 of the full recursive ancestor DAG back to seeds A, B."""
    l2_xy: dict[str, tuple[float, float]] = ctx["l2_xy"]  # type: ignore[assignment]
    l2_lines: dict[str, tuple[tuple[float, float], tuple[float, float]]] = (
        ctx["l2_lines_xy"]  # type: ignore[assignment]
    )
    l2_circs: dict[str, tuple[float, float, float]] = ctx["l2_circs_xy"]  # type: ignore[assignment]
    lsigs: np.ndarray = ctx["lsigs"]  # type: ignore[assignment]

    anc_pts, anc_lines, anc_circs = disc._trace_l2_ancestors(ctx, l2_seeds)

    # Layer 2: Violet recursive Level-2 circles & lines
    if a_l2 > 0.02:
        ca = int(95 * clamp01(a_l2))
        la = int(90 * clamp01(a_l2))
        for cid_l2 in sorted(anc_circs):
            if cid_l2 in {"( A B )", "( B A )"}:
                continue
            ccx, ccy, cr = l2_circs[cid_l2]
            rp = cr * scale
            if 3.0 < rp < 16000.0:
                sx, sy = tx(ccx), ty(ccy)
                od.ellipse([sx - rp, sy - rp, sx + rp, sy + rp], outline=(139, 92, 246, ca), width=2)  # noqa: E501
        for lid_l2 in sorted(anc_lines):
            p1, p2 = l2_lines[lid_l2]
            draw_ext_line(od, p1, p2, tx, ty, (167, 139, 250, la), width=2, span=22.0)

    # Layer 1: Magenta Level-1 Vesica
    draw_l1_vesica(od, tx, ty, scale, alpha=a_l1, show_labels=True)

    # Layer 3: Minimal Level-3 cutting lines (teal/cyan)
    if a_l3 > 0.02 and l3_lids:
        n_l = len(l3_lids)
        for idx, lid in enumerate(l3_lids):
            lp = clamp01(a_l3 * n_l - idx * 0.65)
            if lp <= 0.02:
                continue
            a_v, b_v, c_v = float(lsigs[lid, 0]), float(lsigs[lid, 1]), float(lsigs[lid, 2])
            n2 = a_v * a_v + b_v * b_v
            if n2 < 1e-30:
                continue
            nm = math.sqrt(n2)
            p0 = (-a_v * c_v / n2, -b_v * c_v / n2)
            p1 = (p0[0] - b_v / nm, p0[1] + a_v / nm)
            draw_ext_line(od, p0, p1, tx, ty, (0, 245, 212, int(195 * lp)), width=3, span=14.0 * lp)

    # Layer 2 dots & labels
    if a_l2 > 0.02:
        f_pt = _load_font(22, bold=True)
        pa = clamp01(a_l2)
        for pid in sorted(anc_pts):
            px, py = l2_xy[pid]
            sx, sy = tx(px), ty(py)
            if -30 <= sx <= W + 30 and -30 <= sy <= H + 30:
                is_direct = pid in l2_seeds
                is_seed = pid in _SEED_IDS
                if is_seed:
                    continue
                col = (196, 181, 253) if is_direct else (124, 58, 237)
                rr = 8.0 if is_direct else 4.5
                od.ellipse(
                    [sx - rr, sy - rr, sx + rr, sy + rr],
                    fill=(*col, int(250 * pa)),
                    outline=(5, 7, 12, int(240 * pa)),
                    width=2,
                )
                if is_direct and math.hypot(px - cx_w, py - cy_w) <= max_label_dist:
                    ox = -38.0 if pid == "K4" else 12.0
                    oy = -10.0
                    od.text(
                        (sx + ox, sy + oy),
                        pid,
                        fill=(196, 181, 253, int(250 * pa)),
                        font=f_pt,
                        anchor="lm",
                        stroke_width=3,
                        stroke_fill=(5, 7, 12, int(235 * pa)),
                    )

    return len(anc_pts), len(anc_lines), len(anc_circs)


def synth_harmonic_audio(
    wav_path: Path,
    duration_s: float,
    root_hz: float,
    chimes: list[tuple[float, float, float]],
) -> None:
    """Synthesize warm 48 kHz stereo harmonic drone + crystalline chimes."""
    sr = 48000
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    breath = 0.78 + 0.22 * np.sin(2.0 * math.pi * 0.08 * t)
    left = (
        0.22 * np.sin(2.0 * math.pi * root_hz * t)
        + 0.14 * np.sin(2.0 * math.pi * (root_hz * 1.5) * t)
        + 0.07 * np.sin(2.0 * math.pi * (root_hz * 1.5 * PHI) * t)
    ) * breath
    right = (
        0.22 * np.sin(2.0 * math.pi * (root_hz * 1.001) * t)
        + 0.14 * np.sin(2.0 * math.pi * (root_hz * 1.501) * t)
        + 0.07 * np.sin(2.0 * math.pi * (root_hz * 1.5 * PHI * 1.0012) * t)
    ) * breath
    for idx, (tc, freq, amp) in enumerate(chimes):
        i0 = int(tc * sr)
        if i0 >= n:
            continue
        dt = t[i0:] - tc
        env = (1.0 - np.exp(-dt * 42.0)) * np.exp(-dt / 1.8)
        tone = amp * env * (
            np.sin(2.0 * math.pi * freq * dt) + 0.28 * np.sin(2.0 * math.pi * 2.0 * freq * dt)
        )
        pan = 0.25 + 0.5 * ((idx % 5) / 4.0)
        left[i0:] += tone * math.sqrt(1.0 - pan)
        right[i0:] += tone * math.sqrt(pan)
    fi, fo = int(1.0 * sr), int(2.2 * sr)
    em = np.ones(n)
    em[:fi] = np.sin(np.linspace(0.0, math.pi * 0.5, fi)) ** 2
    em[-fo:] = np.cos(np.linspace(0.0, math.pi * 0.5, fo)) ** 2
    left *= em
    right *= em
    pk = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    g = (10.0 ** (-3.0 / 20.0)) / pk
    pcm = np.clip(
        np.stack([left * g, right * g], axis=-1) * 32767.0, -32768, 32767
    ).astype(np.int16)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def encode_frames_with_audio(
    mp4_path: Path,
    wav_path: Path,
    contact_path: Path,
    frames_iter: Callable[[], object],
    n_frames: int,
    contact_idxs: set[int],
) -> None:
    """Stream raw RGB24 frames cleanly into H.264/AAC MP4 + 6-frame contact sheet."""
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
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    c_frames: list[tuple[float, Image.Image]] = []
    for fidx, raw in enumerate(frames_iter()):  # type: ignore[arg-type]
        proc.stdin.write(raw)
        if fidx in contact_idxs:
            c_frames.append((fidx / FPS, Image.frombytes("RGB", (W, H), raw)))
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg failed on {mp4_path.name}: {err[-600:]}")

    tw, th, pad = 640, 360, 12
    sheet = Image.new("RGB", (3 * tw + 4 * pad, 2 * th + 3 * pad), (5, 7, 12))
    sd = ImageDraw.Draw(sheet)
    fn = _load_font(16, bold=True)
    for i, (ts, im) in enumerate(c_frames[:6]):
        r, c = divmod(i, 3)
        px, py = pad + c * (tw + pad), pad + r * (th + pad)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (px, py))
        sd.rectangle([px + 10, py + 8, px + 118, py + 34], fill=(5, 7, 12))
        sd.text((px + 18, py + 12), f"t = {ts:4.1f}s", fill=(255, 209, 102), font=fn)
    sheet.save(contact_path)
    assert n_frames > 0
