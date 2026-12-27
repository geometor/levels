"""Render Sample D: Close-Up Galactic Lateral Pan along y=sqrt(3)/(2*phi) (18s, 1280x720)."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels.field_render import (  # noqa: E402
    _GOLD_NEBULA_LUT,
    _accumulate_golden_points_rect,
    _accumulate_structures_rect,
    _gaussian_blur_2d,
    _load_font,
    _norm_log,
    _tonemap_rgb,
)
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

W, H = 1280, 720
FPS = 30
DURATION_S = 18.0
N_FRAMES = int(FPS * DURATION_S)

STRIP_W, STRIP_H = 6400, 1600
X_MIN, X_MAX = -4.5, 33.5
Y_MIN, Y_MAX = -4.2, 5.3


def _smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, t))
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


def _draw_arch(
    draw: ImageDraw.ImageDraw,
    sx0: float,
    sx1: float,
    base_y: float,
    color: tuple[int, int, int, int],
    width: int,
) -> None:
    r = (sx1 - sx0) / 2.0
    if r < 1.5 or sx1 < -500 or sx0 > W + 500:
        return
    cx = (sx0 + sx1) / 2.0
    pts = [
        (cx + r * math.cos(math.pi - k * math.pi / 48.0), base_y - r * math.sin(k * math.pi / 48.0))
        for k in range(49)
    ]
    draw.line(pts, fill=color, width=width, joint="curve")


def main() -> None:
    """Build panoramic HDR strip and stream Sample D lateral pan to FFmpeg."""
    t0 = time.perf_counter()
    runs_dir = _REPO / "runs"
    sections_dir = runs_dir / "runpod_l3_waves" / "sections"
    sigs_path = runs_dir / "l3_structures_sigs.npz"
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_d_galactic_pan.mp4"
    contact_path = out_dir / "sample_d_contact.png"

    # Load exact orbit 3265 expanding k=14 wing coordinates
    with np.load(sections_dir / "orbit_3265.npz") as dat:
        _, _, longs, _ = extract_progressive_ranges_from_triples(
            dat["triples"], dat["pt_s"], min_segments=3, top_min_segments=14
        )
        exp_pts = next(item for item in longs if item["direction"] == "expanding")["point_indices"]
        assert isinstance(exp_pts, list)
        exp_x = [float(dat["pt_x"][i]) for i in exp_pts]
        y0 = float(dat["pt_y"][exp_pts[0]])

    # Build golden field + whisper-subtle structure caustic underlayer
    buf_g = _accumulate_golden_points_rect(
        sections_dir, STRIP_H, STRIP_W, X_MIN, X_MAX, Y_MIN, Y_MAX
    )
    buf_l, buf_c = _accumulate_structures_rect(
        sigs_path, STRIP_H, STRIP_W, X_MIN, X_MAX, Y_MIN, Y_MAX
    )
    gold_rgb = _tonemap_rgb(
        buf_g + 0.45 * _gaussian_blur_2d(buf_g, 1.15),
        _GOLD_NEBULA_LUT,
        p_hi=99.85,
        gamma=0.82,
        gain=1.06,
    ).astype(np.float32)
    vl = _norm_log(buf_l, p_hi=99.95, gamma=1.35, gain=0.90)
    vc = _norm_log(buf_c, p_hi=99.95, gamma=1.35, gain=0.90)

    # Blend 18% structure caustic underlayer beneath molten gold
    r_ch = np.clip(gold_rgb[:, :, 0] + 0.18 * (215.0 * vc + 16.0 * vl), 0, 255)
    g_ch = np.clip(gold_rgb[:, :, 1] + 0.18 * (188.0 * vl + 28.0 * vc), 0, 255)
    b_ch = np.clip(gold_rgb[:, :, 2] + 0.18 * (228.0 * np.maximum(vl, vc)), 0, 255)
    strip = Image.fromarray(np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8), mode="RGB")
    print(f"Built {STRIP_W}x{STRIP_H} HDR strip in {time.perf_counter() - t0:.1f}s")

    px_x = (STRIP_W - 1) / (X_MAX - X_MIN)
    px_y = (STRIP_H - 1) / (Y_MAX - Y_MIN)
    aspect = W / H
    f_hud = _load_font(18, bold=True)
    f_sub = _load_font(14)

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

    contact_idx = {10, 110, 210, 310, 420, 530}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(N_FRAMES):
        t_s = fidx / FPS
        if t_s < 4.0:
            u = _smoothstep(t_s / 4.0)
            cx = -1.4 + (0.8 - (-1.4)) * u
            cy = 0.0 + (y0 - 0.0) * u
            half_y = 0.85 * ((1.05 / 0.85) ** u)
        elif t_s < 12.0:
            u = (t_s - 4.0) / 8.0
            eu = 0.35 * u + 0.65 * _smoothstep(u)
            cx = 0.8 + (13.5 - 0.8) * eu
            cy = y0 + (0.75 - y0) * eu
            half_y = 1.05 * ((1.95 / 1.05) ** eu)
        else:
            u = _smoothstep((t_s - 12.0) / 6.0)
            cx = 13.5 + (20.8 - 13.5) * u
            cy = 0.75 + (1.65 - 0.75) * u
            half_y = 1.95 * ((4.2 / 1.95) ** u)

        half_x = half_y * aspect
        # Clamp strictly inside strip bounds
        cx = max(X_MIN + half_x, min(X_MAX - half_x, cx))
        cy = max(Y_MIN + half_y, min(Y_MAX - half_y, cy))

        box = (
            (cx - half_x - X_MIN) * px_x,
            (Y_MAX - (cy + half_y)) * px_y,
            (cx + half_x - X_MIN) * px_x,
            (Y_MAX - (cy - half_y)) * px_y,
        )
        frame = strip.transform(
            (W, H), Image.Transform.EXTENT, box, resample=Image.Resampling.BICUBIC
        )
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        scale_x = W / (2.0 * half_x)
        scale_y = H / (2.0 * half_y)

        def tx(xw: float) -> float:
            return (xw - (cx - half_x)) * scale_x

        def ty(yw: float) -> float:
            return (cy + half_y - yw) * scale_y

        # Subtle k=14 expanding wing arches awaken after t = 11.2s
        a_arch = _smoothstep((t_s - 11.2) / 1.8)
        if a_arch > 0.01:
            sy0 = ty(y0)
            for m in range(len(exp_x) - 1):
                sx0, sx1 = tx(exp_x[m]), tx(exp_x[m + 1])
                base_c = (255, 209, 102) if m % 2 == 0 else (247, 127, 0)
                col = (base_c[0], base_c[1], base_c[2], int(215 * a_arch))
                _draw_arch(od, sx0, sx1, sy0, col, width=2)
                od.line([(sx0, sy0), (sx1, sy0)], fill=col, width=3)

        # Quiet context HUD lower-left
        od.rectangle([24, H - 84, 590, H - 20], fill=(5, 7, 12, 178))
        od.text(
            (38, H - 74),
            f"x = {cx:5.2f}   ·   half-height = {half_y:4.2f}",
            fill=(248, 249, 250, 235),
            font=f_hud,
        )
        phase = (
            "Vesica Core · Close-Up Entry"
            if t_s < 4.0
            else (
                "Lateral Pan Across Peak Golden Halo"
                if t_s < 11.5
                else "Orbit 3265 · k = 14 Ladder Emerging"
            )
        )
        od.text((38, H - 44), phase, fill=(255, 209, 102, 230), font=f_sub)

        comp = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")
        if fidx in contact_idx:
            contact_frames.append((t_s, comp.copy()))
        proc.stdin.write(comp.tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed (rc={rc}): {stderr[-500:]}")

    _save_contact_sheet(contact_frames, contact_path)
    print(f"Sample D done in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
