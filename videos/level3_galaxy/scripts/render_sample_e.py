"""Render Sample E: Close-Up Halo Orbit & 7.761 deg Twisted Star Arm (15s, 1280x720)."""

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

W, H = 1280, 720
FPS = 30
DURATION_S = 15.0
N_FRAMES = int(FPS * DURATION_S)

FIELD_SIZE = 4096
EXT = 7.5
THETA_STAR = math.degrees(math.atan(1.0 / (math.sqrt(3.0) * (((1.0 + math.sqrt(5.0)) / 2.0) ** 3))))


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


def main() -> None:
    """Build 4096x4096 HDR field and stream Sample E halo orbit pan to FFmpeg."""
    t0 = time.perf_counter()
    runs_dir = _REPO / "runs"
    sections_dir = runs_dir / "runpod_l3_waves" / "sections"
    sigs_path = runs_dir / "l3_structures_sigs.npz"
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_e_halo_orbit_pan.mp4"
    contact_path = out_dir / "sample_e_contact.png"

    buf_g = _accumulate_golden_points_rect(
        sections_dir, FIELD_SIZE, FIELD_SIZE, -EXT, EXT, -EXT, EXT
    )
    buf_l, buf_c = _accumulate_structures_rect(
        sigs_path, FIELD_SIZE, FIELD_SIZE, -EXT, EXT, -EXT, EXT
    )
    gold_rgb = _tonemap_rgb(
        buf_g + 0.45 * _gaussian_blur_2d(buf_g, 1.2),
        _GOLD_NEBULA_LUT,
        p_hi=99.85,
        gamma=0.82,
        gain=1.06,
    ).astype(np.float32)
    vl = _norm_log(buf_l, p_hi=99.95, gamma=1.35, gain=0.90)
    vc = _norm_log(buf_c, p_hi=99.95, gamma=1.35, gain=0.90)

    r_ch = np.clip(gold_rgb[:, :, 0] + 0.16 * (215.0 * vc + 16.0 * vl), 0, 255)
    g_ch = np.clip(gold_rgb[:, :, 1] + 0.16 * (188.0 * vl + 28.0 * vc), 0, 255)
    b_ch = np.clip(gold_rgb[:, :, 2] + 0.16 * (228.0 * np.maximum(vl, vc)), 0, 255)
    field_img = Image.fromarray(np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8), mode="RGB")
    print(f"Built {FIELD_SIZE}x{FIELD_SIZE} HDR field in {time.perf_counter() - t0:.1f}s")

    px = (FIELD_SIZE - 1) / (2.0 * EXT)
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

    contact_idx = {10, 95, 180, 265, 355, 440}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(N_FRAMES):
        t_s = fidx / FPS
        if t_s < 5.0:
            # Glide outward from Vesica core along exact 7.761 deg twisted star ray
            u = _smoothstep(t_s / 5.0)
            rad = 3.1 * u
            ang_deg = THETA_STAR
            half_y = 0.75 * ((1.15 / 0.75) ** u)
        else:
            # Slow curved arc around the Peak Golden Halo (r ~ 2.6-3.1, theta 7.76 -> 67.76)
            u = _smoothstep((t_s - 5.0) / 10.0)
            rad = 3.1 - 0.50 * math.sin(u * math.pi)
            ang_deg = THETA_STAR + 60.0 * u
            half_y = 1.15 * ((1.45 / 1.15) ** u)

        ang_rad = math.radians(ang_deg)
        cx = rad * math.cos(ang_rad)
        cy = rad * math.sin(ang_rad)
        half_x = half_y * aspect
        cx = max(-EXT + half_x, min(EXT - half_x, cx))
        cy = max(-EXT + half_y, min(EXT - half_y, cy))

        box = (
            (cx - half_x + EXT) * px,
            (EXT - (cy + half_y)) * px,
            (cx + half_x + EXT) * px,
            (EXT - (cy - half_y)) * px,
        )
        frame = field_img.transform(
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

        # Subtle pulsing cyan guide rays along theta* = 7.761 deg and 67.761 deg
        for deg_g, peak_t in ((THETA_STAR, 3.8), (60.0 + THETA_STAR, 13.5)):
            dist_t = abs(t_s - peak_t)
            if dist_t < 3.5:
                alpha = int(175 * (1.0 - dist_t / 3.5) ** 1.4)
                gr = math.radians(deg_g)
                dx, dy = math.cos(gr), math.sin(gr)
                od.line(
                    [(tx(0.0), ty(0.0)), (tx(8.0 * dx), ty(8.0 * dy))],
                    fill=(76, 201, 240, alpha),
                    width=2,
                )

        # Quiet context HUD lower-left
        od.rectangle([24, H - 84, 610, H - 20], fill=(5, 7, 12, 178))
        od.text(
            (38, H - 74),
            f"r = {rad:4.2f}   ·   θ = {ang_deg:5.2f}°   ·   half-height = {half_y:4.2f}",
            fill=(248, 249, 250, 235),
            font=f_hud,
        )
        od.text(
            (38, H - 44),
            "θ* = arctan(1/(√3·φ³)) ≈ 7.761°  ·  7.44M sections",
            fill=(76, 201, 240, 230),
            font=f_sub,
        )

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
    print(f"Sample E done in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
