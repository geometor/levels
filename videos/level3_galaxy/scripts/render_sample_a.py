"""Render Sample A: Galactic Pull-Out (12s, 360 frames, 1280x720 @ 30fps HDR mipmaps)."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels.field_render import (  # noqa: E402
    _GOLD_NEBULA_LUT,
    _accumulate_golden_points,
    _gaussian_blur_2d,
    _load_font,
    _tonemap_rgb,
)

W, H = 1280, 720
FPS = 30
DURATION_S = 12.0
N_FRAMES = int(FPS * DURATION_S)
MIP_EXTS = (3.4, 8.2, 20.0, 52.0)
MIP_SIZE = 2048


def _smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def _crop_mip(img: Image.Image, ext: float, half_x: float, half_y: float) -> Image.Image:
    """Crop a 16:9 centered viewport from a square mipmap image."""
    s = img.width
    px_per_unit = s / (2.0 * ext)
    cx = s / 2.0
    cy = s / 2.0
    box = (cx - half_x * px_per_unit, cy - half_y * px_per_unit,
           cx + half_x * px_per_unit, cy + half_y * px_per_unit)
    return img.transform(
        (W, H),
        Image.Transform.EXTENT,
        box,
        resample=Image.Resampling.BICUBIC,
    )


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
    """Build HDR mipmap pyramid and stream Sample A directly to FFmpeg."""
    t0 = time.perf_counter()
    sections_dir = _REPO / "runs" / "runpod_l3_waves" / "sections"
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_a_galactic_pullout.mp4"
    contact_path = out_dir / "sample_a_contact.png"

    mips: list[Image.Image] = []
    for ext in MIP_EXTS:
        buf = _accumulate_golden_points(sections_dir, MIP_SIZE, ext)
        bloom = _gaussian_blur_2d(buf, 1.15)
        rgb = _tonemap_rgb(buf + 0.45 * bloom, _GOLD_NEBULA_LUT, p_hi=99.85, gamma=0.82, gain=1.06)
        mips.append(Image.fromarray(rgb, mode="RGB"))
        print(f"Built mip ext={ext:.1f} ({time.perf_counter() - t0:.1f}s)")

    r_start, r_end = 0.72, 22.0  # half_y (so half_x = 1.28 -> 39.1)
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

    contact_times = {0, 72, 144, 216, 288, 359}
    contact_frames: list[tuple[float, Image.Image]] = []
    aspect = W / H

    for fidx in range(N_FRAMES):
        u = fidx / (N_FRAMES - 1)
        # Gentle ease-in-out with long slow middle cruise
        eu = 0.25 * u + 0.75 * _smoothstep(u)
        half_y = r_start * ((r_end / r_start) ** eu)
        half_x = half_y * aspect

        # Pick mip layer pair and cross-blend smoothly before touching lower mip edge
        log_exts = [math.log(e * 0.72) for e in MIP_EXTS]
        lx = math.log(half_x)
        if lx <= log_exts[0]:
            frame = _crop_mip(mips[0], MIP_EXTS[0], half_x, half_y)
        elif lx >= log_exts[-1]:
            frame = _crop_mip(mips[-1], MIP_EXTS[-1], half_x, half_y)
        else:
            hi_idx = next(i for i, le in enumerate(log_exts) if le >= lx)
            lo_idx = hi_idx - 1
            alpha = (lx - log_exts[lo_idx]) / (log_exts[hi_idx] - log_exts[lo_idx])
            alpha = _smoothstep(alpha)
            im_lo = _crop_mip(mips[lo_idx], MIP_EXTS[lo_idx], half_x, half_y)
            im_hi = _crop_mip(mips[hi_idx], MIP_EXTS[hi_idx], half_x, half_y)
            frame = Image.blend(im_lo, im_hi, alpha)

        # Subtle Vesica reference fading cleanly above r = 8
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        if half_y < 11.0:
            v_alpha = int(145 * max(0.0, min(1.0, (11.0 - half_y) / 7.0)))
            scale = H / (2.0 * half_y)
            r_px = 1.0 * scale
            for cx_w in (-0.5, 0.5):
                cx_p = W / 2.0 + cx_w * scale
                cy_p = H / 2.0
                od.ellipse(
                    [cx_p - r_px, cy_p - r_px, cx_p + r_px, cy_p + r_px],
                    outline=(76, 201, 240, v_alpha),
                    width=2,
                )

        # Quiet context HUD lower-left
        hud_alpha = int(225 * _smoothstep(u * 6.0) * _smoothstep((1.0 - u) * 8.0 + 0.35))
        if hud_alpha > 4:
            od.text(
                (34, H - 62),
                f"r = {half_x:4.1f}   ·   46,534,968 exact golden sections",
                fill=(248, 249, 250, hud_alpha),
                font=f_hud,
            )
            tag = (
                "Level-1 Vesica Core"
                if half_x < 2.8
                else ("Peak Golden Halo  r ∈ [2, 3]" if half_x < 11.0 else "Lucas-29 Horizon")
            )
            od.text((34, H - 34), tag, fill=(255, 209, 102, hud_alpha), font=f_sub)

        comp = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")
        if fidx in contact_times:
            contact_frames.append((fidx / FPS, comp.copy()))
        proc.stdin.write(comp.tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed (rc={rc}): {stderr[-500:]}")

    _save_contact_sheet(contact_frames, contact_path)
    print(f"Sample A done in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
