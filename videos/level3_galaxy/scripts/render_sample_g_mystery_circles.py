"""Render 24s native 2560x1440 vignette of Level 3 all-3-circle miracles (with stereo audio)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels.field_render import _load_font  # noqa: E402

W, H = 2560, 1440
FPS = 30
DURATION_S = 24.0
N_FRAMES = int(FPS * DURATION_S)
PHI = (1.0 + math.sqrt(5.0)) / 2.0


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _smoothstep(t: float) -> float:
    x = _clamp01(t)
    return x * x * (3.0 - 2.0 * x)


def _draw_arch_pts(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    col: tuple[int, int, int, int],
    fill_a: int,
    width: int,
    side: float = 1.0,
    progress: float = 1.0,
    *,
    draw_tip: bool = True,
) -> None:
    p = _clamp01(progress)
    if p <= 0.005:
        return
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        return
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy * side, ux * side
    mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    r = 0.5 * dist
    n_seg = max(6, int(math.ceil(32 * p)))
    max_a = math.pi * p
    pts = [
        (
            mx + (-math.cos(max_a * k / n_seg) * ux + math.sin(max_a * k / n_seg) * nx) * r,
            my + (-math.cos(max_a * k / n_seg) * uy + math.sin(max_a * k / n_seg) * ny) * r,
        )
        for k in range(n_seg + 1)
    ]
    if fill_a > 0 and p >= 0.99:
        draw.polygon(pts, fill=(col[0], col[1], col[2], fill_a))
    draw.line(pts, fill=col, width=width, joint="curve")
    if draw_tip and 0.01 < p < 0.99:
        tx_t, ty_t = pts[-1]
        draw.ellipse(
            [tx_t - 12, ty_t - 12, tx_t + 12, ty_t + 12],
            fill=(col[0], col[1], col[2], 95),
        )
        draw.ellipse([tx_t - 5, ty_t - 5, tx_t + 5, ty_t + 5], fill=(255, 250, 232, 255))


def _draw_hud(
    draw: ImageDraw.ImageDraw,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int] = (255, 209, 102),
    alpha: float = 1.0,
) -> None:
    a = int(255 * _clamp01(alpha))
    if a < 8:
        return
    f_t = _load_font(36, bold=True)
    f_s = _load_font(24, bold=False)
    tw = max(draw.textlength(title, font=f_t), draw.textlength(subtitle, font=f_s))
    r_box = min(W - 48, 84 + int(tw) + 46)
    draw.rectangle([48, H - 144, r_box, H - 44], fill=(5, 7, 12, int(192 * _clamp01(alpha))))
    draw.rectangle([48, H - 144, 54, H - 44], fill=(*accent, a))
    draw.text((76, H - 130), title, fill=(248, 249, 250, a), font=f_t)
    draw.text((76, H - 82), subtitle, fill=(*accent, int(235 * _clamp01(alpha))), font=f_s)


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")
    f_lbl = _load_font(30, bold=True)
    f_sm = _load_font(24, bold=False)

    if t_s < 12.0:
        # Part I: Concentric sqrt(15) Golden Bullseye with 360° sweeping radial beam!
        u = t_s / 12.0
        cx, cy = W * 0.5, H * 0.49
        scale = 68.0 * (1.0 + 0.04 * math.sin(u * math.pi))
        r_in, r_mid, r_out = 1.92953373, 5.80251708, 8.19615242

        # Faint background polar spokes
        for d in range(0, 360, 30):
            ar = math.radians(d)
            od.line(
                [(cx, cy), (cx + math.cos(ar) * 9.8 * scale, cy - math.sin(ar) * 9.8 * scale)],
                fill=(30, 42, 62, 70),
                width=1,
            )

        # Three glowing concentric circles
        for rr, col_c, lw in (
            (r_out, (255, 77, 255, 225), 4),
            (r_mid, (192, 132, 252, 225), 4),
            (r_in, (76, 201, 240, 235), 4),
        ):
            rp = rr * scale
            od.ellipse([cx - rp, cy - rp, cx + rp, cy + rp], outline=col_c, width=lw)

        # Ghost golden arch trails spaced every 20° behind the sweeping radial beam
        cur_deg = 12.0 + 360.0 * _smoothstep(u)
        for deg in range(12, int(cur_deg) + 1, 20):
            ar = math.radians(deg)
            ux, uy = math.cos(ar), -math.sin(ar)
            p0 = (cx + ux * r_in * scale, cy + uy * r_in * scale)
            p1 = (cx + ux * r_mid * scale, cy + uy * r_mid * scale)
            p2 = (cx + ux * r_out * scale, cy + uy * r_out * scale)
            fade = max(0.18, 1.0 - (cur_deg - deg) / 140.0)
            _draw_arch_pts(od, p0, p1, (255, 209, 102, int(115 * fade)), int(14 * fade), 2)
            _draw_arch_pts(od, p1, p2, (247, 127, 0, int(115 * fade)), int(14 * fade), 2)
            od.line([p0, p1], fill=(255, 209, 102, int(125 * fade)), width=3)
            od.line([p1, p2], fill=(247, 127, 0, int(125 * fade)), width=3)

        # Active luminous cyan beam + blazing golden arches
        ar = math.radians(cur_deg)
        ux, uy = math.cos(ar), -math.sin(ar)
        p0 = (cx + ux * r_in * scale, cy + uy * r_in * scale)
        p1 = (cx + ux * r_mid * scale, cy + uy * r_mid * scale)
        p2 = (cx + ux * r_out * scale, cy + uy * r_out * scale)
        od.line(
            [(cx, cy), (cx + ux * 9.8 * scale, cy + uy * 9.8 * scale)],
            fill=(76, 201, 240, 210),
            width=3,
        )
        _draw_arch_pts(od, p0, p1, (255, 218, 118, 250), 42, 5)
        _draw_arch_pts(od, p1, p2, (247, 138, 18, 250), 42, 5)
        od.line([p0, p1], fill=(255, 218, 118, 255), width=8)
        od.line([p1, p2], fill=(247, 138, 18, 255), width=8)
        for qx, qy in ((cx, cy), p0, p1, p2):
            od.ellipse([qx - 8, qy - 8, qx + 8, qy + 8], fill=(255, 248, 224, 255))

        od.text(
            (W * 0.5, 40),
            "center = (−4.098, −1.500)   ·   circles 28766, 28893, 29723",
            fill=(203, 213, 225, 220),
            font=f_sm,
            anchor="mt",
        )
        fade_out = 1.0 - _smoothstep((t_s - 11.2) / 0.8)
        _draw_hud(
            od,
            "All-3-Circle Miracle · Concentric √15 Bullseye",
            "Radial gaps identically √15 and √15/φ  ·  every ray cuts span = √15·φ ≈ 6.267",
            alpha=fade_out,
        )
    else:
        # Part II: Integer-Radius {2, 2, 8} Miracle (orbit 4294)
        u = (t_s - 12.0) / 12.0
        ox, oy = W * 0.42, H * 0.56
        scale = 76.0

        def tx(xw: float) -> float:
            return ox + xw * scale

        def ty(yw: float) -> float:
            return oy - yw * scale

        od.line([(0, ty(0.0)), (W, ty(0.0))], fill=(42, 57, 79, 160), width=2)
        y_target = -math.sqrt(11.0) / 2.0
        drop_p = _smoothstep(u / 0.42)
        y_cur = y_target * drop_p

        # Three integer-radius circles centered on the x-axis
        for ccx, cr, col_c, rlbl in (
            (-4.5, 2.0, (255, 77, 255, 235), "r = 2"),
            (1.5, 2.0, (192, 132, 252, 235), "r = 2"),
            (4.5, 8.0, (76, 201, 240, 235), "r = 8"),
        ):
            rp = cr * scale
            sx, sy = tx(ccx), ty(0.0)
            od.ellipse(
                [sx - rp, sy - rp, sx + rp, sy + rp],
                fill=(col_c[0], col_c[1], col_c[2], 14),
                outline=col_c,
                width=4,
            )
            od.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=col_c)
            od.text((sx, sy - 24), rlbl, fill=col_c, font=f_lbl, anchor="mb")

        # Lowering cyan slicing line
        sy_cur = ty(y_cur)
        od.line([(0, sy_cur), (W, sy_cur)], fill=(76, 201, 240, 235), width=4)
        od.text(
            (72, sy_cur + 22),
            f"y = {y_cur:+.4f}" if drop_p < 0.99 else "y = −√11 / 2 ≈ −1.6583",
            fill=(139, 233, 253, 235),
            font=f_lbl,
        )

        # Compute live intersections on the right branches of the three circles
        x0_c = -4.5 + math.sqrt(max(0.0, 4.0 - y_cur * y_cur))
        x1_c = 1.5 + math.sqrt(max(0.0, 4.0 - y_cur * y_cur))
        x2_c = 4.5 + math.sqrt(max(0.0, 64.0 - y_cur * y_cur))

        if drop_p < 0.98:
            # Show dynamic segments drifting toward exact golden ratio!
            p_a, p_b, p_c = (tx(x0_c), sy_cur), (tx(x1_c), sy_cur), (tx(x2_c), sy_cur)
            od.line([p_a, p_b], fill=(255, 209, 102, 165), width=6)
            od.line([p_b, p_c], fill=(247, 127, 0, 165), width=6)
            for qx, qy in (p_a, p_b, p_c):
                od.ellipse([qx - 8, qy - 8, qx + 8, qy + 8], fill=(248, 249, 250, 240))
            ratio_cur = (x2_c - x1_c) / max(x1_c - x0_c, 1e-6)
            _draw_hud(
                od,
                "Integer-Radius {2, 2, 8} Miracle · Orbit 4294",
                f"Lowering slice line…  live ratio = {ratio_cur:.5f}  (target φ = 1.61803)",
                accent=(76, 201, 240),
            )
        else:
            hop_g = _smoothstep((u - 0.42) / 0.28) * 3.0
            p1 = _clamp01(hop_g)
            p2 = _clamp01(hop_g - 1.0)
            p3 = _clamp01(hop_g - 2.0)
            p_a, p_b, p_c = (tx(x0_c), sy_cur), (tx(x1_c), sy_cur), (tx(x2_c), sy_cur)
            # Hop 1: p_a -> p_b (6), Hop 2: p_b -> p_c (6φ), Hop 3: overarching p_a -> p_c (6φ²)
            _draw_arch_pts(
                od, p_a, p_b, (255, 214, 110, 250), 38 if p1 >= 0.99 else 0, 5, -1.0, p1
            )
            if p2 > 0.005:
                _draw_arch_pts(
                    od, p_b, p_c, (247, 138, 18, 250), 38 if p2 >= 0.99 else 0, 5, -1.0, p2
                )
            if p3 > 0.005:
                _draw_arch_pts(
                    od, p_a, p_c, (253, 230, 138, 210), 14 if p3 >= 0.99 else 0, 3, -1.0, p3
                )
            od.line([p_a, (p_a[0] + (p_b[0] - p_a[0]) * p1, sy_cur)], fill=(255, 214, 110, 255), width=10)  # noqa: E501
            if p2 > 0.005:
                od.line([p_b, (p_b[0] + (p_c[0] - p_b[0]) * p2, sy_cur)], fill=(247, 138, 18, 255), width=10)  # noqa: E501
            for qx, qy in (p_a, p_b, p_c):
                od.ellipse([qx - 10, qy - 10, qx + 10, qy + 10], fill=(255, 248, 224, 255))
            r1 = 0.5 * (p_b[0] - p_a[0])
            r2 = 0.5 * (p_c[0] - p_b[0])
            r3 = 0.5 * (p_c[0] - p_a[0])
            if p1 > 0.65:
                la = int(245 * _clamp01((p1 - 0.65) / 0.35))
                od.text((0.5 * (p_a[0] + p_b[0]), sy_cur - r1 - 24), "6", fill=(255, 214, 110, la), font=f_lbl, anchor="mb")  # noqa: E501
            if p2 > 0.65:
                la = int(245 * _clamp01((p2 - 0.65) / 0.35))
                od.text((0.5 * (p_b[0] + p_c[0]), sy_cur - r2 - 24), "6φ ≈ 9.708", fill=(251, 146, 60, la), font=f_lbl, anchor="mb")  # noqa: E501
            if p3 > 0.65:
                la = int(245 * _clamp01((p3 - 0.65) / 0.35))
                od.text((0.5 * (p_a[0] + p_c[0]), sy_cur - r3 - 26), "total = 6φ² ≈ 15.708", fill=(253, 230, 138, la), font=f_lbl, anchor="mb")  # noqa: E501
            _draw_hud(
                od,
                "Exact Golden Lock  ·  6 : 6φ : 6φ²",
                "Largest all-3-circle section in Level 3  ·  pure integer radii 2, 2, 8",
                accent=(255, 209, 102),
            )

    return canvas.tobytes()


def _synth_audio(wav_path: Path) -> None:
    sr = 48000
    n = int(sr * DURATION_S)
    t = np.linspace(0.0, DURATION_S, n, endpoint=False, dtype=np.float64)
    breath = 0.78 + 0.22 * np.sin(2.0 * math.pi * 0.08 * t)
    left = (
        0.22 * np.sin(2.0 * math.pi * 82.41 * t)
        + 0.14 * np.sin(2.0 * math.pi * 123.47 * t)
        + 0.08 * np.sin(2.0 * math.pi * (123.47 * PHI) * t)
    ) * breath
    right = (
        0.22 * np.sin(2.0 * math.pi * 82.49 * t)
        + 0.14 * np.sin(2.0 * math.pi * 123.58 * t)
        + 0.08 * np.sin(2.0 * math.pi * (123.47 * PHI * 1.001) * t)
    ) * breath
    # Chime on circle lock at t = 17.04s and gentle pulses around the bullseye
    for tc, freq, amp in (
        (0.5, 329.63, 0.11),
        (3.5, 493.88, 0.09),
        (6.5, 415.30, 0.09),
        (9.5, 659.25, 0.08),
        (12.2, 246.94, 0.10),
        (17.04, 329.63, 0.15),
        (17.16, 493.88, 0.13),
        (17.28, 659.25, 0.11),
        (17.42, 824.07, 0.09),
    ):
        i0 = int(tc * sr)
        dt = t[i0:] - tc
        env = (1.0 - np.exp(-dt * 45.0)) * np.exp(-dt / 2.2)
        tone = amp * env * np.sin(2.0 * math.pi * freq * dt)
        left[i0:] += tone * 0.9
        right[i0:] += tone * 0.9
    fi, fo = int(1.5 * sr), int(2.5 * sr)
    em = np.ones(n)
    em[:fi] = np.sin(np.linspace(0.0, math.pi * 0.5, fi)) ** 2
    em[-fo:] = np.cos(np.linspace(0.0, math.pi * 0.5, fo)) ** 2
    left *= em
    right *= em
    pk = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    g = (10.0 ** (-3.0 / 20.0)) / pk
    pcm = np.clip(np.stack([left * g, right * g], axis=-1) * 32767.0, -32768, 32767).astype(np.int16)  # noqa: E501
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    """Render Sample G (Mystery Circles 1440p) + contact sheet."""
    t0 = time.perf_counter()
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_g_mystery_circles_1440p.mp4"
    wav_path = out_dir / "sample_g_mystery_audio.wav"
    contact_path = out_dir / "sample_g_mystery_contact.png"

    _synth_audio(wav_path)
    n_workers = min(8, len(os.sched_getaffinity(0)))
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    c_idxs = {60, 180, 300, 420, 560, 680}
    c_frames: list[tuple[float, Image.Image]] = []
    with Pool(processes=n_workers) as pool:
        for fidx, raw in enumerate(pool.imap(_render_frame, range(N_FRAMES), chunksize=6)):
            proc.stdin.write(raw)
            if fidx in c_idxs:
                c_frames.append((fidx / FPS, Image.frombytes("RGB", (W, H), raw)))
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg failed: {err[-600:]}")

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
    print(f"Sample G done in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
