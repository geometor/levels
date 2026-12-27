"""Render Sample B: Range-Size Discernment Sweep (12s, 360 frames, 1280x720 @ 30fps)."""

from __future__ import annotations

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
    _CYAN_EMBER_LUT,
    _GOLD_NEBULA_LUT,
    _VIOLET_GOLD_LUT,
    _gaussian_blur_2d,
    _load_font,
    _tonemap_rgb,
    accum_segments,
)
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

W, H = 1280, 720
FPS = 30
DURATION_S = 12.0
N_FRAMES = int(FPS * DURATION_S)
X_EXT = 35.0
Y_EXT = X_EXT * (H / W)  # 19.6875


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


def _build_band_layers(sections_dir: Path) -> list[Image.Image]:
    """Stream all 4,449 Tier B NPZ files once into 6 crisp 16:9 HDR range layers."""
    bufs = [np.zeros((H, W), dtype=np.float32) for _ in range(6)]
    buf_k14 = np.zeros((H, W), dtype=np.float32)

    for npz_path in sorted(sections_dir.glob("orbit_*.npz")):
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_s = data["pt_s"]
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            mult = float(int(data["multiplicity"]))
        _, _, longs, _ = extract_progressive_ranges_from_triples(
            tri, pt_s, min_segments=3, top_min_segments=3
        )
        if not longs:
            continue
        gx0: list[list[float]] = [[] for _ in range(6)]
        gy0: list[list[float]] = [[] for _ in range(6)]
        gx1: list[list[float]] = [[] for _ in range(6)]
        gy1: list[list[float]] = [[] for _ in range(6)]
        x0_14: list[float] = []
        y0_14: list[float] = []
        x1_14: list[float] = []
        y1_14: list[float] = []

        for item in longs:
            k_seg = int(item["k_segments"])
            pts = item["point_indices"]
            assert isinstance(pts, list)
            bidx = min((k_seg - 3) // 2, 5)
            p0, p1 = pts[0], pts[-1]
            gx0[bidx].append(float(pt_x[p0]))
            gy0[bidx].append(float(pt_y[p0]))
            gx1[bidx].append(float(pt_x[p1]))
            gy1[bidx].append(float(pt_y[p1]))
            if k_seg == 14:
                x0_14.append(float(pt_x[p0]))
                y0_14.append(float(pt_y[p0]))
                x1_14.append(float(pt_x[p1]))
                y1_14.append(float(pt_y[p1]))

        wt = mult / 4.0
        for bidx in range(6):
            if not gx0[bidx]:
                continue
            accum_segments(
                bufs[bidx],
                np.asarray(gx0[bidx]),
                np.asarray(gy0[bidx]),
                np.asarray(gx1[bidx]),
                np.asarray(gy1[bidx]),
                np.full(len(gx0[bidx]), wt, dtype=np.float32),
                xmin=-X_EXT,
                xmax=X_EXT,
                ymin=-Y_EXT,
                ymax=Y_EXT,
                reflect_d2=True,
            )
        if x0_14:
            accum_segments(
                buf_k14,
                np.asarray(x0_14),
                np.asarray(y0_14),
                np.asarray(x1_14),
                np.asarray(y1_14),
                np.ones(len(x0_14), dtype=np.float32),
                xmin=-X_EXT,
                xmax=X_EXT,
                ymin=-Y_EXT,
                ymax=Y_EXT,
                reflect_d2=True,
            )

    luts = [
        _GOLD_NEBULA_LUT,
        _GOLD_NEBULA_LUT,
        _VIOLET_GOLD_LUT,
        _VIOLET_GOLD_LUT,
        _CYAN_EMBER_LUT,
    ]
    layers: list[Image.Image] = []
    for idx in range(5):
        sigma = 0.85 if idx < 4 else 1.5
        gain_b = 0.45 if idx < 4 else 1.9
        gamma = 0.82 if idx < 4 else 0.66
        bloom = _gaussian_blur_2d(bufs[idx], sigma)
        rgb = _tonemap_rgb(bufs[idx] + gain_b * bloom, luts[idx], p_hi=99.85, gamma=gamma, gain=1.1)
        layers.append(Image.fromarray(rgb, mode="RGB"))

    # Layer 5: k=13 glowing cyan + k=14 blazing white-gold twin Lucas-29
    g13 = _gaussian_blur_2d(bufs[5], 1.8)
    g14 = _gaussian_blur_2d(buf_k14, 2.8)
    v13 = np.clip((bufs[5] * 0.7 + g13 * 1.5) / max(float(g13.max()) * 0.55, 1e-6), 0.0, 1.0)
    v14 = np.clip((buf_k14 * 0.9 + g14 * 2.4) / max(float(g14.max()) * 0.45, 1e-6), 0.0, 1.0)
    v13 = np.power(v13, 0.70)
    v14 = np.power(v14, 0.60)
    r = np.clip(5.0 + 68.0 * v13 + 255.0 * v14, 0, 255)
    g = np.clip(7.0 + 212.0 * v13 + 236.0 * v14, 0, 255)
    b = np.clip(12.0 + 245.0 * v13 + 178.0 * v14, 0, 255)
    layers.append(Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB"))
    return layers


def main() -> None:
    """Build range-band layers and stream Sample B dissolve directly to FFmpeg."""
    t0 = time.perf_counter()
    sections_dir = _REPO / "runs" / "runpod_l3_waves" / "sections"
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_b_range_discernment.mp4"
    contact_path = out_dir / "sample_b_contact.png"

    layers = _build_band_layers(sections_dir)
    print(f"Built 6 range layers in {time.perf_counter() - t0:.1f}s")

    labels = [
        ("k = 3 – 4", "5,295,504 progressive ladders"),
        ("k = 5 – 6", "295,038 progressive ladders"),
        ("k = 7 – 8", "44,940 progressive ladders"),
        ("k = 9 – 10", "11,080 progressive ladders"),
        ("k = 11 – 12", "768 progressive ladders"),
        ("k = 13 – 14", "32 (k=13, cyan)  ·  4 twin Lucas-29 ladders (k=14, gold)"),
    ]
    # Segment start times in seconds (total 12.0s, dramatic hold on final k=13-14)
    starts = [0.0, 1.8, 3.6, 5.4, 7.2, 9.0, 12.0]
    fade_s = 0.75

    f_title = _load_font(22, bold=True)
    f_sub = _load_font(15)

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

    contact_frames_idx = {15, 75, 130, 185, 240, 330}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(N_FRAMES):
        t_s = fidx / FPS
        # Subtle slow zoom-out breathing feel across whole sweep
        zoom_u = fidx / (N_FRAMES - 1)
        scale_f = 1.0 + 0.08 * zoom_u

        # Identify active layer index and smooth cross-dissolve
        bidx = 5
        for i in range(6):
            if starts[i] <= t_s < starts[i + 1]:
                bidx = i
                break

        def _zoom_layer(im: Image.Image, sf: float) -> Image.Image:
            if sf <= 1.0005:
                return im
            cw = W / sf
            ch = H / sf
            cx, cy = W / 2.0, H / 2.0
            return im.transform(
                (W, H),
                Image.Transform.EXTENT,
                (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2),
                resample=Image.Resampling.BILINEAR,
            )

        local_t = t_s - starts[bidx]
        if bidx > 0 and local_t < fade_s:
            alpha = _smoothstep(local_t / fade_s)
            im_prev = _zoom_layer(layers[bidx - 1], 1.10 - 0.08 * zoom_u)
            im_curr = _zoom_layer(layers[bidx], 1.10 - 0.08 * zoom_u)
            frame = Image.blend(im_prev, im_curr, alpha)
        else:
            frame = _zoom_layer(layers[bidx], 1.10 - 0.08 * zoom_u)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        # Subtle Level-1 Vesica mark at center
        curr_x_ext = X_EXT / (1.10 - 0.08 * zoom_u)
        sc_px = W / (2.0 * curr_x_ext)
        r_v = 1.0 * sc_px
        for cx_w in (-0.5, 0.5):
            od.ellipse(
                [W / 2 + cx_w * sc_px - r_v, H / 2 - r_v, W / 2 + cx_w * sc_px + r_v, H / 2 + r_v],
                outline=(255, 77, 255, 130),
                width=1,
            )

        # Clean lower-left caption scrim
        lbl_t, lbl_s = labels[bidx]
        od.rectangle([24, H - 88, 620, H - 20], fill=(5, 7, 12, 185))
        od.text((40, H - 80), lbl_t, fill=(255, 209, 102, 240), font=f_title)
        od.text((40, H - 48), lbl_s, fill=(203, 213, 225, 230), font=f_sub)

        # Keep quiet unused scale_f reference out
        _ = scale_f

        comp = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")
        if fidx in contact_frames_idx:
            contact_frames.append((t_s, comp.copy()))
        proc.stdin.write(comp.tobytes())

    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed (rc={rc}): {stderr[-500:]}")

    _save_contact_sheet(contact_frames, contact_path)
    print(f"Sample B done in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
