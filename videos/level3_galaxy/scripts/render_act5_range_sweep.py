"""Act 5: Range-Size Discernment Sweep (k=3-4 -> 13 -> 14 twin Lucas-29) at 2560x1440."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from qhd_common import (  # noqa: E402
    ASPECT,
    FPS,
    SECTIONS_DIR,
    SEGMENTS_DIR,
    H,
    W,
    close_ffmpeg_writer,
    draw_hud,
    load_act_timing,
    open_ffmpeg_writer,
    save_contact_sheet,
    smoothstep,
)

from geometor.levels.field_render import (  # noqa: E402
    _CYAN_EMBER_LUT,
    _GOLD_NEBULA_LUT,
    _VIOLET_GOLD_LUT,
    _gaussian_blur_2d,
    _tonemap_rgb,
    accum_segments,
)
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

X_EXT = 35.0
Y_EXT = X_EXT / ASPECT  # 19.6875


def _build_band_layers_qhd() -> list[Image.Image]:
    """Stream all 4,449 NPZ files once into 6 native 2560x1440 HDR range layers."""
    bufs = [np.zeros((H, W), dtype=np.float32) for _ in range(6)]
    buf_k14 = np.zeros((H, W), dtype=np.float32)

    for npz_path in sorted(SECTIONS_DIR.glob("orbit_*.npz")):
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
                np.asarray(gx0[bidx]), np.asarray(gy0[bidx]),
                np.asarray(gx1[bidx]), np.asarray(gy1[bidx]),
                np.full(len(gx0[bidx]), wt, dtype=np.float32),
                xmin=-X_EXT, xmax=X_EXT, ymin=-Y_EXT, ymax=Y_EXT, reflect_d2=True,
            )
        if x0_14:
            accum_segments(
                buf_k14,
                np.asarray(x0_14), np.asarray(y0_14),
                np.asarray(x1_14), np.asarray(y1_14),
                np.ones(len(x0_14), dtype=np.float32),
                xmin=-X_EXT, xmax=X_EXT, ymin=-Y_EXT, ymax=Y_EXT, reflect_d2=True,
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
        sigma = 1.0 if idx < 4 else 1.8
        gain_b = 0.45 if idx < 4 else 1.9
        gamma = 0.82 if idx < 4 else 0.66
        bloom = _gaussian_blur_2d(bufs[idx], sigma)
        rgb = _tonemap_rgb(bufs[idx] + gain_b * bloom, luts[idx], p_hi=99.85, gamma=gamma, gain=1.1)
        layers.append(Image.fromarray(rgb, mode="RGB"))

    g13 = _gaussian_blur_2d(bufs[5], 2.4)
    g14 = _gaussian_blur_2d(buf_k14, 4.0)
    v13 = np.clip((bufs[5] * 0.7 + g13 * 1.6) / max(float(g13.max()) * 0.55, 1e-6), 0.0, 1.0)
    v14 = np.clip((buf_k14 * 0.9 + g14 * 2.5) / max(float(g14.max()) * 0.45, 1e-6), 0.0, 1.0)
    v13 = np.power(v13, 0.70)
    v14 = np.power(v14, 0.60)
    r = np.clip(5.0 + 68.0 * v13 + 255.0 * v14, 0, 255)
    g = np.clip(7.0 + 212.0 * v13 + 236.0 * v14, 0, 255)
    b = np.clip(12.0 + 245.0 * v13 + 178.0 * v14, 0, 255)
    layers.append(Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB"))
    return layers


def main() -> None:
    """Render Act 5 range discernment sweep directly to native 2560x1440 MP4."""
    act = load_act_timing("range_sweep")
    n_frames = int(act["n_frames"])
    dur_s = float(act["duration_sec"])
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    contact_path = SEGMENTS_DIR / "act_05_contact.png"

    layers = _build_band_layers_qhd()
    labels = [
        ("k = 3 – 4", "5,295,504 progressive ladders", (255, 209, 102)),
        ("k = 5 – 6  ·  L₃ = 4", "295,038 ladders  ·  1,156 exact k=6 span L₃=4", (255, 209, 102)),
        ("k = 7 – 8", "44,940 progressive ladders  ·  scale ≈ L₇ = 29×", (179, 157, 255)),
        ("k = 9 – 10  ·  L₅ = 11", "11,080 ladders  ·  216 exact k=10 span L₅=11", (179, 157, 255)),
        ("k = 11 – 12  ·  F₆√5", "768 ladders  ·  top k=12 span 8√5 ≈ 17.889", (76, 201, 240)),
        (
            "k = 13 – 14  ·  L₇ = 29",
            "32 (k=13, cyan)  ·  4 twin Lucas-29 wings (gold)",
            (255, 232, 150),
        ),
    ]
    marks = [0.0, 0.16, 0.31, 0.46, 0.61, 0.76, 1.01]
    fade_u = 0.055

    proc, stdin = open_ffmpeg_writer(mp4_path)
    sample_idxs = {int(n_frames * f) for f in (0.06, 0.24, 0.39, 0.54, 0.69, 0.90)}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(n_frames):
        u = fidx / max(1, n_frames - 1)
        t_s = fidx / FPS
        bidx = 5
        for i in range(6):
            if marks[i] <= u < marks[i + 1]:
                bidx = i
                break

        zf = 1.12 - 0.10 * u

        def _zoom(im: Image.Image, sf: float) -> Image.Image:
            cw, ch = W / sf, H / sf
            return im.transform(
                (W, H),
                Image.Transform.EXTENT,
                (W / 2 - cw / 2, H / 2 - ch / 2, W / 2 + cw / 2, H / 2 + ch / 2),
                resample=Image.Resampling.BILINEAR,
            )

        lu = u - marks[bidx]
        if bidx > 0 and lu < fade_u:
            alpha = smoothstep(lu / fade_u)
            frame = Image.blend(_zoom(layers[bidx - 1], zf), _zoom(layers[bidx], zf), alpha)
        else:
            frame = _zoom(layers[bidx], zf)

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        sc = W / (2.0 * (X_EXT / zf))
        rv = 1.0 * sc
        for gx in (-0.5, 0.5):
            od.ellipse(
                [W / 2 + gx * sc - rv, H / 2 - rv, W / 2 + gx * sc + rv, H / 2 + rv],
                outline=(255, 77, 255, 130), width=2,
            )
        lt, ls, acc = labels[bidx]
        draw_hud(od, lt, ls, accent=acc)

        comp = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")
        if fidx in sample_idxs:
            contact_frames.append((t_s, comp.copy()))
        stdin.write(comp.tobytes())

    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet(
        contact_frames, contact_path, title=f"Act 5 · Range Discernment ({dur_s:.1f}s)"
    )
    print(f"Act 5 complete ({n_frames}f, {dur_s:.1f}s) -> {mp4_path}")


if __name__ == "__main__":
    main()
