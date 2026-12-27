"""Render Act 7 (native_vision) — C HDR, dominant-hue fix, ortho & WebGL cathedral."""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from mo_common import (  # noqa: E402
    CORAL,
    CYAN,
    GOLD,
    SEGMENTS_DIR,
    TEAL,
    VIOLET,
    H,
    W,
    clamp01,
    close_ffmpeg_writer,
    contact_indices,
    cue_window,
    draw_code_card,
    draw_hud,
    draw_plate_framed,
    draw_stat_card,
    load_act_timing,
    load_plate,
    new_canvas,
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
    worker_count,
)

from geometor.levels.field_render import _load_font  # noqa: E402

_CFG: dict[str, object] = {}

_HDR_SNIPPET = [
    "// src/geometor/levels/field_render.py  (compiled C99)",
    "buf[y * W + x] += w;              // float HDR accumulation",
    "// Log-luminance tone mapping (zero Matplotlib):",
    "lum = np.log1p(gain * total_hdr) / np.log1p(gain * p99)",
    "// Dominant-hue compositing preserves chroma at core:",
    "hue = rgb_layers[argmax(layer_lum)] ** hue_gamma",
    "out = np.clip(hue * lum[..., None], 0.0, 1.0)",
]


def _make_hue_comparison(width: int = 1140, height: int = 680) -> tuple[Image.Image, Image.Image]:
    """Generate real NumPy side-by-side comparison: additive RGB whiteout vs dominant-hue fix."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width * 0.5, height * 0.5
    dx, dy = xx - cx, yy - cy
    ang = np.arctan2(dy, dx)
    rad = np.hypot(dx, dy) + 1e-3

    # 3 overlapping multi-hue ray fans (gold, cyan, magenta)
    beams = []
    specs = [
        (0.0, (1.0, 0.82, 0.40)),
        (0.18, (0.30, 0.79, 0.94)),
        (-0.18, (1.0, 0.30, 0.85)),
    ]
    for phase, col in specs:
        fan = (np.abs(np.sin(6.0 * (ang + phase))) ** 24) * (1600.0 / (rad + 28.0))
        core = np.exp(-0.5 * (rad / 120.0) ** 2) * 3.8
        lum = fan + core
        beams.append((lum, np.array(col, dtype=np.float32)))

    # Naive additive RGB
    add_rgb = np.zeros((height, width, 3), dtype=np.float32)
    for lum, col in beams:
        add_rgb += lum[..., None] * col[None, None, :]
    add_rgb = np.clip(add_rgb / 1.4, 0.0, 1.0)
    img_add = Image.fromarray((add_rgb * 255).astype(np.uint8), mode="RGB")

    # Dominant-hue max-luminance compositing (hue_gamma = 2.4)
    lums = np.stack([b[0] for b in beams], axis=0)
    cols = np.stack([b[1] for b in beams], axis=0)
    dom_idx = np.argmax(lums, axis=0)
    total_lum = np.sum(lums, axis=0)
    tone = np.log1p(1.6 * total_lum) / np.log1p(1.6 * 12.0)
    tone = np.clip(tone, 0.0, 1.0)
    hue = cols[dom_idx]
    hue = np.power(np.clip(hue, 0.0, 1.0), 1.0 / 1.15)
    # Keep saturation crisp instead of bleaching white
    dom_rgb = np.clip(hue * (tone[..., None] * 1.12), 0.0, 1.0)
    img_dom = Image.fromarray((dom_rgb * 255).astype(np.uint8), mode="RGB")
    return img_add, img_dom


def _render_frame(idx: int) -> tuple[int, bytes]:
    dur = float(_CFG["dur"])
    t = idx / 30.0
    c1s, c1e = _CFG["c1"]
    c2s, c2e = _CFG["c2"]
    c3s, _c3e = _CFG["c3"]
    img_add: Image.Image = _CFG["img_add"]
    img_dom: Image.Image = _CFG["img_dom"]

    im = new_canvas()
    if t < c2s:
        u = clamp01((t - c1s) / max(0.5, c1e - c1s))
        draw_hud(
            im,
            "ACT VII  ·  NATIVE VISION",
            "Zero Matplotlib — Compiled C Log-HDR at 2560×1440",
            "Direct rawvideo piping with zero FFmpeg -vf filters keeps every ray razor sharp",
            "ACT 7 / 8",
            progress=t / dur,
        )
        draw_plate_framed(
            im,
            load_plate("l3_wonders/l3_totality_multiscale.png"),
            (72, 200, 1340, 1326),
            zoom=1.02 + 0.1 * u,
            caption="Multi-scale HDR accumulation across 10.69M golden points (compiled C kernel)",
            border_rgb=CYAN,
        )
        draw_code_card(
            im,
            (1380, 200, 2488, 760),
            "field_render.py  ·  HDR Tone Mapping",
            _HDR_SNIPPET,
            highlight_rows=(1, 3, 5),
            reveal_frac=smoothstep(u / 0.5),
            font_size=24,
        )
        draw_stat_card(
            im,
            (1380, 800, 2488, 1044),
            "VIDEO PIPELINE",
            "2560 × 1440 @ 30 fps",
            "H.264 High · yuv420p · zero -vf filters",
            GOLD,
            54,
        )
        draw_stat_card(
            im,
            (1380, 1084, 2488, 1326),
            "RENDER ENGINE",
            "C99 + NumPy + Pillow",
            "Zero Matplotlib overhead anywhere",
            TEAL,
            52,
        )
    elif t < c3s:
        u = clamp01((t - c2s) / max(0.5, c2e - c2s))
        draw_hud(
            im,
            "ACT VII  ·  COLOR INTEGRITY",
            "Fixing Additive-RGB Whiteout With Dominant-Hue HDR",
            "Max-luminance hue selection keeps depth-k and radical-scale colors "
            "vivid in dense cores",
            "ACT 7 / 8",
            progress=t / dur,
        )
        # Side-by-side synthetic comparison
        f_hd = _load_font(24, bold=True)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle(
            [72, 206, 1246, 956], radius=14, fill=(8, 12, 20), outline=CORAL, width=3
        )
        im.paste(img_add, (89, 224))
        d.text(
            (96, 912),
            "NAIVE ADDITIVE RGB  —  Overlapping rays bleach to white",
            fill=CORAL,
            font=f_hd,
        )

        d.rounded_rectangle(
            [1314, 206, 2488, 956], radius=14, fill=(8, 12, 20), outline=TEAL, width=3
        )
        im.paste(img_dom, (1331, 224))
        d.text(
            (1338, 912),
            "DOMINANT-HUE HDR (hue_gamma = 2.4)  —  Chroma preserved",
            fill=TEAL,
            font=f_hd,
        )

        draw_plate_framed(
            im,
            load_plate("l3_wonders/l3_all_tangent_rooflines_atlas.png"),
            (72, 988, 2488, 1332),
            zoom=1.01 + 0.04 * u,
            caption=(
                "Applied to all 5,647,366 tangent rooflines — "
                "crisp depth-k separation across every hub"
            ),
            border_rgb=GOLD,
            mode="fit",
        )
    else:
        u = clamp01((t - c3s) / max(0.5, dur - c3s))
        draw_hud(
            im,
            "ACT VII  ·  ORTHOGRAPHIC & WEBGL",
            "1:1 Architectural Elevations & Interactive 3D Cathedral",
            "Exact dead-on projections paired with a 1.49 MB standalone WebGL explorer",
            "ACT 7 / 8",
            progress=t / dur,
        )
        draw_plate_framed(
            im,
            load_plate("l3_wonders/l3_elevation_single_line_16012.png"),
            (72, 200, 1260, 1140),
            zoom=1.02 + 0.08 * u,
            caption="True 1:1 orthographic elevation — 16,012 lines on orbit 3265",
            border_rgb=GOLD,
        )
        draw_plate_framed(
            im,
            load_plate("l3_wonders/l3_3d_tangent_rooflines.png"),
            (1296, 200, 2488, 1140),
            zoom=1.02 + 0.08 * u,
            caption="WebGL cathedral_3d.html — live orbit, ortho/persp, depth-k layers",
            border_rgb=VIOLET,
        )
        draw_stat_card(
            im,
            (72, 1172, 2488, 1326),
            "INTERACTIVE ARTIFACT",
            "cathedral_3d.html  ·  1.49 MB  ·  "
            "GPU-Batched k = 9–14 Rooflines & Vanishing-Apex Cones",
            "Runs directly in any browser with zero server — toggle Depth k, "
            "Scale Family, Perspective, South/East Elevation.",
            CYAN,
            38,
        )

    return idx, im.tobytes()


def main() -> None:
    """Render Act 7 QHD segment and 6-frame contact sheet."""
    act = load_act_timing("native_vision")
    n_frames = int(act["n_frames"])
    dur = float(act["duration_sec"])
    c1 = cue_window(act, "ZERO_MATPLOTLIB_HDR", 0.6, dur * 0.36)
    c2 = cue_window(act, "DOMINANT_HUE_FIX", c1[1], dur * 0.68)
    c3 = cue_window(act, "ORTHO_AND_WEBGL", c2[1], dur)
    img_add, img_dom = _make_hue_comparison()
    _CFG.update(
        {
            "n_frames": n_frames,
            "dur": dur,
            "c1": c1,
            "c2": c2,
            "c3": c3,
            "img_add": img_add,
            "img_dom": img_dom,
        }
    )

    out_mp4 = SEGMENTS_DIR / "act_07_native_vision.mp4"
    contact_png = SEGMENTS_DIR / "act_07_native_vision_contact.png"
    pick = contact_indices(n_frames)
    cframes: list[tuple[float, Image.Image]] = []

    proc, stdin = open_ffmpeg_writer(out_mp4)
    try:
        with mp.Pool(worker_count(8)) as pool:
            for idx, buf in pool.imap(_render_frame, range(n_frames), chunksize=8):
                stdin.write(buf)
                if idx in pick:
                    cframes.append((idx / 30.0, Image.frombytes("RGB", (W, H), buf)))
    finally:
        close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(cframes, contact_png)
    print(f"Rendered {out_mp4.name} ({n_frames} frames, {dur:.2f}s) -> {contact_png.name}")


if __name__ == "__main__":
    main()
