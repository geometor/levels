"""Act 2: Combinatorial Explosion (500 -> 50,281 exact structures) at native 2560x1440."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from qhd_common import (  # noqa: E402
    FPS,
    SEGMENTS_DIR,
    SIGS_PATH,
    H,
    W,
    close_ffmpeg_writer,
    draw_hud,
    load_act_timing,
    log_lerp,
    open_ffmpeg_writer,
    save_contact_sheet,
    smoothstep,
)

from geometor.levels.field_render import (  # noqa: E402
    _gaussian_blur_2d,
    _norm_log,
    accum_circles,
    accum_lines,
)


def _render_struct_snapshot(
    lsigs: np.ndarray,
    csigs: np.ndarray,
    frac: float,
    extent_y: float,
) -> Image.Image:
    """Accumulate the first ``frac`` fraction of L3 lines and circles onto 2560x1440 HDR."""
    ext_x = extent_y * (W / H)
    nl = max(1, int(round(len(lsigs) * frac)))
    nc = max(1, int(round(len(csigs) * frac)))
    buf_l = np.zeros((H, W), dtype=np.float32)
    buf_c = np.zeros((H, W), dtype=np.float32)
    accum_lines(
        buf_l, lsigs[:nl, 0], lsigs[:nl, 1], lsigs[:nl, 2],
        xmin=-ext_x, xmax=ext_x, ymin=-extent_y, ymax=extent_y,
    )
    accum_circles(
        buf_c, csigs[:nc, 0], csigs[:nc, 1], csigs[:nc, 2],
        xmin=-ext_x, xmax=ext_x, ymin=-extent_y, ymax=extent_y,
    )
    gamma = 1.15 + 0.35 * frac
    vl = _norm_log(buf_l, p_hi=99.98, gamma=gamma, gain=0.95)
    vc = _norm_log(buf_c, p_hi=99.98, gamma=gamma, gain=0.95)
    vl_b = _gaussian_blur_2d(vl, 0.9)
    vc_b = _gaussian_blur_2d(vc, 0.9)
    r = np.clip(5.0 + 215.0 * vc + 26.0 * vc_b + 16.0 * vl, 0, 255)
    g = np.clip(7.0 + 188.0 * vl + 22.0 * vl_b + 28.0 * vc, 0, 255)
    b = np.clip(12.0 + 228.0 * np.maximum(vl, vc) + 24.0 * (vl_b + vc_b) * 0.5, 0, 255)
    return Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")


def main() -> None:
    """Render Act 2 wave awakening directly to native 2560x1440 MP4."""
    act = load_act_timing("explosion")
    n_frames = int(act["n_frames"])
    dur_s = float(act["duration_sec"])
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    contact_path = SEGMENTS_DIR / "act_02_contact.png"

    with np.load(SIGS_PATH) as dat:
        lsigs = dat["lsigs"]
        csigs = dat["csigs"]

    fracs = (0.015, 0.06, 0.20, 0.50, 1.00)
    exts_y = (2.6, 3.2, 3.9, 4.7, 5.5)
    snaps = [
        _render_struct_snapshot(lsigs, csigs, fr, ey)
        for fr, ey in zip(fracs, exts_y, strict=True)
    ]

    proc, stdin = open_ffmpeg_writer(mp4_path)
    sample_idxs = {int(n_frames * f) for f in (0.08, 0.26, 0.44, 0.62, 0.80, 0.95)}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(n_frames):
        u = fidx / max(1, n_frames - 1)
        t_s = fidx / FPS
        pos = smoothstep(u / 0.82) * (len(snaps) - 1) if u < 0.82 else float(len(snaps) - 1)
        i0 = min(int(pos), len(snaps) - 2)
        alpha = smoothstep(pos - i0)
        base_img = Image.blend(snaps[i0], snaps[i0 + 1], alpha)

        # Gentle continuous breathing zoom-out during final hold
        if u > 0.78:
            z = log_lerp(1.0, 1.08, smoothstep((u - 0.78) / 0.22))
            cw, ch = W / z, H / z
            base_img = base_img.transform(
                (W, H),
                Image.Transform.EXTENT,
                (W / 2 - cw / 2, H / 2 - ch / 2, W / 2 + cw / 2, H / 2 + ch / 2),
                resample=Image.Resampling.BILINEAR,
            )

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        n_cur_frac = fracs[i0] + (fracs[i0 + 1] - fracs[i0]) * alpha
        nl = int(round(17562 * n_cur_frac))
        nc = int(round(32719 * n_cur_frac))
        if u < 0.78:
            draw_hud(
                od,
                f"Level 3 · {nl + nc:,} Structures",
                f"{nl:,} lines (cyan)  +  {nc:,} circles (magenta)",
                accent=(76, 201, 240),
            )
        else:
            draw_hud(
                od,
                "Level 3 · 50,281 Exact Structures",
                "20,503 pairs  ·  ~1.18B line-point incidences  ·  ~1.7B est. 2D pts",
                accent=(255, 77, 255),
            )

        comp = Image.alpha_composite(base_img.convert("RGBA"), ov).convert("RGB")
        if fidx in sample_idxs:
            contact_frames.append((t_s, comp.copy()))
        stdin.write(comp.tobytes())

    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet(contact_frames, contact_path, title=f"Act 2 · Explosion ({dur_s:.1f}s)")
    print(f"Act 2 complete ({n_frames}f, {dur_s:.1f}s) -> {mp4_path}")


if __name__ == "__main__":
    main()
