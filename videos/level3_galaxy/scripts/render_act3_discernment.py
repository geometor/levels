"""Act 3: Discernment (D2 symmetry fold, single-line sweep, exact SymPy lock) at 2560x1440."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from qhd_common import (  # noqa: E402
    FPS,
    SECTIONS_DIR,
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

from geometor.levels.field_render import _norm_log, accum_lines  # noqa: E402


def main() -> None:
    """Render Act 3 D2 fold + single-line exact scan at native 2560x1440."""
    act = load_act_timing("discernment")
    n_frames = int(act["n_frames"])
    dur_s = float(act["duration_sec"])
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    contact_path = SEGMENTS_DIR / "act_03_contact.png"

    with np.load(SIGS_PATH) as dat:
        lsigs = dat["lsigs"]

    with np.load(SECTIONS_DIR / "orbit_3265.npz") as dat:
        orb_x = dat["pt_x"]
        orb_y = dat["pt_y"]
        orb_tri = dat["triples"]
        y0 = float(orb_y[0])

    # Curate crawling golden triples along orbit 3265 inside [-ext_x, +ext_x]
    ext_y = 4.5
    ext_x = ext_y * (W / H)
    crawl_triples: list[tuple[float, float, float]] = []
    if len(orb_tri) > 0:
        x0_t = orb_x[orb_tri[:, 0]]
        x1_t = orb_x[orb_tri[:, 1]]
        x2_t = orb_x[orb_tri[:, 2]]
        sp_t = x2_t - x0_t
        ok_t = (x0_t >= -ext_x * 0.96) & (x2_t <= ext_x * 0.96) & (sp_t >= 0.14) & (sp_t <= 3.8)
        idxs_t = np.flatnonzero(ok_t)
        if len(idxs_t) > 120:
            order_t = np.argsort(x1_t[idxs_t])
            pick_t = np.linspace(0, len(order_t) - 1, 120, dtype=int)
            idxs_t = idxs_t[order_t[pick_t]]
        else:
            idxs_t = idxs_t[np.argsort(x1_t[idxs_t])]
        for ti in idxs_t:
            a, b, c = int(orb_tri[ti, 0]), int(orb_tri[ti, 1]), int(orb_tri[ti, 2])
            crawl_triples.append((float(orb_x[a]), float(orb_x[b]), float(orb_x[c])))
    buf_l = np.zeros((H, W), dtype=np.float32)
    accum_lines(
        buf_l, lsigs[:, 0], lsigs[:, 1], lsigs[:, 2],
        xmin=-ext_x, xmax=ext_x, ymin=-ext_y, ymax=ext_y,
    )
    vl = _norm_log(buf_l, p_hi=99.97, gamma=1.35, gain=0.95)
    base_rgb = np.stack(
        [
            np.clip(5.0 + 38.0 * vl, 0, 255),
            np.clip(7.0 + 168.0 * vl, 0, 255),
            np.clip(12.0 + 220.0 * vl, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    full_img = Image.fromarray(base_rgb, mode="RGB")

    # Build Q1-only highlighted overlay mask (D2 symmetry fold)
    q1_arr = base_rgb.copy()
    q1_arr[H // 2 :, :, :] = (q1_arr[H // 2 :, :, :] * 0.22).astype(np.uint8)
    q1_arr[:, : W // 2, :] = (q1_arr[:, : W // 2, :] * 0.22).astype(np.uint8)
    q1_img = Image.fromarray(q1_arr, mode="RGB")

    # Keep representative orbit points within frame for gleaming sweep
    mask_in = (orb_x >= -ext_x) & (orb_x <= ext_x) & (orb_y >= -ext_y) & (orb_y <= ext_y)
    in_x = orb_x[mask_in]
    in_y = orb_y[mask_in]
    # Sample evenly if very dense so sweep looks crisp
    if len(in_x) > 1200:
        idx_s = np.linspace(0, len(in_x) - 1, 1200, dtype=int)
        in_x, in_y = in_x[idx_s], in_y[idx_s]

    proc, stdin = open_ffmpeg_writer(mp4_path)
    sample_idxs = {int(n_frames * f) for f in (0.10, 0.28, 0.46, 0.64, 0.80, 0.94)}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(n_frames):
        u = fidx / max(1, n_frames - 1)
        t_s = fidx / FPS

        fold_a = smoothstep((u - 0.08) / 0.22)
        blended = Image.blend(full_img, q1_img, fold_a)

        # Gentle zoom toward the carrier line during single-line sweep
        zoom = log_lerp(1.0, 1.38, smoothstep((u - 0.35) / 0.45))
        if zoom > 1.001:
            cw, ch = W / zoom, H / zoom
            cx_v = W / 2.0 + (W * 0.07) * smoothstep((u - 0.38) / 0.42)
            cy_v = H / 2.0 - (H * 0.06) * smoothstep((u - 0.38) / 0.42)
            blended = blended.transform(
                (W, H),
                Image.Transform.EXTENT,
                (cx_v - cw / 2, cy_v - ch / 2, cx_v + cw / 2, cy_v + ch / 2),
                resample=Image.Resampling.BILINEAR,
            )
        else:
            cx_v, cy_v = W / 2.0, H / 2.0

        def tx(xw: float) -> float:
            px0 = (xw + ext_x) * (W / (2.0 * ext_x))
            return (px0 - cx_v) * zoom + W / 2.0

        def ty(yw: float) -> float:
            py0 = (ext_y - yw) * (H / (2.0 * ext_y))
            return (py0 - cy_v) * zoom + H / 2.0

        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        # D2 reflection axes glow
        if fold_a > 0.05:
            ax_a = int(210 * fold_a)
            od.line([(tx(0.0), 0), (tx(0.0), H)], fill=(76, 201, 240, ax_a), width=3)
            od.line([(0, ty(0.0)), (W, ty(0.0))], fill=(76, 201, 240, ax_a), width=3)

        # Single-line scan sweep with crawling golden semicircular arches (u: 0.36 -> 0.80)
        n_locked = 0
        if u > 0.36:
            sw_p = smoothstep((u - 0.38) / 0.40)
            sy0 = ty(y0)
            od.line([(0, sy0), (W, sy0)], fill=(255, 209, 102, 235), width=4)
            scan_x = -ext_x + (2.0 * ext_x) * sw_p
            sx_bar = tx(scan_x)
            od.line([(sx_bar, sy0 - 150), (sx_bar, sy0 + 150)], fill=(0, 245, 212, 235), width=4)
            for px, _py in zip(in_x.tolist(), in_y.tolist(), strict=True):
                if px <= scan_x:
                    sp_x = tx(px)
                    od.ellipse(
                        [sp_x - 3.5, sy0 - 3.5, sp_x + 3.5, sy0 + 3.5],
                        fill=(255, 236, 153, 215),
                    )
            # Draw crawling golden arches as the scan line sweeps past each triple center!
            for x0_w, x1_w, x2_w in crawl_triples:
                if x1_w <= scan_x:
                    n_locked += 1
                    age = max(0.0, scan_x - x1_w)
                    flash = max(0.0, 1.0 - age / 1.15)
                    al = int(42 + 198 * flash)
                    lw = 4 if flash > 0.35 else 2
                    for xa, xb, base_c in (
                        (x0_w, x1_w, (255, 209, 102)),
                        (x1_w, x2_w, (247, 127, 0)),
                    ):
                        sxa, sxb = tx(xa), tx(xb)
                        rr = (sxb - sxa) * 0.5
                        if rr >= 4.0:
                            mx = (sxa + sxb) * 0.5
                            pts_a = [
                                (
                                    mx - rr * math.cos(math.pi * k / 24.0),
                                    sy0 - rr * math.sin(math.pi * k / 24.0),
                                )
                                for k in range(25)
                            ]
                            od.line(pts_a, fill=(*base_c, al), width=lw, joint="curve")

        if u < 0.37:
            draw_hud(
                od,
                "D₂ Symmetry Reduction",
                "17,562 lines  →  4,449 bijective orbits  (3.95× exact)",
                accent=(76, 201, 240),
            )
        elif u < 0.74:
            draw_hud(
                od,
                f"Crawling Golden Sections · Orbit 3265  ({n_locked:3d} shown)",
                "67,901 points  ·  C99 two-pointer  ·  60-digit mpmath filter",
                accent=(0, 245, 212),
            )
        else:
            draw_hud(
                od,
                "Exact SymPy Certification",
                "46,534,968 golden sections  ·  0 false positives",
                accent=(255, 209, 102),
            )

        comp = Image.alpha_composite(blended.convert("RGBA"), ov).convert("RGB")
        if fidx in sample_idxs:
            contact_frames.append((t_s, comp.copy()))
        stdin.write(comp.tobytes())

    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet(contact_frames, contact_path, title=f"Act 3 · Discernment ({dur_s:.1f}s)")
    print(f"Act 3 complete ({n_frames}f, {dur_s:.1f}s) -> {mp4_path}")


if __name__ == "__main__":
    main()
