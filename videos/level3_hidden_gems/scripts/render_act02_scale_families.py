"""Act 02 (QHD 1440p): Radical Scale Families — Color by Algebraic Scale mod Q*phi^n."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from hg_common import (  # noqa: E402
    FPS,
    SECTIONS_DIR,
    SEGMENTS_DIR,
    H,
    W,
    close_ffmpeg_writer,
    contact_indices,
    cue_window,
    load_act_timing,
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
)

from geometor.levels.field_render import (  # noqa: E402
    SCALE_FAMILY_SPECS,
    _compose_chromatic_dominant,
    _load_font,
    _normalize_family_field,
    accum_segments,
    classify_scale_family,
)
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

BW, BH = 2880, 1620
EXT_X = 20.0
EXT_Y = EXT_X * (BH / BW)
COMP_WEIGHTS = (0.72, 0.78, 0.78, 0.72, 0.72, 1.15)


def _accumulate_layers() -> tuple[list[np.ndarray], list[int], int]:
    """Stream all 4,449 orbit .npz files once into 6 native HDR float32 buffers."""
    n_fams = len(SCALE_FAMILY_SPECS)
    bufs = [np.zeros((BH, BW), dtype=np.float32) for _ in range(n_fams)]
    counts = [0] * n_fams
    total = 0

    for npz_path in sorted(SECTIONS_DIR.glob("orbit_*.npz")):
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_s = data["pt_s"]
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            mult = int(data["multiplicity"])
        _, _, longs, _ = extract_progressive_ranges_from_triples(
            tri, pt_s, min_segments=3, top_min_segments=3
        )
        if not longs:
            continue

        gx0: list[list[float]] = [[] for _ in range(n_fams)]
        gy0: list[list[float]] = [[] for _ in range(n_fams)]
        gx1: list[list[float]] = [[] for _ in range(n_fams)]
        gy1: list[list[float]] = [[] for _ in range(n_fams)]
        for item in longs:
            pts = item["point_indices"]
            assert isinstance(pts, list)
            total += mult
            sc = [float(pt_s[i]) for i in pts]
            g0 = min(abs(sc[j + 1] - sc[j]) for j in range(len(sc) - 1))
            fidx = classify_scale_family(g0)
            if fidx < 0:
                continue
            counts[fidx] += mult
            p0, p1 = pts[0], pts[-1]
            gx0[fidx].append(float(pt_x[p0]))
            gy0[fidx].append(float(pt_y[p0]))
            gx1[fidx].append(float(pt_x[p1]))
            gy1[fidx].append(float(pt_y[p1]))

        wt_val = float(mult) / 4.0
        for fidx in range(n_fams):
            if not gx0[fidx]:
                continue
            w_arr = np.full(len(gx0[fidx]), wt_val, dtype=np.float32)
            accum_segments(
                bufs[fidx],
                np.asarray(gx0[fidx]),
                np.asarray(gy0[fidx]),
                np.asarray(gx1[fidx]),
                np.asarray(gy1[fidx]),
                w_arr,
                xmin=-EXT_X,
                xmax=EXT_X,
                ymin=-EXT_Y,
                ymax=EXT_Y,
                reflect_d2=True,
            )

    return bufs, counts, total


def _crop_zoom(img_arr: np.ndarray, zoom: float) -> Image.Image:
    cw = max(W // 2, min(BW, int(round(BW / zoom))))
    ch = max(H // 2, min(BH, int(round(BH / zoom))))
    x0 = (BW - cw) // 2
    y0 = (BH - ch) // 2
    im = Image.fromarray(img_arr[y0 : y0 + ch, x0 : x0 + cw], mode="RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.Resampling.BILINEAR)
    return im


def main() -> None:
    """Render Act 02 (Radical Scale Families) aligned to timeline.json."""
    t_start = time.perf_counter()
    act = load_act_timing("scale_families")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_02_scale_families_contact.png"

    c_comp = cue_window(act, "CHROMATIC_ATLAS", dur * 0.72, dur)
    t_comp_start = max(dur * 0.62, min(dur * 0.78, c_comp[0]))

    # Distribute 6 solo families cleanly across [0, t_comp_start]
    step = t_comp_start / 6.0
    beats: list[tuple[float, float, int]] = [
        (i * step, (i + 1) * step, i) for i in range(6)
    ]
    beats.append((t_comp_start, dur, -1))

    print("Accumulating 6 radical scale-family HDR layers at 2880x1620...")
    bufs, counts, total = _accumulate_layers()
    print(f"Accumulated in {time.perf_counter() - t_start:.1f}s (total k>=3: {total:,})")

    norms: list[np.ndarray] = []
    layers: list[np.ndarray] = []
    for i in range(6):
        ni = _normalize_family_field(bufs[i])
        if ni is None:
            ni = np.zeros((BH, BW), dtype=np.float32)
        norms.append(ni)
        rgb_t = SCALE_FAMILY_SPECS[i]["rgb"]
        assert isinstance(rgb_t, tuple)
        hot = np.power(np.clip((ni - 0.72) / 0.28, 0.0, 1.0), 1.6)
        lyr = np.empty((BH, BW, 3), dtype=np.float32)
        lyr[:, :, 0] = ni * rgb_t[0] + hot * (255.0 - rgb_t[0]) * 0.65
        lyr[:, :, 1] = ni * rgb_t[1] + hot * (255.0 - rgb_t[1]) * 0.65
        lyr[:, :, 2] = ni * rgb_t[2] + hot * (255.0 - rgb_t[2]) * 0.65
        layers.append(lyr)
    del bufs
    composite_layer = _compose_chromatic_dominant(layers, norms) - np.array(
        [5.0, 7.0, 12.0], dtype=np.float32
    )
    del norms

    # Pre-render subtle Vesica reference overlay
    ves_img = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    vd = ImageDraw.Draw(ves_img)
    sx = (BW - 1) / (2.0 * EXT_X)
    sy = (BH - 1) / (2.0 * EXT_Y)
    for cx_v in (-0.5, 0.5):
        px = (cx_v + EXT_X) * sx
        py = EXT_Y * sy
        vd.ellipse([px - sx, py - sy, px + sx, py + sy], outline=(255, 255, 255, 92), width=2)
    ves_arr = np.asarray(ves_img, dtype=np.float32)
    ves_rgb = ves_arr[:, :, :3] * (ves_arr[:, :, 3:4] / 255.0)

    f_t = _load_font(36, bold=True)
    f_s = _load_font(24, bold=False)
    f_lg = _load_font(20, bold=True)
    base_bg = np.array([5.0, 7.0, 12.0], dtype=np.float32)
    fade_w = 0.55

    c_idxs = contact_indices(n_frames)
    c_frames: list[tuple[float, Image.Image]] = []
    proc, stdin = open_ffmpeg_writer(mp4_path)

    for fidx in range(n_frames):
        t_s = fidx / FPS
        weights = [0.0] * 6
        active_fidx = -1
        hud_a = 1.0
        for idx, (t0_b, t1_b, f_id) in enumerate(beats):
            if t0_b <= t_s < t1_b or (idx == len(beats) - 1 and t_s >= t0_b):
                active_fidx = f_id
                fin = smoothstep((t_s - t0_b) / 0.42)
                fout = smoothstep((t1_b - t_s) / 0.38) if idx < len(beats) - 1 else 1.0
                hud_a = min(fin, fout)
                break
        for idx, (t0_b, t1_b, f_id) in enumerate(beats):
            if f_id >= 0:
                w_in = (
                    smoothstep((t_s - (t0_b - fade_w * 0.5)) / fade_w)
                    if idx > 0
                    else smoothstep(t_s / 0.65)
                )
                w_out = 1.0 - smoothstep((t_s - (t1_b - fade_w * 0.5)) / fade_w)
                weights[f_id] = max(weights[f_id], w_in * w_out)
            else:
                wc = smoothstep((t_s - (t_comp_start - 0.4)) / 1.5)
                for k in range(6):
                    weights[k] = max(weights[k], wc * COMP_WEIGHTS[k])

        comp = np.broadcast_to(base_bg, (BH, BW, 3)).copy()
        if t_s < t_comp_start - 0.4:
            for k in range(6):
                if weights[k] > 1e-4:
                    comp += layers[k] * weights[k]
        else:
            wc = smoothstep((t_s - (t_comp_start - 0.4)) / 1.5)
            comp += layers[5] * (1.0 - wc) + composite_layer * wc
        comp += ves_rgb
        frame_u8 = np.clip(comp, 0.0, 255.0).astype(np.uint8)

        if t_s < t_comp_start:
            zoom = 1.24 + 0.08 * math.sin(math.pi * (t_s / max(t_comp_start, 1.0)))
        else:
            pu = smoothstep((t_s - t_comp_start) / max(dur - t_comp_start, 1.0))
            zoom = 1.32 - 0.30 * pu

        frm = _crop_zoom(frame_u8, zoom)
        od = ImageDraw.Draw(frm, "RGBA")

        if active_fidx >= 0:
            spec = SCALE_FAMILY_SPECS[active_fidx]
            acc = spec["rgb"]
            assert isinstance(acc, tuple)
            pct = (100.0 * counts[active_fidx] / total) if total else 0.0
            title = str(spec["label"])
            sub = f"{counts[active_fidx]:,} ranges ({pct:.2f}%)  ·  {spec['formula']}"
        else:
            acc = (255, 209, 102)
            sum_six = sum(counts)
            pct_six = (100.0 * sum_six / total) if total else 0.0
            title = "All 6 Radical Scale Families · Chromatic Composite"
            sub = f"{sum_six:,} / {total:,} ranges ({pct_six:.1f}%)  ·  Woven modulo ℚ · φⁿ"

        a_int = int(255 * max(0.0, min(1.0, hud_a)))
        if a_int > 6:
            tw = max(od.textlength(title, font=f_t), od.textlength(sub, font=f_s))
            od.rectangle(
                [48, H - 148, min(W - 48, 84 + int(tw) + 46), H - 44],
                fill=(5, 7, 12, int(192 * hud_a)),
            )
            od.rectangle([48, H - 148, 54, H - 44], fill=(*acc, a_int))
            od.text((76, H - 134), title, fill=(248, 249, 250, a_int), font=f_t)
            od.text((76, H - 84), sub, fill=(*acc, int(235 * hud_a)), font=f_s)

        if t_s >= t_comp_start:
            la = smoothstep((t_s - t_comp_start) / 0.8)
            lx0, ly0 = W - 360, 44
            od.rectangle(
                [lx0 - 16, ly0 - 12, W - 36, ly0 + 6 * 34 + 10],
                fill=(5, 7, 12, int(185 * la)),
            )
            for k in range(6):
                sp_k = SCALE_FAMILY_SPECS[k]
                rk = sp_k["rgb"]
                assert isinstance(rk, tuple)
                yy = ly0 + k * 34
                od.rectangle([lx0, yy + 4, lx0 + 22, yy + 22], fill=(*rk, int(245 * la)))
                od.text(
                    (lx0 + 34, yy),
                    str(sp_k["short"]),
                    fill=(235, 240, 248, int(238 * la)),
                    font=f_lg,
                )

        stdin.write(frm.tobytes())
        if fidx in c_idxs:
            c_frames.append((t_s, frm.copy()))

    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(c_frames, sheet_path)
    print(f"Act 02 done ({n_frames}f) in {time.perf_counter() - t_start:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
