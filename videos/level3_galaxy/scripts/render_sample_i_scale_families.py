"""Render 24s native 2560x1440 vignette sweeping all 6 Level 3 radical scale families."""

from __future__ import annotations

import math
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels.field_render import (  # noqa: E402
    SCALE_FAMILY_SPECS,
    _compose_chromatic_dominant,
    _load_font,
    _normalize_family_field,
    accum_segments,
    classify_scale_family,
)
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

W, H = 2560, 1440
BW, BH = 2880, 1620
FPS = 30
DURATION_S = 24.0
N_FRAMES = int(FPS * DURATION_S)
EXT_X = 20.0
EXT_Y = EXT_X * (BH / BW)
PHI = (1.0 + math.sqrt(5.0)) / 2.0

# Exact beat schedule: (t_start, t_end, family_idx_or_-1_for_composite)
BEATS: tuple[tuple[float, float, int], ...] = (
    (0.0, 3.2, 0),    # Gold: Rational Q * phi^n
    (3.2, 6.4, 1),    # Emerald: Hexagonal sqrt(3) * Q * phi^n
    (6.4, 9.6, 2),    # Cyan: Diagonal sqrt(2) * Q * phi^n
    (9.6, 12.8, 3),   # Violet: Hex-Diagonal sqrt(6) * Q * phi^n
    (12.8, 16.0, 4),  # Orange: Pentagonal sqrt(5), sqrt(15) * Q * phi^n
    (16.0, 18.5, 5),  # Magenta: Golden-Hex sqrt(7 - 3*phi) * phi^n
    (18.5, 24.0, -1), # Chromatic Composite
)

COMP_WEIGHTS = (0.72, 0.78, 0.78, 0.72, 0.72, 1.15)


def _smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def _accumulate_layers() -> tuple[list[np.ndarray], list[int], int]:
    """Stream all 4,449 orbit .npz files once into 6 native HDR float32 buffers."""
    sections_dir = _REPO / "runs" / "runpod_l3_waves" / "sections"
    n_fams = len(SCALE_FAMILY_SPECS)
    bufs = [np.zeros((BH, BW), dtype=np.float32) for _ in range(n_fams)]
    counts = [0] * n_fams
    total = 0

    for npz_path in sorted(sections_dir.glob("orbit_*.npz")):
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


def _layer_weights(t_s: float) -> tuple[list[float], int, float]:
    """Return smooth crossfaded weights across the 6 families plus active beat id & HUD alpha."""
    fade_w = 0.55
    weights = [0.0] * 6
    active_fidx = -1
    hud_alpha = 1.0

    for idx, (t0, t1, fidx) in enumerate(BEATS):
        if t0 <= t_s < t1 or (idx == len(BEATS) - 1 and t_s >= t0):
            active_fidx = fidx
            fin = _smoothstep((t_s - t0) / 0.42)
            fout = _smoothstep((t1 - t_s) / 0.38) if idx < len(BEATS) - 1 else 1.0
            hud_alpha = min(fin, fout)
            break

    # Crossfade each solo beat cleanly
    for idx, (t0, t1, fidx) in enumerate(BEATS):
        if fidx >= 0:
            w_in = _smoothstep((t_s - (t0 - fade_w * 0.5)) / fade_w) if idx > 0 else _smoothstep(
                t_s / 0.65
            )
            w_out = 1.0 - _smoothstep((t_s - (t1 - fade_w * 0.5)) / fade_w)
            weights[fidx] = max(weights[fidx], w_in * w_out)
        else:
            # Chromatic composite ramps smoothly over [18.1, 19.6]
            wc = _smoothstep((t_s - 18.1) / 1.5)
            for k in range(6):
                weights[k] = max(weights[k], wc * COMP_WEIGHTS[k])

    return weights, active_fidx, hud_alpha


def _synth_audio(wav_path: Path) -> None:
    """Synthesize warm 48 kHz stereo drone with golden-harmonic transitions per family."""
    sr = 48000
    n = int(sr * DURATION_S)
    t = np.linspace(0.0, DURATION_S, n, endpoint=False, dtype=np.float64)
    left = (
        0.15 * np.sin(2.0 * math.pi * 73.42 * t)
        + 0.08 * np.sin(2.0 * math.pi * 110.0 * t)
        + 0.04 * np.sin(2.0 * math.pi * 146.83 * t)
    )
    right = (
        0.15 * np.sin(2.0 * math.pi * 73.48 * t)
        + 0.08 * np.sin(2.0 * math.pi * 110.10 * t)
        + 0.04 * np.sin(2.0 * math.pi * 146.92 * t)
    )

    chime_freqs = (293.66, 369.99, 440.00, 523.25, 587.33, 739.99)
    chime_times = (0.15, 3.2, 6.4, 9.6, 12.8, 16.0)
    for idx, (tc, freq) in enumerate(zip(chime_times, chime_freqs, strict=True)):
        i0 = int(tc * sr)
        dt = t[i0:] - tc
        env = (1.0 - np.exp(-dt * 45.0)) * np.exp(-dt / 1.35)
        tone = 0.095 * env * (
            np.sin(2.0 * math.pi * freq * dt) + 0.35 * np.sin(2.0 * math.pi * freq * 2.0 * dt)
        )
        pan = 0.25 + 0.5 * (idx / 5.0)
        left[i0:] += tone * math.sqrt(1.0 - pan)
        right[i0:] += tone * math.sqrt(pan)

    # Full-spectrum golden composite chord at t = 18.5s
    i0 = int(18.5 * sr)
    dt = t[i0:] - 18.5
    env_c = (1.0 - np.exp(-dt * 12.0)) * np.exp(-dt / 4.2)
    for freq, amp in (
        (146.83, 0.065),
        (220.00, 0.060),
        (293.66, 0.070),
        (369.99, 0.055),
        (440.00, 0.065),
        (440.00 * PHI, 0.045),
    ):
        tone = amp * env_c * np.sin(2.0 * math.pi * freq * dt)
        left[i0:] += tone
        right[i0:] += tone

    fi, fo = int(0.8 * sr), int(2.2 * sr)
    em = np.ones(n)
    em[:fi] = np.sin(np.linspace(0.0, math.pi * 0.5, fi)) ** 2
    em[-fo:] = np.cos(np.linspace(0.0, math.pi * 0.5, fo)) ** 2
    left *= em
    right *= em
    pk = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    g = (10.0 ** (-3.0 / 20.0)) / pk
    pcm = np.clip(
        np.stack([left * g, right * g], axis=-1) * 32767.0, -32768, 32767
    ).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _crop_zoom(img_arr: np.ndarray, zoom: float) -> Image.Image:
    """Center-crop from (BW, BH) buffer at zoom >= 1.0 and resize smoothly to 2560x1440."""
    cw = max(W // 2, min(BW, int(round(BW / zoom))))
    ch = max(H // 2, min(BH, int(round(BH / zoom))))
    x0 = (BW - cw) // 2
    y0 = (BH - ch) // 2
    crop = img_arr[y0 : y0 + ch, x0 : x0 + cw]
    im = Image.fromarray(crop, mode="RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.Resampling.BILINEAR)
    return im


def main() -> None:
    """Render Sample I (Scale Families 1440p) + contact sheet."""
    t_start = time.perf_counter()
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_i_scale_families_1440p.mp4"
    wav_path = out_dir / "sample_i_scale_audio.wav"
    contact_path = out_dir / "sample_i_scale_contact.png"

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

    # Subtle shared aspect-correct Vesica overlay layer pre-rendered at BWxBH
    ves_img = Image.new("RGBA", (BW, BH), (0, 0, 0, 0))
    vd = ImageDraw.Draw(ves_img)
    sx = (BW - 1) / (2.0 * EXT_X)
    sy = (BH - 1) / (2.0 * EXT_Y)
    rx = 1.0 * sx
    ry = 1.0 * sy
    for cx_v in (-0.5, 0.5):
        px = (cx_v + EXT_X) * sx
        py = EXT_Y * sy
        vd.ellipse([px - rx, py - ry, px + rx, py + ry], outline=(255, 255, 255, 92), width=2)
    ves_arr = np.asarray(ves_img, dtype=np.float32)
    ves_a = (ves_arr[:, :, 3:4] / 255.0)
    ves_rgb = ves_arr[:, :, :3] * ves_a

    _synth_audio(wav_path)

    f_t = _load_font(36, bold=True)
    f_s = _load_font(24, bold=False)
    f_lg = _load_font(20, bold=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    base_bg = np.array([5.0, 7.0, 12.0], dtype=np.float32)
    contact_idxs = {48, 144, 240, 432, 516, 660}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(N_FRAMES):
        t_s = fidx / FPS
        wts, active_fidx, hud_a = _layer_weights(t_s)
        comp = np.broadcast_to(base_bg, (BH, BW, 3)).copy()
        if t_s < 18.1:
            for k in range(6):
                if wts[k] > 1e-4:
                    comp += layers[k] * wts[k]
        else:
            wc = _smoothstep((t_s - 18.1) / 1.5)
            comp += layers[5] * (1.0 - wc) + composite_layer * wc
        comp += ves_rgb
        frame_u8 = np.clip(comp, 0.0, 255.0).astype(np.uint8)

        # Gentle breathing zoom on solo beats; smooth pull-out on final composite!
        if t_s < 18.5:
            zoom = 1.24 + 0.08 * math.sin(math.pi * (t_s / 18.5))
        else:
            pu = _smoothstep((t_s - 18.5) / 5.5)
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

        # Quiet top-right family swatch legend during composite climax
        if t_s >= 18.5:
            la = _smoothstep((t_s - 18.5) / 0.8)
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
                od.rectangle(
                    [lx0, yy + 4, lx0 + 22, yy + 22],
                    fill=(*rk, int(245 * la)),
                )
                od.text(
                    (lx0 + 34, yy),
                    str(sp_k["short"]),
                    fill=(235, 240, 248, int(238 * la)),
                    font=f_lg,
                )

        raw = frm.tobytes()
        proc.stdin.write(raw)
        if fidx in contact_idxs:
            contact_frames.append((t_s, frm.copy()))

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg failed: {err[-800:]}")

    # 3x2 contact sheet
    tw_c, th_c, pad = 640, 360, 12
    sheet = Image.new("RGB", (3 * tw_c + 4 * pad, 2 * th_c + 3 * pad), (5, 7, 12))
    sd = ImageDraw.Draw(sheet)
    fn = _load_font(16, bold=True)
    for i, (ts, im) in enumerate(contact_frames[:6]):
        r, c = divmod(i, 3)
        px, py = pad + c * (tw_c + pad), pad + r * (th_c + pad)
        sheet.paste(im.resize((tw_c, th_c), Image.Resampling.LANCZOS), (px, py))
        sd.rectangle([px + 10, py + 8, px + 118, py + 34], fill=(5, 7, 12))
        sd.text((px + 18, py + 12), f"t = {ts:4.1f}s", fill=(255, 209, 102), font=fn)
    sheet.save(contact_path)
    print(f"Sample I done in {time.perf_counter() - t_start:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
