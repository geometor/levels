"""Render 24s native 2560x1440 vignette of golden sections crawling up orbit 3265."""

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
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

W, H = 2560, 1440
FPS = 30
DURATION_S = 24.0
N_FRAMES = int(FPS * DURATION_S)
PHI = (1.0 + math.sqrt(5.0)) / 2.0

_DATA: dict[str, object] = {}


def _smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def _load_data() -> dict[str, object]:
    npz = _REPO / "runs" / "runpod_l3_waves" / "sections" / "orbit_3265.npz"
    with np.load(npz) as d:
        tri = d["triples"]
        pt_s = d["pt_s"]
        pt_x = d["pt_x"]
        pt_y = d["pt_y"]
    _, _, longs, _ = extract_progressive_ranges_from_triples(
        tri, pt_s, min_segments=14, top_min_segments=14
    )
    exp_pts = next(it for it in longs if it["direction"] == "expanding")["point_indices"]
    exp_x = [float(pt_x[i]) for i in exp_pts]
    y0 = float(pt_y[exp_pts[0]])

    # Curate 140 golden triples spaced UNIFORMLY in x across [-1.8, +18.0] (not clustered!)
    x0 = pt_x[tri[:, 0]]
    x1 = pt_x[tri[:, 1]]
    x2 = pt_x[tri[:, 2]]
    sp_w = x2 - x0
    ok = (x0 >= -2.5) & (x2 <= 22.0) & (sp_w >= 0.22) & (sp_w <= 6.5)
    idxs = np.flatnonzero(ok)
    mids = x1[idxs]
    chosen: list[int] = []
    used: set[int] = set()
    for target_x in np.linspace(-1.4, 17.0, 140):
        best_j = int(np.argmin(np.abs(mids - target_x)))
        # Step outward to avoid duplicates in sparse regions
        if best_j in used:
            ord_near = np.argsort(np.abs(mids - target_x))
            for cand in ord_near[:40]:
                if int(cand) not in used:
                    best_j = int(cand)
                    break
        used.add(best_j)
        chosen.append(int(idxs[best_j]))
    chosen.sort(key=lambda ti: float(pt_x[tri[ti, 1]]))
    triples = [
        (float(pt_x[tri[ti, 0]]), float(pt_x[tri[ti, 1]]), float(pt_x[tri[ti, 2]]))
        for ti in chosen
    ]
    pts_in = pt_x[(pt_x >= -3.0) & (pt_x <= 30.0)]
    if len(pts_in) > 1600:
        pts_in = pts_in[np.linspace(0, len(pts_in) - 1, 1600, dtype=int)]
    return {"triples": triples, "exp_x": exp_x, "y0": y0, "pts": pts_in.tolist()}


def _init_worker(data: dict[str, object]) -> None:
    global _DATA
    _DATA = data


def _draw_arch(
    od: ImageDraw.ImageDraw,
    sx0: float,
    sx1: float,
    sy: float,
    col: tuple[int, int, int, int],
    fill_a: int,
    lw: int,
    progress: float = 1.0,
    *,
    draw_tip: bool = True,
) -> None:
    p = max(0.0, min(1.0, progress))
    if p <= 0.005:
        return
    r = 0.5 * (sx1 - sx0)
    if r < 2.0 or sx1 < -80 or sx0 > W + 80:
        return
    mx = 0.5 * (sx0 + sx1)
    n_seg = max(6, int(math.ceil(28 * p)))
    max_a = math.pi * p
    pts = [
        (mx - r * math.cos(max_a * k / n_seg), sy - r * math.sin(max_a * k / n_seg))
        for k in range(n_seg + 1)
    ]
    if fill_a > 0 and p >= 0.99:
        od.polygon(pts, fill=(col[0], col[1], col[2], fill_a))
    od.line(pts, fill=col, width=lw, joint="curve")
    if draw_tip and 0.01 < p < 0.99:
        tx_t, ty_t = pts[-1]
        od.ellipse([tx_t - 11, ty_t - 11, tx_t + 11, ty_t + 11], fill=(col[0], col[1], col[2], 95))
        od.ellipse([tx_t - 5, ty_t - 5, tx_t + 5, ty_t + 5], fill=(255, 250, 232, 255))


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    u = t_s / DURATION_S
    triples: list[tuple[float, float, float]] = _DATA["triples"]  # type: ignore[assignment]
    exp_x: list[float] = _DATA["exp_x"]  # type: ignore[assignment]
    pts: list[float] = _DATA["pts"]  # type: ignore[assignment]

    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")
    f_t = _load_font(36, bold=True)
    f_s = _load_font(24, bold=False)

    # Crawling golden triples up the line (u: 0.0 -> 0.74)
    n_tri = len(triples)
    active_f = (u / 0.74) * n_tri if u < 0.74 else float(n_tri)
    n_locked = min(n_tri, int(active_f))
    fade_ghost = 1.0 - 0.72 * _smoothstep((u - 0.72) / 0.16)

    # Camera tracks the active triple smoothly so every single frame is alive with golden arches!
    cur_mid = triples[max(0, min(n_tri - 1, n_locked - 1))][1]
    if u < 0.72:
        cu = _smoothstep(u / 0.72)
        cx = cur_mid * 0.85 + 0.5
        half_x = 3.8 + 3.4 * cu
    else:
        cu = _smoothstep((u - 0.72) / 0.28)
        cx_start = triples[-1][1] * 0.85 + 0.5
        cx = cx_start + (14.7 - cx_start) * cu
        half_x = 7.2 + (16.2 - 7.2) * cu

    scale = W / (2.0 * half_x)
    sy = H * 0.66

    def tx(xw: float) -> float:
        return W * 0.5 + (xw - cx) * scale

    # Carrier line & faint vertical symmetry axis x = 0
    od.line([(tx(0.0), 0), (tx(0.0), H)], fill=(76, 201, 240, 95), width=2)
    od.line([(0, sy), (W, sy)], fill=(139, 233, 253, 195), width=3)

    for px in pts:
        sx = tx(px)
        if 0 <= sx <= W:
            od.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=(148, 163, 184, 120))

    for ti in range(n_locked):
        x0_w, x1_w, x2_w = triples[ti]
        age = active_f - ti
        flash = max(0.0, 1.0 - age / 9.0)
        al = int((48 + 204 * flash) * (fade_ghost if flash < 0.25 else 1.0))
        fa = int((8 + 26 * flash) * fade_ghost)
        lw = 5 if flash > 0.35 else 2
        s0, s1, s2 = tx(x0_w), tx(x1_w), tx(x2_w)
        hop_t = min(2.0, max(0.0, age * 1.15))
        p1 = min(1.0, hop_t)
        p2 = max(0.0, hop_t - 1.0)
        _draw_arch(od, s0, s1, sy, (255, 214, 110, al), fa if p1 >= 0.99 else 0, lw, p1)
        if p2 > 0.005:
            _draw_arch(od, s1, s2, sy, (247, 138, 18, al), fa if p2 >= 0.99 else 0, lw, p2)
        if flash > 0.25:
            od.line([(s0, sy), (s0 + (s1 - s0) * p1, sy)], fill=(255, 214, 110, int(255 * flash)), width=8)  # noqa: E501
            if p2 > 0.005:
                od.line([(s1, sy), (s1 + (s2 - s1) * p2, sy)], fill=(247, 138, 18, int(255 * flash)), width=8)  # noqa: E501
            for qx in (s0, s1, s2):
                od.ellipse([qx - 7, sy - 7, qx + 7, sy + 7], fill=(255, 248, 224, int(255 * flash)))

    # Climax: full k=14 Lucas-29 ladder hops strictly point-to-point P0 -> P14 (u >= 0.70)
    if u >= 0.70:
        hop_14 = _smoothstep((u - 0.70) / 0.22) * 14.0
        for m in range(14):
            mp = max(0.0, min(1.0, hop_14 - m))
            if mp <= 0.005:
                continue
            s0, s1 = tx(exp_x[m]), tx(exp_x[m + 1])
            col = (255, 218, 118, 250) if m % 2 == 0 else (247, 138, 18, 250)
            fill_a = int(34 * max(0.0, min(1.0, (hop_14 - (m + 1.0)) / 0.5)))
            _draw_arch(od, s0, s1, sy, col, fill_a, 5, mp)
            od.line([(s0, sy), (s0 + (s1 - s0) * mp, sy)], fill=col, width=9)
            od.ellipse([s0 - 6, sy - 6, s0 + 6, sy + 6], fill=(255, 248, 224, 255))
        if hop_14 >= 13.95:
            s_end = tx(exp_x[-1])
            od.ellipse([s_end - 8, sy - 8, s_end + 8, sy + 8], fill=(255, 248, 224, 255))

    # Museum HUD
    if u < 0.72:
        title = f"Crawling Golden Sections · Orbit 3265  ({n_locked:3d} / {n_tri})"
        sub = "Carrier line y = √3/(2φ)  ·  exact golden triples locking sequentially"
        acc = (0, 245, 212)
    else:
        title = "Record k = 14 Progressive Ladder · Span L₇ = 29"
        sub = "15 collinear vertices  ·  φ⁻⁸ … 1 … φ⁵  ·  ×521 from smallest step to largest"
        acc = (255, 209, 102)
    tw = max(od.textlength(title, font=f_t), od.textlength(sub, font=f_s))
    od.rectangle([48, H - 144, min(W - 48, 84 + int(tw) + 46), H - 44], fill=(5, 7, 12, 192))
    od.rectangle([48, H - 144, 54, H - 44], fill=(*acc, 245))
    od.text((76, H - 130), title, fill=(248, 249, 250, 245), font=f_t)
    od.text((76, H - 82), sub, fill=(*acc, 235), font=f_s)
    return canvas.tobytes()


def _synth_audio(wav_path: Path) -> None:
    sr = 48000
    n = int(sr * DURATION_S)
    t = np.linspace(0.0, DURATION_S, n, endpoint=False, dtype=np.float64)
    left = 0.16 * np.sin(2.0 * math.pi * 73.42 * t) + 0.09 * np.sin(2.0 * math.pi * 110.0 * t)
    right = 0.16 * np.sin(2.0 * math.pi * 73.49 * t) + 0.09 * np.sin(2.0 * math.pi * 110.11 * t)
    # Soft crystalline plucks climbing a golden pentatonic shimmer
    scale_f = [293.66, 329.63, 369.99, 440.00, 493.88, 587.33, 659.25, 739.99, 880.00]
    for i in range(42):
        tc = 0.3 + i * 0.41
        if tc >= DURATION_S - 1.5:
            break
        freq = scale_f[i % len(scale_f)]
        i0 = int(tc * sr)
        dt = t[i0:] - tc
        env = (1.0 - np.exp(-dt * 80.0)) * np.exp(-dt / 0.55)
        tone = 0.065 * env * np.sin(2.0 * math.pi * freq * dt)
        pan = 0.25 + 0.5 * (i / 42.0)
        left[i0:] += tone * math.sqrt(1.0 - pan)
        right[i0:] += tone * math.sqrt(pan)
    # Warm climax chord at t = 17.0s
    for freq in (293.66, 440.00, 587.33, 587.33 * PHI):
        i0 = int(17.0 * sr)
        dt = t[i0:] - 17.0
        env = (1.0 - np.exp(-dt * 30.0)) * np.exp(-dt / 3.2)
        tone = 0.09 * env * np.sin(2.0 * math.pi * freq * dt)
        left[i0:] += tone
        right[i0:] += tone
    fi, fo = int(1.2 * sr), int(2.4 * sr)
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
    """Render Sample H (Crawling Goldens 1440p) + contact sheet."""
    t0 = time.perf_counter()
    data = _load_data()
    out_dir = _REPO / "videos" / "level3_galaxy" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "sample_h_crawling_goldens_1440p.mp4"
    wav_path = out_dir / "sample_h_crawling_audio.wav"
    contact_path = out_dir / "sample_h_crawling_contact.png"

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
    c_idxs = {60, 180, 320, 460, 560, 680}
    c_frames: list[tuple[float, Image.Image]] = []
    with Pool(processes=n_workers, initializer=_init_worker, initargs=(data,)) as pool:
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
    print(f"Sample H done in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
