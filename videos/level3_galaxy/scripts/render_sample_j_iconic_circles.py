"""Sample J (30s 1440p): Iconic Polygon Host Circles C0 (24-gon), C13 (15-gon), C26 (10-gon)."""

from __future__ import annotations

import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from discovery_qhd_common import (  # noqa: E402
    FPS,
    SAMPLES_DIR,
    H,
    W,
    clamp01,
    disc,
    draw_ancestor_dag_layers,
    draw_hud,
    draw_layer_legend,
    encode_frames_with_audio,
    smoothstep,
    synth_harmonic_audio,
)

DURATION_S = 30.0
N_FRAMES = int(FPS * DURATION_S)
_STATE: dict[str, object] = {}


def _prepare_data() -> dict[str, object]:
    ctx = disc._load_context()
    csigs: np.ndarray = ctx["csigs"]  # type: ignore[assignment]
    specs = [
        (0, 24, 0.0, "C0 · Vesica A (R = 1) · Exact 24-gon",
         "Also hosts 3, 4, 6, 8, 12-gons  ·  13 L2 pts · 12 minimal L3 lines"),
        (13, 15, 78.0, "C13 · E (R = √3) · Exact 15-gon (Euclid IV.16)",
         "Pentadecagon + inscribed 3-gon (magenta) & 5-gon (amber) · 12 L2 pts · 8 L3 lines"),
        (26, 10, 90.0, "C26 · A (R = √3) · Exact 10-gon & 5-gon",
         "Also hosts 3, 4, 6, 8, 12, 24-gons  ·  11 L2 pts · 6 minimal L3 lines"),
    ]
    panels: list[dict[str, object]] = []
    for cid, n, phase, title, sub in specs:
        verts, lids, l2_seeds = disc._draw_ngon_trace(ctx, cid, n, phase)
        cx_c, cy_c, r_c = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
        panels.append(
            {
                "cid": cid,
                "n": n,
                "cx": cx_c,
                "cy": cy_c,
                "r": r_c,
                "verts": verts,
                "lids": lids,
                "seeds": l2_seeds,
                "title": title,
                "sub": sub,
            }
        )
    return {"ctx": ctx, "panels": panels}


def _init_worker(data: dict[str, object]) -> None:
    global _STATE
    _STATE = data


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    ctx: dict[str, object] = _STATE["ctx"]  # type: ignore[assignment]
    panels: list[dict[str, object]] = _STATE["panels"]  # type: ignore[assignment]
    pidx = 0 if t_s < 10.0 else (1 if t_s < 20.0 else 2)
    u = (t_s - pidx * 10.0) / 10.0
    pan = panels[pidx]

    cx_c = float(pan["cx"])  # type: ignore[arg-type]
    cy_c = float(pan["cy"])  # type: ignore[arg-type]
    r_c = float(pan["r"])  # type: ignore[arg-type]
    n = int(pan["n"])  # type: ignore[arg-type]
    verts: list[tuple[float, float]] = pan["verts"]  # type: ignore[assignment]
    lids: list[int] = pan["lids"]  # type: ignore[assignment]
    seeds: set[str] = pan["seeds"]  # type: ignore[assignment]

    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")
    sc = (420.0 / r_c) * (1.0 + 0.04 * math.sin(u * math.pi))

    def tx(x: float) -> float:
        return W * 0.5 + (x - cx_c) * sc

    def ty(y: float) -> float:
        return H * 0.49 - (y - cy_c) * sc

    a_l1 = smoothstep(u / 0.10)
    a_l2 = smoothstep((u - 0.08) / 0.18)
    a_l3 = clamp01((u - 0.24) / 0.26)
    n_ap, n_al, n_ac = draw_ancestor_dag_layers(
        ctx, od, seeds, lids, tx, ty, sc,
        a_l1=a_l1, a_l2=a_l2, a_l3=a_l3, cx_w=cx_c, cy_w=cy_c, max_label_dist=r_c * 1.48,
    )

    # Host circle
    cp = clamp01((u - 0.20) / 0.15)
    if cp > 0.01:
        rp = r_c * sc
        od.ellipse(
            [tx(cx_c) - rp, ty(cy_c) - rp, tx(cx_c) + rp, ty(cy_c) + rp],
            fill=(0, 245, 212, int(14 * cp)),
            outline=(0, 245, 212, int(240 * cp)),
            width=4,
        )

    # Inscribed sub-polygons (C13: 3-gon & 5-gon; C26: 5-gon)
    sub_p = clamp01((u - 0.68) / 0.20)
    if sub_p > 0.02:
        if n == 15:
            p3 = [(tx(verts[i][0]), ty(verts[i][1])) for i in range(0, 15, 5)]
            p5 = [(tx(verts[i][0]), ty(verts[i][1])) for i in range(0, 15, 3)]
            od.polygon(p3, outline=(255, 77, 255, int(210 * sub_p)), width=3)
            od.polygon(p5, outline=(247, 127, 0, int(235 * sub_p)), width=4)
        elif n == 10:
            p5 = [(tx(verts[i][0]), ty(verts[i][1])) for i in range(0, 10, 2)]
            od.polygon(p5, outline=(247, 127, 0, int(235 * sub_p)), width=4)

    # Primary n-gon stroked sequentially point to point!
    poly_p = clamp01((u - 0.44) / 0.34)
    if poly_p > 0.01:
        for k in range(n):
            ek = clamp01(poly_p * n - k)
            if ek <= 0.01:
                continue
            p0 = (tx(verts[k][0]), ty(verts[k][1]))
            p1 = (tx(verts[(k + 1) % n][0]), ty(verts[(k + 1) % n][1]))
            pe = (p0[0] + (p1[0] - p0[0]) * ek, p0[1] + (p1[1] - p0[1]) * ek)
            od.line([p0, pe], fill=(255, 209, 102, 250), width=5)
        if poly_p >= 0.99:
            od.polygon(
                [(tx(vx), ty(vy)) for vx, vy in verts],
                fill=(255, 209, 102, int(20 * clamp01((u - 0.78) / 0.14))),
            )

    # Vertices
    if u > 0.38:
        for k, (vx, vy) in enumerate(verts):
            vp = clamp01((u - (0.38 + 0.25 * (k / n))) / 0.08)
            if vp <= 0.02:
                continue
            sx, sy = tx(vx), ty(vy)
            od.ellipse(
                [sx - 6, sy - 6, sx + 6, sy + 6],
                fill=(248, 249, 250, int(255 * vp)),
                outline=(5, 7, 12, int(255 * vp)),
                width=2,
            )

    draw_layer_legend(
        od,
        [
            ((255, 77, 255), "L1 Vesica (A, B)"),
            ((139, 92, 246), f"L2 DAG: {n_ap} pts, {n_al} ln, {n_ac} circ"),
            ((0, 245, 212), f"L3 Host C{pan['cid']} + {len(lids)} cut lines"),
            ((255, 209, 102), f"Exact {n}-gon vertices"),
        ],
        alpha=smoothstep(u / 0.08),
    )

    fade_h = min(smoothstep(u / 0.06), smoothstep((1.0 - u) / 0.06))
    draw_hud(
        od,
        str(pan["title"]),
        str(pan["sub"]),
        accent=(255, 209, 102),
        alpha=fade_h,
    )
    return canvas.tobytes()


def main() -> None:
    """Render Sample J (Iconic Polygon Host Circles 1440p)."""
    t0 = time.perf_counter()
    data = _prepare_data()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    mp4 = SAMPLES_DIR / "sample_j_iconic_circles_1440p.mp4"
    wav = SAMPLES_DIR / "sample_j_iconic_audio.wav"
    sheet = SAMPLES_DIR / "sample_j_iconic_contact.png"

    chimes = [
        (0.5, 293.66, 0.11), (4.5, 440.00, 0.11), (8.0, 587.33, 0.11),
        (10.5, 329.63, 0.11), (14.5, 493.88, 0.11), (18.0, 659.25, 0.12),
        (20.5, 392.00, 0.11), (24.5, 587.33, 0.11), (28.0, 783.99, 0.12),
    ]
    synth_harmonic_audio(wav, DURATION_S, 73.42, chimes)
    n_workers = min(8, len(os.sched_getaffinity(0)))
    c_idxs = {90, 240, 390, 540, 690, 840}
    with Pool(processes=n_workers, initializer=_init_worker, initargs=(data,)) as pool:
        encode_frames_with_audio(
            mp4, wav, sheet,
            lambda: pool.imap(_render_frame, range(N_FRAMES), chunksize=6),
            N_FRAMES, c_idxs,
        )
    print(f"Iconic circles vignette done in {time.perf_counter() - t0:.1f}s -> {mp4}")


if __name__ == "__main__":
    main()
