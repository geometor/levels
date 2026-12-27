"""Sample K (24s 1440p): Exact Descartes 4-Circle Kisses & Soddy Circles + Seed B DAG."""

from __future__ import annotations

import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import sympy as sp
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
    draw_l1_vesica,
    draw_layer_legend,
    encode_frames_with_audio,
    log_lerp,
    smoothstep,
    synth_harmonic_audio,
)

from geometor.levels.field_render import _load_font  # noqa: E402

DURATION_S = 24.0
N_FRAMES = int(FPS * DURATION_S)
_STATE: dict[str, object] = {}


def _prepare_data() -> dict[str, object]:
    ctx = disc._load_context()
    csigs: np.ndarray = ctx["csigs"]  # type: ignore[assignment]
    circles_s: list[str] = ctx["circles_s"]  # type: ignore[assignment]
    quads = disc._find_descartes_quads(csigs)

    target_quad = [12, 404, 816, 821]
    l2_seeds: set[str] = set()
    for cid in target_quad:
        pid = disc._match_l2_id(ctx, float(csigs[cid, 0]), float(csigs[cid, 1]))
        if pid:
            l2_seeds.add(pid)
        c_sym = sp.sympify(circles_s[cid])
        cp_id = disc._match_l2_id(ctx, float(c_sym.center.x.evalf()), float(c_sym.center.y.evalf()))
        if cp_id:
            l2_seeds.add(cp_id)

    kiss_pts: list[tuple[float, float]] = []
    for i in range(4):
        for j in range(i + 1, 4):
            c1, c2 = target_quad[i], target_quad[j]
            x1, y1, r1 = float(csigs[c1, 0]), float(csigs[c1, 1]), float(csigs[c1, 2])
            x2, y2 = float(csigs[c2, 0]), float(csigs[c2, 1])
            d = math.hypot(x2 - x1, y2 - y1)
            kiss_pts.append((x1 + (x2 - x1) * (r1 / d), y1 + (y2 - y1) * (r1 / d)))

    return {
        "ctx": ctx,
        "quads": quads,
        "target_quad": target_quad,
        "l2_seeds": l2_seeds,
        "kiss_pts": kiss_pts,
    }


def _init_worker(data: dict[str, object]) -> None:
    global _STATE
    _STATE = data


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    ctx: dict[str, object] = _STATE["ctx"]  # type: ignore[assignment]
    csigs: np.ndarray = ctx["csigs"]  # type: ignore[assignment]
    quads: list[tuple[int, int, int, int]] = _STATE["quads"]  # type: ignore[assignment]
    tquad: list[int] = _STATE["target_quad"]  # type: ignore[assignment]
    l2_seeds: set[str] = _STATE["l2_seeds"]  # type: ignore[assignment]
    kiss_pts: list[tuple[float, float]] = _STATE["kiss_pts"]  # type: ignore[assignment]

    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")

    if t_s < 11.0:
        sc = 112.0 * (1.0 - 0.04 * smoothstep(t_s / 11.0))
        cx_w, cy_w = 0.0, 0.0
    else:
        zu = smoothstep((t_s - 11.0) / 3.0)
        sc = log_lerp(107.5, 168.0, zu)
        cx_w = 0.65 * zu
        cy_w = 0.0

    def tx(x: float) -> float:
        return W * 0.5 + (x - cx_w) * sc

    def ty(y: float) -> float:
        return H * 0.49 - (y - cy_w) * sc

    # Opening: Level 2 (0 kisses) -> bloom all 8 exact Descartes 4-circle kisses
    if t_s < 13.5:
        fade_out = 1.0 - smoothstep((t_s - 10.8) / 2.2)
        if 3.0 <= t_s:
            qp = clamp01((t_s - 3.0) / 6.5)
            n_show = int(round(qp * len(quads)))
            seen_big: set[int] = set()
            soddy_ids: set[int] = set()
            for q in quads[:n_show]:
                for cid in q:
                    cx_i, cy_i, r_i = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])  # noqa: E501
                    if r_i < 0.5:
                        soddy_ids.add(cid)
                    elif cid not in seen_big:
                        seen_big.add(cid)
                        rp = r_i * sc
                        od.ellipse(
                            [tx(cx_i) - rp, ty(cy_i) - rp, tx(cx_i) + rp, ty(cy_i) + rp],
                            fill=(76, 201, 240, int(10 * fade_out)),
                            outline=(76, 201, 240, int(155 * fade_out)),
                            width=2,
                        )
            f_id = _load_font(20, bold=True)
            for sid in sorted(soddy_ids):
                cx_i, cy_i, r_i = float(csigs[sid, 0]), float(csigs[sid, 1]), float(csigs[sid, 2])
                is_ab = abs(cy_i) < 1e-6 and abs(abs(cx_i) - 0.5) < 1e-6
                col = (255, 209, 102) if is_ab else (0, 245, 212)
                rp = r_i * sc
                od.ellipse(
                    [tx(cx_i) - rp, ty(cy_i) - rp, tx(cx_i) + rp, ty(cy_i) + rp],
                    fill=(*col, int(85 * fade_out)),
                    outline=(*col, int(245 * fade_out)),
                    width=3,
                )
                lbl = disc._match_l2_id(ctx, cx_i, cy_i) or f"C{sid}"
                od.text(
                    (tx(cx_i), ty(cy_i)),
                    lbl,
                    fill=(248, 249, 250, int(245 * fade_out)),
                    font=f_id,
                    anchor="mm",
                    stroke_width=3,
                    stroke_fill=(5, 7, 12, int(225 * fade_out)),
                )

    if t_s < 11.2:
        draw_l1_vesica(od, tx, ty, sc, alpha=1.0, show_labels=True)

    # Zoomed Seed B Quad [C12, C404, C816, C821] with full recursive ancestor DAG!
    if t_s >= 11.0:
        a_l2 = smoothstep((t_s - 11.8) / 2.0)
        n_ap, n_al, n_ac = draw_ancestor_dag_layers(
            ctx, od, l2_seeds, [], tx, ty, sc,
            a_l1=1.0, a_l2=a_l2, a_l3=0.0, cx_w=cx_w, cy_w=cy_w, max_label_dist=4.5,
        )
        # 3 outer r = sqrt(3) circles + inner Soddy C404 at B
        circ_specs = [
            (12, (76, 201, 240), 22, 13.6),
            (816, (76, 201, 240), 22, 14.3),
            (821, (76, 201, 240), 22, 15.0),
            (404, (255, 209, 102), 88, 16.0),
        ]
        for cid, col, fop, t0_c in circ_specs:
            cp = clamp01((t_s - t0_c) / 1.1)
            if cp <= 0.01:
                continue
            cx_i, cy_i, r_i = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
            rp = r_i * sc
            od.ellipse(
                [tx(cx_i) - rp, ty(cy_i) - rp, tx(cx_i) + rp, ty(cy_i) + rp],
                fill=(*col, int(fop * cp)),
                outline=(*col, int(248 * cp)),
                width=4,
            )
        # Equilateral triangle linking the 3 outer centers
        tp = clamp01((t_s - 16.8) / 1.4)
        if tp > 0.02:
            tpts = [(tx(float(csigs[c, 0])), ty(float(csigs[c, 1]))) for c in (12, 816, 821)]
            od.polygon(tpts, outline=(196, 181, 253, int(215 * tp)), width=3)

        # All 6 exact mutual kissing points T1..T6!
        if t_s >= 17.5:
            f_t = _load_font(26, bold=True)
            for idx, (kx, ky) in enumerate(kiss_pts):
                kp = clamp01((t_s - (17.5 + idx * 0.45)) / 0.45)
                if kp <= 0.02:
                    continue
                sx, sy = tx(kx), ty(ky)
                rr = 9.0 + 18.0 * max(0.0, 1.0 - kp)
                if kp < 0.9:
                    od.ellipse(
                        [sx - rr, sy - rr, sx + rr, sy + rr],
                        outline=(255, 224, 130, int(210 * (1.0 - kp))),
                        width=3,
                    )
                od.ellipse(
                    [sx - 8, sy - 8, sx + 8, sy + 8],
                    fill=(248, 249, 250, int(255 * kp)),
                    outline=(5, 7, 12, int(255 * kp)),
                    width=2,
                )
                ox, oy = (-34.0, -10.0) if idx == 0 else ((18.0, 18.0) if idx == 4 else (16.0, -16.0))  # noqa: E501
                od.text(
                    (sx + ox, sy + oy),
                    f"T{idx + 1}",
                    fill=(255, 209, 102, int(250 * kp)),
                    font=f_t,
                    anchor="mm",
                    stroke_width=3,
                    stroke_fill=(5, 7, 12, int(235 * kp)),
                )

        draw_layer_legend(
            od,
            [
                ((255, 77, 255), "L1 Vesica (A, B)"),
                ((139, 92, 246), f"L2 DAG: {n_ap} pts, {n_al} ln, {n_ac} circ"),
                ((76, 201, 240), "3 Outer r = √3 (C, W2, B3)"),
                ((255, 209, 102), "Inner Soddy r = 2−√3 + T₁–T₆"),
            ],
            alpha=smoothstep((t_s - 12.2) / 1.0),
        )

    if t_s < 3.0:
        draw_hud(
            od,
            "Level 2 · Zero 3-Kisses, Zero 4-Kisses",
            "Mutually externally tangent circle quadruplets emerge only in Level 3",
            accent=(255, 77, 255),
        )
    elif t_s < 11.0:
        draw_hud(
            od,
            "Level 3 · All 8 Exact Descartes 4-Circle Kisses",
            "Gold: Seeds A & B  ·  Teal: hubs I, R, H, P  ·  residual = 0.00e+00",
            accent=(0, 245, 212),
        )
    elif t_s < 17.5:
        draw_hud(
            od,
            "Seed B Quad [C12, C404, C816, C821] · Full Ancestor DAG",
            "Centers C, B, W2, B3 traced recursively back to seeds A and B",
            accent=(76, 201, 240),
        )
    else:
        draw_hud(
            od,
            "Descartes' Circle Theorem · 2∑k² = (∑k)² = 16 + 8√3",
            "k = (1/√3, 1/√3, 1/√3, 2+√3)  ·  All 6 exact kissing points T₁–T₆",
            accent=(255, 209, 102),
        )

    _ = tquad
    return canvas.tobytes()


def main() -> None:
    """Render Sample K (Descartes 4-Circle Kisses & Soddy Circles 1440p)."""
    t0 = time.perf_counter()
    data = _prepare_data()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    mp4 = SAMPLES_DIR / "sample_k_descartes_soddy_1440p.mp4"
    wav = SAMPLES_DIR / "sample_k_descartes_audio.wav"
    sheet = SAMPLES_DIR / "sample_k_descartes_contact.png"

    chimes = [
        (0.6, 293.66, 0.10), (3.6, 369.99, 0.10), (7.2, 440.00, 0.11),
        (13.6, 493.88, 0.11), (16.0, 587.33, 0.12), (18.0, 659.25, 0.11),
        (20.2, 880.00, 0.12),
    ]
    synth_harmonic_audio(wav, DURATION_S, 82.41, chimes)
    n_workers = min(8, len(os.sched_getaffinity(0)))
    c_idxs = {45, 195, 295, 450, 570, 675}
    with Pool(processes=n_workers, initializer=_init_worker, initargs=(data,)) as pool:
        encode_frames_with_audio(
            mp4, wav, sheet,
            lambda: pool.imap(_render_frame, range(N_FRAMES), chunksize=6),
            N_FRAMES, c_idxs,
        )
    print(f"Descartes vignette done in {time.perf_counter() - t0:.1f}s -> {mp4}")


if __name__ == "__main__":
    main()
