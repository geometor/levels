"""Sample I (24s 1440p): Pentagons & Decagons Awaken in Level 3 + Seed A (C26) DAG proof."""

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
    lsigs: np.ndarray = ctx["lsigs"]  # type: ignore[assignment]
    csigs: np.ndarray = ctx["csigs"]  # type: ignore[assignment]
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    c36, c72 = phi / 2.0, 1.0 / (2.0 * phi)
    vert_x = -lsigs[np.abs(lsigs[:, 1]) < 1e-10, 2] / lsigs[np.abs(lsigs[:, 1]) < 1e-10, 0]
    horiz_y = -lsigs[np.abs(lsigs[:, 0]) < 1e-10, 2] / lsigs[np.abs(lsigs[:, 0]) < 1e-10, 1]

    pentagons: list[tuple[str, float, float, float, float]] = []
    decagons: list[tuple[float, float, float]] = []
    for cid in range(len(csigs)):
        cx_i, cy_i, r_i = float(csigs[cid, 0]), float(csigs[cid, 1]), float(csigs[cid, 2])
        for sgn in (1.0, -1.0):
            if (
                np.min(np.abs(vert_x - (cx_i + sgn * r_i * c72))) < 1e-9
                and np.min(np.abs(vert_x - (cx_i - sgn * r_i * c36))) < 1e-9
                and np.min(np.abs(horiz_y - cy_i)) < 1e-9
            ):
                pentagons.append(("H", cx_i, cy_i, r_i, sgn))
            if (
                np.min(np.abs(horiz_y - (cy_i + sgn * r_i * c72))) < 1e-9
                and np.min(np.abs(horiz_y - (cy_i - sgn * r_i * c36))) < 1e-9
                and np.min(np.abs(vert_x - cx_i)) < 1e-9
            ):
                pentagons.append(("V", cx_i, cy_i, r_i, sgn))
        if (
            np.min(np.abs(vert_x - (cx_i + r_i * c72))) < 1e-9
            and np.min(np.abs(vert_x - (cx_i - r_i * c72))) < 1e-9
            and np.min(np.abs(vert_x - (cx_i + r_i * c36))) < 1e-9
            and np.min(np.abs(vert_x - (cx_i - r_i * c36))) < 1e-9
            and np.min(np.abs(horiz_y - cy_i)) < 1e-9
        ):
            decagons.append((cx_i, cy_i, r_i))

    verts, lids, l2_seeds = disc._draw_ngon_trace(ctx, 26, 5, 90.0)
    return {
        "ctx": ctx,
        "pentagons": pentagons,
        "decagons": decagons,
        "c26_verts": verts,
        "c26_lids": lids,
        "c26_seeds": l2_seeds,
    }


def _init_worker(data: dict[str, object]) -> None:
    global _STATE
    _STATE = data


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    ctx: dict[str, object] = _STATE["ctx"]  # type: ignore[assignment]
    pentagons: list[tuple[str, float, float, float, float]] = _STATE["pentagons"]  # type: ignore[assignment]  # noqa: E501
    decagons: list[tuple[float, float, float]] = _STATE["decagons"]  # type: ignore[assignment]
    verts: list[tuple[float, float]] = _STATE["c26_verts"]  # type: ignore[assignment]
    lids: list[int] = _STATE["c26_lids"]  # type: ignore[assignment]
    l2_seeds: set[str] = _STATE["c26_seeds"]  # type: ignore[assignment]

    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")

    if t_s < 11.0:
        # Wide view: Level 2 (0 pentagons) -> bloom all 96 pentagons + 4 decagons
        sc = 74.0 * (1.0 - 0.06 * smoothstep(t_s / 11.0))
        cx_w, cy_w = 0.0, 0.0
    else:
        # Smooth zoom into Seed A's C26 pentagon (R = sqrt(3))
        zu = smoothstep((t_s - 11.0) / 3.0)
        sc = log_lerp(69.5, 290.0, zu)
        cx_w = -0.5 * zu
        cy_w = 0.0

    def tx(x: float) -> float:
        return W * 0.5 + (x - cx_w) * sc

    def ty(y: float) -> float:
        return H * 0.5 - (y - cy_w) * sc

    # Faint L2 backdrop during opening
    if t_s < 11.5:
        a_l2_bg = (1.0 - smoothstep((t_s - 10.0) / 1.5)) * 0.45
        l2_circs: dict[str, tuple[float, float, float]] = ctx["l2_circs_xy"]  # type: ignore[assignment]  # noqa: E501
        for ccx, ccy, cr in l2_circs.values():
            rp = cr * sc
            if 4.0 < rp < 12000.0:
                sx, sy = tx(ccx), ty(ccy)
                od.ellipse(
                    [sx - rp, sy - rp, sx + rp, sy + rp],
                    outline=(139, 92, 246, int(72 * a_l2_bg)),
                    width=1,
                )

    # Wide bloom of all 96 pentagons + 4 decagons (t = 3.0 -> 11.0)
    if 3.0 <= t_s < 13.5:
        fade_out = 1.0 - smoothstep((t_s - 10.8) / 2.2)
        bloom_p = clamp01((t_s - 3.0) / 6.0)
        n_show = int(round(bloom_p * len(pentagons)))
        for idx in range(n_show):
            ori, cx_i, cy_i, r_i, sgn = pentagons[idx]
            base_a = 0.0 if (ori == "H" and sgn > 0) else math.pi
            if ori == "V":
                base_a = math.pi * 0.5 if sgn > 0 else -math.pi * 0.5
            pts = [
                (
                    tx(cx_i + r_i * math.cos(base_a + k * 2.0 * math.pi / 5.0)),
                    ty(cy_i + r_i * math.sin(base_a + k * 2.0 * math.pi / 5.0)),
                )
                for k in range(5)
            ]
            od.polygon(pts, outline=(255, 209, 102, int(86 * fade_out)), width=2)
        dec_p = clamp01((t_s - 6.8) / 2.4)
        for idx, (cx_i, cy_i, r_i) in enumerate(decagons):
            dp = clamp01(dec_p * 4.0 - idx * 0.7)
            if dp <= 0.02:
                continue
            rp = r_i * sc
            od.ellipse(
                [tx(cx_i) - rp, ty(cy_i) - rp, tx(cx_i) + rp, ty(cy_i) + rp],
                outline=(76, 201, 240, int(140 * dp * fade_out)),
                width=2,
            )
            dpts = [
                (
                    tx(cx_i + r_i * math.cos(k * math.pi / 5.0)),
                    ty(cy_i + r_i * math.sin(k * math.pi / 5.0)),
                )
                for k in range(10)
            ]
            od.polygon(
                dpts,
                fill=(76, 201, 240, int(18 * dp * fade_out)),
                outline=(76, 201, 240, int(230 * dp * fade_out)),
                width=3,
            )

    if t_s < 11.2:
        draw_l1_vesica(od, tx, ty, sc, alpha=1.0, show_labels=True)

    # Zoomed Seed A (C26, R=sqrt(3)) 4-layer ancestor DAG proof
    if t_s >= 11.0:
        a_l2 = smoothstep((t_s - 11.8) / 1.8)
        a_l3 = clamp01((t_s - 13.8) / 2.4)
        draw_ancestor_dag_layers(
            ctx, od, l2_seeds, lids, tx, ty, sc,
            a_l1=1.0, a_l2=a_l2, a_l3=a_l3, cx_w=cx_w, cy_w=cy_w, max_label_dist=4.5,
        )
        # Host circle C26
        c26_p = clamp01((t_s - 13.4) / 1.6)
        if c26_p > 0.02:
            rp = math.sqrt(3.0) * sc
            od.ellipse(
                [tx(-0.5) - rp, ty(0.0) - rp, tx(-0.5) + rp, ty(0.0) + rp],
                fill=(0, 245, 212, int(14 * c26_p)),
                outline=(0, 245, 212, int(240 * c26_p)),
                width=4,
            )
        # Pentagon edges & inscribed pentagram star
        poly_p = clamp01((t_s - 16.4) / 3.0)
        star_p = clamp01((t_s - 19.2) / 2.6)
        if poly_p > 0.01:
            n_seg = 5
            for k in range(n_seg):
                ek = clamp01(poly_p * n_seg - k)
                if ek <= 0.01:
                    continue
                p0 = (tx(verts[k][0]), ty(verts[k][1]))
                p1 = (tx(verts[(k + 1) % 5][0]), ty(verts[(k + 1) % 5][1]))
                pe = (p0[0] + (p1[0] - p0[0]) * ek, p0[1] + (p1[1] - p0[1]) * ek)
                od.line([p0, pe], fill=(255, 209, 102, 250), width=6)
            if poly_p >= 0.99:
                od.polygon(
                    [(tx(vx), ty(vy)) for vx, vy in verts],
                    fill=(255, 209, 102, int(26 * clamp01((t_s - 19.0) / 1.2))),
                )
        if star_p > 0.01:
            s_ord = [0, 2, 4, 1, 3]
            for k in range(5):
                ek = clamp01(star_p * 5.0 - k)
                if ek <= 0.01:
                    continue
                i0, i1 = s_ord[k], s_ord[(k + 1) % 5]
                p0 = (tx(verts[i0][0]), ty(verts[i0][1]))
                p1 = (tx(verts[i1][0]), ty(verts[i1][1]))
                pe = (p0[0] + (p1[0] - p0[0]) * ek, p0[1] + (p1[1] - p0[1]) * ek)
                od.line([p0, pe], fill=(247, 127, 0, 235), width=4)
        # Vertices V1..V5
        if t_s >= 15.6:
            f_v = _load_font(26, bold=True)
            for k, (vx, vy) in enumerate(verts):
                vp = clamp01((t_s - (15.6 + k * 0.22)) / 0.4)
                if vp <= 0.01:
                    continue
                sx, sy = tx(vx), ty(vy)
                od.ellipse(
                    [sx - 8, sy - 8, sx + 8, sy + 8],
                    fill=(248, 249, 250, int(255 * vp)),
                    outline=(5, 7, 12, int(255 * vp)),
                    width=2,
                )
                ang = math.radians(90.0 + k * 72.0)
                od.text(
                    (sx + 28 * math.cos(ang), sy - 28 * math.sin(ang)),
                    f"V{k + 1}",
                    fill=(255, 209, 102, int(250 * vp)),
                    font=f_v,
                    anchor="mm",
                    stroke_width=3,
                    stroke_fill=(5, 7, 12, int(235 * vp)),
                )

        draw_layer_legend(
            od,
            [
                ((255, 77, 255), "L1 Vesica (A, B)"),
                ((139, 92, 246), "L2 Ancestors (16 circ, 10 line)"),
                ((0, 245, 212), "L3 Host C26 + 3 cutting lines"),
                ((255, 209, 102), "Pentagon & Pentagram (V₁–V₅)"),
            ],
            alpha=smoothstep((t_s - 12.2) / 1.0),
        )

    # HUD timeline
    if t_s < 3.0:
        draw_hud(
            od,
            "Level 2 · Zero Pentagons, Zero Decagons",
            "Depth-1 square roots only — the Vesica cannot yet reach √(10 − 2√5)",
            accent=(255, 77, 255),
        )
    elif t_s < 11.0:
        draw_hud(
            od,
            "Level 3 · 96 Axial Pentagons & 4 Exact Decagons Awaken",
            "Gold: 96 pentagons  ·  Cyan: C619, C620, C1013, C1242 exact decagons",
            accent=(255, 209, 102),
        )
    elif t_s < 16.5:
        draw_hud(
            od,
            "Seed A Pentagon on C26 (R = √3) · Full Ancestor DAG",
            "6 direct L2 pts (B, F, K4, L4, E7, F7)  ·  3 minimal L3 cutting lines",
            accent=(0, 245, 212),
        )
    else:
        draw_hud(
            od,
            "Exact Pentagon & Inscribed Pentagram · V₁ – V₅",
            "Every vertex traced recursively back to seeds A and B",
            accent=(255, 209, 102),
        )

    return canvas.tobytes()


def main() -> None:
    """Render Sample I (Pentagons & Decagons Awakening 1440p)."""
    t0 = time.perf_counter()
    data = _prepare_data()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    mp4 = SAMPLES_DIR / "sample_i_pentagons_awakening_1440p.mp4"
    wav = SAMPLES_DIR / "sample_i_pentagons_audio.wav"
    sheet = SAMPLES_DIR / "sample_i_pentagons_contact.png"

    chimes = [
        (0.6, 261.63, 0.10), (3.4, 329.63, 0.10), (7.0, 392.00, 0.11),
        (11.6, 440.00, 0.11), (14.2, 523.25, 0.11), (16.8, 659.25, 0.12),
        (19.6, 783.99, 0.12),
    ]
    synth_harmonic_audio(wav, DURATION_S, 65.41, chimes)
    n_workers = min(8, len(os.sched_getaffinity(0)))
    c_idxs = {45, 180, 285, 435, 555, 675}
    with Pool(processes=n_workers, initializer=_init_worker, initargs=(data,)) as pool:
        encode_frames_with_audio(
            mp4, wav, sheet,
            lambda: pool.imap(_render_frame, range(N_FRAMES), chunksize=6),
            N_FRAMES, c_idxs,
        )
    print(f"Pentagons vignette done in {time.perf_counter() - t0:.1f}s -> {mp4}")


if __name__ == "__main__":
    main()
