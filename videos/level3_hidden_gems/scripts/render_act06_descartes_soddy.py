"""Act 06 (QHD 1440p): Exact Descartes 4-Circle Kisses & Soddy Circles + Seed B DAG."""

from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_GALAXY_SCRIPTS = _HERE.parents[1] / "level3_galaxy" / "scripts"
for _p in (_HERE, _GALAXY_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from discovery_qhd_common import disc, draw_ancestor_dag_layers, draw_l1_vesica  # noqa: E402
from hg_common import (  # noqa: E402
    FPS,
    SEGMENTS_DIR,
    H,
    W,
    clamp01,
    close_ffmpeg_writer,
    contact_indices,
    cue_window,
    draw_hud,
    draw_layer_legend,
    load_act_timing,
    log_lerp,
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
    worker_count,
)
from render_sample_k_descartes_soddy import _prepare_data  # noqa: E402

from geometor.levels.field_render import _load_font  # noqa: E402

_STATE: dict[str, object] = {}


def _init_worker(data: dict[str, object]) -> None:
    global _STATE
    _STATE = data


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    dur = float(_STATE["dur"])  # type: ignore[arg-type]
    t_eight = float(_STATE["t_eight"])  # type: ignore[arg-type]
    t_zoom = float(_STATE["t_zoom"])  # type: ignore[arg-type]
    t_law = float(_STATE["t_law"])  # type: ignore[arg-type]

    ctx: dict[str, object] = _STATE["ctx"]  # type: ignore[assignment]
    csigs: np.ndarray = ctx["csigs"]  # type: ignore[assignment]
    quads: list[tuple[int, int, int, int]] = _STATE["quads"]  # type: ignore[assignment]
    l2_seeds: set[str] = _STATE["l2_seeds"]  # type: ignore[assignment]
    kiss_pts: list[tuple[float, float]] = _STATE["kiss_pts"]  # type: ignore[assignment]

    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")

    if t_s < t_zoom:
        sc = 112.0 * (1.0 - 0.04 * smoothstep(t_s / max(t_zoom, 0.5)))
        cx_w, cy_w = 0.0, 0.0
    else:
        zu = smoothstep((t_s - t_zoom) / 3.0)
        sc = log_lerp(107.5, 168.0, zu)
        cx_w = 0.65 * zu
        cy_w = 0.0

    def tx(x: float) -> float:
        return W * 0.5 + (x - cx_w) * sc

    def ty(y: float) -> float:
        return H * 0.49 - (y - cy_w) * sc

    if t_s < t_zoom + 2.4:
        fade_out = 1.0 - smoothstep((t_s - (t_zoom - 0.2)) / 2.2)
        if t_s >= t_eight:
            qp = clamp01((t_s - t_eight) / max(0.70 * (t_zoom - t_eight), 1.5))
            n_show = int(round(qp * len(quads)))
            seen_big: set[int] = set()
            soddy_ids: set[int] = set()
            for q in quads[:n_show]:
                for cid in q:
                    cx_i, cy_i, r_i = (
                        float(csigs[cid, 0]),
                        float(csigs[cid, 1]),
                        float(csigs[cid, 2]),
                    )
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
                cx_i, cy_i, r_i = (
                    float(csigs[sid, 0]),
                    float(csigs[sid, 1]),
                    float(csigs[sid, 2]),
                )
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

    if t_s < t_zoom + 0.2:
        draw_l1_vesica(od, tx, ty, sc, alpha=1.0, show_labels=True)

    if t_s >= t_zoom:
        a_l2 = smoothstep((t_s - (t_zoom + 0.8)) / 2.0)
        n_ap, n_al, n_ac = draw_ancestor_dag_layers(
            ctx, od, l2_seeds, [], tx, ty, sc,
            a_l1=1.0, a_l2=a_l2, a_l3=0.0, cx_w=cx_w, cy_w=cy_w, max_label_dist=4.5,
        )
        span_z = max(t_law - t_zoom, 2.0)
        circ_specs = [
            (12, (76, 201, 240), 22, t_zoom + 0.25 * span_z),
            (816, (76, 201, 240), 22, t_zoom + 0.38 * span_z),
            (821, (76, 201, 240), 22, t_zoom + 0.51 * span_z),
            (404, (255, 209, 102), 88, t_zoom + 0.65 * span_z),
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
        tp = clamp01((t_s - (t_zoom + 0.72 * span_z)) / 1.2)
        if tp > 0.02:
            tpts = [(tx(float(csigs[c, 0])), ty(float(csigs[c, 1]))) for c in (12, 816, 821)]
            od.polygon(tpts, outline=(196, 181, 253, int(215 * tp)), width=3)

        if t_s >= t_law - 1.2:
            f_t = _load_font(26, bold=True)
            for idx, (kx, ky) in enumerate(kiss_pts):
                kp = clamp01((t_s - (t_law - 1.2 + idx * 0.42)) / 0.45)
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
                ox, oy = (
                    (-34.0, -10.0)
                    if idx == 0
                    else ((18.0, 18.0) if idx == 4 else (16.0, -16.0))
                )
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
            alpha=smoothstep((t_s - (t_zoom + 1.2)) / 1.0),
            width_px=420,
        )

    h_a = min(smoothstep(t_s / 0.5), smoothstep((dur - t_s) / 0.7))
    if t_s < t_eight:
        draw_hud(
            od,
            "Level 2 · Zero 3-Kisses, Zero 4-Kisses",
            "Mutually externally tangent circle quadruplets emerge only in Level 3",
            accent=(255, 77, 255),
            alpha=h_a,
        )
    elif t_s < t_zoom:
        draw_hud(
            od,
            "Level 3 · All 8 Exact Descartes 4-Circle Kisses",
            "Gold: Seeds A & B  ·  Teal: hubs I, R, H, P  ·  residual = 0.00e+00",
            accent=(0, 245, 212),
            alpha=h_a,
        )
    elif t_s < t_law:
        draw_hud(
            od,
            "Seed B Quad [C12, C404, C816, C821] · Full Ancestor DAG",
            "Centers C, B, W2, B3 traced recursively back to seeds A and B",
            accent=(76, 201, 240),
            alpha=h_a,
        )
    else:
        draw_hud(
            od,
            "Descartes' Circle Theorem · 2∑k² = (∑k)² = 16 + 8√3",
            "k = (1/√3, 1/√3, 1/√3, 2+√3)  ·  All 6 exact kissing points T₁–T₆",
            accent=(255, 209, 102),
            alpha=h_a,
        )

    return canvas.tobytes()


def main() -> None:
    """Render Act 06 (Descartes 4-Circle Kisses & Soddy Circles) aligned to timeline.json."""
    t0 = time.perf_counter()
    act = load_act_timing("descartes_soddy")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_06_descartes_soddy_contact.png"

    c_eight = cue_window(act, "EIGHT_QUADS", dur * 0.16, dur * 0.48)
    c_zoom = cue_window(act, "SEED_B_DAG", c_eight[1], dur * 0.74)
    c_law = cue_window(act, "DESCARTES_LAW", c_zoom[1], dur)

    data = _prepare_data()
    data["dur"] = dur
    data["t_eight"] = c_eight[0]
    data["t_zoom"] = c_zoom[0]
    data["t_law"] = c_law[0]

    c_idxs = contact_indices(n_frames)
    c_frames: list[tuple[float, Image.Image]] = []
    proc, stdin = open_ffmpeg_writer(mp4_path)
    with Pool(processes=worker_count(8), initializer=_init_worker, initargs=(data,)) as pool:
        for fidx, raw in enumerate(pool.imap(_render_frame, range(n_frames), chunksize=6)):
            stdin.write(raw)
            if fidx in c_idxs:
                c_frames.append((fidx / FPS, Image.frombytes("RGB", (W, H), raw)))
    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(c_frames, sheet_path)
    print(f"Act 06 done ({n_frames}f) in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
