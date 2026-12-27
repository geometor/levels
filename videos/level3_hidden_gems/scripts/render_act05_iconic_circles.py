"""Act 05 (QHD 1440p): Iconic Polygon Host Circles C0 (24-gon), C13 (15-gon), C26 (10-gon)."""

from __future__ import annotations

import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_GALAXY_SCRIPTS = _HERE.parents[1] / "level3_galaxy" / "scripts"
for _p in (_HERE, _GALAXY_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from discovery_qhd_common import draw_ancestor_dag_layers  # noqa: E402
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
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
    worker_count,
)
from render_sample_j_iconic_circles import _prepare_data  # noqa: E402

_STATE: dict[str, object] = {}


def _init_worker(data: dict[str, object]) -> None:
    global _STATE
    _STATE = data


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    ctx: dict[str, object] = _STATE["ctx"]  # type: ignore[assignment]
    panels: list[dict[str, object]] = _STATE["panels"]  # type: ignore[assignment]
    wins: list[tuple[float, float]] = _STATE["wins"]  # type: ignore[assignment]

    pidx = 0
    for i, (t0_w, t1_w) in enumerate(wins):
        if t_s < t1_w or i == len(wins) - 1:
            pidx = i
            break
    t0_p, t1_p = wins[pidx]
    u = clamp01((t_s - t0_p) / max(t1_p - t0_p, 0.5))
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

    cp = clamp01((u - 0.20) / 0.15)
    if cp > 0.01:
        rp = r_c * sc
        od.ellipse(
            [tx(cx_c) - rp, ty(cy_c) - rp, tx(cx_c) + rp, ty(cy_c) + rp],
            fill=(0, 245, 212, int(14 * cp)),
            outline=(0, 245, 212, int(240 * cp)),
            width=4,
        )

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
        width_px=420,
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
    """Render Act 05 (Iconic Polygon Host Circles) aligned to timeline.json."""
    t0 = time.perf_counter()
    act = load_act_timing("iconic_circles")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_05_iconic_circles_contact.png"

    c0 = cue_window(act, "HOST_C0_24", 0.0, dur / 3.0)
    c13 = cue_window(act, "HOST_C13_15", c0[1], 2.0 * dur / 3.0)
    c26 = cue_window(act, "HOST_C26_10", c13[1], dur)
    wins = [(0.0, c13[0]), (c13[0], c26[0]), (c26[0], dur)]

    data = _prepare_data()
    data["wins"] = wins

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
    print(f"Act 05 done ({n_frames}f) in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
