"""Act 04 (QHD 1440p): Pentagons & Decagons Awaken + Seed A (C26) 4-Layer Ancestor DAG."""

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

from discovery_qhd_common import draw_ancestor_dag_layers, draw_l1_vesica  # noqa: E402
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
from render_sample_i_pentagons_awakening import _prepare_data  # noqa: E402

from geometor.levels.field_render import _load_font  # noqa: E402

_STATE: dict[str, object] = {}


def _init_worker(data: dict[str, object]) -> None:
    global _STATE
    _STATE = data


def _render_frame(fidx: int) -> bytes:
    t_s = fidx / FPS
    dur = float(_STATE["dur"])  # type: ignore[arg-type]
    t_bloom = float(_STATE["t_bloom"])  # type: ignore[arg-type]
    t_zoom = float(_STATE["t_zoom"])  # type: ignore[arg-type]
    t_lock = float(_STATE["t_lock"])  # type: ignore[arg-type]

    ctx: dict[str, object] = _STATE["ctx"]  # type: ignore[assignment]
    pentagons: list[tuple[str, float, float, float, float]] = _STATE["pentagons"]  # type: ignore[assignment]  # noqa: E501
    decagons: list[tuple[float, float, float]] = _STATE["decagons"]  # type: ignore[assignment]
    verts: list[tuple[float, float]] = _STATE["c26_verts"]  # type: ignore[assignment]
    lids: list[int] = _STATE["c26_lids"]  # type: ignore[assignment]
    l2_seeds: set[str] = _STATE["c26_seeds"]  # type: ignore[assignment]

    canvas = Image.new("RGB", (W, H), (5, 7, 12))
    od = ImageDraw.Draw(canvas, "RGBA")

    if t_s < t_zoom:
        sc = 74.0 * (1.0 - 0.06 * smoothstep(t_s / max(t_zoom, 0.5)))
        cx_w, cy_w = 0.0, 0.0
    else:
        zu = smoothstep((t_s - t_zoom) / 3.0)
        sc = log_lerp(69.5, 290.0, zu)
        cx_w = -0.5 * zu
        cy_w = 0.0

    def tx(x: float) -> float:
        return W * 0.5 + (x - cx_w) * sc

    def ty(y: float) -> float:
        return H * 0.5 - (y - cy_w) * sc

    if t_s < t_zoom + 0.5:
        a_l2_bg = (1.0 - smoothstep((t_s - (t_zoom - 1.0)) / 1.5)) * 0.45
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

    if t_bloom <= t_s < t_zoom + 2.4:
        fade_out = 1.0 - smoothstep((t_s - (t_zoom - 0.2)) / 2.2)
        bloom_p = clamp01((t_s - t_bloom) / max(0.65 * (t_zoom - t_bloom), 1.5))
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
        dec_p = clamp01((t_s - (t_bloom + 0.45 * (t_zoom - t_bloom))) / 2.4)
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

    if t_s < t_zoom + 0.2:
        draw_l1_vesica(od, tx, ty, sc, alpha=1.0, show_labels=True)

    if t_s >= t_zoom:
        a_l2 = smoothstep((t_s - (t_zoom + 0.8)) / 1.8)
        a_l3 = clamp01((t_s - (t_zoom + 2.8)) / 2.4)
        draw_ancestor_dag_layers(
            ctx, od, l2_seeds, lids, tx, ty, sc,
            a_l1=1.0, a_l2=a_l2, a_l3=a_l3, cx_w=cx_w, cy_w=cy_w, max_label_dist=4.5,
        )
        c26_p = clamp01((t_s - (t_zoom + 2.4)) / 1.6)
        if c26_p > 0.02:
            rp = math.sqrt(3.0) * sc
            od.ellipse(
                [tx(-0.5) - rp, ty(0.0) - rp, tx(-0.5) + rp, ty(0.0) + rp],
                fill=(0, 245, 212, int(14 * c26_p)),
                outline=(0, 245, 212, int(240 * c26_p)),
                width=4,
            )
        poly_p = clamp01((t_s - (t_lock - 1.2)) / 2.8)
        star_p = clamp01((t_s - (t_lock + 1.1)) / 2.4)
        if poly_p > 0.01:
            for k in range(5):
                ek = clamp01(poly_p * 5.0 - k)
                if ek <= 0.01:
                    continue
                p0 = (tx(verts[k][0]), ty(verts[k][1]))
                p1 = (tx(verts[(k + 1) % 5][0]), ty(verts[(k + 1) % 5][1]))
                pe = (p0[0] + (p1[0] - p0[0]) * ek, p0[1] + (p1[1] - p0[1]) * ek)
                od.line([p0, pe], fill=(255, 209, 102, 250), width=6)
            if poly_p >= 0.99:
                od.polygon(
                    [(tx(vx), ty(vy)) for vx, vy in verts],
                    fill=(255, 209, 102, int(26 * clamp01((t_s - (t_lock + 1.4)) / 1.2))),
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
        if t_s >= t_lock - 2.0:
            f_v = _load_font(26, bold=True)
            for k, (vx, vy) in enumerate(verts):
                vp = clamp01((t_s - (t_lock - 2.0 + k * 0.22)) / 0.4)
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
            alpha=smoothstep((t_s - (t_zoom + 1.2)) / 1.0),
            width_px=420,
        )

    h_a = min(smoothstep(t_s / 0.5), smoothstep((dur - t_s) / 0.7))
    if t_s < t_bloom:
        draw_hud(
            od,
            "Level 2 · Zero Pentagons, Zero Decagons",
            "Depth-1 square roots only — the Vesica cannot yet reach √(10 − 2√5)",
            accent=(255, 77, 255),
            alpha=h_a,
        )
    elif t_s < t_zoom:
        draw_hud(
            od,
            "Level 3 · 96 Axial Pentagons & 4 Exact Decagons Awaken",
            "Gold: 96 pentagons  ·  Cyan: C619, C620, C1013, C1242 exact decagons",
            accent=(255, 209, 102),
            alpha=h_a,
        )
    elif t_s < t_lock:
        draw_hud(
            od,
            "Seed A Pentagon on C26 (R = √3) · Full Ancestor DAG",
            "6 direct L2 pts (B, F, K4, L4, E7, F7)  ·  3 minimal L3 cutting lines",
            accent=(0, 245, 212),
            alpha=h_a,
        )
    else:
        draw_hud(
            od,
            "Exact Pentagon & Inscribed Pentagram · V₁ – V₅",
            "Every vertex traced recursively back to seeds A and B",
            accent=(255, 209, 102),
            alpha=h_a,
        )

    return canvas.tobytes()


def main() -> None:
    """Render Act 04 (Pentagons & Decagons Awaken) aligned to timeline.json."""
    t0 = time.perf_counter()
    act = load_act_timing("pentagons")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_04_pentagons_contact.png"

    c_bloom = cue_window(act, "NINETY_SIX_BLOOM", dur * 0.22, dur * 0.45)
    c_zoom = cue_window(act, "SEED_A_DAG", c_bloom[1], dur * 0.78)
    c_lock = cue_window(act, "PENTAGRAM_LOCK", c_zoom[1], dur)

    data = _prepare_data()
    data["dur"] = dur
    data["t_bloom"] = c_bloom[0]
    data["t_zoom"] = c_zoom[0]
    data["t_lock"] = c_lock[0]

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
    print(f"Act 04 done ({n_frames}f) in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
