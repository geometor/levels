"""Act 03 (QHD 1440p): Five D6 Rational Spread Stars & 10-Point Golden Super-Pencil Ring."""

from __future__ import annotations

import json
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
    ORBITS_JSONL,
    SECTIONS_DIR,
    SEGMENTS_DIR,
    SIGS_PATH,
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
)

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import (  # noqa: E402
    SPREAD_FAMILY_SPECS,
    _clip_line_to_box,
    _compose_dominant_specs,
    _gaussian_blur_2d,
    _load_font,
    _normalize_family_field,
    accum_lines,
    accum_points,
    accum_segments,
)

BW, BH = 2880, 1620
EXT_X = 11.2
EXT_Y = EXT_X * (BH / BW)
P_EXT_X = 8.4
P_EXT_Y = P_EXT_X * (BH / BW)
PHI = (1.0 + math.sqrt(5.0)) / 2.0
SQRT3 = math.sqrt(3.0)


def _crop_zoom(img_arr: np.ndarray, zoom: float) -> Image.Image:
    cw = max(W // 2, min(BW, int(round(BW / zoom))))
    ch = max(H // 2, min(BH, int(round(BH / zoom))))
    x0 = (BW - cw) // 2
    y0 = (BH - ch) // 2
    im = Image.fromarray(img_arr[y0 : y0 + ch, x0 : x0 + cw], mode="RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.Resampling.BILINEAR)
    return im


def _accumulate_spread_and_pencil_buffers() -> dict[str, object]:
    with np.load(SIGS_PATH) as data:
        lsigs = data["lsigs"]
    a_all = lsigs[:, 0].astype(np.float64)
    b_all = lsigs[:, 1].astype(np.float64)
    c_all = lsigs[:, 2].astype(np.float64)
    spread = (a_all * a_all) / (a_all * a_all + b_all * b_all)
    norm = np.hypot(a_all, b_all)
    an, bn, cn = a_all / norm, b_all / norm, c_all / norm

    recs = [
        json.loads(line)
        for line in ORBITS_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    line_goldens = np.zeros(len(lsigs), dtype=np.int64)
    for rec in recs:
        ng = int(rec["n_sections"])
        for li in rec["members"]:
            line_goldens[int(li)] = ng
    total_goldens = int(line_goldens.sum())
    line_wt = np.log1p(line_goldens.astype(np.float64)).astype(np.float32)

    # 1. Five D6 Spread Star HDR buffers
    n_sp = len(SPREAD_FAMILY_SPECS)
    line_bufs = [np.zeros((BH, BW), dtype=np.float32) for _ in range(n_sp)]
    pt_bufs = [np.zeros((BH, BW), dtype=np.float32) for _ in range(n_sp)]
    line_counts = [0] * n_sp
    golden_counts = [0] * n_sp
    tol = 1e-7

    for fidx, spec in enumerate(SPREAD_FAMILY_SPECS):
        targets = spec["spreads"]
        assert isinstance(targets, tuple)
        mask = np.zeros(len(lsigs), dtype=bool)
        for sv in targets:
            mask |= np.abs(spread - float(sv)) < tol
        idxs = np.flatnonzero(mask)
        line_counts[fidx] = int(idxs.size)
        golden_counts[fidx] = int(line_goldens[idxs].sum())
        if idxs.size > 0:
            accum_lines(
                line_bufs[fidx],
                a_all[idxs],
                b_all[idxs],
                c_all[idxs],
                xmin=-EXT_X,
                xmax=EXT_X,
                ymin=-EXT_Y,
                ymax=EXT_Y,
                weight=1.0,
            )
        for rec in recs:
            rep = int(rec["rep_line_idx"])
            if not mask[rep]:
                continue
            oid = int(rec["orbit_id"])
            mult = float(int(rec["multiplicity"]))
            npz_p = SECTIONS_DIR / f"orbit_{oid:04d}.npz"
            if not npz_p.exists():
                continue
            with np.load(npz_p) as dat:
                tri = dat["triples"]
                if len(tri) == 0:
                    continue
                pt_x = dat["pt_x"]
                pt_y = dat["pt_y"]
            cnts = np.bincount(tri.ravel(), minlength=len(pt_x)).astype(np.float32)
            nz = cnts > 0
            if np.any(nz):
                accum_points(
                    pt_bufs[fidx],
                    pt_x[nz],
                    pt_y[nz],
                    cnts[nz] * (mult / 4.0),
                    xmin=-EXT_X,
                    xmax=EXT_X,
                    ymin=-EXT_Y,
                    ymax=EXT_Y,
                    reflect_d2=True,
                )

    sp_norms: list[np.ndarray] = []
    sp_rgbs: list[tuple[int, int, int]] = []
    sp_layers: list[np.ndarray] = []
    for fidx, spec in enumerate(SPREAD_FAMILY_SPECS):
        rgb_t = spec["rgb"]
        assert isinstance(rgb_t, tuple)
        sp_rgbs.append(rgb_t)
        np_t = _normalize_family_field(pt_bufs[fidx])
        if np_t is None:
            np_t = np.zeros((BH, BW), dtype=np.float32)
        ln_bloom = line_bufs[fidx] + 0.45 * _gaussian_blur_2d(line_bufs[fidx], 0.9)
        hi_l = (
            float(np.percentile(ln_bloom[ln_bloom > 0], 99.0))
            if np.any(ln_bloom > 0)
            else 1.0
        )
        ln_n = np.clip(ln_bloom / max(hi_l, 1e-6), 0.0, 1.0)
        comb = np.clip(np_t * 0.88 + ln_n * 0.36, 0.0, 1.0).astype(np.float32)
        sp_norms.append(comb)
        hot = np.power(np.clip((comb - 0.72) / 0.28, 0.0, 1.0), 1.6)
        lyr = np.empty((BH, BW, 3), dtype=np.float32)
        lyr[:, :, 0] = comb * rgb_t[0] + hot * (255.0 - rgb_t[0]) * 0.65
        lyr[:, :, 1] = comb * rgb_t[1] + hot * (255.0 - rgb_t[1]) * 0.65
        lyr[:, :, 2] = comb * rgb_t[2] + hot * (255.0 - rgb_t[2]) * 0.65
        sp_layers.append(lyr)

    sp_comp = _compose_dominant_specs(
        sp_norms, sp_rgbs, hue_gamma=2.4, boosts=(1.0, 1.12, 1.18, 1.02, 1.08)
    ).astype(np.float32)

    # 2. Top 10-Point Golden Super-Pencil Ring HDR buffers
    m2 = build_level(2)
    l2_xy: dict[str, tuple[float, float]] = {
        m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points
    }
    groups: list[tuple[str, list[str], tuple[int, int, int]]] = [
        ("V, W", ["V", "W"], (255, 209, 102)),
        ("A6, E7, F8, L4", ["A6", "E7", "F8", "L4"], (76, 201, 240)),
        ("F7, G8, K4, Z5", ["F7", "G8", "K4", "Z5"], (46, 213, 155)),
    ]
    clipped = [
        _clip_line_to_box(float(an[i]), float(bn[i]), float(cn[i]), P_EXT_X)
        for i in range(len(lsigs))
    ]
    p_norms: list[np.ndarray] = []
    p_rgbs: list[tuple[int, int, int]] = []
    for _, pids, rgb_g in groups:
        p_rgbs.append(rgb_g)
        buf = np.zeros((BH, BW), dtype=np.float32)
        hit = np.zeros(len(lsigs), dtype=bool)
        for pid in pids:
            hx, hy = l2_xy[pid]
            hit |= np.abs(an * hx + bn * hy + cn) < 1e-8
        xs0, ys0, xs1, ys1, ws = [], [], [], [], []
        for li in np.flatnonzero(hit):
            seg = clipped[int(li)]
            if seg is None:
                continue
            xs0.append(seg[0])
            ys0.append(seg[1])
            xs1.append(seg[2])
            ys1.append(seg[3])
            ws.append(float(line_wt[int(li)]))
        if xs0:
            accum_segments(
                buf,
                np.asarray(xs0),
                np.asarray(ys0),
                np.asarray(xs1),
                np.asarray(ys1),
                np.asarray(ws, dtype=np.float32),
                xmin=-P_EXT_X,
                xmax=P_EXT_X,
                ymin=-P_EXT_Y,
                ymax=P_EXT_Y,
            )
        bloom = buf + 0.50 * _gaussian_blur_2d(buf, 0.85)
        nz = bloom[bloom > 0.0]
        hi = float(np.percentile(nz, 99.7)) if nz.size > 0 else 1.0
        v = np.log1p(bloom * (7.0 / max(hi, 1e-6))) / math.log1p(7.0)
        p_norms.append(np.power(np.clip(v, 0.0, 1.0), 0.78).astype(np.float32))

    pencil_comp = _compose_dominant_specs(
        p_norms, p_rgbs, hue_gamma=2.2, boosts=(1.05, 1.0, 1.0)
    ).astype(np.float32)

    return {
        "sp_layers": sp_layers,
        "sp_comp": sp_comp,
        "sp_rgbs": sp_rgbs,
        "line_counts": line_counts,
        "golden_counts": golden_counts,
        "total_goldens": total_goldens,
        "n_lines": len(lsigs),
        "pencil_comp": pencil_comp,
        "groups": groups,
        "l2_xy": l2_xy,
    }


def main() -> None:
    """Render Act 03 (Rational Spread Stars & 10-Point Golden Super-Pencil Ring)."""
    t0 = time.perf_counter()
    act = load_act_timing("spreads_pencils")
    n_frames = int(act["n_frames"])  # type: ignore[arg-type]
    dur = float(act["duration_sec"])  # type: ignore[arg-type]
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    sheet_path = SEGMENTS_DIR / "act_03_spreads_pencils_contact.png"

    c_tw = cue_window(act, "TWISTED_AND_SPLIT", dur * 0.25, dur * 0.56)
    c_pr = cue_window(act, "PENCIL_RING", c_tw[1], dur * 0.80)
    c_eh = cue_window(act, "EMERGENT_HUBS", c_pr[1], dur)

    t_spreads_end = c_pr[0]
    t_sp_comp = max(c_tw[0] + 0.5, t_spreads_end - 3.6)
    t_eh_s = c_eh[0]

    print("Accumulating 5 D6 spread stars & 10-point golden super-pencil ring...")
    data = _accumulate_spread_and_pencil_buffers()
    print(f"Accumulated in {time.perf_counter() - t0:.1f}s")

    sp_layers: list[np.ndarray] = data["sp_layers"]  # type: ignore[assignment]
    sp_comp: np.ndarray = data["sp_comp"]  # type: ignore[assignment]
    line_counts: list[int] = data["line_counts"]  # type: ignore[assignment]
    golden_counts: list[int] = data["golden_counts"]  # type: ignore[assignment]
    total_goldens = int(data["total_goldens"])  # type: ignore[arg-type]
    n_lines = int(data["n_lines"])  # type: ignore[arg-type]
    pencil_comp: np.ndarray = data["pencil_comp"]  # type: ignore[assignment]
    groups: list[tuple[str, list[str], tuple[int, int, int]]] = data["groups"]  # type: ignore[assignment]  # noqa: E501
    l2_xy: dict[str, tuple[float, float]] = data["l2_xy"]  # type: ignore[assignment]

    emergent_hubs = [
        (sx * 1.5, sy * (SQRT3 / PHI)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
    ] + [
        (sx * 1.5, sy * (SQRT3 * PHI)) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
    ]

    solo_step = t_sp_comp / 5.0
    base_bg = np.array([5.0, 7.0, 12.0], dtype=np.float32)
    f_hub = _load_font(22, bold=True)
    fade_w = 0.50

    c_idxs = contact_indices(n_frames)
    c_frames: list[tuple[float, Image.Image]] = []
    proc, stdin = open_ffmpeg_writer(mp4_path)

    for fidx in range(n_frames):
        t_s = fidx / FPS
        if t_s < t_spreads_end + 0.6:
            # Spread-star phase
            if t_s < t_sp_comp:
                comp = np.broadcast_to(base_bg, (BH, BW, 3)).copy()
                active_i = min(4, int(t_s / solo_step))
                for i in range(5):
                    ti0, ti1 = i * solo_step, (i + 1) * solo_step
                    wi = (
                        smoothstep((t_s - (ti0 - fade_w * 0.5)) / fade_w)
                        if i > 0
                        else smoothstep(t_s / 0.55)
                    )
                    wo = 1.0 - smoothstep((t_s - (ti1 - fade_w * 0.5)) / fade_w)
                    w = wi * wo
                    if w > 1e-4:
                        comp += sp_layers[i] * w
                zoom = 1.18 + 0.06 * math.sin(math.pi * (t_s / max(t_sp_comp, 1.0)))
            else:
                wc = smoothstep((t_s - t_sp_comp) / 1.1)
                comp = base_bg + sp_layers[4] * (1.0 - wc) + (sp_comp - base_bg) * wc
                active_i = -1
                zoom = 1.18 - 0.14 * smoothstep((t_s - t_sp_comp) / max(t_spreads_end - t_sp_comp, 1.0))  # noqa: E501

            # Crossfade smoothly into Pencil Ring at t_spreads_end
            if t_s >= t_spreads_end - 0.6:
                xp = smoothstep((t_s - (t_spreads_end - 0.6)) / 1.2)
                comp = comp * (1.0 - xp) + pencil_comp * xp
            frm = _crop_zoom(np.clip(comp, 0.0, 255.0).astype(np.uint8), zoom)
        else:
            # Pencil ring + 8 emergent hubs phase
            pu = clamp01((t_s - t_spreads_end) / max(dur - t_spreads_end, 1.0))
            zoom = 1.06 + 0.10 * smoothstep(pu)
            frm = _crop_zoom(np.clip(pencil_comp, 0.0, 255.0).astype(np.uint8), zoom)
            active_i = -2

        od = ImageDraw.Draw(frm, "RGBA")

        if t_s < t_spreads_end:
            # Subtle Vesica reference
            sx_e = (W - 1) / (2.0 * (EXT_X / zoom))
            sy_e = (H - 1) / (2.0 * (EXT_Y / zoom))
            for cx_v in (-0.5, 0.5):
                px = W * 0.5 + cx_v * sx_e
                py = H * 0.5
                od.ellipse([px - sx_e, py - sy_e, px + sx_e, py + sy_e],
                           outline=(255, 255, 255, 86), width=2)

            if active_i >= 0:
                sp = SPREAD_FAMILY_SPECS[active_i]
                rgb_a = sp["rgb"]
                assert isinstance(rgb_a, tuple)
                pct = 100.0 * golden_counts[active_i] / total_goldens
                draw_hud(
                    od,
                    str(sp["label"]),
                    f"{line_counts[active_i]} lines · {golden_counts[active_i]:,} sections "
                    f"({pct:.2f}%) · {sp['formula']}",
                    accent=rgb_a,
                    alpha=smoothstep(t_s / 0.6),
                )
            else:
                tot_l = sum(line_counts)
                tot_g = sum(golden_counts)
                draw_hud(
                    od,
                    "Five Major D₆ Spread Stars · Chromatic Composite",
                    f"{tot_l} lines ({100.0 * tot_l / n_lines:.2f}%) carry "
                    f"{tot_g:,} golden sections ({100.0 * tot_g / total_goldens:.2f}%)",
                    accent=(0, 245, 212),
                )
                draw_layer_legend(
                    od,
                    [(s["rgb"], str(s["short"])) for s in SPREAD_FAMILY_SPECS],  # type: ignore[misc]  # noqa: E501
                    alpha=smoothstep((t_s - t_sp_comp) / 0.8),
                    width_px=380,
                )
        else:
            p_a = smoothstep((t_s - t_spreads_end) / 0.8)
            em_a = smoothstep((t_s - t_eh_s) / 1.1)
            sx_p = (W - 1) / (2.0 * (P_EXT_X / zoom))
            sy_p = (H - 1) / (2.0 * (P_EXT_Y / zoom))

            def ptx(xw: float, _sx: float = sx_p) -> float:
                return W * 0.5 + xw * _sx

            def pty(yw: float, _sy: float = sy_p) -> float:
                return H * 0.5 - yw * _sy

            # 10-point super-pencil ring markers
            for _, pids, col_g in groups:
                for pid in pids:
                    hx, hy = l2_xy[pid]
                    px, py = ptx(hx), pty(hy)
                    pulse = 14.0 + 3.0 * math.sin(t_s * 3.0)
                    od.ellipse(
                        [px - pulse, py - pulse, px + pulse, py + pulse],
                        outline=(*col_g, int(235 * p_a)),
                        width=3,
                    )
                    od.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 255, int(255 * p_a)))  # noqa: E501
                    ox = 20 if hx >= 0 else -20
                    oy = -18 if hy >= 0 else 18
                    od.text(
                        (px + ox, py + oy),
                        pid,
                        fill=(*col_g, int(250 * p_a)),
                        font=f_hub,
                        anchor="lm" if ox > 0 else "rm",
                        stroke_width=3,
                        stroke_fill=(5, 7, 12, int(230 * p_a)),
                    )

            # 8 emergent Level-3 hubs (±3/2, ±√3·φ^±1)
            if em_a > 0.02:
                for ex, ey in emergent_hubs:
                    mx, my = ptx(ex), pty(ey)
                    dr = 11.0 + 4.0 * math.sin(t_s * 4.0)
                    od.polygon(
                        [(mx, my - dr), (mx + dr, my), (mx, my + dr), (mx - dr, my)],
                        fill=(255, 77, 255, int(225 * em_a)),
                        outline=(255, 255, 255, int(240 * em_a)),
                    )

            if t_s < t_eh_s:
                draw_hud(
                    od,
                    "10-Point Golden Super-Pencil Ring",
                    "V, W: 182 lines (2.171M/hub)  ·  A6–L4 & F7–Z5: 180 lines (2.166M/hub)",
                    accent=(255, 209, 102),
                    alpha=p_a,
                )
            else:
                draw_hud(
                    od,
                    "Emergent Level-3 Concurrency Hubs (±3/2, ±√3·φ±¹)",
                    "Magenta diamonds mark 8 brand-new hubs born outside Level 2",
                    accent=(255, 77, 255),
                    alpha=smoothstep((dur - t_s) / 0.8),
                )
            draw_layer_legend(
                od,
                [
                    ((255, 209, 102), "Apex Hubs V, W (2.171M)"),
                    ((76, 201, 240), "Crown A6, E7, F8, L4"),
                    ((46, 213, 155), "Lucas-29 F7, G8, K4, Z5"),
                    ((255, 77, 255), "◆ 8 Emergent L3 Hubs"),
                ],
                alpha=p_a,
                width_px=380,
            )

        stdin.write(frm.tobytes())
        if fidx in c_idxs:
            c_frames.append((t_s, frm.copy()))

    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(c_frames, sheet_path)
    print(f"Act 03 done ({n_frames}f) in {time.perf_counter() - t0:.1f}s -> {mp4_path}")


if __name__ == "__main__":
    main()
