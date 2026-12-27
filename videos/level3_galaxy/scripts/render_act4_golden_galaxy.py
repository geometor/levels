"""Act 4: Golden Galaxy — 122x Deep Point-Reveal Zoom + Halo Orbit & Twisted Star (2560x1440)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from qhd_common import (  # noqa: E402
    ASPECT,
    FPS,
    REPO_ROOT,
    SECTIONS_DIR,
    SEGMENTS_DIR,
    SIGS_PATH,
    H,
    W,
    clamp01,
    close_ffmpeg_writer,
    draw_hud,
    load_act_timing,
    log_lerp,
    open_ffmpeg_writer,
    save_contact_sheet,
    smoothstep,
)

from geometor.levels.field_render import (  # noqa: E402
    _GOLD_NEBULA_LUT,
    _accumulate_golden_points_rect,
    _accumulate_structures_rect,
    _gaussian_blur_2d,
    _norm_log,
    _tonemap_rgb,
    accum_star_points,
)

PHI = (1.0 + math.sqrt(5.0)) / 2.0
THETA_STAR = math.degrees(math.atan(1.0 / (math.sqrt(3.0) * (PHI**3))))
TARGET_X = 1.19098301  # P7 on orbit 3265
TARGET_Y = 0.53523313  # y = sqrt(3) / (2 * phi)


def _load_region_points(
    xmin: float, xmax: float, ymin: float, ymax: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load exact golden points inside region (expanding D2 reflections directly)."""
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    ws_list: list[np.ndarray] = []
    for npz_path in sorted(SECTIONS_DIR.glob("orbit_*.npz")):
        with np.load(npz_path) as data:
            tri = data["triples"]
            if len(tri) == 0:
                continue
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            mult = float(int(data["multiplicity"]))
        counts = np.bincount(tri.ravel(), minlength=len(pt_x)).astype(np.float32)
        nz = counts > 0
        if not np.any(nz):
            continue
        bx, by = pt_x[nz], pt_y[nz]
        bw = counts[nz] * (mult / 4.0)
        for fx, fy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            rx, ry = fx * bx, fy * by
            m = (rx >= xmin) & (rx <= xmax) & (ry >= ymin) & (ry <= ymax)
            if np.any(m):
                xs_list.append(rx[m])
                ys_list.append(ry[m])
                ws_list.append(bw[m])
    return (
        np.concatenate(xs_list).astype(np.float64),
        np.concatenate(ys_list).astype(np.float64),
        np.concatenate(ws_list).astype(np.float32),
    )


def _render_star_frame(
    px: np.ndarray,
    py: np.ndarray,
    pw: np.ndarray,
    cx: float,
    cy: float,
    half_y: float,
    *,
    radius_px: float,
    point_boost: float,
) -> Image.Image:
    """Render one exact native 2560x1440 Gaussian star-disc HDR frame."""
    half_x = half_y * ASPECT
    xmin, xmax = cx - half_x, cx + half_x
    ymin, ymax = cy - half_y, cy + half_y
    buf = np.zeros((H, W), dtype=np.float32)
    accum_star_points(
        buf, px, py, pw,
        xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax,
        radius_px=radius_px, reflect_d2=False,
    )
    # Shift smoothly from dense nebula log-HDR to crisp glowing discrete stars
    nz = buf[buf > 0.0]
    if nz.size == 0:
        return Image.new("RGB", (W, H), (5, 7, 12))
    nz_s = nz[::8] if nz.size > 4096 else nz
    scale = float(np.percentile(nz_s, 55.0)) * (1.0 - 0.55 * point_boost) + 0.85 * point_boost
    logged = np.log1p(buf / max(scale * 0.45, 1e-4))
    lnz = logged[logged > 0.0]
    lnz_s = lnz[::8] if lnz.size > 4096 else lnz
    hi = float(np.percentile(lnz_s, 99.88))
    gamma = 0.84 - 0.20 * point_boost
    v = np.power(np.clip(logged / max(hi, 1e-5), 0.0, 1.0), gamma)
    idx = np.clip((v * (len(_GOLD_NEBULA_LUT) - 1)).astype(np.int32), 0, len(_GOLD_NEBULA_LUT) - 1)
    return Image.fromarray(_GOLD_NEBULA_LUT[idx], mode="RGB")


def _build_halo_field() -> Image.Image:
    """Build 3600x3600 HDR field over [-7.5, 7.5] for Beat 4b halo orbit."""
    fs = 3600
    ext = 7.5
    buf_g = _accumulate_golden_points_rect(SECTIONS_DIR, fs, fs, -ext, ext, -ext, ext)
    buf_l, buf_c = _accumulate_structures_rect(SIGS_PATH, fs, fs, -ext, ext, -ext, ext)
    gold = _tonemap_rgb(
        buf_g + 0.45 * _gaussian_blur_2d(buf_g, 1.15),
        _GOLD_NEBULA_LUT, p_hi=99.85, gamma=0.82, gain=1.06,
    ).astype(np.float32)
    vl = _norm_log(buf_l, p_hi=99.95, gamma=1.35, gain=0.90)
    vc = _norm_log(buf_c, p_hi=99.95, gamma=1.35, gain=0.90)
    r = np.clip(gold[:, :, 0] + 0.16 * (215.0 * vc + 16.0 * vl), 0, 255)
    g = np.clip(gold[:, :, 1] + 0.16 * (188.0 * vl + 28.0 * vc), 0, 255)
    b = np.clip(gold[:, :, 2] + 0.16 * (228.0 * np.maximum(vl, vc)), 0, 255)
    return Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")


def _build_mip_field(
    x0: float, x1: float, y0: float, y1: float, size: int = 3600
) -> Image.Image:
    """Build one crisp golden-nebula HDR mip canvas over ``[x0, x1] x [y0, y1]``."""
    buf_g = _accumulate_golden_points_rect(SECTIONS_DIR, size, size, x0, x1, y0, y1)
    gold = _tonemap_rgb(
        buf_g + 0.45 * _gaussian_blur_2d(buf_g, 1.15),
        _GOLD_NEBULA_LUT, p_hi=99.85, gamma=0.82, gain=1.06,
    )
    return Image.fromarray(gold, mode="RGB")


def _crop_mip(
    img: Image.Image,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    cx: float,
    cy: float,
    half_y: float,
) -> Image.Image:
    """Return a 2560x1440 bicubic extent crop centered at ``(cx, cy)``."""
    half_x = half_y * ASPECT
    px_per_w = (img.width - 1) / (x1 - x0)
    px_per_h = (img.height - 1) / (y1 - y0)
    box = (
        (cx - half_x - x0) * px_per_w,
        (y1 - (cy + half_y)) * px_per_h,
        (cx + half_x - x0) * px_per_w,
        (y1 - (cy - half_y)) * px_per_h,
    )
    return img.transform((W, H), Image.Transform.EXTENT, box, resample=Image.Resampling.BICUBIC)


def _load_twisted_star_assets() -> tuple[
    Image.Image, list[tuple[float, float, float]], list[tuple[float, float, float]]
]:
    """Load scrubbed 38-orbit HDR twisted star plate and exact 75+75 chiral lines."""
    star_path = REPO_ROOT / "docsrc" / "_static" / "l3_wonders" / "l3_twisted_12fold_star_hdr.png"
    raw = np.asarray(Image.open(star_path).convert("RGB"), dtype=np.uint8).copy()
    hh = raw.shape[0]
    raw[: int(hh * 0.055), :, :] = (5, 7, 12)
    raw[int(hh * 0.945) :, :, :] = (5, 7, 12)
    star_img = Image.fromarray(raw, mode="RGB")

    targets = (
        THETA_STAR, 30.0 - THETA_STAR, 30.0 + THETA_STAR,
        60.0 - THETA_STAR, 60.0 + THETA_STAR, 90.0 - THETA_STAR,
    )
    chiral_a_targets = tuple(k * 30.0 + THETA_STAR for k in range(6))
    chiral_a: list[tuple[float, float, float]] = []
    chiral_b: list[tuple[float, float, float]] = []
    with np.load(SIGS_PATH) as sdat:
        lsigs = sdat["lsigs"]
    for a_v, b_v, c_v in lsigs:
        a, b, c = float(a_v), float(b_v), float(c_v)
        ang = math.degrees(math.atan2(a, -b)) % 180.0
        deg_f = min(ang, 180.0 - ang)
        if not any(abs(deg_f - tg) < 0.01 for tg in targets):
            continue
        if any(abs(ang - tg) < 0.01 for tg in chiral_a_targets):
            chiral_a.append((a, b, c))
        else:
            chiral_b.append((a, b, c))
    return star_img, chiral_a, chiral_b


def main() -> None:
    """Render Act 4 Deep Point-Reveal Zoom + Halo Orbit + 12-Fold Star at native 2560x1440."""
    act = load_act_timing("golden_galaxy")
    n_frames = int(act["n_frames"])
    dur_s = float(act["duration_sec"])
    mp4_path = SEGMENTS_DIR / str(act["mp4"])
    contact_path = SEGMENTS_DIR / "act_04_contact.png"

    # Build 2 crisp HDR mip canvases + load ONLY compact micro points (~200k) for live 122x stars!
    print("Act 4 building mip0, mip1, halo HDR fields...", flush=True)
    m0_x0, m0_x1, m0_y0, m0_y1 = -10.5, 10.5, -10.5, 10.5
    m1_x0, m1_x1 = TARGET_X - 2.6, TARGET_X + 2.6
    m1_y0, m1_y1 = TARGET_Y - 2.6, TARGET_Y + 2.6
    mip0 = _build_mip_field(m0_x0, m0_x1, m0_y0, m0_y1, size=3600)
    mip1 = _build_mip_field(m1_x0, m1_x1, m1_y0, m1_y1, size=3600)
    px_mic, py_mic, pw_mic = _load_region_points(
        TARGET_X - 0.50, TARGET_X + 0.50, TARGET_Y - 0.30, TARGET_Y + 0.30
    )
    print(f"Act 4 loaded {len(px_mic):,} compact micro golden points for 122x reveal", flush=True)
    halo_img = _build_halo_field()
    halo_px = (halo_img.width - 1) / 15.0  # EXT=7.5 -> span 15.0
    star_img, star_gold, star_cyan = _load_twisted_star_assets()
    print(
        f"Act 4 loaded twisted star ({len(star_gold)} gold + {len(star_cyan)} cyan lines)",
        flush=True,
    )

    proc, stdin = open_ffmpeg_writer(mp4_path)
    # Contact sheet: full galaxy, 22x, 122x points, drift, halo orbit, isolated 12-fold star!
    sample_idxs = {int(n_frames * f) for f in (0.04, 0.24, 0.40, 0.52, 0.70, 0.94)}
    contact_frames: list[tuple[float, Image.Image]] = []

    for fidx in range(n_frames):
        u = fidx / max(1, n_frames - 1)
        t_s = fidx / FPS
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)

        if u < 0.58:
            # Beat 4a: 122x Deep Point-Reveal Zoom (half_y: 5.5 -> 0.045) + gentle hold/drift
            if u < 0.40:
                zu = smoothstep(u / 0.40)
                half_y = log_lerp(5.5, 0.045, zu)
                cx = 0.0 + TARGET_X * zu
                cy = 0.0 + TARGET_Y * zu
                rad_px = 0.65 + (3.2 - 0.65) * (zu**1.6)
                p_boost = smoothstep((zu - 0.45) / 0.55)
            else:
                hu = smoothstep((u - 0.40) / 0.18)
                half_y = 0.045 * log_lerp(1.0, 1.35, hu)
                cx = TARGET_X + 0.09 * hu
                cy = TARGET_Y + 0.015 * math.sin(hu * math.pi)
                rad_px = 3.2 - 0.35 * hu
                p_boost = 1.0

            if half_y > 1.25:
                frame = _crop_mip(mip0, m0_x0, m0_x1, m0_y0, m0_y1, cx, cy, half_y)
            elif half_y > 0.85:
                a_m = smoothstep((1.25 - half_y) / 0.40)
                f0 = _crop_mip(mip0, m0_x0, m0_x1, m0_y0, m0_y1, cx, cy, half_y)
                f1 = _crop_mip(mip1, m1_x0, m1_x1, m1_y0, m1_y1, cx, cy, half_y)
                frame = Image.blend(f0, f1, a_m)
            elif half_y > 0.25:
                frame = _crop_mip(mip1, m1_x0, m1_x1, m1_y0, m1_y1, cx, cy, half_y)
            elif half_y > 0.15:
                a_s = smoothstep((0.25 - half_y) / 0.10)
                f1 = _crop_mip(mip1, m1_x0, m1_x1, m1_y0, m1_y1, cx, cy, half_y)
                fs = _render_star_frame(
                    px_mic, py_mic, pw_mic, cx, cy, half_y, radius_px=rad_px, point_boost=p_boost
                )
                frame = Image.blend(f1, fs, a_s)
            else:
                frame = _render_star_frame(
                    px_mic, py_mic, pw_mic, cx, cy, half_y, radius_px=rad_px, point_boost=p_boost
                )
            if u < 0.20:
                draw_hud(
                    od,
                    "Level 3 · The Golden Galaxy",
                    "46,534,968 exact golden sections  ·  10,694,683 unique points",
                )
            else:
                mag = 5.5 / half_y
                draw_hud(
                    od,
                    f"Deep Point Reveal  ·  {mag:4.0f}× Zoom",
                    f"Individual exact points around ({cx:.3f}, {cy:.3f})  ·  Δy = ±{half_y:.3f}",
                    accent=(255, 224, 130),
                )
        else:
            # Beat 4b: Halo Orbit -> Isolated 150-Line 12-Fold Twisted Golden Star (±7.761°)!
            bu = (u - 0.58) / 0.42
            if bu < 0.44:
                su = smoothstep(bu / 0.44)
                rad = 1.45 + (3.0 - 1.45) * su
                ang_deg = 24.0 + (THETA_STAR - 24.0 + 36.0) * su
                half_y = log_lerp(0.75, 1.45, su)
                alpha_star = 0.0
            else:
                su = smoothstep((bu - 0.44) / 0.56)
                rad = 3.0 * (1.0 - smoothstep((bu - 0.44) / 0.22))
                ang_deg = THETA_STAR + 36.0
                half_y = log_lerp(1.45, 3.45, su)
                alpha_star = smoothstep((bu - 0.44) / 0.16)

            ar = math.radians(ang_deg)
            cx = rad * math.cos(ar)
            cy = rad * math.sin(ar)
            half_x = half_y * ASPECT
            cx = max(-6.5 + half_x, min(6.5 - half_x, cx))
            cy = max(-6.5 + half_y, min(6.5 - half_y, cy))

            # Halo base crop
            box_h = (
                (cx - half_x + 7.5) * halo_px,
                (7.5 - (cy + half_y)) * halo_px,
                (cx + half_x + 7.5) * halo_px,
                (7.5 - (cy - half_y)) * halo_px,
            )
            frame = halo_img.transform(
                (W, H), Image.Transform.EXTENT, box_h, resample=Image.Resampling.BICUBIC
            )
            if alpha_star > 0.01:
                # Crossfade directly into isolated 38-orbit HDR star field ([-6.5, 6.5]^2)
                s_frame = _crop_mip(star_img, -6.5, 6.5, -6.5, 6.5, cx, cy, half_y)
                frame = Image.blend(frame, s_frame, alpha_star)

                # Overlay the exact 75 gold (+θ* mod 30°) + 75 cyan (-θ* mod 30°) carrier lines
                sc_x = W / (2.0 * half_x)
                sc_y = H / (2.0 * half_y)
                l_al = int(170 * smoothstep((bu - 0.50) / 0.18))
                if l_al > 4:
                    hl = 20.0
                    for lines_grp, rgb_c in (
                        (star_cyan, (76, 201, 240, l_al)),
                        (star_gold, (255, 209, 102, l_al)),
                    ):
                        for a_v, b_v, c_v in lines_grp:
                            n2 = a_v * a_v + b_v * b_v
                            if n2 < 1e-30:
                                continue
                            nm = math.sqrt(n2)
                            p0x, p0y = -a_v * c_v / n2, -b_v * c_v / n2
                            ux, uy = -b_v / nm, a_v / nm
                            x1s = (p0x - ux * hl - (cx - half_x)) * sc_x
                            y1s = (cy + half_y - (p0y - uy * hl)) * sc_y
                            x2s = (p0x + ux * hl - (cx - half_x)) * sc_x
                            y2s = (cy + half_y - (p0y + uy * hl)) * sc_y
                            od.line([(x1s, y1s), (x2s, y2s)], fill=rgb_c, width=2)

                    # Magenta Level-1 Vesica framing the star core
                    rv = 1.0 * sc_x
                    for gx in (-0.5, 0.5):
                        vxs = (gx - (cx - half_x)) * sc_x
                        vys = (cy + half_y) * sc_y
                        od.ellipse(
                            [vxs - rv, vys - rv, vxs + rv, vys + rv],
                            outline=(255, 77, 255, min(230, l_al + 40)),
                            width=3,
                        )

            if bu < 0.44:
                draw_hud(
                    od,
                    f"Peak Golden Halo  ·  r = {rad:.2f}",
                    "91.8% of golden points lie inside r < 10  ·  peak at r ∈ [2, 3]",
                    accent=(255, 209, 102),
                )
            else:
                draw_hud(
                    od,
                    "Hidden 12-Fold Twisted Star · ±7.761°",
                    "150 lines (0.85%) → 7,405,244 sections (15.91%)  ·  φ⁻¹ : 1 : φ",
                    accent=(76, 201, 240),
                )

            # Soft cross-fade transition from star-reveal into halo orbit
            if bu < 0.05:
                fa = clamp01(bu / 0.05)
                dark = Image.new("RGB", (W, H), (5, 7, 12))
                frame = Image.blend(dark, frame, fa)

        comp = Image.alpha_composite(frame.convert("RGBA"), ov).convert("RGB")
        if fidx in sample_idxs:
            contact_frames.append((t_s, comp.copy()))
        stdin.write(comp.tobytes())
        if (fidx + 1) % 200 == 0 or fidx == n_frames - 1:
            print(f"  Act 4 frame {fidx + 1:4d}/{n_frames}", flush=True)

    close_ffmpeg_writer(proc, stdin)
    save_contact_sheet(
        contact_frames, contact_path, title=f"Act 4 · Deep Point Reveal & Halo ({dur_s:.1f}s)"
    )
    print(f"Act 4 complete ({n_frames}f, {dur_s:.1f}s) -> {mp4_path}")


if __name__ == "__main__":
    main()
