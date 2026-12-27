"""Render Act 5 (cloud_and_storms) — $10.25 lesson, EPYC affinity fix & 4-shard Runpod run."""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from mo_common import (  # noqa: E402
    CORAL,
    CYAN,
    GOLD,
    MUTED,
    SEGMENTS_DIR,
    SLATE,
    TEAL,
    VIOLET,
    WHITE,
    H,
    W,
    clamp01,
    close_ffmpeg_writer,
    contact_indices,
    cue_window,
    draw_code_card,
    draw_hud,
    draw_stat_card,
    load_act_timing,
    new_canvas,
    open_ffmpeg_writer,
    save_contact_sheet_from_frames,
    smoothstep,
    worker_count,
)

from geometor.levels.field_render import _load_font  # noqa: E402

_CFG: dict[str, object] = {}

_AFFINITY_SNIPPET = [
    "def detect_cgroup_cpus() -> int:",
    "    affinity_cpus = max(1, os.cpu_count() or 1)",
    "    if hasattr(os, 'sched_getaffinity'):",
    "        affinity_cpus = max(1, len(os.sched_getaffinity(0)))",
    "    # Then clamp further by /sys/fs/cgroup/cpu.max if bounded",
    "    return max(1, min(quota_cpus, affinity_cpus))",
]


def _draw_storage_lesson(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Draw ephemeral container wipe vs durable Global Volume comparison."""
    x0, y0, x1, y1 = box
    mid = (x0 + x1) // 2
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    # Left: Ephemeral disk post-mortem
    a1 = smoothstep(u / 0.35)
    od.rounded_rectangle(
        [x0, y0, mid - 24, y1],
        radius=16,
        fill=(22, 11, 16, int(238 * a1)),
        outline=(*CORAL, int(210 * a1)),
        width=3,
    )
    od.text(
        (x0 + 36, y0 + 28),
        "BEFORE:  EPHEMERAL CONTAINER DISK",
        fill=CORAL,
        font=_load_font(24, bold=True),
    )
    od.text((x0 + 36, y0 + 96), "$10.25", fill=CORAL, font=_load_font(96, bold=True))
    od.text(
        (x0 + 36, y0 + 216),
        "Overnight run hit billing cap (stopAt)",
        fill=WHITE,
        font=_load_font(28, bold=True),
    )
    bullets_bad = [
        "•  Container disk wiped automatically on stop",
        "•  No durable checkpoint flush during run",
        "•  Dependent on local laptop waking to pull",
        "•  Lesson: NEVER trust disk > 30 minutes",
    ]
    for bi, b in enumerate(bullets_bad):
        od.text((x0 + 44, y0 + 296 + bi * 64), b, fill=SLATE, font=_load_font(25))

    # Right: Global Volume architecture
    a2 = smoothstep((u - 0.25) / 0.35)
    od.rounded_rectangle(
        [mid + 24, y0, x1, y1],
        radius=16,
        fill=(9, 19, 24, int(238 * a2)),
        outline=(*TEAL, int(210 * a2)),
        width=3,
    )
    od.text(
        (mid + 60, y0 + 28),
        "AFTER:  RUNPOD GLOBAL VOLUME",
        fill=TEAL,
        font=_load_font(24, bold=True),
    )
    od.text((mid + 60, y0 + 96), "100 GB FREE", fill=TEAL, font=_load_font(82, bold=True))
    od.text(
        (mid + 60, y0 + 216),
        "/workspace-global/geometor-l3-archive",
        fill=WHITE,
        font=_load_font(26, bold=True),
    )
    bullets_good = [
        "•  Data-center agnostic persistent object store",
        "•  Shard-isolated prefixes: shard_0..3/",
        "•  Flush .npz + JSONL after every single orbit",
        "•  In-pod self-delete + hardware stopAt cap",
    ]
    for bi, b in enumerate(bullets_good):
        od.text((mid + 68, y0 + 296 + bi * 64), b, fill=WHITE, font=_load_font(25))

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _draw_affinity_bars(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Visualize AMD EPYC host os.cpu_count()=128 vs sched_getaffinity()=8 trap."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1], radius=16, fill=(9, 13, 22, 238), outline=(*CYAN, 160), width=2
    )
    od.text(
        (x0 + 36, y0 + 26),
        "THE AMD EPYC THREAD-COUNT TRAP",
        fill=CYAN,
        font=_load_font(23, bold=True),
    )
    bw_max = x1 - x0 - 120
    # 128 threads bar
    od.text(
        (x0 + 36, y0 + 102),
        "os.cpu_count()  —  Sees ALL host threads (thrashing!)",
        fill=CORAL,
        font=_load_font(25, bold=True),
    )
    od.rectangle([x0 + 36, y0 + 148, x0 + 36 + bw_max, y0 + 216], fill=(22, 28, 42, 220))
    w128 = int(bw_max * smoothstep(u / 0.4))
    od.rounded_rectangle(
        [x0 + 36, y0 + 148, x0 + 36 + w128, y0 + 216], radius=8, fill=(*CORAL, 230)
    )
    od.text(
        (x0 + 56, y0 + 165),
        "128 worker processes spawned on 8 vCPUs",
        fill=WHITE,
        font=_load_font(25, bold=True),
    )

    # 8 threads bar
    od.text(
        (x0 + 36, y0 + 264),
        "len(os.sched_getaffinity(0))  —  Matches rented vCPUs",
        fill=TEAL,
        font=_load_font(25, bold=True),
    )
    od.rectangle([x0 + 36, y0 + 310, x0 + 36 + bw_max, y0 + 378], fill=(22, 28, 42, 220))
    w8 = int(max(64, bw_max * (8.0 / 128.0)) * smoothstep((u - 0.25) / 0.35))
    od.rounded_rectangle([x0 + 36, y0 + 310, x0 + 36 + w8, y0 + 378], radius=8, fill=(*TEAL, 240))
    od.text(
        (x0 + 36 + w8 + 20, y0 + 327),
        "8 exact workers  (zero context-switch thrash)",
        fill=TEAL,
        font=_load_font(25, bold=True),
    )

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _draw_shard_race(im: Image.Image, box: tuple[int, int, int, int], u: float) -> None:
    """Animate 4 parallel cpu5c-8 shards completing 4,449 orbits through a home winter storm."""
    x0, y0, x1, y1 = box
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x0, y0, x1, y1], radius=16, fill=(9, 13, 22, 240), outline=(*CYAN, 160), width=2
    )
    od.text(
        (x0 + 36, y0 + 26),
        "4 × RUNPOD cpu5c-8 SHARDS  (32 vCPUs)  →  /workspace-global",
        fill=CYAN,
        font=_load_font(23, bold=True),
    )

    shards = [
        ("SHARD 0", "1,113 orbits", 1.00, CYAN, "SELF-DELETED"),
        ("SHARD 1", "1,112 orbits", 0.96, TEAL, "SELF-DELETED"),
        ("SHARD 2", "1,112 orbits", 0.93, VIOLET, "SELF-DELETED"),
        ("SHARD 3", "1,112 orbits", 0.98, GOLD, "SELF-DELETED"),
    ]
    bx0 = x0 + 320
    bw_max = x1 - bx0 - 290
    for si, (name, meta, rate, col, done_lbl) in enumerate(shards):
        yy = y0 + 114 + si * 126
        p = clamp01(smoothstep(u / 0.82) * (0.94 + 0.08 * rate))
        if u > 0.78:
            p = clamp01((u - 0.78) / 0.14 + p)
        od.text((x0 + 36, yy + 6), name, fill=col, font=_load_font(26, bold=True))
        od.text((x0 + 36, yy + 42), meta, fill=SLATE, font=_load_font(20))
        od.rectangle([bx0, yy + 10, bx0 + bw_max, yy + 68], fill=(20, 28, 44, 220))
        fw = int(bw_max * p)
        if fw > 4:
            od.rounded_rectangle([bx0, yy + 10, bx0 + fw, yy + 68], radius=8, fill=(*col, 230))
        # Periodic flush ticks
        for ft in (0.25, 0.5, 0.75):
            tx = bx0 + int(bw_max * ft)
            od.line([(tx, yy + 4), (tx, yy + 74)], fill=(255, 255, 255, 90), width=2)
        status = done_lbl if p >= 0.999 else f"{int(p * 100):3d}%  flushing"
        od.text(
            (bx0 + bw_max + 24, yy + 22),
            status,
            fill=TEAL if p >= 0.999 else WHITE,
            font=_load_font(22, bold=True),
        )

    # Storm outage window indicator
    s_on = 0.28 <= u <= 0.64
    scol = CORAL if s_on else MUTED
    od.rounded_rectangle(
        [x0 + 36, y1 - 102, x1 - 36, y1 - 26],
        radius=12,
        fill=(32, 14, 18, 230) if s_on else (14, 20, 32, 220),
        outline=(*scol, 200),
        width=2,
    )
    msg = (
        "WINTER STORM OUTAGE AT HOME  —  LOCAL POWER OFFLINE  ·  CLOUD SHARDS KEEP RUNNING SAFELY"
        if s_on
        else "HOME LINK RESTORED  —  ALL 4,449 ORBITS INTACT ON GLOBAL VOLUME  ·  0 ORPHANED PODS"
    )
    if u < 0.28:
        msg = "CONTINUOUS FLUSH ACTIVE  —  SHARDS ISOLATED BY PREFIX  ·  HARDWARE stopAt CAP ARMED"
    tw = od.textbbox((0, 0), msg, font=_load_font(22, bold=True))[2]
    od.text(
        ((x0 + x1 - tw) * 0.5, y1 - 76),
        msg,
        fill=CORAL if s_on else TEAL,
        font=_load_font(22, bold=True),
    )

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def _render_frame(idx: int) -> tuple[int, bytes]:
    dur = float(_CFG["dur"])
    t = idx / 30.0
    c1s, c1e = _CFG["c1"]
    c2s, c2e = _CFG["c2"]
    c3s, _c3e = _CFG["c3"]

    im = new_canvas()
    if t < c2s:
        u = clamp01((t - c1s) / max(0.5, c1e - c1s))
        draw_hud(
            im,
            "ACT V  ·  CLOUD & STORMS",
            "The $10.25 Lesson: Never Trust Ephemeral Container Disk",
            "Persistent Global Volume storage + shard isolation + in-pod self-termination",
            "ACT 5 / 8",
            progress=t / dur,
        )
        _draw_storage_lesson(im, (72, 214, 2488, 1080), u)
        draw_stat_card(
            im,
            (72, 1124, 2488, 1326),
            "GOLDEN RULE FOR RUNS > 30 MIN",
            "Mount Persistent Storage  +  Shard-Isolated Prefixes  +  Self-Terminate On Completion",
            "Object-backed Global Volume has no POSIX locks, "
            "so every pod owns its own shard_<k>/ directory.",
            GOLD,
            38,
        )
    elif t < c3s:
        u = clamp01((t - c2s) / max(0.5, c2e - c2s))
        draw_hud(
            im,
            "ACT V  ·  HARDWARE TRAP",
            "Fixing AMD EPYC Thread Oversubscription",
            "os.cpu_count() reports 128 host threads inside an 8-vCPU rented container",
            "ACT 5 / 8",
            progress=t / dur,
        )
        _draw_affinity_bars(im, (72, 210, 2488, 650), u)
        draw_code_card(
            im,
            (72, 694, 2488, 1290),
            "src/geometor/levels/l3_fast_scan.py  ·  detect_cgroup_cpus()",
            _AFFINITY_SNIPPET,
            highlight_rows=(3, 5),
            reveal_frac=smoothstep(u / 0.5),
            font_size=28,
        )
    else:
        u = clamp01((t - c3s) / max(0.5, dur - c3s))
        draw_hud(
            im,
            "ACT V  ·  STORM-PROOF COMPLETION",
            "4 Shards · 32 vCPUs · Completed Through Winter Outages",
            "Autonomous cloud execution finished cleanly with $21.73 credit "
            "remaining & $0.00/hr idle",
            "ACT 5 / 8",
            progress=t / dur,
        )
        _draw_shard_race(im, (72, 206, 2488, 980), u)
        draw_stat_card(
            im,
            (72, 1024, 654, 1316),
            "WALL CLOCK TIME",
            "~8 hours",
            "4 × cpu5c-8 parallel",
            CYAN,
            66,
        )
        draw_stat_card(
            im,
            (684, 1024, 1266, 1316),
            "TOTAL CPU-HOURS",
            "240.73 h",
            "All 4,449 orbits done",
            TEAL,
            66,
        )
        draw_stat_card(
            im, (1296, 1024, 1878, 1316), "CREDIT REMAINING", "$21.73", "Under budget", GOLD, 66
        )
        draw_stat_card(
            im,
            (1908, 1024, 2488, 1316),
            "IDLE BURN RATE",
            "$0.00 / hr",
            "Auto self-terminated",
            VIOLET,
            60,
        )

    return idx, im.tobytes()


def main() -> None:
    """Render Act 5 QHD segment and 6-frame contact sheet."""
    act = load_act_timing("cloud_and_storms")
    n_frames = int(act["n_frames"])
    dur = float(act["duration_sec"])
    c1 = cue_window(act, "EPHEMERAL_LESSON", 0.6, dur * 0.36)
    c2 = cue_window(act, "EPYC_AFFINITY", c1[1], dur * 0.66)
    c3 = cue_window(act, "STORM_PROOF_SHARDS", c2[1], dur)
    _CFG.update({"n_frames": n_frames, "dur": dur, "c1": c1, "c2": c2, "c3": c3})

    out_mp4 = SEGMENTS_DIR / "act_05_cloud_and_storms.mp4"
    contact_png = SEGMENTS_DIR / "act_05_cloud_and_storms_contact.png"
    pick = contact_indices(n_frames)
    cframes: list[tuple[float, Image.Image]] = []

    proc, stdin = open_ffmpeg_writer(out_mp4)
    try:
        with mp.Pool(worker_count(8)) as pool:
            for idx, buf in pool.imap(_render_frame, range(n_frames), chunksize=8):
                stdin.write(buf)
                if idx in pick:
                    cframes.append((idx / 30.0, Image.frombytes("RGB", (W, H), buf)))
    finally:
        close_ffmpeg_writer(proc, stdin)
    save_contact_sheet_from_frames(cframes, contact_png)
    print(f"Rendered {out_mp4.name} ({n_frames} frames, {dur:.2f}s) -> {contact_png.name}")


if __name__ == "__main__":
    main()
