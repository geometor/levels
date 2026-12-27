"""Assemble 8-act 2560x1440 master film, generate <2 MiB thumbnail, and write youtube.json."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from mo_common import (  # noqa: E402
    REPO_ROOT,
    SEGMENTS_DIR,
    TIMELINE_PATH,
    VIDEO_DIR,
)

from geometor.levels.field_render import _load_font  # noqa: E402


def _probe_nb_frames(mp4_path: Path) -> int:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(res.stdout.strip())


def _fmt_chapter(sec: float) -> str:
    total = int(round(sec))
    mm, ss = divmod(total, 60)
    return f"{mm}:{ss:02d}"


def _build_thumbnail(out_path: Path) -> Path:
    hero_path = REPO_ROOT / "docsrc" / "_static" / "l3_wonders" / "l3_totality_multiscale.png"
    base = Image.open(hero_path).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
    ov = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for y in range(440, 610):
        t = (y - 440) / 170.0
        od.line([(0, y), (1280, y)], fill=(5, 7, 12, int(255 * (t**1.2))))
    od.rectangle([0, 610, 1280, 720], fill=(5, 7, 12, 255))
    od.rectangle([44, 560, 52, 688], fill=(255, 209, 102, 255))

    f_kicker = _load_font(22, bold=True)
    f_title = _load_font(60, bold=True)
    f_sub = _load_font(22, bold=False)

    od.text(
        (74, 550),
        "GEOMETOR  ·  EXACT SYMBOLIC COMPUTING",
        fill=(76, 201, 240, 250),
        font=f_kicker,
    )
    od.text((74, 582), "MAKING OF LEVEL 3", fill=(248, 249, 250, 255), font=f_title)
    od.text(
        (74, 656),
        "46.5M Exact Sections  ·  C99 + SymPy  ·  148 MB Provenance",
        fill=(255, 209, 102, 248),
        font=f_sub,
    )

    comp = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    comp.save(out_path, optimize=True)
    size_bytes = out_path.stat().st_size
    if size_bytes >= 2 * 1024 * 1024:
        raise RuntimeError(f"Thumbnail exceeds 2 MiB limit: {size_bytes} bytes")
    print(f"Wrote thumbnail ({size_bytes / 1024:.1f} KB) -> {out_path}")
    return out_path


def main() -> None:
    """Verify all 8 segment frame counts, concat with master audio, write thumb & youtube.json."""
    tl = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
    acts: list[dict[str, object]] = tl["acts"]
    concat_path = SEGMENTS_DIR / "concat_list.txt"
    wav_path = VIDEO_DIR / "level3_making_of.wav"
    out_mp4 = VIDEO_DIR / "level3_making_of_1440p.mp4"
    thumb_path = VIDEO_DIR / "level3_making_of_thumb.png"
    yt_path = VIDEO_DIR / "youtube.json"

    lines: list[str] = []
    for act in acts:
        seg_mp4 = SEGMENTS_DIR / str(act["mp4"])
        if not seg_mp4.is_file():
            raise FileNotFoundError(f"Missing segment: {seg_mp4}")
        got = _probe_nb_frames(seg_mp4)
        exp = int(act["n_frames"])
        print(f"  {act['id']:26s}: {got:4d}/{exp:4d} frames ({seg_mp4.name})")
        if got != exp:
            raise RuntimeError(f"Frame mismatch for {act['id']}: got {got}, expected {exp}")
        lines.append(f"file '{seg_mp4.name}'")

    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_path),
        "-i",
        str(wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "30",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg master concat failed:\n{proc.stderr[-1200:]}")
    print(f"Wrote master film -> {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.2f} MB)")

    _build_thumbnail(thumb_path)

    chapter_titles = {
        "the_spark": "The Spark — Hamkins's Hierarchy & Level 2 Goldens",
        "why_naive_fails": "Why Naive Fails — 2.37B Slots & 2 TB Radical Trees",
        "symmetry_and_speed": "Symmetry & Speed — D2 Orbits, C99 Sweep & SymPy Proof",
        "tier_b_provenance": "Tier B Provenance — 10.69M Exact Points in 148 MB",
        "cloud_and_storms": "Cloud & Storms — $10.25 Lesson, EPYC Trap & 4 Shards",
        "six_lenses": "Six Lenses — How Hidden Gems Emerged From the Data",
        "native_vision": "Native Vision — Zero Matplotlib HDR & WebGL Cathedral",
        "epilogue_reproducibility": "Reproducibility Scorecard, Level 4 & The Vesica",
    }
    chapters = [
        f"{_fmt_chapter(float(a['start_sec']))} {chapter_titles.get(str(a['id']), str(a['id']))}"
        for a in acts
    ]
    description = (
        "Companion technical deep-dive concluding the GEOMETOR Level 3 Trilogy — walking "
        "through how 46,534,968 exact golden sections inside ~1.72 billion intersections were "
        "discovered with zero approximations.\n\n"
        "Companion Films (GEOMETOR Levels Playlist):\n"
        "• Playlist: https://www.youtube.com/playlist?list=PLfJeqyhODE3s\n"
        "• Part I — Level 3 Galaxy: https://youtu.be/ZgtCKQkibeA\n"
        "• Part II — Level 3: Hidden Gems: https://youtu.be/eXcjiFD0tf0\n\n"
        "Chapters:\n" + "\n".join(chapters) + "\n\n"
        "Key Metrics:\n"
        "• 2 → 6 → 203 → ~1.72B intersections (following Joel David Hamkins's hierarchy)\n"
        "• Klein D2 folding: 17,562 lines → 4,449 exact orbits (3.95×)\n"
        "• 4-stage pipeline: NumPy (3.31 s) → C99 (36.08 s) → mp60 (47.06 s) → SymPy (108.19 s)\n"
        "• 46,534,968 certified golden sections · 0 false positives · 240.73 CPU-hours\n"
        "• Tier B provenance: 10,694,683 unique golden points in 148 MB (.npz)\n"
        "• Native 2560×1440 HDR rendering (C99 + NumPy + Pillow, zero Matplotlib)\n\n"
        "https://geometor.com"
    )
    yt_data = {
        "title": "Making Of GEOMETOR Level 3 — Exact Symbolic Discovery at Scale",
        "channel": "@geometor",
        "categoryId": "27",
        "privacyStatus": "unlisted",
        "video_file": out_mp4.name,
        "thumbnail_file": thumb_path.name,
        "files": {
            "wide_1080p_mp4": out_mp4.name,
            "thumbnail": thumb_path.name,
            "thumbnail_16x9_png": thumb_path.name,
        },
        "duration_sec": float(tl["total_duration_sec"]),
        "resolution": "2560x1440",
        "fps": 30,
        "chapters": chapters,
        "tags": [
            "GEOMETOR",
            "golden ratio",
            "SymPy",
            "exact symbolic geometry",
            "Euclidean construction",
            "C99",
            "Runpod",
            "Joel David Hamkins",
            "data visualization",
        ],
        "description": description,
        "playlist_id": "PLfJeqyhODE3s",
    }
    if yt_path.is_file():
        existing = json.loads(yt_path.read_text(encoding="utf-8"))
        for keep_key in ("uploads", "history"):
            if keep_key in existing:
                yt_data[keep_key] = existing[keep_key]
    yt_path.write_text(json.dumps(yt_data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {yt_path}")


if __name__ == "__main__":
    main()
