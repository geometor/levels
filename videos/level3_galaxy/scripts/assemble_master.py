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

from qhd_common import (  # noqa: E402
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
    hero_path = REPO_ROOT / "docsrc" / "_static" / "l3_wonders" / "l3_3d_cathedral_hero.png"
    base = Image.open(hero_path).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
    # Clean bottom gradient scrim so typography pops without obscuring the glowing cathedral
    ov = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    # Solid obsidian lower scrim to completely mask hero still's baked lower-left HUD
    for y in range(470, 616):
        t = (y - 470) / 146.0
        od.line([(0, y), (1280, y)], fill=(5, 7, 12, int(255 * (t**1.3))))
    od.rectangle([0, 616, 1280, 720], fill=(5, 7, 12, 255))
    od.rectangle([44, 574, 52, 686], fill=(255, 209, 102, 255))

    f_kicker = _load_font(22, bold=True)
    f_title = _load_font(56, bold=True)
    f_sub = _load_font(24, bold=False)

    od.text(
        (74, 566),
        "GEOMETOR  ·  EXACT SYMBOLIC EUCLID",
        fill=(76, 201, 240, 245),
        font=f_kicker,
    )
    od.text((74, 594), "LEVEL 3: THE GOLDEN GALAXY", fill=(248, 249, 250, 255), font=f_title)
    od.text(
        (74, 658),
        "46,534,968 Exact Golden Sections  ·  Twin Lucas-29 Cathedrals",
        fill=(255, 209, 102, 245),
        font=f_sub,
    )

    comp = Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")
    comp.save(out_path, optimize=True)
    size_bytes = out_path.stat().st_size
    if size_bytes >= 2 * 1024 * 1024:
        # Fallback JPEG if PNG exceeds 2 MiB YouTube limit
        raise RuntimeError(f"Thumbnail exceeds 2 MiB limit: {size_bytes} bytes")
    print(f"Wrote thumbnail ({size_bytes / 1024:.1f} KB) -> {out_path}")
    return out_path


def main() -> None:
    """Verify all 8 segment frame counts, concat with master audio, write thumb & youtube.json."""
    tl = json.loads(TIMELINE_PATH.read_text(encoding="utf-8"))
    acts: list[dict[str, object]] = tl["acts"]
    concat_path = SEGMENTS_DIR / "concat_list.txt"
    wav_path = VIDEO_DIR / "level3_galaxy.wav"
    out_mp4 = VIDEO_DIR / "level3_galaxy_1440p.mp4"
    thumb_path = VIDEO_DIR / "level3_galaxy_thumb.png"
    yt_path = VIDEO_DIR / "youtube.json"

    lines: list[str] = []
    for act in acts:
        seg_mp4 = SEGMENTS_DIR / str(act["mp4"])
        if not seg_mp4.is_file():
            raise FileNotFoundError(f"Missing segment: {seg_mp4}")
        got = _probe_nb_frames(seg_mp4)
        exp = int(act["n_frames"])
        print(f"  {act['id']:22s}: {got:4d}/{exp:4d} frames ({seg_mp4.name})")
        if got != exp:
            raise RuntimeError(f"Frame mismatch for {act['id']}: got {got}, expected {exp}")
        lines.append(f"file '{seg_mp4.name}'")

    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Clean FFmpeg concat + master audio mux (zero forbidden -vf filters!)
    cmd = [
        "ffmpeg",
        "-y",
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
        "genesis": "Genesis — Two Points, Level 1 & Level 2 (50 Golden Sections)",
        "explosion": "Combinatorial Explosion — 50,281 Structures",
        "discernment": "D₂ Symmetry & Crawling Single-Line Scan",
        "golden_galaxy": "122× Point-Reveal Zoom & 12-Fold Twisted Polar Star (±7.761°)",
        "range_sweep": "Progressive Golden Range Sweep (k = 3 to k = 14)",
        "pencils_and_lucas29": "Pure 2D Sequential Ancestors — Building P₀–P₁₄ (L₇ = 29)",
        "cathedral_3d": "2D → 3D Shift: Hopping Arches, Nested Vaults, Mirror & Others",
        "coda": "Deep Field Reach & Return to Two Seeds",
    }
    chapters = [
        f"{_fmt_chapter(float(a['start_sec']))} {chapter_titles.get(str(a['id']), str(a['id']))}"
        for a in acts
    ]
    description = (
        "Complete exact symbolic exploration of GEOMETOR Level 3 (following the iterative "
        "constructive levels hierarchy introduced by Joel David Hamkins): 4,449 D2 symmetry "
        "orbits (17,562 unique lines, 32,719 unique circles, 50,281 structures) yielding "
        "46,534,968 exact SymPy-certified golden sections with zero false positives.\n\n"
        "Progressive golden range maxima across levels: k_max(0)=0, k_max(1)=0, "
        "k_max(2)=3 (k=2: 14, k=3: 10), k_max(3)=14.\n\n"
        "Chapters:\n" + "\n".join(chapters) + "\n\n"
        "Every line, circle, ratio, and progressive ladder is computed exactly via SymPy "
        "and rendered with GEOMETOR's native HDR accumulators."
    )
    yt_meta = {
        "title": "GEOMETOR Level 3: The Golden Galaxy (46.5M Exact Golden Sections)",
        "channel": "@geometor",
        "categoryId": "27",
        "video_file": "level3_galaxy_1440p.mp4",
        "thumbnail_file": "level3_galaxy_thumb.png",
        "files": {
            "wide_1080p_mp4": "level3_galaxy_1440p.mp4",
            "thumbnail": "level3_galaxy_thumb.png",
            "thumbnail_16x9_png": "level3_galaxy_thumb.png",
        },
        "duration_sec": tl["total_duration_sec"],
        "resolution": "2560x1440",
        "fps": 30,
        "chapters": chapters,
        "description": description,
        "tags": [
            "GEOMETOR",
            "golden ratio",
            "Euclidean geometry",
            "compass and straightedge",
            "Lucas numbers",
            "SymPy",
            "mathematical visualization",
        ],
    }
    if yt_path.exists():
        prev_meta = json.loads(yt_path.read_text(encoding="utf-8"))
        for keep_key in ("uploads", "history", "version", "privacyStatus"):
            if keep_key in prev_meta:
                yt_meta[keep_key] = prev_meta[keep_key]
    yt_path.write_text(json.dumps(yt_meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote YouTube metadata -> {yt_path}")


if __name__ == "__main__":
    main()
