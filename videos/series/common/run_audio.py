"""CLI wrapper to glitch-audit Argon III-C voice WAVs, mix crystal-bowl audio & remux MP4s."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from series_audio import check_tts_wps, mix_episode_audio  # noqa: E402

SERIES_DIR = _HERE.parent
ALL_EPISODES = (
    "ep01_from_two_points",
    "ep02_the_golden_galaxy",
    "ep03_the_golden_cathedral",
    "ep04_the_regulars",
    "ep05_the_circles",
    "ep06_the_prime_zoo",
    "ep07_the_triads",
    "ep08_the_dual",
    "ep09_the_engine",
)


def _remux_mp4(ep_dir: Path, slug: str, wav_path: Path) -> None:
    """Stream-copy existing H.264 video with newly mixed 48 kHz AAC stereo audio (zero -vf)."""
    mp4_path = ep_dir / f"{slug}_1440p.mp4"
    if not mp4_path.is_file():
        print(f"  SKIP remux (missing {mp4_path.name})")
        return
    tmp_path = ep_dir / f".{slug}_1440p.remux.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(mp4_path),
        "-i",
        str(wav_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if tmp_path.is_file():
            tmp_path.unlink()
        raise RuntimeError(f"FFmpeg remux failed for {slug}:\n{proc.stderr[-800:]}")
    tmp_path.replace(mp4_path)
    mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"  Remuxed -> {mp4_path.name} ({mb:.2f} MB, video stream-copied)")


def _process_one(ep_dir: Path, slug: str, check_only: bool, remux: bool) -> bool:
    script_scr = ep_dir / "script.scr"
    voice_json = ep_dir / f"{slug}_voice.json"
    if not voice_json.is_file():
        print(f"MISSING voice json: {voice_json}")
        return False

    glitches = check_tts_wps(script_scr, voice_json)
    if glitches:
        print(f"GLITCHES in {slug}: {glitches}")
        return False
    print(f"OK TTS speed check: {slug} (0 glitches)")
    if not check_only:
        stats = mix_episode_audio(ep_dir, slug)
        wav_path = Path(str(stats["wav"]))
        print(
            f"  Mixed [{stats['profile']}] -> {wav_path.name} | "
            f"{stats['duration_sec']}s ({stats['n_frames']}f) | "
            f"peak {stats['peak_dbfs']} dBFS | bed RMS {stats['bed_rms_dbfs']} dBFS | "
            f"1.5-5kHz lead {stats['hiss_floor_db']} dBFS | finite={stats['finite']}"
        )
        if remux:
            _remux_mp4(ep_dir, slug, wav_path)
    return True


def main() -> None:
    """Run TTS audit, crystal-bowl stereo mix, and optional zero-reencode MP4 remux."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ep_dir", nargs="?")
    ap.add_argument("slug", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--remux", action="store_true")
    args = ap.parse_args()

    ok = True
    if args.all:
        for slug in ALL_EPISODES:
            if not _process_one(SERIES_DIR / slug, slug, args.check_only, args.remux):
                ok = False
    elif args.ep_dir and args.slug:
        ok = _process_one(Path(args.ep_dir), args.slug, args.check_only, args.remux)
    else:
        ap.error("Pass <ep_dir> <slug> or --all")

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
