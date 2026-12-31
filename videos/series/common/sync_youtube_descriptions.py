"""Idempotently enrich ``youtube.json`` descriptions with catalog and GitHub links.

By default this script updates only the ``"description"`` field inside local
``videos/series/ep0*/youtube.json`` files using atomic ``.tmp`` renames while
preserving ``uploads``, ``history``, ``version``, and all other metadata. It
spends zero YouTube API quota unless ``--push-live`` is explicitly passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_COMMON_DIR = Path(__file__).resolve().parent
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))

from series_common import SERIES_DIR, build_episode_youtube_description  # noqa: E402

__all__ = ["extract_description_intro", "sync_local_descriptions"]

_MARKER = "\n\nGEOMETOR Levels — Master Series"


def extract_description_intro(description: str) -> str:
    """Return the episode intro paragraph before the canonical series block.

    Args:
        description: Existing YouTube description text.

    Returns:
        Opening paragraph with trailing boilerplate stripped.
    """
    if _MARKER in description:
        return description.split(_MARKER, 1)[0].strip()
    if "\n\nChapters:\n" in description:
        return description.split("\n\nChapters:\n", 1)[0].strip()
    return description.strip()


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    """Atomically write JSON via a sibling ``.tmp`` file rename."""
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def sync_local_descriptions(series_dir: Path = SERIES_DIR) -> list[Path]:
    """Update only ``"description"`` across all existing ``ep0*/youtube.json`` files.

    Args:
        series_dir: Root directory containing ``ep01_*`` .. ``ep09_*`` packages.

    Returns:
        List of ``youtube.json`` paths whose descriptions changed.
    """
    updated: list[Path] = []
    for yt_path in sorted(series_dir.glob("ep0*/youtube.json")):
        yt: dict[str, object] = json.loads(yt_path.read_text(encoding="utf-8"))
        ep_num_raw = yt.get("episode")
        if not isinstance(ep_num_raw, int):
            continue
        intro = extract_description_intro(str(yt.get("description", "")))
        chapters_raw = yt.get("chapters")
        chapters = (
            [str(ch) for ch in chapters_raw] if isinstance(chapters_raw, list) else []
        )
        playlist_id = str(yt.get("playlist_id") or "PLfJeqyhODE3s")
        new_desc = build_episode_youtube_description(
            ep_num=ep_num_raw,
            description_intro=intro,
            chapters=chapters,
            playlist_id=playlist_id,
        )
        if yt.get("description") != new_desc:
            yt["description"] = new_desc
            _write_json_atomic(yt_path, yt)
            updated.append(yt_path)
            print(f"Updated description: {yt_path.parent.name}/youtube.json")
        else:
            print(f"Already up to date: {yt_path.parent.name}/youtube.json")
    return updated


def _push_live_descriptions(series_dir: Path) -> None:
    """Opt-in helper to update live YouTube snippet descriptions (50 units/video)."""
    import urllib.error
    import urllib.request

    secret_path = Path.home() / ".config" / "geometor" / "youtube_client_secret.json"
    token_path = Path.home() / ".config" / "geometor" / "youtube_token.json"
    if not secret_path.exists() or not token_path.exists():
        raise FileNotFoundError(
            "Missing YouTube OAuth credentials under ~/.config/geometor/"
        )

    from google.auth.transport.requests import Request  # type: ignore[import-untyped]
    from google.oauth2.credentials import Credentials  # type: ignore[import-untyped]

    creds = Credentials.from_authorized_user_file(str(token_path))
    if not creds.valid:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")

    headers = {
        "Authorization": f"Bearer {creds.token}",
        "Content-Type": "application/json",
    }
    for yt_path in sorted(series_dir.glob("ep0*/youtube.json")):
        yt: dict[str, object] = json.loads(yt_path.read_text(encoding="utf-8"))
        uploads = yt.get("uploads")
        if not isinstance(uploads, dict):
            continue
        wide = uploads.get("wide_1080p")
        if not isinstance(wide, dict) or not wide.get("video_id"):
            continue
        video_id = str(wide["video_id"])
        body = json.dumps(
            {
                "id": video_id,
                "snippet": {
                    "title": str(yt["title"]),
                    "description": str(yt["description"]),
                    "categoryId": str(yt.get("categoryId", "27")),
                    "tags": yt.get("tags", []),
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://www.googleapis.com/youtube/v3/videos?part=snippet",
            data=body,
            headers=headers,
            method="PUT",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                print(
                    f"Pushed live snippet for {yt_path.parent.name} "
                    f"({video_id}): HTTP {resp.status}"
                )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(
                f"Failed updating {video_id}: HTTP {exc.code} {detail}"
            ) from exc


def main() -> None:
    """CLI entrypoint for local description sync and opt-in live YouTube push."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--push-live",
        action="store_true",
        help="Push updated descriptions to uploaded YouTube videos (spends API quota).",
    )
    args = parser.parse_args()
    updated = sync_local_descriptions(SERIES_DIR)
    print(f"Local description sync complete ({len(updated)} file(s) updated).")
    if args.push_live:
        _push_live_descriptions(SERIES_DIR)


if __name__ == "__main__":
    main()
