"""Export the three SVG plates for the Level 3 twin k=14 progressive golden ladders."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from geometor.levels.svg_export import export_l3_progressive_range_svgs  # noqa: E402


def main() -> None:
    """Render twin panorama, 3-tier telescopic zoom, and Vesica core parent-line SVGs."""
    repo_root = Path(__file__).resolve().parents[1]
    sections_dir = repo_root / "runs" / "runpod_l3_waves" / "sections"
    structures_path = repo_root / "runs" / "l3_structures.json"
    out_dir = repo_root / "docsrc" / "_static" / "svg" / "l3_ranges"

    paths = export_l3_progressive_range_svgs(sections_dir, structures_path, out_dir)
    for path in paths:
        print(f"Exported Level 3 range SVG: {path}")


if __name__ == "__main__":
    main()
