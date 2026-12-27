"""Command-line interface for ``geometor.levels``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .l3_fast_scan import (
    expand_d2_results,
    extract_progressive_ranges,
    run_fast_l3_scan,
)

__all__ = [
    "build_parser",
    "main",
    "run",
]


def _parse_int_csv(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _parse_range(raw: str) -> tuple[int, int]:
    parts = raw.split(":")
    if len(parts) != 2:
        msg = f"Expected START:END for --orbit-range, got {raw!r}"
        raise ValueError(msg)
    return (int(parts[0].strip()), int(parts[1].strip()))


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns:
        Configured :class:`argparse.ArgumentParser` instance.
    """
    parser = argparse.ArgumentParser(
        prog="levels",
        description=(
            "Exhaustive compass-and-straightedge level constructions and emergent "
            "golden sections."
        ),
    )
    sub = parser.add_subparsers(dest="command")

    scan = sub.add_parser(
        "scan-l3",
        help="Run the fast 2-stage D2-symmetric Level 3 golden scanner.",
    )
    scan.add_argument(
        "--workers",
        type=str,
        default="auto",
        help="Worker process count or 'auto' (cgroup CPU limit).",
    )
    scan.add_argument(
        "--mode",
        choices=("mp50", "exact"),
        default="exact",
        help="Certification mode: 60-digit mpmath or full exact SymPy.",
    )
    scan.add_argument(
        "--lines",
        type=str,
        default=None,
        help="Comma-separated line indices to scan (mapped to containing D2 orbits).",
    )
    scan.add_argument(
        "--orbits",
        type=str,
        default=None,
        help="Comma-separated D2 orbit IDs to scan.",
    )
    scan.add_argument(
        "--orbit-range",
        type=str,
        default=None,
        help="Half-open START:END range of D2 orbit IDs to scan.",
    )
    scan.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Optional sampling stride across D2 orbits.",
    )
    scan.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of orbits to scan.",
    )
    scan.add_argument(
        "--rel-tol",
        type=float,
        default=1e-10,
        help="Relative tolerance for the C two-pointer screening window.",
    )
    scan.add_argument(
        "--abs-tol",
        type=float,
        default=1e-12,
        help="Additive floor tolerance for the C two-pointer screening window.",
    )
    scan.add_argument(
        "--save-sections",
        action="store_true",
        help="Save compact Tier B compressed .npz triples and provenance per orbit.",
    )
    scan.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for orbit_results.jsonl.",
    )
    scan.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not skip orbits already recorded in orbit_results.jsonl.",
    )
    scan.add_argument(
        "--structures-path",
        type=Path,
        default=None,
        help="Override path to l3_structures.json.",
    )

    exp = sub.add_parser(
        "expand-d2",
        help="Expand orbit_results.jsonl to D2-weighted full 17,562-line totals.",
    )
    exp.add_argument("jsonl_path", type=Path, help="Path to orbit_results.jsonl.")
    exp.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write summary JSON.",
    )

    rng = sub.add_parser(
        "ranges-l3",
        help="Extract D2-weighted monotonic progressive golden ranges from Tier B .npz files.",
    )
    rng.add_argument("sections_dir", type=Path, help="Directory containing orbit_*.npz files.")
    rng.add_argument(
        "--min-segments",
        type=int,
        default=3,
        help="Minimum number of consecutive segments to count (default: 3).",
    )
    rng.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Maximum number of longest ranges retained in top_ranges (default: 40).",
    )
    rng.add_argument(
        "--top-min-segments",
        type=int,
        default=10,
        help="Minimum segment count required for candidate top_ranges (default: 10).",
    )
    rng.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write progressive ranges summary JSON.",
    )
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    """Execute the command-line workflow.

    Args:
        argv: Optional sequence of CLI arguments (defaults to empty list when ``None``).

    Returns:
        Exit code (``0`` on success).
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else [])

    if args.command == "scan-l3":
        workers = None if args.workers == "auto" else int(args.workers)
        line_indices = _parse_int_csv(args.lines) if args.lines else None
        orbit_indices = _parse_int_csv(args.orbits) if args.orbits else None
        orbit_range = _parse_range(args.orbit_range) if args.orbit_range else None
        run_fast_l3_scan(
            workers=workers,
            mode=args.mode,
            orbit_indices=orbit_indices,
            orbit_range=orbit_range,
            line_indices=line_indices,
            stride=args.stride,
            limit=args.limit,
            rel_tol=args.rel_tol,
            abs_tol=args.abs_tol,
            save_sections=args.save_sections,
            output_dir=args.output_dir,
            resume=not args.no_resume,
            structures_path=args.structures_path,
        )
        return 0

    if args.command == "expand-d2":
        summary = expand_d2_results(args.jsonl_path, output_path=args.output)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "ranges-l3":
        summary = extract_progressive_ranges(
            args.sections_dir,
            output_path=args.output,
            min_segments=args.min_segments,
            top_k=args.top_k,
            top_min_segments=args.top_min_segments,
        )
        print(json.dumps(summary, indent=2))
        return 0

    return 0


def main() -> None:
    """Console-script entry point."""
    import sys

    raise SystemExit(run(sys.argv[1:]))
