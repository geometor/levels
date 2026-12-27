"""Render the complete 10-plate 'Wonders of Level 3' visual atlas."""

from __future__ import annotations

import sys
import time
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from geometor.levels.field_render import (  # noqa: E402
    render_field_distribution_atlas,
    render_golden_pencils_atlas,
    render_grouped_by_range_size,
    render_grouped_by_segment_size,
    render_lines_by_spread_family,
    render_ranges_by_scale_family,
    render_totality_golden_field,
    render_totality_multiscale,
    render_totality_structures,
    render_twisted_star_hdr,
)
from geometor.levels.svg_export import (  # noqa: E402
    export_l3_k13_by_scale_family_svg,
    export_l3_k13_constellation_svg,
    export_l3_k14_full_ancestors_svg,
    export_l3_lucas_fibonacci_atlas_svg,
    export_l3_mystery_circles_svg,
    export_l3_polar_star_proof_svg,
    export_l3_projective_pencils_svg,
    export_l3_spread_bundles_svg,
    export_l3_twisted_star_svg,
)


def main() -> None:
    """Generate all 10 Level 3 wonder plates into docsrc/_static/l3_wonders/."""
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = repo_root / "runs"
    wave_dir = runs_dir / "runpod_l3_waves"
    sections_dir = wave_dir / "sections"
    sigs_path = runs_dir / "l3_structures_sigs.npz"
    structures_path = runs_dir / "l3_structures.json"
    jsonl_path = wave_dir / "orbit_results.jsonl"
    ranges_json = wave_dir / "progressive_ranges_summary.json"
    out_dir = repo_root / "docsrc" / "_static" / "l3_wonders"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (
            "l3_totality_structures.png",
            lambda: render_totality_structures(
                sigs_path, out_dir / "l3_totality_structures.png"
            ),
        ),
        (
            "l3_totality_golden_field.png",
            lambda: render_totality_golden_field(
                sections_dir, out_dir / "l3_totality_golden_field.png"
            ),
        ),
        (
            "l3_totality_multiscale.png",
            lambda: render_totality_multiscale(
                sections_dir, out_dir / "l3_totality_multiscale.png"
            ),
        ),
        (
            "l3_grouped_by_range_size.png",
            lambda: render_grouped_by_range_size(
                sections_dir, out_dir / "l3_grouped_by_range_size.png"
            ),
        ),
        (
            "l3_grouped_by_segment_size.png",
            lambda: render_grouped_by_segment_size(
                sections_dir, out_dir / "l3_grouped_by_segment_size.png"
            ),
        ),
        (
            "l3_field_distribution_atlas.png",
            lambda: render_field_distribution_atlas(
                jsonl_path,
                sigs_path,
                sections_dir,
                ranges_json,
                out_dir / "l3_field_distribution_atlas.png",
            ),
        ),
        (
            "l3_ancestors_k14.svg",
            lambda: export_l3_k14_full_ancestors_svg(
                sections_dir, structures_path, out_dir / "l3_ancestors_k14.svg"
            ),
        ),
        (
            "l3_k13_constellation.svg",
            lambda: export_l3_k13_constellation_svg(
                ranges_json, out_dir / "l3_k13_constellation.svg"
            ),
        ),
        (
            "l3_twisted_12fold_star.svg",
            lambda: export_l3_twisted_star_svg(
                sigs_path, out_dir / "l3_twisted_12fold_star.svg"
            ),
        ),
        (
            "l3_twisted_12fold_star_hdr.png",
            lambda: render_twisted_star_hdr(
                jsonl_path,
                sigs_path,
                sections_dir,
                out_dir / "l3_twisted_12fold_star_hdr.png",
            ),
        ),
        (
            "l3_polar_star_proof.svg",
            lambda: export_l3_polar_star_proof_svg(out_dir / "l3_polar_star_proof.svg"),
        ),
        (
            "l3_mystery_circles.svg",
            lambda: export_l3_mystery_circles_svg(out_dir / "l3_mystery_circles.svg"),
        ),
        (
            "l3_lucas_fibonacci_atlas.svg",
            lambda: export_l3_lucas_fibonacci_atlas_svg(
                out_dir / "l3_lucas_fibonacci_atlas.svg"
            ),
        ),
        (
            "l3_projective_pencils.svg",
            lambda: export_l3_projective_pencils_svg(
                sections_dir, structures_path, out_dir / "l3_projective_pencils.svg"
            ),
        ),
        (
            "l3_ranges_by_scale_family.png",
            lambda: render_ranges_by_scale_family(
                sections_dir, out_dir / "l3_ranges_by_scale_family.png"
            ),
        ),
        (
            "l3_k13_by_scale_family.svg",
            lambda: export_l3_k13_by_scale_family_svg(
                ranges_json, out_dir / "l3_k13_by_scale_family.svg"
            ),
        ),
        (
            "l3_lines_by_spread_family.png",
            lambda: render_lines_by_spread_family(
                jsonl_path, sigs_path, sections_dir, out_dir / "l3_lines_by_spread_family.png"
            ),
        ),
        (
            "l3_golden_pencils_atlas.png",
            lambda: render_golden_pencils_atlas(
                jsonl_path, sigs_path, out_dir / "l3_golden_pencils_atlas.png"
            ),
        ),
        (
            "l3_spread_bundles.svg",
            lambda: export_l3_spread_bundles_svg(
                jsonl_path, sigs_path, out_dir / "l3_spread_bundles.svg"
            ),
        ),
    ]

    t_all = time.perf_counter()
    for name, fn in jobs:
        t0 = time.perf_counter()
        path = fn()
        print(f"Rendered {name:34s} in {time.perf_counter() - t0:5.2f}s -> {path}")
    print(f"Done: all {len(jobs)} plates generated in {time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
