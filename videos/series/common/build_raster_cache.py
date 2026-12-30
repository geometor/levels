"""Pre-rasterize all Phase 3 & discovery SVG plates into videos/series/common/raster_cache/."""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from series_common import rasterize_svg_plate  # noqa: E402

SVG_PLATES = (
    "l3_wonders/l2_regular_polygons_showcase.svg",
    "l3_wonders/regular_polygons_l0_to_l3_atlas.svg",
    "l3_wonders/right_triangles_triples_atlas.svg",
    "l3_wonders/l3_derivative_sieve_primitives.svg",
    "l3_wonders/l3_mystery_circles.svg",
    "l3_wonders/l3_twisted_12fold_star.svg",
    "l3_wonders/l3_twisted_star_k14_proofs.svg",
    "l3_wonders/l3_spread_bundles.svg",
    "l3_wonders/l3_polar_star_proof.svg",
    "l3_wonders/l3_envelopes_duality.svg",
    "l3_wonders/l3_lucas_fibonacci_atlas.svg",
    "l3_wonders/l3_ancestors_k14.svg",
    "l3_wonders/l3_3d_aerial_nodes.svg",
    "l3_wonders/l3_harmonics_towers.svg",
    "l3_wonders/l3_tangency_networks.svg",
    "l3_wonders/l3_prime_zoo_17gon.svg",
    "l3_wonders/l3_proportional_spectrum.svg",
    "l3_wonders/l3_pentagons_ancestors.svg",
    "l3_wonders/l3_iconic_circles_ngons.svg",
    "l3_wonders/l3_descartes_soddy_kisses.svg",
)


def main() -> None:
    """Rasterize every SVG plate once at width=2400 px."""
    for rel in SVG_PLATES:
        im = rasterize_svg_plate(rel, width=2400)
        print(f"  OK {rel:50s} -> {im.size[0]}x{im.size[1]}")
    print(f"Cached {len(SVG_PLATES)} SVG plates.")


if __name__ == "__main__":
    main()
