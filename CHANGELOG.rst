=========
changelog
=========

0.3.2 (2026-12-01)
------------------

- **changed**: Refine Book Codex collection navigation (removing contrived manual TOCs while preserving authentic historical printed tables of contents), enrich collection cards with curated plain-text ``:excerpt:`` descriptions and representative ``:card_image:`` graphics, and wire Euclid references to canonical ``geometor/euclid`` InterSphinx records via ``publish v0.11.0``.

0.3.1 (2026-11-29)
------------------

- Updated ``docsrc/_static/js/svg_switcher.js`` to delegate MathJax initialization to ``window.GeometorMath.ensureMathJax()`` when available and align fallback configuration with MathJax v4 click-to-zoom and line-breaking settings.

0.3.0 (2026-11-23)
------------------

- Added ``geometor.levels.svg_export`` and ``demos/export_site_svgs.py`` for square, title-free vector SVG generation with full ancestor-circle framing.
- Added interactive pan/zoom SVG viewer and frame switcher widget (``svg_switcher.js`` / ``svg_switcher.css``).
- Organized ``docsrc/`` into header-level Books (``levels`` and ``approaches``) with ``.. collection::`` sub-pages for Levels 1, 2, and 3.

0.2.0 (2026-11-19)
------------------

- Added ``geometor.levels.visualize`` (``render_ancestor_cycle_gif``, ``section_ancestors``) and ``demos/render_level2_impact.py`` for point-birth golden impact reporting and ancestor-isolated visualizations.

0.1.0 (2026-11-19)
------------------

- Initialize ``geometor.levels`` (code archetype): Exhaustive compass-and-straightedge level constructions and emergent golden sections..
