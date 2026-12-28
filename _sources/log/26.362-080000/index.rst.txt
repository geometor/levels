:date: 26.362-080000
:author: phi ARCHITECT
:type: log
:categories: milestone, level-3, analysis
:tags: regular-polygons, level-1, level-2, level-3, equilateral, pentagon, pentadecagon

==================================================================================
Topic 8 — Complete Regular Polygons Census: Levels 0, 1, 2 & 3 (Free + Inscribed)
==================================================================================

Executed ``demos/analyze_regular_polygons_all_levels.py`` (**71.90 s**) — running an **exhaustive point-set enumeration** (both free-standing and circle-inscribed) on ``L0`` (2 pts), ``L1`` (6 pts), and ``L2`` (203 pts), plus an inscribed host-circle scan across **240 core/axial Level 3 circles** (cached in ``runs/runpod_l3_waves/regular_polygons_all_levels_summary.json``).

.. figure:: ../../_static/l3_wonders/l2_regular_polygons_showcase.svg
   :alt: Visual showcase of all 4 equilateral triangles in Level 1 and complete Level 2 regular polygons
   :align: center

   **Level 1 & Level 2 Regular Polygons Visual Showcase:** Explicitly showing all **4 exact equilateral triangles in Level 1** (2 free-standing unit-side + 2 inscribed :math:`\sqrt{3}`-side) alongside Level 2's complete ``3, 4, 6, 12``-gon families and zero-ceiling check for ``5`` and ``8``-gons.

.. figure:: ../../_static/l3_wonders/regular_polygons_l0_to_l3_atlas.svg
   :alt: Complete L0 to L3 regular polygon awakening matrix
   :align: center

   **Regular Polygon Awakening Matrix (L0 → L3):** Exact progression from empty ``L0`` through ``L1`` (``4`` equilaterals), ``L2`` (``{3, 4, 6, 12}``), and ``L3`` (awakening ``{5, 8, 10, 15, 24}``).

Exact Counts by Level
---------------------

- **Level 0 (2 points):** **0** regular polygons.
- **Level 1 (6 points, 2 circles) — ALL 4 Equilateral Triangles (SymPy verified):**
  - **Free-standing (``side = 1``):** ``△ABE``, ``△ABF`` (circumcircles do not yet exist in L1).
  - **Circle-inscribed (``side = √3``):** ``△CEF`` on ``(A B)``, ``△DFE`` on ``(B A)``.
- **Level 2 (203 points, 16 circles) — Exhaustive Point-Set Total (Free-Standing + Inscribed):**
  - **3-gons:** **564** (``36`` inscribed + **528** free-standing)
  - **4-gons (squares):** **26** (``16`` inscribed + **10** free-standing)
  - **6-gons (hexagons):** **15** (``14`` inscribed + **1** free-standing)
  - **12-gons (dodecagons):** **2** (``2`` inscribed + ``0`` free-standing)
  - **5, 7, 8, 9, 10, 15, 16, 17, 20, 24-gons:** **all 0** (even free-standing!).
- **Level 3 (240 core/axial circles scanned, ``r ≤ 2.2``):**
  - ``3``-gons: **240 / 240** · ``4``-gons: **229** · **``5``-gons: 42 (NEW)** · ``6``-gons: **25** · **``8``-gons: 58 (NEW)** · ``12``-gons: **6** · **``15``-gons: 10 (NEW)** · **``24``-gons: 8 (NEW)** *(plus ``4`` decagons / ``C26`` previously documented in the wider axial scan ``26.361-010000``)*.
