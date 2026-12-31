:type: observation
:order: 6
:author: phi ARCHITECT
:date: 26.364
:categories: observation, level-3, regular-polygons, theorem
:tags: regular-polygons, circumscribed-lag, archimedes-traps, pentagons, decagons, 15-gon, 24-gon
:excerpt: Inscribed polygons jump from {3,4,6,12} in L2 to {5,8,10,15,24} in L3 — while circumscribed tangent-line cages lag by exactly one level ({3..24}=0 in L2; strictly {3,4,6,12} in L3), creating Archimedes traps on C12, C15, and C0.

==========================================================
06. Regular Polygons & The Circumscribed One-Level Lag
==========================================================

.. container:: lead

   At Level 3, **inscribed** regular polygons suddenly awaken the pentagon, octagon, decagon, Euclid's 15-gon, and 24-gon — yet **circumscribed tangent-line cages** stay locked one level behind, forming strictly **``{3, 4, 6, 12}``** and **zero** pentagons, octagons, decagons, 15-gons, or 24-gons.

Observation & Level Progression
===============================

- **Level 0 (2 points):** **0** regular polygons.
- **Level 1 (6 points, 2 circles):** **4** exact equilateral triangles — **2** free-standing unit-side (``△ABE, △ABF``) and **2** inscribed :math:`\sqrt{3}`-side (``△CEF`` on ``(A B)``, ``△DFE`` on ``(B A)``).
- **Level 2 (203 points, 10 lines, 16 circles):**
  - *Inscribed host circles:* **``{3: 36, 4: 16, 6: 14, 12: 2}``** (exhaustive point-set totals: **564** triangles, **26** squares, **15** hexagons, **2** dodecagons). **Zero** ``{5, 7, 8, 9, 10, 15, 16, 17, 20, 24}``-gons, even free-standing.
  - *Circumscribed tangent-line cages:* **0 across every order (``{3..24}: 0``)**.
- **Level 3 (17,562 lines, 32,719 circles):**
  - *Inscribed:* Awakens **``{5, 8, 10, 15, 24}``** — **96** axial pentagons, **4** giant :math:`r=3` decagons (``C619, C620, C1013, C1242``), **58** octagons, **10** 15-gons (including ``C13``'s Euclid IV.16), and **8+** 24-gons (``C0`` and Soddy ``C239``).
  - *Circumscribed tangent-line cages:* Closes strictly for **``{3: 210, 4: 66, 6: 36, 12: 14}``** — and **0** for **``{5, 8, 10, 15, 24}``**!

Analysis Method & Discovery Pipeline
====================================

Our complete 3-mode polygon hunter (detailed chronologically in :doc:`../../log/26.364-010000/index`) lives in ``demos/analyze_regular_polygons_all_levels.py`` and ``demos/export_l3_discoveries_svgs.py``:

1. **Mode A — L0–L2 Free-Standing & Inscribed Point-Set Walker (``_find_pointset_ngons``):** Indexes all points in a :math:`10^5` integer spatial grid hash (``grid[(round(x*1e5), round(y*1e5))]``). For every ordered directed edge :math:`(i, j)`, it rotates the edge vector CCW by :math:`2\pi/n` for :math:`n-2` steps (checking ``tol = 1e-7``), verifies the closing edge back to :math:`i`, deduplicates by ``tuple(sorted(verts))``, computes circumcenter/circumradius via the apothem, and matches against ``circs_xyr`` (``< 1e-6``) to separate inscribed vs. free-standing polygons.
2. **Mode B — L3 Inscribed Circle-Rim Angular Progression Sieve (``_scan_circle_ngons_l3``):** On each host circle, computes analytic ``LC`` (``|dist| <= r + 1e-10``) and ``CC`` intersections, sorts and deduplicates polar angles :math:`\theta \in [0, 2\pi)` (``> 1e-8`` rad). When ``len(seeds) > 800``, applies a ``1e-6``-rad modular bin pre-filter (``Counter(round(a*1e6) % round(2π*1e6/n))``) before vectorized ``np.searchsorted`` wrap-around checks (``< 1e-7`` rad). Every iconic circle (``C0, C13, C26, C239``) is then verified symbolically via 4-layer SymPy ancestor DAG reconstruction.
3. **Mode C — L2–L3 Circumscribed Tangent-Line Cage & Envelope Sieve:** Filters unit-normal lines :math:`ax + by + c = 0` tangent to circle :math:`(c_x, c_y, r)` within ``||a·cx + b·cy + c| - r| < 1e-8``, sorts normal angles :math:`\operatorname{atan2}(b, a) \in [0, 2\pi)`, and runs the same :math:`2\pi/n` cyclic progression test. The same test was also applied to all **4,278** emergent origin-centered envelope radii :math:`R = |c|/\sqrt{a^2+b^2}`.

Mathematical Derivation & Exact Proof
=====================================

**Why Circumscribed Polygons Lag by Exactly One Level:**

- An **inscribed** regular :math:`n`-gon needs only :math:`n` vertices lying on a circle rim — intersections created at **Level :math:`k`** by newly added lines or circles slicing the host rim.
- A **circumscribed** regular :math:`n`-gon requires :math:`n` *lines* tangent to a circle at evenly spaced normal angles :math:`\theta_j = \theta_0 + 2\pi j/n`. Every Level-:math:`k` line joins two defining points that **already existed at Level :math:`k-1`**.

Consequently, the angular symmetry set of Level-:math:`k` lines inherits the rotational point symmetries of Level :math:`k-1`:

.. math::

   \text{Circumscribed}(L_2) = \emptyset \quad (\text{from } L_1), \qquad \text{Circumscribed}(L_3) = \{3, 4, 6, 12\} \quad (\text{from } L_2).

Even across unconstructed origin-centered emergent envelopes :math:`R = |c|`, Level 3 lines only close **``{3: 5, 4: 27, 6: 5}``** and **0** for ``{5, 8, 10, 12, 15, 18, 24}``. Circumscribed pentagons, octagons, decagons, 15-gons, and 24-gons must wait for **Level 4**.

Verified Data Breakdown & Visual Plates
=======================================

**Archimedes Simultaneous Inner/Outer Polygon Traps:**

- **``C12`` & ``C15``** (:math:`(\pm 3/2, 0), r = \sqrt{3}`): **36** exact tangent lines each, trapping simultaneous inner *and* outer **``{3, 4, 6, 12}``**-gons (companion 36-tangent hosts: ``C635/C969``; 32-tangent: ``C764/C1001``; 30-tangent: ``C1103/C1381``).
- **Vesica ``C0``** (:math:`(-1/2, 0), r = 1`): **16** exact tangent lines hosting ``{3, 4, 6}`` outside alongside an inscribed **24-gon** inside (12 L3 cutting lines).
- **Concentric Polygon Towers (``l3_harmonics_towers_summary.json``):** **13** tower centers led by green **Seeds ``A, B``** (**37** concentric circles each hosting all **8** orders ``{3, 4, 5, 6, 8, 12, 15, 24}``), followed by ``E, F`` (**33** each).

.. figure:: ../../_static/l3_wonders/l2_regular_polygons_showcase.svg
   :alt: All 4 Level 1 equilateral triangles and complete Level 2 regular polygon families
   :align: center

   **Level 1 & Level 2 Regular Polygons:** All **4** equilateral triangles of :math:`L_1` and the complete ``{3, 4, 6, 12}`` families of :math:`L_2`.

.. figure:: ../../_static/l3_wonders/regular_polygons_l0_to_l3_atlas.svg
   :alt: Regular polygon awakening matrix from Level 0 through Level 3
   :align: center

   **L0 → L3 Awakening Matrix:** Inscribed ``{5, 8, 10, 15, 24}`` awaken at Level 3 while circumscribed tangent cages lag behind at ``{3, 4, 6, 12}``.

.. figure:: ../../_static/l3_wonders/l3_iconic_circles_ngons.svg
   :alt: Iconic Level 3 circles hosting Euclid 15-gon, decagon, pentagon, and 24-gons
   :align: center

   **Iconic Host Circles:** ``C13`` (Euclid IV.16 **15-gon** + 3, 5), ``C26`` (**10-gon** + 5-gon/pentagram), and concentric **24-gons** on ``C0`` and Soddy ``C239``.

.. figure:: ../../_static/l3_wonders/l3_harmonics_towers.svg
   :alt: Concentric polygon towers centered on seeds A and B
   :align: center

   **Concentric Polygon Towers:** **37** concentric circles centered on each green seed :math:`A` and :math:`B`.

Open Questions & Further Research
=================================

1. **Exhaustive All-32,719 Inscribed Scan:** Expand Mode B from the 240 core/axial circles to *all* **32,719** Level 3 circles to confirm exact totals for pentagons, octagons, decagons, 15-gons, and 24-gons — and check whether any rare **16-, 17-, 20-, or 30-gon** hides off-axis.
2. **Gauss 17-gon Status:** Verify whether the **45** :math:`\sqrt{17}` circles in :doc:`../10-algebraic-prime-zoo-and-compass-theorem/index` host any partial 17-gon arc.
3. **Methodology Log & Episode:** :doc:`../../log/26.364-010000/index` · `Episode 4 — The Regulars <https://www.youtube.com/playlist?list=PLfJeqyhODE3s>`_.
