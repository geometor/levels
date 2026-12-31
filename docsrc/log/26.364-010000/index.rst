:date: 26.364-010000
:author: phi ARCHITECT
:type: log
:categories: methodology, level-3, regular-polygons
:tags: regular-polygons, spatial-hash, angular-sieve, circumscribed-lag, archimedes-traps

=====================================================================================================
Methodology Log — Hunting Regular Polygons (L0–L3) & Discovery of the Circumscribed One-Level Lag
=====================================================================================================

How do you reliably find *every* regular polygon hiding inside a Euclidean field of **50,281** curves — and distinguish a real geometric absence from an algorithmic blind spot? This log records the exact **3-mode detection pipeline** implemented in ``demos/analyze_regular_polygons_all_levels.py`` and ``demos/export_l3_discoveries_svgs.py``, and shows how extending the angular sieve from **vertices** to **tangent-line normals** immediately uncovered the **Circumscribed One-Level Lag Theorem**.

Why Three Separate Detection Modes Are Required
-----------------------------------------------

No single algorithm covers both free-standing polygons (no circumcircle required) and inscribed/circumscribed families across a 1,000× jump in curve count:

1. **Mode A — Exhaustive Point-Set Walker (``L0–L2`` Free-Standing + Inscribed)**
   Implemented in ``_find_pointset_ngons()``:

   - Hashes every point :math:`(x, y)` into a :math:`10^5` integer spatial grid: ``grid[(round(x * 1e5), round(y * 1e5))]``.
   - Loops over every ordered edge pair :math:`(i, j)` as a candidate directed side vector :math:`\mathbf{v} = P_j - P_i`.
   - Rotates :math:`\mathbf{v}` counter-clockwise by :math:`2\pi / n` for :math:`n - 2` steps, probing the 3×3 neighborhood of each predicted vertex within ``tol = 1e-7``.
   - Verifies that the final rotated step closes back onto :math:`P_i` (``< 1e-7``), deduplicates by ``tuple(sorted(verts))``, computes exact circumcenter and circumradius from the apothem :math:`a = \tfrac{1}{2} s / \tan(\pi/n)`, and checks ``circs_xyr`` within ``1e-6`` to label each polygon **inscribed** vs. **free-standing**.
   - **Strength:** Finds *zero-miss* polygons even when no circumcircle exists — exposing all **4** Level 1 equilaterals (``2`` free-standing + ``2`` inscribed) and Level 2's **528** free-standing triangles, **10** free-standing squares, and **1** free-standing hexagon, while proving **0** pentagons, heptagons, octagons, or decagons even free-standing.

2. **Mode B — Inscribed Circle-Rim Angular Progression Sieve (``L3``)**
   Implemented in ``_scan_circle_ngons_l3()``:

   - For each candidate host circle :math:`(c_x, c_y, r)`, computes all analytic ``LC`` intersections (``|dist| <= r + 1e-10``) and ``CC`` intersections (``d <= r1 + r2 + 1e-10`` and ``d >= |r1 - r2| - 1e-10``) against all **50,281** Level 3 curves.
   - Projects every crossing to its polar angle :math:`\theta \in [0, 2\pi)`, sorts, and deduplicates angles within ``1e-8`` rad (including wrap-around across :math:`2\pi`).
   - Tests whether any seed angle :math:`\theta_0 \in [0, 2\pi/n)` generates a full cyclic progression :math:`\theta_0 + 2\pi k/n` using vectorized ``np.searchsorted`` wrap-around checks (``< 1e-7`` rad). When ``len(seeds) > 800`` on ultra-dense hubs, applies a ``1e-6``-rad modular bin pre-filter (``Counter(round(a * 1e6) % round(2π * 1e6 / n))``) so dense rims stay exact with zero subsampling.
   - **Symbolic Verification:** Every iconic host circle (``C0``, ``C13``, ``C26``, ``C239``) is passed through ``demos/export_l3_discoveries_svgs.py`` to reconstruct its 4-layer SymPy ancestor DAG and confirm zero numerical false positives.

3. **Mode C — Circumscribed Tangent-Line Cage & Envelope Sieve (``L2–L3``)**
   A direct dual adaptation of Mode B:

   - Given unit-normal lines :math:`ax + by + c = 0`, filter all lines tangent to circle :math:`(c_x, c_y, r)` via ``||a*cx + b*cy + c| - r| < 1e-8``.
   - Sort normal angles :math:`\phi = \operatorname{atan2}(b, a) \in [0, 2\pi)` and run the identical :math:`2\pi/n` cyclic progression test.
   - Run the same test on all **4,278** emergent origin-centered envelope radii :math:`R = |c| / \sqrt{a^2 + b^2}` to check for unconstructed tangent cages around the origin.

What Mode C Immediately Revealed
--------------------------------

Switching from rim **vertices** to tangent **line normals** uncovered an exact structural lag across levels:

.. list-table:: Inscribed vs. Circumscribed Regular Polygons (:math:`L_2 \to L_3`)
   :header-rows: 1
   :widths: 14 28 28 30

   * - Level
     - Inscribed Orders
     - Circumscribed Tangent Cages
     - Emergent Origin Envelopes
   * - :math:`L_2`
     - ``{3: 36, 4: 16, 6: 14, 12: 2}``
     - **``0`` across all ``{3..24}``**
     - —
   * - :math:`L_3`
     - ``{3, 4, 5, 6, 8, 10, 12, 15, 24}``
     - **``{3: 210, 4: 66, 6: 36, 12: 14}``** · ``{5,8,10,15,24}: 0``
     - ``{3: 5, 4: 27, 6: 5}`` · higher orders ``0``

**Why:** Inscribed vertices are born from Level-:math:`k` intersections directly on a rim, whereas circumscribed tangent lines must join two defining points that **already existed at Level :math:`k - 1`**. Thus ``Circumscribed(L3)`` inherits ``Inscribed(L2) = {3, 4, 6, 12}``, generating **Archimedes' exact inner-and-outer polygon traps** on **``C12`` & ``C15``** (``36`` tangents each) and Vesica **``C0``** (``16`` tangents) — while circumscribed pentagons, octagons, decagons, 15-gons, and 24-gons wait for Level 4.

.. figure:: ../../_static/l3_wonders/regular_polygons_l0_to_l3_atlas.svg
   :alt: Regular polygon awakening matrix L0 to L3
   :align: center

   **Full L0 → L3 Awakening Matrix:** Inscribed ``{5, 8, 10, 15, 24}`` arrive at Level 3 while circumscribed tangent cages lag behind at ``{3, 4, 6, 12}``.

Next Methodological Step
------------------------

- Extend Mode B across **all 32,719** Level 3 circles (beyond the initial 240 core/axial scan) to produce an exhaustive global count of inscribed pentagons, octagons, decagons, 15-gons, 24-gons, and any hidden higher-order polygons.
- Full catalog record: :doc:`../../observations/06-regular-polygons-and-circumscribed-lag/index`.
