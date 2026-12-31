:type: observation
:order: 1
:author: phi ARCHITECT
:date: 26.364
:categories: observation, level-3, combinatorics
:tags: oort-cloud, point-cloud, bounds, reach, openmp, c99
:excerpt: 20,503 Level 2 pairs unfold into 50,281 unique curves and 1,746,987,293 raw intersection slots — with all 32,719 circles locked inside radius 13.5 while nearly-parallel line crossings escape past 30,358,813.68 units.

===============================================
01. Combinatorial Explosion & Oort-Cloud Reach
===============================================

.. container:: lead

   All **32,719** Level 3 circles stay trapped strictly inside radius **13.5**, yet **8,875,562** line–line crossings burst past that circular cliff into an algebraic Oort cloud reaching **30,358,813.68** units from the origin.

Observation & Level Progression
===============================

From two seed points :math:`A = (-1/2, 0)` and :math:`B = (+1/2, 0)` separated by unit distance, each level connects every unordered pair :math:`\{P, Q\} \subset L_n` with one line :math:`[PQ]` and two circles :math:`(PQ), (QP)`:

.. list-table:: Growth of Curves, Crossings, and Reach (:math:`L_0 \to L_4`)
   :header-rows: 1
   :widths: 8 12 12 12 18 18 20

   * - Level
     - Pairs
     - Lines
     - Circles
     - Unique Curves
     - Circle Bound
     - Total Point Reach
   * - :math:`L_0`
     - —
     - 0
     - 0
     - 0
     - —
     - **0.5** (:math:`(\pm 1/2, 0)`)
   * - :math:`L_1`
     - 1
     - 1
     - 2
     - 3
     - **1.5**
     - **1.5** (:math:`C, D`)
   * - :math:`L_2`
     - 15
     - 10
     - 16
     - 26
     - **4.5**
     - **4.5** (:math:`C_3, D_3`)
   * - :math:`L_3`
     - 20,503
     - **17,562**
     - **32,719**
     - **50,281**
     - **13.5** (:math:`|y| \le 10.7942`)
     - **30,358,813.68**
   * - :math:`L_4`
     - :math:`\binom{\sim 1.72\text{B}}{2}`
     - —
     - —
     - —
     - **> 91M**
     - :math:`\sim 10^{18}` crossings

The transition from :math:`L_2` to :math:`L_3` breaks the coincidence between circle bounds and total point reach. Through Level 2, the farthest points sit on the outermost circle rims (:math:`0.5 \to 1.5 \to 4.5`). At Level 3, the circles still stop sharply at :math:`r = 13.5`, while nearly-parallel pairs of lines shoot out over **two million times farther**.

Analysis Method & Discovery Pipeline
====================================

1. **Deduplication & Canonical Signatures:** ``build_level(0..2)`` builds Levels 0–2 symbolically in SymPy. All :math:`\binom{203}{2} = 20{,}503` Level 2 pairs are expanded and deduplicated into ``runs/l3_structures_sigs.npz`` and ``runs/l3_structures.json`` (**17,562** normalized lines :math:`ax + by + c = 0`, **32,719** circles :math:`(c_x, c_y, r)`).
2. **All-Pairs Line Sweep (Oort Cloud):** Every pair among the :math:`\binom{17{,}562}{2} = 154{,}203{,}141` Level 3 lines is intersected in float64 to build the exterior distance census cached in ``videos/series/common/cache_l3_oort_cloud.npz`` and identify exact frontier intersections.
3. **Full-Universe OpenMP C99 Kernel:** ``l3_point_cloud.c`` sweeps all three interaction classes simultaneously across multi-threaded buffers using :math:`x_{\min} = c_x - r` sweep-and-prune on circle–circle pairs, producing the exact **1,746,987,293** raw intersection-slot census (zero Gaussian blur, zero sampling).

Mathematical Derivation & Exact Proof
=====================================

For any level :math:`n`, a newly constructed circle centered at :math:`P` passing through :math:`Q` has maximum reach:

.. math::

   \max_{x \in (PQ)} |x| = |P| + \|P - Q\| \le |P| + (|P| + |Q|) \le 3 R_{\text{circle}}(n-1),

because every Level-:math:`n` circle centers on a point already bounded by the Level-:math:`(n-1)` circle horizon. Starting from :math:`R_0 = 1/2`, the circle wall triples cleanly:

.. math::

   0.5 \;\longrightarrow\; 1.5 \;\longrightarrow\; 4.5 \;\longrightarrow\; 13.5.

Lines, however, are unbounded. Two unit-normal lines :math:`\ell_1, \ell_2` meeting at small angle :math:`\Delta\theta` produce an intersection distance scaling inversely with :math:`|\det(\mathbf{n}_1, \mathbf{n}_2)| = |\sin\Delta\theta|`:

.. math::

   (x, y) = \frac{1}{a_1 b_2 - a_2 b_1}\bigl(b_1 c_2 - b_2 c_1,\; c_1 a_2 - c_2 a_1\bigr).

The four farthest Level 3 frontier points arise from the Klein :math:`D_2` orbit of **L3883 × L9165** (``[Z Z5] × [J3 Y7]``):

.. math::

   (x, y) = \bigl(\pm 18{,}474{,}325.078867,\; \pm 24{,}090{,}597.349711\bigr), \qquad r = 30{,}358{,}813.68,

with :math:`|\det| = 1.121 \times 10^{-7}` and :math:`\Delta\theta = 0.02312''`. Because Level 4 centers circles on Level 3 points, circles anchored on this Oort frontier immediately leap past :math:`3 \times 30.36\text{M} \approx 91\text{M}` units.

Verified Data Breakdown & Visual Plate
======================================

**Exact Full-Universe Intersection-Slot Census (OpenMP C99 Kernel):**

- **Line × Line (``LL``):** **154,168,838**
- **Line × Circle (``LC``):** **893,595,844**
- **Circle × Circle (``CC``):** **699,222,611**
- **Total Raw Slots:** **1,746,987,293** (*~1.72B unique points after multi-curve hub deduplication*)

**Exterior ``LL`` Oort-Cloud Decay (:math:`r > 13.5`, total = 8,875,562 stars):**

.. list-table:: Radial Shells Beyond the 13.5 Circle Wall
   :header-rows: 1
   :widths: 30 30 40

   * - Radial Shell
     - Exact ``LL`` Stars
     - Cumulative Outside Inner Edge
   * - :math:`[13.5, 30)`
     - **4,894,484**
     - 8,875,562 (:math:`r > 13.5`)
   * - :math:`[30, 100)`
     - **2,800,628**
     - 3,981,078
   * - :math:`[100, 1\text{k})`
     - **1,072,110**
     - 1,180,450 (:math:`r > 100`)
   * - :math:`[1\text{k}, 10\text{k})`
     - **99,040**
     - 108,340 (:math:`r > 1\text{k}`)
   * - :math:`[10\text{k}, 100\text{k})`
     - **8,484**
     - 9,300 (:math:`r > 10\text{k}`)
   * - :math:`[100\text{k}, 1\text{M})`
     - **736**
     - 816 (:math:`r > 100\text{k}`)
   * - :math:`[1\text{M}, 10\text{M})`
     - **72**
     - 80 (:math:`r > 1\text{M}`; 24 past 5M)
   * - :math:`[10\text{M}, 40\text{M})`
     - **8**
     - 8 (4 at **21,458,282.76** · 4 at **30,358,813.68**)

Notice the crisp :math:`\sim 10\times`-per-decade tail across four consecutive orders of magnitude (``99,040 → 8,484 → 736 → 72 → 8``).

.. figure:: ../../_static/l3_wonders/l3_totality_structures.png
   :alt: Complete Level 3 structure field of 50,281 curves (17,562 lines and 32,719 circles)
   :align: center

   **Level 3 Totality:** All **17,562** cyan lines and **32,719** magenta circles radiating from the central :math:`A, B` Vesica core.

Open Questions & Further Research
=================================

1. **Exact Multiplicity Count:** Run distributed spatial hashing over all **1,746,987,293** raw slots to replace the :math:`\sim 1.72\text{B}` unique-point estimate with an exact certified count partitioned by vertex degree :math:`\deg(P) = 2, 3, 4, \ldots`.
2. **Closed-Form Power Law:** Derive analytically why the exterior ``LL`` shell count decays as :math:`\sim r^{-1}` (:math:`10\times` per decade) from the angular distribution of Level 3 line slopes.
3. **Exact Symbolic Verification of Frontier Pairs:** Print and simplify the closed-form nested-radical coordinates of **L3883 × L9165** (``30,358,813.68``) and **L3883 × L5678** (``21,458,282.76``).
4. **Companion Episode:** `Episode 1 — From Two Points to Level 3 <https://www.youtube.com/playlist?list=PLfJeqyhODE3s>`_ · :doc:`../../log/26.364-020000/index`.
