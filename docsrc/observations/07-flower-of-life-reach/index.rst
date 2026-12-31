:type: observation
:order: 7
:author: phi ARCHITECT
:date: 26.364
:categories: observation, level-3, circles, lattice
:tags: flower-of-life, seed-of-life, eisenstein-lattice, dual-flower
:excerpt: Level 2 reaches only 5/7 of the Seed of Life; Level 3 completes the 7/7 Double Seed of Life and reaches 17/19 of the classical 19-circle Flower of Life — missing only (-2, ±√3/2) around A and (+2, ±√3/2) around B.

==============================
07. Exact Flower of Life Reach
==============================

.. container:: lead

   On the unit Eisenstein triangular lattice, **even the 7-circle Seed of Life is incomplete at Level 2** (**5/7**). Level 3 completes the **7/7 Double Seed of Life** and reaches **17/19** of the classical 19-circle Flower of Life around both seeds — missing exactly **two outer petals** per side.

Observation & Level Progression
===============================

Define the unit Eisenstein lattice anchored at Seed :math:`A = (-1/2, 0)`:

.. math::

   P_{m,n} = \left(-\frac{1}{2} + m + \frac{n}{2},\; \frac{n\sqrt{3}}{2}\right), \qquad m, n \in \mathbb{Z}, \qquad r = 1.

Counting unit circles centered on lattice sites:

.. list-table:: Flower of Life Shell Coverage (:math:`r = 1` & Dual :math:`r = \sqrt{3}`)
   :header-rows: 1
   :widths: 12 24 22 22 20

   * - Level
     - Unit Circles (:math:`r=1`)
     - Seed of Life (7)
     - Flower of Life (19)
     - Outer Shells (37 / 61)
   * - :math:`L_1`
     - **2** (Vesica Piscis)
     - **2 / 7**
     - **2 / 19**
     - —
   * - :math:`L_2`
     - **6**
     - **5 / 7** *(incomplete)*
     - **5 / 19**
     - —
   * - :math:`L_3`
     - **30** *(of 167 total :math:`r=1`)*
     - **7 / 7** *(Double Seed: 10)*
     - **17 / 19** *(per seed)*
     - **25 / 37** · **29 / 61**

At the same time, the :math:`30^\circ`-rotated **:math:`r = \sqrt{3}` Dual Flower of Life** centered on the Vesica peaks :math:`E = (0, -\sqrt{3}/2)` and :math:`F = (0, +\sqrt{3}/2)` reaches **16 / 19** (**20** lattice circles out of **157** total :math:`r = \sqrt{3}` circles in Level 3).

Analysis Method & Discovery Pipeline
====================================

1. **Exact Lattice Classification:** Every constructed point in ``build_level(1..2)`` and every circle in ``runs/l3_structures_sigs.npz`` is projected onto the oblique Eisenstein basis :math:`(1, 0)` and :math:`(1/2, \sqrt{3}/2)` with tolerance :math:`10^{-8}` to identify exact integer sites :math:`(m, n)` and exact radii :math:`r = 1` or :math:`r = \sqrt{3}`.
2. **Neighbor-Distance Audit:** To explain *why* the two missing petals failed to appear despite their centers existing in :math:`L_2`, we computed the minimum pairwise Euclidean distance from every one of the **34** Level 2 Eisenstein lattice points to the remaining **202** Level 2 points.

Mathematical Derivation & Exact Proof
=====================================

For a unit circle :math:`(C\,Q)` centered at lattice point :math:`C` to appear in Level 3, **both** of the following must hold in Level 2:

1. :math:`C \in L_2`, and
2. There exists at least one neighbor :math:`Q \in L_2` with :math:`\|C - Q\| = 1`.

**Why Only Two Petals Are Missing Around Each Seed:**

- Around Seed :math:`A = (-1/2, 0)`, the two missing petals are :math:`(m, n) = (-2, 1)` and :math:`(-1, -1)` at exact coordinates **:math:`(-2.0, \pm\sqrt{3}/2)`**.
- Around Seed :math:`B = (+1/2, 0)`, by reflection symmetry, the two missing petals lie at **:math:`(+2.0, \pm\sqrt{3}/2)`**.
- All **four** missing centers *do exist* inside the **34** Eisenstein lattice points of Level 2 — yet **none of them has a distance-1 neighbor in Level 2**! Their nearest Level 2 neighbors lie at distance :math:`\sqrt{3}` or :math:`2`, so Level 3 centers :math:`r = \sqrt{3}` and :math:`r = 2` circles on them instead of :math:`r = 1`.

Because Level 3 immediately populates distance-1 neighbors around every one of those four sites, **Level 4 closes 19 / 19 of the classical Flower of Life** (and advances far into outer hex shells).

Verified Data Breakdown
=======================

- **Level 2 Seed-of-Life Gaps:** Missing :math:`(-1, \pm\sqrt{3}/2)` around :math:`A` and :math:`(+1, \pm\sqrt{3}/2)` around :math:`B` (**5 / 7** complete).
- **Level 3 Unit Lattice Coverage:** **30** Eisenstein :math:`r = 1` circles spanning :math:`x \in [-4.5, +4.5]` (**167** total :math:`r = 1` circles when non-lattice centers are included).
- **Interlocking Double Seed of Life:** **10** unit circles covering **7 / 7** around :math:`A` and **7 / 7** around :math:`B` simultaneously.
- **Level 3 Flower-of-Life Gaps:** Missing only **:math:`(-2.0, \pm\sqrt{3}/2)`** around :math:`A` (**17 / 19**) and **:math:`(+2.0, \pm\sqrt{3}/2)`** around :math:`B` (**17 / 19**).
- **Dual :math:`r = \sqrt{3}` Flower of Life:** **20** lattice circles (of **157** total :math:`r = \sqrt{3}` circles), reaching **16 / 19** around :math:`E` and :math:`F`.

.. note::

   An interactive Flower-of-Life overlay SVG comparing **Level 1 (2/7)**, **Level 2 (5/7)**, **Level 3 (17/19)**, and the missing :math:`(\pm 2, \pm\sqrt{3}/2)` petals is queued as a dedicated visual plate (see Open Questions below).

Open Questions & Further Research
=================================

1. **Higher-Radius Hex Flowers:** Check exact coverage of the :math:`r = 2`, :math:`r = \sqrt{7}`, and :math:`r = 3` Eisenstein lattice circle families across Level 3's **32,719** circles.
2. **Minimum Level for Full Shell-:math:`k` Closure:** Determine the exact shell radius completed at Level 4 given the missing-neighbor bottleneck rule.
3. **Add Dedicated Git-Tracked SVG Plate:** Export ``docsrc/_static/l3_wonders/l3_flower_of_life_reach.svg`` highlighting the **30** :math:`r = 1` circles and the **4** missing outer-corner petals.
4. **Companion Episode:** `Episode 5 — The Circles <https://www.youtube.com/playlist?list=PLfJeqyhODE3s>`_ · :doc:`../08-rosette-law-and-coaxial-skeleton/index`.
