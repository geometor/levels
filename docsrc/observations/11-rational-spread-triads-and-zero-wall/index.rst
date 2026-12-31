:type: observation
:order: 11
:author: phi ARCHITECT
:date: 26.364
:categories: observation, level-3, rational-trigonometry, triangles
:tags: right-triangles, spreads, pythagorean-triples, kepler-triangle, zero-absences
:excerpt: Level 2 packs 7,332 right triangles across 448 distinct rational spreads — yet classic Pythagorean triples (3,4,5), (5,12,13), (7,24,25), (8,15,17), 17-gon (1:4:√17), and Kepler's triangle are ALL EXACTLY ZERO through Level 3 line spreads.

====================================================
11. Rational Spread Triads & The Classic Zero Wall
====================================================

.. container:: lead

   Out of **7,332** right triangles in Level 2 — spanning **448** distinct spreads — **not a single classic Pythagorean triple** (``3–4–5``, ``5–12–13``, ``7–24–25``, ``8–15–17``) exists. Even across **all 17,562 Level 3 lines**, their spreads stay **exact zero**.

Observation & Level Progression
===============================

- **Level 0:** **0** right triangles.
- **Level 1 (6 points):** **4** Thales-inscribed :math:`30^\circ\text{–}60^\circ\text{–}90^\circ` right triangles (e.g., ``E–A–D``, spread :math:`s = 1/4`).
- **Level 2 (203 points):** **7,332** right triangles (**1,248** Thales-inscribed + **6,084** free-standing) spanning **448** distinct rational/algebraic spreads — dominated by Eisenstein, square, Bronze, and golden families.
- **Exact Zero Wall (L2 Right Triangles & All 17,562 L3 Line Spreads):** ``(3, 4, 5)``, ``(5, 12, 13)``, ``(7, 24, 25)``, ``(8, 15, 17)``, the ``17``-gon ratio ``(1 : 4 : √17)``, and Kepler's triangle ``(1 : √φ : φ)`` are **all strictly 0**.

Analysis Method & Discovery Pipeline
====================================

``demos/analyze_right_triangles_triples.py`` (cached in ``runs/runpod_l3_waves/right_triangles_triples_summary.json``):

1. **Rational Trigonometry Spread Census:** Following Wildberger's Rational Trigonometry, measure every triangle angle using **spread** :math:`s = \sin^2\theta = 1 - (\mathbf{u}\cdot\mathbf{v})^2 / (\|\mathbf{u}\|^2 \|\mathbf{v}\|^2)` (exact zero when orthogonal, exact algebraic number with zero inverse trig).
2. **All-Pairs Right-Vertex Scan (L2):** Group Level 2 direction vectors per vertex :math:`P` and identify perpendicular pairs (:math:`\mathbf{u}\cdot\mathbf{v} = 0` within :math:`10^{-9}`, verified symbolically), cataloging all **7,332** right triangles and checking whether each hypotenuse is a diameter of a Level 2 circle (Thales-inscribed).
3. **Full L3 Line-Spread Audit:** Compute the spread between every distinct pair among all **17,562** Level 3 line normals and test exact membership against target Pythagorean, Kepler, and ``17``-gon spread values.

Mathematical Derivation & Exact Proof
=====================================

For a primitive Pythagorean triple :math:`(a, b, c)` with :math:`a^2 + b^2 = c^2`, its acute spreads are strictly **rational squares-over-squares**:

.. math::

   s_{3,4,5} = \frac{9}{25},\; \frac{16}{25}, \qquad s_{5,12,13} = \frac{25}{169},\; \frac{144}{169}, \qquad s_{7,24,25} = \frac{49}{625}, \qquad s_{8,15,17} = \frac{64}{289}.

The universal construction begins with the **hexagonal seed** :math:`\{A, B, E, F\}` whose primary generators sit in :math:`\mathbb{Q}(\sqrt{3})` rather than a square Cartesian lattice. While :math:`45^\circ\text{–}45^\circ\text{–}90^\circ` (:math:`s = 1/2`), cube-diagonal :math:`1:\sqrt{2}:\sqrt{3}` (:math:`s = 1/3`), and golden :math:`1:2:\sqrt{5}` (:math:`s = 1/5`) emerge immediately from unit circles intersecting hex lines, hitting the ``3–4–5`` slope (:math:`3/4`) requires constructing a rational point with denominator/numerator ratio ``3:4`` — which fails to occur among the **203** points of Level 2 or any of the **17,562** lines of Level 3.

Verified Data Breakdown & Visual Plate
======================================

**Dominant Level 2 Right-Triangle Families (7,332 total, 448 distinct spreads):**

.. list-table:: Named Right Triangles Present vs. Strictly Absent
   :header-rows: 1
   :widths: 30 22 24 24

   * - Triangle Family
     - Ratio / Angles
     - Spread :math:`s`
     - Count (L2 / L3 Lines)
   * - Half-Equilateral (``A–E–D``)
     - ``30°–60°–90°``
     - :math:`1/4, 3/4`
     - **868** (L1: 4)
   * - ``15°–75°–90°``
     - ``15°–75°–90°``
     - :math:`(2 - \sqrt{3})/4`
     - **296**
   * - Half-Square (``A–I4–U8``)
     - ``45°–45°–90°``
     - :math:`1/2`
     - **292**
   * - Eisenstein (``A–D–B2``)
     - :math:`\sqrt{3}:2:\sqrt{7}`
     - :math:`3/7`
     - **280**
   * - Bronze (``A–P–Q4``)
     - :math:`2:3:\sqrt{13}`
     - :math:`1/13`
     - **140**
   * - Twisted-Hex (``C–V–Y``)
     - :math:`\sqrt{3}:\sqrt{5}:2\sqrt{2}`
     - :math:`3/8`
     - **112**
   * - Cube-Diagonal (``E–C–N3``)
     - :math:`1:\sqrt{2}:\sqrt{3}`
     - :math:`1/3`
     - Present
   * - Golden (``A–A7–S8``)
     - :math:`1:2:\sqrt{5}`
     - :math:`1/5`
     - Present
   * - Pentagon-Half (``E–K4–V5``)
     - :math:`1:\phi:\sqrt{2+\phi}`
     - :math:`1/\phi^2` *(approx)*
     - Present
   * - **``(3, 4, 5)``**
     - ``3–4–5``
     - :math:`9/25, 16/25`
     - **0 / 0**
   * - **``(5, 12, 13)``**
     - ``5–12–13``
     - :math:`25/169`
     - **0 / 0**
   * - **``(7, 24, 25)`` & ``(8, 15, 17)``**
     - Pythagorean
     - :math:`49/625, 64/289`
     - **0 / 0**
   * - **``17``-gon & Kepler**
     - :math:`1:4:\sqrt{17}` · :math:`1:\sqrt{\phi}:\phi`
     - :math:`1/17` · :math:`1/\phi^2`
     - **0 / 0**

.. figure:: ../../_static/l3_wonders/right_triangles_triples_atlas.svg
   :alt: Atlas of Level 2 right triangles, rational spreads, and zero-wall absences
   :align: center

   **Right Triangles & Rational Spreads Atlas:** Dominant algebraic triples in Level 2 juxtaposed against the exact zero wall for classic Pythagorean triples.

Open Questions & Further Research
=================================

1. **First Birth of ``3–4–5``:** Determine whether the classic ``3–4–5`` triangle first appears at **Level 3** via *two new L3 points* (untested inside the full ``1.72B`` point set) or waits until **Level 4** lines.
2. **Rational-Spread Fraction Check:** List *every* purely rational spread :math:`s \in \mathbb{Q}` occurring among the **17,562** Level 3 line normals and compare against small Pythagorean denominators.
3. **Companion Episode:** `Episode 7 — The Triads <https://www.youtube.com/playlist?list=PLfJeqyhODE3s>`_ · :doc:`../../log/26.362-080000/index`.
