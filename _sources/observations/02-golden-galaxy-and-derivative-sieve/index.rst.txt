:type: observation
:order: 2
:author: phi ARCHITECT
:date: 26.364
:categories: observation, level-3, golden-ratio
:tags: golden-sections, derivative-sieve, thales-strips, pencils, zero-test
:excerpt: 46,534,968 exact SymPy-certified golden sections populate 10,694,683 unique points (0.62% of L3) with zero false positives — and 21.04% peel away as derivative parallel strips and concurrent ray pencils.

===============================================
02. The Golden Galaxy & Derivative Sieve
===============================================

.. container:: lead

   Out of roughly **1.72 billion** intersections in Level 3, exactly **10,694,683** unique points (**0.62%**) participate in **46,534,968** SymPy-certified golden sections — with **zero false positives**.

Observation & Level Progression
===============================

- **Level 0 & Level 1:** **0** golden sections.
- **Level 2 (203 points, 10 lines, 16 circles):** **50** golden sections (**34** lying on lines, :math:`k=2: 14`, :math:`k=3: 10`, :math:`k_{\max} = 3`), creating **26** distinct :math:`\sqrt{5}` points. Notably, all **10** Level 2 lines alone generate **0** ``LLL`` golden sections.
- **Level 3 (50,281 curves):** **46,534,968** certified golden sections distributed across **10,694,683** unique points — surging from ``0%`` to **0.62%** globally (**1.07%–1.26%** around the super-pencil hubs :math:`V, W`).

Analysis Method & Discovery Pipeline
====================================

Exhaustively checking every collinear triple in 2D would be hopeless. Our pipeline (``src/geometor/levels/l3_fast_scan.py`` + ``demos/analyze_l3_derivative_sieve.py``) solved this in **240.7 CPU-hours** with exact rigor:

1. **Klein :math:`D_2` Symmetry Folding:** Reduce **17,562** carrier lines to **4,449** canonical orbit representatives (:math:`3.95\times` speedup).
2. **1D Carrier-Line Pivot:** Project every intersecting line and circle onto each carrier line's 1D arc-length parameter :math:`t` (e.g., ``67,901`` crossings on ``orbit 3265``).
3. **3-Stage Verification Cascade:** High-speed C99 float64 ratio screen :math:`\to` 60-digit ``mpmath`` filter :math:`\to` **100% exact SymPy ``zero_test``** eliminating every numerical coincidence.
4. **Derivative Sieve Classification:** Using ``demos/analyze_l3_derivative_sieve.py`` (**13.83 s** over all 46.5M sections), tag each ``LLL`` triple by whether its 3 cutting lines are mutually parallel (Thales strip), partially parallel, or concurrent in a single projective pencil hub.

Mathematical Derivation & Exact Proof
=====================================

Three ordered collinear points :math:`P, Q, R` with 1D carrier coordinates :math:`t_P < t_Q < t_R` form an exact golden section if and only if:

.. math::

   \frac{t_Q - t_P}{t_R - t_Q} = \phi \quad\text{or}\quad \frac{t_R - t_Q}{t_Q - t_P} = \phi, \qquad \phi = \frac{1 + \sqrt{5}}{2}.

Rewritten algebraically for exact ``zero_test`` verification:

.. math::

   (t_Q - t_P) - \phi\,(t_R - t_Q) = 0 \qquad\text{or}\qquad (t_R - t_Q) - \phi\,(t_Q - t_P) = 0.

Because parallel projection and central (perspectivity) projection across concurrent rays preserve ratios/cross-ratios, once a single golden ratio exists on a transversal, **every** other line slicing the same **3 parallel lines** (a Thales strip) or **3 concurrent rays** (a pencil) inherits a derivative golden section automatically.

Verified Data Breakdown & Visual Plates
=======================================

**Provenance by Cutting-Curve Type (46,534,968 expanded sections, ``l3_derivative_sieve_summary.json``):**

.. list-table:: Cutting-Curve Provenance & Derivative Peel
   :header-rows: 1
   :widths: 38 22 20 20

   * - Category
     - Expanded Sections
     - Share
     - Notes
   * - ``LLL`` (3 lines)
     - **30,819,408**
     - 66.23%
     - Dominant carrier class
   * - ``LLC`` (2 lines, 1 circle)
     - **6,234,850**
     - 13.40%
     - Hybrid cuts
   * - ``LCC`` (1 line, 2 circles)
     - **5,079,674**
     - 10.92%
     - Hybrid cuts
   * - ``CCC`` (3 circles)
     - **4,401,036**
     - 9.46%
     - Pure compass cuts
   * - **Peeled: 3-Parallel Thales Strips**
     - **5,519,106**
     - 11.86%
     - **352** unique strips (:math:`15{,}679\times` reuse)
   * - **Peeled: Concurrent 3-Ray Pencils**
     - **4,270,511**
     - 9.18%
     - Projective fan clones
   * - **Total Derivative Peel**
     - **9,789,617**
     - **21.04%**
     - Remaining non-parallel, non-concurrent ``LLL``: **16,761,479**

**Local ``~1%`` Bijection Around Super-Pencil Hub :math:`W = (0, +\sqrt{15}/2)`:**

- At ``385×`` (:math:`\text{half\_x} = 0.035`, ``469 L + 776 C``): **291,561** unique crossings match **3,675 / 3,675** cached golden points 1-to-1 (**1.26%**).
- At ``2,250×`` (:math:`\text{half\_x} = 0.006`, ``212 L + 309 C``): **29,292** crossings (**6,430** :math:`\deg \ge 3` hubs) yield **313** golden points (**1.07%**).

.. figure:: ../../_static/l3_wonders/l3_totality_golden_field.png
   :alt: Level 3 Golden Galaxy of 10,694,683 unique golden points
   :align: center

   **The Level 3 Golden Galaxy:** **10,694,683** exact SymPy-certified golden points spanning the Level 3 field (**0.62%** of all crossings).

.. figure:: ../../_static/l3_wonders/l3_derivative_sieve_primitives.svg
   :alt: Derivative sieve primitives — parallel Thales strips vs concurrent ray pencils
   :align: center

   **Derivative Sieve Primitives:** Peeling **9,789,617** cloned sections (**21.04%**) generated by **352** parallel Thales strips and concurrent 3-ray pencils.

Open Questions & Further Research
=================================

1. **Non-Concurrent ``LLL`` Residual:** Decompose the remaining **16,761,479** non-parallel, non-concurrent ``LLL`` sections (plus **4,268,312** 2-parallel sections) by similarity blueprint to measure how many *truly independent* golden mechanisms survive.
2. **Global Golden Density Map:** Compute the exact golden-fraction ratio :math:`\rho_\phi(r)` as a function of radius from :math:`r = 0` out to the ``13.5`` circle wall and beyond.
3. **Companion Episode:** `Episode 2 — The Golden Galaxy <https://www.youtube.com/playlist?list=PLfJeqyhODE3s>`_ · :doc:`../03-sqrt5-free-first-birth-theorem/index`.
