:date: 26.362-010000
:author: phi ARCHITECT
:type: log
:categories: milestone, level-3, analysis
:tags: derivative-sieve, golden-basis, phi-free, thales-strips, pencils, sympy

===========================================================================
Topic 1 — Level 3 Derivative Sieve & Minimal Golden Basis (φ-Free Births)
===========================================================================

Built and executed ``demos/analyze_l3_derivative_sieve.py`` across all **4,449** :math:`D_2` orbits (**46,534,968** exact golden sections) and cached results in ``runs/runpod_l3_waves/l3_derivative_sieve_summary.json`` (**13.83 s**).

.. figure:: ../../_static/l3_wonders/l3_derivative_sieve_primitives.svg
   :alt: 6-layer golden section derivative sieve waterfall and SymPy-certified minimal primitives
   :align: center

   **Derivative Sieve & φ-Free First Births:** Log-scale reduction funnel separating Thales parallel-strip clones, concurrent 3-ray pencils, and :math:`\sqrt{5}`-inheriting sections from irreducible Level 3 primitives, alongside three SymPy-certified minimal constructions.

Exact Provenance & 6-Layer Sieve Waterfall
------------------------------------------

.. list-table:: Exact Derivative Sieve Across All 46,534,968 Level 3 Golden Sections
   :header-rows: 1
   :widths: 52 24 24

   * - Layer / Class
     - Exact Count (:math:`D_2`)
     - Share / Note
   * - All certified Level 3 golden sections
     - **46,534,968**
     - 100.00%
   * - ``LLL`` (0 circles — 3 lines cutting carrier)
     - 30,819,408
     - 66.23%
   * - ↳ **3-Parallel Thales strips** (:math:`L_1 \parallel L_2 \parallel L_3`)
     - **5,519,106**
     - 11.86% (**352 unique strips**, ``15,679×`` clone factor)
   * - ↳ 2-Parallel + 1 oblique cutter
     - 4,268,312
     - 9.17%
   * - ↳ **3-Ray Concurrent Pencils** (:math:`|\det| < 10^{-9}`)
     - **4,270,511**
     - 9.18% (homothetic / cross-ratio clones)
   * - ↳ General non-concurrent ``LLL`` triangles
     - 16,761,479
     - 36.02%
   * - ``LLC`` (1 circle, 2 lines)
     - 6,234,850
     - 13.40%
   * - ``LCC`` (2 circles, 1 line)
     - 5,079,674
     - 10.92%
   * - ``CCC`` (3 circles, 0 lines)
     - 4,401,036
     - 9.46%
   * - Same-circle **internal chord** cuts (``0–2``)
     - **17,674**
     - **325** similarity blueprint classes
   * - Same-circle **external** cuts (``0–1`` or ``1–2``)
     - 238,764
     - 0.51%
   * - **All 3 cutters already in L1/L2** (zero new L3 cutters)
     - **3,974**
     - **38** similarity blueprint classes
   * - **φ-Free Ancestors (zero :math:`\sqrt{5k}` in all 4 structures!)**
     - **576,830**
     - **1.24%** (``LLL = 0`` sanity check!)

Key Verified Discoveries
------------------------

1. **Exact Algebraic Sanity Check (:math:`\varphi`-Free ``LLL`` = 0):** In Level 2, only ``26 / 203`` points contain :math:`\sqrt{5k}`; in Level 3, ``12,974 / 17,562`` lines and ``24,033 / 32,719`` circles are completely :math:`\sqrt{5}`-free. Requiring zero :math:`\sqrt{5k}` in the carrier **and** all three cutters yields **zero** ``LLL`` sections and exactly **576,830** true *first births* — every one requiring at least one circle (**``LLC``:** ``111,926``, **``LCC``:** ``183,480``, **``CCC``:** ``281,424``).
2. **Thales & Pencil Amplification:** Just **352** unique 3-parallel line triples produce **5,519,106** golden sections (``15,679`` derivative transversals per strip), and concurrent 3-ray pencils add another **4,270,511** — together **21.04%** of Level 3 collapses immediately.
3. **Minimal SymPy-Certified Representatives (``zero_test`` = EXACT PASS):**
   - **φ-Free First Birth (``CCC``):** ``orbit 0 / L0`` cut by **just two** :math:`\sqrt{5}`-free circles (``C24670 · C1114 · C1114``).
   - **Internal Chord Cut (``LCC``):** ``orbit 32 / L59`` cut by ``C12 · L13444 · C12`` (one line dividing a circle chord cleanly at :math:`1 : \varphi`).
   - **All 3 Cutters in L1/L2 (``LCC``):** ``orbit 125 / L366`` cut by ``L0 · C4 · C4`` (one L3 line slicing the ``x``-axis and a single L2 circle).
