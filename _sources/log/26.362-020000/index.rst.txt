:date: 26.362-020000
:author: phi ARCHITECT
:type: log
:categories: milestone, level-3, analysis
:tags: prime-zoo, square-free, gauss-17gon, sqrt17, sympy

===================================================================================
Topic 2 — Square-Free Prime Awakening Zoo (√p Census) & Exact Gauss 17-gon Proof
===================================================================================

Executed ``demos/analyze_l3_prime_zoo_17gon.py`` (**32.85 s**) across ``L0, L1, L2`` and all **50,281** Level 3 structures, caching results in ``runs/runpod_l3_waves/l3_prime_zoo_17gon_summary.json``.

.. figure:: ../../_static/l3_wonders/l3_prime_zoo_17gon.svg
   :alt: Prime awakening census across L0 to L3 and sqrt(17) circle constellation
   :align: center

   **Square-Free Prime Awakening Zoo & Exact Gauss 17-gon:** Log-scale counts of all primes :math:`p` dividing square-free radicands inside :math:`\sqrt{d}` across 50,281 Level 3 structures (colored by first-appearance level), paired with the 45 exact :math:`\sqrt{17}` circles and SymPy certification scorecard.

Prime Awakening Progression (:math:`L_0 \to L_3`)
-------------------------------------------------

- **Level 0:** ``[]`` (pure rationals :math:`\mathbb{Q}`)
- **Level 1 (Vesica):** ``[3]`` (1 prime)
- **Level 2:** ``[2, 3, 5, 7, 11, 13]`` (5 new primes — **6 total**)
- **Level 3:** **17 distinct primes** — **11 brand-new primes awaken:** ``[17, 19, 23, 29, 31, 37, 41, 43, 47, 67, 73]``

.. list-table:: Exact Level 3 Structure Counts by Prime :math:`p` Inside :math:`\sqrt{d}`
   :header-rows: 1
   :widths: 16 20 20 44

   * - Prime :math:`p`
     - First Level
     - L3 Structures
     - Note
   * - ``3``
     - L1
     - **49,135**
     - Present in 97.7% of all L3 structures
   * - ``11``
     - L2
     - **17,627**
     - #2 prime overall — outnumbers ``5`` and ``2``!
   * - ``5``
     - L2
     - 13,274
     - Golden ratio & pentagon radical core
   * - ``2``
     - L2
     - 10,887
     - Diagonal / octagon family
   * - ``13``
     - L2
     - 10,262
     - Bronze ratio family
   * - ``7``
     - L2
     - 9,589
     - Eisenstein / ``√21`` family
   * - ``19``
     - **L3 (NEW)**
     - **113**
     - Most abundant new prime in Level 3
   * - ``17``
     - **L3 (NEW)**
     - **45**
     - All **45 circles** (``0`` lines); Gauss 17-gon seed
   * - ``31, 23``
     - **L3 (NEW)**
     - 34 · 30
     - Newly awakened quadratic circles
   * - ``47, 37``
     - **L3 (NEW)**
     - 18 · 18
     - Newly awakened quadratic circles
   * - ``43, 73``
     - **L3 (NEW)**
     - 12 · 12
     - Newly awakened quadratic circles
   * - ``29, 67, 41``
     - **L3 (NEW)**
     - 6 · 6 · 6
     - Rare high-prime awakening circles

Exact SymPy Gauss 17-gon Certification (:math:`\sqrt{17}`)
----------------------------------------------------------

- **Level 3 ``√17`` structures:** **0 lines, 45 exact circles** (simplest circle: ``C5259``, exact radius :math:`\sqrt{34} = \sqrt{2}\sqrt{17}`).
- **Exact ``x``-axis certification (``|x| ≤ 3``, ``20,771`` unique points):** Out of **54** float :math:`\frac{1+\sqrt{17}}{2}` candidates (``tol = 1e-12``), **52 pass 100% exact SymPy ``zero_test``** and **2 are rejected** as floating-point near-misses.
- **Full 17-gon chords (:math:`\cos(2\pi/17)` / nested :math:`\sqrt{34 \pm 2\sqrt{17}}`):** **0** hits on ``y = 0`` — Level 3 awakens the quadratic :math:`\sqrt{17}` layer (and ``√17`` circles), setting up the next nesting depth for Level 4.
