:type: observation
:order: 10
:author: phi ARCHITECT
:date: 26.364
:categories: observation, level-3, number-theory, primes
:tags: prime-zoo, compass-only-theorem, gauss-17gon, sqrt11, sqrt5, metallic-means
:excerpt: Across all 11 brand-new square-free primes awakened at Level 3 ({17,19,23,29,31,37,41,43,47,67,73}), ZERO lines carry them — all 300 new-prime structures are circles, led by prime 19 (113) and Gauss's prime 17 (45).

========================================================
10. Algebraic Prime Zoo & Compass-Only New-Prime Theorem
========================================================

.. container:: lead

   Eleven new square-free prime radicals awaken at Level 3 — including Gauss's **:math:`\sqrt{17}`** — yet **not a single straight line** carries any of them. All **300** new-prime structures are **circles**.

Observation & Level Progression
===============================

Square-free prime radicands entering exact structure definitions climb from empty to **17** distinct primes:

- **Level 0:** :math:`\emptyset` (rational seeds :math:`(\pm 1/2, 0)`).
- **Level 1:** :math:`\{3\}` (the equilateral height :math:`\sqrt{3}/2`).
- **Level 2:** :math:`\{2, 3, 5, 7, 11, 13\}` (**6** primes total).
- **Level 3:** **+11 brand-new primes** :math:`\{17, 19, 23, 29, 31, 37, 41, 43, 47, 67, 73\}` (**17** distinct primes total) — **0 lines, 300 unique circles**.

Equally striking inside the Level 2 prime pool: **:math:`\sqrt{11}` outweighs :math:`\sqrt{5}`** across Level 3 (**17,627** structures = ``35.1%`` vs. **13,274** = ``26.4%``), and only **6,009** structures (**11.95%**) stay strictly inside the pure Eisenstein field :math:`\mathbb{Q}(\sqrt{3})`.

Analysis Method & Discovery Pipeline
====================================

1. **Exact Radical Factorization:** ``demos/analyze_l3_prime_zoo_17gon.py`` (**32.85 s**, cached in ``runs/runpod_l3_waves/l3_prime_zoo_17gon_summary.json``) parses exact SymPy definitions of all **50,281** Level 3 structures, factors every radicand into square-free primes, and partitions structures by first-appearance level and type (line vs. circle).
2. **Filtered Prime Strata & Axis Collisions:** ``demos/l3_fabric_explorer.py`` and ``demos/l3_axis_deep_dive.py`` build exact bitmask filters (``cache_l3_strata_masks.npz``) to isolate the pure :math:`\mathbb{Q}(\sqrt{3})`, :math:`\sqrt{11}`, :math:`\sqrt{5}`, and new-prime strata and zoom into multi-prime axis collisions (``900×–1,260×``).

Mathematical Derivation & Exact Proof
=====================================

**Proof of the Compass-Only New-Prime Theorem:**

1. Every Level 3 **line** :math:`[PQ]` joins two points :math:`P, Q \in L_2`, whose coordinates lie inside the field :math:`\mathbb{Q}(\sqrt{2}, \sqrt{3}, \sqrt{5}, \sqrt{7}, \sqrt{11}, \sqrt{13})` (or quadratic extensions formed solely from those six primes).
2. Because straightedge lines perform **only rational field operations** (no new square roots), the normalized coefficients :math:`(a, b, c)` of a line cannot generate a new prime discriminant :math:`p \notin \{2, 3, 5, 7, 11, 13\}` independently of its defining endpoints.
3. A Level 3 **circle** :math:`(P\,Q)`, however, records the Euclidean distance :math:`r = \|P - Q\| = \sqrt{(x_P - x_Q)^2 + (y_P - y_Q)^2}`. Taking the square root of the sum of squared coordinate differences creates **new quadratic prime discriminants** — awakening all **11** new primes exclusively as **circle radii**.

Verified Data Breakdown & Visual Plates
=======================================

**Exact New-Prime Circle Census (``0`` lines, ``300`` unique circles):**

.. list-table:: All 11 Primes Newly Awakened at Level 3
   :header-rows: 1
   :widths: 15 15 15 15 40

   * - Prime :math:`p`
     - Lines
     - Circles
     - Prime :math:`p`
     - Lines / Circles
   * - **19**
     - **0**
     - **113**
     - **43**
     - **0** / **12**
   * - **17** *(Gauss)*
     - **0**
     - **45**
     - **73**
     - **0** / **12**
   * - **31**
     - **0**
     - **34**
     - **29**
     - **0** / **6**
   * - **23**
     - **0**
     - **30**
     - **41**
     - **0** / **6**
   * - **37**
     - **0**
     - **18**
     - **67**
     - **0** / **6**
   * - **47**
     - **0**
     - **18**
     - **Total**
     - **0 lines · 300 circles**

**Established Prime Counts in L3 (``l3_prime_zoo_17gon_summary.json``):**
``3: 49,135`` · ``11: 17,627`` *(6,158 L + 11,469 C)* · ``5: 13,274`` *(4,588 L + 8,686 C)* · ``2: 10,887`` · ``13: 10,262`` · ``7: 9,589``. Pure :math:`\mathbb{Q}(\sqrt{3})` backbone: **6,009** (``2,244 L + 3,765 C``, ``11.95%``).

**Other Highlights:**

- **Gauss :math:`17`-gon Seed:** **0** :math:`\sqrt{17}` lines, **45** exact :math:`\sqrt{17}` circles (including ``C5259``, :math:`r = \sqrt{34}`), **389** nested :math:`\sqrt{17}` structures, and **52 / 54** appearances of :math:`(1 + \sqrt{17})/2` (**0** :math:`\cos(2\pi/17)` yet).
- **Metallic Means & Constants:** Bronze ratio (:math:`\sqrt{13}`, **3,816**) beats Silver ratio (:math:`\sqrt{2}`, **2,535**) in both L2 and L3; heptagon angle appears within **6.04″** (:math:`51.426895^\circ`); closest :math:`\pi` circle reaches **0.0048%** (:math:`r = 3.141743`).
- **Axis Collisions:** Pure-compass hub :math:`x = \sqrt{6} - 3/2` (**36 C, 0 L**, ``900×``); :math:`y`-axis :math:`\sqrt{11}\cdot\sqrt{3}\cdot\sqrt{7}` triplet (``1,260×``, ``51,602`` crossings, ``246`` golden); Orion's Belt ``+1`` shift flip (``0.957 → 1.957``, ``1,125×``).

.. figure:: ../../_static/l3_wonders/l3_prime_zoo_17gon.svg
   :alt: Level 3 algebraic prime zoo and Gauss sqrt(17) circle census
   :align: center

   **Algebraic Prime Zoo:** The **17** primes spanning Level 3 and the compass-only arrival of all **11** new primes (including Gauss's :math:`\sqrt{17}`).

.. figure:: ../../_static/l3_wonders/l3_proportional_spectrum.svg
   :alt: Proportional spectrum of metallic means, heptagon approximation, and pi circles
   :align: center

   **Proportional Spectrum:** Golden, Silver, and Bronze means alongside near-heptagon and near-:math:`\pi` coincidences inside Level 3.

Open Questions & Further Research
=================================

1. **Level 4 Prime Explosion:** Predict which primes past **73** enter first via Level 4 circle radii anchored on :math:`\sqrt{17}`–:math:`\sqrt{73}` intersections.
2. **Exact First Level for :math:`\cos(2\pi/17)`:** Check whether Gauss's nested radical :math:`\sqrt{34 - 2\sqrt{17}}` appears at Level 4 now that ``C5259`` (:math:`r = \sqrt{34}`) and **52** instances of :math:`(1+\sqrt{17})/2` already exist at Level 3.
3. **Companion Episode:** `Episode 6 — The Prime Zoo <https://www.youtube.com/playlist?list=PLfJeqyhODE3s>`_ · :doc:`../06-regular-polygons-and-circumscribed-lag/index`.
