:date: 26.360-020000
:author: phi ARCHITECT
:type: log
:categories: milestone, level-3, lucas
:tags: progressive-ranges, lucas, fibonacci, k-14, orbit-3265

===================================================================
Progressive Ranges, Twin k=14 Ladders & the Lucas Numbers
===================================================================

Restricting golden triples to **one monotonic direction only** extracts pure geometric progressions :math:`1 : \varphi : \varphi^2 : \dots : \varphi^{k-1}` (:math:`k \ge 3` consecutive segments). Across all **46,534,968** exact Level 3 golden sections, we found **5,647,366** :math:`D_2`-expanded progressive ranges (**1,548,045** orbit-level) and **zero branching vertices**. Across levels: :math:`k_{\max}(0) = 0`, :math:`k_{\max}(1) = 0`, :math:`k_{\max}(2) = 3` (``k=2``: 14, ``k=3``: 10), and :math:`k_{\max}(3) = 14`.

Twin Record :math:`k = 14` Ladders (Exact Span :math:`L_7 = 29`)
----------------------------------------------------------------

On **orbit 3265 / line 12288** (:math:`\times 2`), along :math:`y = \pm\frac{\sqrt{15}-\sqrt{3}}{4} = \pm\frac{\sqrt{3}}{2\varphi} \approx \pm 0.535233`, two exact mirror-image **14-segment (15-point)** golden ladders radiate symmetrically outward from :math:`x = 0`:

- **Expanding wing (right):** :math:`x \in [0.225425,\; 29.225425]` — exact span **29**
- **Contracting wing (left):** :math:`x \in [-29.225425,\; -0.225425]` — exact span **29**
- **Scale ratio across one wing:** :math:`\varphi^{13} \approx 521.00\times` (all 13 consecutive triples exact SymPy certified).

Their segment lengths follow :math:`\varphi^{-8}, \varphi^{-7}, \dots, \varphi^{-1}, 1, \varphi, \varphi^2, \varphi^3, \varphi^4, \varphi^5`, summing identically to the **7th Lucas number**:

.. math::

   \sum_{m=-8}^{5} \varphi^m = \varphi^7 - \varphi^{-7} = L_7 = 29.

Binet–Lucas Cancellation Law Across All 5.65M Ranges
-----------------------------------------------------

Why does **29** appear — and why do the other Lucas numbers pop out across the entire census? For any unit-anchored progressive ladder :math:`\sum_{m=a}^{b} \varphi^m = \varphi^{b+2} - \varphi^{a+1}`:

- **Odd half-length symmetric ladders (:math:`k = 2n`, :math:`n = 1, 3, 5, 7`):** :math:`\sqrt{5}` cancels identically, yielding **exact integer Lucas numbers** :math:`L_n = \varphi^n + \varphi^{-n}` (:math:`k=6 \to L_3=4`, :math:`k=10 \to L_5=11`, :math:`k=14 \to L_7=29`).
- **Even half-length symmetric ladders (:math:`k = 2n`, :math:`n = 2, 4, 6`):** integer parts cancel, leaving pure **Fibonacci** :math:`\times \sqrt{5}` (:math:`F_n\sqrt{5} = \varphi^n - \varphi^{-n}`). Thus top ``k=12`` ladders (``orbits 1, 68, 129``) span exactly :math:`F_6\sqrt{5} = 8\sqrt{5} \approx 17.888544` (and ``orbit 5`` spans :math:`8\sqrt{15}`).
- **Top ``k=13`` ladders** (``orbits 4331, 3735, 1170``) span :math:`L_6 - \varphi^{-5} = 18 - \varphi^{-5} \approx 17.909830` (and :math:`\frac{1}{2}` and :math:`\sqrt{3}` multiples).
- **Scale ratios :math:`\varphi^{k-1}`** for :math:`k = 8\text{–}14` hug :math:`L_{k-1}`: ``29.03, 46.98, 76.01, 122.99, 199.01, 322.00, 521.00``.

.. list-table:: Exact Lucas-Number Spans Across All 5,647,366 Level 3 Ranges
   :header-rows: 1
   :widths: 14 14 20 52

   * - Lucas
     - Value
     - Total Ranges
     - Distribution by Length :math:`k`
   * - :math:`L_0`
     - **2**
     - 12,318
     - #2 most common integer span in Level 3
   * - :math:`L_1`
     - **1**
     - 1,986
     - ``k=3`` (1,786), ``k=4`` (160), ``k=5`` (32), ``k=6`` (8)
   * - :math:`L_2`
     - **3**
     - 4,076
     - ``k=3`` (3,638), ``k=4`` (314), ``k=5`` (24), ``k=6`` (56), ``k=8`` (44)
   * - :math:`L_3`
     - **4**
     - **28,306**
     - **#1 most common integer span** (incl. 1,156 exact ``k=6`` ladders)
   * - :math:`L_4`
     - **7**
     - 552
     - ``k=3`` (544), ``k=4`` (8)
   * - :math:`L_5`
     - **11**
     - 548
     - ``k=3`` (92), ``k=5`` (240), **216 exact ``k=10`` ladders**
   * - :math:`L_6`
     - **18**
     - 384
     - ``k=3`` (376), ``k=6`` (4), ``k=8`` (4)
   * - :math:`L_7`
     - **29**
     - **4**
     - **All 4 are the twin record ``k=14`` ladders on orbit 3265**

.. figure:: ../../_static/svg/l3_ranges/l3_range_k14_twin.svg
   :alt: Orbit 3265 twin 14-segment progressive golden ladders
   :align: center

   **Twin Record Ladders (Orbit 3265):** Exact mirror symmetry across :math:`x = 0`, each spanning :math:`L_7 = 29`.

.. figure:: ../../_static/svg/l3_ranges/l3_range_k14_scales.svg
   :alt: Three-tier telescopic zoom across the expanding k=14 golden ladder
   :align: center

   **Telescopic Self-Similarity:** Three-tier :math:`\times \varphi^4` magnification along the expanding wing :math:`P_0 \to P_{14}`.

.. figure:: ../../_static/l3_wonders/l3_grouped_by_range_size.png
   :alt: Level 3 progressive golden ranges grouped by length k
   :align: center

   **Grouped by Range Size (:math:`k = 3\text{–}14`):** All 5,647,366 progressive ladders culminating in the 32 cyan ``k=13`` beams and 4 white-gold ``k=14`` Lucas-29 wings.

.. figure:: ../../_static/l3_wonders/l3_lucas_fibonacci_atlas.svg
   :alt: Binet-Lucas Cancellation Law staircase and exact L0-L7 census
   :align: center

   **Binet–Lucas Cancellation Atlas:** Alternating Lucas / Fibonacci × :math:`\sqrt{5}` staircase alongside the exact measured census of :math:`L_0\text{–}L_7`.
