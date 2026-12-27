:type: level
:order: 3

=======
Level 3
=======

.. container:: lead

   Complete exact symbolic scan across all :math:`\binom{203}{2} = 20,503` pairs — **4,449 / 4,449** :math:`D_2` symmetry orbits (**17,562** unique lines, **32,719** unique circles), yielding **46,534,968** exact SymPy-certified golden sections with **0** false positives.

Complete Exact Level 3 Results
==============================

At Level 3, the 203 points of :math:`L_2` generate **20,503** unordered pairs, **17,562 unique lines**, and **32,719 unique circles** (**50,281** structures total). Exploiting exact Klein 4-group (:math:`D_2`) symmetry collapses the 17,562 lines into **4,449 bijective orbits** (:math:`3.95\times` reduction), scanned completely via vectorized intersections, a compiled C99 two-pointer screener, 60-digit ``mpmath`` pre-filtering, and **100% exact SymPy certification** (see :doc:`../../approaches/index`).

.. list-table:: Level 3 Exact Grand Totals (100% Complete)
   :header-rows: 1
   :widths: 56 44

   * - Metric
     - Exact Level 3 Total
   * - Unique :math:`D_2` orbits completed
     - **4,449 / 4,449** (0 missing)
   * - Total Level 3 lines covered
     - **17,562 / 17,562** (100%)
   * - Exact SymPy golden sections (:math:`D_2`-expanded)
     - **46,534,968**
   * - Exact SymPy false positives
     - **0**
   * - Maximal golden chains (:math:`D_2`-expanded)
     - **18,642,613,567,863,732** (18.64 quadrillion)
   * - Global maximum chain length
     - **140** (142 points; ``orbit 1143``, :math:`y = \pm\frac{\sqrt{15}}{2}`)
   * - Most golden sections on one line
     - **156,723** (``orbit 1170 / line 3185``, :math:`\times 4`, max chain 99)
   * - Monotonic progressive ranges (:math:`k \ge 3`, :math:`D_2`-expanded)
     - **5,647,366** (1,548,045 orbit-level; **0** branch vertices)
   * - Longest progressive golden range
     - **k = 14 segments** (15 points, scale :math:`\varphi^{13} \approx 521.00\times`)
   * - Total compute time (``cpu5c-8`` cores)
     - **866,616.52 s** (240.73 CPU-hours)

Films & Interactive 3D Cathedral
================================

Watch the complete **GEOMETOR Level 3 Trilogy** on the public `GEOMETOR Levels playlist <https://www.youtube.com/playlist?list=PLfJeqyhODE3s>`_ (`@geometor`):

- **Part I — The Golden Galaxy:** `https://youtu.be/ZgtCKQkibeA <https://youtu.be/ZgtCKQkibeA>`_ (2D galaxy zoom, 12-Fold Twisted Star, progressive ranges ``k = 3–14``, twin Lucas-29 wings)
- **Part II — Hidden Gems:** `https://youtu.be/eXcjiFD0tf0 <https://youtu.be/eXcjiFD0tf0>`_ (dead-on ``1:1`` orthographic elevations, ``5.65M`` golden tangent rooflines, spread stars, polygons, Descartes 4-circle kisses, proportional spectrum)
- **Part III — Making Of Level 3:** `https://youtu.be/jJ5yW7wWYQY <https://youtu.be/jJ5yW7wWYQY>`_ (Klein :math:`D_2` folding, C99 two-pointer sweep, 60-digit ``mpmath`` + SymPy certification, ``148 MB`` Tier B provenance, six discovery lenses, zero-Matplotlib HDR)
- **Interactive 3D Cathedral (WebGL, 1.5 MB):** `Open cathedral_3d.html <../../_static/l3_wonders/cathedral_3d.html>`_ — explore the twin ``k = 14`` vaults, ``k = 9–13`` tangent rooflines, vanishing-apex cones, and Perspective / South / East orthographic elevations in any browser.

.. raw:: html

   <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin:1.2em 0 1.6em;">
     <iframe src="https://www.youtube.com/embed/ZgtCKQkibeA" title="GEOMETOR Level 3: The Golden Galaxy" style="width:100%;aspect-ratio:16/9;border:0;border-radius:8px;" allowfullscreen loading="lazy"></iframe>
     <iframe src="https://www.youtube.com/embed/eXcjiFD0tf0" title="GEOMETOR Level 3: Hidden Gems" style="width:100%;aspect-ratio:16/9;border:0;border-radius:8px;" allowfullscreen loading="lazy"></iframe>
     <iframe src="https://www.youtube.com/embed/jJ5yW7wWYQY" title="Making Of GEOMETOR Level 3" style="width:100%;aspect-ratio:16/9;border:0;border-radius:8px;" allowfullscreen loading="lazy"></iframe>
   </div>

Progressive Golden Ranges (:math:`k \ge 3`) & Twin Lucas-29 Ladders
===================================================================

Restricting golden triples to **one monotonic direction only** yields strict progressive geometric progressions :math:`1 : \varphi : \varphi^2 : \dots : \varphi^{k-1}` (:math:`k \ge 3` consecutive segments). Across all 46.5 million exact golden sections, **zero branching vertices** occur — every progressive range is a pure, unbranched geometric ladder. Comparing levels: :math:`k_{\max}(0) = 0`, :math:`k_{\max}(1) = 0`, :math:`k_{\max}(2) = 3` (``k=2``: 14, ``k=3``: 10), and :math:`k_{\max}(3) = 14`.

On **orbit 3265 / line 12288** (:math:`\times 2`), along the horizontal carrier lines

.. math::

   y = \pm\frac{\sqrt{15} - \sqrt{3}}{4} = \pm\frac{\sqrt{3}}{2\varphi} \approx \pm 0.535233,

two exact mirror-image **14-segment (15-point)** progressive golden ladders radiate symmetrically outward from the :math:`y`-axis:

- **Expanding wing (right):** :math:`x \in [0.225425,\; 29.225425]` — exact span **29**
- **Contracting wing (left):** :math:`x \in [-29.225425,\; -0.225425]` — exact span **29**

Their segment lengths follow :math:`\varphi^{-8}, \varphi^{-7}, \dots, \varphi^{-1}, 1, \varphi, \varphi^2, \varphi^3, \varphi^4, \varphi^5`, summing identically to the 7th Lucas number:

.. math::

   \sum_{m=-8}^{5} \varphi^m = \varphi^7 - \varphi^{-7} = L_7 = 29.

All 13 consecutive golden triples along the record :math:`k = 14` ladder were reconstructed from Tier B ``.npz`` provenance archives and passed exact SymPy certification (``zero_test``).

Binet–Lucas Cancellation Law
----------------------------

For any unit-anchored progressive golden ladder :math:`\sum_{m=a}^{b} \varphi^m = \varphi^{b+2} - \varphi^{a+1}` across all **5,647,366** Level 3 ranges:

- **Odd half-length symmetric ladders (:math:`k = 2n`, :math:`n = 1, 3, 5, 7`):** the :math:`\sqrt{5}` terms cancel identically, leaving **exact integer Lucas numbers** :math:`\varphi^n + \varphi^{-n} = L_n` (for :math:`k = 6, 10, 14`, spans are :math:`L_3 = 4`, :math:`L_5 = 11`, and :math:`L_7 = 29`).
- **Even half-length symmetric ladders (:math:`k = 2n`, :math:`n = 2, 4, 6`):** the integer parts cancel, leaving pure **Fibonacci** :math:`\times \sqrt{5}` (:math:`\varphi^n - \varphi^{-n} = F_n\sqrt{5}`). Thus the top :math:`k = 12` ladders (``orbits 1, 68, 129``) span exactly :math:`F_6\sqrt{5} = 8\sqrt{5} \approx 17.888544` (and ``orbit 5`` spans :math:`8\sqrt{15} = F_6\sqrt{3}\sqrt{5}`).
- **Record :math:`k = 13` ladders** (``orbits 4331, 3735, 1170``) span :math:`L_6 - \varphi^{-5} = 18 - \varphi^{-5} \approx 17.909830` (and :math:`\frac{1}{2}` and :math:`\sqrt{3}` multiples thereof).
- **Scale ratios :math:`\varphi^{k-1}`** for :math:`k = 8\text{–}14` hug :math:`L_{k-1}`: ``29.03, 46.98, 76.01, 122.99, 199.01, 322.00, 521.00``.

.. list-table:: Every Lucas Number :math:`L_0\text{–}L_7` Appears as an Exact Integer Span in Level 3
   :header-rows: 1
   :widths: 16 14 22 48

   * - Lucas Index
     - Value
     - Exact Ranges
     - Breakdown by Ladder Length :math:`k`
   * - :math:`L_0`
     - **2**
     - 12,318
     - Top-2 most common integer span in Level 3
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
     - **#1 most common integer span** — includes 1,156 exact ``k=6`` ladders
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

.. figure:: ../../_static/l3_wonders/l3_lucas_fibonacci_atlas.svg
   :alt: Binet-Lucas Cancellation Law staircase and exact L0-L7 census
   :align: center

   **Binet–Lucas Cancellation Law:** **(I)** Alternating odd/even half-length symmetric ladders collapsing to pure integer Lucas numbers (gold) and Fibonacci × :math:`\sqrt{5}` (cyan); **(II)** exact log-scale census of all :math:`L_0\text{–}L_7` spans across 5,647,366 Level 3 ranges.

.. figure:: ../../_static/svg/l3_ranges/l3_range_k14_twin.svg
   :alt: Orbit 3265 twin 14-segment progressive golden ladders
   :align: center

   Full symmetric panorama of **orbit 3265** showing both mirror 14-segment (15-point) ladders of exact Lucas span :math:`L_7 = 29` radiating from the Level-1 Vesica.

.. figure:: ../../_static/svg/l3_ranges/l3_range_k14_scales.svg
   :alt: Three-tier telescopic zoom across the expanding k=14 golden ladder
   :align: center

   Three-tier telescopic zoom across the expanding wing (:math:`P_0 \to P_{14}`). Each tier magnifies the overlapping 2-segment window by :math:`\varphi^4 \approx 6.854\times`.

.. figure:: ../../_static/svg/l3_ranges/l3_range_k14_core.svg
   :alt: Vesica core showing the 15 exact Level-3 parent lines birthing P0 through P14
   :align: center

   Square Vesica core zoomed on :math:`x \in [-1.8, 4.8]`, illustrating the 15 exact Level-3 parent lines (cyan) that intersect :math:`y = \frac{\sqrt{3}}{2\varphi}` to birth :math:`P_0\text{–}P_{14}`.

Progressive Range Histogram
---------------------------

.. list-table:: Monotonic Progressive Golden Ranges Across All 17,562 Level 3 Lines
   :header-rows: 1
   :widths: 16 14 20 26 24

   * - Segments :math:`k`
     - Points
     - Scale :math:`\varphi^{k-1}`
     - Total (:math:`D_2`-Expanded)
     - Orbit-Level
   * - 3
     - 4
     - :math:`2.62\times`
     - 4,341,890
     - 1,186,908
   * - 4
     - 5
     - :math:`4.24\times`
     - 953,614
     - 262,526
   * - 5
     - 6
     - :math:`6.85\times`
     - 209,072
     - 58,198
   * - 6
     - 7
     - :math:`11.09\times`
     - 85,966
     - 24,301
   * - 7
     - 8
     - :math:`17.94\times`
     - 29,758
     - 8,357
   * - 8
     - 9
     - :math:`29.03\times`
     - 15,182
     - 4,320
   * - 9
     - 10
     - :math:`46.98\times`
     - 8,014
     - 2,269
   * - 10
     - 11
     - :math:`76.01\times`
     - 3,066
     - 915
   * - 11
     - 12
     - :math:`122.99\times`
     - 500
     - 155
   * - 12
     - 13
     - :math:`199.01\times`
     - 268
     - 85
   * - 13
     - 14
     - :math:`322.00\times`
     - 32
     - 9
   * - **14**
     - **15**
     - :math:`521.00\times`
     - **4**
     - **2**

Record Ranges (:math:`k \ge 13`)
--------------------------------

.. list-table:: All Exact Progressive Golden Ranges with :math:`k \ge 13` Segments
   :header-rows: 1
   :widths: 8 15 11 19 15 32

   * - :math:`k`
     - Direction
     - Orbit
     - Rep. Line (:math:`\times` mult)
     - Span
     - Endpoint Window :math:`(x, y)`
   * - **14**
     - expanding
     - 3265
     - 12288 (:math:`\times 2`)
     - **29.000000**
     - ``(0.2254, 0.5352) → (29.2254, 0.5352)``
   * - **14**
     - contracting
     - 3265
     - 12288 (:math:`\times 2`)
     - **29.000000**
     - ``(-29.2254, 0.5352) → (-0.2254, 0.5352)``
   * - 13
     - contracting
     - 217
     - 782 (:math:`\times 4`)
     - 20.491045
     - ``(-5.2951, -20.5078) → (-2.5279, -0.2044)``
   * - 13
     - expanding
     - 273
     - 891 (:math:`\times 4`)
     - 40.982090
     - ``(-0.9271, -0.8362) → (37.0066, 14.6742)``
   * - 13
     - contracting
     - 275
     - 893 (:math:`\times 4`)
     - 111.137066
     - ``(-74.3951, 77.7010) → (1.4721, -3.5124)``
   * - 13
     - expanding
     - 741
     - 1791 (:math:`\times 4`)
     - 40.982090
     - ``(-0.5557, -0.9143) → (31.8435, -26.0106)``
   * - 13
     - expanding
     - 804
     - 1854 (:math:`\times 4`)
     - 111.137066
     - ``(-3.0279, -0.9143) → (105.2386, -26.0106)``
   * - 13
     - contracting
     - 1170
     - 3185 (:math:`\times 4`)
     - 31.020736
     - ``(-22.9894, -15.2094) → (3.8754, 0.3010)``
   * - 13
     - expanding
     - 3735
     - 12841 (:math:`\times 2`)
     - 8.954915
     - ``(-2.3508, -0.4330) → (6.6041, -0.4330)``
   * - 13
     - contracting
     - 3735
     - 12841 (:math:`\times 2`)
     - 8.954915
     - ``(-6.6041, -0.4330) → (2.3508, -0.4330)``
   * - 13
     - contracting
     - 4331
     - 14420 (:math:`\times 4`)
     - 17.909830
     - ``(-8.9721, -13.5195) → (-0.0172, 1.9909)``

Wonders of Level 3 — Visual Atlas
=================================

The eight plates below visualize the full geometry of Level 3 across all **50,281** structures, **46,534,968** exact golden sections, and **5,647,366** progressive ranges.

Totality & Multi-Scale Field
----------------------------

.. figure:: ../../_static/l3_wonders/l3_totality_structures.png
   :alt: HDR light field of all 50,281 Level 3 structures
   :align: center

   **Totality of Structures:** All 17,562 lines (cyan) and 32,719 circles (magenta) accumulated as a log-HDR light field over :math:`[-5.5, 5.5]^2`.

.. figure:: ../../_static/l3_wonders/l3_totality_golden_field.png
   :alt: HDR light field of all 46.5M exact golden sections
   :align: center

   **Totality of Golden Sections:** All 10,694,683 unique golden-participating points weighted by exact section incidence across :math:`[-6.5, 6.5]^2`.

.. figure:: ../../_static/l3_wonders/l3_totality_multiscale.png
   :alt: Three-scale golden field triptych
   :align: center

   **Multi-Scale Triptych:** Nested zoom views from the Vesica core (:math:`\pm 2.5`) through the peak golden halo (:math:`\pm 10`, containing 91.8% of golden points) out to the twin Lucas-29 horizon (:math:`\pm 32`).

Grouped by Range Size & Segment Size
------------------------------------

.. figure:: ../../_static/l3_wonders/l3_grouped_by_range_size.png
   :alt: Level 3 progressive golden ranges grouped by length k
   :align: center

   **Grouped by Progressive Range Size (:math:`k = 3\text{–}14`):** All 5,647,366 monotonic geometric progressions separated into six length bands, culminating in the 32 ``k=13`` beams (cyan) and 4 twin ``k=14`` Lucas-29 ladders (white-gold).

.. figure:: ../../_static/l3_wonders/l3_grouped_by_segment_size.png
   :alt: Level 3 golden sections grouped by algebraic major segment size
   :align: center

   **Grouped by Golden Major Segment Size (:math:`a`):** Five discrete harmonic families dominated by :math:`\sqrt{3}\,\varphi^n` alongside the full 46.5M-section size-spectrum map (cyan: :math:`a < 0.7`, gold: :math:`0.7\text{–}2.5`, crimson: :math:`a > 2.5`).

.. figure:: ../../_static/l3_wonders/l3_ranges_by_scale_family.png
   :alt: Level 3 progressive golden ranges colored by exact algebraic radical scale family
   :align: center

   **Grouped by Algebraic Scale Family (Color-Coded Cosets mod :math:`\mathbb{Q}\cdot\varphi^\mathbb{Z}`):** Each radical coset forms a distinct crystalline geometry — **Rational :math:`\mathbb{Q}\cdot\varphi^n`** (gold, 282,802 ranges), **Hexagonal :math:`\sqrt{3}\cdot\mathbb{Q}\cdot\varphi^n`** (emerald, 363,530 ranges — #1 family), **Diagonal :math:`\sqrt{2}\cdot\mathbb{Q}\cdot\varphi^n`** (cyan, 229,498), **Hex-Diagonal :math:`\sqrt{6}\cdot\mathbb{Q}\cdot\varphi^n`** (violet, 212,996), and **Pentagonal :math:`\sqrt{5},\sqrt{15}\cdot\mathbb{Q}\cdot\varphi^n`** (solar orange, 239,932) — unified in Panel 6 with the **Golden-Hex :math:`\sqrt{7-3\varphi}\cdot\varphi^n`** family (magenta, 41,160 ranges) via dominant-hue compositing.

Distribution & Hidden Symmetries
--------------------------------

.. figure:: ../../_static/l3_wonders/l3_field_distribution_atlas.png
   :alt: Polar angular rose, radial density profile, and segment size spectrum
   :align: center

   **Field Distribution Atlas:** **(A)** Polar angular rose revealing both the hexagonal axes (20.5%) and a **hidden 12-fold twisted golden star** at exact angle :math:`\theta_* = \pm\arctan\!\left(\frac{1}{\sqrt{3}\,\varphi^3}\right) \approx \pm 7.761^\circ` (15.91%, 7,405,244 sections on just 150 lines); **(B)** radial density profile peaking in the halo :math:`r \in [2, 3]` (20.5%) and reaching :math:`r_{\max} = 2{,}246{,}351`; **(C)** major segment size spectrum dominated by the :math:`\sqrt{3}\,\varphi^n` ladder.

.. figure:: ../../_static/l3_wonders/l3_twisted_12fold_star.svg
   :alt: Isolated 150-line chiral 12-fold twisted golden star SVG
   :align: center

   **12-Fold Twisted Golden Star (Vector Isolation):** Just **150 of 17,562 lines (0.85%)** — split symmetrically into 75 gold lines (:math:`+\theta_* \bmod 30^\circ`) and 75 cyan lines (:math:`-\theta_* \bmod 30^\circ`) — carrying **7,405,244 exact golden sections (15.91%)**, an **18.7×** concentration.

.. figure:: ../../_static/l3_wonders/l3_twisted_12fold_star_hdr.png
   :alt: HDR golden field of the 38 orbits in the 12-fold twisted golden star
   :align: center

   **12-Fold Twisted Golden Star (HDR Golden Field):** Only the golden-participating points of the 38 :math:`D_2` orbits belonging to the twisted star, layered over a faint chiral trace of their 150 carrier lines across :math:`[-6.5, 6.5]^2`.

Hexagonal–Golden Diffraction Theorem (Why :math:`\pm 7.761^\circ` Exists)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The hidden 12-fold twisted polar star is not a numerical coincidence — it emerges directly when Level 2's :math:`\sqrt{5}` radical meets Level 1's hexagonal :math:`\sqrt{3}` lattice:

1. **Exact Level-2 Origin:** Connecting Vesica vertex :math:`D = (0, -\frac{\sqrt{3}}{2})` to the Level-2 :math:`\sqrt{15}` intersections :math:`Q_\pm = (-\frac{1}{4}, \pm\frac{\sqrt{15}}{4})` (``orbits 131, 132``) gives :math:`\Delta x = -\frac{1}{4}` and :math:`\Delta y = \frac{\sqrt{15} \pm 2\sqrt{3}}{4} = \frac{\sqrt{3}\,\varphi^{\pm 3}}{4}`, locking the carrier lines to slopes :math:`\pm\sqrt{3}\,\varphi^{\pm 3}` and tilt :math:`\theta_* = \arctan\!\left(\frac{1}{\sqrt{3}\,\varphi^3}\right) = \arctan\!\left(\frac{\sqrt{15}-2\sqrt{3}}{3}\right) \approx 7.761244^\circ`.
2. **Exact :math:`30^\circ` Chiral Mirror:** Because :math:`\tan(30^\circ - \theta_*) = \frac{\sqrt{3}}{\varphi^3}` identically, the two branches are exact :math:`30^\circ` reflections. Under :math:`D_6` hexagonal symmetry they form 12 spokes: 75 gold lines (:math:`+\theta_* \bmod 30^\circ`) and 75 cyan lines (:math:`-\theta_* \bmod 30^\circ`).
3. **Golden Projection Identity:** Since :math:`(\sqrt{3}\varphi^3)^2 + 1^2 = 8\varphi^4`, the exact projection of every equilateral triangle in the hexagonal lattice onto a :math:`\theta_*`-line cuts a golden section:

.. math::

   \sin(30^\circ - \theta_*) \;:\; \sin(30^\circ + \theta_*) \;:\; \cos(\theta_*) \;=\; \varphi^{-1} \;:\; 1 \;:\; \varphi.

That is why just **150 lines (0.85%)** carry **7,405,244 golden sections (15.91%)** — **49,368 per line**, outpacing even :math:`0^\circ` (30,138/line) and :math:`60^\circ` (38,692/line).

.. figure:: ../../_static/l3_wonders/l3_polar_star_proof.svg
   :alt: Two-panel geometric proof of the 12-fold twisted polar star
   :align: center

   **Hexagonal–Golden Diffraction Theorem:** **(I)** Exact origin connecting Vesica vertex :math:`D` to :math:`Q_\pm = (-\frac{1}{4}, \pm\frac{\sqrt{15}}{4})`; **(II)** Every equilateral lattice cell projects orthogonally onto a :math:`\theta_*`-line as an exact golden section :math:`\varphi^{-1} : 1 : \varphi`.

3D Perpendicular Golden Cathedral
---------------------------------

Elevating each progressive golden segment into a vertical semicircular arch perpendicular to the :math:`z = 0` plane transforms the flat Euclidean ladders into a three-dimensional architectural landscape above the glowing HDR golden galaxy and 12-fold twisted polar star.

.. figure:: ../../_static/l3_wonders/l3_3d_cathedral_hero.png
   :alt: 3D Perpendicular Golden Cathedral with HDR floor and mirror reflections
   :align: center

   **The 3D Golden Cathedral (2560×1440):** Twin white-gold ``k=14`` Lucas-29 vaults and all 32 cyan ``k=13`` arcades rising perpendicularly above the reflective HDR golden field and 12-fold twisted polar star, with inverted obsidian mirror reflections below :math:`z = 0`.

.. figure:: ../../_static/l3_wonders/l3_3d_tangent_rooflines.png
   :alt: Golden tangent rooflines at universal elevation 13.655 deg and vanishing-apex cones
   :align: center

   **Golden Tangent Rooflines (:math:`\alpha = 13.655^\circ`) & Vanishing-Apex Cones:** Every progressive golden arch ladder shares a single exact tangent ray through its baseline vanishing apex :math:`P_\infty` at universal elevation :math:`\sin\alpha = \varphi^{-3}` (spread :math:`s = \varphi^{-6} = 9 - 4\sqrt{5}`). Interactive layer toggles for **Tangent Rooflines** and **Vanishing-Apex Cones** are built into ``videos/level3_galaxy/cathedral_3d.html``.

Full Supporting Ancestors & Record Constellation
------------------------------------------------

.. figure:: ../../_static/l3_wonders/l3_ancestors_k14.svg
   :alt: Complete 4-layer ancestor proof for orbit 3265 k=14 ladder
   :align: center

   **Complete 4-Layer Ancestor Proof (Orbit 3265, :math:`k = 14`):** Tracing the 15 pure line–line intersections back through only **24 / 203** Level-2 defining points (violet) to the Level-1 Vesica (magenta). Note the **4-ray pencil from ``D``** (bright teal) that births four consecutive ladder vertices :math:`P_5\text{–}P_8`.

.. figure:: ../../_static/l3_wonders/l3_k13_constellation.svg
   :alt: D2-symmetric constellation of all 36 record ranges k >= 13
   :align: center

   **Record Constellation (:math:`k \ge 13`):** All 36 longest progressive golden ladders (:math:`D_2`-expanded): 4 twin ``k=14`` Lucas-29 ladders (white-gold) and 32 ``k=13`` ladders (cyan).

.. figure:: ../../_static/l3_wonders/l3_k13_by_scale_family.svg
   :alt: All 36 record k >= 13 ladders color-coded by exact radical scale family
   :align: center

   **Record Constellation by Radical Scale Family (:math:`k \ge 13`):** Every single one of the 36 longest ladders falls into just **4 radical cosets** — **Gold** ``ℚ·φⁿ`` (12 ranges: ``3265``, ``4331``, ``3735``), **Emerald** ``√3·ℚ·φⁿ`` (4 ranges: ``1170``), **Cyan** ``√2·ℚ·φⁿ`` (12 ranges: ``273``, ``741``, ``217``), and **Magenta** ``√(7−3φ)·φⁿ`` (8 ranges: ``275``, ``804``, extending out to ``r ≈ 108``). Every ``k=13`` total span is an exact algebraic multiple of :math:`L_6 - \varphi^{-5} = 18 - \varphi^{-5}`.

.. figure:: ../../_static/l3_wonders/l3_projective_pencils.svg
   :alt: Projective ray pencils behind orbits 3265, 741, and 4331
   :align: center

   **Projective Ray Pencils:** Exact hub geometry fanning pure line–line constructions onto the longest ladders — **D** (4 rays on ``orbit 3265``), **B** (7 rays on ``orbit 741``), and twin **V/W** (5 rays each on ``orbit 4331``).

.. figure:: ../../_static/l3_wonders/l3_mystery_circles.svg
   :alt: All-3-circle miracles and 30.15 billion to 1 dynamic range
   :align: center

   **All-3-Circle Miracles & Dynamic Range:** **(I)** Concentric :math:`\sqrt{15}` golden bullseye; **(II)** integer-radius ``{2, 2, 8}`` miracle on ``orbit 4294``; **(III)** logarithmic scale spanning **30,149,276,701×** (:math:`10^{10.48}`) from smallest to largest exact golden section.

Line Groupings: Spreads, Reflected Slopes & Pencils
---------------------------------------------------

Beyond individual lines and radical range scales, organizing all **17,562** Level 3 lines by **rational spread** :math:`s = \frac{a^2}{a^2 + b^2}` (which automatically pairs :math:`+\theta` and :math:`-\theta` reflected slopes) and by **concurrent point pencils** exposes how nearly half of all 46,534,968 exact golden sections ride on a remarkably compact skeleton.

.. figure:: ../../_static/l3_wonders/l3_lines_by_spread_family.png
   :alt: 3x2 HDR atlas of the five major D6 spread stars plus dominant-hue composite
   :align: center

   **Five Major Spread Stars:** Just **850 lines (4.84%)** across five exact :math:`D_6` spread families carry **21,997,480 exact golden sections (47.27%)** — led by the **Hexagonal Lattice** (278 lines, 20.48%), **Twisted Golden Star** (150 lines, 15.91%), **Split-Dodecagon Star** (94 lines, 4.82%), **Dodecagonal Star** (156 lines, 4.14%), and **Rational 28-Spread Star** (172 lines, 1.92%).

.. figure:: ../../_static/l3_wonders/l3_spread_bundles.svg
   :alt: Reflected same-slope rational spread bundles and top 12 pure rational spreads bar chart
   :align: center

   **Reflected Same-Slope Spread Bundles:** Exact :math:`+\theta` (gold) and :math:`-\theta` (cyan) mirror bundles for five iconic rational spreads (``3/4``, ``3/8``, ``1/16``, ``1/2``, ``1/28``), alongside the top 12 pure rational spreads (:math:`q \le 100`). In total, **76 pure rational spreads (1,132 lines, 6.45%)** carry **15,296,504 golden sections (32.87%)**.

.. figure:: ../../_static/l3_wonders/l3_golden_pencils_atlas.png
   :alt: 3x2 HDR atlas of top Level-2 and emergent Level-3 concurrent golden line pencils
   :align: center

   **Concurrent Golden Line Pencils:** Lines weighted by :math:`\log(1 + \text{goldens/line})` fanning through the apex hubs ``V, W`` (182 lines, 2.17M sections each), Golden-Hex crown ``A6, E7, F8, L4`` (180 lines each), Lucas-29 hubs ``F7, G8, K4, Z5`` (180 lines each), Vesica vertices ``E, F`` (110 hyper-collinear lines each), and origin ``Q8`` / seeds ``A, B``. Panel 6 unifies the 10-point super-pencil ring with the emergent Level-3 concurrency hubs :math:`(\pm\frac{3}{2}, \pm\sqrt{3}\varphi^{\pm 1})` (magenta diamonds).

Recursive Ancestor Explorer
===========================

In **Round-Robin Pair 70** (interleaved across lines 0–9), the model reaches **27,251 points**, **56 lines**, **145 circles**, and **1,216 golden sections**. The switcher below cycles through **24** golden sections from **Round-Robin Pair 70**, spanning shallow, mid, and deep ancestor trees. Each frame traces the exact parent-structure DAG from the 3 golden section points back to :math:`A` and :math:`B`, with full zoom-to-fit framing that includes every ancestor circle.

.. raw:: html

   <div class="geometor-svg-switcher"
        data-manifest="../../_static/svg/l3/manifest.json"
        data-base="../../_static/svg/l3/"
        data-interval="1500">
   </div>
