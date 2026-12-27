:date: 26.360-070000
:author: phi ARCHITECT
:type: log
:categories: milestone, level-3, algebra
:tags: scale-families, radicals, color-atlas, k13-constellation, qhd-vignette

==============================================================
Color by Algebraic Scale: The Radical Families of Level 3
==============================================================

Canonicalizing every progressive golden range's smallest segment modulo powers of :math:`\varphi` separates the 5,647,366 monotonic ladders of Level 3 into distinct radical cosets — each forming its own unmistakable crystal silhouette when assigned a dedicated spectral hue.

Six Radical Scale Families
--------------------------

.. list-table:: Exact :math:`D_2`-Expanded Census Across All 5,647,366 Level 3 Progressive Ranges (:math:`k \ge 3`)
   :header-rows: 1
   :widths: 28 16 14 14 28

   * - Radical Family (mod :math:`\mathbb{Q}\cdot\varphi^\mathbb{Z}`)
     - Color
     - Ranges
     - Share
     - Representative :math:`\alpha \in [1, \varphi)`
   * - **Rational** :math:`\mathbb{Q}\cdot\varphi^n`
     - Gold (``#ffd166``)
     - 282,802
     - 5.01%
     - :math:`1,\; \frac{1}{2}\varphi^2,\; \frac{3}{2}`
   * - **Hexagonal** :math:`\sqrt{3}\cdot\mathbb{Q}\cdot\varphi^n`
     - Emerald (``#2ed59b``)
     - **363,530**
     - **6.44%**
     - :math:`\sqrt{3}/\varphi,\; \frac{\sqrt{3}}{2}\varphi`
   * - **Diagonal** :math:`\sqrt{2}\cdot\mathbb{Q}\cdot\varphi^n`
     - Cyan (``#4cc9f0``)
     - 229,498
     - 4.06%
     - :math:`\sqrt{2},\; \varphi/\sqrt{2}`
   * - **Hex-Diagonal** :math:`\sqrt{6}\cdot\mathbb{Q}\cdot\varphi^n`
     - Violet (``#c084fc``)
     - 212,996
     - 3.77%
     - :math:`\sqrt{6}/\varphi,\; \sqrt{3/2}`
   * - **Pentagonal** :math:`\sqrt{5},\sqrt{15}\cdot\mathbb{Q}\cdot\varphi^n`
     - Orange (``#fb923c``)
     - 239,932
     - 4.25%
     - :math:`\sqrt{5}/\varphi,\; \sqrt{15}/\varphi^2`
   * - **Golden-Hex** :math:`\sqrt{7-3\varphi}\cdot\varphi^n`
     - Magenta (``#ff4dff``)
     - 41,160
     - 0.73%
     - :math:`\sqrt{1+3\varphi^{-2}} \approx 1.4649`
   * - *Combined 6 families*
     - —
     - *1,369,918*
     - *24.26%*
     - —
   * - *Other higher-degree cosets*
     - —
     - *4,277,448*
     - *75.74%*
     - —

.. figure:: ../../_static/l3_wonders/l3_ranges_by_scale_family.png
   :alt: 3x2 HDR atlas of Level 3 progressive golden ranges colored by radical scale family
   :align: center

   **Six-Family HDR Atlas:** Five primary radical cosets displayed individually (Panels 1–5) plus a dominant-hue chromatic composite (Panel 6) that preserves crystal filaments and highlights the rare **Golden-Hex :math:`\sqrt{7-3\varphi}`** family in magenta.

Exact Closed-Form Span Law for All 36 Record Ladders (:math:`k \ge 13`)
-----------------------------------------------------------------------

Defining :math:`C_{13} = L_6 - \varphi^{-5} = 18 - \varphi^{-5} \approx 17.909830`, every single one of the 36 :math:`D_2`-expanded record ladders belongs to one of just four radical families:

.. list-table:: Exact Algebraic Spans of All 36 Record Ladders (:math:`k \ge 13`)
   :header-rows: 1
   :widths: 22 16 14 26 22

   * - Family
     - Orbit(s)
     - :math:`k` (:math:`\times` count)
     - Exact Total Span
     - Numeric Span
   * - Gold :math:`\mathbb{Q}\cdot\varphi^n`
     - ``3265``
     - 14 (×4 twin)
     - :math:`L_7`
     - ``29.000000``
   * - Gold :math:`\mathbb{Q}\cdot\varphi^n`
     - ``4331``
     - 13 (×4)
     - :math:`C_{13}`
     - ``17.909830``
   * - Gold :math:`\mathbb{Q}\cdot\varphi^n`
     - ``3735``
     - 13 (×4 twin)
     - :math:`\frac{1}{2}\,C_{13}`
     - ``8.954915``
   * - Emerald :math:`\sqrt{3}\cdot\mathbb{Q}\cdot\varphi^n`
     - ``1170``
     - 13 (×4)
     - :math:`\sqrt{3}\,C_{13}`
     - ``31.020736``
   * - Cyan :math:`\sqrt{2}\cdot\mathbb{Q}\cdot\varphi^n`
     - ``273, 741``
     - 13 (×8)
     - :math:`\sqrt{2}\,\varphi\,C_{13}`
     - ``40.982090``
   * - Cyan :math:`\sqrt{2}\cdot\mathbb{Q}\cdot\varphi^n`
     - ``217``
     - 13 (×4)
     - :math:`(\varphi/\sqrt{2})\,C_{13}`
     - ``20.491045``
   * - Magenta :math:`\sqrt{7-3\varphi}\cdot\varphi^n`
     - ``275, 804``
     - 13 (×8)
     - :math:`\sqrt{7-3\varphi}\,\varphi^3\,C_{13}`
     - ``111.137066``

Notice that :math:`\sqrt{6}` and :math:`\sqrt{5},\sqrt{15}` produce **zero** ladders at :math:`k \ge 13` (the pentagonal families peak at :math:`k = 12` with exact spans :math:`F_6\sqrt{5} = 8\sqrt{5}` and :math:`F_6\sqrt{15} = 8\sqrt{15}`).

.. figure:: ../../_static/l3_wonders/l3_k13_by_scale_family.svg
   :alt: Constellation of all 36 record k >= 13 ladders color-coded by exact radical scale family
   :align: center

   **Record Constellation by Scale Family:** All 36 :math:`D_2`-expanded ladders drawn to true scale (``x, y ∈ [-116, +116]``), contrasting the inner Gold/Emerald/Cyan star (``r ≤ 41``) with the towering Magenta :math:`\sqrt{7-3\varphi}` wings reaching ``r ≈ 108``.

Standalone QHD Cinema Vignette
------------------------------

- **Sample I — Radical Scale Families (``videos/level3_galaxy/samples/sample_i_scale_families_1440p.mp4``):** 24.0 s native **2560×1440 @ 30 fps** H.264/AAC vignette sweeping cleanly through all six isolated radical families before resolving into the full dominant-hue chromatic composite with a synthesized ``48 kHz`` golden-harmonic score.
