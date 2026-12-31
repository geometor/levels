:type: observation
:order: 5
:author: phi ARCHITECT
:date: 26.364
:categories: observation, level-3, 3d-geometry, golden-ratio
:tags: tangent-rooflines, 13-655-degrees, aerial-nodes, 3d-cathedral, phi-stacking
:excerpt: Raising unfilled semicircular arches over every monotonic golden ladder aligns all 5,647,366 tangent rooflines to one universal slope sin α = φ⁻³ (13.6546°) — crossing in mid-air at 18,344 φ-stacked Aerial Crystal Nodes.

===========================================================
05. Universal :math:`13.655^\circ` Rooflines & Aerial Nodes
===========================================================

.. container:: lead

   Lift unfilled semicircular arches above any of Level 3's **5,647,366** monotonic golden ladders and a **single universal tangent line** kisses every arch simultaneously at exact angle **:math:`\alpha = \arcsin(\phi^{-3}) \approx 13.6546^\circ`** — intersecting in mid-air to build **18,344** exact Aerial Crystal Nodes.

Observation & Level Progression
===============================

- **Level 0 & Level 1:** **0** golden ladders, **0** rooflines, **0** aerial nodes.
- **Level 2:** Golden progressions cap at :math:`k_{\max} = 3` (**0** ladders :math:`k \ge 4`, **0** mid-air roofline towers).
- **Level 3:** Every single one of the **5,647,366** monotonic ladders rises into a 3D golden temple roof. Across the high-order subset (**798** rays with :math:`k \ge 11` crossed against **11,666** rays with :math:`k \ge 9`), **26,898** exact 3D line crossings coalesce into **18,344** distinct aerial crystal nodes reaching height :math:`z_{\max} = 4.560052`.

Analysis Method & Discovery Pipeline
====================================

1. **Vectorized Tangent-Ray Extraction:** ``demos/extract_all_tangent_rays.py`` maps every monotonic ladder in ``runs/runpod_l3_waves/sections/orbit_*.npz`` to its 3D apex point :math:`P_\infty = (x_\infty, y_\infty, 0)` and normalized 3D ray direction :math:`\mathbf{d} = (\cos\alpha\,\mathbf{u}, \sin\alpha)`, storing **all_tangent_rays.npz** and **3,932,707** unique apex bins in ``all_tangent_apexes_summary.json``.
2. **Exact 3D Skew-Line Distance Test:** ``demos/analyze_l3_3d_aerial_nodes.py`` computes the minimum 3D Euclidean distance between high-order roofline rays (:math:`k \ge 11` × :math:`k \ge 9`), clustering multi-ray mid-air intersections (degree :math:`\ge 2`) into ``runs/runpod_l3_waves/l3_3d_aerial_nodes_summary.json``.
3. **Interactive & Orthographic Projection:** Verified visually in ``docsrc/_static/l3_wonders/cathedral_3d.html``, ``l3_elevation_all_565m_orthographic.png``, and the unfilled-wireframe 2D→3D tilt sequence in Episode 3.

Mathematical Derivation & Exact Proof
=====================================

For a semicircular arch spanning segment :math:`[P_m, P_{m+1}]` of length :math:`g_m = g_0 \phi^m`:

- Its **center** sits at :math:`c_m = P_\infty + g_0 \phi^{m+1}\bigl(1 + \tfrac{1}{2\phi}\bigr)\mathbf{u}` (distance :math:`d_m = g_0 \phi^{m+1}\bigl(\tfrac{1}{2} + \phi\bigr) = g_0 \phi^{m+2} \cdot \text{const}` — wait, directly from :math:`P_m = P_\infty + g_0\phi^{m+1}\mathbf{u}` and :math:`P_{m+1} = P_\infty + g_0\phi^{m+2}\mathbf{u}`):
  - **Midpoint distance from :math:`P_\infty`:** :math:`d_m = \tfrac{1}{2}(g_0\phi^{m+1} + g_0\phi^{m+2}) = \tfrac{1}{2} g_0 \phi^{m+1}(1 + \phi) = \tfrac{1}{2} g_0 \phi^{m+3}`.
  - **Arch radius:** :math:`r_m = \tfrac{1}{2}(g_0\phi^{m+2} - g_0\phi^{m+1}) = \tfrac{1}{2} g_0 \phi^{m+1}(\phi - 1) = \tfrac{1}{2} g_0 \phi^{m}`.

The ratio of **radius to apex distance** is completely independent of both base scale :math:`g_0` and step index :math:`m`:

.. math::

   \sin\alpha = \frac{r_m}{d_m} = \frac{\frac{1}{2}g_0 \phi^m}{\frac{1}{2}g_0 \phi^{m+3}} = \phi^{-3} = \sqrt{5} - 2 \approx 0.23606798,

.. math::

   \alpha = \arcsin(\phi^{-3}) \approx \mathbf{13.6546^\circ}, \qquad \tan\alpha = \frac{1}{2\phi^{3/2}} \approx 0.242934.

Empirical verification across all **5,647,366** ladders yields a maximum numerical angle residual of :math:`3.50 \times 10^{-12}`. Every arch scale shares the exact same cone angle.

Verified Data Breakdown & Visual Plates
=======================================

- **Universal Roofline Slope:** :math:`\sin\alpha = \phi^{-3}` (**13.6546°**, max err :math:`3.50 \times 10^{-12}`)
- **Unique Floor Apex Bins:** **3,932,707** (super-pencil hubs :math:`V, W` alone collect **2,544** tangent rays each)
- **Aerial Node Census (``798`` :math:`k \ge 11` × ``11,666`` :math:`k \ge 9`):** **26,898** crossings :math:`\to` **18,344** unique 3D crystal nodes (:math:`z_{\max} = 4.560052`)
- **Iconic :math:`\phi`-Stacked Towers (exact vertical golden ratio!):**
  - **17-ray crystal nodes** at :math:`(\pm 0.5,\; \pm\sqrt{3},\; 0.343561)`
  - **13-ray crystal nodes** directly beneath at :math:`(\pm 0.5,\; \pm\sqrt{3},\; 0.212332)` — exact ratio **:math:`z_{17} / z_{13} = \phi`**
  - **16-ray crystal nodes** flanking at :math:`(0,\; \pm\sqrt{15}/2,\; 0.555893)` and :math:`(\pm\sqrt{5}/2,\; 0,\; 0.555893)` — exact ratio **:math:`z_{16} / z_{17} = \phi`**

.. figure:: ../../_static/l3_wonders/l3_3d_tangent_rooflines.png
   :alt: 3D tangent rooflines rising at exact 13.655 degrees over Level 3 golden ladders
   :align: center

   **Universal :math:`13.655^\circ` Tangent Rooflines:** Unfilled golden arches kissed simultaneously by straight white rooflines radiating from floor apexes :math:`P_\infty`.

.. figure:: ../../_static/l3_wonders/l3_3d_aerial_nodes.svg
   :alt: 18,344 phi-stacked 3D Aerial Crystal Nodes diagram
   :align: center

   **Aerial Crystal Nodes:** The **17-ray**, **13-ray**, and **16-ray** mid-air intersections locked in exact vertical :math:`\phi`-ratios above the Euclidean plane.

Open Questions & Further Research
=================================

1. **Full-Catalog 3D Node Sweep:** Extend the exact skew-line crossing check from the ``798 × 11,666`` high-order slice to *all* **3,932,707** apex cones to find the global maximum node multiplicity above 17 rays.
2. **Prove :math:`z_{16}/z_{17} = z_{17}/z_{13} = \phi` Symbolically:** Show directly from the floor apex coordinates :math:`(\pm 0.5, \pm\sqrt{3})`, :math:`(0, \pm\sqrt{15}/2)`, and :math:`(\pm\sqrt{5}/2, 0)` why three distinct ray families meet at consecutive powers of :math:`\phi`.
3. **Companion Episode:** `Episode 3 — The Golden Cathedral <https://www.youtube.com/playlist?list=PLfJeqyhODE3s>`_ · :doc:`../04-monotonic-ladders-and-lucas-29-wings/index`.
