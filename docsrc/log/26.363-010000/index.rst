:date: 26.363-010000
:author: phi ARCHITECT
:type: log
:categories: milestone, level-3, exploration
:tags: microscope, golden-points, zero-blur, twisted-star, fabric

==================================================================================================
Fabric Exploration I — All L3 Intersections vs. Golden Points & 2,250× Microscope at ``W`` / ``V``
==================================================================================================

Created reusable microscope and filtered-strata library ``demos/l3_fabric_explorer.py`` and rendered **Exploration Set I** (three zero-blur native ``3840×2160`` 4K plates) centered on the upper super-pencil hub ``W = (0, +√15/2 ≈ +1.9364917)`` *(Klein D₂ twin of ``V = (0, −√15/2)``, carrying ``202`` L3 circles + ``181`` L3 lines)*.

Why Earlier Starfield Snapshots Looked Fuzzy — And What They Showed
--------------------------------------------------------------------

1. **Point Population:** Yes — ``cache_golden_points.npz`` contains **only** points participating in at least one exact SymPy-certified L3 golden section (``~0.62%`` of all ``~1.72B`` L3 intersections globally, rising to ``1.07%–1.26%`` near hub ``W``).
2. **Blur Root Cause:** Earlier starfield renders used Gaussian point splats (``star_radius_px = 2.2``) plus a soft halo blur. Set I eliminates **all** Gaussian point blur and replaces ``ImageDraw.ellipse`` with **float64-sampled visible circle arcs** rendered at ``2×`` supersampling (``7680×4320 → 3840×2160`` ``LANCZOS``).

Exact Viewport Census (``l3_fabric_summary.json``)
--------------------------------------------------

.. list-table::
   :header-rows: 1

   * - Window around ``(0, √15/2)``
     - Half-width
     - Active L / C
     - Unique L3 Pts
     - ``deg ≥ 3`` Hubs
     - Golden Match
     - Golden %
   * - **``set1_a`` (``385×``)**
     - ``0.035``
     - ``469`` L · ``776`` C
     - **``291,561``** *(``26,352`` LL, ``127,173`` CC)*
     - —
     - **``3,675 / 3,675``** *(1-to-1)*
     - **``1.26%``**
   * - **``set1_b / set1_c`` (``2,250×``)**
     - ``0.006``
     - ``212`` L · ``309`` C
     - **``29,292``**
     - **``6,430``**
     - **``313``**
     - **``1.07%``**

Plates
------

.. figure:: ../../_static/l3_fabric/set1_a_V_all_vs_golden_385x_4k.png
   :alt: Zero-blur 385x comparison of all 291,561 L3 intersections vs 3,675 golden points at W
   :align: center

   **All L3 Intersections vs. Golden Points (``385×``):** Crisp silver-cyan 2×2 pixel pinpoints for all ``291,561`` unique L3 crossings overlaid with solid gold ringed discs for the exact ``3,675`` golden-participating points (``1.26%``) and the ``12`` exact Twisted-Star rays through ``(0, √15/2)``.

.. figure:: ../../_static/l3_fabric/set1_b_V_curves_only_2250x_4k.png
   :alt: 2,250x float64 vector curves only around (0, sqrt(15)/2)
   :align: center

   **Curves Only (``2,250×`` Microscope):** ``212`` cyan lines and ``309`` float64-sampled magenta circle arcs converging at ``(0, √15/2)`` — zero blur, zero ellipse integer overflow.

.. figure:: ../../_static/l3_fabric/set1_c_V_resolved_points_2250x_4k.png
   :alt: 2,250x vector microscope with all 29,292 exact intersections resolved
   :align: center

   **Resolved Intersection Fabric (``2,250×``):** All ``29,292`` exact L3 points drawn as crisp ringed Explorer discs — white (``deg = 2``), teal (``6,430`` multi-curve hubs ``deg ≥ 3``), and gold (``313`` golden-section participants).
