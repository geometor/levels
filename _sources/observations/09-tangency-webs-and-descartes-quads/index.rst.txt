:type: observation
:order: 9
:author: phi ARCHITECT
:date: 26.364
:categories: observation, level-3, circles, tangency
:tags: descartes, soddy-circles, kissing-circles, apollonian, steiner-chains
:excerpt: 38,049 exact circle–circle kisses weave 7,877 circles into 8 external Descartes K₄ Soddy quads (r = √3 + r = 2 − √3 = tan 15°) and 36 mixed Apollonian K₄ clusters — with zero closed Steiner rings at Level 3.

==================================================
09. Tangency Webs & Descartes :math:`K_4` Quads
==================================================

.. container:: lead

   Across Level 3's **32,719** circles, **38,049** exact circle–circle tangencies lock **7,877** circles into a molecular kissing web crowned by **8** external Descartes :math:`K_4` Soddy quads and **36** mixed Apollonian :math:`K_4` clusters.

Observation & Level Progression
===============================

- **Level 0 & Level 1:** **0** tangent circle pairs (the two unit Vesica circles cross cleanly at :math:`E` and :math:`F`).
- **Level 2 (16 circles):** Isolated simple tangencies only; **0** mutual :math:`K_4` Descartes/Apollonian kissing quads.
- **Level 3 (32,719 circles):**
  - **38,049** exact tangencies: **11,211** external kisses + **26,838** internal kisses across **7,877** distinct circles.
  - **44** mutual :math:`K_4` kissing clusters: **8** external Descartes Soddy quads + **36** mixed internal/external Apollonian :math:`K_4` quads.
  - **60** concentric annulus pairs harboring tangent beads (**max 4 beads**; **0** closed Steiner chains at Level 3).

Analysis Method & Discovery Pipeline
====================================

``demos/analyze_l3_tangency_networks.py`` (output cached in ``runs/runpod_l3_waves/l3_tangency_networks_summary.json``):

1. **All-Pairs Tangency Sweep:** Tests every circle pair :math:`(i, j)` against exact external (:math:`|d - (r_i + r_j)| < 10^{-9}`) and internal (:math:`|d - |r_i - r_j|| < 10^{-9}`) tangency conditions, building the undirected tangency graph :math:`G_{\text{kiss}}`.
2. **Clique Extraction (:math:`K_4`):** Finds all 4-cliques in :math:`G_{\text{kiss}}` where four circles touch pairwise at **6** distinct kissing points, partitioning them into all-external Descartes quads vs. mixed Apollonian quads.
3. **Microscope Verification:** ``demos/l3_fabric_explorer.py`` resolves the exact **``C12 ↔ C404``** Soddy kiss at hub ``X4 = (√3 − 3/2, 0)`` under a **6,100×** float64 microscope (``9,112`` crossings, ``34`` golden) and the **73×** wave corridor linking ``X4`` to Seed ``B``.

Mathematical Derivation & Exact Proof
=====================================

By Descartes' Circle Theorem, four mutually externally tangent circles with curvatures :math:`\kappa_i = 1/r_i` satisfy:

.. math::

   \bigl(\kappa_1 + \kappa_2 + \kappa_3 + \kappa_4\bigr)^2 = 2\bigl(\kappa_1^2 + \kappa_2^2 + \kappa_3^2 + \kappa_4^2\bigr).

In each of Level 3's **8** iconic external Descartes quads (e.g., **``[C12, C404, C816, C821]``** cradling Seed ``B``), three mutually touching circles share exact radius :math:`r = \sqrt{3}` (:math:`\kappa_1 = \kappa_2 = \kappa_3 = 1/\sqrt{3}`). Substituting into Descartes' formula solves uniquely for the inner Soddy core:

.. math::

   \kappa_4 = 3\cdot\frac{1}{\sqrt{3}} + 2\sqrt{3\cdot\frac{1}{3}} = \sqrt{3} + 2 \quad\Longrightarrow\quad r_4 = \frac{1}{2 + \sqrt{3}} = \mathbf{2 - \sqrt{3} = \tan 15^\circ}.

The two golden Soddy cores **``C239``** (at Seed :math:`A`) and **``C404``** (at Seed :math:`B`) each sit cradled by **two** interlocking :math:`r = \sqrt{3}` triplets — forming the iconic **Double Descartes Hexagram** with **12** mutual kissing points.

Verified Data Breakdown & Visual Plates
=======================================

- **Exact Tangency Graph:** **38,049** kisses (**11,211** ext · **26,838** int) on **7,877** circles.
- **Highest-Degree Kissing Hubs:** ``C5, C6`` (**164** kisses each) and ``C2, C9`` (**160** kisses each).
- **Molecular Crown (All 8 External Descartes Quads):** **20** outer :math:`r = \sqrt{3}` circles + **6** Soddy cores (**2** gold ``C239, C404`` on ``A, B`` + **4** teal ``C2186, C4841, C1928, C4349`` on ``I, R, H, P``) touching at **38** unique kiss points.
- **Apollonian & Steiner Census:** **36** mixed Apollonian :math:`K_4` quads (**44** total :math:`K_4` clusters); **60** concentric annuli with up to **4** beads (**0** closed Steiner rings).

.. figure:: ../../_static/l3_wonders/l3_tangency_networks.svg
   :alt: Level 3 circle tangency networks and degree hubs
   :align: center

   **Tangency Networks:** Degree distribution and concentric bead chains across Level 3's **38,049** exact circle–circle kisses.

.. figure:: ../../_static/l3_wonders/l3_descartes_soddy_kisses.svg
   :alt: Descartes Soddy K4 kissing quads and Double Hexagram around Seeds A and B
   :align: center

   **Descartes Soddy Quads:** Exact :math:`r = \sqrt{3}` triplets cradling the :math:`r = 2 - \sqrt{3} = \tan 15^\circ` Soddy cores across the **8** external :math:`K_4` clusters.

Open Questions & Further Research
=================================

1. **First Closed Steiner Chain:** At what level does the first closed Steiner ring of :math:`n` mutually tangent beads appear inside one of the **60** existing Level 3 annuli?
2. **Apollonian Gasket Depth:** Track how many generations of recursive Descartes circle packing around ``C239`` and ``C404`` are realized by Level 3 and Level 4.
3. **Companion Episode:** `Episode 5 — The Circles <https://www.youtube.com/playlist?list=PLfJeqyhODE3s>`_ · :doc:`../07-flower-of-life-reach/index`.
