:date: 26.362-090000
:author: phi ARCHITECT
:type: log
:categories: milestone, level-3, analysis
:tags: right-triangles, pythagorean-triples, kepler, spreads, thales

===============================================================================
Topic 9 — Right Triangles & Triple Relations Across Levels 1, 2 & 3
===============================================================================

Executed ``demos/analyze_right_triangles_triples.py`` (**1.25 s**) to ask which exact right triangles and classic Pythagorean/Kepler triples appear in **Levels 1, 2, and 3** (classified by exact rational spread :math:`s = \min(Q_1, Q_2)/Q_3`).

.. figure:: ../../_static/l3_wonders/right_triangles_triples_atlas.svg
   :alt: Exhaustive L1 and L2 right-triangle census and Level 3 spread awakening table
   :align: center

   **Right Triangles & Triple Relations:** Exhaustive vertex right-triangle census on ``L1`` (6 pts) and ``L2`` (203 pts), paired with Level 3's ``17,562`` line spreads for classic Pythagorean and radical triple families.

Key Verified Findings
---------------------

- **Level 1 (6 points):** **4** exact right triangles — **all 4 Thales-inscribed**, **all ``30°–60°–90°``** (:math:`1 : \sqrt{3} : 2`, spread :math:`1/4`, SymPy verified).
- **Level 2 (203 points):** **7,332** exact right triangles (**1,248** Thales-inscribed, **6,084** free-standing) across **448 distinct spreads** (``6/6`` sampled named shapes SymPy verified).
  - Top shapes: ``30°–60°–90°`` (**868**), ``15°–75°–90°`` (**296**), ``45°–45°–90°`` (**292**), **Eisenstein ``√3 : 2 : √7``** (**280**), **Bronze ``2 : 3 : √13``** (**140**), and **Twisted-Hex ``√3 : √5 : 2√2``** (**112**).
  - Remarkable surprise: **Level 2 already contains both the Golden Constructor ``1 : 2 : √5`` and the Pentagon Half-Triangle ``1 : φ : √(2+φ)``** as vertex right triangles, even though Level 2 has **zero** regular pentagons!
- **Classic Pythagorean & Kepler triples (`L2` right triangles AND `L3` line spreads):**
  - ``3 : 4 : 5``, ``5 : 12 : 13``, ``8 : 15 : 17``, ``7 : 24 : 25``, and **Kepler ``1 : √φ : φ``** are all **0** in L2 right triangles and **0** in L3 line spreads — proving that classic integer Pythagorean triangles do **not** come naturally from the hexagonal Vesica hierarchy through Level 3!
- **Most abundant L3 named right-triangle line spreads:** ``Twisted-Hex`` (:math:`s=3/8`, **46** lines), ``45°–45°–90°`` (**44**), ``1:3:√10`` (**36**), ``Bronze`` (**40** total), ``1:√15:4`` (**30**), and ``1:√2:√3`` (**24**).
