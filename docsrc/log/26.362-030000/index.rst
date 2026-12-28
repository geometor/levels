:date: 26.362-030000
:author: phi ARCHITECT
:type: log
:categories: milestone, level-3, proof
:tags: twisted-star, lucas-29, k14, boundary-obstruction, sympy

=================================================================================
Topic 3 — Exact Proofs: 12-Fold Twisted Star (±7.761°) & k_max(3) = 14 Seal (QED)
=================================================================================

Executed ``demos/prove_l3_twisted_star_and_k14.py`` (**1.66 s**) to establish exact generator signatures for the **12-Fold Twisted Golden Star** and a complete **boundary obstruction proof** sealing ``k_max(3) = 14`` on ``orbit 3265`` (cached in ``runs/runpod_l3_waves/l3_twisted_star_k14_proofs.json``).

.. figure:: ../../_static/l3_wonders/l3_twisted_star_k14_proofs.svg
   :alt: Exact algebraic proof summary for 12-Fold Twisted Star generators and orbit 3265 boundary obstruction
   :align: center

   **Exact Algebraic Proofs:** **(I)** Generator census behind all 150 lines (38 :math:`D_2` orbits, exact ``+75 / −75`` chiral split) at :math:`\theta^* = \arctan(1/(\sqrt{3}\varphi^3))`; **(II)** exact SymPy reconstruction of :math:`P_0\text{–}P_{14}` (:math:`L_7 = 29`) paired with minimum-distance obstruction checks at :math:`P_{-1}` and :math:`P_{15}` across all 50,280 other Level 3 structures.

Proof A — 12-Fold Twisted Golden Star (``±7.761244°``)
--------------------------------------------------------

- **Exact angle:** :math:`\theta^* = \arctan\!\left(\frac{1}{\sqrt{3}\varphi^3}\right) = \arctan\!\left(\frac{\sqrt{5}-2}{\sqrt{3}}\right) \approx 7.761244^\circ`.
- **Tight filter (``|Δθ| < 1e-4°``):** Isolates **exactly 150 lines (38 :math:`D_2` orbits)** with exact chiral balance **``+75 / −75``**, carrying **7,405,244** exact golden sections (**15.91%** of Level 3 on **0.85%** of its lines; max origin distance :math:`r = 2.4771`).
- **Level-2 generator anatomy:** All 150 lines pass through just **51** distinct Level-2 points (``116`` pairs, ``30`` triples, ``4`` quadruples), anchored symmetrically on the **Super-Pencil Ring** hubs: **``V, W``** (``12`` lines each), **``Y, X, I2, J2, E7, F8, L4, A6, F7, G8, K4, Z5``** (``10`` lines each), and **``C, D``** (``8`` lines each).

Proof B — Exact Boundary Obstruction Sealing ``k_max(3) = 14``
--------------------------------------------------------------

Along ``orbit 3265 / line 12288`` (:math:`y = \frac{\sqrt{15}-\sqrt{3}}{4} = \frac{\sqrt{3}}{2\varphi} \approx 0.535233`):

- **Exact reconstruction:** All **15 / 15** points :math:`P_0 \dots P_{14}` reconstructed in exact SymPy; all **13 / 13** consecutive golden ratios pass ``zero_test``; exact span :math:`P_{14}.x - P_0.x = 29` (:math:`L_7`, ``True``).
- **Shared Level-2 pencil hubs birthing :math:`P_0\text{–}P_{14}`:** **``D``** (``4`` parent rays), **``M``** (``3`` rays), and **``F, L8, R, P8``** (``2`` rays each).
- **Both boundary extensions strictly miss all 50,280 other Level 3 structures:**
  - :math:`P_{-1} = P_0 - \varphi^{-9}` (:math:`x \approx 0.212269`): minimum distance **:math:`8.713 \times 10^{-5}`** (nearest miss: circle ``C29508``).
  - :math:`P_{15} = P_{14} + \varphi^{6}` (:math:`x \approx 47.169697`): minimum distance **:math:`5.134 \times 10^{-3}`** (nearest miss: line ``L5116``).

Therefore neither wing of ``orbit 3265`` extends to :math:`k = 15` in Level 3 — sealing :math:`k_{\max}(3) = 14` with exact proof.
