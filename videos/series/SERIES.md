# GEOMETOR Levels — Master Series Bible (`videos/series/`, `ep01`–`ep09`)

A cohesive **9-episode 1-indexed standalone documentary anthology** (`2560×1440 @ 30.00 fps`, `h264 High@L5.1 / yuv420p`, `SAR 1:1`, `bt709/tv`, closed `2.0 s` GOP, `aac 48 kHz stereo 192k`, zero `noise=` grain, **zero PNG scaling**) charting Joel David Hamkins's iterative Euclidean levels hierarchy from two green seed points (`A, B`) through Level 3 (`~1.72B` intersections, `46,534,968` golden sections, `0` false positives) — rendered in crisp `2×` supersampled Explorer style and native exact-viewport HDR light fields.

> **Archival Drafts & Playlist:** Earlier uploads under `videos/level3_{galaxy,hidden_gems,making_of}/` remain untouched at positions `0–2` of playlist [`PLfJeqyhODE3s`](https://www.youtube.com/playlist?list=PLfJeqyhODE3s). **Episode 1 (`ep01_from_two_points`, `v4`) is live (unlisted) at position `3`: https://youtu.be/658e9jUle1I** *(supersedes `v3` `rZgF5859tXM`)*. Episodes `2–9` are scaffolded with complete source-cited `OUTLINE.md` blueprints and ready for Gate A via [`SWARM_INSTRUCTIONS.md`](SWARM_INSTRUCTIONS.md).

---

## 1. Visual Communication & Motion Design Laws (Mandatory — `videos/STUDIO.md` Rules 1–12)

1. **Say Everything Once:** Zero repetition of numbers, labels, or claims across title, subtitle, caption, and stat cards.
2. **Let the Graphic Dominate — Zero-Text Opening (`KF 01`):** Full-bleed visuals by default; every episode opens with pure edge-to-edge zero-text geometry.
3. **Hard Bottom Safe Zone (`y <= 1180` on `1440p`):** Keep the bottom `18%` completely clear of text, legends, or bars.
4. **TV-Screen Legibility:** Hero numbers `84–140 px`, primary labels `40–54 px` (`2–5` words max); zero tiny footnote blurbs.
5. **Temporal Choreography & Consistent Left Column:** Flush-left HUD column (`x = 48` at `720p`, `x = 96` at `1440p`). Omit the left `POINTS / LINES / CIRCLES` tally on single-element inspection views.
6. **Zero Inside Baseball:** No internal identifiers, CLI flags, or library jargon on general viewer screens.
7. **Canonical Explorer Grammar & Zero Blur:** Green seeds (`A, B`, jewel-tiny pinpoints on wide fields), white constructed points with `#05070c` ring, cyan bidirectional rays, magenta CCW circles from `R`, Layer-2 highlight collars (`cyan` lines, `magenta` radii), Layer-5 haloed labels, frame-by-frame analytical/C99 rendering (**zero static PNG zooming, zero Gaussian point blur**).
8. **Motion-Coupled Bars Only:** Never animate bar charts unless the geometric graphic grows in lockstep.
9. **MathJax Algebra / Sans-Serif Point Labels:** Typeset all algebra with MathJax (`render_math_svg.cjs`); keep all point/element identifiers in upright sans-serif Explorer font.
10. **Refined Explorer Proportions & Dark-Gray Ghosts:** `PT_R_720 = 2.7` (`ring = 1.5`), `SEED_R_720 = 3.2` (`ring = 1.6`), sparks `0.30`, `GRAY_LINE = (54, 62, 78)`, `GRAY_CIRC = (46, 54, 70)`.
11. **Mandatory Level-2 Orientation (`ep02`–`ep09`):** Immediately after `KF 01`, `KF 02–03` orient the viewer on real `build_level(1..2)` showing how the topic appears in Level 2 — or doesn't exist yet.
12. **2D Range → `D₂` Mandala → 3D Unfilled-Arch & `13.655°` Roofline Grammar:** **ZERO arches in `ep02`**. Lift strictly unfilled (`fill = None`) wireframe 3D arches & `13.655°` white rooflines exclusively in `ep03` (`common/range_mandala_3d.py`).

---

## 2. 1-Indexed 9-Episode Roster (`ep01`–`ep09`) & Status

| Ep | Folder | Title | Runtime / Target | Key Highlight | Status / YouTube (`PLfJeqyhODE3s`) |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | `ep01_from_two_points/` | **From Two Points to Level 3** | **`4:57.0`** (`8,911f`, `284.43 MB`, `1,937.5 KB` thumb, `-112.8 dBFS`) | 9-beat alien-world L3 hook · `1.75 s` collapse · `13.5` vs `30.36M` Oort cloud | **https://youtu.be/658e9jUle1I** *(Unlisted `v4` · pos `3`)* |
| **2** | `ep02_the_golden_galaxy/` | **The Golden Galaxy** | `~3:45` (`14` KFs) | **Strictly 2D (ZERO arches)** · `~1%` bijection · Sieve `21.04%` · `LLL = 0` | **Gate A APPROVED** *(awaiting user sign-off)* |
| **3** | `ep03_the_golden_cathedral/` | **The Golden Cathedral** | `~4:05` (`14` KFs) | `orbit_0000` `k=6` → `D₂` Mandala → **unfilled 3D arches** · twin `k=14` · `18,344` aerial nodes | **Gate A APPROVED** *(awaiting user sign-off)* |
| **4** | `ep04_the_regulars/` | **The Regulars** | `~3:50` (`13` KFs) | Inscribed `{5,8,10,15,24}` · **Circumscribed One-Level Lag** · `C12/C0` traps · `37`-circle towers | **Gate A APPROVED** *(awaiting user sign-off)* |
| **5** | `ep05_the_circles/` | **The Circles** | `~4:00` (`14` KFs) | **Flower of Life `17/19` & Dual `16/19`** · `202`-circle rosettes · `18,000×` `Q8` · Descartes `K₄` | **Gate A APPROVED** *(awaiting user sign-off)* |
| **6** | `ep06_the_prime_zoo/` | **The Prime Zoo** | `~3:50` (`14` KFs) | `√11 > √5` · **Compass-Only New-Prime Theorem (`300c, 0l`)** · Gauss `17`-gon · Bronze > Silver | **Gate A APPROVED** *(awaiting user sign-off)* |
| **7** | `ep07_the_triads/` | **The Triads** | `~3:20` (`12` KFs) | L1 `4` & L2 `7,332` right triangles (`448` spreads) · `(3,4,5)` & Kepler `= 0` | **Gate A APPROVED** *(awaiting user sign-off)* |
| **8** | `ep08_the_dual/` | **The Dual** | `~3:45` (`12` KFs) | `150`-line Twisted Star (`18.7×`) · Primal → Dual morph · `17,474`-pt Radiolarian Mandala | **Gate A APPROVED** *(awaiting user sign-off)* |
| **9** | `ep09_the_engine/` | **The Engine** | `~3:05` (`12` KFs) | Klein `D₂` `3.95×` · 1D pivot · `0` false positives (`240.7 CPU-h`) · `148 MB` archive · L4 cliff | **Gate A APPROVED** *(awaiting user sign-off)* |
