# Episode 7 — The Triads

> **Status:** **Gate A Ready** (`OUTLINE.md` + natural Argon `script.scr` + `scripts/render_storyboard.py` → `12` native `1280×720` `storyboard/kf_*.png` + `storyboard/storyboard_contact.png`, zero TTS/MP4 until Gate A contact-sheet approval).  
> **Standalone Contract:** 100% zero-text full-bleed `KF 01` visual hook, immediately followed by Level-1/Level-2 Orientation (`KF 02–03` on real `build_level(1..2)`).  
> **Deliverables (Gate C):** `ep07_the_triads_1440p.mp4` · `ep07_the_triads_thumb.png` · `ep07_the_triads_contact.png`  
> **Parent Blueprint:** [`../OUTLINE_MASTER.md`](../OUTLINE_MASTER.md) · **Studio Rules:** [`../../STUDIO.md`](../../STUDIO.md) (Rules 1–12)

---

## 1. Intention & Story Goal

Explore every right triangle and rational spread hiding directly inside Levels 1 and 2 — **`4` Thales `30°–60°–90°` triads in Level 1**, exploding to **`7,332` right triangles (`1,248` Thales-inscribed, `6,084` free-standing) across `448` distinct spreads in Level 2** — and then prove the striking absences across **both** Level-2 right triangles and all **`17,562` Level-3 line spreads**: **`(3, 4, 5)`, `(5, 12, 13)`, `(7, 24, 25)`, `(8, 15, 17)`, `17`-gon `(1 : 4 : √17)`, and Kepler `(1 : √φ : φ)` are all exact zero.**

> **SymPy Verification Corrections Logged (Direct Check Against `build_level(1..2)`):**
> - **`s = 1/13` (`A-P-Q4`, `140` L2 triangles, `36` L3 lines):** Exact quadrances `Q = (1/4, 3, 13/4) ∝ (1, 12, 13)`, true side ratio **`1 : 2√3 : √13`** (corrects a label typo in `analyze_right_triangles_triples.py` that called `1/13` `"2 : 3 : √13"`).
> - **`s = 4/13` (`C-B2-I6`, `40` L2 triangles, `4` L3 lines):** Exact quadrances `Q = (4, 9, 13)`, true side ratio **`2 : 3 : √13`** (Bronze ratio legs).
> - **Kepler triangle `(1 : √φ : φ)`:** Exact quadrances `Q = (1, φ, φ²)`, so the **minimum spread** is **`s = 1/φ² = 2 − φ ≈ 0.381966`** (its complement `1 − s = 1/φ ≈ 0.618034` is likewise `0` in L2 right triangles and all `17,562` L3 line spreads).

---

## 2. Act Structure & Timing Budget (`~3:20 / 200 s`)

| Act | Timing | Dur | Key Real Data Source | Render Mode |
| :---: | :---: | :---: | :--- | :--- |
| **1. Zero-Text Hook (`KF 01`) & L1/L2 Orientation (`KF 02–03`)** | `0:00–0:38` | `38 s` | Zero-text Thales right-triangle web (`KF 01`); L1 `4` `30-60-90` (`E-A-D`, `s = 1/4`); L2 **`7,332` right triangles** (`1,248` Thales, `6,084` free, `448` spreads) | `Explorer 2×` (`2.7/3.2 px`) |
| **2. Classical Families (`KF 04–05`)** | `0:38–1:12` | `34 s` | Real `build_level(2)`: `30-60-90` (`868`, `A-B-B2`, `s = 1/4`), `15-75-90` (`296`, `A-I4-J4`, `s = (2−√3)/4`), `45-45-90` (`292`, `A-I4-U8`, `s = 1/2`, `72` Thales) | `Explorer 2×` + MathJax |
| **3. Radical Families (`KF 06–08`)** | `1:12–2:00` | `48 s` | Eisenstein `√3:2:√7` (`280`, `A-D-B2`, `s = 3/7`); `√13` pair: `1:2√3:√13` (`140`, `A-P-Q4`, `s = 1/13`) & `2:3:√13` (`40`, `C-B2-I6`, `s = 4/13`); Twisted-Hex `√3:√5:2√2` (`112`, `C-V-Y`, `s = 3/8`) & Cube-diag `1:√2:√3` (`68`, `E-C-N3`, `s = 1/3`) | `Explorer 2×` (dark-gray ghost) |
| **4. Golden & Pentagonal Triads (`KF 09–10`)** | `2:00–2:36` | `36 s` | Golden `1:2:√5` (`72`, `A-A7-S8`, `s = 1/5`, `0` L3 lines); Pentagon-half `1:φ:√(2+φ)` (`24`, `E-K4-V5`, `s = 1/(2+φ)`, `0` L3 lines) | `Explorer 2×` + MathJax |
| **5. Exact Zero Absences (`KF 11–12`)** | `2:36–3:20` | `44 s` | Exact `0` in L2 right triangles & all `17,562` L3 line spreads: `(3,4,5)`, `(5,12,13)`, `(7,24,25)`, `(8,15,17)`, `17`-gon `(1:4:√17)`, Kepler `(1:√φ:φ)` | `Explorer 2×` (dashed coral targets vs. ghosted real L2) |

---

## 3. Verified 12-Keyframe Plan (`KF 01`–`KF 12`)

| KF | Cue ID | Filename | Real Geometry & Exact Verified Values |
| :---: | :--- | :--- | :--- |
| **01** | `THALES_CONSTELLATION_HOOK` | `kf_01_thales_constellation.png` | **100% Zero-Text** full-bleed constellation of all `1,248` Thales-inscribed right triangles across `build_level(2)` (`16` magenta circumcircles, cyan hypotenuse diameters, family-tinted legs, refined white/green points) over `#05070c`. |
| **02** | `L1_FOUR_TRIADS` | `kf_02_l1_four_triads.png` | Real `build_level(1)` (`6` pts, `1` line, `2` circles): all `4` `30°–60°–90°` Thales triads (`E-A-D`, `E-B-C`, `F-A-D`, `F-B-C`); spotlights **`E-A-D`** (right angle at `E`, diameter `A D` on `( B A )`, `s = 1/4`). |
| **03** | `L2_ORIENTATION_7332` | `kf_03_l2_7332_triads.png` | Real `build_level(2)` (`203` pts, `10` lines, `16` circles): **`7,332` right triangles** across **`448` spreads** — **`1,248` Thales-inscribed** (magenta circumcircles + cyan diameters) vs. **`6,084` free-standing** (subtle gold echo). |
| **04** | `CLASSICAL_30_15` | `kf_04_classical_30_60_15_75.png` | Real `build_level(2)` sharing seed **`A`**: **`A-B-B2`** (`30°–60°–90°`, `868` L2, `216` Thales, `( E A )`, `s = 1/4`) and **`A-I4-J4`** (`15°–75°–90°`, `296` L2, `168` Thales, `( C A )`, `s = (2−√3)/4`). |
| **05** | `ISOSCELES_45_45_90` | `kf_05_isosceles_45_45_90.png` | Real `build_level(2)`: **`A-I4-U8`** (`45°–45°–90°`, free-standing, right angle at `A`, `Q = (2+√3, 2+√3, 4+2√3)`, `s = 1/2`), **`292`** L2 triangles (`72` Thales). |
| **06** | `EISENSTEIN_3_4_7` | `kf_06_eisenstein_3_4_7.png` | Real `build_level(2)`: **`A-D-B2`** (Eisenstein `√3 : 2 : √7`, right angle at `A`, `Q = (3, 4, 7)`, `s = 3/7`), **`280`** L2 triangles (`0` Thales), **`52`** L3 lines. |
| **07** | `BRONZE_SQRT13_FAMILY` | `kf_07_sqrt13_bronze_family.png` | Real `build_level(2)` twin `√13` shapes: **`A-P-Q4`** (`1 : 2√3 : √13`, `s = 1/13`, **`140`** L2, `36` L3 lines) & **`C-B2-I6`** (`2 : 3 : √13`, `s = 4/13`, **`40`** L2, `4` L3 lines). |
| **08** | `TWISTED_HEX_CUBE_DIAG` | `kf_08_twisted_hex_cube_diag.png` | Real `build_level(2)` sharing vertex **`C`**: **`C-V-Y`** (Twisted-Hex `√3 : √5 : 2√2`, `s = 3/8`, **`112`** L2, `40` Thales on `( B C )`, `46` L3 lines) & **`E-C-N3`** (Cube-diagonal `1 : √2 : √3`, `s = 1/3`, **`68`** L2, `12` Thales, `24` L3 lines). |
| **09** | `GOLDEN_CONSTRUCTOR` | `kf_09_golden_1_2_sqrt5.png` | Real `build_level(2)` tight Vesica zoom: **`A-A7-S8`** (Golden `1 : 2 : √5`, right angle at `A`, `Q = (2−√3)·(1, 4, 5)`, `s = 1/5`, **`72`** L2, **`0`** L3 lines). |
| **10** | `PENTAGON_HALF` | `kf_10_pentagon_half.png` | Real `build_level(2)`: **`E-K4-V5`** (Pentagon-half `1 : φ : √(2+φ)`, right angle at `E`, `Q = 3·(1, φ², 2+φ)`, `s = 1/(2+φ) = (5−√5)/10`, **`24`** L2, **`0`** L3 lines). |
| **11** | `PYTHAGOREAN_WALL_ZERO` | `kf_11_pythagorean_wall_zero.png` | Quiet ghost of real `build_level(2)` with **4 exact-proportion dashed coral target silhouettes**: `(3,4,5)` (`s=9/25`), `(5,12,13)` (`s=25/169`), `(7,24,25)` (`s=49/625`), `(8,15,17)` (`s=64/289`) — **`0`** in L2 & all **`17,562`** L3 line spreads. |
| **12** | `KEPLER_17GON_ZERO` | `kf_12_kepler_17gon_zero.png` | Quiet ghost of real `build_level(2)` with **2 exact-proportion dashed coral target silhouettes**: `17`-gon `(1:4:√17)` (`s=1/17`) & Kepler `(1:√φ:φ)` (`s=1/φ² = 2−φ`) — **`0`** in L2 & all **`17,562`** L3 line spreads. |

---

## 4. Verified Data Sources
- `runs/runpod_l3_waves/right_triangles_triples_summary.json`
- `runs/l3_structures_sigs.npz` (`17,562` L3 lines)
- `docsrc/log/26.362-080000/index.rst`
- `geometor.levels.build_level(1..2)` (direct SymPy verification)
