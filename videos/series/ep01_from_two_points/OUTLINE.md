# Episode 1 — The Universal Construction: From Two Points to Level 3

> **Status:** **`v4` Master Live (Unlisted) at https://youtu.be/658e9jUle1I (`284.43 MB`, `4:57.0`, `8,911` frames, `all_valid: true`, playlist `PLfJeqyhODE3s` pos `3`).** *(Supersedes `v3` `rZgF5859tXM`.)*  
> **Parent Blueprint:** [`../OUTLINE_MASTER.md`](../OUTLINE_MASTER.md) · **Design Laws:** 12 Visual & Motion Laws (`y ≤ 0.82 H`, zero repetition, zero inside baseball, 100% zero-text `KF 01–08` overture, frame-by-frame analytical/C99 rendering, MathJax algebra, real exact constructions only).

![Episode 1 Storyboard Contact Sheet](storyboard/storyboard_contact.png)

---

## 1. Intention & Story Goal

1. **100% full-bleed zero-text alien-world opening (`KF 01–08`) & snappy `1.75 s` collapse (`KF 09`):** Immerse viewers directly in Level 3 as an alien geometric landscape with **zero single-point bullseyes**, **zero titles/tallies**, and **continuous easy-speed panning/zooming**: Binary Micro-Vesica Archipelago (`2.92M` crossings), Caustic Caverns Valley (`11.21M`), Bilateral Vesica Crown (`20.59M`), Double Descartes Hexagram & Golden Soddy `C404` at Seed `B`, Molecular Crown of all `8` Descartes Quads, Euclid `15`-gon / `10`-gon / `5`-gon / `24`-gons, all `96` axial pentagons & `4` giant decagons, and the widescreen Level-3 galaxy (`half_x = 7.80`). Then implode cleanly in **`1.75 s`** (`L3` in `0.90 s` + eased outer-L2-whisk / inner-pop in `0.85 s`) onto lone green seeds `A, B` (`L0`).
2. **Consistent pair-first rhythm at every level (`L0→L1`, `L1→L2`, `L2→L3`):** Before drawing a single line or circle at each level, explicitly display **all unordered point pairs to traverse** (`1` pair `{A, B}` → `15` pairs `C(6, 2)` → `20,503` pairs `C(203, 2)`), then apply the unchanging line-and-two-circles rule in canonical `geometor.explorer` style (green seeds `A, B`, white constructed points with `#05070c` ring, cyan bidirectional rays, magenta CCW circles starting at `R`).
3. **Inspect elements symbolically right after L2 — points first, then line, circle, complex values & Level-3 nested radicals:** Show exact deduplication on `[ A B ]`, then lock onto `C` and `E` (**`x, y`**), connect **`[ C E ]`** (**`a, b, c`**, `18` pts), sweep **`( E C )`** (**`h, k, r`**, `21` pts), poke deeper Level-2 radicals (**`L₄`** & **`D₅`**), and construct one real Level-3 crossing (**`P₃ = [ C L₄ ] ∩ ( A D₅ )`**) to reveal how nested radicals explode compute cost at Level 3.
4. **Unleash the symmetric Level-3 Big Bang & measure Bounds / Total Reach:** Unfold real Level-3 curves in exact Klein `D₂` reflection quartets directly atop Level 2, then contrast all `32,719` circles staying strictly inside **`13.5`** (`0.5 → 1.5 → 4.5 → 13.5`) against nearly-parallel line crossings shooting out to **`30,358,813.74` units** (`[ Z Z₅ ] ∩ [ J₃ Y₇ ]`, `Δθ = 0.02312″`).
5. **Frame-by-Frame Zero-Blur Engine & Left Column Grammar:** Every frame is computed analytically or via native C99 (`common/fabric_render.py`, zero static PNG zooming, zero Gaussian point blur). Heavy `1440p30` microscope money shots can shard to Runpod workers. Keep every tally, extra figure, custom strata stack, formula, and element fact in the single left column (`x = 48` at `720p`, zero vertical header bars), omitting the left tally on single-element inspection views (`KF 13–17`).

---

## 2. Timing, Camera & Engine Budget (`22` Keyframes · 6 Acts)

| Act | Beats | Camera (`cx, cy, half_x`) | Render Mode |
| :---: | :---: | :--- | :--- |
| **1. Alien-World Overture & `1.75 s` Collapse** | `KF 01–09` | Zero-text easy-speed drifts across 8 alien L3 vistas (`0.11 → 11.65 → 7.45`) → `1.75 s` eased collapse to `A, B (2.30)` | `fabric_render.py` (`2×` starfields + C99 dual fabric) |
| **2. L0 → L1 (`1` Pair → Vesica)** | `KF 10–11` | `(0, 0, 2.3)` | `Explorer 2×` (`1` pair → `build_level(1)`) |
| **3. L1 → L2 (`15` Pairs → `203`)** | `KF 12–13` | `(0, 0, 2.3)` → `(0, 0, 5.2)` | `Explorer 2×` (`15` pairs → `build_level(2)`) |
| **4. Symbolic Model & Radicals** | `KF 14–19` | `(0, 0, 4.2)` → `(-0.75, 0, 4.5)` → `(-1.85, -0.52, 3.1)` | `Explorer 2×` (`build_level(2)` + `intersect_2d`) |
| **5. L2 → L3 (`20,503` Pairs → Big Bang)** | `KF 20–21` | `(0, 0, 5.2)` → `(0, 0, 7.6)` → `(0, 0, 14.8)` | `C99 accum_segments` → `Explorer 2×` `D₂` → `C99 HDR` |
| **6. Bounds & Total Reach** | `KF 22` | `(0, 0, 15.0)` | `C99 Native HDR` + winning rays |

---

## 3. Act 1 Opening Beats (`KF 01–09`, 100% Zero Text)

- **`KF 01` (`OVERTURE_KF01_ARCHIPELAGO`, `lead: 2.5s`):** Binary Micro-Vesica Archipelago (`H6↔X7`, `H2↔P2`, `2,915,592` exact crossings, `min_hits=2.0`, gold `C11741/11742/9456/9457`).
- **`KF 02` (`OVERTURE_KF02_CAVERNS`):** Caustic Caverns & Intersection Valley (`X4 ↔ B`, `11,210,601` exact crossings, `min_hits=3.0`).
- **`KF 03` (`OVERTURE_KF03_CROWN`):** Bilateral Vesica Crown & Whispering-Gallery Cathedral (`20,588,230` exact crossings, `min_hits=3.0`).
- **`KF 04` (`OVERTURE_KF04_SODDY_B`):** Double Descartes Hexagram & Golden Soddy `C404` at Seed `B` (`12` exact white kiss points).
- **`KF 05` (`OVERTURE_KF05_CROWN_8`):** Molecular Crown of All `8` Descartes Soddy Quads (`20` outer cyan, `6` Soddy, `38` unique kisses).
- **`KF 06` (`OVERTURE_KF06_POLYGONS_15_24`):** `C13` Euclid IV.16 `15`-gon, `C26` `5/10`-gon & pentagram, and concentric `C0`/`C239` `24`-gons (`23` minimal L3 cut lines).
- **`KF 07` (`OVERTURE_KF07_96_PENTAGONS`):** All `96` exact axial pentagons & `4` giant cyan decagons (`C619, C620, C1013, C1242`).
- **`KF 08` (`OVERTURE_KF08_GALAXY`):** Full widescreen Level-3 galaxy (`half_x = 7.80`, inward drift `8.45 → 7.45`).
- **`KF 09` (`OVERTURE_KF09_COLLAPSE_AB`):** Snappy **`1.75 s`** eased collapse (`L3` `0.90 s` + outer-L2-whisk / inner-pop `0.85 s`) onto lone green seeds `A, B` (`half_x = 2.30`, zero title/tally).

*(Acts 2–6 keep the approved pair-first sequence, shifted cleanly to `KF 10–22`.)*

---

### KF 08 — `0:58–1:06` · Pair-First `L0 → L1`: One Pair to Traverse (`{A, B}`)
![KF 08 — One Pair to Traverse](storyboard/kf_08_l1_one_pair.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` at `half_x = 2.3`; Layer-2 gold defining-pair collar + crisp gold chord across `{A, B}` (`PAIRS 1`).
- **Script (`[screen: L1_PAIR_FIRST | dwell: 1.5s]`):**
  > `say:` At each level, we first count the point pairs to traverse. With two points, there is just one pair.

---

### KF 09 — `1:06–1:20` · The Rule & Level 1 (Vesica Piscis)
![KF 09 — L0 and L1 Vesica](storyboard/kf_09_l0_l1_vesica.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` from `build_level(0..1)` at `half_x = 2.3`, featuring Layer-2 **magenta** defining-radius highlight under the active CCW sweep `( B A )` (`PAIRS 1`).
- **Script (`[screen: L1_VESICA_BUILD | dwell: 2.8s]`):**
  > `say:` The rule never changes: draw the line through both points, and the two circles centered on each passing through the other. Every crossing becomes a new point — six points, the Vesica Piscis.

---

### KF 10 — `1:20–1:28` · Pair-First `L1 → L2`: Fifteen Pairs to Traverse (`C(6, 2)`)
![KF 10 — Fifteen Pairs to Traverse](storyboard/kf_10_l2_fifteen_pairs.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` at `half_x = 2.3`; dimmed L1 Vesica with all `15` unordered pair chords connecting `{A..F}` in gold and active pair `(E, D)` highlighted on Layer 2 (`PAIRS 15`).
- **Script (`[screen: L2_PAIRS_FIRST | dwell: 2.2s]`):**
  > `say:` Move to Level two. Six points form fifteen pairs to traverse.

---

### KF 11 — `1:28–1:42` · Level 2 Cascade (`15` Pairs → `203` Points)
![KF 11 — L2 203 Points](storyboard/kf_11_l2_203_points.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` from `build_level(2)` at `half_x = 5.2` (`PAIRS 15`).
- **Script (`[screen: L2_CASCADE_BUILD | dwell: 3.0s]`):**
  > `say:` Apply the same rule across all fifteen pairs — and six points jump to two hundred three.

---

### KF 12 — `1:42–1:52` · Exact Symbolic Deduplication
![KF 12 — Deduplication](storyboard/kf_12_l2_dedup_collinear.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` from `build_level(2)` at `half_x = 4.2`; Layer-2 cyan defining-segment highlight on `[ A B ]` and gold back-rings behind canonical white points `C, D`.
- **Script (`[screen: L2_DEDUP | dwell: 1.8s]`):**
  > `say:` Collinear points share the same curve. Exact deduplication collapses fifteen pairs down to ten unique lines and sixteen unique circles.

---

### KF 13 — `1:52–2:00` · Inspecting Defining Points (`C` & `E`)
![KF 13 — Inspect Points C and E](storyboard/kf_13_l2_inspect_points_ce.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` at locked camera `(-0.75, 0.0, 4.5)`; soft L1 Vesica parent curves with Layer-2 `#00ffff` back-rings on `C` and `E`. Left panel displays bare syntax headers **`C`** (`x = -3/2, y = 0`) and **`E`** (`x = 0, y = -√3/2`) in MathJax.
- **Script (`[screen: INSPECT_POINTS_CE | dwell: 2.0s]`):**
  > `say:` Because the model is symbolic, every point holds exact coordinates — C at minus three halves, zero, and E at zero, minus root three over two.

---

### KF 14 — `2:00–2:08` · Inspecting a Real Line (`[ C E ]`)
![KF 14 — Inspect Line C E](storyboard/kf_14_l2_inspect_line.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` at locked camera `(-0.75, 0.0, 4.5)`; Layer-2 `#00ffff` defining-segment highlight strictly between `C` and `E` beneath the infinite cyan line `[ C E ]` and its `18` white points. Left panel shows bare header **`[ C E ]`**, MathJax `a, b, c`, and `POINTS 18`.
- **Script (`[screen: INSPECT_LINE_CE | dwell: 2.0s]`):**
  > `say:` Their line C E stays free of rounding error, with eighteen points strictly along it.

---

### KF 15 — `2:08–2:16` · Inspecting a Real Circle (`( E C )`)
![KF 15 — Inspect Circle E C](storyboard/kf_15_l2_inspect_circle.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` at locked camera `(-0.75, 0.0, 4.5)`; Layer-2 **magenta `#e879f9`** defining-radius highlight from center `E` to rim point `C`, magenta circle `( E C )`, canonical white center `E` and `21` rim points. Left panel shows bare header **`( E C )`**, MathJax `h, k, r` (`r = √3`), and `POINTS 21`.
- **Script (`[screen: INSPECT_CIRCLE_EC | dwell: 2.2s]`):**
  > `say:` The circle centered at E through C has exact radius root three, with twenty-one points on its rim.

---

### KF 16 — `2:16–2:26` · Poking Complex Level-2 Values (`L4` & `D5`)
![KF 16 — Complex L2 Values](storyboard/kf_16_l2_poke_complex_points.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` at `(-0.75, -0.55, 3.10)`; illuminate exact parents of `L4` (`[ C E ] ∩ ( A D )`, carrying `√3, √5, √15`) and `D5` (`( F A ) ∩ ( C E )`, carrying `√3, √11, √33`). All point labels (`A, B, L4, D5`) use the canonical upright sans-serif Explorer font; MathJax renders only the `x, y` expressions.
- **Script (`[screen: L2_COMPLEX_PTS | dwell: 2.4s]`):**
  > `say:` Deeper in Level two, square roots already combine — five and fifteen at L four, eleven and thirty-three at D five.

---

### KF 17 — `2:26–2:38` · Level-3 Nested Radicals & Compute Intensity (`P3`)
![KF 17 — Level-3 Nested Radicals](storyboard/kf_17_l3_nested_radicals.png)

- **Engine / Data:** Real Level-3 intersection `P3 = [ C L4 ] ∩ ( A D5 )` computed dynamically via `intersect_2d` at `(-1.85, -0.52, 3.10)` with cyan defining segment `[ C L4 ]`, magenta defining radius `( A D5 )`, and gold back-ring on `P3`. All point labels (`A, C, L4, D5, P3`) use the canonical upright sans-serif Explorer font; left panel shows exact factored nested-radical `x, y` (verified `diff == 0` in SymPy) in MathJax and `LEVEL 3 CROSSINGS ~1.72B`.
- **Script (`[screen: L3_NESTED_RADICALS | dwell: 3.0s]`):**
  > `say:` Cross one Level-three line with one Level-three circle, and radicals nest inside radicals — making exact verification intensely demanding across more than a billion crossings.

---

### KF 18 — `2:38–2:48` · Pair-First `L2 → L3`: `20,503` Pairs to Traverse (`C(203, 2)`)
![KF 18 — 20,503 Pairs to Traverse](storyboard/kf_18_l3_20503_pairs.png)

- **Engine / Data:** Native C99 `accum_segments` of all `20,503` unordered L2 point-pair chords at `half_x = 5.2` in warm gold over `#05070c`, composited with dimmed L2 curves, one active Klein `D₂` symmetric 4-pair quartet (`(D5, L4)` reflections), and all `203` crisp points (`PAIRS 20,503`).
- **Script (`[screen: L3_PAIRS_FIRST | dwell: 3.2s]`):**
  > `say:` Now step to Level three. Two hundred three points form twenty thousand five hundred three pairs to traverse.

---

### KF 19 — `2:48–3:04` · Symmetric Level-3 Big Bang (Klein `D₂` Reflections)
![KF 19 — Symmetric D2 Big Bang](storyboard/kf_19_l3_symmetric_big_bang.png)

- **Engine / Data:** `ExplorerCanvas(ss=2)` at `half_x = 7.6`; exact Klein `D₂` symmetric line & circle orbit quartets (`(±a, ±b, c)` and `(±h, ±k, r)`) unfolding bilaterally atop the L2 core (`PAIRS 20,503`), then smoothly transitioning to native C99 wave growth out to `half_x = 14.8`.
- **Script (`[screen: L3_SYMMETRIC_BANG | dwell: 3.8s]`):**
  > `say:` Run the rule across every pair. Lines and circles erupt with their reflections — forming fifty thousand two hundred eighty-one unique curves.

---

### KF 20 — `3:04–3:28` · Bounds & Total Reach (`13.5` vs. `30.36M`)
![KF 20 — Bounds and Total Reach](storyboard/kf_20_l3_bounds_reach.png)

- **Engine / Data:** Native `render_l3_structures_native(..., half_x=15.0, mode="combined")` overlaid with explicitly labeled concentric circle-bound rings and the actual winning near-parallel pair `[ Z Z5 ]` & `[ J3 Y7 ]` shooting toward `(±18,474,325.12, ±24,090,597.40)`:
  - **`L0 · 0.5`** — starting seeds `A, B` (`±0.5`)
  - **`L1 · 1.5`** — Level-1 Vesica circles (`center ±0.5, radius 1`)
  - **`L2 · 4.5`** — Level-2 outer circles `( C D ), ( D C )` (`center ±1.5, radius 3`, enclosing all L2 circles & points)
  - **`L3 · 13.5`** — Level-3 outer circles `( C3 D3 ), ( D3 C3 )` (`center ±4.5, radius 9`, enclosing all `32,719` L3 circles)
  - Left tally shows **`CIRCLE REACH 13.5`** and **`TOTAL REACH 30.36M`**.
- **Draft Script (`[screen: BOUNDS_AND_REACH | dwell: 4.0s]`):**
  > `say:` Compare the reach of each level. Seeds A and B sit at half a unit; Level one reaches one point five; Level two reaches four point five; and every Level-three circle stays inside thirteen point five. Yet two nearly parallel lines cross over thirty million units away. What patterns hide inside this universe? Next: the Golden Galaxy.

