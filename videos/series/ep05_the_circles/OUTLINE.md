# Episode 5 — The Circles

> **Status:** **Gate A Ready** (`OUTLINE.md` + natural Argon `script.scr` + `scripts/render_storyboard.py` → `14` native `1280×720` `storyboard/kf_*.png` + `storyboard/storyboard_contact.png`, zero TTS/MP4 until Gate A contact-sheet approval).  
> **Standalone Contract:** 100% zero-text full-bleed `KF 01` visual hook, immediately followed by Level-1 / Level-2 Orientation (`KF 02–03` on real `build_level(1..2)`).  
> **Deliverables (Gate C):** `ep05_the_circles_1440p.mp4` · `ep05_the_circles_thumb.png` · `ep05_the_circles_contact.png`  
> **Parent Blueprint:** [`../OUTLINE_MASTER.md`](../OUTLINE_MASTER.md) · **Studio Rules:** [`../../STUDIO.md`](../../STUDIO.md) (Rules 1–12)

---

## 1. Intention & Story Goal

Follow the circles of the universal construction from two seeds to **`32,719` circles**: watch the classical **Flower of Life** assemble (`2/7 → 5/7 → 17/19` unit petals, stopping short by two missing outer petals per seed!) alongside a `30°`-rotated **`r = √3` Dual Flower (`16/19`)**, discover the **Universal `202`-Circle Rosette Law**, weave through the **`1,277`/`1,163` coaxial skeleton**, **`66` gold axis-tangent arches**, and **`18,000×` Origin `Q8` diamond**, and resolve **`38,049` exact kisses** crowned by **`8` external Descartes–Soddy `K₄` quads** (+ **`36` mixed Apollonian `K₄` quads**) and the **`6,100×` `X4` microscope**.

---

## 2. Act Structure & Timing Budget (`~4:00 / 240 s`)

| Act | Timing | Dur | Key Real Data Source | Render Mode |
| :---: | :---: | :---: | :--- | :--- |
| **1. Zero-Text Hook (`KF 01`) & L1/L2 Orientation (`KF 02–03`)** | `0:00–0:36` | `36 s` | Zero-text `6,100×` Soddy `X4` (`KF 01`); L1 `2/7` Vesica; L2 `6` unit circles (`5/7` Seed of Life), `18` tangencies, **`0` 3-kisses / 4-kisses** | `fabric_render.py` → `Explorer 2×` (`2.7/3.2 px`) |
| **2. Exact Flower of Life Reach (`r = 1` & Dual `r = √3`)** | `0:36–1:24` | `48 s` | Eisenstein lattice `P_{m,n} = (-1/2 + m + n/2, n·√3/2)`: `30` `r=1` circles (`7/7` Double Seed, **`17/19`** Flower, `(±2, ±√3/2)` gap, `4` isolated L2 corners `M8, L7, K6, V4`); **`16/19`** `r=√3` Dual Flower (`20` of `157`) | `Explorer 2×` (`l3_structures_sigs.npz`) |
| **3. Universal `202`-Circle Rosette Law** | `1:24–1:54` | `30 s` | Every one of all `203` L2 hubs hosts **exact `202` L3 circles** (`min = max = 202`), while line incidence varies (`Q8: 87, F: 109, B: 129, W: 181, L2: 186`) | `fabric_render.py` (`600×` `F` rosette) |
| **4. Coaxial Weave, `66` Arches & `18,000×` Origin Diamond** | `1:54–2:46` | `52 s` | `1,277` `x`-centered + `1,163` `y`-centered; `66` gold axis-tangent arches (`28 x + 38 y`); `Q8` `123× → 18,000×` (`L9104, L9266, L10509, L10658`, `0` stray circles inside `3×10⁻⁴`) | `fabric_render.py` (zero blur) |
| **5. `38,049` Kisses & Descartes–Soddy Quads** | `2:46–4:00` | `74 s` | `38,049` kisses (`7,877` circles; `C5/C6: 164`, `C2/C9: 160`; `0` Steiner rings); `8` ext + `36` mixed `K₄`; Seed `B` `[C12, C404, C816, C821]` 4-layer DAG; `73×` `X4↔B` corridor | `Explorer 2×` (4-layer DAG) + `fabric_render.py` |

---

## 3. Verified 14-Keyframe Storyboard Table (`KF 01`–`KF 14`)

| KF | Script Cue | Act | File | Verified Geometry & Composition |
| :-: | :--- | :-: | :--- | :--- |
| **01** | `HOOK_X4_SODDY_6100X` | 1 | `kf_01_hook_x4_6100x.png` | **100% Zero Text.** Full-bleed `6,100×` zero-blur Soddy kiss `X4` microscope (`x = √3 − 3/2 ≈ 0.2321`, `half_x = 0.0022`: `186l, 230c, 9,112` crossings, `34` golden) resolving `C12` (teal) ↔ `C404` (gold). |
| **02** | `L1_VESICA_TWO_SEVENTH` | 1 | `kf_02_l1_vesica_2_7.png` | Real `build_level(1)`: `6p, 1l, 2c`. Two unit circles (`( A B )`, `( B A )`) = **`2/7` Vesica Piscis** inside faint dashed Seed-of-Life target slots around `A`. |
| **03** | `L2_SEED_FIVE_SEVENTH` | 1 | `kf_03_l2_seed_5_7.png` | Real `build_level(2)`: `203p, 10l, 16c`. `6` unit circles = **`5/7` incomplete Seed of Life** around `A` and `B` (missing dashed coral slots at `I, H, R, P` = `(±1, ±√3/2)`), `18` tangencies (`4` ext, `14` int), **`0` 3-kisses / 4-kisses**. |
| **04** | `L3_FLOWER_OF_LIFE_17_19` | 2 | `kf_04_l3_flower_17_19.png` | Unit Eisenstein lattice `P_{m,n} = (-1/2 + m + n/2, n·√3/2)`: **`30` lattice `r = 1` circles** (of `167` total `r = 1`, `x ∈ [-4.5, +4.5]`) completing **`7/7` Double Seed (`10` circles, gold)** and **`17/19` Flower of Life** (`25/37` 3rd shell, `29/61` 4th shell). |
| **05** | `L3_MISSING_TWO_PETALS` | 2 | `kf_05_l3_missing_petals.png` | Zoomed Flower of Life around `A, B`: dashed coral rings mark **only `2` missing outer petals** per seed (`(-2.0, ±√3/2)` around `A`; `(+2.0, ±√3/2)` around `B`). Coral markers highlight the **`4` isolated L2 lattice corners `M8, L7, K6, V4`** (`(±3, ±3√3/2)`) with zero distance-`1` L2 neighbors (`34 − 4 = 30`). |
| **06** | `L3_DUAL_FLOWER_SQRT3` | 2 | `kf_06_l3_dual_flower.png` | `30°`-rotated **`r = √3` Dual Flower** centered on Vesica peaks `E, F`: **`20` lattice `r = √3` circles** (of `157` total `r = √3`) reaching **`16/19`** (3 outer petals missing per center at `(±1.5, ±2√3)` and `(0, ±5√3/2)`). |
| **07** | `ROSETTE_F_600X` | 3 | `kf_07_rosette_F_600x.png` | **`600×` zero-blur microscope at `F = (0, √3/2)`** (`half_x = 0.0225`: `227l, 452c` in shifted frame; `222l, 445c, 62,290` centered). Universal **`202`-Circle Rosette Law** (`min = max = 202` across all `203` L2 hubs; line incidence varies `Q8: 87, F: 109, B: 129, W: 181, L2: 186`). |
| **08** | `COAXIAL_WEAVE_66_ARCHES` | 4 | `kf_08_coaxial_weave_66.png` | Native C99 dual-hue orthogonal coaxial weave (`cy = √3/4, half_x = 0.96`): **`1,277` `x`-centered** (cyan) + **`1,163` `y`-centered** (magenta) + **`66` gold axis-tangent arches** (`28 x + 38 y`). |
| **09** | `Q8_HORN_ANGLES_123X` | 4 | `kf_09_q8_horns_123x.png` | **`123×` Origin `Q8 = (0, 0)` horn-angle wings** (`half_x = 0.11`): `12` `x`-tangent (gold) + `14` `y`-tangent (teal) + `14 x`-centered & `12 y`-centered coaxial circles (magenta); **`0` stray circles** within `0 < |d − r| < 3×10⁻⁴`. |
| **10** | `Q8_INNER_DIAMOND_18000X` | 4 | `kf_10_q8_diamond_18000x.png` | **`18,000×` Origin `Q8 = (0, 0)` inner diamond** (`half_x = 0.00075`: `100l, 210c`, `3,160` crossings / `19` golden in left-shifted frame; `3,417` / `21` centered) framed strictly by **`L9104, L9266, L10509, L10658`** (`x = ±1.3504×10⁻⁴, y = ±3.5721×10⁻⁴`). |
| **11** | `TANGENCY_HUBS_NETWORK` | 5 | `kf_11_tangency_hubs.png` | **`38,049` exact kisses** (`11,211` ext, `26,838` int, `7,877` connected circles) over dimmed C99 circle backdrop. Top hubs **`C5 (E)` & `C6 (F)` (`164` kisses)**, **`C2 (C)` & `C9 (D)` (`160`)**; max-`4`-bead annulus `C1931/C1929` (`60` pairs, **`0` closed Steiner rings**). |
| **12** | `DESCARTES_8_EXT_36_MIXED` | 5 | `kf_12_descartes_quads.png` | All **`8` external Descartes `K₄` quads** (gold Soddy cores on `A, B`; teal cores on `I, R, H, P`; cyan `r = √3` triplets) + outer enclosing `r = 2 + √3` arcs of the **`36` mixed Apollonian `K₄` quads** (`44` `K₄` clusters total); `r_in = 2 − √3 = tan 15°`. |
| **13** | `SEED_B_QUAD_DAG` | 5 | `kf_13_seed_b_dag.png` | **Seed `B` Quad `[C12, C404, C816, C821]` 4-Layer Recursive DAG**: magenta L1 Vesica, violet L2 ancestor DAG back to `A, B`, cyan `C12, C816, C821` + gold Soddy `C404`, centers `C, B, W2, B3`, mutual kiss points `T1–T6`, MathJax `2\sum k^2 = (\sum k)^2 = 16 + 8\sqrt{3}`. |
| **14** | `CORRIDOR_X4_TO_B_73X` | 5 | `kf_14_corridor_73x.png` | **`73×` `X4 ↔ B` wave corridor interferometer** (`cx = 0.366, half_x = 0.185`): zero-blur C99 full-density field linking Soddy kiss `X4` (`369` curves, gold) directly to Seed `B` (`331` curves, green). |

---

## 4. Verified Data Sources
- `runs/runpod_l3_waves/l3_tangency_networks_summary.json`
- `docsrc/_static/l3_fabric/l3_fabric_summary.json` & `l3_axis_deep_summary.json`
- `runs/l3_structures_sigs.npz` & `runs/l3_structures.json`
- `demos/export_l3_discoveries_svgs.py` & `demos/l3_axis_deep_dive.py`
- `docsrc/log/26.361-030000/index.rst` & `26.363-{03,05,07,08}0000/index.rst`
