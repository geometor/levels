# Episode 3 — The Golden Cathedral

> **Status:** **Gate A Complete — Ready for Visual Critic** (`OUTLINE.md` + natural Argon `script.scr` + single-process `scripts/render_storyboard.py` → 14 native `1280×720` `storyboard/kf_*.png` + `storyboard/storyboard_contact.png`; zero TTS/MP4 until Gate A approval).  
> **Standalone Contract:** 100% zero-text full-bleed `KF 01` visual hook, immediately followed by Level-2 Orientation (`KF 02–03` on real `build_level(2)`).  
> **Deliverables (Gate C):** `ep03_the_golden_cathedral_1440p.mp4` · `ep03_the_golden_cathedral_thumb.png` · `ep03_the_golden_cathedral_contact.png`  
> **Parent Blueprint:** [`../OUTLINE_MASTER.md`](../OUTLINE_MASTER.md) · **Studio Rules:** [`../../STUDIO.md`](../../STUDIO.md) (Rules 1–12)

---

## 1. Intention & Story Goal

Filtering **`18,642,613,567,863,732` (`18.64Q`)** chaotic zigzag chains down to monotonic one-direction progressions reveals **`5,647,366` unbranched golden ladders** (`0` branch vertices) led by the twin **`k = 14` Lucas-29 wings** (`orbit 3265`). Teach the geometry cleanly in 2D first via `orbit_0000` (`k = 6`), bloom its two-stage Klein `D₂` Mandala, tilt pixel-exact into 3D with **strictly unfilled (`fill = None`)** wireframe arches, and discover the universal **`13.655°` (`α = arcsin(φ⁻³) ≈ 13.6546°`)** roofline law whose rays meet mid-air in **`18,344` `φ`-stacked aerial crystal nodes**.

> **Mandatory Choreography Rule (`common/range_mandala_3d.py`):** **ZERO arches in 2D.** Show progressive sections along the carrier line in alternating Gold `(255, 209, 102)` & Amber `(247, 138, 18)`. Lift **strictly unfilled (`fill = None`)** wireframe arches only after tilting `el: 90° → 24°`, so 100% of the cyan/magenta Mandala floor stays visible beneath every arch.

---

## 2. Act Structure & Timing Budget (`~4:05 / 245 s`)

| Act | Timing | Dur | Key Real Data Source | Render Mode |
| :---: | :---: | :---: | :--- | :--- |
| **1. Zero-Text Hook (`KF 01`), L2 Orientation (`KF 02–03`) & `18.64Q → 5.65M`** | `0:00–0:42` | `42 s` | Zero-text 3D unfilled-arch glide (`KF 01`); `build_level(2)` (`k_max = 3`, `0` `k≥4` ladders); `orbit 1143` zigzag (`140`) vs. monotonic | `Explorer 2×` + `range_mandala_3d.py` |
| **2. Warmup: `orbit_0000` `k = 6` → `D₂` Mandala → 3D** | `0:42–1:32` | `50 s` | `orbit_0000` (`[φ⁻⁵ … 1]`): 3-phase non-sloshing 2D build → 2-stage `D₂` bloom (`12L, 10C, 26` anchors) → `90°→24°` tilt, unfilled arches, `13.655°` roofs | `common/range_mandala_3d.py` |
| **3. Twin `k = 14` Lucas-29 Wings (`orbit 3265`)** | `1:32–2:26` | `54 s` | `orbit 3265` (`y = ±√3/(2φ)`, `g₀ = φ⁻⁸`): `15` pts, Lucas `29`, `C29508`/`L5116` `k = 15` obstruction QED, unfilled twin V-gable + `16,012` unique orbit rays | `range_mandala_3d.py` + 3D |
| **4. The `5.65M` Roofline Sky** | `2:26–3:10` | `44 s` | `all_tangent_rays.npz` (`1,548,045` unique / `5,647,366` expanded; `3,932,707` apex bins; `V, W` `2,544` rays each) | Dead-on ortho elevation + 3D fly-in |
| **5. `18,344` `φ`-Stacked Aerial Crystal Nodes** | `3:10–4:05` | `55 s` | `798` (`k≥11`) × `11,666` (`k≥9`) rays → `26,898` crossings, `z_max = 4.560052`: `17`-ray / `13`-ray / `16`-ray `φ` stack | Native 3D Vector |

---

## 3. Final Verified Keyframe Table (`KF 01`–`KF 14`)

| KF | Script Cue | File | Scene & Verified Exact Numbers (Provenance Kept Here Only; Rule 6 Clean On Screen) |
| :---: | :--- | :--- | :--- |
| **01** | `HOOK_GLIDE` | `kf_01_hook_glide.png` | **100% Zero-Text** full-bleed 3D glide along unfilled golden/amber wireframe arches & `13.655°` white tangent rooflines aiming toward a glowing aerial crystal node. |
| **02** | `L2_ORIENTATION` | `kf_02_l2_orientation.png` | Real `build_level(2)` (`203` pts, `10` lines, `16` circles): real `k = 3` range `(I5, K4, C, E)` on `[ C E ]`; exact counts `k=2: 14`, `k=3: 10`, **`0` ladders `k ≥ 4`**, **`0` mid-air roofline towers**. |
| **03** | `FILTER_ZIGZAG_VS_MONO` | `kf_03_filter_zigzag_vs_mono.png` | Real `orbit_1143` (`y = −√15/2`, through `V`, degree `1,348` at `V`) chaotic zigzag leaps (**`18,642,613,567,863,732` / `18.64Q`** chains, `512` max of length **`140`**) contrasted with one unbranched monotonic ladder (**`5,647,366`** ladders, `0` branch vertices; `k=13: 32`, `k=14: 4`). |
| **04** | `WARMUP_2D_BUILD` | `kf_04_warmup_2d_build.png` | `orbit_0000` `k = 6` (`[φ⁻⁵ … 1]`): pure 2D non-sloshing build `P₀ → P₆` (**ZERO arches**), refined `2.7/3.2 px` Explorer points, dark-gray ghost, alternating Gold/Amber segments, cyan rays / magenta CCW circles. |
| **05** | `WARMUP_TRIPLE_SPOTLIGHT` | `kf_05_warmup_triple_spotlight.png` | `orbit_0000` `k = 6`: locked steady triple spotlight across overlapping golden triples `(P_m · P_{m+1} · P_{m+2})` (`5` overlapping triples). |
| **06** | `WARMUP_D2_MANDALA` | `kf_06_warmup_d2_mandala.png` | `orbit_0000` `k = 6`: two-stage Klein `D₂` reflection bloom (`y → −y`, then `x → −x`) unveiling **`22` curves (`12` cyan lines, `10` magenta circles, `26` L2 anchors)** + mirrored twin `k = 6` wing. |
| **07** | `WARMUP_3D_UNFILLED_ROOF` | `kf_07_warmup_3d_unfilled_roof.png` | `orbit_0000` `k = 6`: pixel-exact `90° → 24°` tilt lifting **strictly unfilled (`fill = None`)** wireframe arches and striking `α = arcsin(φ⁻³) ≈ 13.6546°` (`tan α = 1/(2φ^(3/2))`, max err `3.50×10⁻¹²`) white straight tangent rooflines & kiss pearls from `±P_∞`. |
| **08** | `K14_2D_BUILD` | `kf_08_k14_2d_build.png` | `orbit_3265` `k = 14` (`y = √3/(2φ)`, `g₀ = φ⁻⁸`): **`15` exact points** (`x ∈ [0.225425, 29.225425]`), exact span = **Lucas `29`** (`2, 1, 3, 4, 7, 11, 18, 29`), shared L2 hubs `D (4), M (3), F, L8, R, P8, P, J, B3`; includes real 2D vector magnification strip of `P₀ … P₉` (**ZERO arches**). |
| **09** | `K14_OBSTRUCTION_QED` | `kf_09_k14_obstruction_qed.png` | Exact `k = 15` obstruction QED: `P₋₁` (`x = 0.212269`) missing closest circle **`C29508`** by **`8.71×10⁻⁵`**, and `P₁₅` (`x = 47.169697`) missing closest line **`L5116`** by **`5.13×10⁻³`**. |
| **10** | `K14_3D_VGABLE` | `kf_10_k14_3d_vgable.png` | Unfilled 3D twin `k = 14` V-gable arches (`56` cyan Mandala lines, `0` circles, `50` anchors, `4` wings) + `13.655°` white spines + all **`16,012` unique orbit rays** (`32,024` expanded; `P_∞(k=14)` collects `192` rays each). |
| **11** | `SKY_ORTHO_ELEVATION` | `kf_11_sky_ortho_elevation.png` | Dead-on orthographic `(x, z)` elevation across all **`5,647,366` spines** (`1,548,045` unique `mult`-weighted rays in `all_tangent_rays.npz`; `3,932,707` apex bins) revealing the universal `13.655°` roofline envelope. |
| **12** | `SKY_STARBURST_FLYIN` | `kf_12_sky_starburst_flyin.png` | 3D perspective fly-in down the converging roof corridors into center: `V, W = (0, ±√15/2)` collect **`2,544`** rays each, `(±2.4271, ±0.5352)` **`2,264`**, `(±0.9271, ±1.4013)` **`2,102`**. |
| **13** | `AERIAL_NODES_FIELD` | `kf_13_aerial_nodes_field.png` | Real `k≥11` (`798` rays) × `k≥9` (`11,666` rays) mid-air tower convergence: **`26,898` crossings** → **`18,344` aerial crystal nodes** soaring to **`z_max = 4.560052`** above the L2 Vesica floor. |
| **14** | `AERIAL_PHI_STACK` | `kf_14_aerial_phi_stack.png` | Hero closeup on the `φ`-stacked crystal triad: **`17`-ray crown** `(0.5, √3, 0.343561)` directly over **`13`-ray node** `(0.5, √3, 0.212332)` (**`z₁₇/z₁₃ = exact φ`**), flanked by **`16`-ray nodes** `(0, √15/2, 0.555893)` and `(√5/2, 0, 0.555893)` (**`z₁₆/z₁₇ = exact φ`**). |

---

## 4. Verified Data Sources
- `runs/runpod_l3_waves/summary_expanded.json` (`18,642,613,567,863,732` chains, `global_max_chain = 140`, `orbit_1143`)
- `runs/runpod_l3_waves/progressive_ranges_summary.json` (`5,647,366` ladders, `0` branch vertices, `k=3..14` histogram)
- `runs/runpod_l3_waves/all_tangent_apexes_summary.json` (`3,932,707` apex bins, `α = 13.654585°`, `max err 3.50×10⁻¹²`, hub counts)
- `runs/runpod_l3_waves/l3_3d_aerial_nodes_summary.json` (`798 × 11,666 → 26,898 → 18,344` nodes, `z_max = 4.560052`, `17/13/16` stack)
- `runs/runpod_l3_waves/l3_twisted_star_k14_proofs.json` (`orbit_3265`, `15` pts, span `29`, `C29508` `8.71×10⁻⁵`, `L5116` `5.13×10⁻³`, shared L2 hubs)
- `runs/runpod_l3_waves/all_tangent_rays.npz` (`1,548,045` unique rays, `mult` sum `5,647,366`; `16,012` unique for `orbit 3265`)
- `videos/series/common/range_mandala_3d.py`
