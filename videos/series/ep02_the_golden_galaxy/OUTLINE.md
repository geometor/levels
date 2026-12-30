# Episode 2 — The Golden Galaxy

> **Status:** **Gate A Ready** (`OUTLINE.md` + natural `script.scr` + single-process `scripts/render_storyboard.py` → 14 native `1280×720` keyframes `storyboard/kf_*.png` + `storyboard/storyboard_contact.png`).  
> **Standalone Contract:** **Strictly 2D — ZERO arches or semicircles anywhere.** Every viewer sees a 100% zero-text full-bleed `KF 01` visual hook, immediately followed by Level-2 Orientation (`KF 02–03` on real `build_level(2)`).  
> **Deliverables (Gate C):** `ep02_the_golden_galaxy_1440p.mp4` · `ep02_the_golden_galaxy_thumb.png` · `ep02_the_golden_galaxy_contact.png`  
> **Parent Blueprint:** [`../OUTLINE_MASTER.md`](../OUTLINE_MASTER.md) · **Studio Rules:** [`../../STUDIO.md`](../../STUDIO.md) (Rules 1–12)

---

## 1. Intention & Story Goal

Level 3 holds **`46,534,968` exact golden sections** connecting **`10,694,683` unique points** (`0.62%` of Level 3's `~1.72B` crossings, `0` false positives). Staying **100% in 2D** gives the Golden Galaxy room to breathe, filter, and break apart cleanly — first proving the `~1%` golden bijection against all crossings at super-hub `W = (0, +√15/2)`, then inspecting the `6` radical scale families and provenance breakdown, peeling away **`9,789,617` (`21.04%`)** derivative copies through real parallel Thales strips and concurrent three-ray pencils, and closing with the **`LLL = 0` `√5`-Free First-Birth Theorem**: **every true first birth of `φ` requires a circle.**

> **Hard Ep 2 Visual Boundary:** **NO 3D arches, NO semicircles on carrier lines.** Progressive golden sections appear strictly along the carrier line in alternating Gold `(255, 209, 102)` & Amber `(247, 138, 18)`. Unfilled 3D wireframe arches and `13.655°` rooflines live exclusively in Episode 3 (`ep03_the_golden_cathedral`).

---

## 2. Act Structure & Timing Budget (`~3:50 / 230 s`)

| Act | Timing | Dur | Key Real Data Source | Render Mode |
| :---: | :---: | :---: | :--- | :--- |
| **1. Zero-Text Hook (`KF 01`) & L2 Orientation (`KF 02–03`)** | `0:00–0:32` | `32 s` | Zero-text `385×` Super-Hub `W = (0, +√15/2)` (`291,561 → 3,675`); `build_level(2)` (`50` total / `34` explicit L2 golden sections, `k=2: 14, k=3: 10`, `26` `√5` pts, **`0` `LLL` sections**) | `fabric_render.py` → `Explorer 2×` (`2.7/3.2 px`) |
| **2. All Crossings vs. Golden (`~1%` Bijection)** | `0:32–1:12` | `40 s` | Super-Hub `W` at `385×` (`291,561 → 3,675 = 1.26%`) & `2,250×` (`29,292 → 313 = 1.07%`, `6,430` `deg ≥ 3` hubs) | `fabric_render.py` (zero Gaussian blur) |
| **3. The Golden Galaxy & Scale Families** | `1:12–2:00` | `48 s` | `cache_golden_points.npz` (`46,534,968` sections, `10,694,683` pts, `0` false positives), `122×` native zoom; provenance (`LLL 30,819,408` · `LLC 6,234,850` · `LCC 5,079,674` · `CCC 4,401,036`) & `6` radical scale families | Native HDR (`cache_golden_points.npz` + `orbit_*.npz`) |
| **4. Peeling Derivative Clones (`21.04%`)** | `2:00–2:42` | `42 s` | Real L3 strip from `352` parallel Thales strips (`5,519,106`) + real L3 concurrent 3-ray pencil (`4,270,511`) = **`9,789,617` (`21.04%`)** peeled | `Explorer 2×` (dark-gray context, zero arches) |
| **5. `LLL = 0` `√5`-Free First-Birth Theorem** | `2:42–3:50` | `68 s` | `12,974` `√5`-free lines, `24,033` `√5`-free circles → `576,830` pure circle-born births (`30,552` classes: `CCC 281,424`, `LCC 183,480`, `LLC 111,926`); real `orbit_0000` (`L0`), `orbit_0032` (`L59`), `orbit_0125` (`L366`) | `Explorer 2×` (non-sloshing 2D, zero arches) |

---

## 3. Verified 14-Keyframe Storyboard Table (`KF 01`..`KF 14`)

| KF | File | Act / Beat | Verified Exact Real Geometry & Figures |
| :---: | :--- | :--- | :--- |
| **01** | `kf_01_hook_w_385x_zero_text.png` | Act 1 · Zero-Text Hook | Full-bleed `385×` (`half_x = 0.035`) zero-blur Super-Hub `W = (0, +√15/2)`: `469` cyan lines + `776` magenta circles → `291,561` crisp L3 crossings lighting `3,675` golden points (`1.26%`) + `12` Twisted-Star rays. **ZERO text.** |
| **02** | `kf_02_l2_orientation_goldens.png` | Act 1 · L2 Orientation I | Real `build_level(2)` (`203` pts, `10` lines, `16` circles, `2.7/3.2 px` Explorer scale, dark-gray ghost). `50` L2 golden sections (`34` explicit on `[CE], [CF], [DE], [DF], [EF]`; `k=2: 14`, `k=3: 10`, `k_max = 3`), `26` `√5`-bearing points. Alternating Gold/Amber segments, **zero arches**. |
| **03** | `kf_03_l2_lines_alone_zero_lll.png` | Act 1 · L2 Orientation II | Same `build_level(2)` with all `16` circles hidden, leaving only the `10` hex-angle L2 lines (`0°, 30°, 60°, 90°, 120°, 150°`): **`0` `LLL` golden sections**. |
| **04** | `kf_04_w_385x_bijection.png` | Act 2 · `385×` Bijection | Pan-left `385×` (`half_x = 0.035`) view of `W = (0, +√15/2)` with upright sans-serif `W` label, MathJax coordinates, `291,561` crisp unique crossings vs. `3,675` exact golden-participating points (`1.26%`). |
| **05** | `kf_05_w_2250x_microscope.png` | Act 2 · `2,250×` Microscope | Zero-blur `2,250×` (`half_x = 0.006`) microscope at `W`: `212` cyan lines + `309` float64 magenta circles resolving `29,292` unique crossings, `6,430` `deg ≥ 3` multi-curve hubs (teal), and `313` golden points (`1.07%`). |
| **06** | `kf_06_golden_galaxy_full.png` | Act 3 · Golden Galaxy Field | Native HDR `cache_golden_points.npz` full field showing **`46,534,968` certified sections**, **`10,694,683` unique points** (`0.62%` of L3), **`0` false positives**. |
| **07** | `kf_07_golden_galaxy_122x_zoom.png` | Act 3 · `122×` Native Zoom | Exact-viewport `122×` native zoom (`half_x = 0.11`, zero bloom) into golden stars strung along real carrier lines around `W = (0, +√15/2)`. |
| **08** | `kf_08_provenance_scale_families.png` | Act 3 · Provenance & Scales | Real L3 dominant-hue composite colored across the **`6` radical scale families** (`ℚ·φⁿ`, `√3·ℚ·φⁿ`, `√2·ℚ·φⁿ`, `√6·ℚ·φⁿ`, `√5, √15·ℚ·φⁿ`, `√(7−3φ)·φⁿ`; led by `√3`: `363,530` ranges, `6.44%`), paired with provenance counts: `LLL 30,819,408` · `LLC 6,234,850` · `LCC 5,079,674` · `CCC 4,401,036`. |
| **09** | `kf_09_peel_thales_parallel_strip.png` | Act 4 · Real Thales Strip | One real L3 three-parallel strip from `orbit_0005` (`L12`): parallel lines **`L1044 · L617 · L519`** (`46.9493°`) cutting real transversals in exact golden ratio (Gold/Amber carrier segments, **zero arches**). `352` unique strips → **`5,519,106`** sections. |
| **10** | `kf_10_peel_concurrent_pencil.png` | Act 4 · Real 3-Ray Pencil | One real L3 concurrent three-ray pencil from `orbit_0001` (`L1`): rays **`L0 · L137 · L218`** meeting at Seed **`B = (+1/2, 0)`**, projecting golden ratios onto parallel transversals (Gold/Amber, **zero arches**). **`4,270,511`** sections; **`9,789,617` (`21.04%`)** total peeled. |
| **11** | `kf_11_rad5_free_pool_lll_zero.png` | Act 5 · `√5`-Free Pool | Native render of ONLY the **`12,974` `√5`-free lines** and **`24,033` `√5`-free circles** (`26` L2 `√5` points removed): **`LLL = 0`**, **`576,830`** circle-born births across `30,552` classes (`CCC 281,424` · `LCC 183,480` · `LLC 111,926`). |
| **12** | `kf_12_first_birth_ccc_orbit0000.png` | Act 5 · `CCC` First Birth | Real `orbit_0000` (`L0`, `y = 0`) cut by **`C24670 · C1114 · C1114`** at `x = −10.7141, −6.5781, +0.1140`. Alternating Gold/Amber segments, **zero arches**. |
| **13** | `kf_13_first_birth_chord_orbit0032.png` | Act 5 · Internal Chord Cut | Real `orbit_0032` (`L59`) cut by **`C12 · L13444 · C12`** at `(-1 - √5/2, -1/2 - √5/2)`, `(3/2 - √5, 2 - √5)`, `((√5-2)/2, (√5-1)/2)`. `17,674` internal chord sections (`325` classes; external `238,764`). **Zero arches.** |
| **14** | `kf_14_first_birth_l2_only_orbit0125.png` | Act 5 · All-L1/L2 Cutters | Real `orbit_0125` (`L366`) cut strictly by **`L0 · C4 · C4`** at `(-1.5, 0)`, `(-0.3484, -0.7639)`, `(+1.5150, -1.9999)` — `3,974` sections (`38` classes). Pure 2D close, handoff to Episode 3. |

---

## 4. Verified Data Sources

- `runs/runpod_l3_waves/summary_expanded.json` (`46,534,968` sections, `0` false positives)
- `runs/runpod_l3_waves/l3_derivative_sieve_summary.json` (provenance, Thales strips, concurrent pencil, `√5`-free first births, verified triples)
- `docsrc/_static/l3_fabric/l3_fabric_summary.json` (`W` at `385×` and `2,250×`)
- `docsrc/log/26.360-070000/index.rst` (`6` radical scale families across `5,647,366` progressive ranges)
- `runs/l3_structures.json` & `runs/l3_structures_sigs.npz` (`12,974` `√5`-free lines, `24,033` `√5`-free circles, exact line/circle equations)
- `runs/runpod_l3_waves/sections/orbit_*.npz` (`orbit_0000`, `orbit_0001`, `orbit_0005`, `orbit_0032`, `orbit_0125`)
- `videos/series/common/cache_golden_points.npz` (`3,439,040` `D₂`-canonical weighted golden entries)
