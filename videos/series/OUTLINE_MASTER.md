# GEOMETOR Levels — Master Series Outline & Verified Fact Ledger (`ep01`–`ep09`)

> **Architecture:** Strict **1-indexed 9-episode standalone anthology** (`ep01` = Episode 1 … `ep09` = Episode 9, zero `ep00` off-by-one). After watching Episode 1 (*Orientation*), a viewer can watch **any** episode standalone: every episode opens with a **100% zero-text full-bleed `KF 01` visual hook**, followed immediately by **Level-2 Orientation (`KF 02–03` on real `build_level(1..2)`)** showing how that topic appears in Level 2 — or doesn't exist yet.  
> **Write Boundary:** `videos/series/` (archival drafts under `videos/level3_{galaxy,hidden_gems,making_of}/` and `EXPERT.md` remain untouched).  
> **Swarm Runbook:** [`SWARM_INSTRUCTIONS.md`](SWARM_INSTRUCTIONS.md)

---

## 0. The Construction Fidelity Covenant ("No Playskool" Rule)

Every frame obeys the following hard rendering contract:

### 0.1 Real Constructions Only
1. **Every non-C99 geometric scene MUST render an actual exact construction** loaded directly from:
   - `build_level(0..2)` (exact SymPy `Point2D`, `Line2D`, `Circle`),
   - `runs/l3_structures_sigs.npz` & `runs/l3_structures.json`,
   - `runs/runpod_l3_waves/sections/orbit_*.npz`,
   - `runs/runpod_l3_waves/all_tangent_rays.npz`,
   - recursive 4-layer ancestor DAGs reusing `demos/export_l3_discoveries_svgs.py`, and
   - verified JSON proofs in `runs/runpod_l3_waves/`.
2. **Canonical `geometor.explorer` style** (`2×` supersampled `LANCZOS` vectors via `common/explorer_render.py`):
   - **Given seed points (`A, B`):** Green (`#5ed680`, jewel-tiny `1.35–1.6 px` pinpoints on wide field views).
   - **Constructed points:** White (`#f8f9fa`), each with a background-matching dark ring (`#05070c`).
   - **Lines:** Cyan (`#4cc9f0`), extending like rays in **both directions simultaneously** from `(P₁, P₂)` to the viewport edges.
   - **Circles:** Magenta (`#e879f9`), single-beat stroke starting at the **outer radius defining point `R`** sweeping **counter-clockwise (`+360°` Cartesian)** back to `R`.
   - **Highlights & Labels:** Layer-2 defining-segment collars (`cyan` for lines, `magenta` for circle radii) & back-rings strictly under Layer-3 curves and Layer-4 dark-moated points; Layer-5 haloed sans-serif labels in unoccupied sectors.
3. **Switch to native C99 HDR / analytical microscopes (`common/fabric_render.py`)** ONLY for Level-3 scale-up & filtered-strata views (`17,562` lines, `32,719` circles, `50,281` combined structures, `10,694,683` golden points, `17,474` polar-dual lines, `5,647,366` tangent rooflines, `cache_l3_oort_cloud.npz`, and algebraic/axis strata). **Zero Gaussian point blur; zero static PNG zooming.**
4. **All 12 Visual & Motion Design Laws (`videos/STUDIO.md`):** Zero repetition · Full-bleed zero-text `KF 01` · Bottom `18%` safe zone (`y ≤ 1180` on `1440p`) · TV-legible bold figures · Single flush-left column (omit tally on single-element inspection) · Zero inside baseball · Canonical Explorer grammar · Motion-coupled bars only · MathJax for all algebra / sans-serif for point labels · Refined point scale (`PT_R_720 = 2.7`, `SEED_R_720 = 3.2`, sparks `0.30`) · Mandatory L2 Orientation (`ep02`–`ep09`) · 2D Range → `D₂` Mandala → 3D Unfilled Arches & `13.655°` Rooflines (**ZERO arches in `ep02`; unfilled `fill=None` arches live in `ep03`**).

---

## 1. Master Verified Fact Inventory (Exact Source-Cited Ledger)

### Domain A — Universal Construction, Combinatorics & Oort-Cloud Reach (`L0 → L4`)
*Sources:* `build_level(0..2)`, `runs/l3_structures_sigs.npz`, `runs/runpod_l3_waves/summary_expanded.json`, `videos/series/common/cache_l3_oort_cloud.npz`.

| Level | Pairs `C(n,2)` | Lines | Circles | Unique Curves | Points / Crossings | Circle Bound & Total Point Reach |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **L0** | — | `0` | `0` | `0` | `2` seeds (`A, B`) | Point reach **`0.5`** (`(±1/2, 0)`) |
| **L1** | `1` | `1` | `2` (`r = 1.0`) | `3` | `6` (`A..F`) | Circle bound **`1.5`** · point reach **`1.5`** (`C, D = (±3/2, 0)`) |
| **L2** | `15` | `10` | `16` (`r ∈ [1, 3]`) | `26` | **`203`** | Circle bound **`4.5`** · point reach **`4.5`** (`C₃, D₃ = (±9/2, 0)`) |
| **L3** | `20,503` | **`17,562`** (`4,449` `D₂` orbits, `3.95×`) | **`32,719`** (`r ∈ [0.0237, 9.0]`) | **`50,281`** | `~2.37B` slots → **`~1.72B`** unique | Circle bound **`13.5`** (`\|x\| ≤ 13.5, \|y\| ≤ 10.7942`) · **total reach `30,358,813.74`** |
| **L4** | `C(~1.72B, 2)` | — | — | — | **`~10¹⁸`** | Circles built on L3's frontier exceed **`91M` units** |

- **Oort-Cloud Distant-Point Census (All `154,203,141` L3 Line Pairs, `cache_l3_oort_cloud.npz`):**
  `r > 13.5`: **`8,875,562`** · `r > 100`: **`1,180,450`** · `r > 1,000`: **`108,340`** · `r > 10,000`: **`9,300`** · `r > 100,000`: **`816`** · `r > 1,000,000`: **`80`** · `r > 5,000,000`: **`24`** · `r > 10,000,000`: **`8`** (`4` at **`21,458,282.76`** on `L3883 × L5678` + `D₂` twins; `4` at **`30,358,813.68`** on `L3883 × L9165` + `D₂` twins, `|det| = 1.121×10⁻⁷`, `Δθ = 0.02312″`).

### Domain B — The Golden Galaxy & First Births (`ep02`)
*Sources:* `runs/runpod_l3_waves/summary_expanded.json`, `l3_derivative_sieve_summary.json`, `docsrc/_static/l3_fabric/l3_fabric_summary.json`.

- **L2 Orientation:** `50` L2 golden sections (`k=2: 14`, `k=3: 10`, `k_max = 3`, `26` `√5` points), **`0` `LLL` sections**.
- **`~1%` Bijection at `W = (0, +√15/2)`:** `385×` (`half_x = 0.035`): `469l + 776c` → **`291,561` unique crossings**, **`3,675 / 3,675` golden (`1.26%`)**; `2,250×` (`half_x = 0.006`): `212l + 309c` → **`29,292` crossings**, `6,430` `deg ≥ 3` hubs, **`313` golden (`1.07%`)**.
- **Full L3 Golden Catalog:** **`46,534,968`** exact golden sections (`0` false positives, `240.7 CPU-h`), **`10,694,683`** unique golden points (`0.62%` of `~1.72B`). Provenance: `LLL 30,819,408` · `LLC 6,234,850` · `LCC 5,079,674` · `CCC 4,401,036`.
- **Derivative Sieve Peel:** **`9,789,617` (`21.04%`)** peeled via **`352` parallel Thales strips (`5,519,106`, `15,679×`)** + **concurrent 3-ray pencils (`4,270,511`)**.
- **`√5`-Free First Births (`LLL = 0`):** Excluding `26` L2 `√5` points (`12,974` lines, `24,033` circles) → **`LLL = 0`**, **`576,830` circle-born births (`30,552` classes)**: `CCC 281,424` (`orbit 0 / L0`, `C24670·C1114·C1114`) · `LCC 183,480` · `LLC 111,926`; internal chord cut `orbit 32 / L59` (`C12·L13444·C12`, `17,674`); L1/L2-only `orbit 125 / L366` (`L0·C4·C4`, `3,974`).

### Domain C — Monotonic Ladders, 3D Rooflines & Aerial Crystal Nodes (`ep03`)
*Sources:* `progressive_ranges_summary.json`, `all_tangent_apexes_summary.json`, `l3_3d_aerial_nodes_summary.json`, `l3_twisted_star_k14_proofs.json`.

- **Zigzags → Ladders:** `18,642,613,567,863,732` (`18.64Q`) chains (max `140`, `512` chains on `orbit 1143`) → **`5,647,366` unbranched monotonic ladders** (`0` branch vertices; `k=3: 4,341,890 … k=12: 268, k=13: 32, k=14: 4`).
- **Warmup (`orbit_0000` `k = 6`):** `[φ⁻⁵ … 1]` → `D₂` Mandala **`12` cyan lines, `10` magenta circles, `26` L2 anchors**.
- **Twin `k = 14` Wings (`orbit 3265`):** `y = ±√3/(2φ)`, `g₀ = φ⁻⁸`, `15` pts, exact span **Lucas `29`**, `16,012` rays (`P_∞` collects `192` each). **`k = 15` Obstruction QED:** `P₋₁` misses `C29508` by `8.71×10⁻⁵`; `P₁₅` misses `L5116` by `5.13×10⁻³`.
- **Universal 3D Tangent Rooflines:** `P_∞ = P₀ − (g₀·φ)·u`, **`α = arcsin(φ⁻³) ≈ 13.6546°`** (`tan α = 1/(2φ^(3/2))`, max err `3.50×10⁻¹²`), `3,932,707` apex bins (`V, W`: `2,544` rays each).
- **Aerial Crystal Nodes:** `798` (`k≥11`) × `11,666` (`k≥9`) → **`26,898` crossings → `18,344` nodes** (`z_max = 4.560052`). **`17`-ray** `(±0.5, ±√3, 0.343561)` over **`13`-ray** `(±0.5, ±√3, 0.212332)` (**`z₁₇/z₁₃ = φ`**), flanked by **`16`-ray** `(0, ±√15/2, 0.555893)` & `(±√5/2, 0, 0.555893)` (**`z₁₆/z₁₇ = φ`**).

### Domain D — Regular Polygons & The Circumscribed One-Level Lag Theorem (`ep04`)
*Sources:* `regular_polygons_all_levels_summary.json`, `l3_harmonics_towers_summary.json`, `runs/l3_structures_sigs.npz`, `demos/export_l3_discoveries_svgs.py`.

- **Inscribed by Level:** L1: `4` equilaterals (`ABF, AEB` side `1`; `CEF, DFE` side `√3`). L2: **`{3: 36, 4: 16, 6: 14, 12: 2}`** (`564, 26, 15, 2` point-sets; `0` pentagons/decagons). L3 (core `240` circles): `3:240, 4:229, 5:42, 6:25, 8:58, 12:6, 15:10, 24:8`; wider axial scan: **`96` axial pentagons**, **`4` giant `r=3` decagons (`C619, C620, C1013, C1242`)**, `C0` (`24`-gon, `12` L3 lines), `C13` (Euclid IV.16 `15`-gon + `3,5`, `8` L3 lines), `C26` (`10`-gon + `5`-gon, `6` L3 lines).
- **NEW — The Circumscribed One-Level Lag Theorem:**
  - **L2 (`10` lines, `16` circles):** **Circumscribed = `0` across every order (`{3..24}: 0`)!**
  - **L3 (`17,562` lines, `32,719` circles):** Inscribed awakens `{5, 8, 10, 15, 24}`, while **circumscribed tangent-line cages close strictly for `{3: 210, 4: 66, 6: 36, 12: 14}` — and `0` for `{5, 8, 10, 15, 24}`!** (Unconstructed origin-centered envelopes `R = |c|/hypot(a,b)` form only `{3: 5, 4: 27, 6: 5}` and `0` for `{5, 8, 10, 12, 15, 18, 24}`.)
  - **Mechanism:** Inscribed vertices need two Level-`k` curves crossing on a rim; circumscribed tangents connect defining points from Level `k−1`, so `Circumscribed(L3)` inherits `Inscribed(L2) = {3, 4, 6, 12}`.
  - **Archimedes Inner/Outer Traps:** **`C12` & `C15`** (`(±3/2, 0), r = √3`, **`36` tangents each**; also `C635/C969` `36`, `C764/C1001` `32`, `C1103/C1381` `30`) and Vesica **`C0`** (`(-1/2, 0), r = 1`, `16` tangents hosting `{3, 4, 6}`).
- **Concentric Towers:** `13` centers led by **Seeds `A, B` (`37` concentric circles each, all `8` orders `{3,4,5,6,8,12,15,24}`)**; `E, F` (`33` each).

### Domain E — Circles, Flower of Life Reach, Rosettes & Descartes Kisses (`ep05`)
*Sources:* `build_level(1..2)`, `runs/l3_structures_sigs.npz`, `l3_tangency_networks_summary.json`, `docsrc/_static/l3_fabric/l3_fabric_summary.json`, `l3_axis_deep_summary.json`.

- **NEW — Exact Flower of Life Reach (`P_{m,n} = (−1/2 + m + n/2, n·√3/2)`, `r = 1`):**
  - **L1 (`2` unit circles):** Vesica Piscis (**`2/7`** of Seed of Life).
  - **L2 (`6` unit circles):** **`5/7`** around `A` and `B` (**incomplete Seed of Life**; missing `(−1, ±√3/2)` around `A`, `(+1, ±√3/2)` around `B`).
  - **L3 (`30` Eisenstein `r = 1` circles out of `167` total `r = 1` circles, `x ∈ [−4.5, +4.5]`):** Completes **`7/7` Double Seed of Life** (`10` circles) and reaches **`17/19` of the classical 19-circle Flower of Life** (`25/37` 3rd shell, `29/61` 4th shell), missing **only two outer petals** around `A` at **`(−2.0, ±√3/2)`** (`(m,n)=(−2,1), (−1,−1)`) and `(+2.0, ±√3/2)` around `B` because `4` outer corner L2 lattice points (of `34`) have **no distance-`1` neighbor in L2** (only `√3` or `2`). Simultaneously, the `30°`-rotated **`r = √3` Dual Flower** reaches **`16/19`** around `E` and `F` (`20` lattice circles out of `157` `r = √3` circles).
- **Universal `202`-Circle Rosette Law:** Every single one of all **`203` L2 points** carries **exact `202` L3 circles** (`min = max = 202`); line incidence varies (`Q8: 87, F: 109, B: 129, W: 181, L2: 186`).
- **Coaxial & Origin Sanctum:** `1,277` `x`-centered + `1,163` `y`-centered circles; `66` gold axis-tangent arches (`28 x + 38 y`); `Q8 = (0,0)` `18,000×` inner diamond (`L9104, L9266, L10509, L10658`, zero stray circles inside `0 < |d−r| < 3×10⁻⁴`).
- **Tangencies & Descartes Quads:** **`38,049` exact kisses** (`11,211` ext, `26,838` int, `7,877` circles; `C5, C6`: `164`, `C2, C9`: `160`; `60` annulus pairs, max `4` beads, `0` closed Steiner rings); **`8` external Descartes `K₄` quads** (`[C12, C404, C816, C821]`, `r = √3` + `r = 2 − √3 = tan 15°`) + `36` mixed Apollonian `K₄` = `44` clusters; **`6,100×` `X4` microscope** (`C12 ↔ C404`, `9,112` crossings) & `73×` `X4 ↔ B` corridor.

### Domain F — Primes, Gauss `17`-gon & Spectrum (`ep06`)
*Sources:* `l3_prime_zoo_17gon_summary.json`, `l3_fabric_summary.json`, `l3_axis_deep_summary.json`.

- **Primes:** `L0: ∅ → L1: {3} → L2: {2,3,5,7,11,13}` → **`L3: +11` new primes `{17,19,23,29,31,37,41,43,47,67,73}` (`17` total)**.
- **Pure `ℚ(√3)` Backbone & `√11 > √5`:** `ℚ(√3)` = `6,009` (`2,244l + 3,765c`, `11.95%`); **`√11` (`17,627`: `6,158l + 11,469c`, `35.1%`) beats `√5` (`13,274`: `4,588l + 8,686c`, `26.4%`)**.
- **Compass-Only New-Prime Theorem:** All `11` new L3 primes have **`0` lines and `300` unique circles** (`19:113, 17:45, 31:34, 23:30, 37:18, 47:18, 43:12, 73:12, 29:6, 41:6, 67:6`).
- **Axis Collisions:** Pure-compass hub `x = √6 − 3/2` (`36c, 0l`, `900×`); `y`-axis `√11·√3·√7` triplet (`1,260×`, `51,602` crossings, `246` golden); Orion's Belt `+1` flip (`0.957 → 1.957`, `1,125×`).
- **Gauss `17`-gon & Spectrum:** `0` `√17` lines, **`45` exact `√17` circles** (`C5259`, `r = √34`), `389` nested `√17` structs, **`52/54` `(1+√17)/2`** (`0` `cos 2π/17`); Bronze (`3,816`) > Silver (`2,535`) in L2 & L3; `6.04″` heptagon (`51.426895°`); `0.0048%` `π` circle (`r = 3.141743`).

### Domain G — Right Triangles, Rational Spreads & Exact Zero Absences (`ep07`)
*Sources:* `right_triangles_triples_summary.json`, `docsrc/log/26.362-080000/index.rst`.

- **L1:** `4` Thales-inscribed `30°–60°–90°` (`E-A-D`, `s = 1/4`).
- **L2:** **`7,332` right triangles** (`1,248` Thales, `6,084` free, `448` spreads): `30-60-90` (`868`), `15-75-90` (`296`), `45-45-90` (`292`, `A-I4-U8`, `s=1/2`), Eisenstein `√3:2:√7` (`280`, `A-D-B2`, `s=3/7`), Bronze `2:3:√13` (`140`, `A-P-Q4`, `s=1/13`), Twisted-Hex `√3:√5:2√2` (`112`, `C-V-Y`, `s=3/8`), Cube-diag `1:√2:√3` (`E-C-N3`, `s=1/3`), Golden `1:2:√5` (`A-A7-S8`, `s=1/5`), Pentagon-half `1:φ:√(2+φ)` (`E-K4-V5`).
- **Exact ZERO Absences (L2 right triangles & all `17,562` L3 line spreads):** **`(3,4,5)`, `(5,12,13)`, `(7,24,25)`, `(8,15,17)`, `17`-gon `(1:4:√17)`, and Kepler `(1:√φ:φ)` = `0`**.

### Domain H — Spread Stars, Polar Duality & Living Morphology (`ep08`)
*Sources:* `l3_twisted_star_k14_proofs.json`, `l3_envelopes_duality_summary.json`, `docsrc/log/26.360-080000/index.rst`.

- **L2 Orientation:** `10` lines locked to `6` hex angles (`0..150°`, `0` twisted-star lines); dualize to **`8` lone dots** (`+ 2` axes → `∞`); `84` harmonic quadruples.
- **12-Fold Twisted Golden Star:** `θ* = arctan(1/(√3·φ³)) ≈ ±7.761244°`, **`150` lines** (`+75/−75`, `0.85%`, `r ≤ 2.477`) → **`7,405,244` (`15.913%`, `18.7×`)**; `51` L2 anchors led by `V, W` (`12` each).
- **Spread Stars & Super-Pencil Ring:** `5` `D₆` stars (`850` lines = `4.84%`, **`21,997,480` = `47.27%`**); `10`-hub ring (`V, W`: `2.171M` each + `8` L3 hubs).
- **Polar Duality (`P* = (−a/c, −b/c)`, `r* = 1/R`):** `17,474` lines (`88` origin → `∞`): `6,510` in, `4` on, `10,960` out, `4,278` radii. Tracks: `A,B → X=±2`, `E,F → Y=±2/√3`, `V,W → Y=±2/√15`; `R=√3/4` (`18` tangents → `r*≈2.309`), Vesica ellipse `(1,√3/2)` (`24` tangents → dual oval), `352` Thales strips → radial spokes. Cross-ratio invariance → Dual Golden Ray Fans.

### Domain I — The Engine & Level-4 Cliff (`ep09`)
*Sources:* `summary_expanded.json`, `src/geometor/levels/l3_fast_scan.py`.

- **L2 vs. L3 Naive:** L2 `< 2 s` vs. L3 `~2.37B` slots (`~8,180 CPU-h`, `2 TB` nested radicals).
- **Pipeline:** Klein `D₂` folding (`17,562 → 4,449`, `3.95×`) → 1D carrier-line pivot (`67,901` crossings on `orbit 3265`) → C99 screen → 60-digit check → `100%` exact SymPy `zero_test` (`0` false positives, `240.7 CPU-h`) → `148 MB` provenance pointers (`13,500×` smaller) → L4 cliff (`~10¹⁸`, `>91M` circles).

---

## 2. Locked 9-Episode Roster & 3-Gate Runpod Workflow

- **Gate A — Storyboard, Script & Keyframes (Zero TTS / Zero MP4):** `OUTLINE.md` + natural Argon `script.scr` + `scripts/render_storyboard.py` → `1280×720` `storyboard/kf_*.png` + `storyboard/storyboard_contact.png` (`ruff` clean, visually reviewed via `read_file`).
- **Gate B — Voice Timing & Dev Runs:** Local `studio speak --prefix <slug>_voice` + `common/run_audio.py` (`0` glitches, `1.5–5 kHz` hiss `≤ -110 dBFS`) + targeted `--only-acts` dev runs on hot Runpod 32-vCPU pods.
- **Gate C — Parallel 32-vCPU Runpod `1440p` Masters:** Closed-GOP per-act segments (`segments/act_XX_1440p.mp4` + beat-synced `act_XX_contact_1440p.png`) via `common/runpod_render.py` → lossless local `--mux-only --promote` → mandatory `<slug>_contact.png` beat sheet → `studio verify` (`all_valid: true`) → unlisted upload to `PLfJeqyhODE3s`.

| Ep | Folder & Blueprint | Title | Rule / Focus | Status |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `ep01_from_two_points/OUTLINE.md` | **From Two Points to Level 3** | Universal Orientation · `1.747B` Split · `30.36M` Sky-Map | **PUBLIC** · https://youtu.be/tMXXV2Hq9a0 (`v5`, `316.02 MB`) |
| **2** | [`ep02_the_golden_galaxy/OUTLINE.md`](ep02_the_golden_galaxy/OUTLINE.md) | **The Golden Galaxy** | **Strictly 2D (ZERO arches)** · Sieve · `LLL = 0` | **PUBLIC** · https://youtu.be/GdfwT0Qh2Fk (`v1`, `374.67 MB`) |
| **3** | [`ep03_the_golden_cathedral/OUTLINE.md`](ep03_the_golden_cathedral/OUTLINE.md) | **The Golden Cathedral** | `D₂` Mandalas · **Unfilled 3D Arches** · Aerial Nodes | **PUBLIC** · https://youtu.be/8qdNG-fvBXA (`v1`, `335.80 MB`) |
| **4** | [`ep04_the_regulars/OUTLINE.md`](ep04_the_regulars/OUTLINE.md) | **The Regulars** | Inscribed vs. **Circumscribed One-Level Lag** | **PUBLIC** · https://youtu.be/0rfzup4RsGQ (`v1`, `260.87 MB`) |
| **5** | [`ep05_the_circles/OUTLINE.md`](ep05_the_circles/OUTLINE.md) | **The Circles** | **Flower of Life `17/19` & `16/19`** · Descartes `K₄` | **PUBLIC** · https://youtu.be/c5aJBbPZwvY (`v1`, `495.01 MB`) |
| **6** | [`ep06_the_prime_zoo/OUTLINE.md`](ep06_the_prime_zoo/OUTLINE.md) | **The Prime Zoo** | Compass-Only Primes (`300c, 0l`) · Gauss `17`-gon | **PUBLIC** · https://youtu.be/San5XPFwtxU (`v1`, `468.23 MB`) |
| **7** | [`ep07_the_triads/OUTLINE.md`](ep07_the_triads/OUTLINE.md) | **The Triads** | Right Triangles · `448` Spreads · Exact Zeros | **PUBLIC** · https://youtu.be/wQHhMbAvK1I (`v1`, `219.21 MB`) |
| **8** | [`ep08_the_dual/OUTLINE.md`](ep08_the_dual/OUTLINE.md) | **The Dual** | Twisted Star · Polar Dual · Living Morphology | **PUBLIC** · https://youtu.be/2zP2lveorYk (`v1`, `432.89 MB`) |
| **9** | [`ep09_the_engine/OUTLINE.md`](ep09_the_engine/OUTLINE.md) | **The Engine** | Exact Symbolic Discovery · Level-4 Cliff | **PUBLIC** · https://youtu.be/eB-FiSEueWs (`v1`, `356.86 MB`) |
