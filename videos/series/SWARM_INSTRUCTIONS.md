# GEOMETOR Levels — `/swarm` Production Runbook (`ep02`–`ep09`)

This runbook coordinates an **8-episode parallel standalone anthology build** across `ep02_the_golden_galaxy` through `ep09_the_engine` (`ep01_from_two_points` is already built and verified as the canonical reference).

> **Swarm Trigger Rule:** Start your message with `/swarm` using one of the ready-to-paste prompts below. Workers never edit shared libraries (`common/`, `src/`, `demos/`, `docsrc/`, `EXPERT.md`).

---

## 1. Ready-to-Paste `/swarm` Prompts

### A. Gate A Launch Prompt (Storyboards, Natural Scripts & Keyframes — Zero TTS / Zero MP4)

```text
/swarm Execute Gate A in parallel for the 8 standalone GEOMETOR Levels episodes (ep02_the_golden_galaxy through ep09_the_engine) under /home/phi/PROJECTS/geometor/levels/videos/series/, strictly following videos/series/SWARM_INSTRUCTIONS.md, videos/series/OUTLINE_MASTER.md, and videos/STUDIO.md Rules 1–12.

Assign 8 episode builder workers (ep02-galaxy .. ep09-engine) on gemini-helium-high (workspace: "inherit", strict single-episode write boundary videos/series/ep0X_<slug>/ only, read-only on common/, src/, demos/, runs/) plus 1 visual-critic verifier on gemini-4-carbon-high (workspace: "inherit", read-only).

For each episode deliver ONLY Gate A artifacts:
1. Updated OUTLINE.md synced to exact verified numbers & keyframe IDs
2. Natural, plain-spoken Argon script.scr ([voice: voice_xdhacg1pn1cq | style: natural, calm, clear, and unhurried], zero opening bell, zero inside baseball)
3. scripts/render_storyboard.py -> 1280x720 storyboard/kf_*.png + storyboard/storyboard_contact.png (real constructions ONLY — zero Playskool cartoons, zero static PNG zooming, zero Gaussian blur, MathJax for algebra, upright sans-serif for point labels, ruff check --no-cache clean)

Hard episode-specific constraints:
- Every episode opens with a 100% ZERO-TEXT full-bleed KF 01 visual hook, followed immediately by real build_level(1..2) Level-2 Orientation (KF 02–03).
- ep02_the_golden_galaxy is STRICTLY 2D (ZERO arches anywhere — 3D unfilled arches live in ep03).
- ep03_the_golden_cathedral uses common/range_mandala_3d.py (ZERO arches in 2D; strictly unfilled fill=None 3D wireframe arches; universal 13.655° white tangent rooflines).
- ep04_the_regulars includes the Circumscribed One-Level Lag Theorem & Archimedes traps on C12/C15/C0.
- ep05_the_circles includes Exact Flower of Life Reach (7/7 Double Seed, 17/19 Unit Flower missing (-2, ±√3/2), 16/19 r=√3 Dual Flower on E, F).

visual-critic must inspect EVERY storyboard/storyboard_contact.png via read_file against STUDIO.md Rules 1–12 and log screenshots to the Swarm Overview UI timeline. Do NOT synthesize TTS or render MP4s yet.
```

### B. Gate B + C — Coordinator-Managed Render & Pod-to-YouTube Pipeline

> **Pipeline Ownership Rule:** **The main Coordinator — NOT the swarm — owns Gate B + C** (`studio speak`, `common/run_audio.py`, Runpod 32-vCPU rendering via `common/runpod_render.py`, direct pod-to-YouTube uploads with contact-sheet-only downloads, and `studio verify`). Swarm workers produce **Gate A ONLY** (`OUTLINE.md`, `script.scr`, `scripts/render_storyboard.py`, `storyboard/kf_*.png`, `storyboard/storyboard_contact.png`) and must never run Runpod, SSH, TTS, or FFmpeg MP4 encodes.

When the user approves Gate A, the Coordinator runs:
- Local/coordinated TTS (`studio speak --prefix <slug>_voice` + `common/run_audio.py`, `0` glitches, `1.5–5 kHz <= -110 dBFS`).
- Remote Runpod 32-vCPU closed-GOP per-act rendering (`segments/act_XX_1440p.mp4` + beat-synced `act_XX_contact_1440p.png`) under isolated `/workspace-global/levels_series/<ep_slug>/` prefixes, producing `<slug>_contact.png` and direct pod-to-YouTube publishing (`PLfJeqyhODE3s`, pulling only contact sheets back locally once pod-upload is enabled).

---

## 2. 9-Agent Swarm Roster & Write Boundaries

| Roster Name | Model | Workspace | Strict Write Boundary | Read-Only Shared Assets |
| :--- | :--- | :---: | :--- | :--- |
| `ep02-galaxy` | `gemini-helium-high` | `inherit` | `videos/series/ep02_the_golden_galaxy/` | `common/`, `src/`, `demos/`, `runs/`, `docsrc/_static/` |
| `ep03-cathedral` | `gemini-helium-high` | `inherit` | `videos/series/ep03_the_golden_cathedral/` | `common/`, `src/`, `demos/`, `runs/` |
| `ep04-regulars` | `gemini-helium-high` | `inherit` | `videos/series/ep04_the_regulars/` | `common/`, `src/`, `demos/`, `runs/` |
| `ep05-circles` | `gemini-helium-high` | `inherit` | `videos/series/ep05_the_circles/` | `common/`, `src/`, `demos/`, `runs/`, `docsrc/_static/` |
| `ep06-primes` | `gemini-helium-high` | `inherit` | `videos/series/ep06_the_prime_zoo/` | `common/`, `src/`, `demos/`, `runs/`, `docsrc/_static/` |
| `ep07-triads` | `gemini-helium-high` | `inherit` | `videos/series/ep07_the_triads/` | `common/`, `src/`, `runs/` |
| `ep08-dual` | `gemini-helium-high` | `inherit` | `videos/series/ep08_the_dual/` | `common/`, `src/`, `runs/` |
| `ep09-engine` | `gemini-helium-high` | `inherit` | `videos/series/ep09_the_engine/` | `common/`, `src/`, `runs/` |
| `visual-critic` | `gemini-4-carbon-high` | `inherit` | *Read-only* (board reviews + Swarm Overview timeline) | All `ep0X_*/storyboard/` & `ep0X_*/*_contact.png`, `STUDIO.md` |

> **Shared Module Rule:** Never modify `videos/series/common/*.py`, `src/`, `demos/`, `docsrc/`, `EXPERT.md`, or `ep01_from_two_points/` inside a worker turn. If a worker discovers a missing helper needed across episodes, post a concise request on the board for the coordinator instead of editing `common/` directly.

---

## 3. Shared Read-Only Engines (`videos/series/common/`)

| Module | Purpose |
| :--- | :--- |
| `explorer_render.py` | `2×` supersampled `LANCZOS` Explorer canvas, refined proportions (`PT_R_720 = 2.7`, `PT_RING_720 = 1.5`, `SEED_R_720 = 3.2`, `SEED_RING_720 = 1.6`, `SPARK_SCALE_DEFAULT = 0.30`), quiet dark-gray ghosts (`GRAY_LINE`, `GRAY_CIRC`, `VESICA_GHOST`), Layer-2 highlight collars (`cyan` lines, `magenta` radii), flush-left `draw_left_tally` / `draw_left_element_panel`, `draw_tv_overlay`, and native C99 `render_l3_structures_native`. |
| `fabric_render.py` | Zero-blur analytical float64 circle arcs, scale-adaptive `LL+LC+CC` intersections, batched sub-pixel starfield accumulator (`accum_intersections_ss`), jewel-tiny green seed pinpoints, polygon/Descartes overlay helpers, and `render_oort_cloud_frame` (`cache_l3_oort_cloud.npz`). |
| `range_mandala_3d.py` | Pure-2D non-sloshing range build (**ZERO arches in 2D**), two-stage Klein `D₂` reflection bloom (`y → −y`, `x → −x`), pixel-exact `90° → 24°` pinhole tilt, strictly unfilled (`fill = None`) wireframe arches, and exact `13.655°` (`α = arcsin(φ⁻³)`) white tangent rooflines + kiss pearls. |
| `mathjax_render.py` | `render_mathjax_rgba` (`ex`-calibrated `2×` supersampled RGBA with `.mathjax_cache/` and portable worker script resolution). **Use for ALL algebra; never for point identifiers.** |
| `series_common.py` | `worker_count(cap=64)` (`os.sched_getaffinity(0)`), `compute_act_beat_frames()`, `save_contact_sheet_from_frames(header_bar=True)`, `build_episode_master_contact_sheet()`. |
| `series_audio.py` & `run_audio.py` | Just-intonation frosted-quartz Crystal Singing Bowl profiles for all 9 slugs (`ep01_from_two_points` .. `ep09_the_engine`), TTS `sec/word` glitch guard, and `1.5–5 kHz` hiss audit (`≤ -110 dBFS`). |
| `runpod_render.py` | REST v2 Runpod 32-vCPU fleet harness with Global Volume `geometor-l3-archive` (`/workspace-global/levels_series/<ep_slug>/`), lean `core_v1.tar.zst`, US-West-first auto-fallback, and `stopAt` circuit breaker. |

---

## 4. Per-Worker Assignment Briefs (`ep02`–`ep09`)

1. **`ep02-galaxy` (`ep02_the_golden_galaxy/`):**
   - **Read:** `ep02_the_golden_galaxy/OUTLINE.md`, `runs/runpod_l3_waves/{summary_expanded,l3_derivative_sieve_summary}.json`, `docsrc/_static/l3_fabric/l3_fabric_summary.json`.
   - **Key Visual Rule:** **100% 2D — ZERO arches anywhere.**
   - **Beats:** Zero-text `KF 01` (`385×` `W` `291,561 → 3,675`) → `KF 02–03` L2 (`50` sections, `0` `LLL`) → `385×`/`2,250×` `~1%` bijection → `cache_golden_points.npz` (`46.53M`, `10.69M`, `122×` zoom, provenance, `6` scale families) → real L3 `352` Thales strip + real 3-ray pencil (`9,789,617` = `21.04%` peeled) → `LLL = 0` `√5`-free first births (`orbit 0 / L0`, `orbit 32 / L59`, `orbit 125 / L366`, non-sloshing 2D, alternating Gold/Amber).

2. **`ep03-cathedral` (`ep03_the_golden_cathedral/`):**
   - **Read:** `ep03_the_golden_cathedral/OUTLINE.md`, `runs/runpod_l3_waves/{progressive_ranges_summary,all_tangent_apexes_summary,l3_3d_aerial_nodes_summary,l3_twisted_star_k14_proofs}.json`.
   - **Key Visual Rule:** Uses `common/range_mandala_3d.py`: **zero arches in 2D**, **strictly unfilled (`fill = None`) wireframe arches in 3D**.
   - **Beats:** Zero-text `KF 01` (3D unfilled-arch glide) → `KF 02–03` L2 (`k_max = 3`, `0` ladders `k ≥ 4`) + `orbit 1143` zigzag (`18.64Q`, max `140`) vs. `5,647,366` ladders → `orbit_0000` `k = 6` warmup (2D → `D₂` `22`-curve Mandala → `90°→24°` tilt → `13.655°` roofs) → twin `k = 14` Lucas-29 wings (`orbit 3265`, `C29508`/`L5116` `k = 15` QED, `16,012` rays) → orthographic elevation & starburst fly-in of `5.65M` rooflines → `18,344` `φ`-stacked Aerial Crystal Nodes (`17`/`13`/`16`-ray).

3. **`ep04-regulars` (`ep04_the_regulars/`):**
   - **Read:** `ep04_the_regulars/OUTLINE.md`, `runs/runpod_l3_waves/{regular_polygons_all_levels_summary,l3_harmonics_towers_summary}.json`, `demos/export_l3_discoveries_svgs.py`.
   - **Key Visual Rule:** 4-layer recursive ancestor DAGs only — **zero synthetic `cos/sin` polygons**.
   - **Beats:** Zero-text `KF 01` (Archimedes trap + pentagram) → `KF 02–03` L1 `4` equilaterals & L2 `{3,4,6,12}` inscribed / **`0` pentagons / `0` circumscribed** → `96` axial pentagons, `4` giant decagons (`C619/620/1013/1242`), `58` octagons, Seed `A` pentagon on `C26`, `C13` `15`-gon, `C0` & `C239` `24`-gons → **Circumscribed One-Level Lag Theorem** (`{3:210, 4:66, 6:36, 12:14}` vs. `{5,8,10,15,24}=0`, origin envelopes `{3:5, 4:27, 6:5}`) → Archimedes inner/outer traps on `C12/C15` (`36` tangents) & `C0` (`16` tangents) → `37`-circle concentric towers on `A, B`.

4. **`ep05-circles` (`ep05_the_circles/`):**
   - **Read:** `ep05_the_circles/OUTLINE.md`, `runs/runpod_l3_waves/l3_tangency_networks_summary.json`, `docsrc/_static/l3_fabric/{l3_fabric_summary,l3_axis_deep_summary}.json`.
   - **Key Visual Rule:** Verify Eisenstein lattice circle IDs directly against `runs/l3_structures_sigs.npz` & `build_level(1..2)`.
   - **Beats:** Zero-text `KF 01` (`6,100×` Soddy `X4` microscope) → `KF 02–03` L1 `2/7` Vesica & L2 `6` unit circles (`5/7` Seed of Life, `18` tangencies, `0` 3-/4-kisses) → **Flower of Life Reach** (`30` `r=1` lattice circles: `7/7` Double Seed, **`17/19`** Flower missing `(-2, ±√3/2)` / `(+2, ±√3/2)` from isolated L2 corners, plus `30°`-rotated **`16/19`** `r=√3` Dual Flower on `E, F`) → Universal `202`-Circle Rosette Law (`600×` `F`) → `1,277`/`1,163` coaxial weave, `66` gold axis-tangent arches & `18,000×` `Q8` inner diamond → `38,049` kisses (`C5/C6: 164`, `0` Steiner rings), `8` ext + `36` mixed Descartes `K₄` quads, Seed `B` `[C12, C404, C816, C821]` DAG, & `73×` `X4 ↔ B` corridor.

5. **`ep06-primes` (`ep06_the_prime_zoo/`):**
   - **Read:** `ep06_the_prime_zoo/OUTLINE.md`, `runs/runpod_l3_waves/l3_prime_zoo_17gon_summary.json`, `docsrc/_static/l3_fabric/{l3_fabric_summary,l3_axis_deep_summary}.json`.
   - **Beats:** Zero-text `KF 01` (`√11` vs. `√5` dual-hue strata) → `KF 02–03` L0 `∅` → L1 `{3}` → L2 `{2,3,5,7,11,13}` (`0` `≥17`) → pure `ℚ(√3)` (`6,009`, `11.95%`) & `√11` (`17,627`) > `√5` (`13,274`) → **Compass-Only New-Prime Theorem** (`11` new primes, **`300` circles, `0` lines**), pure-compass `√6 − 3/2` (`36c, 0l`, `900×`), `y`-axis `√11·√3·√7` (`1,260×`), Orion's Belt `+1` flip (`1,125×`) → Gauss `17`-gon (`45` `√17` circles led by `C5259` `r=√34`, `52/54` `(1+√17)/2`, `0` `cos 2π/17`) → Bronze (`3,816`) > Silver (`2,535`), `6.04″` heptagon, `0.0048%` `π` circle (`r = 3.141743`).

6. **`ep07-triads` (`ep07_the_triads/`):**
   - **Read:** `ep07_the_triads/OUTLINE.md`, `runs/runpod_l3_waves/right_triangles_triples_summary.json`.
   - **Beats:** Zero-text `KF 01` (Thales web across `build_level(2)`) → `KF 02–03` L1 `4` `30-60-90` (`E-A-D`, `s=1/4`) & L2 `7,332` right triangles (`1,248` Thales, `6,084` free, `448` spreads) → classical `30-60-90`, `15-75-90`, `45-45-90` (`A-I4-U8`) → radical families (`A-D-B2`, `A-P-Q4`, `C-V-Y`, `E-C-N3`) → golden (`A-A7-S8`) & pentagon-half (`E-K4-V5`) → exact **`0` absences** in L2 & L3 line spreads for `(3,4,5)`, `(5,12,13)`, `(7,24,25)`, `(8,15,17)`, `17`-gon `1:4:√17`, Kepler `1:√φ:φ`.

7. **`ep08-dual` (`ep08_the_dual/`):**
   - **Read:** `ep08_the_dual/OUTLINE.md`, `runs/runpod_l3_waves/{l3_twisted_star_k14_proofs,l3_envelopes_duality_summary,l3_harmonics_towers_summary}.json`, `common/cache_polar_dual.npz`.
   - **Beats:** Zero-text `KF 01` (`17,474`-pt Radiolarian Mandala) → `KF 02–03` L2 `10` lines locked to `6` hex angles & `8`-dot polar dual → `150`-line `±7.761244°` Twisted Golden Star (`7.41M` = `15.913%`, `18.7×`, `51` L2 anchors) → `5` `D₆` stars (`850` lines = `47.27%`) & `10`-hub Super-Pencil Ring → live **Primal → Dual morph** (`A,B→X=±2`, `E,F→Y=±2/√3`, `V,W→Y=±2/√15`, `R=√3/4` `18` tangents → `r*≈2.309`, Vesica ellipse `24` tangents, `352` Thales strips) → `17,474`-pt Radiolarian Mandala + Spread-Star & Seed-`A` Comet duals + 4 organic morphology mechanisms + Dual Golden Ray Fans.

8. **`ep09-engine` (`ep09_the_engine/`):**
   - **Read:** `ep09_the_engine/OUTLINE.md`, `runs/runpod_l3_waves/summary_expanded.json`, `common/cache_l3_oort_cloud.npz`.
   - **Key Visual Rule:** **Zero cartoon funnels, zero code dumps, zero internal CLI flags on screen.**
   - **Beats:** Zero-text `KF 01` (live `orbit 3265` 1D carrier-line sweep) → `KF 02–03` L2 (`< 2 s`) vs. naive L3 wall (`~2.37B` slots, `~8,180 CPU-h`, `2 TB`) → Klein `D₂` mirror folding (`17,562 → 4,449`, `3.95×`) → 1D carrier-line pivot (`67,901` sorted crossings) → fast-to-exact verification on one real triple (`0` false positives, `240.7 CPU-h`, real MathJax radical) → `148 MB` pointer archive live reconstruction (`13,500×` smaller) → pullback across `30.36M` Oort cloud to Level-4 cliff (`~10¹⁸` crossings, `>91M`-unit circles).

---

## 5. Gate Checklists (`visual-critic` Sign-Off)

### Gate A (Required Before Any TTS / MP4)
- [ ] `ep0X_<slug>/OUTLINE.md` synced to exact verified numbers and keyframe IDs.
- [ ] `ep0X_<slug>/script.scr` uses `[voice: voice_xdhacg1pn1cq | style: natural, calm, clear, and unhurried]`, zero opening bell, plain spoken geometry, zero inside baseball.
- [ ] `ep0X_<slug>/scripts/render_storyboard.py` passes `ruff check --no-cache` and generates native `1280×720` `storyboard/kf_*.png` + `storyboard/storyboard_contact.png`.
- [ ] `KF 01` is **100% zero-text full-bleed** graphics.
- [ ] `KF 02–03` show real `build_level(1..2)` **Level-2 Orientation**.
- [ ] Bottom `18%` (`y > 590` at `720p` / `y > 1180` at `1440p`) clear of text/legends/bars.
- [ ] Flush-left HUD column (tally omitted on single-element inspections); zero repetition across title/subtitle/card.
- [ ] MathJax used for ALL algebra; upright sans-serif used for ALL point/element labels.
- [ ] Zero Playskool cartoons, zero Gaussian point blur, zero arches in `ep02`, unfilled `fill=None` arches in `ep03`.
- [ ] `visual-critic` inspected `storyboard_contact.png` via `read_file` and approved.

### Gate B + C (Production — Coordinator-Managed "Do It All on the Pod")
- [ ] Local `studio speak script.scr --prefix <slug>_voice` + `common/run_audio.py`: `0` TTS glitches, `1.5–5 kHz` hiss `≤ -110 dBFS`.
- [ ] Remote Runpod 32-vCPU render + lossless `M4A` stream-copy mux (`--res 1440p --promote`) via `common/runpod_render.py render --sync-audio --mirror <slug>_1440p.mp4 --pull youtube.json --pull <slug>_thumb.png --pull-sheet <slug>_contact.png` (never push `.wav`, never pull `1440p` `.mp4`).
- [ ] Coordinator visually inspects pulled `<slug>_contact.jpg` (`~2 MB`) and `<slug>_thumb.png` via `read_file`.
- [ ] Pod-direct gigabit YouTube publish via `common/runpod_render.py youtube-upload --ep <slug> --playlist PLfJeqyhODE3s --replace` (runs remote `ffprobe` closed-GOP `High@L5.1 / SAR 1:1 / bt709/tv / <= 2.05 s GOP / aac 48 kHz` verification + `80.7 MB/s` upload directly from the pod).
