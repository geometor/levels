# Episode 4 — The Regulars

> **Status:** **Gate A — Storyboard Ready** (`OUTLINE.md` + natural Argon `script.scr` + `scripts/render_storyboard.py` → `13` native `1280×720` `storyboard/kf_*.png` + `storyboard/storyboard_contact.png`, zero TTS/MP4 until Gate A contact-sheet approval).  
> **Standalone Contract:** 100% zero-text full-bleed `KF 01` visual hook, immediately followed by Level-1/Level-2 Orientation (`KF 02–03` on real `build_level(1..2)`).  
> **Deliverables (Gate C):** `ep04_the_regulars_1440p.mp4` · `ep04_the_regulars_thumb.png` · `ep04_the_regulars_contact.png`  
> **Parent Blueprint:** [`../OUTLINE_MASTER.md`](../OUTLINE_MASTER.md) · **Studio Rules:** [`../../STUDIO.md`](../../STUDIO.md) (Rules 1–12)

---

## 1. Intention & Story Goal

Level 3 breaks cleanly past the hexagonal ceiling of Levels 1 and 2 — awakening **`96` axial pentagons**, **`4` giant `r = 3` decagons**, **`58` octagon host circles**, Euclid's **`15`-gon**, and concentric **`24`-gons** — while proving **The Circumscribed One-Level Lag Theorem**: circumscribed tangent-line cages ALWAYS trail inscribed polygons by one full construction level, closing Archimedes' exact inner-and-outer `{3, 4, 6, 12}` traps on `C12`, `C15`, and `{3, 4, 6}` on Vesica `C0`, while forcing circumscribed pentagons to wait for Level 4.

---

## 2. Act Structure & Timing Budget (`~3:50 / 230 s`)

| Act | Timing | Dur | Key Real Data Source | Render Mode |
| :---: | :---: | :---: | :--- | :--- |
| **1. Zero-Text Hook (`KF 01`) & L1/L2 Orientation (`KF 02–03`)** | `0:00–0:35` | `35 s` | Zero-text Archimedes trap + pentagram + `24`-gons (`KF 01`); `build_level(1)` (`4` equilaterals); `build_level(2)` (`{3,4,6,12}` inscribed, `0` pentagons, `0` circumscribed) | `Explorer 2×` (`2.7/3.2 px`) + dimmed L3 fabric |
| **2. Inscribed Awakening (`{5, 8, 10, 15, 24}`)** | `0:35–1:48` | `73 s` | `runs/l3_structures_sigs.npz` & `demos/export_l3_discoveries_svgs.py`: `96` axial pentagons, `4` `r = 3` decagons (`C619, C620, C1013, C1242`), `C26` `5/10`-gon DAG, `C13` `15`-gon, `C0` & `C239` `24`-gons, `C1` `8`-gon (`58` octagon hosts) | `Explorer 2×` (4-layer ancestor DAGs) |
| **3. The Circumscribed One-Level Lag Theorem** | `1:48–2:38` | `50 s` | `Circumscribed(L2) = 0`; `Circumscribed(L3) = {3:210, 4:66, 6:36, 12:14}` vs. `{5,8,10,15,24} = 0`; unconstructed origin envelopes `{3:5, 4:27, 6:5}` | `Explorer 2×` (exact tangent lines) |
| **4. Archimedes Inner/Outer Traps (`C12, C15, C0`)** | `2:38–3:18` | `40 s` | `C12` & `C15` (`36` tangents each; `C635/C969` `36`, `C764/C1001` `32`, `C1103/C1381` `30`) and Vesica `C0` (`16` tangents, `{3,4,6}`) | `Explorer 2×` (exact tangent & chord lines) |
| **5. `37`-Circle Concentric Polygon Towers** | `3:18–3:50` | `32 s` | `l3_harmonics_towers_summary.json`: `13` centers led by Seeds `A, B` (`37` circles each, all `8` orders `{3,4,5,6,8,12,15,24}`), `E` (`33`, `8` orders), `F` (`33`, `7` orders) | `Explorer 2×` over dimmed L3 fabric |

---

## 3. Verified Numbers Ledger

- **Level 1 (`6` pts, `1` line, `2` circles):** `4` equilaterals — `ABF`, `AEB` (side `1`); `CEF` in `( A B )`, `DFE` in `( B A )` (side `√3`).
- **Level 2 (`203` pts, `10` lines, `16` circles):**
  - Inscribed host circles: **`{3: 36, 4: 16, 6: 14, 12: 2}`** (`( E A )` and `( F A )` host the `12`-gons); point-set totals **`{3: 564, 4: 26, 6: 15, 12: 2}`**.
  - `0` pentagons, octagons, decagons, or `15`-gons.
  - **Circumscribed regular polygons: `0` across every order `{3..24}`**.
- **Level 3 Inscribed (`240` core circles scanned in `regular_polygons_all_levels_summary.json`):** `{3: 240, 4: 229, 5: 42, 6: 25, 8: 58, 12: 6, 15: 10, 24: 8}`.
- **Level 3 Wider Axial Scan (`17,562` lines, `32,719` circles):** **`96` exact axial pentagons**, **`4` giant `r = 3` decagons** (`C619`, `C620`, `C1013`, `C1242`).
- **Key Verified Circle IDs (`runs/l3_structures_sigs.npz`):**
  - `C0`: `(-1/2, 0), r = 1` — `16` tangents (`{3, 4, 6}`), inscribed `{3, 4, 6, 8, 12, 24}` (`12` L3 lines, `13` L2 seeds).
  - `C1`: `(+1/2, 0), r = 1` — inscribed `{3, 4, 8}` (`58` octagon host circles in core `240`).
  - `C12`: `(-3/2, 0), r = √3` — `36` tangents (`{3, 4, 6, 12}`), inscribed `{3, 4, 5, 6, 8, 10, 12, 24}`.
  - `C13`: `(0, -√3/2), r = √3` — Euclid IV.16 **`15`-gon** + `{3, 4, 5, 6, 8, 12, 24}` (`8` L3 lines, `12` L2 seeds).
  - `C15`: `(+3/2, 0), r = √3` — twin of `C12`, `36` tangents (`{3, 4, 6, 12}`).
  - `C26`: `(-1/2, 0), r = √3` — `5`-gon (`3` L3 lines, `6` non-center L2 defining pts `B, F, K4, L4, E7, F7`, `10p/10l/16c` DAG) & `10`-gon (`5` minimal L3 cutting lines; prior SVG trace used `6`).
  - `C239`: `(-1/2, 0), r = 2 − √3` — concentric Soddy **`24`-gon** sharing the exact same `12` L3 diameters as `C0`.
  - `C619 / C620 / C1013 / C1242`: `(0, ∓3√3/2)` & `(0, ∓√3/2)`, `r = 3` — the `4` giant axial decagons.
  - Other heavy tangent traps: `C635/C969` (`(±3/2, 0), r = √3/2`, `36` tangents), `C764/C1001` (`(±3/2, 0), r = 3/2`, `32` tangents), `C1103/C1381` (`(0, ∓√3/2), r = √3/2`, `30` tangents).
- **Circumscribed One-Level Lag Theorem:**
  - `Circumscribed(L2)` = **`0`** across `{3..24}`.
  - `Circumscribed(L3)` = **`{3: 210, 4: 66, 6: 36, 12: 14}`**, and **`{5, 8, 10, 15, 24} = 0`** (core `240` scan already saturates `12: 14`, with `{3: 46, 4: 30, 6: 26, 12: 14}` and `{5, 8, 10, 15, 24} = 0`).
  - Unconstructed origin-centered envelopes (`R = |c|/hypot(a, b)`): **`{3: 5, 4: 27, 6: 5}`** and **`0`** for `{5, 8, 10, 12, 15, 18, 24}`. Top envelope `R = √3/4` carries `18` tangent lines (`{3, 6}`); `R = 1/4` and `R = 3/4` carry `14` lines each (`{3, 6}`).
- **Concentric Polygon Towers (`13` centers):** Seeds `A` & `B` hold **`37` host circles each** (all `8` orders `{3, 4, 5, 6, 8, 12, 15, 24}`); `E` holds `33` (`8` orders); `F` holds `33` (`7` orders `{3, 4, 5, 6, 8, 15, 24}`).

---

## 4. Final Keyframe Table (`KF 01`–`KF 13`, `1280×720`)

| KF | File | Cue | Act | Scene (Zero Synthetic `cos/sin` Polygons) |
| :---: | :--- | :--- | :---: | :--- |
| **01** | `kf_01_archimedes_pentagram_hook.png` | `HOOK_ARCHIMEDES_PENTAGRAM` | 1 | **100% ZERO-TEXT** full-bleed real `C12` Archimedes inner/outer `{3,4,6,12}` trap, `C0` `24`-gon filigree, and `C26` golden pentagram over dimmed live L3 fabric |
| **02** | `kf_02_l1_four_equilaterals.png` | `L1_FOUR_EQUILATERALS` | 1 | Real `build_level(1)` highlighting `ABF`, `AEB` (side `1`) and `CEF`, `DFE` (side `√3`) |
| **03** | `kf_03_l2_hex_ceiling_zero_circ.png` | `L2_HEX_CEILING` | 1 | Real `build_level(2)` highlighting `( E A )` & `( F A )` `12`-gons; inscribed `{3:36, 4:16, 6:14, 12:2}` vs `0` pentagons & `0` circumscribed |
| **04** | `kf_04_96_pentagons_4_decagons.png` | `L3_PENTAGONS_DECAGONS` | 2 | All `96` exact axial pentagons (gold) & `4` giant `r = 3` decagons (`C619, C620, C1013, C1242`, cyan) over dimmed L3 fabric |
| **05** | `kf_05_c26_pentagon_dag.png` | `C26_PENTAGON_DAG` | 2 | `C26` (`A`, `R = √3`) 4-layer ancestor DAG: `6` direct L2 pts + `3` minimal L3 cutting lines carving gold pentagon & amber pentagram |
| **06** | `kf_06_c13_pentadecagon_iv16.png` | `C13_PENTADECAGON` | 2 | `C13` (`E`, `R = √3`) 4-layer ancestor DAG: Euclid IV.16 `15`-gon (teal) with inscribed `3`-gon & `5`-gon (`8` L3 lines) |
| **07** | `kf_07_c0_c239_24gons.png` | `C0_C239_24GONS` | 2 | Concentric `24`-gons on `C0` (`R = 1`) & Soddy `C239` (`r = 2 − √3`) sharing `12` real L3 diameters & `13` L2 pts |
| **08** | `kf_08_c26_decagon_58_octagons.png` | `L3_DECAGON_OCTAGONS` | 2 | Real `C26` `10`-gon / `5`-gon (`5` minimal L3 lines) alongside `C1` (`B`, `R = 1`) inscribed `8`-gon (`58` octagon host circles) |
| **09** | `kf_09_lag_theorem_matrix.png` | `LAG_THEOREM_MATRIX` | 3 | Circumscribed One-Level Lag Theorem scorecard beside `C26` (inscribed `5`-gon vs. `0` circumscribed `5`-gons) |
| **10** | `kf_10_origin_envelopes.png` | `ORIGIN_ENVELOPES` | 3 | Unconstructed origin-centered tangent envelopes (`{3:5, 4:27, 6:5}`): `R = √3/4` (`18` lines), `R = 1/4` & `3/4` (`14` lines), plus real `4`-gon cage |
| **11** | `kf_11_archimedes_c12_c15.png` | `ARCHIMEDES_C12_C15` | 4 | Archimedes inner/outer `{3,4,6,12}` trap on `C12` (`(-3/2, 0), r = √3`) with all `36` real L3 tangent lines (twin `C15` noted) |
| **12** | `kf_12_archimedes_vesica_c0.png` | `ARCHIMEDES_VESICA_C0` | 4 | Vesica `C0` (`(-1/2, 0), r = 1`) inner/outer `{3,4,6}` trap with all `16` real L3 tangent lines |
| **13** | `kf_13_37_circle_towers.png` | `CONCENTRIC_TOWERS_AB` | 5 | `37` real concentric magenta circles on green Seeds `A` & `B` hosting all `8` orders `{3,4,5,6,8,12,15,24}` over dimmed L3 fabric |

---

## 5. Verified Data Sources
- `runs/runpod_l3_waves/regular_polygons_all_levels_summary.json`
- `runs/runpod_l3_waves/l3_harmonics_towers_summary.json`
- `runs/l3_structures_sigs.npz` & `runs/l3_structures.json`
- `demos/export_l3_discoveries_svgs.py`
- `docsrc/log/26.361-010000/index.rst` & `26.361-020000/index.rst`
