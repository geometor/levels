# GEOMETOR Levels — Master Series Bible (`videos/series/`, `ep01`–`ep09`)

A cohesive **9-episode 1-indexed standalone documentary anthology** (`2560×1440 @ 30.00 fps`, `h264 High@L5.1 / yuv420p`, `SAR 1:1`, `bt709/tv`, closed `2.0 s` GOP, `aac 48 kHz stereo 192k`, zero `noise=` grain, **zero PNG scaling**) charting Joel David Hamkins's iterative Euclidean levels hierarchy from two green seed points (`A, B`) through Level 3 (`~1.72B` intersections, `46,534,968` golden sections, `0` false positives) — rendered in crisp `2×` supersampled Explorer style and native exact-viewport HDR light fields.

> **Public Series Playlist & Archival Drafts (9/9 LIVE):** The public playlist [`PLfJeqyhODE3s`](https://www.youtube.com/playlist?list=PLfJeqyhODE3s) now presents **all 9 episodes live `PUBLIC`** (`Ep 1`–`Ep 9`, positions `0`–`8`, all `processed` / `succeeded` with unified bar-free thumbnails): **Ep 1** [`tMXXV2Hq9a0`](https://youtu.be/tMXXV2Hq9a0) · **Ep 2** [`GdfwT0Qh2Fk`](https://youtu.be/GdfwT0Qh2Fk) · **Ep 3** [`8qdNG-fvBXA`](https://youtu.be/8qdNG-fvBXA) · **Ep 4** [`0rfzup4RsGQ`](https://youtu.be/0rfzup4RsGQ) · **Ep 5** [`c5aJBbPZwvY`](https://youtu.be/c5aJBbPZwvY) · **Ep 6** [`San5XPFwtxU`](https://youtu.be/San5XPFwtxU) · **Ep 7** [`wQHhMbAvK1I`](https://youtu.be/wQHhMbAvK1I) · **Ep 8** [`2zP2lveorYk`](https://youtu.be/2zP2lveorYk) · **Ep 9** [`eB-FiSEueWs`](https://youtu.be/eB-FiSEueWs). Earlier preliminary trilogy uploads (`ZgtCKQkibeA`, `eXcjiFD0tf0`, `jJ5yW7wWYQY` under `videos/level3_{galaxy,hidden_gems,making_of}/`) and superseded `ep01` drafts (`nwQPsvmuB0o`, `rZgF5859tXM`, `658e9jUle1I`) have been removed from `PLfJeqyhODE3s` and set to **unlisted**.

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

| Ep | Folder | Title | Runtime / Frames | `1440p` Master / Thumb | Key Highlight | Status / YouTube (`PLfJeqyhODE3s`) |
| :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| **1** | `ep01_from_two_points/` | **From Two Points to Level 3** | **`5:26.2`** (`9,785f`) | `316.02 MB` / `1,937.5 KB` | 9-beat alien hook · `1.747B` elemental split · `13.5` vs `30.36M` log sky-map | **PUBLIC** · https://youtu.be/tMXXV2Hq9a0 (`v5`, pos `0`) |
| **2** | `ep02_the_golden_galaxy/` | **The Golden Galaxy** | **`5:22.7`** (`9,680f`) | `374.67 MB` / `1,838.2 KB` | **Strictly 2D (ZERO arches)** · `~1%` bijection · Sieve `21.04%` · `LLL = 0` | **PUBLIC** · https://youtu.be/GdfwT0Qh2Fk (`v1`, pos `1`) |
| **3** | `ep03_the_golden_cathedral/` | **The Golden Cathedral** | **`5:29.0`** (`9,871f`) | `335.80 MB` / `1,141.8 KB` | `orbit_0000` `k=6` → `D₂` Mandala → **unfilled 3D arches** · twin `k=14` · `18,344` aerial nodes | **PUBLIC** · https://youtu.be/8qdNG-fvBXA (`v1`, pos `2`) |
| **4** | `ep04_the_regulars/` | **The Regulars** | **`5:09.0`** (`9,269f`) | `260.87 MB` / `1,643.9 KB` | Inscribed `{5,8,10,15,24}` · **Circumscribed One-Level Lag** · `C12/C0` traps · `37`-circle towers | **PUBLIC** · https://youtu.be/0rfzup4RsGQ (`v1`, pos `3`) |
| **5** | `ep05_the_circles/` | **The Circles** | **`5:53.3`** (`10,599f`) | `495.01 MB` / `953.8 KB` | **Flower of Life `17/19` & Dual `16/19`** · `202`-circle rosettes · `18,000×` `Q8` · Descartes `K₄` | **PUBLIC** · https://youtu.be/c5aJBbPZwvY (`v1`, pos `4`) |
| **6** | `ep06_the_prime_zoo/` | **The Prime Zoo** | **`5:28.4`** (`9,853f`) | `468.23 MB` / `772.4 KB` | `√11 > √5` · **Compass-Only New-Prime Theorem (`300c, 0l`)** · Gauss `17`-gon · Bronze > Silver | **PUBLIC** · https://youtu.be/San5XPFwtxU (`v1`, pos `5`) |
| **7** | `ep07_the_triads/` | **The Triads** | **`5:39.7`** (`10,190f`) | `219.21 MB` / `796.6 KB` | L1 `4` & L2 `7,332` right triangles (`448` spreads) · `(3,4,5)` & Kepler `= 0` | **PUBLIC** · https://youtu.be/wQHhMbAvK1I (`v1`, pos `6`) |
| **8** | `ep08_the_dual/` | **The Dual** | **`5:49.6`** (`10,487f`) | `432.89 MB` / `438.3 KB` | `150`-line Twisted Star (`18.7×`) · Primal → Dual morph · `17,474`-pt Radiolarian Mandala | **PUBLIC** · https://youtu.be/2zP2lveorYk (`v1`, pos `7`) |
| **9** | `ep09_the_engine/` | **The Engine** | **`5:09.3`** (`9,279f`) | `356.86 MB` / `455.8 KB` | Klein `D₂` `3.95×` · 1D pivot · `0` false positives (`240.7 CPU-h`) · `148 MB` archive · L4 cliff | **PUBLIC** · https://youtu.be/eB-FiSEueWs (`v1`, pos `8`) |

---

## 3. Global Volume Archive & Publishing Pattern

All **9 canonical `2560×1440` `High@L5.1` closed-GOP masters (`3.26 GB` total)** are archived on Runpod Global Volume `geometor-l3-archive` (`cmy2ywfnf000007l87sp02juc`) at `/workspace-global/levels_series/<slug>/<slug>_1440p.mp4` (`0` active pods billing).

### Burst-Day Publishing Pattern (Proven on `Ep 8` & `Ep 9`)
- **Standard days (≤ 5 videos/PT day):** Run `runpod_render.py youtube-upload` directly from a 4-vCPU pod (`~1,701` API units/video, ~10 s/video).
- **Overflow days (6+ videos/PT day):** Upload overflow masters via a loopback SSH-tunneled Chrome + noVNC browser on a US 4-vCPU pod (`\$0.12/hr`, `0` API insert units), then adopt & stamp full metadata, thumbnails, playlist entries, and `public` status via API (**`~153` units/video** — fitting `60+` videos/day on a standard `10,000`-unit project quota).

### Archived / Unlisted Previous Versions
- Preliminary trilogy drafts (removed from `PLfJeqyhODE3s`, set to `unlisted`):
  - `videos/level3_galaxy/` — `ZgtCKQkibeA`
  - `videos/level3_hidden_gems/` — `eXcjiFD0tf0`
  - `videos/level3_making_of/` — `jJ5yW7wWYQY`
- Superseded `ep01` drafts (removed from `PLfJeqyhODE3s`, set to `unlisted`): `nwQPsvmuB0o` (`v2`), `rZgF5859tXM` (`v3`), `658e9jUle1I` (`v4`).
