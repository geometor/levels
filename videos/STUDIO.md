# GEOMETOR Levels — Studio Production Overlay (`videos/STUDIO.md`)

Project-specific **PHOTON Studio** overlay for [`geometor/levels`](https://github.com/geometor/levels), covering exhaustive Euclidean closure films, HDR light-field animations, progressive golden range tours, and projective ray-pencil studies.

---

## 1. Channel & Authentication Routing

- **YouTube Channel**: `@geometor`
- **OAuth Token**: `~/.config/geometor/youtube_token.json`
- **Default Privacy**: `unlisted` (promote to `public` explicitly when ready)

---

## 2. Rendering Architecture — Mode 2 (HDR Field + Supersampled Vector Motion)

`levels` films combine two deterministic `30.00 fps` CFR visual engines:

1. **HDR Light-Field Mipmaps (`geometor.levels.field_render`)**: Compiled C99 line/circle/segment/point accumulation into `float32` buffers, log-tone-mapped onto obsidian void (`#05070c`), cross-blended across nested zoom octaves for shimmer-free galactic pull-outs.
2. **Supersampled Exact Vector Layers (`2×` Pillow / SVG)**: Exact Level 0–3 constructions, ray pencils, and semicircular golden arches downsampled with `Image.LANCZOS`.

### Resolution Targets & Clean FFmpeg Mandate

- **Look-Dev Pilots (Phase 1)**: `1280×720` @ `30.00 fps` CFR (`samples/sample_*.mp4`) + 6-frame storyboard contact sheets (`samples/sample_*_contact.png`).
- **Master 16:9 QHD (VP9 Trigger)**: `2560×1440` @ `30.00 fps` CFR (`levels_<slug>_1440p.mp4`).
- **Vertical 9:16 Short**: `1080×1920` @ `30.00 fps` CFR (`levels_<slug>_short.mp4`).
- **Canonical YouTube Ingest Encoding** (zero `noise=` grain filter, zero x264 AQ overrides):
  ```text
  -vf setsar=1:1,format=yuv420p        # add vflip only for raw WebGL gl.readPixels
  -vsync cfr -r 30
  -c:v libx264 -preset fast -profile:v high -level:v 5.1
  -crf 18 -maxrate 16M -bufsize 32M    # 1080x1920 Shorts: -level:v 4.1 -maxrate 10M -bufsize 20M
  -g 60 -keyint_min 60 -sc_threshold 0 -bf 2 -flags +cgop
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv
  -c:a aac -ar 48000 -ac 2 -b:a 192k
  -movflags +faststart
  ```

---

## 3. Creative Vibe, Visual Laws & Pacing Mandate

- **Voice:** Minimal, calm, contemplative — *"just enough to give context to the images."*
- **Camera:** Logarithmic zoom curves `r(t) = r0 * (r1 / r0)^u(t)` with smooth cubic easing (~5–7 s per zoom octave) and 3–5 s breathing holds between beats.
- **Palette:** Obsidian void `#05070c` · Gold `#ffd166` / Amber `#f77f00` (`φ` sections & ladders) · Cyan `#4cc9f0` (`L₃` lines) · Magenta `#ff4dff` (`L₁/L₃` circles & Vesica) · Violet `#7b61ff` (`L₂` lineage) · Bright Teal `#00f5d4` (projective ray pencils).

### Mandatory Visual & Motion Design Laws

1. **Say Everything Once:** Zero repetition of numbers, titles, or claims across title, subtitle, caption, and stat cards on the same screen.
2. **Let the Graphic Dominate — Zero-Text Opening Scene:** Full-bleed visuals by default — no permanent header ribbon, no permanent 4-card dashboard sidebar, no heavy borders choking artwork. **Every episode's opening scene (`KF 01`) is pure edge-to-edge graphics with ZERO text** (no title, no kicker, no tally, no labels — only the geometry itself).
3. **Hard Bottom Safe Zone (`y <= 1180` on 1440p):** Keep the bottom `18%` (`260 px` at `1440p`) completely free of important text, captions, legends, or progress bars so YouTube controls and CC never obstruct them.
4. **TV-Screen Legibility:** Hero numbers `84–140 px`, primary labels `40–54 px` (`2–5` words max), ephemeral titles `52–68 px`. No `16–22 px` footnote blurbs.
5. **Temporal Choreography & Consistent Left Column:** Keep **all** HUD details, tallies, stats, formulas, and element panels anchored on the **left** (`x = 48` at `720p` / `x = 96` at `1440p`), panning the camera center slightly left on element-inspection views so the geometry sits cleanly in the open right two-thirds. Show *only* the bold figure currently being spoken; stack `2–3` figures strictly for active comparison, then swap cleanly for the next topic. Level-construction and field views display the left `POINTS / LINES / CIRCLES` tally (plus optional divider-separated extras, or custom strata comparison rows); **single-element inspection views omit the left tally** and lead with GEOMETOR's bare syntax header (`[ P₁ P₂ ]` with MathJax `a, b, c`; `( C R )` with MathJax `h, k, r`; point `P` with MathJax `x, y`).
6. **Zero Inside Baseball:** Keep internal identifiers, libraries, flags, and raw IDs (`zero_test`, `SymPy`, `mp60`, `C99`, `Runpod`, `Tier B .npz`, `orbit 3265`) off general viewer screens.
7. **Canonical Construction Animations (Explorer Style, Zero Blur & Frame-by-Frame Rendering):** Quick `0.4–0.6 s` decisive beats; **lines** are **cyan** shooting outward like rays in **both directions simultaneously** from `(P₁, P₂)` to the viewport edges; **circles** are **magenta**, single-beat stroke starting at the **outer radius defining point `R`** sweeping **counter-clockwise (`+360°` Cartesian math)** back to `R`; **given seed points (`A, B`)** are **green** (**jewel-tiny pinpoints** `1.35–1.6 px` on wide C99/strata field views so dense starburst hubs stay unobstructed) and **all constructed points** are **white**, each with a **slight ring matching the background** (`#05070c`), flashing briefly on exact crossing; **defining-segment & point highlights** render on **Layer 2** (`draw_highlight_segment` / `draw_highlight_point`, collar + solid endpoint back-rings in cyan `#00ffff` strictly between `(P₁, P₂)` for a line, and in **magenta `#e879f9`** strictly between `(C, R)` for a circle's defining radius) **under** Layer-3 elements and Layer-4 dark-moated points instead of ad-hoc colored lines or recolored point cores; **labels** render topmost with a background halo in unoccupied sectors. **Zero Gaussian point blur** on microscopes and strata plates. Render every zoom/pan/filter frame **frame-by-frame analytically or via native C99** (`common/fabric_render.py` — float64 visible circle arcs, scale-adaptive deduplication, `2×` `LANCZOS` vectors) — **never zoom, pan, or crop static PNGs**. For heavy `1440p30` microscope money-shot sequences, shard frame ranges across remote Runpod GPU/CPU workers using persistent storage and `stopAt` caps.
8. **Motion-Coupled Bars Only:** Never grow or animate bar charts unless the geometric graphic on screen is simultaneously growing, constructing, or peeling in exact lockstep with that bar. For static/completed counts, display crisp TV-legible bold numbers synced to the narration.
9. **Typeset All Algebra with MathJax — Keep Point Labels Sans-Serif:** Every algebraic equation, radical coordinate, fraction, trigonometric identity, or symbolic expression on screen (`\frac{-3 + 3\sqrt{5}}{4}`, `\sqrt{3}`, `x^2 + (y + \frac{\sqrt{3}}{2})^2 = 3`) MUST be typeset with real **MathJax** (`render_math_svg.cjs` → `ex`-calibrated `2×` supersampled RGBA), never drawn as flat monospace/Unicode strings like `(-3/4 + 3√5/4)` or `√3x/2`. Conversely, **all point and element identifiers (`A`, `B`, `C`, `E`, `D5`, `L4`, `P3`, `[ C E ]`, `( E C )`) always use the canonical upright sans-serif Explorer label font** (`draw_label` / `"label"`), never MathJax italic serif.
10. **Refined Explorer Point Scale, Architectural Ghosts & Sparks (`common/explorer_render.py`):** Match `geometor.explorer` full-screen `1080p` proportions (`data-target-r-px="3.6"`): constructed white points `PT_R_720 = 2.7` (`PT_RING_720 = 1.5`), green seeds `A, B` `SEED_R_720 = 3.2` (`SEED_RING_720 = 1.6`), delicate arrival sparks (`SPARK_SCALE_DEFAULT = 0.30`, `SPARK_DUR_DEFAULT = 0.26`), and quiet dark-gray architectural background ghosts (`GRAY_LINE = (54, 62, 78)`, `GRAY_CIRC = (46, 54, 70)`, `VESICA_GHOST = (132, 62, 146)`).
11. **Mandatory Level-2 Orientation Rule (Episodes 2–9):** Immediately after every episode's zero-text `KF 01` visual hook, `KF 02–03` orient the viewer on real `build_level(2)` (`203` points, `10` lines, `16` circles), showing explicitly how that episode's topic appears in Level 2 — or doesn't exist yet.
12. **2D Range → Klein `D₂` Mandala → 3D Unfilled-Arch & `13.655°` Roofline Grammar (`common/range_mandala_3d.py`):** **ZERO arches in 2D.** Show progressive golden sections directly along the carrier line in alternating Gold `(255, 209, 102)` & Amber `(247, 138, 18)`. Use 3-phase non-sloshing camera choreography (monotonic close-up build → locked steady triple spotlight → single logarithmic zoom-out), then unfold the two-stage Klein `D₂` reflection bloom (`y → −y`, then `x → −x`). Tilt pixel-exact from `el = +90°` to `el ≈ 24°`, lift **strictly UNFILLED (`fill = None`)** wireframe arches so the entire Mandala floor stays visible, and strike universal `13.655°` (`sin α = φ⁻³`) white straight tangent rooflines & kiss pearls.

---

## 4. Three-Tier Storage & Google Drive Archive

1. **Tier 1 — Git-Tracked Source**: `videos/STUDIO.md`, `videos/<slug>/script.scr`, `videos/<slug>/scripts/*.py`, `videos/<slug>/samples/*_contact.png` (optional) or manifests.
2. **Tier 2 — Master Deliverables (Git-ignored locally; `rclone` to `gdrive:PHOTON-MEDIA/geometor/levels/videos`)**: `*.mp4`, `*.wav`, `*_thumb.png`, `.tts_cache/`.
3. **Tier 3 — Ephemeral Scratch (Git-ignored)**: `frames/`, `test_frames/`, `segments/`, `stage.html`, `*_concat.txt`.
