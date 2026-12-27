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
- **Clean FFmpeg Encoding** (never pass artificial `noise=`, `fps=`, `setsar=`, or `-color_range tv`):
  ```bash
  ffmpeg -y -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 30 -i - \
    -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart out.mp4
  ```

---

## 3. Creative Vibe & Pacing Mandate

- **Voice:** Minimal, calm, contemplative — *"just enough to give context to the images."*
- **Camera:** Logarithmic zoom curves `r(t) = r0 * (r1 / r0)^u(t)` with smooth cubic easing (~5–7 s per zoom octave) and 3–5 s breathing holds between beats.
- **Palette:** Obsidian void `#05070c` · Gold `#ffd166` / Amber `#f77f00` (`φ` sections & ladders) · Cyan `#4cc9f0` (`L₃` lines) · Magenta `#ff4dff` (`L₁/L₃` circles & Vesica) · Violet `#7b61ff` (`L₂` lineage) · Bright Teal `#00f5d4` (projective ray pencils).

---

## 4. Three-Tier Storage & Google Drive Archive

1. **Tier 1 — Git-Tracked Source**: `videos/STUDIO.md`, `videos/<slug>/script.scr`, `videos/<slug>/scripts/*.py`, `videos/<slug>/samples/*_contact.png` (optional) or manifests.
2. **Tier 2 — Master Deliverables (Git-ignored locally; `rclone` to `gdrive:PHOTON-MEDIA/geometor/levels/videos`)**: `*.mp4`, `*.wav`, `*_thumb.png`, `.tts_cache/`.
3. **Tier 3 — Ephemeral Scratch (Git-ignored)**: `frames/`, `test_frames/`, `segments/`, `stage.html`, `*_concat.txt`.
