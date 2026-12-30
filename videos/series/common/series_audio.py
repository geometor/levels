"""Pure Crystal Singing Bowl 48 kHz stereo drone engine, timeline locker & TTS glitch guard.

Zero broadband noise, zero ``tanh`` saturation: every sample in the musical bed is synthesized
from pure frosted-quartz sinusoidal doublets in open just-intonation fifths/fourths anchored to
``A4 = 440 Hz`` so every ``studio speak`` bell & SFX remains completely consonant.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR = 48000
FPS = 30
PHI = (1.0 + math.sqrt(5.0)) / 2.0


@dataclass(frozen=True)
class EpisodeAudioProfile:
    """Per-episode open just-intonation crystal-bowl modal profile."""

    idx: int
    label: str
    sub_hz: float
    act_voicings: tuple[tuple[float, float, float], ...]


EPISODE_PROFILES: dict[str, EpisodeAudioProfile] = {
    "ep01_pilot": EpisodeAudioProfile(
        idx=0,
        label="Crystal Bowls · A modal arc (pilot)",
        sub_hz=55.0,
        act_voicings=(
            (110.0, 165.0, 330.0),      # Cold open WOW
            (110.0, 220.0, 330.0),      # L0 / L1 Vesica
            (110.0, 165.0, 247.5),      # L2 all pairs
            (110.0, 146.6667, 220.0),   # L3 Leviathan
            (110.0, 165.0, 220.0),      # Pullback & questions
        ),
    ),
    "ep01_from_two_points": EpisodeAudioProfile(
        idx=1,
        label="Crystal Bowls · A modal arc",
        sub_hz=55.0,
        act_voicings=(
            (110.0, 165.0, 330.0),      # Act 1: Overture & Unbuild to A, B
            (110.0, 220.0, 330.0),      # Act 2: L0 -> L1 (1 pair -> Vesica)
            (110.0, 165.0, 247.5),      # Act 3: L1 -> L2 (15 pairs -> 203 pts)
            (110.0, 146.6667, 220.0),   # Act 4: Exact Symbolic Model & Radicals
            (110.0, 165.0, 330.0),      # Act 5: L2 -> L3 (20,503 pairs -> Big Bang)
            (110.0, 165.0, 220.0),      # Act 6: Bounds & Total Reach (13.5 vs 30.36M)
        ),
    ),
    "ep00_from_two_points": EpisodeAudioProfile(
        idx=1,
        label="Crystal Bowls · A modal arc (legacy alias)",
        sub_hz=55.0,
        act_voicings=(
            (110.0, 165.0, 330.0),
            (110.0, 220.0, 330.0),
            (110.0, 165.0, 247.5),
            (110.0, 146.6667, 220.0),
            (110.0, 165.0, 330.0),
            (110.0, 165.0, 220.0),
        ),
    ),
    "ep02_the_golden_galaxy": EpisodeAudioProfile(
        idx=2,
        label="Crystal Bowls · A/D sus4 space (2D Galaxy)",
        sub_hz=55.0,
        act_voicings=(
            (110.0, 165.0, 220.0),      # Act 1: Hook & L2 orientation
            (110.0, 146.6667, 220.0),   # Act 2: ~1% bijection
            (110.0, 146.6667, 293.3333),# Act 3: Golden Galaxy & scale families
            (110.0, 165.0, 220.0),      # Act 4: Peeling derivative clones
            (110.0, 146.6667, 330.0),   # Act 5: LLL = 0 First Births
        ),
    ),
    "ep03_the_golden_cathedral": EpisodeAudioProfile(
        idx=3,
        label="Crystal Bowls · G-D-A vault (3D Cathedral)",
        sub_hz=48.8889,
        act_voicings=(
            (97.7778, 146.6667, 220.0),  # Act 1: Hook, L2 & 18.64Q -> 5.65M
            (97.7778, 146.6667, 293.3333),# Act 2: orbit_0000 k=6 -> Mandala -> 3D
            (97.7778, 195.5556, 293.3333),# Act 3: Twin k=14 Lucas-29 wings
            (97.7778, 146.6667, 220.0),  # Act 4: 5.65M roofline sky
            (97.7778, 195.5556, 330.0),  # Act 5: 18,344 aerial crystal nodes
        ),
    ),
    "ep04_the_regulars": EpisodeAudioProfile(
        idx=4,
        label="Crystal Bowls · Radiant C-G-D (Regulars)",
        sub_hz=66.0,
        act_voicings=(
            (132.0, 198.0, 264.0),      # Act 1: Hook & L1/L2 orientation
            (132.0, 198.0, 396.0),      # Act 2: Inscribed {5,8,10,15,24}
            (132.0, 176.0, 264.0),      # Act 3: Circumscribed One-Level Lag
            (132.0, 198.0, 297.0),      # Act 4: Archimedes traps (C12, C15, C0)
            (132.0, 198.0, 264.0),      # Act 5: 37-circle concentric towers
        ),
    ),
    "ep05_the_circles": EpisodeAudioProfile(
        idx=5,
        label="Crystal Bowls · D-A-E sphere (Circles)",
        sub_hz=55.0,
        act_voicings=(
            (110.0, 165.0, 220.0),      # Act 1: Hook X4 & L1/L2 Seed of Life
            (110.0, 146.6667, 293.3333),# Act 2: Flower of Life 17/19 & Dual 16/19
            (110.0, 165.0, 330.0),      # Act 3: Universal 202-Circle Rosette
            (110.0, 146.6667, 220.0),   # Act 4: Coaxial weave & 18,000x Q8
            (110.0, 220.0, 330.0),      # Act 5: 38,049 kisses & Descartes quads
        ),
    ),
    "ep06_the_prime_zoo": EpisodeAudioProfile(
        idx=6,
        label="Crystal Bowls · E-B-F# spectrum (Prime Zoo)",
        sub_hz=55.0,
        act_voicings=(
            (110.0, 165.0, 247.5),      # Act 1: Hook & L0-L2 primes
            (110.0, 165.0, 330.0),      # Act 2: Q(sqrt3) & sqrt11 > sqrt5
            (110.0, 247.5, 330.0),      # Act 3: Compass-Only New-Prime Theorem
            (110.0, 165.0, 247.5),      # Act 4: Gauss 17-gon halfway awakening
            (110.0, 165.0, 220.0),      # Act 5: Bronze > Silver & near-misses
        ),
    ),
    "ep07_the_triads": EpisodeAudioProfile(
        idx=7,
        label="Crystal Bowls · C-G-A harmonic (Triads)",
        sub_hz=66.0,
        act_voicings=(
            (132.0, 176.0, 264.0),      # Act 1: Hook & L1/L2 orientation
            (132.0, 198.0, 264.0),      # Act 2: Classical 30-60-90 / 45-45-90
            (132.0, 176.0, 352.0),      # Act 3: Radical families
            (132.0, 198.0, 330.0),      # Act 4: Golden & pentagon-half triads
            (132.0, 198.0, 264.0),      # Act 5: Exact zero absences
        ),
    ),
    "ep08_the_dual": EpisodeAudioProfile(
        idx=8,
        label="Crystal Bowls · Chiral A-E-B (The Dual)",
        sub_hz=55.0,
        act_voicings=(
            (110.0, 165.0, 247.5),      # Act 1: Hook Radiolarian & L2 8-dot dual
            (110.0, 165.0, 330.0),      # Act 2: 150-line Twisted Golden Star
            (110.0, 247.5, 330.0),      # Act 3: 5 D6 stars & Super-Pencil Ring
            (110.0, 165.0, 247.5),      # Act 4: Live Primal -> Dual morph
            (110.0, 165.0, 220.0),      # Act 5: Organic morphology & dual fans
        ),
    ),
    "ep09_the_engine": EpisodeAudioProfile(
        idx=9,
        label="Crystal Bowls · A sus2 home (The Engine)",
        sub_hz=55.0,
        act_voicings=(
            (110.0, 165.0, 220.0),      # Act 1: Hook 1D sweep & L2 scale contrast
            (110.0, 165.0, 247.5),      # Act 2: Klein D2 mirror folding
            (110.0, 146.6667, 220.0),   # Act 3: 1D carrier-line pivot
            (110.0, 165.0, 330.0),      # Act 4: Fast-to-exact verification
            (110.0, 220.0, 330.0),      # Act 5: 148 MB archive & Level-4 cliff
        ),
    ),
}


def parse_script_cue_specs(
    script_path: Path,
    default_dwell_sec: float = 1.1,
) -> list[tuple[str, list[dict[str, object]], list[str]]]:
    """Return ``(act_id, cue_specs, spoken_texts)`` supporting ``lead:`` / ``dwell:``."""
    acts: list[tuple[str, list[dict[str, object]], list[str]]] = []
    cur_id: str | None = None
    cur_cues: list[dict[str, object]] = []
    cur_txts: list[str] = []
    for raw in script_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("===") and line.endswith("==="):
            if cur_id is not None:
                acts.append((cur_id, cur_cues, cur_txts))
            cur_id = line.strip("=").strip()
            cur_cues = []
            cur_txts = []
        elif cur_id is not None and line.startswith("[screen:") and line.endswith("]"):
            inner = line[len("[screen:") : -1].strip()
            parts = [p.strip() for p in inner.split("|") if p.strip()]
            action = parts[0] if parts else ""
            lead_sec = 0.0
            dwell_sec = default_dwell_sec
            for attr in parts[1:]:
                if ":" not in attr:
                    continue
                k, v = attr.split(":", 1)
                kl = k.strip().lower()
                vs = v.strip().rstrip("s")
                if kl == "lead":
                    lead_sec = max(0.0, float(vs))
                elif kl == "dwell":
                    dwell_sec = max(0.0, float(vs))
            cur_cues.append(
                {
                    "action": action,
                    "lead_sec": lead_sec,
                    "dwell_sec": dwell_sec,
                }
            )
        elif cur_id is not None and line.startswith("say:"):
            cleaned = re.sub(r"\[[^\]]+\]|<[^>]+>", "", line[4:]).strip()
            cur_txts.append(cleaned)
    if cur_id is not None:
        acts.append((cur_id, cur_cues, cur_txts))
    return acts


def parse_script_screens(script_path: Path) -> list[tuple[str, list[str], list[str]]]:
    """Return ordered ``(act_id, screen_labels, spoken_texts)`` parsed from ``script.scr``."""
    return [
        (aid, [str(c["action"]) for c in cues], txts)
        for aid, cues, txts in parse_script_cue_specs(script_path)
    ]


def check_tts_wps(script_path: Path, voice_json: Path) -> list[tuple[str, str, float]]:
    """Audit ``sec / word`` for every subsegment and return any flagged glitches."""
    acts = parse_script_screens(script_path)
    meta = json.loads(voice_json.read_text(encoding="utf-8"))
    segs = meta.get("segments", [])
    if len(acts) != len(segs):
        raise RuntimeError(f"Act count mismatch: script={len(acts)} vs voice={len(segs)}")
    glitches: list[tuple[str, str, float]] = []
    for (aid, lbls, txts), seg in zip(acts, segs, strict=True):
        subs = seg.get("subsegments", [])
        for lbl, txt, sub in zip(lbls, txts, subs, strict=False):
            st = float(sub.get("start_sec", sub.get("start", 0.0)))
            en = float(sub.get("end_sec", sub.get("end", st)))
            wc = max(1, len(txt.split()))
            spw = (en - st) / wc
            if spw > 1.45 or spw < 0.22:
                glitches.append((aid, lbl, round(spw, 3)))
    return glitches


def _load_voice_48k_mono(voice_wav: Path) -> np.ndarray:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(voice_wav),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _synth_single_bowl(
    t: np.ndarray,
    freq: float,
    delta_hz: float,
    include_third: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize one pure frosted-quartz singing bowl doublet with gentle stereo beating."""
    half_d = 0.5 * delta_hz
    f_l = freq + half_d
    f_r = freq - half_d
    # Fundamental + soft beating doublet partner (pure sines only — zero hiss!)
    b_l = np.sin(2.0 * math.pi * f_l * t) + 0.38 * np.sin(2.0 * math.pi * f_r * t + 0.4)
    b_r = np.sin(2.0 * math.pi * f_r * t + 0.2) + 0.38 * np.sin(2.0 * math.pi * f_l * t + 0.7)
    # Whisper-soft pure octave rim harmonic
    b_l += 0.10 * np.sin(2.0 * math.pi * (2.0 * freq + 0.20) * t + 0.9)
    b_r += 0.10 * np.sin(2.0 * math.pi * (2.0 * freq - 0.20) * t + 1.2)
    if include_third:
        b_l += 0.025 * np.sin(2.0 * math.pi * (3.0 * freq) * t + 0.3)
        b_r += 0.025 * np.sin(2.0 * math.pi * (3.0 * freq) * t + 0.6)
    return b_l * 0.68, b_r * 0.68


def _synth_crystal_bowl_bed(
    n_samples: int,
    slug: str,
    act_spans: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize continuous per-act crystal singing bowl bed with 5 s raised-cosine crossfades."""
    prof = EPISODE_PROFILES.get(slug, EPISODE_PROFILES["ep01_from_two_points"])
    t_full = np.arange(n_samples, dtype=np.float64) / SR

    # Mono warm sub-anchor (-28 dB)
    sub_gain = 10.0 ** (-28.0 / 20.0)
    sub = np.sin(2.0 * math.pi * prof.sub_hz * t_full) * sub_gain
    bed_l = sub.copy()
    bed_r = sub.copy()

    # Slow independent golden-ratio breathing LFOs (depth 0.78..1.00)
    lfo_freqs = (0.029, 0.029 * PHI, 0.029 * PHI * PHI)
    lfo_phases = (0.0, 1.3, 2.7)
    deltas = (0.35, 0.48, 0.62)
    bowl_weights = (0.44, 0.33, 0.23)
    bed_gain = 10.0 ** (-25.0 / 20.0)

    xfade = int(5.0 * SR)
    half_x = xfade // 2
    n_acts = len(act_spans)

    for act_i, (s0, s1) in enumerate(act_spans):
        voicing = prof.act_voicings[act_i % len(prof.act_voicings)]
        a0 = max(0, s0 - (half_x if act_i > 0 else 0))
        a1 = min(n_samples, s1 + (half_x if act_i + 1 < n_acts else 0))
        if a1 <= a0:
            continue

        t_seg = t_full[a0:a1]
        env = np.ones(a1 - a0, dtype=np.float64)
        if act_i > 0:
            fi = min(xfade, a1 - a0)
            u = np.linspace(0.0, 1.0, fi)
            env[:fi] *= 0.5 - 0.5 * np.cos(math.pi * u)
        if act_i + 1 < n_acts:
            fo = min(xfade, a1 - a0)
            u = np.linspace(0.0, 1.0, fo)
            env[-fo:] *= 0.5 + 0.5 * np.cos(math.pi * u)

        seg_l = np.zeros(a1 - a0, dtype=np.float64)
        seg_r = np.zeros(a1 - a0, dtype=np.float64)
        for bi, (freq, delta_hz, wt) in enumerate(zip(voicing, deltas, bowl_weights, strict=True)):
            lfo = 0.89 + 0.11 * np.sin(2.0 * math.pi * lfo_freqs[bi] * t_seg + lfo_phases[bi])
            bl, br = _synth_single_bowl(t_seg, freq, delta_hz, include_third=(bi == 0))
            seg_l += bl * wt * lfo
            seg_r += br * wt * lfo

        # Subtle final-act sub-octave lift for poetic cliff/closing poise
        if act_i == n_acts - 1 and n_acts >= 6:
            seg_l += 0.12 * np.sin(2.0 * math.pi * prof.sub_hz * t_seg)
            seg_r += 0.12 * np.sin(2.0 * math.pi * prof.sub_hz * t_seg)

        bed_l[a0:a1] += seg_l * env * bed_gain
        bed_r[a0:a1] += seg_r * env * bed_gain

    # Smooth episode fade-in and fade-out
    fi = min(int(2.2 * SR), n_samples // 4)
    fo = min(int(3.8 * SR), n_samples // 4)
    bed_l[:fi] *= np.sin(np.linspace(0.0, 0.5 * math.pi, fi)) ** 2
    bed_r[:fi] *= np.sin(np.linspace(0.0, 0.5 * math.pi, fi)) ** 2
    bed_l[-fo:] *= np.cos(np.linspace(0.0, 0.5 * math.pi, fo)) ** 2
    bed_r[-fo:] *= np.cos(np.linspace(0.0, 0.5 * math.pi, fo)) ** 2
    return bed_l.astype(np.float32), bed_r.astype(np.float32)


def _synth_bowl_blooms(
    n_samples: int,
    slug: str,
    act_spans: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Trigger resonant bowed/struck crystal bowl blooms at act boundaries & long-act midpoints."""
    prof = EPISODE_PROFILES.get(slug, EPISODE_PROFILES["ep01_from_two_points"])
    out_l = np.zeros(n_samples, dtype=np.float32)
    out_r = np.zeros(n_samples, dtype=np.float32)

    dur_s = int(8.15 * SR)
    dt = np.arange(dur_s, dtype=np.float64) / SR
    att_s = 0.65
    att_env = np.where(dt < att_s, np.sin(0.5 * math.pi * (dt / att_s)) ** 2, 1.0)
    dec_fund = np.exp(-np.maximum(0.0, dt - att_s) / 2.6)
    dec_rim = np.exp(-np.maximum(0.0, dt - att_s) / 1.3)
    bloom_gain = 10.0 ** (-23.0 / 20.0)

    events: list[tuple[int, float, float]] = []
    for act_i, (s0, s1) in enumerate(act_spans):
        f_low, f_mid, f_high = prof.act_voicings[act_i % len(prof.act_voicings)]
        # Act-boundary resonant bowl bloom
        boundary_freq = f_mid if act_i % 2 == 0 else f_high
        events.append((s0 + int(0.08 * SR), boundary_freq, 1.0))
        # Gentle midpoint bloom on longer acts (> 35 s)
        dur_act = (s1 - s0) / SR
        if dur_act > 35.0:
            mid_freq = f_low * 2.0 if act_i % 2 == 0 else f_mid
            events.append((s0 + (s1 - s0) // 2, mid_freq, 0.72))

    for ev_i, (ev_s0, freq, scale) in enumerate(events):
        if ev_s0 >= n_samples:
            continue
        ev_s1 = min(n_samples, ev_s0 + dur_s)
        ln = ev_s1 - ev_s0
        d = dt[:ln]
        ae = att_env[:ln]
        df = dec_fund[:ln]
        dr = dec_rim[:ln]
        # Classic crystal-bowl doublet beating (f vs f + 0.48 Hz separated gently in L/R)
        tone_l = (
            ae * df * np.sin(2.0 * math.pi * freq * d)
            + 0.14 * ae * dr * np.sin(2.0 * math.pi * (2.0 * freq) * d + 0.3)
        )
        tone_r = (
            ae * df * np.sin(2.0 * math.pi * (freq + 0.48) * d + 0.25)
            + 0.14 * ae * dr * np.sin(2.0 * math.pi * (2.0 * freq + 0.24) * d + 0.6)
        )
        pan = 0.42 + 0.16 * (ev_i % 2)
        g = bloom_gain * scale
        out_l[ev_s0:ev_s1] += (tone_l * math.sqrt(1.0 - pan) * g).astype(np.float32)
        out_r[ev_s0:ev_s1] += (tone_r * math.sqrt(pan) * g).astype(np.float32)
    return out_l, out_r


def measure_band_db(
    stereo_l: np.ndarray,
    start_sec: float = 0.0,
    dur_sec: float = 1.0,
) -> dict[str, float]:
    """Return spectral band RMS levels (dBFS) over ``[start_sec, start_sec + dur_sec]``."""
    i0 = max(0, int(round(start_sec * SR)))
    i1 = min(len(stereo_l), i0 + max(1, int(round(dur_sec * SR))))
    seg = stereo_l[i0:i1].astype(np.float64)
    if seg.size < 16:
        return {"low": -140.0, "mid": -140.0, "hiss": -140.0, "air": -140.0}
    spec = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / SR)

    def _band(f1: float, f2: float) -> float:
        m = (freqs >= f1) & (freqs < f2)
        if not np.any(m):
            return -140.0
        val = float(np.sqrt(np.mean(spec[m] * spec[m]))) / len(seg)
        return round(20.0 * math.log10(val + 1e-12), 1)

    return {
        "low": _band(40.0, 400.0),
        "mid": _band(400.0, 1500.0),
        "hiss": _band(1500.0, 5000.0),
        "air": _band(5000.0, 12000.0),
    }


def mix_episode_audio(ep_dir: Path, slug: str) -> dict[str, object]:
    """Slice voice acts, layer pure crystal-bowl bed + blooms, and lock ``timeline.json``."""
    script_scr = ep_dir / "script.scr"
    voice_wav = ep_dir / f"{slug}_voice.wav"
    voice_json = ep_dir / f"{slug}_voice.json"
    out_wav = ep_dir / f"{slug}.wav"
    tl_path = ep_dir / "timeline.json"

    parsed = parse_script_cue_specs(script_scr)
    meta = json.loads(voice_json.read_text(encoding="utf-8"))
    segs = meta.get("segments", [])
    if len(segs) != len(parsed):
        raise RuntimeError(f"Expected {len(parsed)} segments, got {len(segs)}")

    voice_mono = _load_voice_48k_mono(voice_wav)
    voice_chunks: list[np.ndarray] = []
    speech_masks: list[np.ndarray] = []
    act_spans: list[tuple[int, int]] = []
    timeline_acts: list[dict[str, object]] = []
    cursor = 0

    for idx, ((aid, cue_specs, _txts), seg) in enumerate(zip(parsed, segs, strict=True)):
        raw_st = float(seg.get("start_sec", 0.0))
        raw_en = float(seg.get("end_sec", len(voice_mono) / SR))
        subs = seg.get("subsegments", [])
        first_lead = float(cue_specs[0]["lead_sec"]) if cue_specs else 0.0
        lead_s = 0.4 if first_lead > 0.0 else (1.0 if idx == 0 else 0.8)
        tail_s = 3.5 if idx == len(parsed) - 1 else 1.6

        parts_v: list[np.ndarray] = [np.zeros(int(round(lead_s * SR)), dtype=np.float32)]
        parts_m: list[np.ndarray] = [np.zeros(int(round(lead_s * SR)), dtype=np.float32)]
        local_pos = len(parts_v[0])
        local_cues: list[dict[str, object]] = []

        if subs and len(subs) == len(cue_specs):
            for ci, (cspec, sub) in enumerate(zip(cue_specs, subs, strict=True)):
                cue_win_start = 0 if ci == 0 else local_pos
                c_lead = float(cspec["lead_sec"])
                c_dwell = float(cspec["dwell_sec"])
                if c_lead > 0.0:
                    zl = np.zeros(int(round(c_lead * SR)), dtype=np.float32)
                    parts_v.append(zl)
                    parts_m.append(zl)
                    local_pos += len(zl)

                sub_st = float(sub.get("start_sec", sub.get("start", raw_st)))
                sub_en = float(sub.get("end_sec", sub.get("end", raw_en)))
                i0 = max(0, int(round(sub_st * SR)))
                i1 = min(len(voice_mono), int(round(sub_en * SR)))
                sub_audio = voice_mono[i0:i1]
                speech_start_s = local_pos / SR
                parts_v.append(sub_audio)
                parts_m.append(np.ones(len(sub_audio), dtype=np.float32))
                local_pos += len(sub_audio)
                speech_end_s = local_pos / SR

                if c_dwell > 0.0:
                    zd = np.zeros(int(round(c_dwell * SR)), dtype=np.float32)
                    parts_v.append(zd)
                    parts_m.append(zd)
                    local_pos += len(zd)

                local_cues.append(
                    {
                        "action": str(cspec["action"]),
                        "local_start": round(cue_win_start / SR, 3),
                        "local_end": round(local_pos / SR, 3),
                        "speech_start": round(speech_start_s, 3),
                        "speech_end": round(speech_end_s, 3),
                    }
                )
        else:
            i0 = max(0, int(round(raw_st * SR)))
            i1 = min(len(voice_mono), int(round(raw_en * SR)))
            seg_audio = voice_mono[i0:i1]
            parts_v.append(seg_audio)
            parts_m.append(np.ones(len(seg_audio), dtype=np.float32))
            local_pos += len(seg_audio)
            for ci, c in enumerate(subs):
                cst = float(c.get("start_sec", c.get("start", raw_st))) - raw_st + lead_s
                cen = float(c.get("end_sec", c.get("end", raw_en))) - raw_st + lead_s
                fallback = str(cue_specs[ci]["action"]) if ci < len(cue_specs) else ""
                local_cues.append(
                    {
                        "action": c.get("action") or c.get("label") or fallback,
                        "local_start": round(max(0.0, cst), 3),
                        "local_end": round(max(0.0, cen), 3),
                        "speech_start": round(max(0.0, cst), 3),
                        "speech_end": round(max(0.0, cen), 3),
                    }
                )

        tail_arr = np.zeros(int(round(tail_s * SR)), dtype=np.float32)
        parts_v.append(tail_arr)
        parts_m.append(tail_arr)
        combined = np.concatenate(parts_v)
        smask = np.concatenate(parts_m)

        n_frames = max(30, int(round((len(combined) / SR) * FPS)))
        target_samples = int(round((n_frames / FPS) * SR))
        if len(combined) < target_samples:
            pad_n = target_samples - len(combined)
            combined = np.pad(combined, (0, pad_n))
            smask = np.pad(smask, (0, pad_n))
        else:
            combined = combined[:target_samples]
            smask = smask[:target_samples]

        # Stretch final cue's visual window cleanly to end of act
        if local_cues and len(subs) == len(cue_specs):
            local_cues[-1]["local_end"] = round(n_frames / FPS, 3)

        speech_masks.append(smask)
        voice_chunks.append(combined)
        act_spans.append((cursor, cursor + target_samples))
        timeline_acts.append(
            {
                "id": aid,
                "mp4": f"act_{idx + 1:02d}_{aid}.mp4",
                "start_sec": round(cursor / SR, 4),
                "duration_sec": round(n_frames / FPS, 4),
                "n_frames": n_frames,
                "lead_in_sec": lead_s,
                "tail_pad_sec": tail_s,
                "cues": local_cues,
            }
        )
        cursor += target_samples

    full_voice = np.concatenate(voice_chunks)
    raw_mask = np.concatenate(speech_masks)
    step = SR // 100
    n_ds = max(1, len(raw_mask) // step)
    ds = raw_mask[: n_ds * step].reshape(n_ds, step).mean(axis=1)
    k_len = max(3, int(round(0.6 * SR / step)))
    kernel = np.hanning(k_len * 2 + 1).astype(np.float32)
    kernel /= kernel.sum()
    ds_smooth = np.convolve(ds, kernel, mode="same")
    # Voice-first ducking: -3.5 dB under speech, lifting cleanly in pauses & breathing holds
    duck_ds = 1.0 - (1.0 - 10.0 ** (-3.5 / 20.0)) * np.clip(ds_smooth, 0.0, 1.0)
    duck_env = np.interp(
        np.arange(len(full_voice), dtype=np.float32),
        np.arange(n_ds, dtype=np.float32) * step,
        duck_ds,
    ).astype(np.float32)

    bowl_l, bowl_r = _synth_crystal_bowl_bed(len(full_voice), slug, act_spans)
    bloom_l, bloom_r = _synth_bowl_blooms(len(full_voice), slug, act_spans)
    bed_l = (bowl_l + bloom_l) * duck_env
    bed_r = (bowl_r + bloom_r) * duck_env

    mix_l = full_voice + bed_l
    mix_r = full_voice + bed_r
    if not (np.all(np.isfinite(mix_l)) and np.all(np.isfinite(mix_r))):
        raise RuntimeError(f"Non-finite audio samples detected for {slug}")

    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-6)
    target = 10.0 ** (-1.0 / 20.0)
    if peak > target:
        gain_applied = target / peak
        mix_l *= gain_applied
        mix_r *= gain_applied
        bed_l *= gain_applied
        bed_r *= gain_applied

    final_peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-9)
    bed_rms = float(np.sqrt(0.5 * (np.mean(bed_l * bed_l) + np.mean(bed_r * bed_r)))) + 1e-9
    peak_dbfs = round(20.0 * math.log10(final_peak), 2)
    bed_rms_dbfs = round(20.0 * math.log10(bed_rms), 2)
    lead_bands = measure_band_db(mix_l, start_sec=0.0, dur_sec=1.0)

    pcm = np.empty(len(full_voice) * 2, dtype=np.int16)
    pcm[0::2] = np.clip(mix_l * 32767.0, -32768, 32767).astype(np.int16)
    pcm[1::2] = np.clip(mix_r * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    total_frames = sum(int(a["n_frames"]) for a in timeline_acts)
    prof = EPISODE_PROFILES.get(slug, EPISODE_PROFILES["ep01_from_two_points"])
    tl_path.write_text(
        json.dumps(
            {
                "fps": FPS,
                "sample_rate": SR,
                "audio_profile": prof.label,
                "peak_dbfs": peak_dbfs,
                "bed_rms_dbfs": bed_rms_dbfs,
                "hiss_floor_db": lead_bands["hiss"],
                "total_frames": total_frames,
                "total_duration_sec": round(total_frames / FPS, 4),
                "acts": timeline_acts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "wav": str(out_wav),
        "profile": prof.label,
        "peak_dbfs": peak_dbfs,
        "bed_rms_dbfs": bed_rms_dbfs,
        "hiss_floor_db": lead_bands["hiss"],
        "duration_sec": round(total_frames / FPS, 4),
        "n_frames": total_frames,
        "finite": True,
    }
