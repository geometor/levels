"""Build 48 kHz 8-act stereo mix (Argon III-C voice + observatory drone) & lock timeline.json."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from hg_common import ACT_ORDER, FPS, TIMELINE_PATH, VIDEO_DIR  # noqa: E402

SR = 48000
PHI = (1.0 + math.sqrt(5.0)) / 2.0

ACT_TAIL_PADS: dict[str, float] = {
    "elevation_proof": 3.5,
    "tangent_rooflines": 3.8667,  # preserves exact 1,618 frames of rendered act_01 MP4
    "scale_families": 3.0,
    "spreads_pencils": 3.5,
    "pentagons": 2.5,
    "iconic_circles": 2.5,
    "descartes_soddy": 2.5,
    "mystery_circles": 2.5,
    "beyond_phi_coda": 4.5,
}
ACT_CHIME_FREQS: dict[str, float] = {
    "elevation_proof": 261.63,
    "tangent_rooflines": 293.66,
    "scale_families": 329.63,
    "spreads_pencils": 392.00,
    "pentagons": 440.00,
    "iconic_circles": 349.23,
    "descartes_soddy": 392.00,
    "mystery_circles": 493.88,
    "beyond_phi_coda": 261.63,
}
ACT_LEAD_INS: dict[str, float] = {
    "elevation_proof": 1.2,
    "tangent_rooflines": 1.5,
}
LEAD_IN_S = 1.5
FLYIN_FRAMES = 840
CROSSFADE_S = 1.2


def _synth_flyin_score(wav_path: Path, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize lush 28s stereo harmonic swell & bell chimes for the 3D roofline fly-in."""
    dur = n_samples / SR
    t = np.arange(n_samples, dtype=np.float64) / SR
    # Smooth intensity swell peaking during the dive into the Vesica center (t ~ 16-21s)
    dive_env = 0.55 + 0.55 * np.exp(-0.5 * ((t - 18.5) / 5.2) ** 2)
    lfo = 0.80 + 0.20 * np.sin(2.0 * math.pi * 0.11 * t)

    freqs = (55.0, 82.5, 110.0, 165.0, 110.0 * PHI, 220.0 * PHI)
    amps = (0.28, 0.20, 0.16, 0.10, 0.085, 0.045)
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)
    for i, (fr, am) in enumerate(zip(freqs, amps, strict=True)):
        det = 1.0 + 0.0014 * (1 if i % 2 == 0 else -1)
        left += am * np.sin(2.0 * math.pi * fr * t + i * 0.4) * lfo
        right += am * np.sin(2.0 * math.pi * (fr * det) * t + i * 0.9) * lfo
    left *= dive_env
    right *= dive_env

    # Crystalline ascending bell arpeggio marking orbit -> dive -> core
    bell_events = (
        (1.0, 293.66, 0.08),
        (4.5, 369.99, 0.08),
        (8.0, 440.00, 0.09),
        (11.0, 523.25, 0.10),
        (13.8, 587.33, 0.11),
        (16.4, 739.99, 0.11),
        (19.0, 880.00, 0.12),
        (20.6, 440.00 * PHI, 0.10),
        (22.5, 587.33, 0.09),
    )
    for tc, freq, amp in bell_events:
        i0 = int(tc * SR)
        if i0 >= n_samples:
            continue
        dt = t[i0:] - tc
        env = (1.0 - np.exp(-dt * 42.0)) * np.exp(-dt / 2.2)
        tone = amp * env * (
            np.sin(2.0 * math.pi * freq * dt) + 0.30 * np.sin(4.0 * math.pi * freq * dt)
        )
        pan = 0.25 + 0.50 * (tc / dur)
        left[i0:] += tone * math.sqrt(1.0 - pan)
        right[i0:] += tone * math.sqrt(pan)

    fi = min(int(1.2 * SR), n_samples // 4)
    fo = min(int(2.0 * SR), n_samples // 4)
    env_in = np.sin(np.linspace(0.0, math.pi * 0.5, fi)) ** 2
    env_out = np.cos(np.linspace(0.0, math.pi * 0.5, fo)) ** 2
    left[:fi] *= env_in
    right[:fi] *= env_in
    left[-fo:] *= env_out
    right[-fo:] *= env_out

    pk = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    g = (10.0 ** (-4.0 / 20.0)) / pk
    l_f = (left * g).astype(np.float32)
    r_f = (right * g).astype(np.float32)

    pcm = np.empty(n_samples * 2, dtype=np.int16)
    pcm[0::2] = np.clip(l_f * 32767.0, -32768, 32767).astype(np.int16)
    pcm[1::2] = np.clip(r_f * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return l_f, r_f


def _load_voice_48k_mono(voice_wav: Path) -> np.ndarray:
    """Decode voice WAV to 48 kHz float32 mono via FFmpeg."""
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


def _synth_observatory_drone(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate warm stereo harmonic drone (A1, E2, A2, A2*phi) with gentle breathing LFO."""
    t = np.arange(n_samples, dtype=np.float64) / SR
    lfo1 = 0.72 + 0.28 * np.sin(2.0 * math.pi * 0.041 * t)
    lfo2 = 0.70 + 0.30 * np.sin(2.0 * math.pi * 0.029 * t + 1.1)
    lfo_sh = 0.55 + 0.45 * np.sin(2.0 * math.pi * 0.017 * t + 0.4)

    sub = 0.34 * np.sin(2.0 * math.pi * 55.0 * t)
    fifth = 0.22 * np.sin(2.0 * math.pi * 82.5 * t) * lfo1
    oct_l = 0.16 * np.sin(2.0 * math.pi * 110.0 * t) * lfo2
    oct_r = 0.16 * np.sin(2.0 * math.pi * 110.18 * t + 0.35) * lfo2
    phi_l = 0.065 * np.sin(2.0 * math.pi * (110.0 * PHI) * t) * lfo_sh
    phi_r = 0.065 * np.sin(2.0 * math.pi * (110.0 * PHI * 1.0012) * t + 0.8) * lfo_sh

    left = (sub + fifth + oct_l + phi_l).astype(np.float32)
    right = (sub + fifth + oct_r + phi_r).astype(np.float32)

    gain = 10.0 ** (-25.0 / 20.0)
    left *= gain
    right *= gain

    fi = min(int(2.0 * SR), n_samples // 4)
    fo = min(int(3.5 * SR), n_samples // 4)
    env_in = np.linspace(0.0, 1.0, fi, dtype=np.float32) ** 1.5
    env_out = np.linspace(1.0, 0.0, fo, dtype=np.float32) ** 1.5
    left[:fi] *= env_in
    right[:fi] *= env_in
    left[-fo:] *= env_out
    right[-fo:] *= env_out
    return left, right


def _parse_screen_labels(script_path: Path) -> dict[str, list[str]]:
    """Extract ordered ``[screen: LABEL]`` cue names per ``=== act_id ===`` section."""
    screens: dict[str, list[str]] = {}
    cur_act: str | None = None
    for raw in script_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("===") and line.endswith("==="):
            cur_act = line.strip("=").strip()
            screens[cur_act] = []
        elif cur_act and line.startswith("[screen:") and line.endswith("]"):
            screens[cur_act].append(line[len("[screen:") : -1].strip())
    return screens


def main() -> None:
    """Slice all 8 voice acts, layer ducked observatory drone + chimes, write timeline.json."""
    voice_wav = VIDEO_DIR / "level3_hidden_gems_voice.wav"
    voice_json = VIDEO_DIR / "level3_hidden_gems_voice.json"
    script_scr = VIDEO_DIR / "script.scr"
    out_wav = VIDEO_DIR / "level3_hidden_gems.wav"
    screen_labels = _parse_screen_labels(script_scr)

    meta = json.loads(voice_json.read_text(encoding="utf-8"))
    segments = meta.get("segments", [])
    voice_ids = [aid for aid, _ in ACT_ORDER if aid != "rooflines_flyin"]
    if len(segments) != len(voice_ids):
        raise RuntimeError(
            f"Expected {len(voice_ids)} voice segments in {voice_json}, got {len(segments)}"
        )

    seg_by_act = dict(zip(voice_ids, segments, strict=True))
    voice_mono = _load_voice_48k_mono(voice_wav)
    voice_dur = len(voice_mono) / SR

    flyin_samples = int(round((FLYIN_FRAMES / FPS) * SR))
    flyin_wav = VIDEO_DIR / "rooflines_flyin_audio.wav"
    flyin_l, flyin_r = _synth_flyin_score(flyin_wav, flyin_samples)

    voice_chunks: list[np.ndarray] = []
    score_chunks_l: list[np.ndarray] = []
    score_chunks_r: list[np.ndarray] = []
    speech_masks: list[np.ndarray] = []
    timeline_acts: list[dict[str, object]] = []
    chime_events: list[tuple[int, float]] = []
    cursor_samples = 0
    flyin_start_s = 0
    flyin_end_s = 0

    for idx, (aid, mp4_name) in enumerate(ACT_ORDER):
        if aid == "rooflines_flyin":
            n_frames = FLYIN_FRAMES
            target_samples = flyin_samples
            flyin_start_s = cursor_samples
            flyin_end_s = cursor_samples + target_samples
            voice_chunks.append(np.zeros(target_samples, dtype=np.float32))
            score_chunks_l.append(flyin_l * 0.72)
            score_chunks_r.append(flyin_r * 0.72)
            speech_masks.append(np.zeros(target_samples, dtype=np.float32))
            lead_s = 0.0
            tail_s = 0.0
            local_cues: list[dict[str, object]] = []
        else:
            seg = seg_by_act[aid]
            raw_st = float(seg.get("start_sec", 0.0))
            raw_en = float(seg.get("end_sec", voice_dur))
            cues = seg.get("subsegments", [])
            lead_s = ACT_LEAD_INS.get(aid, 0.0)
            tail_s = ACT_TAIL_PADS.get(aid, 2.5)
            i0 = max(0, int(round(raw_st * SR)))
            i1 = min(len(voice_mono), int(round(raw_en * SR)))
            seg_audio = voice_mono[i0:i1]
            lead_arr = np.zeros(int(round(lead_s * SR)), dtype=np.float32)
            tail_arr = np.zeros(int(round(tail_s * SR)), dtype=np.float32)
            combined = np.concatenate([lead_arr, seg_audio, tail_arr])

            raw_dur = len(combined) / SR
            n_frames = max(30, int(round(raw_dur * FPS)))
            target_samples = int(round((n_frames / FPS) * SR))
            if len(combined) < target_samples:
                combined = np.pad(combined, (0, target_samples - len(combined)))
            else:
                combined = combined[:target_samples]

            # Duck drone by ~2.5 dB during spoken segment, swell gently during holds
            smask = np.zeros(target_samples, dtype=np.float32)
            sp_end = min(target_samples, len(lead_arr) + len(seg_audio))
            smask[len(lead_arr) : sp_end] = 1.0
            speech_masks.append(smask)
            voice_chunks.append(combined)
            score_chunks_l.append(np.zeros(target_samples, dtype=np.float32))
            score_chunks_r.append(np.zeros(target_samples, dtype=np.float32))

            chime_events.append((cursor_samples + int(0.18 * SR), ACT_CHIME_FREQS.get(aid, 329.63)))

            act_screens = screen_labels.get(aid, [])
            local_cues = []
            for ci, c in enumerate(cues if isinstance(cues, list) else []):
                if isinstance(c, dict):
                    cst = float(c.get("start_sec", c.get("start", raw_st))) - raw_st + lead_s
                    cen = float(c.get("end_sec", c.get("end", raw_en))) - raw_st + lead_s
                    fallback_lbl = act_screens[ci] if ci < len(act_screens) else ""
                    local_cues.append(
                        {
                            "action": c.get("action") or c.get("label") or fallback_lbl,
                            "local_start": round(max(0.0, cst), 3),
                            "local_end": round(max(0.0, cen), 3),
                        }
                    )

        start_global = cursor_samples / SR
        dur_s = n_frames / FPS
        timeline_acts.append(
            {
                "id": aid,
                "mp4": mp4_name,
                "start_sec": round(start_global, 4),
                "duration_sec": round(dur_s, 4),
                "n_frames": n_frames,
                "lead_in_sec": lead_s,
                "tail_pad_sec": tail_s,
                "cues": local_cues,
            }
        )
        cursor_samples += target_samples

    full_voice = np.concatenate(voice_chunks)
    full_score_l = np.concatenate(score_chunks_l)
    full_score_r = np.concatenate(score_chunks_r)
    raw_mask = np.concatenate(speech_masks)
    # Smooth ducking envelope (~0.6s moving average)
    win = max(1, int(0.6 * SR))
    step = SR // 100
    n_ds = max(1, len(raw_mask) // step)
    ds = raw_mask[: n_ds * step].reshape(n_ds, step).mean(axis=1)
    k_len = max(3, int(round(win / step)))
    kernel = np.hanning(k_len * 2 + 1).astype(np.float32)
    kernel /= kernel.sum()
    ds_smooth = np.convolve(ds, kernel, mode="same")
    duck_env_ds = 1.0 - (1.0 - 10.0 ** (-2.5 / 20.0)) * np.clip(ds_smooth, 0.0, 1.0)
    duck_env = np.interp(
        np.arange(len(full_voice), dtype=np.float32),
        np.arange(n_ds, dtype=np.float32) * step,
        duck_env_ds,
    ).astype(np.float32)

    # Crossfade observatory drone out/in smoothly across the fly-in score segment
    xf = int(round(CROSSFADE_S * SR))
    if flyin_end_s > flyin_start_s:
        s0 = max(0, flyin_start_s - xf)
        e1 = min(len(full_voice), flyin_end_s + xf)
        if flyin_start_s > s0:
            duck_env[s0:flyin_start_s] *= np.cos(
                np.linspace(0.0, math.pi * 0.5, flyin_start_s - s0, dtype=np.float32)
            )
        duck_env[flyin_start_s:flyin_end_s] = 0.0
        if e1 > flyin_end_s:
            duck_env[flyin_end_s:e1] *= np.sin(
                np.linspace(0.0, math.pi * 0.5, e1 - flyin_end_s, dtype=np.float32)
            )

    drone_l, drone_r = _synth_observatory_drone(len(full_voice))
    chime_l = np.zeros(len(full_voice), dtype=np.float32)
    chime_r = np.zeros(len(full_voice), dtype=np.float32)
    chime_len = int(2.6 * SR)
    dt_c = np.arange(chime_len, dtype=np.float64) / SR
    for idx_e, (s0, freq) in enumerate(chime_events):
        if s0 >= len(full_voice):
            continue
        s1 = min(len(full_voice), s0 + chime_len)
        ln = s1 - s0
        dt = dt_c[:ln]
        env = (1.0 - np.exp(-dt * 42.0)) * np.exp(-dt / 1.15)
        tone = (
            0.038
            * env
            * (np.sin(2.0 * math.pi * freq * dt) + 0.3 * np.sin(4.0 * math.pi * freq * dt))
        ).astype(np.float32)
        pan = 0.35 + 0.30 * (idx_e % 2)
        chime_l[s0:s1] += tone * math.sqrt(1.0 - pan)
        chime_r[s0:s1] += tone * math.sqrt(pan)

    stereo_l = np.clip(full_voice + drone_l * duck_env + chime_l + full_score_l, -0.98, 0.98)
    stereo_r = np.clip(full_voice + drone_r * duck_env + chime_r + full_score_r, -0.98, 0.98)
    interleaved = np.empty(len(full_voice) * 2, dtype=np.int16)
    interleaved[0::2] = (stereo_l * 32767.0).astype(np.int16)
    interleaved[1::2] = (stereo_r * 32767.0).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(interleaved.tobytes())

    total_frames = sum(int(a["n_frames"]) for a in timeline_acts)
    timeline = {
        "fps": FPS,
        "total_frames": total_frames,
        "total_duration_sec": round(total_frames / FPS, 4),
        "sample_rate": SR,
        "acts": timeline_acts,
    }
    TIMELINE_PATH.write_text(json.dumps(timeline, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_wav.name} & timeline.json "
        f"({total_frames} frames, {total_frames / FPS:.2f}s):"
    )
    for a in timeline_acts:
        print(
            f"  {a['id']:20s}: start={a['start_sec']:6.2f}s  "
            f"dur={a['duration_sec']:5.2f}s  frames={a['n_frames']:4d}  "
            f"cues={len(a['cues'])}"  # type: ignore[arg-type]
        )


if __name__ == "__main__":
    main()
