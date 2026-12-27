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

from mo_common import ACT_ORDER, FPS, TIMELINE_PATH, VIDEO_DIR  # noqa: E402

SR = 48000
PHI = (1.0 + math.sqrt(5.0)) / 2.0

ACT_LEAD_INS: dict[str, float] = {
    "the_spark": 1.2,
    "why_naive_fails": 0.6,
    "symmetry_and_speed": 0.6,
    "tier_b_provenance": 0.6,
    "cloud_and_storms": 0.6,
    "six_lenses": 0.6,
    "native_vision": 0.6,
    "epilogue_reproducibility": 0.6,
}
ACT_TAIL_PADS: dict[str, float] = {
    "the_spark": 2.5,
    "why_naive_fails": 2.5,
    "symmetry_and_speed": 2.8,
    "tier_b_provenance": 2.5,
    "cloud_and_storms": 2.5,
    "six_lenses": 3.0,
    "native_vision": 2.5,
    "epilogue_reproducibility": 4.2,
}
ACT_CHIME_FREQS: dict[str, float] = {
    "the_spark": 261.63,
    "why_naive_fails": 293.66,
    "symmetry_and_speed": 329.63,
    "tier_b_provenance": 349.23,
    "cloud_and_storms": 392.00,
    "six_lenses": 440.00,
    "native_vision": 493.88,
    "epilogue_reproducibility": 261.63,
}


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
    voice_wav = VIDEO_DIR / "level3_making_of_voice.wav"
    voice_json = VIDEO_DIR / "level3_making_of_voice.json"
    script_scr = VIDEO_DIR / "script.scr"
    out_wav = VIDEO_DIR / "level3_making_of.wav"
    screen_labels = _parse_screen_labels(script_scr)

    meta = json.loads(voice_json.read_text(encoding="utf-8"))
    segments = meta.get("segments", [])
    if len(segments) != len(ACT_ORDER):
        raise RuntimeError(
            f"Expected {len(ACT_ORDER)} voice segments in {voice_json}, got {len(segments)}"
        )

    voice_mono = _load_voice_48k_mono(voice_wav)
    voice_dur = len(voice_mono) / SR

    voice_chunks: list[np.ndarray] = []
    speech_masks: list[np.ndarray] = []
    timeline_acts: list[dict[str, object]] = []
    chime_events: list[tuple[int, float]] = []
    cursor_samples = 0

    for (aid, mp4_name), seg in zip(ACT_ORDER, segments, strict=True):
        raw_st = float(seg.get("start_sec", 0.0))
        raw_en = float(seg.get("end_sec", voice_dur))
        cues = seg.get("subsegments", [])
        lead_s = ACT_LEAD_INS.get(aid, 0.6)
        tail_s = ACT_TAIL_PADS.get(aid, 2.5)
        i0 = max(0, int(round(raw_st * SR)))
        i1 = min(len(voice_mono), int(round(raw_en * SR)))
        seg_audio = voice_mono[i0:i1]
        lead_arr = np.zeros(int(round(lead_s * SR)), dtype=np.float32)
        tail_arr = np.zeros(int(round(tail_s * SR)), dtype=np.float32)
        combined = np.concatenate([lead_arr, seg_audio, tail_arr])

        n_frames = max(30, int(round((len(combined) / SR) * FPS)))
        target_samples = int(round((n_frames / FPS) * SR))
        if len(combined) < target_samples:
            combined = np.pad(combined, (0, target_samples - len(combined)))
        else:
            combined = combined[:target_samples]

        smask = np.zeros(target_samples, dtype=np.float32)
        sp_end = min(target_samples, len(lead_arr) + len(seg_audio))
        smask[len(lead_arr) : sp_end] = 1.0
        speech_masks.append(smask)
        voice_chunks.append(combined)

        chime_events.append((cursor_samples + int(0.18 * SR), ACT_CHIME_FREQS.get(aid, 329.63)))

        act_screens = screen_labels.get(aid, [])
        local_cues: list[dict[str, object]] = []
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

        timeline_acts.append(
            {
                "id": aid,
                "mp4": mp4_name,
                "start_sec": round(cursor_samples / SR, 4),
                "duration_sec": round(n_frames / FPS, 4),
                "n_frames": n_frames,
                "lead_in_sec": lead_s,
                "tail_pad_sec": tail_s,
                "cues": local_cues,
            }
        )
        cursor_samples += target_samples

    full_voice = np.concatenate(voice_chunks)
    raw_mask = np.concatenate(speech_masks)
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

    drone_l, drone_r = _synth_observatory_drone(len(full_voice))
    chime_l = np.zeros(len(full_voice), dtype=np.float32)
    chime_r = np.zeros(len(full_voice), dtype=np.float32)
    dur_ch = int(2.6 * SR)
    dt = np.arange(dur_ch, dtype=np.float64) / SR
    cenv = (1.0 - np.exp(-dt * 45.0)) * np.exp(-dt / 0.85)
    for idx_s, freq in chime_events:
        if idx_s >= len(full_voice):
            continue
        end_s = min(len(full_voice), idx_s + dur_ch)
        ln = end_s - idx_s
        tone = (
            0.055
            * cenv[:ln]
            * (
                np.sin(2.0 * math.pi * freq * dt[:ln])
                + 0.25 * np.sin(4.0 * math.pi * freq * dt[:ln])
            )
        ).astype(np.float32)
        chime_l[idx_s:end_s] += tone * 0.85
        chime_r[idx_s:end_s] += tone * 0.95

    mix_l = full_voice + drone_l * duck_env + chime_l
    mix_r = full_voice + drone_r * duck_env + chime_r

    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-6)
    target_pk = 10.0 ** (-1.0 / 20.0)
    if peak > target_pk:
        g = target_pk / peak
        mix_l *= g
        mix_r *= g

    pcm = np.empty(len(full_voice) * 2, dtype=np.int16)
    pcm[0::2] = np.clip(mix_l * 32767.0, -32768, 32767).astype(np.int16)
    pcm[1::2] = np.clip(mix_r * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    total_frames = sum(int(a["n_frames"]) for a in timeline_acts)
    timeline = {
        "fps": FPS,
        "sample_rate": SR,
        "total_frames": total_frames,
        "total_duration_sec": round(total_frames / FPS, 4),
        "acts": timeline_acts,
    }
    TIMELINE_PATH.write_text(json.dumps(timeline, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_wav} ({total_frames / FPS:.2f}s, {total_frames} frames)")
    print(f"Locked {TIMELINE_PATH} ({len(timeline_acts)} acts)")
    for a in timeline_acts:
        print(
            f"  {a['id']:26s}: {a['duration_sec']:6.2f}s"
            f" ({a['n_frames']:4d} f, {len(a['cues'])} cues)"
        )


if __name__ == "__main__":
    main()
