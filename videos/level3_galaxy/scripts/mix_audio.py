"""Build 48 kHz 8-act stereo mix (Argon III-C voice + 3D Cathedral climax) & lock timeline.json."""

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

from qhd_common import ACT_ORDER, FPS, TIMELINE_PATH, VIDEO_DIR  # noqa: E402

SR = 48000
PHI = (1.0 + math.sqrt(5.0)) / 2.0

# Extra visual breathing hold added AFTER each act's narration (in seconds)
ACT_TAIL_PADS: dict[str, float] = {
    "genesis": 2.5,
    "explosion": 3.0,
    "discernment": 2.5,
    "golden_galaxy": 5.5,        # room for deep 122x point-reveal zoom + halo orbit
    "range_sweep": 3.5,          # room to savor k=13 -> k=14 twin reveal
    "pencils_and_lucas29": 6.5,  # room for slow P0-P3 macro -> pull & pan -> mirror wing
    "coda": 4.0,                 # stillness on A and B
}
LEAD_IN_S = 1.5
CROSSFADE_S = 1.2


def _load_voice_48k_mono(voice_wav: Path) -> np.ndarray:
    """Decode voice WAV to 48 kHz float32 mono via FFmpeg."""
    proc = subprocess.run(
        [
            "ffmpeg",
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


def _load_stereo_wav_48k(wav_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a 48 kHz 16-bit stereo WAV directly via stdlib ``wave``."""
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sr != SR or ch != 2:
        raise RuntimeError(f"Expected {SR} Hz stereo in {wav_path}, got {sr} Hz {ch}ch")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    return pcm[0::2].copy(), pcm[1::2].copy()


def _synth_observatory_drone(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate warm stereo harmonic drone (A1, E2, A2, A2*phi) with gentle breathing LFO."""
    t = np.arange(n_samples, dtype=np.float64) / SR
    lfo1 = 0.72 + 0.28 * np.sin(2.0 * math.pi * 0.043 * t)
    lfo2 = 0.70 + 0.30 * np.sin(2.0 * math.pi * 0.031 * t + 1.1)
    lfo_sh = 0.55 + 0.45 * np.sin(2.0 * math.pi * 0.019 * t + 0.4)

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


def main() -> None:
    """Slice 7 voice acts, splice 40s 3D Cathedral stereo audio as Act 6b, write timeline.json."""
    voice_wav = VIDEO_DIR / "level3_galaxy_voice.wav"
    voice_json = VIDEO_DIR / "level3_galaxy_voice.json"
    cath_wav = VIDEO_DIR / "samples" / "cathedral_3d_wow_audio.wav"
    out_wav = VIDEO_DIR / "level3_galaxy.wav"

    meta = json.loads(voice_json.read_text(encoding="utf-8"))
    segments = meta.get("segments", [])
    voice_ids = [aid for aid, _mp4 in ACT_ORDER if aid != "cathedral_3d"]
    if len(segments) != len(voice_ids):
        raise RuntimeError(
            f"Expected {len(voice_ids)} voice segments in {voice_json}, got {len(segments)}"
        )

    voice_mono = _load_voice_48k_mono(voice_wav)
    voice_dur = len(voice_mono) / SR
    cath_l, cath_r = _load_stereo_wav_48k(cath_wav)
    # Trim/pad cathedral audio strictly to exact 40.0s (1200 frames)
    cath_frames = 1200
    cath_samples = int(round((cath_frames / FPS) * SR))
    if len(cath_l) < cath_samples:
        cath_l = np.pad(cath_l, (0, cath_samples - len(cath_l)))
        cath_r = np.pad(cath_r, (0, cath_samples - len(cath_r)))
    else:
        cath_l = cath_l[:cath_samples]
        cath_r = cath_r[:cath_samples]

    seg_by_act = dict(zip(voice_ids, segments, strict=True))
    act_order_map = dict(ACT_ORDER)

    voice_chunks: list[np.ndarray] = []
    cath_chunks_l: list[np.ndarray] = []
    cath_chunks_r: list[np.ndarray] = []
    timeline_acts: list[dict[str, object]] = []
    cursor_samples = 0
    cath_start_s = 0
    cath_end_s = 0

    for idx, (aid, mp4_name) in enumerate(ACT_ORDER):
        if aid == "cathedral_3d":
            n_frames = cath_frames
            target_samples = cath_samples
            cath_start_s = cursor_samples
            cath_end_s = cursor_samples + target_samples
            voice_chunks.append(np.zeros(target_samples, dtype=np.float32))
            cath_chunks_l.append(cath_l * 0.72)
            cath_chunks_r.append(cath_r * 0.72)
            lead_s = 0.0
            tail_s = 0.0
            local_cues: list[dict[str, object]] = []
        else:
            seg = seg_by_act[aid]
            raw_st = float(seg.get("start_sec", 0.0))
            raw_en = float(seg.get("end_sec", voice_dur))
            cues = seg.get("subsegments", [])
            lead_s = LEAD_IN_S if idx == 0 else 0.0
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

            voice_chunks.append(combined)
            cath_chunks_l.append(np.zeros(target_samples, dtype=np.float32))
            cath_chunks_r.append(np.zeros(target_samples, dtype=np.float32))

            local_cues = []
            for c in cues if isinstance(cues, list) else []:
                if isinstance(c, dict):
                    cst = float(c.get("start_sec", c.get("start", raw_st))) - raw_st + lead_s
                    cen = float(c.get("end_sec", c.get("end", raw_en))) - raw_st + lead_s
                    local_cues.append(
                        {
                            "action": c.get("action", c.get("label", "")),
                            "local_start": round(max(0.0, cst), 3),
                            "local_end": round(max(0.0, cen), 3),
                        }
                    )

        start_global = cursor_samples / SR
        dur_s = n_frames / FPS
        timeline_acts.append(
            {
                "id": aid,
                "mp4": act_order_map.get(aid, mp4_name),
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
    full_cath_l = np.concatenate(cath_chunks_l)
    full_cath_r = np.concatenate(cath_chunks_r)

    drone_l, drone_r = _synth_observatory_drone(len(full_voice))
    # Smoothly attenuate observatory drone to 0 during Act 6b (cathedral_3d) with 1.2s crossfades
    drone_env = np.ones(len(full_voice), dtype=np.float32)
    xf = int(round(CROSSFADE_S * SR))
    if cath_end_s > cath_start_s:
        s0 = max(0, cath_start_s - xf)
        e1 = min(len(full_voice), cath_end_s + xf)
        if cath_start_s > s0:
            drone_env[s0:cath_start_s] = np.cos(
                np.linspace(0.0, math.pi * 0.5, cath_start_s - s0, dtype=np.float32)
            )
        drone_env[cath_start_s:cath_end_s] = 0.0
        if e1 > cath_end_s:
            drone_env[cath_end_s:e1] = np.sin(
                np.linspace(0.0, math.pi * 0.5, e1 - cath_end_s, dtype=np.float32)
            )

    stereo_l = np.clip(full_voice + drone_l * drone_env + full_cath_l, -0.98, 0.98)
    stereo_r = np.clip(full_voice + drone_r * drone_env + full_cath_r, -0.98, 0.98)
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
    TIMELINE_PATH.write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    print(f"Wrote {out_wav} ({timeline['total_duration_sec']:.2f}s, {total_frames} frames)")
    for a in timeline_acts:
        print(f"  {a['id']:22s} | {a['duration_sec']:6.2f}s | {a['n_frames']:4d}f | {a['mp4']}")


if __name__ == "__main__":
    main()
