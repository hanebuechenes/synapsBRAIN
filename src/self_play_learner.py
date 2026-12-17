from __future__ import annotations
import signal

import argparse
import array
import json
import math
import os
import random
import shlex
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

import sys as _sys
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in _sys.path:
    _sys.path.insert(0, _SRC_DIR)

from storage import BrainStorage
from module_registry import ModuleRegistry
from feature_tensor_tagger import extract_wide_tensor_and_features, generate_style_and_feeling_tags
from track_planner import plan_track
from loop_analyzer import ALL_STYLES, analyze_symbolic_loop, generate_and_save_loop, ensure_loops_schema


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "synaps_brain.db"
DEFAULT_KEEP_DIR = Path(__file__).resolve().parent.parent / "data" / "eval_wavs"


def _write_mono_wav_samples(wav_path: Path, samples: list[float], sample_rate: int = 44100) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array("h")
    for s in samples:
        clamped = max(-1.0, min(1.0, float(s)))
        pcm.append(int(clamped * 32767.0))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _interp_cutoff(t_sec: float, pts_t: list[float], pts_v: list[float]) -> float:
    if not pts_t:
        return 0.45
    if t_sec <= pts_t[0]:
        return pts_v[0]
    if t_sec >= pts_t[-1]:
        return pts_v[-1]
    for i in range(len(pts_t) - 1):
        t0, t1 = pts_t[i], pts_t[i + 1]
        if t0 <= t_sec <= t1:
            span = max(1e-9, t1 - t0)
            ratio = (t_sec - t0) / span
            return pts_v[i] + ratio * (pts_v[i + 1] - pts_v[i])
    return pts_v[-1]


def render_fallback_wav(
    candidate: dict[str, Any],
    project: dict[str, Any],
    target: dict[str, Any],
    context: dict[str, Any],
    wav_path: Path,
    sample_rate: int = 44100,
) -> None:
    """Synthetisiert ein reproduzierbares Test-WAV aus Pattern, Notes & Automation."""
    bpm = max(60.0, min(200.0, float(project.get("bpm", 128.0) or 128.0)))
    ppqn = max(24, int(project.get("ppqn", 96) or 96))
    time_sig = project.get("time_signature") or [4, 4]
    beats_per_bar = max(1, int(time_sig[0] if isinstance(time_sig, list) and time_sig else 4))

    pattern = candidate.get("pattern") or {}
    bars = max(1, min(16, int(pattern.get("bars", target.get("bars", 4)) or 4)))
    steps_per_bar = max(4, min(64, int(pattern.get("steps_per_bar", target.get("steps_per_bar", 16)) or 16)))
    ticks_per_bar = ppqn * beats_per_bar
    total_ticks = bars * ticks_per_bar

    seconds_per_beat = 60.0 / bpm
    total_seconds = bars * beats_per_bar * seconds_per_beat
    n_samples = max(1, int(round(total_seconds * sample_rate)))
    audio = [0.0] * n_samples

    role = str(target.get("role") or "bass").strip().lower()
    notes = pattern.get("notes") or []
    steps = pattern.get("steps") or []

    auto_events = [
        ev for ev in (pattern.get("param_automation") or [])
        if str(ev.get("param", "")).lower() == "cutoff"
    ]
    auto_events.sort(key=lambda e: int(e.get("tick", 0)))
    pts_t: list[float] = []
    pts_v: list[float] = []
    for ev in auto_events:
        pts_t.append(min(total_seconds, max(0.0, (int(ev.get("tick", 0)) / float(max(1, total_ticks))) * total_seconds)))
        pts_v.append(max(0.08, min(0.95, float(ev.get("value", 0.45) or 0.45))))
    if pts_t:
        if pts_t[0] > 0.0:
            pts_t = [0.0] + pts_t
            pts_v = [pts_v[0]] + pts_v
        if pts_t[-1] < total_seconds:
            pts_t = pts_t + [total_seconds]
            pts_v = pts_v + [pts_v[-1]]

    if notes:
        for n in notes:
            start_tick = int(n.get("tick", 0))
            dur_ticks = max(1, int(n.get("duration_ticks", ppqn // 4)))
            midi = int(n.get("midi", 41))
            vel = max(0.05, min(1.0, float(n.get("velocity", 0.8))))

            t0 = (start_tick / float(max(1, total_ticks))) * total_seconds
            dur_s = max(0.02, (dur_ticks / float(max(1, total_ticks))) * total_seconds)
            i0 = max(0, min(n_samples - 1, int(t0 * sample_rate)))
            i1 = max(i0 + 1, min(n_samples, int((t0 + dur_s) * sample_rate)))

            freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
            decay_tau = max(0.02, dur_s * 0.65)
            for idx in range(i0, i1):
                lt = (idx - i0) / float(sample_rate)
                att = min(1.0, lt / 0.004)
                env = math.exp(-lt / decay_tau) * att
                phase = 2.0 * math.pi * freq * lt
                if role == "dub_chord":
                    tone = (
                        0.50 * math.sin(phase)
                        + 0.30 * math.sin(phase * 1.498)
                        + 0.20 * math.sin(phase * 2.0)
                    )
                else:
                    frac = (lt * freq) - math.floor(0.5 + lt * freq)
                    saw = 2.0 * frac
                    tone = 0.60 * math.sin(phase) + 0.40 * saw
                audio[idx] += tone * env * (vel * 0.28)
    else:
        step_dur_s = total_seconds / float(max(1, bars * steps_per_bar))
        for st in steps:
            step_idx = int(st.get("step", 0))
            vel = max(0.05, min(1.0, float(st.get("velocity", 0.8))))
            t0 = step_idx * step_dur_s
            i0 = max(0, min(n_samples - 1, int(t0 * sample_rate)))
            i1 = max(i0 + 1, min(n_samples, int((t0 + min(0.25, step_dur_s * 1.4)) * sample_rate)))
            rng_step = random.Random(step_idx + 101)
            prev_n = 0.0
            for idx in range(i0, i1):
                lt = (idx - i0) / float(sample_rate)
                if role == "kick":
                    f_inst = 48.0 + 95.0 * math.exp(-lt / 0.035)
                    env = math.exp(-lt / 0.14)
                    val = math.sin(2.0 * math.pi * f_inst * lt) * env * (vel * 0.55)
                elif role == "hat":
                    noise = rng_step.gauss(0.0, 1.0)
                    hp = noise - prev_n * 0.85
                    prev_n = noise
                    env = math.exp(-lt / 0.03)
                    val = hp * env * (vel * 0.25)
                else:
                    freq = 165.0 if role == "snare" else 240.0
                    env = math.exp(-lt / 0.07)
                    val = math.sin(2.0 * math.pi * freq * lt) * env * (vel * 0.35)
                audio[idx] += val

    filtered: list[float] = []
    y_prev = 0.0
    for i in range(n_samples):
        cur_t = i / float(sample_rate)
        cutoff = _interp_cutoff(cur_t, pts_t, pts_v)
        fc = 140.0 + (cutoff ** 1.7) * 7500.0
        alpha = 1.0 - math.exp(-2.0 * math.pi * fc / float(sample_rate))
        y_prev = y_prev + alpha * (audio[i] - y_prev)
        filtered.append(y_prev)

    _write_mono_wav_samples(wav_path, filtered, sample_rate=sample_rate)


def render_candidate_wav(
    candidate: dict[str, Any],
    project: dict[str, Any],
    target: dict[str, Any],
    context: dict[str, Any],
    wav_path: Path,
    render_cmd_template: str | None = None,
) -> bool:
    """Rendert einen Kandidaten über ein externes Kommando oder den internen Fallback-Synthesizer."""
    if not render_cmd_template:
        render_fallback_wav(candidate, project, target, context, wav_path)
        return wav_path.exists()

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(
            {
                "candidate": candidate,
                "project": project,
                "target": target,
                "context": context,
            },
            tf,
        )
        pattern_json_path = tf.name

    try:
        cmd_str = render_cmd_template.format(
            pattern_json=shlex.quote(pattern_json_path),
            wav_out=shlex.quote(str(wav_path)),
            bpm=shlex.quote(str(project.get("bpm", 128.0))),
            dsp_module=shlex.quote(str(target.get("dsp_module", ""))),
            role=shlex.quote(str(target.get("role", ""))),
            seed=shlex.quote(str(candidate.get("seed", 0))),
        )
        proc = subprocess.run(cmd_str, shell=True, capture_output=True, text=True, timeout=30)
        return proc.returncode == 0 and wav_path.exists()
    except Exception:
        return False
    finally:
        try:
            os.remove(pattern_json_path)
        except OSError:
            pass


def _parse_wav_chunks_raw(wav_path: Path) -> tuple[int, int, int, int, bytes]:
    import struct

    raw = wav_path.read_bytes()
    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Ungueltige WAV-Datei: {wav_path}")

    fmt_tag = 1
    channels = 1
    sample_rate = 44100
    bits_per_sample = 16
    data_bytes = b""

    pos = 12
    n_bytes = len(raw)
    while pos + 8 <= n_bytes:
        chunk_id = raw[pos:pos + 4]
        chunk_sz = struct.unpack_from("<I", raw, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = min(n_bytes, chunk_start + chunk_sz)
        if chunk_id == b"fmt " and chunk_sz >= 16 and chunk_start + 16 <= n_bytes:
            fmt_tag, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw, chunk_start
            )
        elif chunk_id == b"data":
            data_bytes = raw[chunk_start:chunk_end]
        pos = chunk_start + chunk_sz + (chunk_sz & 1)

    return fmt_tag, channels, sample_rate, bits_per_sample, data_bytes


def _read_mono_float_samples(wav_path: Path) -> tuple[list[float], int]:
    import array

    fmt_tag, n_channels, sample_rate, bits_per_sample, raw = _parse_wav_chunks_raw(wav_path)
    if n_channels < 1 or not raw:
        return [], sample_rate

    if fmt_tag == 3 and bits_per_sample == 32:
        arr = array.array("f")
        arr.frombytes(raw[: (len(raw) // 4) * 4])
        frames = len(arr) // n_channels
        mono = [
            sum(arr[f * n_channels + ch] for ch in range(n_channels)) / n_channels
            for f in range(frames)
        ]
        return mono, sample_rate

    if fmt_tag == 1 and bits_per_sample == 16:
        arr = array.array("h")
        arr.frombytes(raw[: (len(raw) // 2) * 2])
        frames = len(arr) // n_channels
        mono = [
            sum(arr[f * n_channels + ch] / 32768.0 for ch in range(n_channels)) / n_channels
            for f in range(frames)
        ]
        return mono, sample_rate

    if fmt_tag == 1 and bits_per_sample == 32:
        arr = array.array("i")
        arr.frombytes(raw[: (len(raw) // 4) * 4])
        frames = len(arr) // n_channels
        mono = [
            sum(arr[f * n_channels + ch] / 2147483648.0 for ch in range(n_channels)) / n_channels
            for f in range(frames)
        ]
        return mono, sample_rate

    if fmt_tag == 1 and bits_per_sample == 8:
        arr = array.array("B")
        arr.frombytes(raw)
        frames = len(arr) // n_channels
        mono = [
            sum((arr[f * n_channels + ch] / 128.0) - 1.0 for ch in range(n_channels)) / n_channels
            for f in range(frames)
        ]
        return mono, sample_rate

    raise ValueError(f"Nicht unterstuetztes WAV-Format fmt={fmt_tag}, bits={bits_per_sample}")


def _goertzel_power(samples: list[float], sample_rate: int, f_low: float, f_high: float, bins: int = 8) -> float:
    n = len(samples)
    if n == 0 or bins <= 0:
        return 0.0
    total = 0.0
    for b in range(bins):
        frac = (b + 0.5) / float(bins)
        freq = f_low + frac * max(1.0, f_high - f_low)
        w = 2.0 * math.pi * freq / float(max(1, sample_rate))
        coeff = 2.0 * math.cos(w)
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for x in samples:
            s0 = x + coeff * s1 - s2
            s2 = s1
            s1 = s0
        power = s1 * s1 + s2 * s2 - coeff * s1 * s2
        total += max(0.0, power)
    return total / float(n)


def analyze_wav(
    wav_path: Path,
    pattern: dict[str, Any],
    neighbor_tracks: list[Any],
) -> dict[str, Any]:
    """Extrahiert Kern-Audio-Features aus einer WAV-Datei (mit optionalem NumPy-Beschleuniger)."""
    if _np is not None:
        fmt_tag, n_channels, sample_rate, bits_per_sample, raw = _parse_wav_chunks_raw(wav_path)
        if n_channels < 1 or not raw:
            data = _np.zeros(0, dtype=_np.float64)
        elif fmt_tag == 3 and bits_per_sample == 32:
            usable = (len(raw) // 4) * 4
            data = _np.frombuffer(raw[:usable], dtype="<f4").astype(_np.float64)
        elif fmt_tag == 1 and bits_per_sample == 16:
            usable = (len(raw) // 2) * 2
            data = _np.frombuffer(raw[:usable], dtype="<i2").astype(_np.float64) / 32768.0
        elif fmt_tag == 1 and bits_per_sample == 32:
            usable = (len(raw) // 4) * 4
            data = _np.frombuffer(raw[:usable], dtype="<i4").astype(_np.float64) / 2147483648.0
        elif fmt_tag == 1 and bits_per_sample == 8:
            data = _np.frombuffer(raw, dtype=_np.uint8).astype(_np.float64) / 128.0 - 1.0
        else:
            raise ValueError(f"Nicht unterstuetztes WAV-Format fmt={fmt_tag}, bits={bits_per_sample}")

        if n_channels > 1 and len(data) >= n_channels:
            data = data.reshape(-1, n_channels).mean(axis=1)

        if len(data) == 0:
            return {
                "rms": 0.0,
                "peak": 0.0,
                "clipping": False,
                "sub_energy": 0.0,
                "kick_overlap": 0.0,
                "spectral_centroid": 0.0,
                "onset_density": 0.0,
            }

        rms = float(_np.sqrt(_np.mean(data ** 2)))
        peak = float(_np.max(_np.abs(data)))
        clipping = bool(peak >= 0.995)

        freqs = _np.fft.rfftfreq(len(data), d=1.0 / float(max(1, sample_rate)))
        mag = _np.abs(_np.fft.rfft(data))
        total_power = float(_np.sum(mag ** 2)) + 1e-12
        sub_mask = (freqs >= 20.0) & (freqs <= 95.0)
        sub_energy = float(_np.sum(mag[sub_mask] ** 2)) / total_power
        spectral_centroid = float(_np.sum(freqs * mag) / (_np.sum(mag) + 1e-12))

        frame_len = max(64, int(0.02 * sample_rate))
        n_frames = len(data) // frame_len
        if n_frames >= 2:
            frames = data[: n_frames * frame_len].reshape(n_frames, frame_len)
            f_rms = _np.sqrt(_np.mean(frames ** 2, axis=1))
            diffs = _np.maximum(0.0, _np.diff(f_rms))
            thresh = max(0.02, float(_np.mean(diffs) + _np.std(diffs)))
            onsets = int(_np.sum(diffs > thresh))
            onset_density = float(onsets) / max(1.0, len(data) / float(sample_rate))
        else:
            onset_density = 0.0

        bars = max(1, int(pattern.get("bars", 4) or 4))
        spb = max(4, int(pattern.get("steps_per_bar", 16) or 16))
        total_steps = bars * spb
        kick_step_set: set[int] = set()
        for nt in neighbor_tracks or []:
            if isinstance(nt, dict) and "kick" in f"{nt.get('role') or ''} {nt.get('name') or ''}".lower():
                for st in nt.get("active_steps") or []:
                    if isinstance(st, int):
                        for b in range(bars):
                            kick_step_set.add(b * spb + (st % spb))

        kick_overlap = 0.0
        if kick_step_set and total_steps > 0:
            step_samples = len(data) / float(total_steps)
            kick_power = 0.0
            for st_idx in kick_step_set:
                s0 = int(st_idx * step_samples)
                s1 = min(len(data), int((st_idx + 1) * step_samples))
                if s1 > s0:
                    kick_power += float(_np.sum(data[s0:s1] ** 2))
            kick_overlap = min(1.0, kick_power / total_power)

        return {
            "rms": round(rms, 5),
            "peak": round(peak, 5),
            "clipping": clipping,
            "sub_energy": round(sub_energy, 5),
            "kick_overlap": round(kick_overlap, 5),
            "spectral_centroid": round(spectral_centroid, 2),
            "onset_density": round(onset_density, 4),
        }

    # Pure-Python-Pfad (ohne NumPy)
    samples, sample_rate = _read_mono_float_samples(wav_path)
    if not samples:
        return {
            "rms": 0.0,
            "peak": 0.0,
            "clipping": False,
            "sub_energy": 0.0,
            "kick_overlap": 0.0,
            "spectral_centroid": 0.0,
            "onset_density": 0.0,
        }

    n_s = len(samples)
    total_power = sum(x * x for x in samples) + 1e-12
    rms = math.sqrt(total_power / float(n_s))
    peak = max(abs(x) for x in samples)
    clipping = bool(peak >= 0.995)

    sub_p = _goertzel_power(samples, sample_rate, 20.0, 95.0, bins=6) * n_s
    mid_p = _goertzel_power(samples, sample_rate, 95.0, 1200.0, bins=8) * n_s
    hi_p = _goertzel_power(samples, sample_rate, 1200.0, 6500.0, bins=8) * n_s
    band_sum = sub_p + mid_p + hi_p + 1e-12
    sub_energy = min(1.0, sub_p / band_sum)
    spectral_centroid = (55.0 * sub_p + 550.0 * mid_p + 2800.0 * hi_p) / band_sum

    frame_len = max(64, int(0.02 * sample_rate))
    frame_rms_list: list[float] = []
    for idx in range(0, n_s - frame_len + 1, frame_len):
        chunk = samples[idx : idx + frame_len]
        frame_rms_list.append(math.sqrt(sum(c * c for c in chunk) / float(frame_len)))

    if len(frame_rms_list) >= 2:
        diffs = [max(0.0, frame_rms_list[i + 1] - frame_rms_list[i]) for i in range(len(frame_rms_list) - 1)]
        mean_d = sum(diffs) / float(len(diffs))
        var_d = sum((d - mean_d) ** 2 for d in diffs) / float(len(diffs))
        thresh = max(0.02, mean_d + math.sqrt(var_d))
        onsets = sum(1 for d in diffs if d > thresh)
        onset_density = float(onsets) / max(1.0, n_s / float(sample_rate))
    else:
        onset_density = 0.0

    bars = max(1, int(pattern.get("bars", 4) or 4))
    spb = max(4, int(pattern.get("steps_per_bar", 16) or 16))
    total_steps = bars * spb
    kick_step_set: set[int] = set()
    for nt in neighbor_tracks or []:
        if isinstance(nt, dict) and "kick" in f"{nt.get('role') or ''} {nt.get('name') or ''}".lower():
            for st in nt.get("active_steps") or []:
                if isinstance(st, int):
                    for b in range(bars):
                        kick_step_set.add(b * spb + (st % spb))

    kick_overlap = 0.0
    if kick_step_set and total_steps > 0:
        step_samples = n_s / float(total_steps)
        kick_power = 0.0
        for st_idx in kick_step_set:
            s0 = int(st_idx * step_samples)
            s1 = min(n_s, int((st_idx + 1) * step_samples))
            if s1 > s0:
                kick_power += sum(samples[k] * samples[k] for k in range(s0, s1))
        kick_overlap = min(1.0, kick_power / total_power)

    return {
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "clipping": clipping,
        "sub_energy": round(sub_energy, 5),
        "kick_overlap": round(kick_overlap, 5),
        "spectral_centroid": round(spectral_centroid, 2),
        "onset_density": round(onset_density, 4),
    }


def compute_reward(metrics: dict[str, Any], role: str, goal_profile: str) -> float:
    """Berechnet einen Reward-Score im Bereich 0.0..1.0 anhand der Audio-Features."""
    if metrics.get("clipping"):
        return 0.10

    rms = float(metrics.get("rms", 0.0))
    peak = float(metrics.get("peak", 0.0))
    sub_energy = float(metrics.get("sub_energy", 0.0))
    kick_overlap = float(metrics.get("kick_overlap", 0.0))
    centroid = float(metrics.get("spectral_centroid", 1000.0))
    onset_density = float(metrics.get("onset_density", 0.0))

    score = 0.70

    if rms < 0.015:
        score -= 0.20
    elif 0.05 <= rms <= 0.35:
        score += 0.10
    if peak > 0.95:
        score -= 0.15

    if role in {"bass", "dub_chord"} and kick_overlap > 0.15:
        score -= min(0.25, (kick_overlap - 0.15) * 0.8)
    elif kick_overlap <= 0.08:
        score += 0.05

    if role == "bass":
        if 0.12 <= sub_energy <= 0.80:
            score += 0.10
        else:
            score -= 0.08
    elif goal_profile == "hypnotic":
        if centroid <= 1800.0 and onset_density <= 8.0:
            score += 0.08
        elif centroid > 3200.0:
            score -= 0.08
    elif goal_profile == "kinetic":
        if centroid >= 900.0 and onset_density >= 2.0:
            score += 0.08

    return round(max(0.0, min(1.0, score)), 4)



def _pattern_to_symbolic_events(pattern: dict[str, Any], ppqn: int = 96, steps_per_bar: int = 16) -> list[dict[str, Any]]:
    notes = pattern.get("notes") or []
    steps = pattern.get("steps") or []
    ticks_per_step = max(1.0, float(ppqn * 4) / float(max(4, steps_per_bar)))
    events: list[dict[str, Any]] = []
    if isinstance(notes, list) and notes:
        for n in notes:
            if not isinstance(n, dict):
                continue
            tick = float(n.get("tick", 0) or 0)
            dur_ticks = float(n.get("duration_ticks", ticks_per_step * 0.5) or (ticks_per_step * 0.5))
            midi_val = int(n.get("midi", n.get("note", 48)) or 48)
            vel_raw = float(n.get("velocity", 0.8) or 0.8)
            vel_midi = int(max(1, min(127, vel_raw * 127.0 if vel_raw <= 1.0 else vel_raw)))
            events.append({
                "step": round(tick / ticks_per_step, 3),
                "note": max(12, min(120, midi_val)),
                "velocity": vel_midi,
                "duration_steps": round(max(0.125, dur_ticks / ticks_per_step), 3),
            })
    elif isinstance(steps, list) and steps:
        for st in steps:
            if not isinstance(st, dict):
                continue
            step_idx = float(st.get("step", 0) or 0)
            vel_raw = float(st.get("velocity", 0.8) or 0.8)
            vel_midi = int(max(1, min(127, vel_raw * 127.0 if vel_raw <= 1.0 else vel_raw)))
            events.append({
                "step": round(step_idx, 3),
                "note": int(st.get("note", 36) or 36),
                "velocity": vel_midi,
                "duration_steps": float(st.get("duration_steps", 0.5) or 0.5),
            })
    return events


def passes_symbolic_precheck(
    pattern: dict[str, Any],
    role: str,
    bpm: float,
    ppqn: int = 96,
) -> tuple[bool, str, dict[str, Any]]:
    """Symbolischer/MIDI-Gate vor dem Audio-Render."""
    bars = max(1, min(16, int(pattern.get("bars", 4) or 4)))
    spb = max(4, min(64, int(pattern.get("steps_per_bar", 16) or 16)))
    events = _pattern_to_symbolic_events(pattern, ppqn=ppqn, steps_per_bar=spb)
    if not events:
        return False, "empty_symbolic_events", {}

    features, _ = analyze_symbolic_loop(
        events,
        bpm=bpm,
        bars=bars,
        steps_per_bar=spb,
        role_hint=role,
    )
    meta = {
        "loop_type": features.loop_type,
        "style": features.style,
        "step_density": features.step_density,
        "offbeat_ratio": features.offbeat_ratio,
        "pitch_span": features.pitch_span,
        "energy_score": features.energy_score,
        "pattern_sig": features.pattern_sig,
    }
    norm_role = (role or "").strip().lower()
    if features.note_count <= 0:
        return False, "zero_notes", meta
    if features.step_density > 0.95:
        return False, "excessive_density", meta
    if norm_role in {"bass", "bassline", "melody"} and features.pitch_span == 0 and features.note_count > 4:
        return False, "static_monotone_line", meta
    return True, "ok", meta


def curate_loops_cycle(
    db_path: str | Path,
    min_per_bucket: int = 3,
    prune_low_energy_below: float = 0.08,
    max_generated_per_cycle: int = 6,
) -> dict[str, Any]:
    """Re-analysiert Loops, entfernt Duplikate/schwache Eintraege mit Mindestschutz und fuelt Luecken."""
    import sqlite3

    p_db = Path(db_path)
    if not p_db.exists():
        return {"skipped": "db_missing"}

    reanalyzed = 0
    deduped = 0
    pruned = 0
    generated = 0

    conn = sqlite3.connect(str(p_db), timeout=15.0)
    try:
        ensure_loops_schema(conn)
        rows = conn.execute(
            "SELECT id, name, loop_type, style, bpm, bars, steps_per_bar, energy_score, pattern_sig, payload_json "
            "FROM loops ORDER BY id ASC"
        ).fetchall()

        bucket_counts: dict[tuple[str, str], int] = {}
        seen_sigs: set[str] = set()
        candidates_to_delete: list[tuple[int, str, str, str]] = []

        for row_id, name, ltype, style, bpm, bars, spb, energy, sig, payload_raw in rows:
            events: list[dict[str, Any]] = []
            if isinstance(payload_raw, str) and payload_raw.strip():
                try:
                    pl = json.loads(payload_raw)
                    if isinstance(pl, dict) and isinstance(pl.get("events"), list):
                        events = pl["events"]
                except Exception:
                    events = []

            if events:
                feat, norm_pl = analyze_symbolic_loop(
                    events,
                    bpm=float(bpm or 126.0),
                    bars=int(bars or 2),
                    steps_per_bar=int(spb or 16),
                    style_hint=str(style) if style else None,
                    role_hint=str(ltype) if ltype else None,
                )
                new_sig = feat.pattern_sig
                new_energy = float(feat.energy_score)
                new_type = feat.loop_type
                new_style = feat.style
                if (new_sig != sig) or (abs(new_energy - float(energy or 0.0)) > 1e-4) or (new_type != ltype) or (new_style != style):
                    conn.execute(
                        "UPDATE loops SET loop_type=?, style=?, energy_score=?, pattern_sig=?, payload_json=? WHERE id=?",
                        (new_type, new_style, new_energy, new_sig, json.dumps(norm_pl), int(row_id)),
                    )
                    reanalyzed += 1
                ltype, style, energy, sig = new_type, new_style, new_energy, new_sig

            b_key = (str(style or "deep_techno"), str(ltype or "bassline"))
            bucket_counts[b_key] = bucket_counts.get(b_key, 0) + 1

            if sig and sig in seen_sigs:
                candidates_to_delete.append((int(row_id), b_key[0], b_key[1], "duplicate_sig"))
            else:
                if sig:
                    seen_sigs.add(sig)
                if float(energy or 0.0) < prune_low_energy_below:
                    candidates_to_delete.append((int(row_id), b_key[0], b_key[1], "low_energy"))

        for row_id, b_style, b_type, reason in candidates_to_delete:
            b_key = (b_style, b_type)
            if bucket_counts.get(b_key, 0) > max(1, int(min_per_bucket)):
                conn.execute("DELETE FROM loops WHERE id=?", (row_id,))
                bucket_counts[b_key] -= 1
                if reason == "duplicate_sig":
                    deduped += 1
                else:
                    pruned += 1

        conn.commit()
    finally:
        conn.close()

    # Luecken bei Kernstilen/-rollen auffuellen
    core_styles = [s for s in ("dub_techno", "deep_techno", "minimal_hypnotic") if s in ALL_STYLES]
    core_roles = ("rhythm", "bassline", "melody", "chord_stab")
    for st_name in core_styles:
        for rl_name in core_roles:
            if generated >= max_generated_per_cycle:
                break
            cur_cnt = bucket_counts.get((st_name, rl_name), 0)
            if cur_cnt < min_per_bucket:
                generate_and_save_loop(
                    name=f"auto_{st_name}_{rl_name}_{int(time.time())}_{generated}",
                    style_hint=st_name,
                    bpm=124.0 if st_name == "dub_techno" else 128.0,
                    bars=2,
                    steps_per_bar=16,
                    db_path=p_db,
                )
                generated += 1
                bucket_counts[(st_name, rl_name)] = cur_cnt + 1

    return {
        "reanalyzed": reanalyzed,
        "deduped": deduped,
        "pruned": pruned,
        "generated": generated,
    }


def run_self_play_batch(
    storage: BrainStorage,
    iterations: int = 6,
    base_seed: int = 500000,
    render_cmd: str | None = None,
    keep_top: int = 3,
    keep_dir: Path = DEFAULT_KEEP_DIR,
    registry: ModuleRegistry | None = None,
) -> list[dict[str, Any]]:
    """Erzeugt Kandidaten, rendert WAVs, misst Features und speichert Ergebnisse in SQLite."""
    scenarios = [
        ("bassline", "bass", "spacedrone", "F", "minor", "hypnotic", 130.0),
        ("dub_chords", "dub_chord", "dub_chord", "F", "minor", "kinetic", 126.0),
        ("melody", "melody", "spacedrone", "D", "dorian", "hypnotic", 128.0),
        ("drums", "perc", "perc_poly", "F", "minor", "kinetic", 132.0),
    ]

    own_registry = False
    if registry is None:
        db_p = getattr(storage, "db_path", None) or "/opt/synapsBrain/data/synaps_brain.db"
        registry = ModuleRegistry(db_p)
        own_registry = True
    sync_summary = registry.sync_discovered(probe_params=False)
    quarantined_names = {
        str(q.get("module_name", "")).lower()
        for q in sync_summary.get("quarantined", [])
    }

    top_records: list[tuple[float, Path, dict[str, Any]]] = []
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="synaps_eval_") as tmp_str:
        tmp_dir = Path(tmp_str)

        for i in range(max(1, iterations)):
            task, role, scenario_mod, key_name, scale_name, profile, bpm = scenarios[i % len(scenarios)]
            explore_pick = registry.select_module_for_role(role)
            use_explore = (i % 3 == 2) or (scenario_mod.lower() in quarantined_names)
            if use_explore and explore_pick:
                dsp_mod = str(explore_pick["module_name"])
            else:
                dsp_mod = scenario_mod
            seed = int(base_seed) + i * 17
            payload = {
                "protocol_version": 1,
                "task": task,
                "seed": seed,
                "variant_count": 2,
                "project": {
                    "bpm": bpm,
                    "ppqn": 96,
                    "time_signature": [4, 4],
                    "key": key_name,
                    "scale": scale_name,
                    "goal_profile": profile,
                },
                "target": {
                    "bars": 4,
                    "steps_per_bar": 16,
                    "dsp_module": dsp_mod,
                    "role": role,
                },
                "context": {
                    "neighbor_tracks": [
                        {
                            "id": "trk_kick",
                            "name": "Deep Kick",
                            "role": "kick",
                            "active_steps": [0, 4, 8, 12],
                        }
                    ],
                    "current_params": {"cutoff": 0.44},
                },
            }

            _, resp = plan_track(payload)
            candidates = resp.get("candidates") or []
            if not candidates:
                continue

            cand = candidates[0]
            summary = str(cand.get("summary") or "")
            sig_tag = summary.split("[", 1)[1].split("]", 1)[0] if "[" in summary and "]" in summary else f"{role}:{dsp_mod}"
            pattern_sig = f"{role}:{sig_tag}"

            wav_tmp = tmp_dir / f"eval_{i:03d}_{seed}.wav"
            try:
                ok = render_candidate_wav(
                    candidate=cand,
                    project=payload["project"],
                    target=payload["target"],
                    context=payload["context"],
                    wav_path=wav_tmp,
                    render_cmd_template=render_cmd,
                )
            except Exception as exc:
                q_info = registry.record_outcome(dsp_mod, success=False, error_msg=f"render_exc: {exc}")
                if q_info.get("quarantined"):
                    quarantined_names.add(dsp_mod.lower())
                continue
            if not ok or not wav_tmp.exists():
                q_info = registry.record_outcome(dsp_mod, success=False, error_msg="render failed or wav missing")
                if q_info.get("quarantined"):
                    quarantined_names.add(dsp_mod.lower())
                continue

            try:
                metrics = analyze_wav(wav_tmp, cand.get("pattern") or {}, payload["context"]["neighbor_tracks"])
                reward = compute_reward(metrics, role=role, goal_profile=profile)
            except Exception as exc:
                q_info = registry.record_outcome(dsp_mod, success=False, error_msg=f"analyze_exc: {exc}")
                if q_info.get("quarantined"):
                    quarantined_names.add(dsp_mod.lower())
                continue

            registry.record_outcome(dsp_mod, success=True, reward=reward)

            kept_path_str = ""
            if keep_top > 0:
                keep_dir.mkdir(parents=True, exist_ok=True)
                target_keep = keep_dir / f"top_{role}_{seed}_r{reward:.3f}.wav"
                top_records.append(
                    (
                        reward,
                        target_keep,
                        {
                            "src": wav_tmp,
                            "metrics": metrics,
                            "seed": seed,
                            "role": role,
                            "profile": profile,
                            "sig": pattern_sig,
                        },
                    )
                )
                top_records.sort(key=lambda item: item[0], reverse=True)

                kept_slice = top_records[:keep_top]
                existing_kept = {item[1] for item in kept_slice}
                for existing_wav in keep_dir.glob("*.wav"):
                    if existing_wav not in existing_kept:
                        try:
                            existing_wav.unlink()
                        except OSError:
                            pass
                # Verdrängte Einträge aus top_records entfernen, damit sie nicht erneut geschrieben werden
                top_records = kept_slice

                for rank_idx, (r_val, k_path, info) in enumerate(top_records[:keep_top]):
                    if info["src"].exists() and not k_path.exists():
                        k_path.write_bytes(info["src"].read_bytes())
                    if rank_idx == 0 and info["seed"] == seed:
                        kept_path_str = str(k_path)

            eval_id = storage.record_wav_evaluation(
                ts=time.time(),
                seed=seed,
                dsp_module=dsp_mod,
                role=role,
                goal_profile=profile,
                bpm=bpm,
                key_name=key_name,
                scale_name=scale_name,
                pattern_sig=pattern_sig,
                metrics=metrics,
                reward_score=reward,
                kept_wav_path=kept_path_str,
            )
            results.append(
                {
                    "eval_id": eval_id,
                    "seed": seed,
                    "role": role,
                    "pattern_sig": pattern_sig,
                    "reward": reward,
                    "metrics": metrics,
                }
            )

    if own_registry:
        registry.close()
    return results



def _sleep_interruptible(seconds: float, stop_flag: list[bool]) -> None:
    remaining = max(0.0, float(seconds))
    step = 0.25
    while remaining > 0.0 and not stop_flag[0]:
        chunk = step if remaining > step else remaining
        time.sleep(chunk)
        remaining -= chunk


_CURATOR_LOCK = threading.Lock()


def _write_curation_snapshot(db_path: str | Path, result: dict[str, Any]) -> None:
    snap_path = Path(db_path).resolve().parent / "last_loop_curation.json"
    payload = {"ts": time.time(), "last_run": result}
    tmp_path = snap_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp_path.replace(snap_path)


def _start_background_loop_curator(
    db_path: str,
    stop_flag: list[bool],
    interval_sec: float = 120.0,
) -> threading.Thread | None:
    if interval_sec <= 0:
        return None

    def _curator_worker() -> None:
        while not stop_flag[0]:
            _sleep_interruptible(interval_sec, stop_flag)
            if stop_flag[0]:
                break
            if not _CURATOR_LOCK.acquire(blocking=False):
                continue
            try:
                res = curate_loops_cycle(db_path)
                _write_curation_snapshot(db_path, res)
                print(f"[loop-curator] autonomer Lauf abgeschlossen: {json.dumps(res, default=str)}", flush=True)
            except Exception as exc:
                print(f"[loop-curator] Fehler im Hintergrundlauf: {exc}", flush=True)
            finally:
                _CURATOR_LOCK.release()

    t = threading.Thread(target=_curator_worker, name="synaps-loop-curator", daemon=True)
    t.start()
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomer Self-Play-WAV-Evaluator für synapsBrain")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Pfad zur SQLite-Datenbank")
    parser.add_argument("--iterations", type=int, default=6, help="Anzahl der Testläufe")
    parser.add_argument("--seed", type=int, default=500000, help="Basis-Seed")
    parser.add_argument("--render-cmd", default=None, help="Optionales externes Render-Kommando")
    parser.add_argument("--keep-decisions", type=int, default=2500, help="Maximale Anzahl Einträge in brain_decisions")
    parser.add_argument("--keep-top", type=int, default=3, help="Anzahl der besten WAVs unter data/eval_wavs/")
    parser.add_argument("--loop", action="store_true", help="Endlos im Loop laufen bis SIGTERM/SIGINT")
    parser.add_argument("--sleep", type=float, default=5.0, help="Pause in Sekunden zwischen Loop-Durchlaeufen")
    args = parser.parse_args()
    _stop = [False]
    def _handle_sig(signum, frame):
        _stop[0] = True
    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    _curator_interval = float(os.environ.get("SYNAPSBRAIN_CURATE_INTERVAL_SEC", "120.0"))
    if getattr(args, "loop", False) and getattr(args, "db", None):
        _start_background_loop_curator(args.db, _stop, interval_sec=_curator_interval)
    while True:
        if _stop[0]:
            break

        storage = BrainStorage(args.db)
        try:
            res = run_self_play_batch(
                storage=storage,
                iterations=args.iterations,
                base_seed=args.seed,
                render_cmd=args.render_cmd,
                keep_top=args.keep_top,
            )
            print(json.dumps({"evaluated": len(res), "results": res, "stats": storage.stats()}, indent=2))
        finally:
            storage.close()
        if getattr(args, "db", None):
            _keep_dec = getattr(args, "keep_decisions", 2500)
            _pruned = prune_brain_decisions(args.db, _keep_dec)
            if _pruned:
                print(f"[pruning] brain_decisions bereinigt: -{_pruned} Zeilen (keep={_keep_dec})")



        if not getattr(args, "loop", False) or _stop[0]:
            break
        _sleep_interruptible(getattr(args, "sleep", 5.0), _stop)

def prune_brain_decisions(db_path: str, keep_rows: int = 2500) -> int:
    """Löscht ältere Einträge aus brain_decisions, sodass maximal keep_rows verbleiben."""
    if keep_rows <= 0:
        return 0
    import sqlite3
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        cur = conn.execute(
            """
            DELETE FROM brain_decisions
            WHERE id NOT IN (
                SELECT id FROM brain_decisions ORDER BY id DESC LIMIT ?
            )
            """,
            (keep_rows,),
        )
        deleted = cur.rowcount if cur.rowcount is not None and cur.rowcount > 0 else 0
        conn.commit()
        if deleted > 0:
            conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
        return deleted
    finally:
        conn.close()

if __name__ == "__main__":
    main()
