from __future__ import annotations
import sys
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
from loop_analyzer import ALL_STYLES, analyze_symbolic_loop, generate_and_save_loop, ensure_loops_schema, promote_top_candidates_to_loops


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




def _is_trim_trailing_silence_enabled(wav_path: Path) -> bool:
    candidates = [
        wav_path.parent.parent / "admin_config.json",
        Path("/opt/synapsBrain/data/admin_config.json"),
    ]
    for c in candidates:
        try:
            if c.exists():
                data = json.loads(c.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "trim_trailing_silence_enabled" in data:
                    return bool(data["trim_trailing_silence_enabled"])
        except Exception:
            continue
    return False


def trim_trailing_silence(
    wav_path: Path,
    tail_sec: float = 0.15,
    fade_sec: float = 0.015,
    peak_threshold: int = 80,
    bpm: float = 128.0,
    min_extra_beats: float = 0.0,
) -> bool:
    """Kürzt End-Stille erst nach Erreichen des nächsten vollen Taktschlags (Beat-Raster)."""
    import array
    import math
    import struct
    import wave

    if not wav_path.exists() or not wav_path.is_file():
        return False
    try:
        fmt_tag, nch, fr, bps, raw = _parse_wav_chunks_raw(wav_path)
        if fr <= 0 or nch <= 0 or not raw:
            return False

        is_float32 = (fmt_tag == 3 and bps == 32)
        sw = 4 if (fmt_tag == 1 and bps == 32) else (bps // 8 if bps in (8, 16) else 0)
        if not is_float32 and sw not in (1, 2, 4):
            return False

        if is_float32:
            usable = (len(raw) // 4) * 4
            float_samples = list(struct.unpack(f"<{usable // 4}f", raw[:usable]))
            total_frames = len(float_samples) // nch
            if total_frames <= 0:
                return False
            f_thresh = float(peak_threshold) / 32768.0
            last_active_frame = 0
            for f_idx in range(total_frames - 1, -1, -1):
                base = f_idx * nch
                if any(abs(float_samples[base + c]) > f_thresh for c in range(nch)):
                    last_active_frame = f_idx
                    break
        else:
            if sw == 2:
                samples = array.array("h")
                samples.frombytes(raw[: (len(raw) // 2) * 2])
                thresh = peak_threshold
            elif sw == 4:
                samples = array.array("i")
                samples.frombytes(raw[: (len(raw) // 4) * 4])
                thresh = peak_threshold * 65536
            else:
                samples = array.array("B")
                samples.frombytes(raw)
                thresh = max(1, peak_threshold // 128)

            total_frames = len(samples) // nch
            if total_frames <= 0:
                return False

            last_active_frame = 0
            for f_idx in range(total_frames - 1, -1, -1):
                base = f_idx * nch
                active = False
                for c in range(nch):
                    val = samples[base + c]
                    mag = abs(val) if sw != 1 else abs(val - 128)
                    if mag > thresh:
                        active = True
                        break
                if active:
                    last_active_frame = f_idx
                    break

        bpm_val = float(bpm) if bpm and float(bpm) > 20.0 else 128.0
        beat_frames = max(1.0, fr * (60.0 / bpm_val))
        min_end_frame = last_active_frame + 1 + max(0.0, float(tail_sec)) * fr + max(0.0, float(min_extra_beats)) * beat_frames
        beats_needed = max(1, int(math.ceil(min_end_frame / beat_frames)))
        keep_frames = int(round(beats_needed * beat_frames))

        min_frames = min(total_frames, int(round(beat_frames)))
        keep_frames = max(keep_frames, min_frames)
        keep_frames = min(total_frames, keep_frames)

        if keep_frames >= total_frames:
            return False

        fade_frames = min(keep_frames, max(1, int(fr * fade_sec)))
        start_fade = keep_frames - fade_frames
        tmp_out = wav_path.with_suffix(".trim.tmp.wav")

        if is_float32:
            trimmed_f = float_samples[: keep_frames * nch]
            for f_idx in range(start_fade, keep_frames):
                gain = max(0.0, min(1.0, (keep_frames - f_idx) / float(fade_frames)))
                base = f_idx * nch
                for c in range(nch):
                    trimmed_f[base + c] = float(trimmed_f[base + c] * gain)
            out_bytes = struct.pack(f"<{len(trimmed_f)}f", *trimmed_f)
            byte_rate = fr * nch * 4
            block_align = nch * 4
            data_sz = len(out_bytes)
            riff_sz = 36 + data_sz
            fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, nch, fr, byte_rate, block_align, 32)
            data_chunk = struct.pack("<4sI", b"data", data_sz) + out_bytes
            tmp_out.write_bytes(b"RIFF" + struct.pack("<I", riff_sz) + b"WAVE" + fmt_chunk + data_chunk)
        else:
            trimmed = array.array(samples.typecode, samples[: keep_frames * nch])
            for f_idx in range(start_fade, keep_frames):
                gain = max(0.0, min(1.0, (keep_frames - f_idx) / float(fade_frames)))
                base = f_idx * nch
                for c in range(nch):
                    if sw != 1:
                        trimmed[base + c] = int(round(trimmed[base + c] * gain))
                    else:
                        centered = (trimmed[base + c] - 128) * gain
                        trimmed[base + c] = int(round(max(0.0, min(255.0, 128.0 + centered))))
            with wave.open(str(tmp_out), "wb") as out_wf:
                out_wf.setnchannels(nch)
                out_wf.setsampwidth(sw)
                out_wf.setframerate(fr)
                out_wf.writeframes(trimmed.tobytes())

        os.replace(str(tmp_out), str(wav_path))
        return True
    except Exception:
        try:
            tmp_out = wav_path.with_suffix(".trim.tmp.wav")
            if tmp_out.exists():
                tmp_out.unlink()
        except Exception:
            pass
        return False

def render_candidate_wav(
    candidate: dict[str, Any],
    project: dict[str, Any],
    target: dict[str, Any],
    context: dict[str, Any],
    wav_path: Path,
    render_cmd_template: str | None = None,
) -> bool:
    """Rendert einen Kandidaten ausschließlich über das externe .so-Renderkommando (kein interner Fallback)."""
    if not render_cmd_template or not str(render_cmd_template).strip():
        return False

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
        ok_render = proc.returncode == 0 and wav_path.exists()
        if not ok_render:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
            print(
                f"[render-fail] mod={target.get('dsp_module', '')} rc={proc.returncode} "
                f"wav_exists={wav_path.exists()} err={err_tail!r}",
                file=sys.stderr,
            )
        if ok_render:
            trim_trailing_silence(wav_path, bpm=float(project.get('bpm', 128.0) or 128.0))
        return ok_render
    except Exception as exc:
        import sys as _sys
        print(
            f"[render-exc] mod={target.get('dsp_module', '')} exc={exc!r}",
            file=_sys.stderr,
            flush=True,
        )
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


_RECENT_PATTERN_SIGS: dict[str, list[str]] = {}

def compute_reward(
    metrics: dict[str, Any],
    role: str,
    goal_profile: str,
    novelty_penalty: float = 0.0,
) -> float:
    """Berechnet einen gewichteten Reward-Score (0.0..1.0) aus Audio- und Kontext-Metriken."""
    if metrics.get("clipping"):
        return 0.08

    role_key = (role or "").strip().lower()
    profile_key = (goal_profile or "").strip().lower()

    rms = max(0.0, float(metrics.get("rms", 0.0) or 0.0))
    peak = max(0.0, float(metrics.get("peak", 0.0) or 0.0))
    sub_energy = max(0.0, min(1.0, float(metrics.get("sub_energy", 0.0) or 0.0)))
    kick_overlap = max(0.0, min(1.0, float(metrics.get("kick_overlap", 0.0) or 0.0)))
    centroid = max(0.0, float(metrics.get("spectral_centroid", 0.0) or 0.0))
    onset_density = max(0.0, float(metrics.get("onset_density", 0.0) or 0.0))

    if peak <= 1e-6 or rms <= 1e-6:
        return 0.05

    # 1. Peak-Headroom-Score (Zielkorridor 0.70..0.90, Kick darf etwas höher)
    if role_key == "kick":
        peak_lo, peak_hi = (0.72, 0.96)
    elif role_key == "melody":
        peak_lo, peak_hi = (0.16, 0.90)
    else:
        peak_lo, peak_hi = (0.70, 0.90)
    if peak_lo <= peak <= peak_hi:
        peak_score = 1.0
    elif peak < peak_lo:
        peak_score = max(0.0, 1.0 - ((peak_lo - peak) / peak_lo) ** 1.15 * 1.45)
    else:
        over = min(0.25, peak - peak_hi)
        peak_score = max(0.0, 1.0 - over * 4.5)

    # 2. RMS- & Crest-Factor-Balance (verhindert flache Dauersättigung wie Nadel-Transienten)
    rms_target_lo, rms_target_hi = {
        "kick": (0.14, 0.36),
        "bass": (0.12, 0.32),
        "dub_chord": (0.14, 0.30),
        "melody": (0.11, 0.28),
    }.get(role_key, (0.10, 0.32))
    if rms_target_lo <= rms <= rms_target_hi:
        rms_score = 1.0
    elif rms < rms_target_lo:
        rms_score = max(0.0, rms / max(1e-6, rms_target_lo))
    else:
        rms_score = max(0.0, 1.0 - (rms - rms_target_hi) * 3.0)

    crest = peak / max(1e-6, rms)
    crest_lo, crest_hi = {
        "kick": (2.2, 6.2),
        "bass": (2.0, 5.5),
        "dub_chord": (2.4, 6.8),
        "melody": (2.5, 7.5),
    }.get(role_key, (2.0, 7.0))
    if crest_lo <= crest <= crest_hi:
        crest_score = 1.0
    elif crest < crest_lo:
        crest_score = max(0.0, crest / max(1e-6, crest_lo))
    else:
        crest_score = max(0.0, 1.0 - (crest - crest_hi) * 0.22)

    # 3. Spektrale & Maskierungs-Passung je Rolle
    if role_key in ("kick", "bass"):
        sub_score = min(1.0, sub_energy / 0.45) if sub_energy < 0.45 else max(0.3, 1.0 - (sub_energy - 0.85) * 1.5)
        overlap_score = max(0.0, 1.0 - max(0.0, kick_overlap - 0.35) * 1.6)
        spec_score = 0.65 * sub_score + 0.35 * overlap_score
    elif role_key == "dub_chord":
        overlap_score = max(0.0, 1.0 - max(0.0, kick_overlap - 0.15) * 2.2)
        if 180.0 <= centroid <= 2400.0:
            cent_score = 1.0
        elif centroid < 180.0:
            cent_score = max(0.15, centroid / 180.0)
        else:
            cent_score = max(0.25, 1.0 - (centroid - 2400.0) / 3500.0)
        spec_score = 0.55 * overlap_score + 0.45 * cent_score
    elif role_key == "melody":
        overlap_score = max(0.0, 1.0 - max(0.0, kick_overlap - 0.12) * 2.0)
        if 320.0 <= centroid <= 4200.0:
            cent_score = 1.0
        elif centroid < 320.0:
            cent_score = max(0.1, centroid / 320.0)
        else:
            cent_score = max(0.3, 1.0 - (centroid - 4200.0) / 4500.0)
        spec_score = 0.45 * overlap_score + 0.55 * cent_score
    else:
        spec_score = max(0.0, 1.0 - max(0.0, kick_overlap - 0.25) * 1.5)

    # 4. Rhythmische Dichte & Goal-Profile
    onset_lo, onset_hi = {
        "kick": (0.8, 4.5),
        "bass": (1.0, 8.0),
        "dub_chord": (0.4, 5.5),
        "melody": (1.2, 9.0),
    }.get(role_key, (0.5, 9.0))
    if onset_lo <= onset_density <= onset_hi:
        rhythm_score = 1.0
    elif onset_density < onset_lo:
        rhythm_score = max(0.2, onset_density / max(0.1, onset_lo))
    else:
        rhythm_score = max(0.25, 1.0 - (onset_density - onset_hi) / 10.0)

    profile_bonus = 0.0
    if profile_key == "hypnotic":
        if centroid <= 1800.0 and onset_density <= 8.0:
            profile_bonus = 0.05
        elif centroid > 3200.0:
            profile_bonus = -0.05
    elif profile_key == "kinetic":
        if centroid >= 900.0 and onset_density >= 2.0:
            profile_bonus = 0.05

    penalty_cap = 0.38 if role_key == "kick" else 0.25
    penalty = max(0.0, min(penalty_cap, float(novelty_penalty or 0.0)))
    if role_key == "kick" and profile_bonus > 0.0 and penalty > 0.0:
        profile_bonus = 0.0
    # synapsbrain_kick_decap_v1
    kick_decap = 0.0
    if role_key == "kick" and penalty <= 0.0:
        if sub_energy > 0.90:
            kick_decap += min(0.08, (sub_energy - 0.90) * 0.65)
        if rms > 0.28:
            kick_decap += min(0.06, (rms - 0.28) * 0.75)
        if crest < 3.0:
            kick_decap += min(0.05, (3.0 - crest) * 0.08)
    weighted = (
        0.34 * peak_score
        + 0.16 * rms_score
        + 0.12 * crest_score
        + 0.24 * spec_score
        + 0.14 * rhythm_score
        + profile_bonus
        - penalty
        - kick_decap
    )
    return round(max(0.0, min(1.0, weighted)), 4)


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
    bars = max(1, min(64, int(pattern.get("bars", 4) or 4)))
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


def _exec_locked(conn, sql, params=(), retries=6):
    for i in range(retries):
        try:
            return conn.execute(sql, params)
        except sqlite3.OperationalError as e:
            if "locked" not in str(e).lower() and "busy" not in str(e).lower():
                raise
            if i == retries - 1:
                raise
            time.sleep(min(2.0, 0.2 * (2 ** i)))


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

    conn = sqlite3.connect(str(p_db), timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA journal_mode=WAL;"); conn.execute("PRAGMA synchronous=NORMAL;"); conn.execute("PRAGMA wal_autocheckpoint=1000;")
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
                sig_conflict = False
                if new_sig and new_sig != sig:
                    if new_sig in seen_sigs:
                        sig_conflict = True
                    else:
                        holder = conn.execute(
                            "SELECT id FROM loops WHERE pattern_sig=? AND id!=? LIMIT 1",
                            (new_sig, int(row_id)),
                        ).fetchone()
                        if holder is not None:
                            sig_conflict = True

                if sig_conflict:
                    b_key_c = (str(new_style or style or "deep_techno"), str(new_type or ltype or "bassline"))
                    bucket_counts[b_key_c] = bucket_counts.get(b_key_c, 0) + 1
                    candidates_to_delete.append((int(row_id), b_key_c[0], b_key_c[1], "duplicate_sig"))
                    continue

                if (new_sig != sig) or (abs(new_energy - float(energy or 0.0)) > 1e-4) or (new_type != ltype) or (new_style != style):
                    try:
                        _exec_locked(
                            conn,
                            "UPDATE loops SET loop_type=?, style=?, energy_score=?, pattern_sig=?, payload_json=? WHERE id=?",
                            (new_type, new_style, new_energy, new_sig, json.dumps(norm_pl), int(row_id)),
                        )
                        reanalyzed += 1
                    except sqlite3.IntegrityError:
                        b_key_c = (str(new_style or style or "deep_techno"), str(new_type or ltype or "bassline"))
                        bucket_counts[b_key_c] = bucket_counts.get(b_key_c, 0) + 1
                        candidates_to_delete.append((int(row_id), b_key_c[0], b_key_c[1], "duplicate_sig"))
                        continue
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
                _exec_locked(conn, "DELETE FROM loops WHERE id=? AND COALESCE(is_anchor, 0) = 0", (row_id,))
                bucket_counts[b_key] -= 1
                if reason == "duplicate_sig":
                    deduped += 1
                else:
                    pruned += 1

        for _attempt in range(5):
            try:
                conn.commit()
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() or _attempt == 4:
                    raise
                time.sleep(0.25 * (_attempt + 1))
    finally:
        conn.close()

    # Aktive Stile aus admin_config.json laden (Fallback: alle bekannten ALL_STYLES)
    active_styles: list[str] = list(ALL_STYLES)
    cfg_file = p_db.parent / "admin_config.json"
    if cfg_file.exists():
        try:
            _cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(_cfg_data, dict) and isinstance(_cfg_data.get("active_styles"), list):
                _cleaned = [
                    str(s).strip().lower().replace(" ", "_")
                    for s in _cfg_data["active_styles"]
                    if str(s).strip()
                ]
                if _cleaned:
                    active_styles = list(dict.fromkeys(_cleaned))
        except Exception:
            active_styles = list(ALL_STYLES)

    # Klare Trennung zwischen Beat/Rhythm/Phrase und Melodie/Harmony
    beat_phrase_roles = ("rhythm", "bassline", "phrase")
    melody_harmony_roles = ("melody", "chord_stab")
    role_to_gen_role = {
        "rhythm": "rhythm",
        "bassline": "bassline",
        "phrase": "rhythm",
        "melody": "melody",
        "chord_stab": "chord_stab",
    }

    # Erst Beats/Phrasen über alle aktiven Stile aufbauen, danach Melodie/Harmonie ergänzen
    bar_cycle = (2, 4, 8, 16)
    _slot = int(time.time() // 60) % len(bar_cycle)
    _melody_first = (int(time.time() // 60) % 2) == 0
    ordered_passes = (
        (
            ("melody_harmony", melody_harmony_roles, bar_cycle[(_slot + 1) % len(bar_cycle)]),
            ("beat_phrase", beat_phrase_roles, bar_cycle[_slot]),
        )
        if _melody_first
        else (
            ("beat_phrase", beat_phrase_roles, bar_cycle[_slot]),
            ("melody_harmony", melody_harmony_roles, bar_cycle[(_slot + 1) % len(bar_cycle)]),
        )
    )
    for group_name, grp_roles, grp_bars in ordered_passes:
        if generated >= max_generated_per_cycle:
            break
        for rl_name in grp_roles:
            if generated >= max_generated_per_cycle:
                break
            for st_name in active_styles:
                if generated >= max_generated_per_cycle:
                    break
                cur_cnt = bucket_counts.get((st_name, rl_name), 0)
                if cur_cnt < min_per_bucket:
                    bpm_val = 124.0 if "dub" in st_name else (142.0 if any(k in st_name for k in ("hard", "schranz", "tekno", "psy")) else 128.0)
                    gen_role = role_to_gen_role.get(rl_name, "rhythm")
                    var_seed = random.SystemRandom().randint(100000, 99999999) + generated * 131
                    saved_loop = generate_and_save_loop(
                        name=f"auto_{group_name}_{st_name}_{rl_name}_{int(time.time())}_{generated}",
                        role=gen_role,
                        style_hint=st_name,
                        bpm=bpm_val,
                        bars=grp_bars,
                        steps_per_bar=16,
                        seed=var_seed,
                        db_path=p_db,
                        existing_sigs=seen_sigs,
                        max_retries=12,
                    )
                    if saved_loop and saved_loop.get("id") is not None:
                        generated += 1
                        bucket_counts[(st_name, rl_name)] = cur_cnt + 1

    try:
        import json as _json
        cfg_file = Path("/opt/synapsBrain/data/admin_config.json")
        cfg = _json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        if cfg.get("promote_enabled", True):
            promo_res = promote_top_candidates_to_loops(
                db_path=p_db,
                pool_limit=int(cfg.get("promote_pool_limit", 100) or 100),
                top_k=int(cfg.get("promote_top_k", 10) or 10),
                min_score=float(cfg.get("promote_min_score", 0.0) or 0.0),
                existing_sigs=seen_sigs,
            )
            print(f"[learner] promote: {promo_res}", flush=True)
    except Exception as exc:
        print(f"[learner] promote error: {exc}", flush=True)
    return {
        "reanalyzed": reanalyzed,
        "deduped": deduped,
        "pruned": pruned,
        "generated": generated,
    }


def _select_curator_loop_for_wav(
    db_path: str | Path,
    role: str,
    bpm: float,
    style_hint: str = "",
    seed: int = 0,
) -> dict[str, Any] | None:
    """Wählt aus der loops-Tabelle anhand der Wave-Tab-Filter aus admin_config.json einen Loop aus."""
    import random
    import sqlite3

    p_db = Path(db_path)
    if not p_db.exists():
        return None

    cfg: dict[str, Any] = {}
    cfg_path = p_db.resolve().parent / "admin_config.json"
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
        except Exception:
            cfg = {}

    enabled_raw = cfg.get("loop_selector_enabled", 0)
    enabled = enabled_raw is True or str(enabled_raw).strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return None

    sel_type = str(cfg.get("loop_selector_type", "auto") or "auto").strip().lower()
    sel_style = str(cfg.get("loop_selector_style", "all") or "all").strip().lower()
    try:
        min_energy = max(0.0, float(cfg.get("loop_selector_min_energy", 0.0) or 0.0))
    except Exception:
        min_energy = 0.0
    try:
        bpm_tol = max(0.0, float(cfg.get("loop_selector_bpm_tol", 0.0) or 0.0))
    except Exception:
        bpm_tol = 0.0
    sel_mode = str(cfg.get("loop_selector_mode", "top_energy") or "top_energy").strip().lower()
    if sel_mode not in {"top_energy", "newest", "random", "diverse"}:
        sel_mode = "top_energy"

    role_norm = str(role or "").strip().lower()
    role_to_types: dict[str, list[str]] = {
        "kick": ["rhythm", "drums", "kick"],
        "bass": ["bassline", "bass"],
        "dub_chord": ["chord_stab", "chords", "chord", "dub_chord"],
        "melody": ["melody", "lead", "arp"],
        "perc": ["rhythm", "drums", "perc"],
        "hat": ["rhythm", "drums", "hat"],
        "atmosphere": ["melody", "chord_stab", "rhythm", "atmo", "atmosphere", "drone", "pad"],
        "fx": ["chord_stab", "melody", "rhythm", "fx", "texture"],
    }

    conn = sqlite3.connect(str(p_db), timeout=15.0)
    try:
        conn.row_factory = sqlite3.Row
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='loops'").fetchall()
        }
        if "loops" not in tables:
            return None

        where: list[str] = ["COALESCE(energy_score, 0.0) >= ?"]
        params: list[Any] = [min_energy]

        effective_style = ""
        if sel_style and sel_style != "all":
            effective_style = sel_style
        elif style_hint and str(style_hint).strip().lower() not in {"", "all", "auto"}:
            effective_style = str(style_hint).strip().lower()

        if effective_style:
            where.append("LOWER(COALESCE(style, '')) = ?")
            params.append(effective_style)

        target_types: list[str] = []
        if sel_type and sel_type not in {"any", "all"}:
            if sel_type == "auto":
                target_types = role_to_types.get(role_norm, [])
            else:
                target_types = [sel_type]

        if target_types:
            placeholders = ",".join("?" for _ in target_types)
            where.append(f"LOWER(COALESCE(loop_type, '')) IN ({placeholders})")
            params.extend(target_types)

        sql = (
            "SELECT id, name, loop_type, style, bpm, bars, steps_per_bar, energy_score, pattern_sig, payload_json "
            "FROM loops WHERE " + " AND ".join(where) + " ORDER BY energy_score DESC, id DESC LIMIT 64"
        )
        rows = conn.execute(sql, params).fetchall()

        # Falls auto-Typfilter nichts trifft: nur auf passende Typen ausweichen, nie auf notenlose rhythm-Loops bei Melodie/Bass/Chord
        if not rows and sel_type == "auto" and target_types:
            role_fallback_types: dict[str, list[str]] = {
                "melody": ["melody", "lead", "arp", "chord_stab", "pad", "drone"],
                "bass": ["bassline", "bass", "sub_bass"],
                "dub_chord": ["chord_stab", "chords", "chord", "dub_chord", "pad"],
            }
            alt_types = role_fallback_types.get(role_norm)
            if role_norm in role_fallback_types and not alt_types:
                rows = []
            elif alt_types:
                base_where = [w for w in where if "loop_type" not in w]
                base_params = params[: len(params) - len(target_types)]
                ph = ",".join("?" for _ in alt_types)
                sql_fb = (
                    "SELECT id, name, loop_type, style, bpm, bars, steps_per_bar, energy_score, pattern_sig, payload_json "
                    "FROM loops WHERE "
                    + " AND ".join(base_where + [f"LOWER(COALESCE(loop_type, '')) IN ({ph})"])
                    + " ORDER BY energy_score DESC, id DESC LIMIT 64"
                )
                rows = conn.execute(sql_fb, base_params + alt_types).fetchall()
            else:
                fallback_where = [w for w in where if "loop_type" not in w]
                fallback_params = params[: len(params) - len(target_types)]
                sql_fb = (
                    "SELECT id, name, loop_type, style, bpm, bars, steps_per_bar, energy_score, pattern_sig, payload_json "
                    "FROM loops WHERE " + " AND ".join(fallback_where) + " ORDER BY energy_score DESC, id DESC LIMIT 64"
                )
                rows = conn.execute(sql_fb, fallback_params).fetchall()
    finally:
        conn.close()

    filtered: list[dict[str, Any]] = []
    for row in rows:
        l_bpm = float(row["bpm"] or 0.0)
        if bpm_tol > 0.0 and l_bpm > 0.0 and bpm > 0.0:
            if abs(l_bpm - float(bpm)) > bpm_tol:
                continue
        events: list[dict[str, Any]] = []
        automation: list[dict[str, Any]] = []
        raw_pl = row["payload_json"]
        if isinstance(raw_pl, str) and raw_pl.strip():
            try:
                pl = json.loads(raw_pl)
                if isinstance(pl, dict):
                    if isinstance(pl.get("events"), list):
                        events = pl["events"]
                    if isinstance(pl.get("automation"), list):
                        automation = pl["automation"]
            except Exception:
                events = []
        if not events:
            continue
        if role_norm in {"melody", "bass", "dub_chord"}:
            has_pitch = any(
                isinstance(ev, dict)
                and any(
                    isinstance(ev.get(k), (int, float))
                    and not isinstance(ev.get(k), bool)
                    and ev.get(k) == ev.get(k)
                    and abs(float(ev.get(k))) != float("inf")
                    for k in ("midi", "note", "pitch")
                )
                for ev in events
            )
            if not has_pitch:
                continue
        filtered.append(
            {
                "id": int(row["id"]),
                "name": str(row["name"] or ""),
                "loop_type": str(row["loop_type"] or ""),
                "style": str(row["style"] or ""),
                "bpm": l_bpm,
                "bars": int(row["bars"] or 4),
                "steps_per_bar": int(row["steps_per_bar"] or 16),
                "energy_score": float(row["energy_score"] or 0.0),
                "pattern_sig": str(row["pattern_sig"] or f"loop_{row['id']}"),
                "events": events,
                "automation": automation,
            }
        )

    if not filtered:
        return None

    if sel_mode == "newest":
        filtered.sort(key=lambda x: x["id"], reverse=True)
        return filtered[0]
    if sel_mode == "random":
        rng = random.Random(int(seed) if seed else None)
        return rng.choice(filtered)
    # synaps_loop_diversity_v1
    # Breiterer Pool + flachere Gewichtung + leichter ID-Phasenversatz zwischen kick und perc
    pool_n = min(len(filtered), 24)
    ranked = sorted(filtered, key=lambda x: (x["energy_score"], x["id"]), reverse=True)[:pool_n]
    if len(ranked) > 1:
        role_salt = 0x9E3779B9 if role_norm == "perc" else 0x85EBCA6B
        pick_rng = random.Random(((int(seed) if seed else 0) * 1315423911) ^ role_salt ^ time.time_ns())
        weights = []
        for i, item in enumerate(ranked):
            w = 1.0 / (1.0 + i * 0.18)
            if role_norm == "kick" and item["id"] % 2 == 1:
                w *= 1.15
            elif role_norm == "perc" and item["id"] % 2 == 0:
                w *= 1.15
            weights.append(w)
        chosen = pick_rng.choices(ranked, weights=weights, k=1)[0]
    else:
        chosen = ranked[0]
    print(
        f"[loop-selector] role={role_norm} type={chosen['loop_type']} style={chosen['style']} "
        f"bpm={chosen['bpm']} energy={chosen['energy_score']:.3f} mode={sel_mode} -> id={chosen['id']} ({chosen['name']})",
        flush=True,
    )
    return chosen


def _pop_kept_pattern_for_wav(db_path: str | Path, role: str) -> dict[str, Any] | None:
    """Holt den höchstbewerteten, noch nicht für WAV genutzten 'kept'-Kandidaten aus Stufe 1."""
    import json as _json
    import sqlite3 as _sqlite3

    p = Path(db_path)
    if not p.exists():
        return None
    try:
        conn = _sqlite3.connect(str(p), timeout=10.0)
        conn.row_factory = _sqlite3.Row
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pattern_candidates'"
        ).fetchone()
        if not has_tbl:
            conn.close()
            return None
        row = conn.execute(
            """
            SELECT id, pattern_sig, role, style, generator, key_name, scale_name, bpm, bars, steps_per_bar, score, payload_json
            FROM pattern_candidates
            WHERE status = 'kept' AND used_for_wav = 0 AND role = ?
            ORDER BY score DESC, id DESC
            LIMIT 1
            """,
            (str(role or "").strip().lower(),),
        ).fetchone()
        conn.close()
        if row is None:
            return None
        payload = _json.loads(row["payload_json"] or "{}")
        return {
            "id": int(row["id"]),
            "pattern_sig": str(row["pattern_sig"]),
            "role": str(row["role"]),
            "style": str(row["style"]),
            "generator": str(row["generator"]),
            "key_name": str(row["key_name"]),
            "scale_name": str(row["scale_name"]),
            "bpm": float(row["bpm"]),
            "score": float(row["score"]),
            "events": payload.get("events") or [],
            "automation": payload.get("automation") or [],
        }
    except Exception:
        return None

def _load_self_play_scenarios(db_path: str | Path) -> list[tuple[str, str, str, str, str, float]]:
    import sqlite3 as _sq
    fallback = [
        ("drums", "kick", "F", "minor", "kinetic", 130.0),
        ("bassline", "bass", "F", "minor", "hypnotic", 130.0),
        ("dub_chords", "dub_chord", "A", "minor", "kinetic", 125.0),
        ("melody", "melody", "D", "dorian", "hypnotic", 128.0),
        ("drums", "perc", "F", "minor", "kinetic", 132.0),
        ("drums", "hat", "E", "minor", "chaotic", 136.0),
    ]
    p = Path(db_path)
    if not p.exists():
        return fallback
    try:
        c = _sq.connect(str(p), timeout=10.0)
        has_tbl = c.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='self_play_scenarios'"
        ).fetchone()
        if not has_tbl:
            c.close()
            return fallback
        rows = c.execute(
            """
            SELECT task, role, base_key, base_scale, profile, base_bpm
            FROM self_play_scenarios
            WHERE enabled = 1
            ORDER BY sort_order ASC, id ASC
            """
        ).fetchall()
        c.close()
        out = [
            (
                str(r[0]).strip(),
                str(r[1]).strip(),
                str(r[2]).strip() or "F",
                str(r[3]).strip() or "minor",
                str(r[4]).strip() or "hypnotic",
                float(r[5] if r[5] is not None else 128.0),
            )
            for r in rows
            if r and str(r[0]).strip() and str(r[1]).strip()
        ]
        return out or fallback
    except Exception:
        return fallback


def run_self_play_batch(
    storage: BrainStorage,
    iterations: int = 6,
    base_seed: int | None = None,
    render_cmd: str | None = None,
    keep_top: int = 3,
    keep_dir: Path = DEFAULT_KEEP_DIR,
    registry: ModuleRegistry | None = None,
    min_keep_reward: float = 0.0,
    keep_per_role: bool = False,
    seed_mode: str | None = None,
) -> list[dict[str, Any]]:
    """Erzeugt Kandidaten, rendert WAVs, misst Features und speichert Ergebnisse in SQLite."""
    _db_for_scen = getattr(storage, "db_path", None) or "/opt/synapsBrain/data/synaps_brain.db"
    scenarios = _load_self_play_scenarios(_db_for_scen)
    style_pool = [str(s) for s in (ALL_STYLES or ("deep_techno", "dub_techno", "minimal_hypnotic", "psytrance"))]
    key_pool = ("F", "A", "C", "G", "D", "E", "A#", "F#")
    scale_pool = ("minor", "dorian", "phrygian", "harmonic_minor")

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
    import re as _re
    keep_dir_path = Path(keep_dir)
    if keep_top > 0 and keep_dir_path.exists():
        for existing_wav in keep_dir_path.glob("*.wav"):
            if not existing_wav.is_file():
                continue
            m_rew = _re.search(r"_r(-?[0-9]+(?:\.[0-9]+)?)\.wav$", existing_wav.name)
            try:
                ex_rew = float(m_rew.group(1)) if m_rew else float(min_keep_reward)
            except ValueError:
                ex_rew = float(min_keep_reward)
            parts = existing_wav.stem.split("_")
            ex_role = parts[1] if len(parts) > 1 else ""
            ex_seed = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else -1
            top_records.append(
                (
                    ex_rew,
                    existing_wav.resolve(),
                    {
                        "src": existing_wav.resolve(),
                        "metrics": {},
                        "seed": ex_seed,
                        "role": ex_role,
                        "profile": "",
                        "sig": "",
                    },
                )
            )
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="synaps_eval_") as tmp_str:
        tmp_dir = Path(tmp_str)

        for i in range(max(1, iterations)):
            task, role, base_key, base_scale, profile, base_bpm = scenarios[i % len(scenarios)]
            _eff_base = int(base_seed) if base_seed is not None else random.SystemRandom().randint(100000, 99999999)
            rot_style = style_pool[(i + _eff_base) % len(style_pool)] if style_pool else profile
            key_name = base_key if (i % 2 == 0) else key_pool[(i + _eff_base // 17) % len(key_pool)]
            scale_name = base_scale if (i % 3 != 1) else scale_pool[(i + _eff_base) % len(scale_pool)]
            bpm = round(base_bpm + (((i * 3) % 9) - 4) * 0.5, 1)
            role_pick = registry.select_module_for_role(role)
            dsp_mod = str(role_pick.get("module_name", "")).strip() if isinstance(role_pick, dict) else ""
            if not dsp_mod:
                raise RuntimeError(f"Kein DSP-Modul für Rolle '{role}' verfügbar.")
            _sm = str(seed_mode or os.environ.get("SYNAPSBRAIN_SEED_MODE") or "random").strip().lower()
            if _sm not in {"random", "salt_step", "seq"}:
                _sm = "random"
            if _sm == "seq":
                seed = _eff_base + i * 17
            elif _sm == "salt_step":
                _run_salt = (int(time.time() * 1000) // 2500) % 100000
                seed = _eff_base + _run_salt * 997 + i * 17
            else:
                seed = random.SystemRandom().randint(100000, 99999999)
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
                    "goal_profile": rot_style,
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
            _db_candidate = getattr(storage, "db_path", "/opt/synapsBrain/data/synaps_brain.db")
            _sel_loop = _select_curator_loop_for_wav(
                _db_candidate,
                role=role,
                bpm=float(payload["project"].get("bpm", 128.0) or 128.0),
                style_hint=str(payload["project"].get("goal_profile", "") or ""),
                seed=int(seed),
            )
            _kept_pat = None if _sel_loop else _pop_kept_pattern_for_wav(_db_candidate, role)
            if _sel_loop:
                pattern_sig = f"loop:{_sel_loop['id']}:{_sel_loop['pattern_sig']}"
                _pat_dict = dict(cand.get("pattern") or {})
                _pat_dict.pop("notes", None)
                _pat_dict.pop("steps", None)
                _pat_dict["events"] = _sel_loop["events"]
                if _sel_loop["automation"]:
                    _pat_dict["automation"] = _sel_loop["automation"]
                _pat_dict["bars"] = _sel_loop["bars"]
                _pat_dict["steps_per_bar"] = _sel_loop["steps_per_bar"]
                _pat_dict["source_stage"] = "curator_loop"
                _pat_dict["loop_id"] = _sel_loop["id"]
                _pat_dict["loop_type"] = _sel_loop["loop_type"]
                _pat_dict["loop_style"] = _sel_loop["style"]
                cand["pattern"] = _pat_dict
                cand["summary"] = f"{cand.get('summary') or role} [loop:{_sel_loop['id']}:{_sel_loop['name']}]"
            elif _kept_pat:
                pattern_sig = _kept_pat["pattern_sig"]
                _pat_dict = dict(cand.get("pattern") or {})
                _pat_dict["events"] = _kept_pat["events"]
                _pat_dict["automation"] = _kept_pat["automation"]
                _pat_dict["source_stage"] = "stage1_kept"
                _pat_dict["generator"] = _kept_pat["generator"]
                cand["pattern"] = _pat_dict
                cand["summary"] = f"{cand.get('summary') or role} [stage1:{_kept_pat['generator']}:{pattern_sig}]"
            else:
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
                _hist = _RECENT_PATTERN_SIGS.setdefault(role, [])
                _dup_count = sum(1 for _s in _hist[-12:] if _s == pattern_sig)
                _novelty_pen = min(0.18, _dup_count * 0.045)
                _hist.append(pattern_sig)
                if len(_hist) > 64:
                    del _hist[:-64]
                reward = compute_reward(metrics, role=role, goal_profile=profile, novelty_penalty=_novelty_pen)
            except Exception as exc:
                q_info = registry.record_outcome(dsp_mod, success=False, error_msg=f"analyze_exc: {exc}")
                if q_info.get("quarantined"):
                    quarantined_names.add(dsp_mod.lower())
                continue

            registry.record_outcome(dsp_mod, success=True, reward=reward)

            kept_path_str = ""
            if keep_top > 0 and float(reward) >= float(min_keep_reward):
                keep_dir_res = Path(keep_dir).resolve()
                keep_dir_res.mkdir(parents=True, exist_ok=True)
                safe_mod = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(dsp_mod or "mod"))[:24]
                stamp_ms = int(time.time() * 1000) % 100000000
                target_keep = (keep_dir_res / f"top_{role}_{seed}_{safe_mod}_{stamp_ms}_{i}_r{reward:.3f}.wav").resolve()
                _dup_idx = 1
                while target_keep.exists() or any(item[1] == target_keep for item in top_records):
                    target_keep = (keep_dir_res / f"top_{role}_{seed}_{safe_mod}_{stamp_ms}_{i}_{_dup_idx}_r{reward:.3f}.wav").resolve()
                    _dup_idx += 1
                # Bis zu 3 Varianten derselben (role, seed)-Kombination behalten, nur den schwächsten bei Bedarf verdrängen
                existing_same = [
                    idx for idx, rec in enumerate(top_records)
                    if str(rec[2].get("role", "")) == str(role)
                    and int(rec[2].get("seed", -999999)) == int(seed)
                ]
                skip_append = False
                if len(existing_same) >= 1:
                    worst_idx = min(existing_same, key=lambda idx: float(top_records[idx][0]))
                    worst_rew = float(top_records[worst_idx][0])
                    if float(reward) < worst_rew:
                        skip_append = True
                    else:
                        prev_path = top_records[worst_idx][1]
                        if prev_path and Path(prev_path).exists() and Path(prev_path) != target_keep:
                            try:
                                Path(prev_path).unlink()
                            except OSError:
                                pass
                        top_records.pop(worst_idx)

                if not skip_append:
                    top_records.append(
                        (
                            reward,
                            target_keep,
                            {
                                "src": Path(wav_tmp).resolve(),
                                "metrics": metrics,
                                "seed": seed,
                                "role": role,
                                "profile": rot_style,
                                "sig": pattern_sig,
                                "is_current": True,
                            },
                        )
                    )
                _sel_mode = os.environ.get("SYNAPSBRAIN_SELECTION_MODE", "diverse")
                if _sel_mode == "random":
                    _shuffled = list(top_records)
                    random.SystemRandom().shuffle(_shuffled)
                    kept_slice = _shuffled[:keep_top]
                elif _sel_mode == "top_reward":
                    top_records.sort(key=lambda item: item[0], reverse=True)
                    if keep_per_role:
                        _per_role_counts: dict[str, int] = {}
                        kept_slice = []
                        for _item in top_records:
                            _r_name = str(_item[2].get("role") or "")
                            _cnt = _per_role_counts.get(_r_name, 0)
                            if _cnt < keep_top:
                                kept_slice.append(_item)
                                _per_role_counts[_r_name] = _cnt + 1
                    else:
                        kept_slice = top_records[:keep_top]
                else:
                    # diverse: bunte Mischung über Rollen/Seeds (leicht nach Reward gewichtet, aber nicht auf Klone/Top-Score begrenzt)
                    _buckets: dict[str, list] = {}
                    for _item in sorted(top_records, key=lambda it: (float(it[0]) + random.SystemRandom().uniform(-0.15, 0.15)), reverse=True):
                        _r_name = str(_item[2].get("role") or "other")
                        _buckets.setdefault(_r_name, []).append(_item)
                    _role_keys = sorted(_buckets.keys())
                    _pick = []
                    _idx = 0
                    while len(_pick) < keep_top and any(_buckets[rk] for rk in _role_keys):
                        _rk = _role_keys[_idx % len(_role_keys)]
                        if _buckets[_rk]:
                            _pick.append(_buckets[_rk].pop(0))
                        _idx += 1
                    kept_slice = _pick
                existing_kept = {item[1].resolve() for item in kept_slice}
                for existing_wav in keep_dir_res.glob("*.wav"):
                    if existing_wav.resolve() not in existing_kept:
                        try:
                            existing_wav.unlink()
                        except OSError:
                            pass
                # Verdrängte Einträge aus top_records entfernen, damit sie nicht erneut geschrieben werden
                top_records = kept_slice

                for rank_idx, (r_val, k_path, info) in enumerate(top_records[:keep_top]):
                    src_p = Path(info["src"])
                    if src_p.exists() and src_p.resolve() != k_path.resolve() and not k_path.exists():
                        k_path.write_bytes(src_p.read_bytes())
                    if info.get("is_current") and info["seed"] == seed and k_path.exists():
                        kept_path_str = str(k_path)

            eval_id = storage.record_wav_evaluation(
                ts=time.time(),
                seed=seed,
                dsp_module=dsp_mod,
                role=role,
                goal_profile=rot_style,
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


def _resolve_default_render_cmd(render_offline: Path) -> str:
    return (
        f"python3 /opt/synapsBrain/scripts/resolve_and_render.py "
        f'"\"{render_offline}\"" {{dsp_module}} {{pattern_json}} {{wav_out}}'
    )

def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomer Self-Play-WAV-Evaluator für synapsBrain")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Pfad zur SQLite-Datenbank")
    parser.add_argument("--iterations", type=int, default=6, help="Anzahl der Testläufe")
    parser.add_argument("--seed", type=int, default=500000, help="Basis-Seed")
    parser.add_argument("--render-cmd", default=None, help="Optionales externes Render-Kommando")
    parser.add_argument("--keep-decisions", type=int, default=2500, help="Maximale Anzahl Einträge in brain_decisions")
    parser.add_argument("--keep-top", type=int, default=3, help="Anzahl der besten WAVs unter data/eval_wavs/")
    parser.add_argument("--keep-dir", default=str(DEFAULT_KEEP_DIR), help="Zielverzeichnis für behaltene Top-WAVs")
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

        _cfg_path = Path(args.db).resolve().parent / "admin_config.json"
        _eff_keep_top = int(args.keep_top)
        _eff_min_reward = 0.0
        _eff_keep_per_role = False
        _eff_batch_iters = int(args.iterations)
        _eff_sleep_sec = float(getattr(args, "sleep", 5.0))
        _eff_keep_dec = int(getattr(args, "keep_decisions", 2500))
        _eff_seed_mode = "random"
        _eff_selection_mode = "diverse"
        if _cfg_path.exists():
            try:
                _live_cfg = json.loads(_cfg_path.read_text(encoding="utf-8"))
                if isinstance(_live_cfg, dict):
                    if "keep_top" in _live_cfg:
                        _eff_keep_top = max(0, int(_live_cfg["keep_top"]))
                    if "min_keep_reward" in _live_cfg:
                        _eff_min_reward = float(_live_cfg["min_keep_reward"])
                    if "keep_per_role" in _live_cfg:
                        _eff_keep_per_role = bool(int(_live_cfg["keep_per_role"]))
                    if "batch_iterations" in _live_cfg:
                        _eff_batch_iters = max(1, int(_live_cfg["batch_iterations"]))
                    if "loop_sleep_sec" in _live_cfg:
                        _eff_sleep_sec = max(0.5, float(_live_cfg["loop_sleep_sec"]))
                    if "keep_decisions" in _live_cfg:
                        _eff_keep_dec = max(100, int(_live_cfg["keep_decisions"]))
                    if "seed_mode" in _live_cfg and str(_live_cfg["seed_mode"]) in {"random", "salt_step", "seq"}:
                        _eff_seed_mode = str(_live_cfg["seed_mode"])
                    if "selection_mode" in _live_cfg and str(_live_cfg["selection_mode"]) in {"diverse", "random", "top_reward"}:
                        _eff_selection_mode = str(_live_cfg["selection_mode"])
            except Exception:
                pass

        storage = BrainStorage(args.db)
        try:
            _eff_keep_dir = Path(getattr(args, "keep_dir", str(DEFAULT_KEEP_DIR)))
            _eff_render_cmd = args.render_cmd
            if not _eff_render_cmd:
                _ro = Path("/opt/synapsDSP/scripts/render_offline.py")
                if _ro.exists():
                    _eff_render_cmd = _resolve_default_render_cmd(_ro)
            res = run_self_play_batch(
                storage=storage,
                iterations=_eff_batch_iters,
                base_seed=args.seed,
                render_cmd=_eff_render_cmd,
                keep_top=_eff_keep_top,
                keep_dir=_eff_keep_dir,
                min_keep_reward=_eff_min_reward,
                keep_per_role=_eff_keep_per_role,
                seed_mode=_eff_seed_mode,
            )
            print(json.dumps({"evaluated": len(res), "results": res, "stats": storage.stats()}, indent=2))
        finally:
            storage.close()
        if getattr(args, "db", None):
            _pruned = prune_brain_decisions(args.db, _eff_keep_dec)
            if _pruned:
                print(f"[pruning] brain_decisions bereinigt: -{_pruned} Zeilen (keep={_eff_keep_dec})")



        if not getattr(args, "loop", False) or _stop[0]:
            break
        _sleep_interruptible(_eff_sleep_sec, _stop)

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
