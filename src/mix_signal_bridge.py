from __future__ import annotations
import json, math, urllib.request
from typing import Any

def _eval_curve(kfs: list[dict[str, Any]], bars: int, bar_pos: float, interp: str = "smooth_slew") -> float:
    if not kfs:
        return 0.5
    wrapped = bar_pos % max(1, bars)
    prev = kfs[0]
    nxt = prev
    for kf in kfs:
        pos = float(kf.get("bar", 0)) + float(kf.get("step", 0.0)) / 16.0
        if pos <= wrapped:
            prev = kf
        else:
            nxt = kf
            break
    p_pos = float(prev.get("bar", 0)) + float(prev.get("step", 0.0)) / 16.0
    n_pos = float(nxt.get("bar", 0)) + float(nxt.get("step", 0.0)) / 16.0
    v0 = float(prev.get("value", 0.5))
    v1 = float(nxt.get("value", v0))
    if nxt is prev or n_pos <= p_pos or interp == "step":
        return v0
    t = max(0.0, min(1.0, (wrapped - p_pos) / (n_pos - p_pos)))
    if interp == "smooth_slew":
        t = t * t * (3.0 - 2.0 * t)
    return v0 + (v1 - v0) * t

def build_mix_signal_frame(base_url: str, bundle_id: str, bar_pos: float) -> dict[str, Any]:
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/bundles/{bundle_id}/snapshot", timeout=5) as r:
        snap = json.loads(r.read().decode("utf-8"))
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/track/automation?bundle_id={bundle_id}", timeout=5) as r:
        auto = json.loads(r.read().decode("utf-8"))
    signals: dict[str, float] = {}
    for sub in auto.get("sub_tracks", []):
        binding = sub.get("binding", {})
        if binding.get("target_domain") == "dsp_only":
            continue
        a = sub.get("automation", {})
        val = _eval_curve(a.get("keyframes", []), int(a.get("bars", 32)), bar_pos, str(a.get("interp_mode", "smooth_slew")))
        key = f"{sub.get('track_role')}.{binding.get('param_key')}"
        signals[key] = round(val, 4)
    bpm = float(snap.get("bpm", auto.get("clock", {}).get("bpm", 126.0)))
    phase_2pi = round(((bar_pos * 4.0) % 1.0) * 2.0 * math.pi, 4)
    return {
        "schema_version": "synaps.mix_signal_frame.v1",
        "bundle_id": bundle_id,
        "deterministic_hash": auto.get("deterministic_hash") or snap.get("deterministic_hash", ""),
        "bpm": bpm,
        "bar_pos": round(bar_pos, 4),
        "beat_phase_rad": phase_2pi,
        "signals": signals,
    }

if __name__ == "__main__":
    print(json.dumps(build_mix_signal_frame("http://127.0.0.1:8777", "bnd_16b_6492_6396_6504_1", 12.25), indent=2))
