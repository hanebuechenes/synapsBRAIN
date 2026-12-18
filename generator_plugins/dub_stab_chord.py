from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from harmony_melody import build_scale_pool, pick_degree_midi

PLUGIN_META = {
    "id": "dub_stab_chord",
    "name": "Dub Stab Chord",
    "roles": ["melody"],
    "profiles": ["hypnotic", "deep", "dub"],
    "description": "Akkord-Stabs mit Minor-Voicings, Offbeat-Gates und Echo-Tail für Deep Techno.",
}

_PATTERNS_PATH = Path(__file__).resolve().parent / "synapsdsp_melody_pack" / "dub_stab_chord" / "patterns.json"
_CACHED_PATTERNS: list[dict[str, Any]] | None = None


def _load_patterns() -> list[dict[str, Any]]:
    global _CACHED_PATTERNS
    if _CACHED_PATTERNS is not None:
        return _CACHED_PATTERNS
    try:
        data = json.loads(_PATTERNS_PATH.read_text(encoding="utf-8"))
        pats = data.get("patterns")
        if isinstance(pats, list) and pats:
            _CACHED_PATTERNS = pats
            return pats
    except Exception:
        pass
    _CACHED_PATTERNS = []
    return _CACHED_PATTERNS


def generate_events(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    seed = int(ctx.get("seed", 42))
    rng = random.Random(seed ^ 0xd0b1)
    spb = max(4, int(ctx.get("steps_per_bar", 16)))
    bars = max(1, int(ctx.get("bars", 2)))
    key = str(ctx.get("key") or "F")
    scale = str(ctx.get("scale") or "minor")

    pool = build_scale_pool(key=key, scale=scale, low_midi=48, high_midi=72)
    if not pool:
        return []

    patterns = _load_patterns()
    events: list[dict[str, Any]] = []
    voicing = [0, 3, 7, 10]
    mode = "chord"

    for b in range(bars):
        pat = patterns[(seed + b) % len(patterns)] if patterns else None
        steps = pat.get("steps", []) if isinstance(pat, dict) else []
        for i in range(spb):
            step_cfg = steps[i % len(steps)] if steps else None
            gate = bool(step_cfg.get("gate")) if isinstance(step_cfg, dict) else (rng.random() < 0.32)
            if not gate:
                continue

            base_deg = (b * 2 + i) % len(pool)
            if isinstance(step_cfg, dict) and step_cfg.get("notes"):
                raw_note = int(step_cfg["notes"][0])
                base_deg = max(0, min(len(pool) - 1, (base_deg + (raw_note % 5) - 2)))

            vel_base = float(step_cfg.get("velocity", 0.72)) * 127.0 if isinstance(step_cfg, dict) else 92.0
            ratchet = int(step_cfg.get("ratchet", 1)) if isinstance(step_cfg, dict) else 1
            ratchet = max(1, min(3, ratchet if mode in ("bell", "pluck") else 1))

            step_pos = float(b * spb + i)
            if mode == "chord":
                for off in voicing:
                    note_midi = pick_degree_midi(pool, min(len(pool) - 1, base_deg + (off // 4)), octave_shift=0)
                    events.append({
                        "step": step_pos,
                        "note": int(note_midi),
                        "velocity": max(45, min(127, int(vel_base * 0.85))),
                        "duration_steps": 1.25 if (i % 4 == 2) else 0.75,
                    })
            elif mode == "lead":
                note_midi = pick_degree_midi(pool, base_deg, octave_shift=1 if (b % 2 == 1 and i == 0) else 0)
                events.append({
                    "step": step_pos,
                    "note": int(note_midi),
                    "velocity": max(50, min(120, int(vel_base * 0.8))),
                    "duration_steps": 2.5 if i in (0, 8) else 1.5,
                })
            else:
                sub_dt = 1.0 / ratchet
                for r_idx in range(ratchet):
                    oct_s = 1 if (mode == "bell" and r_idx > 0 and rng.random() < 0.5) else 0
                    note_midi = pick_degree_midi(pool, (base_deg + r_idx) % len(pool), octave_shift=oct_s)
                    vel = max(42, min(127, int(vel_base + rng.randint(-10, 10))))
                    events.append({
                        "step": round(step_pos + r_idx * sub_dt, 3),
                        "note": int(note_midi),
                        "velocity": int(vel),
                        "duration_steps": round(sub_dt * (0.85 if mode == "arp" else 0.55), 3),
                    })
    return events
