from __future__ import annotations
import random
from typing import Any
from harmony_melody import build_scale_pool, pick_degree_midi

PLUGIN_META = {
    "id": "dub_chord_echo_stab",
    "name": "Dub Chord Stab & Echo Placement",
    "roles": ["dub_chord", "chords", "stab"],
    "profiles": ["hypnotic", "kinetic", "chaotic"],
    "description": "Akkord-Stabs (Triad/7th) auf Offbeat- und Echo-Positionen mit variabler Länge.",
}


def generate_events(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(int(ctx.get("seed", 42)) ^ 0xD0B)
    spb = max(4, int(ctx.get("steps_per_bar", 16)))
    bars = max(1, int(ctx.get("bars", 2)))
    key = str(ctx.get("key") or "F")
    scale = str(ctx.get("scale") or "minor")

    pool = build_scale_pool(key=key, scale=scale, low_midi=48, high_midi=76)
    root_deg = rng.choice([0, 2, 3, 4, 5])
    events: list[dict[str, Any]] = []

    for b in range(bars):
        if b > 0 and rng.random() < 0.6:
            root_deg = max(0, min(len(pool) - 5, root_deg + rng.choice([-2, -1, 1, 2])))
        stab_steps = [s for s in range(spb) if (s % 4 == 2 and rng.random() < 0.65) or (s % 8 == 6 and rng.random() < 0.55)]
        for st in stab_steps:
            dur = rng.choice([1.0, 1.5, 2.0])
            base_vel = max(50, min(120, 88 + rng.randint(-10, 10)))
            for v_idx, offset in enumerate([0, 2, 4]):
                n_midi = pick_degree_midi(pool, root_deg + offset, octave_shift=0)
                events.append({
                    "step": float(b * spb + st),
                    "note": int(n_midi),
                    "velocity": int(max(40, min(127, base_vel - v_idx * 5))),
                    "duration_steps": float(dur),
                })
    return events
