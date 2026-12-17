from __future__ import annotations
import random
from typing import Any
from harmony_melody import build_scale_pool, pick_degree_midi

PLUGIN_META = {
    "id": "bass_hypnotic_walker",
    "name": "Bassline Walker & Octave Pulse",
    "roles": ["bass", "bassline"],
    "profiles": ["hypnotic", "kinetic", "chaotic"],
    "description": "Skalenbasierte Basslinien mit wechselnden Startstufen, Oktavsprüngen und Synkopen.",
}


def generate_events(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(int(ctx.get("seed", 42)) ^ 0xB455)
    spb = max(4, int(ctx.get("steps_per_bar", 16)))
    bars = max(1, int(ctx.get("bars", 2)))
    key = str(ctx.get("key") or "F")
    scale = str(ctx.get("scale") or "minor")
    profile = str(ctx.get("goal_profile") or "hypnotic").lower()

    pool = build_scale_pool(key=key, scale=scale, low_midi=36, high_midi=55)
    deg = rng.choice([0, 0, 2, 4])
    events: list[dict[str, Any]] = []

    for b in range(bars):
        step = 0
        while step < spb:
            if rng.random() < (0.72 if profile != "hypnotic" else 0.58):
                deg = max(0, min(len(pool) - 1, deg + rng.choice([-3, -2, -1, 0, 1, 2, 3, 4])))
                oct_shift = 1 if (step >= spb // 2 and rng.random() < 0.25) else 0
                note_midi = pick_degree_midi(pool, deg, octave_shift=oct_shift)
                dur = rng.choice([0.5, 0.75, 1.0, 1.5])
                vel = max(55, min(127, (108 if step % 4 == 0 else 92) + rng.randint(-8, 8)))
                events.append({
                    "step": float(b * spb + step),
                    "note": int(note_midi),
                    "velocity": int(vel),
                    "duration_steps": float(dur),
                })
            step += rng.choice([2, 3, 4])
    return events
