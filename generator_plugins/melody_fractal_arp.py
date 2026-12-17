from __future__ import annotations
import random
from typing import Any
from harmony_melody import build_scale_pool, pick_degree_midi

PLUGIN_META = {
    "id": "melody_fractal_arp",
    "name": "Melody Motif & Octave Scatter",
    "roles": ["melody", "lead"],
    "profiles": ["hypnotic", "kinetic", "chaotic"],
    "description": "Variierende Skalen-Motive mit Sprüngen, Oktavwechseln und phasenweiser Entwicklung.",
}


def generate_events(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(int(ctx.get("seed", 42)) ^ 0x1E10D)
    spb = max(4, int(ctx.get("steps_per_bar", 16)))
    bars = max(1, int(ctx.get("bars", 2)))
    key = str(ctx.get("key") or "F")
    scale = str(ctx.get("scale") or "minor")

    pool = build_scale_pool(key=key, scale=scale, low_midi=48, high_midi=76)
    cell = [rng.randint(0, min(6, len(pool) - 1)) for _ in range(4)]
    events: list[dict[str, Any]] = []

    for b in range(bars):
        if b > 0 and rng.random() < 0.75:
            idx_mut = rng.randrange(len(cell))
            cell[idx_mut] = max(0, min(len(pool) - 1, cell[idx_mut] + rng.choice([-3, -2, -1, 1, 2, 3])))
        for i in range(spb):
            if rng.random() < 0.34:
                d = cell[(i + b) % len(cell)]
                oct_shift = 1 if (i >= spb // 2 and rng.random() < 0.45) else 0
                note_midi = pick_degree_midi(pool, d, octave_shift=oct_shift)
                vel = max(45, min(127, 94 + rng.randint(-12, 12)))
                events.append({
                    "step": float(b * spb + i),
                    "note": int(note_midi),
                    "velocity": int(vel),
                    "duration_steps": rng.choice([0.25, 0.5, 0.75]),
                })
    return events
