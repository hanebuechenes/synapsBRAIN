from __future__ import annotations
import random
from typing import Any
from rhythm_engines import euclidean_rhythm, polyrhythm_mask

PLUGIN_META = {
    "id": "perc_euclidean_polyrhythm",
    "name": "Perc Euclidean & Polyrhythm",
    "roles": ["perc"],
    "profiles": ["hypnotic", "kinetic", "chaotic"],
    "description": "Euklidische und polyrhythmische Percussion-Steps mit rotierenden Akzenten.",
}


def generate_events(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(int(ctx.get("seed", 42)) ^ 0x4E8C)
    spb = max(4, int(ctx.get("steps_per_bar", 16)))
    bars = max(1, int(ctx.get("bars", 2)))
    profile = str(ctx.get("goal_profile") or "hypnotic").lower()

    pulses = rng.randint(3, max(4, spb // 2))
    rot_base = rng.randint(0, spb - 1)
    poly_num, poly_den = rng.choice([(3, 4), (5, 4), (7, 8), (5, 8)])
    events: list[dict[str, Any]] = []

    for b in range(bars):
        euc = euclidean_rhythm(pulses=pulses, steps=spb, rotation=(rot_base + b * 2) % spb)
        pm = polyrhythm_mask(poly_num, poly_den, spb)
        for s in range(spb):
            hit = (euc[s] == 1 and rng.random() < (0.85 if profile != "hypnotic" else 0.65)) or (
                pm[s] == 1 and rng.random() < (0.55 if profile != "hypnotic" else 0.30)
            )
            if hit:
                vel = max(40, min(127, (104 if euc[s] == 1 else 82) + rng.randint(-10, 10)))
                events.append({
                    "step": float(b * spb + s),
                    "note": None,
                    "velocity": int(vel),
                    "duration_steps": 0.25,
                })
    return events
