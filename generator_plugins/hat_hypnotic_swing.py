from __future__ import annotations
import random
from typing import Any

PLUGIN_META = {
    "id": "hat_hypnotic_swing",
    "name": "Hi-Hat Groove & Open/Closed Accent",
    "roles": ["hat"],
    "profiles": ["hypnotic", "kinetic", "chaotic"],
    "description": "Variierende Hi-Hat-Pattern mit Offbeat-Akzenten, Lücken und Takt-Fills.",
}


def generate_events(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(int(ctx.get("seed", 42)) ^ 0x4A77)
    spb = max(4, int(ctx.get("steps_per_bar", 16)))
    bars = max(1, int(ctx.get("bars", 2)))
    profile = str(ctx.get("goal_profile") or "hypnotic").lower()

    events: list[dict[str, Any]] = []
    for b in range(bars):
        step_mode = rng.choice([2, 2, 4])
        for s in range(0, spb, step_mode):
            if rng.random() < (0.88 if profile != "hypnotic" else 0.72):
                is_offbeat = (s % 4 == 2)
                vel = max(35, min(127, (106 if is_offbeat else 74) + rng.randint(-10, 10)))
                dur = 0.75 if (is_offbeat and rng.random() < 0.3) else 0.25
                events.append({
                    "step": float(b * spb + s),
                    "note": None,
                    "velocity": int(vel),
                    "duration_steps": float(dur),
                })
        if b == bars - 1 and spb >= 8:
            for fs in rng.sample(range(spb - 4, spb), k=2):
                events.append({
                    "step": float(b * spb + fs),
                    "note": None,
                    "velocity": int(max(45, min(120, 88 + rng.randint(-8, 8)))),
                    "duration_steps": 0.25,
                })
    return events
