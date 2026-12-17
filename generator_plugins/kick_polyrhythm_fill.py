from __future__ import annotations
import random
from typing import Any

PLUGIN_META = {
    "id": "kick_polyrhythm_fill",
    "name": "Kick Polyrhythm & Turnaround Fill",
    "roles": ["kick"],
    "profiles": ["hypnotic", "kinetic", "chaotic"],
    "description": "Vier-auf-vier-Fundament mit variablen Double-/Ghost-Kicks und Taktende-Fills.",
}


def generate_events(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(int(ctx.get("seed", 42)))
    spb = max(4, int(ctx.get("steps_per_bar", 16)))
    bars = max(1, int(ctx.get("bars", 2)))
    profile = str(ctx.get("goal_profile") or "hypnotic").lower()

    events: list[dict[str, Any]] = []
    for b in range(bars):
        mask = [0] * spb
        for step in range(0, spb, 4):
            mask[step] = 1
        # Gelegentliche Offbeat-/Ghost-Kicks und Pausen
        for step in range(spb):
            if step == 0 and b == 0:
                mask[step] = 1
                continue
            if mask[step] == 1 and rng.random() < (0.14 if profile != "hypnotic" else 0.06):
                mask[step] = 0
            elif mask[step] == 0 and step % 2 == 0 and rng.random() < (0.28 if profile != "hypnotic" else 0.14):
                mask[step] = 1
        # Fill im letzten Takt
        if b == bars - 1 and spb >= 8:
            for fill_step in rng.sample(range(spb - 4, spb), k=min(2, spb - 4)):
                mask[fill_step] = 1

        for s_idx, hit in enumerate(mask):
            if hit:
                vel = max(65, min(127, (114 if s_idx % 4 == 0 else 86) + rng.randint(-6, 6)))
                events.append({
                    "step": float(b * spb + s_idx),
                    "note": None,
                    "velocity": int(vel),
                    "duration_steps": 0.5,
                })
    return events
