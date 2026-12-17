#!/usr/bin/env python3
from __future__ import annotations

import random
import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from loop_analyzer import (
    ALL_STYLES,
    DEFAULT_DB_PATH,
    STYLE_PROFILES,
    build_symbolic_events_from_engines,
    save_loop,
)

STYLE_KEYS: dict[str, tuple[str, str]] = {
    "deep_techno": ("F", "minor"),
    "dub_techno": ("F", "dorian"),
    "minimal_techno": ("C", "minor"),
    "hypnotic_techno": ("A", "dorian"),
    "hard_techno": ("E", "phrygian"),
    "industrial_techno": ("D", "phrygian"),
    "acid_techno": ("G", "dorian"),
    "melodic_techno": ("A", "harmonic_minor"),
    "peak_time_techno": ("F", "minor"),
    "schranz": ("E", "minor"),
    "tekno": ("C", "phrygian"),
    "tech_house": ("G", "minor"),
    "deep_house": ("A", "dorian"),
    "microhouse": ("F", "minor"),
    "progressive_house": ("C", "major"),
    "electro": ("E", "minor"),
    "breakbeat": ("D", "dorian"),
    "uk_garage": ("G", "minor"),
    "trance": ("A", "harmonic_minor"),
    "hard_trance": ("F", "harmonic_minor"),
    "psytrance": ("E", "phrygian"),
    "drum_and_bass": ("F", "minor"),
    "synthwave": ("A", "minor"),
    "ambient_drone": ("D", "dorian"),
}

ROLES_TO_SEED: list[tuple[str, str, str]] = [
    ("rhythm", "rhythm", "hypnotic"),
    ("bass", "bassline", "hypnotic"),
    ("melody", "melody", "kinetic"),
    ("dub_chord", "chord_stab", "hypnotic"),
]


def seed_all_styles(variants_per_role: int = 2, db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    counts: dict[str, int] = {r[1]: 0 for r in ROLES_TO_SEED}
    total = 0

    for s_idx, style in enumerate(ALL_STYLES):
        prof = STYLE_PROFILES.get(style, {})
        lo_bpm, hi_bpm = prof.get("bpm_range", (124, 132))
        mid_bpm = round((float(lo_bpm) + float(hi_bpm)) * 0.5, 1)
        key, scale = STYLE_KEYS.get(style, ("F", "minor"))

        for r_idx, (engine_role, expected_type, goal_profile) in enumerate(ROLES_TO_SEED):
            for v_idx in range(variants_per_role):
                seed = 10000 + s_idx * 100 + r_idx * 10 + v_idx
                rng = random.Random(seed)
                bpm = round(
                    max(float(lo_bpm), min(float(hi_bpm), mid_bpm + rng.uniform(-2.5, 2.5))),
                    1,
                )
                euclid_cfg = {
                    "pulses": rng.randint(3, 7),
                    "steps": 16,
                    "rotation": rng.randint(0, 5),
                }
                events = build_symbolic_events_from_engines(
                    role=engine_role,
                    bars=2,
                    steps_per_bar=16,
                    key=key,
                    scale=scale,
                    goal_profile=goal_profile,
                    euclid_cfg=euclid_cfg,
                    seed=seed,
                )
                # Bei Basslines sicherstellen, dass Tonhöhen im Bassbereich (< 56) bleiben
                if expected_type == "bassline":
                    for ev in events:
                        if ev.get("note") is not None and int(ev["note"]) > 55:
                            ev["note"] = int(ev["note"]) - 12

                name = f"{style}_{expected_type}_v{v_idx + 1}"
                saved = save_loop(
                    name=name,
                    events=events,
                    db_path=db_path,
                    bpm=bpm,
                    bars=2,
                    steps_per_bar=16,
                    root_note=key if expected_type != "rhythm" else None,
                    scale=scale if expected_type != "rhythm" else None,
                    style_hint=style,
                )
                # Falls ein Bass-Loop trotz Bassbereich als melody klassifiziert wurde, Namen/Type abgleichen
                actual_type = saved["loop_type"]
                counts[actual_type] = counts.get(actual_type, 0) + 1
                total += 1

    counts["total_saved"] = total
    return counts


if __name__ == "__main__":
    summary = seed_all_styles(variants_per_role=2)
    print("Seeded loops summary:", summary)
