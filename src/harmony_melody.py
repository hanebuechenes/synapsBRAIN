from __future__ import annotations

import random
from typing import Any


NOTE_OFFSETS: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}

SCALES: dict[str, list[int]] = {
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "major": [0, 2, 4, 5, 7, 9, 11],
}


def build_scale_pool(key: str, scale: str, low_midi: int = 36, high_midi: int = 72) -> list[int]:
    """Baut einen Skalen-Tonpool auf, beginnend mit dem Grundton `key` im Zielbereich."""
    root_pc = NOTE_OFFSETS.get(str(key or "F").strip().upper(), 5)
    intervals = SCALES.get(str(scale or "minor").strip().lower(), SCALES["minor"])

    # Tiefsten Grundton >= low_midi finden, damit Index 0 immer ein Grundton der Tonart ist
    first_root = low_midi
    for m in range(low_midi, low_midi + 12):
        if m % 12 == root_pc:
            first_root = m
            break

    pool: list[int] = []
    oct_offset = 0
    while True:
        added_in_oct = False
        for iv in intervals:
            midi = first_root + oct_offset + iv
            if midi > high_midi:
                return pool or [first_root]
            if midi >= low_midi:
                pool.append(midi)
                added_in_oct = True
        if not added_in_oct:
            break
        oct_offset += 12

    return pool or [first_root]


def pick_degree_midi(pool: list[int], degree_idx: int, octave_shift: int = 0) -> int:
    if not pool:
        return 41
    idx = max(0, min(len(pool) - 1, int(degree_idx) + int(octave_shift) * 7))
    return pool[idx]


def build_motif_degrees(rng: random.Random, role: str) -> list[int]:
    """Erzeugt eine Motiv-Zelle mit variierendem Einstieg, Sprüngen und Kontrast-Tönen."""
    if role == "bass":
        seeds = [
            [0, 0, 4, 2, 0, 3, 4, 6],
            [0, 4, 0, 3, 2, 4, 6, 4],
            [2, 0, 4, 4, 0, 6, 3, 2],
            [0, 2, 4, 0, 5, 4, 2, 0],
        ]
    else:
        seeds = [
            [0, 2, 4, 2, 4, 6, 4, 2],
            [4, 2, 0, 3, 5, 4, 2, 6],
            [2, 5, 4, 1, 3, 6, 5, 2],
            [0, 4, 6, 3, 5, 2, 4, 1],
        ]
    base = list(rng.choice(seeds))
    start_deg = base[0] if rng.random() < 0.55 else max(0, min(6, base[0] + rng.choice([-1, 0, 1, 2, 4])))
    mutated = [start_deg]
    for idx, deg in enumerate(base[1:], start=1):
        if rng.random() < 0.65:
            step_delta = rng.choice([-3, -2, -1, 1, 2, 3, 4])
            deg = max(0, min(6, deg + step_delta))
        elif idx % 2 == 1 and rng.random() < 0.35:
            deg = (deg + 2) % 7
        mutated.append(deg)
    return mutated


def build_phrase_automation(
    rng: random.Random,
    bars: int,
    ticks_per_bar: int,
    base_cutoff: float,
    goal_profile: str,
    role: str,
) -> list[dict[str, Any]]:
    """Generiert phrasierte Automation für cutoff sowie resonance oder drive."""
    events: list[dict[str, Any]] = []
    base_res = 0.34 if role in {"dub_chord", "melody"} else 0.22
    base_drive = 0.28 if role in {"bass", "kick", "perc"} else 0.16

    for b in range(bars):
        bar_start = b * ticks_per_bar
        mid_tick = bar_start + (ticks_per_bar // 2)
        phrase_progress = b / max(1, bars - 1)
        lift = (0.10 if goal_profile == "kinetic" else (-0.04 if goal_profile == "hypnotic" else 0.02)) * phrase_progress

        c1 = round(max(0.05, min(0.98, base_cutoff + lift + rng.uniform(-0.08, 0.08))), 3)
        c2 = round(max(0.05, min(0.98, c1 + rng.uniform(-0.10, 0.14))), 3)
        events.append({"tick": bar_start, "param": "cutoff", "value": c1})
        events.append({"tick": mid_tick, "param": "cutoff", "value": c2})

        secondary_param = "drive" if role in {"bass", "kick", "perc"} else "resonance"
        secondary_base = base_drive if secondary_param == "drive" else base_res
        s1 = round(max(0.05, min(0.95, secondary_base + lift * 0.6 + rng.uniform(-0.06, 0.06))), 3)
        events.append({"tick": bar_start, "param": secondary_param, "value": s1})

    return events
