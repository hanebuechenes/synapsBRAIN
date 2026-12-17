from __future__ import annotations

import random
from typing import Any


def euclidean_rhythm(pulses: int, steps: int, rotation: int = 0) -> list[int]:
    """Bjorklund-/Euklid-Verteilung von `pulses` Schlägen auf `steps` Steps."""
    n = max(1, int(steps))
    k = max(0, min(n, int(pulses)))
    if k == 0:
        return [0] * n
    if k == n:
        return [1] * n

    groups: list[list[int]] = [[1] for _ in range(k)] + [[0] for _ in range(n - k)]
    while True:
        tail_len = len(groups[-1])
        split_idx = 0
        for idx, grp in enumerate(groups):
            if len(grp) != len(groups[0]):
                split_idx = idx
                break
        else:
            break

        rem = len(groups) - split_idx
        take = min(split_idx, rem)
        if take <= 0:
            break
        for i in range(take):
            groups[i].extend(groups.pop())
        if len(groups) <= 1 or tail_len == 0:
            break

    pattern: list[int] = []
    for grp in groups:
        pattern.extend(grp)
    pattern = pattern[:n]

    rot = rotation % n
    if rot:
        pattern = pattern[-rot:] + pattern[:-rot]
    return pattern


def polyrhythm_mask(numerator: int, denominator: int, steps_per_bar: int) -> list[int]:
    """Erzeugt Akzent-Steps für ein Polyrhythmus-Verhältnis wie `numerator` gegen `denominator`."""
    steps = max(4, int(steps_per_bar))
    num = max(1, int(numerator))
    den = max(1, int(denominator))
    mask = [0] * steps
    for hit in range(num):
        pos = int(round((hit * steps) / float(num))) % steps
        if pos % max(1, steps // den) != 0:
            mask[pos] = 1
    return mask


def extract_neighbor_masks(neighbor_tracks: list[Any], steps_per_bar: int) -> dict[str, set[int]]:
    """Extrahiert Step-Masken nach Rolle/Name aus `neighbor_tracks`."""
    spb = max(1, int(steps_per_bar))
    masks: dict[str, set[int]] = {
        "kick": set(),
        "snare": set(),
        "hat": set(),
        "perc": set(),
        "other": set(),
    }
    for nt in neighbor_tracks or []:
        if not isinstance(nt, dict):
            continue
        label = f"{nt.get('role') or ''} {nt.get('name') or ''}".lower()
        raw_steps = nt.get("active_steps") or nt.get("steps") or []
        bucket = "other"
        if "kick" in label or "bd" in label:
            bucket = "kick"
        elif "snare" in label or "clap" in label or "rim" in label:
            bucket = "snare"
        elif "hat" in label or "hh" in label or "cymbal" in label:
            bucket = "hat"
        elif "perc" in label or "tom" in label or "conga" in label:
            bucket = "perc"

        for st in raw_steps:
            if isinstance(st, int):
                masks[bucket].add(st % spb)
    return masks


def build_bar_rhythm(
    rng: random.Random,
    role: str,
    steps_per_bar: int,
    bar_idx: int,
    total_bars: int,
    goal_profile: str,
    template_mask: list[int],
    euclid_cfg: dict[str, int],
    neighbor_masks: dict[str, set[int]],
    poly_ratio: tuple[int, int] | None = None,
) -> list[int]:
    """Kombiniert Template, Euklid-Rhythmus, Polyrhythmus, Turnaround und Nachbar-Spuren."""
    spb = max(4, int(steps_per_bar))
    base = [template_mask[i % len(template_mask)] for i in range(spb)] if template_mask else [0] * spb

    euclid = euclidean_rhythm(
        pulses=euclid_cfg.get("pulses", max(2, spb // 4)),
        steps=spb,
        rotation=euclid_cfg.get("rotation", 0) + (bar_idx if role in {"perc", "hat"} else 0),
    )

    combined: list[int] = []
    for i in range(spb):
        if role == "kick":
            combined.append(1 if base[i] == 1 else 0)
        elif role in {"perc", "hat", "melody"} and goal_profile in {"kinetic", "chaotic"}:
            combined.append(1 if (base[i] == 1 or (euclid[i] == 1 and rng.random() < 0.45)) else 0)
        else:
            combined.append(1 if base[i] == 1 else 0)

    if poly_ratio and role in {"perc", "hat", "melody", "dub_chord"}:
        pmask = polyrhythm_mask(poly_ratio[0], poly_ratio[1], spb)
        for i in range(spb):
            if pmask[i] == 1 and rng.random() < (0.65 if goal_profile == "kinetic" else 0.35):
                combined[i] = 1

    # Turnaround am Ende jeder 4. Bar (außer Kick bleibt stabil)
    is_turnaround = ((bar_idx + 1) % 4 == 0) and total_bars >= 4 and role != "kick"
    if is_turnaround and spb >= 8:
        for i in range(spb - 4, spb):
            if i % 2 == 1 and rng.random() < (0.65 if goal_profile == "kinetic" else 0.4):
                combined[i] = 1

    # Nachbar-Spuren ganz am Schluss anwenden, damit auch Turnaround-Hits Kick/Snare respektieren
    kick_steps = neighbor_masks.get("kick", set())
    snare_steps = neighbor_masks.get("snare", set())

    for i in range(spb):
        if combined[i] != 1:
            continue
        if role == "dub_chord" and i in kick_steps:
            if goal_profile == "hypnotic" or rng.random() < 0.75:
                combined[i] = 0
        elif role == "bass" and i in kick_steps and goal_profile == "hypnotic":
            if i == 0 and rng.random() < 0.35:
                combined[i] = 0
        elif role == "perc" and i in snare_steps and rng.random() < 0.4:
            combined[i] = 0

    return combined
