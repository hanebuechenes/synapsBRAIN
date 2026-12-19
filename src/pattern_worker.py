from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sqlite3
import time
from pathlib import Path
from typing import Any

from src.harmony_melody import (
    SCALES,
    build_motif_degrees,
    build_phrase_automation,
    build_scale_pool,
    pick_degree_midi,
)
from src.rhythm_engines import (
    build_bar_rhythm,
    euclidean_rhythm,
    polyrhythm_mask,
)

ROLES = ("kick", "bass", "dub_chord", "melody", "perc", "hat")
PROFILES = ("hypnotic", "kinetic", "chaotic")
KEYS = ("F", "A", "C", "G", "D", "E", "A#", "F#")
GENERATORS = ("euclidean", "polyrhythm", "motif_walk", "random_gate", "markov_step")


def ensure_pattern_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS pattern_candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pattern_sig TEXT UNIQUE NOT NULL,
            role TEXT NOT NULL,
            style TEXT NOT NULL,
            generator TEXT NOT NULL,
            key_name TEXT NOT NULL,
            scale_name TEXT NOT NULL,
            bpm INTEGER NOT NULL,
            bars INTEGER NOT NULL,
            steps_per_bar INTEGER NOT NULL,
            score REAL NOT NULL,
            status TEXT NOT NULL,
            category TEXT NOT NULL,
            density REAL NOT NULL,
            syncopation REAL NOT NULL,
            pitch_span INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            used_for_wav INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_pat_cand_status_score ON pattern_candidates(status, score DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_pat_cand_role_status ON pattern_candidates(role, status, score DESC)"
    )
    conn.commit()


def _random_gate_mask(rng: random.Random, steps: int, density_target: float) -> list[int]:
    mask = [1 if rng.random() < density_target else 0 for _ in range(steps)]
    if steps >= 4 and rng.random() < 0.5:
        mask[0] = 1
    return mask


def _markov_gate_mask(rng: random.Random, steps: int, role: str) -> list[int]:
    p_0_to_1 = 0.28 if role in {"hat", "perc"} else 0.18
    p_1_to_0 = 0.55 if role in {"kick", "bass"} else 0.45
    state = 1 if rng.random() < 0.4 else 0
    out: list[int] = []
    for _ in range(steps):
        out.append(state)
        if state == 0:
            if rng.random() < p_0_to_1:
                state = 1
        else:
            if rng.random() < p_1_to_0:
                state = 0
    return out


def generate_symbolic_pattern(rng: random.Random, idx: int) -> dict[str, Any]:
    role = ROLES[(idx + rng.randrange(len(ROLES))) % len(ROLES)]
    style = rng.choice(PROFILES)
    generator = rng.choice(GENERATORS)
    key_name = rng.choice(KEYS)
    scale_name = rng.choice(list(SCALES.keys()))
    bpm = rng.choice([122, 124, 126, 128, 130, 132, 136])
    bars = rng.choice([2, 4, 8, 16, 32, 64])
    steps_per_bar = 16
    total_steps = bars * steps_per_bar

    low_midi, high_midi = (36, 52) if role in {"kick", "bass"} else (48, 76)
    pool = build_scale_pool(key_name, scale_name, low_midi=low_midi, high_midi=high_midi)
    motif = build_motif_degrees(rng, role)

    if role == "kick":
        base_tpl = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    elif role == "bass":
        base_tpl = [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0]
    elif role == "dub_chord":
        base_tpl = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0]
    elif role == "hat":
        base_tpl = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0]
    elif role == "perc":
        base_tpl = [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0]
    else:
        base_tpl = [1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]

    euclid_cfg = {
        "pulses": rng.randint(3, 9),
        "rotation": rng.randint(0, steps_per_bar - 1),
    }
    poly_ratio = rng.choice([None, (3, 4), (5, 4), (7, 8)])
    neighbor_masks: dict[str, set[int]] = {"kick": {0, 4, 8, 12}, "snare": {4, 12}}

    events: list[dict[str, Any]] = []
    deg_cursor = 0
    oct_shift = 0

    for b in range(bars):
        if generator == "random_gate":
            bar_mask = _random_gate_mask(rng, steps_per_bar, rng.uniform(0.15, 0.72))
        elif generator == "markov_step":
            bar_mask = _markov_gate_mask(rng, steps_per_bar, role)
        elif generator == "polyrhythm":
            pm = polyrhythm_mask(rng.randint(3, 7), 4, steps_per_bar)
            em = euclidean_rhythm(euclid_cfg["pulses"], steps_per_bar, euclid_cfg["rotation"] + b)
            bar_mask = [1 if (pm[s] or em[s]) else 0 for s in range(steps_per_bar)]
        else:
            bar_mask = build_bar_rhythm(
                rng=rng,
                role=role,
                steps_per_bar=steps_per_bar,
                bar_idx=b,
                total_bars=bars,
                goal_profile=style,
                template_mask=base_tpl,
                euclid_cfg=euclid_cfg,
                neighbor_masks=neighbor_masks,
                poly_ratio=poly_ratio,
            )

        for s in range(steps_per_bar):
            if bar_mask[s] != 1:
                continue
            step_global = b * steps_per_bar + s
            if generator == "motif_walk":
                deg = motif[deg_cursor % len(motif)] + rng.choice([-1, 0, 0, 1])
                deg_cursor += 1
            else:
                deg = motif[(step_global + b) % len(motif)] + (rng.choice([-1, 0, 1]) if rng.random() < 0.3 else 0)
            if rng.random() < 0.08:
                oct_shift = rng.choice([-1, 0, 1])
            midi_note = pick_degree_midi(pool, deg, octave_shift=oct_shift) if role != "hat" else 60
            vel = int(max(45, min(127, (112 if s % 4 == 0 else 86) + rng.randint(-12, 12))))
            next_hit = next((k for k in range(s + 1, steps_per_bar) if bar_mask[k] == 1), steps_per_bar)
            gap = float(max(1, next_hit - s))
            if role in {"melody", "dub_chord"}:
                dur_steps = round(min(gap, rng.choice([0.75, 1.0, 1.5, 2.0, 4.0])), 3)
            elif role == "bass":
                dur_steps = round(min(gap, rng.choice([0.5, 0.75, 1.0, 1.5, 2.0])), 3)
            elif role in {"hat", "perc"}:
                dur_steps = 0.25 if rng.random() < 0.75 else 0.75
            else:
                dur_steps = 0.5
            events.append(
                {
                    "step": step_global,
                    "bar": b,
                    "pos_in_bar": s,
                    "midi": midi_note,
                    "vel": vel,
                    "duration_steps": dur_steps,
                    "gate": 1 if dur_steps >= 0.5 else 0,
                    "accent": 1 if vel >= 108 else 0,
                    "role": role,
                }
            )

    automation = build_phrase_automation(
        rng=rng,
        bars=bars,
        ticks_per_bar=steps_per_bar * 6,
        base_cutoff=rng.uniform(0.35, 0.78),
        goal_profile=style,
        role=role,
    )

    density = len(events) / float(max(1, total_steps))
    offbeat_hits = sum(1 for ev in events if ev["pos_in_bar"] % 2 == 1)
    syncopation = offbeat_hits / float(max(1, len(events)))
    midis = [ev["midi"] for ev in events if role != "hat"]
    pitch_span = (max(midis) - min(midis)) if len(midis) >= 2 else 0

    # Strukturelles Scoring: zu leer (<0.08) oder zu überladen (>0.85) wird abgestraft
    density_fit = 1.0 - min(1.0, abs(density - 0.36) / 0.36)
    rhythm_interest = 1.0 - abs(syncopation - (0.45 if style == "kinetic" else 0.30))
    melodic_fit = 1.0 if role == "hat" else min(1.0, pitch_span / 18.0)
    score = round(max(0.0, min(1.0, 0.45 * density_fit + 0.35 * rhythm_interest + 0.20 * melodic_fit)), 4)

    keep_threshold = 0.74
    min_events = 2 if role == "hat" else 3
    structural_ok = (len(events) >= min_events) and (role == "hat" or pitch_span >= 5)
    status = "kept" if (score >= keep_threshold and structural_ok) else "discarded"

    if status == "discarded":
        category = "rejected_low_score"
    elif role in {"kick", "hat", "perc"}:
        category = f"rhythm_{style}_{role}"
    else:
        category = f"melody_{style}_{role}"

    sig_payload = json.dumps(
        {
            "role": role,
            "style": style,
            "generator": generator,
            "key": key_name,
            "scale": scale_name,
            "steps": [(e["step"], e["midi"], e["vel"]) for e in events[:64]],
        },
        separators=(",", ":"),
    )
    pattern_sig = hashlib.sha1(sig_payload.encode("utf-8")).hexdigest()[:16]

    return {
        "pattern_sig": pattern_sig,
        "role": role,
        "style": style,
        "generator": generator,
        "key_name": key_name,
        "scale_name": scale_name,
        "bpm": bpm,
        "bars": bars,
        "steps_per_bar": steps_per_bar,
        "score": score,
        "status": status,
        "category": category,
        "density": round(density, 4),
        "syncopation": round(syncopation, 4),
        "pitch_span": int(pitch_span),
        "payload_json": json.dumps({"events": events, "automation": automation}, separators=(",", ":")),
        "created_at": time.time(),
    }


def run_pattern_batch(db_path: str, batch_size: int = 500, seed: int | None = None) -> dict[str, int]:
    rng = random.Random(seed if seed is not None else time.time_ns())
    conn = sqlite3.connect(db_path, timeout=30.0)
    ensure_pattern_schema(conn)

    generated = 0
    kept = 0
    discarded = 0
    duplicates = 0

    rows_to_insert: list[tuple[Any, ...]] = []
    for i in range(max(1, int(batch_size))):
        pat = generate_symbolic_pattern(rng, i)
        rows_to_insert.append(
            (
                pat["pattern_sig"],
                pat["role"],
                pat["style"],
                pat["generator"],
                pat["key_name"],
                pat["scale_name"],
                pat["bpm"],
                pat["bars"],
                pat["steps_per_bar"],
                pat["score"],
                pat["status"],
                pat["category"],
                pat["density"],
                pat["syncopation"],
                pat["pitch_span"],
                pat["payload_json"],
                pat["created_at"],
            )
        )
        generated += 1
        if pat["status"] == "kept":
            kept += 1
        else:
            discarded += 1

    before_changes = conn.total_changes
    conn.executemany(
        """
        INSERT OR IGNORE INTO pattern_candidates (
            pattern_sig, role, style, generator, key_name, scale_name,
            bpm, bars, steps_per_bar, score, status, category,
            density, syncopation, pitch_span, payload_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )
    conn.commit()
    inserted = conn.total_changes - before_changes
    duplicates = max(0, generated - inserted)

    # Tabelle sauber halten: verworfene Kandidaten auf max. 20.000 begrenzen
    conn.execute(
        """
        DELETE FROM pattern_candidates
        WHERE status = 'discarded'
          AND id NOT IN (
              SELECT id FROM pattern_candidates
              WHERE status = 'discarded'
              ORDER BY id DESC
              LIMIT 20000
          )
        """
    )

    # Retention: ungenutzte Kandidaten ab 120k in kleinen Batches abbauen
    _tick = globals().get("_synaps_prune_tick", 0) + 1
    globals()["_synaps_prune_tick"] = _tick
    if _tick % 25 == 0:
        _cnt = conn.execute("SELECT COUNT(*) FROM pattern_candidates").fetchone()[0]
        if _cnt > 120000:
            _excess = min(25000, _cnt - 100000)
            conn.execute(
                """
                DELETE FROM pattern_candidates
                WHERE id IN (
                    SELECT id FROM pattern_candidates
                    WHERE used_for_wav = 0
                    ORDER BY score ASC, id ASC
                    LIMIT ?
                )
                """,
                (_excess,),
            )
            conn.commit()

    conn.commit()
    conn.close()

    return {
        "generated": generated,
        "inserted": inserted,
        "duplicates": duplicates,
        "kept": kept,
        "discarded": discarded,
    }


def fetch_kept_patterns_for_wav(db_path: str, limit: int = 16, role: str | None = None) -> list[dict[str, Any]]:
    conn = sqlite3.connect(db_path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    ensure_pattern_schema(conn)
    if role:
        rows = conn.execute(
            """
            SELECT * FROM pattern_candidates
            WHERE status = 'kept' AND role = ? AND used_for_wav = 0
            ORDER BY score DESC, id DESC
            LIMIT ?
            """,
            (role, int(limit)),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT * FROM pattern_candidates
            WHERE status = 'kept' AND used_for_wav = 0
            ORDER BY score DESC, id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="SynapsLabs Stage-1 Symbolic Pattern Worker")
    parser.add_argument("--db", default="/opt/synapsBrain/data/synaps_brain.db")
    parser.add_argument("--batch-size", type=int, default=600)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    while True:
        t0 = time.perf_counter()
        stats = run_pattern_batch(args.db, batch_size=args.batch_size)
        dt = max(0.001, time.perf_counter() - t0)
        rate_per_min = int((stats["generated"] / dt) * 60.0)
        print(
            f"[pattern-worker] gen={stats['generated']} kept={stats['kept']} "
            f"disc={stats['discarded']} new={stats['inserted']} "
            f"dt={dt:.3f}s (~{rate_per_min}/min)",
            flush=True,
        )
        if args.once:
            break
        time.sleep(max(0.1, args.interval))


if __name__ == "__main__":
    main()
