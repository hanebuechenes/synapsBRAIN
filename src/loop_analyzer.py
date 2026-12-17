from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("/opt/synapsBrain/data/synaps_brain.db")

STYLE_PROFILES: dict[str, dict[str, Any]] = {
    # Techno
    "deep_techno": {"bpm_range": (120, 128), "swing_hint": 0.56, "density_range": (0.20, 0.55)},
    "dub_techno": {"bpm_range": (118, 126), "swing_hint": 0.55, "density_range": (0.12, 0.40)},
    "minimal_techno": {"bpm_range": (122, 130), "swing_hint": 0.54, "density_range": (0.10, 0.35)},
    "hypnotic_techno": {"bpm_range": (128, 138), "swing_hint": 0.52, "density_range": (0.25, 0.65)},
    "hard_techno": {"bpm_range": (140, 155), "swing_hint": 0.50, "density_range": (0.40, 0.85)},
    "industrial_techno": {"bpm_range": (132, 148), "swing_hint": 0.50, "density_range": (0.35, 0.80)},
    "acid_techno": {"bpm_range": (128, 145), "swing_hint": 0.53, "density_range": (0.30, 0.75)},
    "melodic_techno": {"bpm_range": (120, 128), "swing_hint": 0.51, "density_range": (0.18, 0.55)},
    "peak_time_techno": {"bpm_range": (128, 136), "swing_hint": 0.50, "density_range": (0.35, 0.75)},
    "schranz": {"bpm_range": (145, 165), "swing_hint": 0.50, "density_range": (0.50, 0.90)},
    "tekno": {"bpm_range": (150, 180), "swing_hint": 0.50, "density_range": (0.45, 0.88)},
    # House & Groove EDM
    "tech_house": {"bpm_range": (124, 130), "swing_hint": 0.55, "density_range": (0.25, 0.65)},
    "deep_house": {"bpm_range": (118, 125), "swing_hint": 0.56, "density_range": (0.20, 0.55)},
    "microhouse": {"bpm_range": (122, 128), "swing_hint": 0.57, "density_range": (0.12, 0.42)},
    "progressive_house": {"bpm_range": (122, 129), "swing_hint": 0.51, "density_range": (0.20, 0.55)},
    "electro": {"bpm_range": (124, 136), "swing_hint": 0.52, "density_range": (0.30, 0.75)},
    "breakbeat": {"bpm_range": (125, 140), "swing_hint": 0.54, "density_range": (0.30, 0.75)},
    "uk_garage": {"bpm_range": (128, 135), "swing_hint": 0.58, "density_range": (0.25, 0.65)},
    # High-Energy / Melodic / Bass EDM
    "trance": {"bpm_range": (132, 142), "swing_hint": 0.50, "density_range": (0.25, 0.65)},
    "hard_trance": {"bpm_range": (140, 152), "swing_hint": 0.50, "density_range": (0.35, 0.80)},
    "psytrance": {"bpm_range": (138, 148), "swing_hint": 0.50, "density_range": (0.50, 0.90)},
    "drum_and_bass": {"bpm_range": (168, 178), "swing_hint": 0.52, "density_range": (0.30, 0.75)},
    "synthwave": {"bpm_range": (95, 125), "swing_hint": 0.50, "density_range": (0.20, 0.60)},
    "ambient_drone": {"bpm_range": (70, 115), "swing_hint": 0.50, "density_range": (0.02, 0.25)},
}

ALL_STYLES: list[str] = list(STYLE_PROFILES.keys())


@dataclass
class LoopFeatures:
    loop_type: str
    style: str
    bpm: float
    bars: int
    steps_per_bar: int
    total_steps: int
    step_density: float
    offbeat_ratio: float
    note_count: int
    unique_pitches: int
    pitch_span: int
    avg_velocity: float
    energy_score: float
    pattern_sig: str


def analyze_symbolic_loop(
    events: list[dict[str, Any]],
    *,
    bpm: float = 126.0,
    bars: int = 2,
    steps_per_bar: int = 16,
    style_hint: str | None = None,
) -> tuple[LoopFeatures, dict[str, Any]]:
    total_steps = max(1, bars * steps_per_bar)
    active_steps: set[int] = set()
    offbeat_hits = 0
    pitches: list[int] = []
    velocities: list[float] = []
    normalized_events: list[dict[str, Any]] = []

    for ev in events:
        step_val = float(ev.get("step", 0.0))
        step_idx = int(step_val) % total_steps
        vel = float(ev.get("velocity", 96))
        dur = float(ev.get("duration_steps", 0.5))
        note_raw = ev.get("note")
        note_val = int(note_raw) if note_raw is not None else None

        active_steps.add(step_idx)
        velocities.append(vel)
        if note_val is not None:
            pitches.append(note_val)
        if (step_idx % 4) == 2:
            offbeat_hits += 1

        normalized_events.append({
            "step": round(step_val, 3),
            "note": note_val,
            "velocity": int(max(1, min(127, round(vel)))),
            "duration_steps": round(dur, 3),
        })

    step_density = len(active_steps) / float(total_steps)
    offbeat_ratio = (offbeat_hits / float(len(normalized_events))) if normalized_events else 0.0
    unique_pitches = len(set(pitches))
    pitch_span = (max(pitches) - min(pitches)) if len(pitches) >= 2 else 0
    avg_vel = (sum(velocities) / float(len(velocities))) if velocities else 0.0

    if pitches and unique_pitches >= 3:
        loop_type = "melody" if pitch_span >= 5 else "bassline"
    elif pitches and unique_pitches > 0:
        loop_type = "chord_stab"
    else:
        loop_type = "rhythm"

    style = (
        style_hint
        if style_hint in STYLE_PROFILES
        else _infer_style(float(bpm), step_density, offbeat_ratio, loop_type)
    )
    energy_score = min(
        1.0,
        round(
            0.55 * step_density
            + 0.25 * (avg_vel / 127.0)
            + 0.20 * min(1.0, pitch_span / 24.0),
            4,
        ),
    )

    sig_payload = json.dumps(
        {
            "type": loop_type,
            "style": style,
            "bars": bars,
            "steps_per_bar": steps_per_bar,
            "events": normalized_events,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    pattern_sig = f"{style}:{loop_type}:{hashlib.sha1(sig_payload.encode('utf-8')).hexdigest()[:12]}"

    features = LoopFeatures(
        loop_type=loop_type,
        style=style,
        bpm=float(bpm),
        bars=int(bars),
        steps_per_bar=int(steps_per_bar),
        total_steps=int(total_steps),
        step_density=round(step_density, 4),
        offbeat_ratio=round(offbeat_ratio, 4),
        note_count=len(normalized_events),
        unique_pitches=unique_pitches,
        pitch_span=pitch_span,
        avg_velocity=round(avg_vel, 2),
        energy_score=energy_score,
        pattern_sig=pattern_sig,
    )
    return features, {"events": normalized_events, "features": asdict(features)}


def _infer_style(bpm: float, density: float, offbeat_ratio: float, loop_type: str) -> str:
    if bpm >= 165:
        return "drum_and_bass"
    if bpm >= 145 and density >= 0.50:
        return "schranz"
    if bpm >= 140 and density >= 0.45:
        return "hard_techno"
    if bpm >= 138 and offbeat_ratio >= 0.20:
        return "psytrance"
    if loop_type in ("melody", "bassline") and 120 <= bpm <= 128 and density <= 0.45:
        return "melodic_techno"
    if offbeat_ratio >= 0.25 and 118 <= bpm <= 128:
        return "dub_techno"
    if density <= 0.30 and 122 <= bpm <= 130:
        return "minimal_techno"
    return "deep_techno"


def ensure_loops_schema(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS loops (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            loop_type TEXT NOT NULL,
            style TEXT NOT NULL,
            bpm REAL NOT NULL,
            bars INTEGER NOT NULL,
            steps_per_bar INTEGER NOT NULL,
            root_note TEXT,
            scale TEXT,
            energy_score REAL NOT NULL DEFAULT 0.0,
            pattern_sig TEXT NOT NULL UNIQUE,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL
        );
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_loops_style_type ON loops(style, loop_type);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_loops_bpm ON loops(bpm);")
    conn.commit()


def save_loop(
    name: str,
    events: list[dict[str, Any]],
    *,
    db_path: Path = DEFAULT_DB_PATH,
    bpm: float = 126.0,
    bars: int = 2,
    steps_per_bar: int = 16,
    root_note: str | None = None,
    scale: str | None = None,
    style_hint: str | None = None,
) -> dict[str, Any]:
    features, payload = analyze_symbolic_loop(
        events, bpm=bpm, bars=bars, steps_per_bar=steps_per_bar, style_hint=style_hint
    )
    now = time.time()
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        ensure_loops_schema(conn)
        conn.execute(
            """
            INSERT INTO loops (
                name, loop_type, style, bpm, bars, steps_per_bar,
                root_note, scale, energy_score, pattern_sig, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(pattern_sig) DO UPDATE SET
                name=excluded.name,
                bpm=excluded.bpm,
                energy_score=excluded.energy_score,
                payload_json=excluded.payload_json
            """,
            (
                name,
                features.loop_type,
                features.style,
                features.bpm,
                features.bars,
                features.steps_per_bar,
                root_note,
                scale,
                features.energy_score,
                features.pattern_sig,
                json.dumps(payload, separators=(",", ":")),
                now,
            ),
        )
        conn.commit()
        row = conn.execute(
            """
            SELECT id, name, loop_type, style, bpm, bars, steps_per_bar,
                   root_note, scale, energy_score, pattern_sig, created_at
            FROM loops WHERE pattern_sig = ?
            """,
            (features.pattern_sig,),
        ).fetchone()
    finally:
        conn.close()

    return {
        "id": row[0],
        "name": row[1],
        "loop_type": row[2],
        "style": row[3],
        "bpm": row[4],
        "bars": row[5],
        "steps_per_bar": row[6],
        "root_note": row[7],
        "scale": row[8],
        "energy_score": row[9],
        "pattern_sig": row[10],
        "created_at": row[11],
        "events": payload["events"],
    }


def query_loops(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    style: str | None = None,
    loop_type: str | None = None,
    bpm_min: float | None = None,
    bpm_max: float | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        ensure_loops_schema(conn)
        clauses: list[str] = []
        params: list[Any] = []
        if style:
            clauses.append("style = ?")
            params.append(style)
        if loop_type:
            clauses.append("loop_type = ?")
            params.append(loop_type)
        if bpm_min is not None:
            clauses.append("bpm >= ?")
            params.append(float(bpm_min))
        if bpm_max is not None:
            clauses.append("bpm <= ?")
            params.append(float(bpm_max))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, name, loop_type, style, bpm, bars, steps_per_bar,
                   root_note, scale, energy_score, pattern_sig, payload_json, created_at
            FROM loops
            {where_sql}
            ORDER BY energy_score DESC, id DESC
            LIMIT ?
        """
        params.append(int(limit))
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    out: list[dict[str, Any]] = []
    for r in rows:
        payload = json.loads(r[11]) if r[11] else {}
        out.append({
            "id": r[0],
            "name": r[1],
            "loop_type": r[2],
            "style": r[3],
            "bpm": r[4],
            "bars": r[5],
            "steps_per_bar": r[6],
            "root_note": r[7],
            "scale": r[8],
            "energy_score": r[9],
            "pattern_sig": r[10],
            "events": payload.get("events", []),
            "created_at": r[12],
        })
    return out


def build_track_loop_set(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    style: str = "deep_techno",
    bpm: float = 125.0,
    tolerance_bpm: float = 6.0,
) -> dict[str, list[dict[str, Any]]]:
    return {
        "rhythm": query_loops(
            db_path=db_path,
            style=style,
            loop_type="rhythm",
            bpm_min=bpm - tolerance_bpm,
            bpm_max=bpm + tolerance_bpm,
            limit=4,
        ),
        "bassline": query_loops(
            db_path=db_path,
            style=style,
            loop_type="bassline",
            bpm_min=bpm - tolerance_bpm,
            bpm_max=bpm + tolerance_bpm,
            limit=4,
        ),
        "melody": query_loops(
            db_path=db_path,
            style=style,
            loop_type="melody",
            bpm_min=bpm - tolerance_bpm,
            bpm_max=bpm + tolerance_bpm,
            limit=4,
        ),
        "chord_stab": query_loops(
            db_path=db_path,
            style=style,
            loop_type="chord_stab",
            bpm_min=bpm - tolerance_bpm,
            bpm_max=bpm + tolerance_bpm,
            limit=4,
        ),
    }
