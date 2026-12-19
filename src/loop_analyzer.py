from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from loop_dedup import compute_content_hash, ensure_content_hash_column, find_near_duplicate
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from harmony_melody import build_motif_degrees, build_scale_pool, pick_degree_midi
from rhythm_engines import build_bar_rhythm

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
    "raw_techno": {"bpm_range": (132, 146), "swing_hint": 0.51, "density_range": (0.35, 0.80)},
    "groovy_techno": {"bpm_range": (126, 136), "swing_hint": 0.57, "density_range": (0.30, 0.72)},
    "berlin_dub_techno": {"bpm_range": (118, 125), "swing_hint": 0.55, "density_range": (0.14, 0.42)},
    "hypnotic_hardgroove": {"bpm_range": (132, 144), "swing_hint": 0.58, "density_range": (0.35, 0.78)},
    "mental_techno": {"bpm_range": (126, 136), "swing_hint": 0.52, "density_range": (0.20, 0.60)},
    "lo_fi_techno": {"bpm_range": (122, 134), "swing_hint": 0.54, "density_range": (0.22, 0.65)},
    "detroit_techno": {"bpm_range": (122, 132), "swing_hint": 0.53, "density_range": (0.22, 0.62)},
    "tribal_techno": {"bpm_range": (128, 142), "swing_hint": 0.56, "density_range": (0.35, 0.82)},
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
    role_hint: str | None = None,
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
        vel = float(ev.get("velocity", ev.get("vel", 96)))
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

    step_note_counts: dict[int, int] = {}
    for ev in normalized_events:
        if ev["note"] is not None:
            s_key = int(round(float(ev["step"]))) % total_steps
            step_note_counts[s_key] = step_note_counts.get(s_key, 0) + 1

    poly_steps = sum(1 for cnt in step_note_counts.values() if cnt >= 2)
    avg_pitch = (sum(pitches) / float(len(pitches))) if pitches else 0.0
    max_pitch = max(pitches) if pitches else 0
    role_l = str(role_hint or "").strip().lower()

    if not pitches:
        loop_type = "rhythm"
    elif role_l in {"chord_stab", "dub_chord", "chords", "stab"} or (
        poly_steps >= 2 and avg_pitch >= 52.0
    ):
        loop_type = "chord_stab"
    elif role_l in {"bassline", "bass"} or (max_pitch <= 55 and avg_pitch <= 50.0):
        loop_type = "bassline"
    elif unique_pitches >= 3:
        loop_type = "melody" if pitch_span >= 7 or avg_pitch >= 56.0 else "bassline"
    else:
        loop_type = "bassline" if avg_pitch <= 52.0 else "chord_stab"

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
    role_hint: str | None = None,
) -> dict[str, Any]:
    features, payload = analyze_symbolic_loop(
        events,
        bpm=bpm,
        bars=bars,
        steps_per_bar=steps_per_bar,
        style_hint=style_hint,
        role_hint=role_hint,
    )
    now = time.time()
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        ensure_loops_schema(conn)
        ensure_content_hash_column(conn)
        _ev = payload.get("events") if isinstance(payload, dict) and isinstance(payload.get("events"), list) else events
        _content_hash = compute_content_hash(
            loop_type=features.loop_type,
            style=features.style,
            bpm=features.bpm,
            bars=features.bars,
            steps_per_bar=features.steps_per_bar,
            events=_ev,
        )
        _dup_id = find_near_duplicate(conn, _content_hash)
        if _dup_id is not None:
            row = conn.execute(
                """
                SELECT id, name, loop_type, style, bpm, bars, steps_per_bar,
                       root_note, scale, energy_score, pattern_sig, created_at
                FROM loops WHERE id = ?
                """,
                (_dup_id,),
            ).fetchone()
            if row is not None:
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
                    "deduplicated": True,
                    "duplicate_of": _dup_id,
                    "content_hash": _content_hash,
                }
        conn.execute(
            """
            INSERT INTO loops (
                name, loop_type, style, bpm, bars, steps_per_bar,
                root_note, scale, energy_score, pattern_sig, content_hash, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                _content_hash,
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



PLUGIN_DIR = Path("/opt/synapsBrain/generator_plugins")
_PLUGIN_CONFIG_PATH = Path("/opt/synapsBrain/data/admin_config.json")


def discover_generator_plugins() -> list[dict[str, Any]]:
    """Entdeckt Generator-Scripts im Plugin-Verzeichnis und ergänzt Aktivstatus."""
    disabled_ids: set[str] = set()
    if _PLUGIN_CONFIG_PATH.exists():
        try:
            import json
            cfg = json.loads(_PLUGIN_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and isinstance(cfg.get("disabled_generator_plugins"), list):
                disabled_ids = {str(x) for x in cfg["disabled_generator_plugins"]}
        except Exception:
            pass

    plugins: list[dict[str, Any]] = []
    if not PLUGIN_DIR.exists():
        return plugins

    import importlib.util
    for py_file in sorted(PLUGIN_DIR.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        mod_name = f"synaps_gen_plugin_{py_file.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, str(py_file))
            if not spec or not spec.loader:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, "generate_events", None)
            if not callable(fn):
                continue
            meta = getattr(mod, "PLUGIN_META", {}) or {}
            pid = str(meta.get("id") or py_file.stem)
            roles = [str(r).strip().lower() for r in (meta.get("roles") or []) if str(r).strip()]
            plugins.append({
                "id": pid,
                "file": py_file.name,
                "path": str(py_file),
                "name": str(meta.get("name") or pid),
                "roles": roles,
                "profiles": [str(p).strip().lower() for p in (meta.get("profiles") or [])],
                "description": str(meta.get("description") or ""),
                "enabled": pid not in disabled_ids,
                "callable": fn,
            })
        except Exception as exc:
            plugins.append({
                "id": py_file.stem,
                "file": py_file.name,
                "path": str(py_file),
                "name": py_file.stem,
                "roles": [],
                "profiles": [],
                "description": f"Fehler beim Laden: {exc}",
                "enabled": False,
                "callable": None,
            })
    return plugins


def build_symbolic_events_from_engines(
    *,
    role: str = "rhythm",
    bars: int = 2,
    steps_per_bar: int = 16,
    key: str = "F",
    scale: str = "minor",
    goal_profile: str = "hypnotic",
    template_mask: list[int] | None = None,
    euclid_cfg: dict[str, int] | None = None,
    neighbor_masks: dict[str, set[int]] | None = None,
    poly_ratio: tuple[int, int] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    norm_check_role = (role or "rhythm").strip().lower()
    matching_plugins = [
        p for p in discover_generator_plugins()
        if p.get("enabled") and callable(p.get("callable")) and (not p.get("roles") or norm_check_role in p["roles"])
    ]
    if matching_plugins and template_mask is None:
        p_rng = random.Random(int(seed))
        chosen_plugin = p_rng.choice(matching_plugins)
        try:
            p_events = chosen_plugin["callable"]({
                "role": norm_check_role,
                "bars": bars,
                "steps_per_bar": steps_per_bar,
                "key": key,
                "scale": scale,
                "goal_profile": goal_profile,
                "seed": seed,
            })
            if isinstance(p_events, list) and len(p_events) > 0:
                return p_events
        except Exception:
            pass

    rng = random.Random(seed)
    spb = max(4, int(steps_per_bar))
    total_bars = max(1, int(bars))

    norm_role = (role or "rhythm").strip().lower()
    is_melodic = norm_role in {"bass", "bassline", "melody", "lead", "dub_chord", "chords", "stab"}

    default_templates: dict[str, list[int]] = {
        "kick": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
        "rhythm": [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0],
        "hat": [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        "perc": [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0],
        "bass": [1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
        "melody": [1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0],
        "dub_chord": [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],
    }
    mask_template = (
        template_mask
        if template_mask is not None
        else default_templates.get(norm_role, default_templates["rhythm"])
    )
    euclid_params = euclid_cfg if euclid_cfg is not None else {"pulses": max(2, spb // 4), "rotation": 0}
    neighbors = neighbor_masks if neighbor_masks is not None else {}

    low_midi, high_midi = (36, 55) if norm_role in {"bass", "bassline"} else (48, 76)
    pool = build_scale_pool(key=key, scale=scale, low_midi=low_midi, high_midi=high_midi)
    motif = build_motif_degrees(rng=rng, role="bass" if norm_role in {"bass", "bassline"} else "melody")

    events: list[dict[str, Any]] = []
    motif_idx = 0

    for bar_idx in range(total_bars):
        bar_mask = build_bar_rhythm(
            rng=rng,
            role=norm_role,
            steps_per_bar=spb,
            bar_idx=bar_idx,
            total_bars=total_bars,
            goal_profile=goal_profile,
            template_mask=mask_template,
            euclid_cfg=euclid_params,
            neighbor_masks=neighbors,
            poly_ratio=poly_ratio,
        )
        bar_offset = bar_idx * spb

        for step_in_bar, hit in enumerate(bar_mask):
            if hit != 1:
                continue

            abs_step = float(bar_offset + step_in_bar)
            accent = 14 if (step_in_bar % 4 == 0) else (8 if (step_in_bar % 2 == 0) else -4)
            base_vel = 108 if goal_profile == "kinetic" else (88 if goal_profile == "hypnotic" else 98)
            vel = max(35, min(127, base_vel + accent + rng.randint(-6, 6)))

            if is_melodic:
                deg = motif[motif_idx % len(motif)]
                octave_shift = (
                    1
                    if (norm_role in {"melody", "lead"} and step_in_bar >= spb // 2 and rng.random() < 0.35)
                    else 0
                )
                motif_idx += 1
                if norm_role in {"dub_chord", "chords", "stab"}:
                    dur = 1.5
                    chord_degs = [deg, deg + 2, deg + 4]
                    for v_idx, c_deg in enumerate(chord_degs):
                        v_note = pick_degree_midi(pool, c_deg, octave_shift=octave_shift)
                        v_vel = max(35, min(127, vel - v_idx * 5))
                        events.append({
                            "step": abs_step,
                            "note": v_note,
                            "velocity": int(v_vel),
                            "duration_steps": float(dur),
                        })
                else:
                    note_midi: int | None = pick_degree_midi(pool, deg, octave_shift=octave_shift)
                    dur = 0.75 if norm_role in {"bass", "bassline"} else 0.5
                    events.append({
                        "step": abs_step,
                        "note": note_midi,
                        "velocity": int(vel),
                        "duration_steps": float(dur),
                    })
            else:
                dur = 0.25 if norm_role in {"hat", "perc"} else 0.5
                events.append({
                    "step": abs_step,
                    "note": None,
                    "velocity": int(vel),
                    "duration_steps": float(dur),
                })

    return events


def generate_and_save_loop(
    name: str,
    *,
    role: str = "rhythm",
    bpm: float = 126.0,
    bars: int = 2,
    steps_per_bar: int = 16,
    key: str = "F",
    scale: str = "minor",
    goal_profile: str = "hypnotic",
    style_hint: str | None = None,
    template_mask: list[int] | None = None,
    euclid_cfg: dict[str, int] | None = None,
    neighbor_masks: dict[str, set[int]] | None = None,
    poly_ratio: tuple[int, int] | None = None,
    seed: int = 42,
    db_path: Path = DEFAULT_DB_PATH,
    existing_sigs: set[str] | None = None,
    max_retries: int = 10,
) -> dict[str, Any]:
    known_sigs: set[str] = set(existing_sigs) if existing_sigs else set()
    p_db = Path(db_path)
    if p_db.exists():
        try:
            c = sqlite3.connect(str(p_db), timeout=10.0)
            c.execute("CREATE TABLE IF NOT EXISTS loops (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, loop_type TEXT NOT NULL, style TEXT NOT NULL, bpm REAL NOT NULL, bars INTEGER NOT NULL, steps_per_bar INTEGER NOT NULL, root_note TEXT, scale TEXT, energy_score REAL NOT NULL DEFAULT 0.0, pattern_sig TEXT NOT NULL UNIQUE, payload_json TEXT NOT NULL, created_at REAL NOT NULL);")
            known_sigs.update(r[0] for r in c.execute("SELECT pattern_sig FROM loops WHERE pattern_sig IS NOT NULL"))
            c.close()
        except Exception:
            pass

    cur_seed = int(seed)
    events: list[dict[str, Any]] = []
    for attempt in range(max(1, int(max_retries)) + 1):
        cand_events = build_symbolic_events_from_engines(
            role=role,
            bars=bars,
            steps_per_bar=steps_per_bar,
            key=key,
            scale=scale,
            goal_profile=goal_profile,
            template_mask=template_mask,
            euclid_cfg=euclid_cfg,
            neighbor_masks=neighbor_masks,
            poly_ratio=poly_ratio,
            seed=cur_seed,
        )
        events = cand_events
        feat, _ = analyze_symbolic_loop(
            cand_events,
            bpm=bpm,
            bars=bars,
            steps_per_bar=steps_per_bar,
            style_hint=style_hint,
            role_hint=role,
        )
        if feat.pattern_sig not in known_sigs:
            known_sigs.add(feat.pattern_sig)
            break
        cur_seed = int(seed) + (attempt + 1) * 7919 + random.randint(1, 9999)

    saved = save_loop(
        name=name,
        events=events,
        db_path=db_path,
        bpm=bpm,
        bars=bars,
        steps_per_bar=steps_per_bar,
        root_note=key if role != "rhythm" else None,
        scale=scale if role != "rhythm" else None,
        style_hint=style_hint,
    )
    if existing_sigs is not None and saved.get("pattern_sig"):
        existing_sigs.add(str(saved["pattern_sig"]))
    return saved


def promote_top_candidates_to_loops(
    db_path: str | Path,
    pool_limit: int = 100,
    top_k: int = 10,
    min_score: float = 0.0,
    existing_sigs: set[str] | None = None,
) -> dict:
    """Prueft Top-Kandidaten aus pattern_candidates und uebernimmt die besten K in loops."""
    import json as _json
    import sqlite3 as _sqlite3
    import time as _time

    pool_limit = max(1, min(5000, int(pool_limit)))
    top_k = max(0, min(500, int(top_k)))
    min_score = float(min_score)
    if top_k == 0:
        return {"checked": 0, "passed": 0, "promoted": 0}

    role_map = {
        "kick": "rhythm",
        "hat": "rhythm",
        "snare": "rhythm",
        "perc": "rhythm",
        "drums": "rhythm",
        "rhythm": "rhythm",
        "bass": "bassline",
        "bassline": "bassline",
        "melody": "melody",
        "chord_stab": "chord_stab",
        "chords": "chord_stab",
    }

    p = Path(db_path)
    if not p.exists():
        return {"checked": 0, "passed": 0, "promoted": 0}

    conn = _sqlite3.connect(str(p), timeout=30.0)
    conn.row_factory = _sqlite3.Row
    try:
        ensure_loops_schema(conn)
        rows = conn.execute(
            """
            SELECT pattern_sig, role, style, generator, key_name, scale_name,
                   bpm, bars, steps_per_bar, score, status, density, pitch_span, payload_json
            FROM pattern_candidates
            WHERE score >= ?
              AND COALESCE(status, '') NOT IN ('rejected', 'pruned', 'bad')
              AND NOT EXISTS (
                  SELECT 1 FROM loops l WHERE l.pattern_sig = pattern_candidates.pattern_sig
              )
            ORDER BY score DESC, id DESC
            LIMIT ?
            """,
            (min_score, pool_limit),
        ).fetchall()

        known_sigs = set(existing_sigs or ())
        known_sigs.update(
            r[0] for r in conn.execute("SELECT pattern_sig FROM loops WHERE pattern_sig IS NOT NULL")
        )

        passed = []
        for r in rows:
            sig = (r["pattern_sig"] or "").strip()
            if not sig:
                continue
            raw_payload = r["payload_json"] or ""
            try:
                payload = _json.loads(raw_payload) if isinstance(raw_payload, str) else dict(raw_payload)
            except Exception:
                continue
            events = payload.get("events") if isinstance(payload, dict) else None
            if not isinstance(events, list) or len(events) == 0:
                continue
            role_raw = (r["role"] or "rhythm").strip().lower()
            loop_type = role_map.get(role_raw, role_raw or "rhythm")
            style = (r["style"] or "deep_techno").strip()
            bpm = float(r["bpm"] or 126.0)
            bars = max(1, int(r["bars"] or 1))
            spb = max(1, int(r["steps_per_bar"] or 16))
            score = float(r["score"] or 0.0)
            energy = max(0.0, min(1.0, float(r["density"] if r["density"] is not None else score)))

            feats = payload.get("features") if isinstance(payload.get("features"), dict) else {}
            feats.setdefault("loop_type", loop_type)
            feats.setdefault("role_slot", role_raw)
            feats.setdefault("style", style)
            feats.setdefault("bpm", bpm)
            feats.setdefault("bars", bars)
            feats.setdefault("steps_per_bar", spb)
            feats.setdefault("energy_score", energy)
            feats.setdefault("promoted_from_candidates", True)
            payload["events"] = events
            payload["features"] = feats

            passed.append({
                "name": f"promo_{style}_{role_raw}_{sig[-8:]}",
                "loop_type": loop_type,
                "style": style,
                "bpm": bpm,
                "bars": bars,
                "steps_per_bar": spb,
                "root_note": r["key_name"] or "C",
                "scale": r["scale_name"] or "minor",
                "energy_score": energy,
                "pattern_sig": sig,
                "payload_json": _json.dumps(payload, ensure_ascii=False),
                "created_at": _time.time(),
            })

        selected_items = list(passed[:top_k])
        selected_sigs = {it["pattern_sig"] for it in selected_items}
        for target_bars, quota in ((32, 2), (64, 2)):
            added = 0
            for it in passed:
                if int(it.get("bars") or 0) == target_bars and it["pattern_sig"] not in selected_sigs:
                    selected_items.append(it)
                    selected_sigs.add(it["pattern_sig"])
                    added += 1
                    if added >= quota:
                        break

        promoted = 0
        now_ts = _time.time()
        for item in selected_items:
            sig = item["pattern_sig"]
            if sig in known_sigs:
                continue
            conn.execute(
                """
                INSERT INTO loops (
                    name, loop_type, style, bpm, bars, steps_per_bar,
                    root_note, scale, energy_score, pattern_sig, payload_json,
                    created_at, is_anchor
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(pattern_sig) DO NOTHING
                """,
                (
                    item["name"], item["loop_type"], item["style"], item["bpm"],
                    item["bars"], item["steps_per_bar"], item["root_note"], item["scale"],
                    item["energy_score"], sig, item["payload_json"], now_ts,
                ),
            )
            if conn.total_changes:
                known_sigs.add(sig)
                promoted += 1

        conn.commit()
        return {"checked": len(rows), "passed": len(passed), "promoted": promoted}
    finally:
        conn.close()
