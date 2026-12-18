import json
import sqlite3
import time
from pathlib import Path
from typing import Any

DB_PATH = Path("/opt/synapsBrain/data/synaps_brain.db")
TRACK_CFG_DIR = Path("/opt/synapsTRACK/config")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def get_overview() -> dict[str, Any]:
    conn = _connect()
    try:
        profiles = []
        for r in conn.execute("SELECT * FROM track_steering_profiles ORDER BY profile_id"):
            cfg = {}
            try:
                cfg = json.loads(r["config_json"] or "{}")
            except Exception:
                cfg = {}
            profiles.append({
                "profile_id": r["profile_id"],
                "bpm_min": r["bpm_min"],
                "bpm_max": r["bpm_max"],
                "bpm_target": r["bpm_target"],
                "explore_rate": r["explore_rate"],
                "wildcard_rate": r["wildcard_rate"],
                "preserve_preset": bool(r["preserve_preset"]),
                "updated_at": r["updated_at"],
                "config": cfg,
            })

        counts = {
            "seen": conn.execute("SELECT COUNT(*) FROM track_telemetry_seen").fetchone()[0],
            "events": conn.execute("SELECT COUNT(*) FROM track_telemetry_events").fetchone()[0],
            "rollups": conn.execute("SELECT COUNT(*) FROM track_take_rollups").fetchone()[0],
            "param_biases": conn.execute("SELECT COUNT(*) FROM track_param_biases").fetchone()[0],
            "take_tags": conn.execute("SELECT COUNT(*) FROM track_take_tags").fetchone()[0],
            "smoke_events": conn.execute(
                "SELECT COUNT(*) FROM track_telemetry_events WHERE event_id LIKE 'test-%' OR take_id LIKE 'take_smoke%'"
            ).fetchone()[0],
        }

        events = [dict(r) for r in conn.execute(
            """SELECT id, event_id, session_id, event_type, take_id, loop_id, module_name, track_id, created_at
               FROM track_telemetry_events ORDER BY id DESC LIMIT 50"""
        )]
        rollups = [dict(r) for r in conn.execute(
            """SELECT take_id, context_hash, role, length_bucket, samples, dwell_sum_beats, reward_sum, splits_count, updated_at
               FROM track_take_rollups ORDER BY updated_at DESC LIMIT 50"""
        )]
        biases = [dict(r) for r in conn.execute(
            """SELECT role, module_name, param_id, delta_ewma, samples, updated_at
               FROM track_param_biases ORDER BY updated_at DESC LIMIT 50"""
        )]

        return {
            "status": "ok",
            "counts": counts,
            "profiles": profiles,
            "events": events,
            "rollups": rollups,
            "param_biases": biases,
        }
    finally:
        conn.close()


def save_profile(data: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    cfg = data.get("config") if isinstance(data.get("config"), dict) else data
    profile_id = str(cfg.get("profile_id", "")).strip()
    if not profile_id:
        return 400, {"status": "error", "error": "profile_id required"}

    bpm = cfg.get("bpm") if isinstance(cfg.get("bpm"), dict) else {}
    exp = cfg.get("exploration") if isinstance(cfg.get("exploration"), dict) else {}
    host = cfg.get("host_policy") if isinstance(cfg.get("host_policy"), dict) else {}

    bpm_min = float(bpm.get("min", 120.0))
    bpm_max = float(bpm.get("max", 136.0))
    bpm_target = float(bpm.get("target", 130.0))
    explore_rate = float(exp.get("explore_rate", 0.25))
    wildcard_rate = float(exp.get("wildcard_rate", 0.15))
    preserve_preset = 1 if host.get("preserve_module_preset", True) else 0
    now = time.time()

    conn = _connect()
    try:
        conn.execute(
            """INSERT OR REPLACE INTO track_steering_profiles
               (profile_id, bpm_min, bpm_max, bpm_target, explore_rate, wildcard_rate, preserve_preset, config_json, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                profile_id, bpm_min, bpm_max, bpm_target,
                explore_rate, wildcard_rate, preserve_preset,
                json.dumps(cfg, indent=2), now,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    synced_file = None
    if bool(data.get("sync_track_config", True)):
        TRACK_CFG_DIR.mkdir(parents=True, exist_ok=True)
        out_path = TRACK_CFG_DIR / f"{profile_id}.json"
        out_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        synced_file = str(out_path)

    return 200, {"status": "ok", "profile_id": profile_id, "synced_file": synced_file}


def cleanup_smoke(data: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    prefix = str(data.get("prefix", "test-")).strip() or "test-"
    take_prefix = str(data.get("take_prefix", "take_smoke")).strip() or "take_smoke"
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE;")
        ev_ids = [r[0] for r in conn.execute(
            "SELECT event_id FROM track_telemetry_events WHERE event_id LIKE ? OR take_id LIKE ?",
            (f"{prefix}%", f"{take_prefix}%"),
        )]
        cur_ev = conn.execute(
            "DELETE FROM track_telemetry_events WHERE event_id LIKE ? OR take_id LIKE ?",
            (f"{prefix}%", f"{take_prefix}%"),
        )
        cur_seen = 0
        if ev_ids:
            q = ",".join("?" for _ in ev_ids)
            cur_seen = conn.execute(
                f"DELETE FROM track_telemetry_seen WHERE event_id IN ({q})", ev_ids
            ).rowcount
        cur_roll = conn.execute(
            "DELETE FROM track_take_rollups WHERE take_id LIKE ?", (f"{take_prefix}%",)
        ).rowcount
        conn.commit()
        return 200, {
            "status": "ok",
            "deleted_events": cur_ev.rowcount,
            "deleted_seen": cur_seen,
            "deleted_rollups": cur_roll,
        }
    except Exception as exc:
        conn.rollback()
        return 500, {"status": "error", "error": str(exc)}
    finally:
        conn.close()


def seed_take_tags_from_loops() -> tuple[int, dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT id, loop_type, style, bars, root_note, scale, energy_score FROM loops"
        ).fetchall()
        batch = []
        for r in rows:
            loop_id = int(r["id"])
            take_id = f"loop_{loop_id}"
            energy = float(r["energy_score"] or 0.0)
            weight = round(max(0.5, min(2.0, 1.0 + energy * 0.25)), 3)
            bars = r["bars"]
            length_bucket = (
                "short_bar" if bars is not None and int(bars) < 4
                else "long_bar" if bars is not None and int(bars) > 8
                else "even_bar"
            )
            for axis, val in (
                ("style", r["style"]),
                ("property", r["loop_type"]),
                ("property", r["scale"]),
                ("property", r["root_note"]),
                ("structure", length_bucket),
            ):
                if val is None:
                    continue
                tag = str(val).strip().lower()
                if tag:
                    batch.append((take_id, loop_id, axis, tag, weight))
        conn.execute("BEGIN IMMEDIATE;")
        conn.executemany(
            """INSERT OR REPLACE INTO track_take_tags (take_id, loop_id, axis, tag, weight)
               VALUES (?, ?, ?, ?, ?)""",
            batch,
        )
        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM track_take_tags").fetchone()[0]
        return 200, {"status": "ok", "loops": len(rows), "tag_rows": len(batch), "total_take_tags": total}
    except Exception as exc:
        conn.rollback()
        return 500, {"status": "error", "error": str(exc)}
    finally:
        conn.close()
