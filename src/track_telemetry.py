import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("/opt/synapsBrain/data/synaps_brain.db")


def _context_hash(ctx: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "role": str(ctx.get("role", "")),
            "length_bucket": str(ctx.get("length_bucket", "")),
            "profile_id": str(ctx.get("profile_id", "")),
            "bpm_bucket": int(round(float(ctx.get("bpm", 0.0) or 0.0) / 2.0) * 2),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _event_reward(event_type: str, dwell_beats: float) -> float:
    if event_type == "project_commit":
        return 1.0
    if event_type == "take_keep":
        return 0.5
    if event_type == "take_swap":
        return -0.35
    if event_type == "slice_split":
        return 0.25
    if event_type == "dwell_tick":
        return min(0.4, max(0.0, dwell_beats / 32.0))
    return 0.0


def ingest_telemetry_batch(
    data: dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[int, dict[str, Any]]:
    events = data.get("events")
    if not isinstance(events, list):
        return 400, {"status": "error", "error": "events must be a list"}

    now = time.time()
    accepted = 0
    duplicates = 0
    errors: list[dict[str, Any]] = []

    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("BEGIN IMMEDIATE;")

        for idx, ev in enumerate(events):
            if not isinstance(ev, dict):
                errors.append({"index": idx, "error": "event must be an object"})
                continue

            event_id = str(ev.get("event_id", "")).strip()
            event_type = str(ev.get("event_type", "")).strip()
            take_id = str(ev.get("take_id", "")).strip()
            if not event_id or not event_type or not take_id:
                errors.append({"index": idx, "error": "missing event_id, event_type, or take_id"})
                continue

            cur = conn.execute(
                "INSERT OR IGNORE INTO track_telemetry_seen (event_id, received_at) VALUES (?, ?)",
                (event_id, now),
            )
            if cur.rowcount == 0:
                duplicates += 1
                continue

            session_id = str(ev.get("session_id", "default"))
            track_id = ev.get("track_id")
            loop_id = ev.get("loop_id")
            if loop_id is not None:
                try:
                    loop_id = int(loop_id)
                except (TypeError, ValueError):
                    loop_id = None

            module_name = ev.get("module_name")
            if module_name is not None:
                module_name = str(module_name).strip() or None
                if module_name is not None:
                    row = conn.execute(
                        "SELECT 1 FROM dsp_module_registry WHERE module_name = ?",
                        (module_name,),
                    ).fetchone()
                    if row is None:
                        module_name = f"unregistered:{module_name}"

            ctx = ev.get("context") if isinstance(ev.get("context"), dict) else {}
            payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            ts_val = float(ev.get("ts_unix", now) or now)

            conn.execute(
                """INSERT INTO track_telemetry_events
                   (event_id, session_id, event_type, take_id, loop_id, module_name, track_id, context_json, payload_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event_id,
                    session_id,
                    event_type,
                    take_id,
                    loop_id,
                    module_name,
                    str(track_id) if track_id is not None else None,
                    json.dumps(ctx, separators=(",", ":")),
                    json.dumps(payload, separators=(",", ":")),
                    ts_val,
                ),
            )

            role = str(ctx.get("role", "unknown"))
            length_bucket = str(ctx.get("length_bucket", "even_bar"))
            dwell_beats = float(payload.get("dwell_beats", ev.get("dwell_beats", 0.0)) or 0.0)
            splits_inc = 1 if event_type == "slice_split" else 0
            reward = _event_reward(event_type, dwell_beats)
            ctx_hash = _context_hash({**ctx, "role": role, "length_bucket": length_bucket})

            conn.execute(
                """INSERT INTO track_take_rollups
                   (take_id, context_hash, role, length_bucket, samples, dwell_sum_beats, reward_sum, splits_count, updated_at)
                   VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?)
                   ON CONFLICT(take_id, context_hash) DO UPDATE SET
                       samples = samples + 1,
                       dwell_sum_beats = dwell_sum_beats + excluded.dwell_sum_beats,
                       reward_sum = reward_sum + excluded.reward_sum,
                       splits_count = splits_count + excluded.splits_count,
                       updated_at = excluded.updated_at""",
                (take_id, ctx_hash, role, length_bucket, dwell_beats, reward, splits_inc, now),
            )

            if event_type == "param_delta" and module_name is not None:
                param_id = str(payload.get("param_id", ev.get("param_id", ""))).strip()
                delta = payload.get("delta", ev.get("delta"))
                if param_id and delta is not None:
                    delta_f = float(delta)
                    alpha = 0.2
                    existing = conn.execute(
                        "SELECT delta_ewma, samples FROM track_param_biases WHERE role = ? AND module_name = ? AND param_id = ?",
                        (role, module_name, param_id),
                    ).fetchone()
                    if existing is None:
                        conn.execute(
                            """INSERT INTO track_param_biases
                               (role, module_name, param_id, delta_ewma, samples, updated_at)
                               VALUES (?, ?, ?, ?, 1, ?)""",
                            (role, module_name, param_id, delta_f, now),
                        )
                    else:
                        new_ewma = (1.0 - alpha) * float(existing[0]) + alpha * delta_f
                        conn.execute(
                            """UPDATE track_param_biases
                               SET delta_ewma = ?, samples = samples + 1, updated_at = ?
                               WHERE role = ? AND module_name = ? AND param_id = ?""",
                            (new_ewma, now, role, module_name, param_id),
                        )

            accepted += 1

        conn.commit()
    except Exception as exc:
        conn.rollback()
        return 500, {"status": "error", "error": str(exc)}
    finally:
        conn.close()

    return 200, {
        "status": "ok",
        "accepted": accepted,
        "duplicates": duplicates,
        "errors": errors,
    }
