from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


def compute_content_hash(
    *,
    loop_type: str | None,
    style: str | None,
    bpm: float | int | None,
    bars: int | None,
    steps_per_bar: int | None,
    events: list[dict[str, Any]] | None,
) -> str:
    norm_events: list[list[Any]] = []
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        raw_step = ev.get("step", ev.get("pos", ev.get("time", 0)))
        try:
            step_q = round(float(raw_step) * 4.0) / 4.0
        except Exception:
            step_q = 0.0
        note = ev.get("note", ev.get("midi", 0))
        vel = ev.get("velocity", 100)
        try:
            vel_q = int(round(float(vel) / 16.0)) * 16
        except Exception:
            vel_q = 96
        norm_events.append([step_q, note, vel_q])
    norm_events.sort()

    payload = {
        "type": (loop_type or "").strip().lower(),
        "style": (style or "").strip().lower(),
        "bpm": round(float(bpm or 126.0), 1),
        "bars": int(bars or 1),
        "spb": int(steps_per_bar or 16),
        "events": norm_events,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def ensure_content_hash_column(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(loops)").fetchall()}
    if "content_hash" not in cols:
        conn.execute("ALTER TABLE loops ADD COLUMN content_hash TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_loops_content_hash ON loops(content_hash)")


def find_near_duplicate(conn: sqlite3.Connection, content_hash: str) -> int | None:
    row = conn.execute(
        "SELECT id FROM loops WHERE content_hash = ? ORDER BY is_anchor DESC, id ASC LIMIT 1",
        (content_hash,),
    ).fetchone()
    return int(row[0]) if row else None


def backfill_content_hashes(db_path: Path, batch_size: int = 500) -> dict[str, int]:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    updated = 0
    duplicates_tagged = 0
    try:
        ensure_content_hash_column(conn)
        seen_hashes: dict[str, int] = {
            r["content_hash"]: int(r["id"])
            for r in conn.execute(
                "SELECT id, content_hash FROM loops WHERE content_hash IS NOT NULL"
            ).fetchall()
        }
        rows = conn.execute(
            """
            SELECT id, loop_type, style, bpm, bars, steps_per_bar, payload_json
            FROM loops
            WHERE content_hash IS NULL OR content_hash = ''
            LIMIT ?
            """,
            (batch_size,),
        ).fetchall()
        for r in rows:
            events: list[dict[str, Any]] = []
            raw_p = r["payload_json"]
            if isinstance(raw_p, str) and raw_p.strip():
                try:
                    parsed = json.loads(raw_p)
                    if isinstance(parsed, dict) and isinstance(parsed.get("events"), list):
                        events = parsed["events"]
                except Exception:
                    pass
            h = compute_content_hash(
                loop_type=r["loop_type"],
                style=r["style"],
                bpm=r["bpm"],
                bars=r["bars"],
                steps_per_bar=r["steps_per_bar"],
                events=events,
            )
            conn.execute("UPDATE loops SET content_hash = ? WHERE id = ?", (h, int(r["id"])))
            updated += 1
            if h in seen_hashes and seen_hashes[h] != int(r["id"]):
                duplicates_tagged += 1
            else:
                seen_hashes[h] = int(r["id"])
        conn.commit()
        return {"updated": updated, "near_duplicates_found": duplicates_tagged}
    finally:
        conn.close()


if __name__ == "__main__":
    res = backfill_content_hashes(Path("/opt/synapsBrain/data/synaps_brain.db"), batch_size=2000)
    print(res)
