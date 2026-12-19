from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

DB_DEFAULT = Path("/opt/synapsBrain/data/synaps_brain.db")
STATE_DEFAULT = Path("/opt/synapsBrain/data/link_worker_state.json")

DRUM_TYPES = {"rhythm", "kick", "hat", "snare", "perc", "drums"}


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS loop_links (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            src_loop_id INTEGER NOT NULL,
            dst_loop_id INTEGER NOT NULL,
            relation TEXT NOT NULL DEFAULT 'layer_pair',
            compat_score REAL NOT NULL DEFAULT 0.0,
            bpm_delta REAL NOT NULL DEFAULT 0.0,
            energy_delta REAL NOT NULL DEFAULT 0.0,
            source TEXT NOT NULL DEFAULT 'link_worker',
            created_at REAL NOT NULL,
            UNIQUE(src_loop_id, dst_loop_id, relation)
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_loop_links_src ON loop_links(src_loop_id, compat_score DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_loop_links_rel ON loop_links(relation, compat_score DESC)"
    )


def load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_id": 0, "cycles": 0}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def is_drum(loop_type: str | None) -> bool:
    return (loop_type or "").strip().lower() in DRUM_TYPES



import json as _json

def _extract_step_set(payload_json: str | None, steps_per_bar: int = 16, bars: int = 1) -> set[int]:
    """Extrahiert normalisierte Step-Indizes aus payload_json.events."""
    if not payload_json:
        return set()
    try:
        data = _json.loads(payload_json)
    except Exception:
        return set()
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, list) or not events:
        return set()

    grid_len = max(8, int(steps_per_bar or 16) * max(1, int(bars or 1)))
    steps: set[int] = set()
    for ev in events:
        if not isinstance(ev, dict):
            continue
        raw_step = ev.get("step", ev.get("pos", ev.get("time")))
        if raw_step is None:
            continue
        try:
            s = int(round(float(raw_step))) % grid_len
            steps.add(s)
        except Exception:
            continue
    return steps


def _drum_groove_score(steps_a: set[int], steps_b: set[int], type_a: str, type_b: str) -> float | None:
    """Bewertet Groove-Kompatibilität zwischen zwei Drum-Spuren (0.0..1.0 oder None)."""
    if not steps_a or not steps_b:
        return None
    inter = len(steps_a & steps_b)
    union = len(steps_a | steps_b)
    if union == 0:
        return None
    overlap = inter / union
    complement = 1.0 - overlap

    # Kick + Hat/Snare/Perc darf stärker verzahnt sein; gleiche Drum-Rolle lieber moderat überlappend
    if type_a == type_b:
        # 0.25..0.65 Overlap ist oft Variation/Call-Response, >0.85 wirkt wie Dublette
        if overlap > 0.90:
            return 0.25
        return max(0.0, min(1.0, 0.55 + 0.45 * (1.0 - abs(overlap - 0.45))))

    # Unterschiedliche Drum-Rollen: komplementäre Steps + leichter Anker-Groove
    return max(0.0, min(1.0, 0.65 * complement + 0.35 * min(1.0, overlap * 2.0)))


def score_pair(a: sqlite3.Row, b: sqlite3.Row, relation: str) -> tuple[float, float, float] | None:
    bpm_a = float(a["bpm"] or 126.0)
    bpm_b = float(b["bpm"] or 126.0)
    bpm_d = abs(bpm_a - bpm_b)

    max_bpm = 3.5 if relation == "drum_combo" else (4.0 if relation == "transition" else 6.0)
    if bpm_d > max_bpm:
        return None

    en_a = float(a["energy_score"] or 0.0)
    en_b = float(b["energy_score"] or 0.0)
    en_d = abs(en_a - en_b)

    if relation == "transition" and en_d > 0.25:
        return None

    same_style = (a["style"] or "") == (b["style"] or "")
    anchor_bonus = 0.05 if (a["is_anchor"] or b["is_anchor"]) else 0.0

    if relation == "drum_combo":
        score = (0.48 if same_style else 0.18) + 0.30 * (1.0 - bpm_d / max_bpm) + 0.22 * (1.0 - min(en_d, 1.0))
    elif relation == "transition":
        score = (0.50 if same_style else 0.20) + 0.30 * (1.0 - bpm_d / max_bpm) + 0.20 * (1.0 - en_d / 0.25)
    else:
        same_root = bool(a["root_note"]) and a["root_note"] == b["root_note"]
        same_scale = bool(a["scale"]) and a["scale"] == b["scale"]
        score = (
            (0.45 if same_style else 0.15)
            + 0.25 * (1.0 - bpm_d / max_bpm)
            + (0.15 if same_root else 0.0)
            + (0.10 if same_scale else 0.0)
            + 0.05 * (1.0 - min(en_d, 1.0))
        )

    score = round(max(0.0, min(1.0, score + anchor_bonus)), 4)
    return score, round(bpm_d, 2), round(en_d, 4)


def run_batch(db_path: Path, state_path: Path, batch_size: int = 80, cand_pool: int = 450) -> dict:
    state = load_state(state_path)
    last_id = int(state.get("last_id") or 0)

    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        ensure_schema(conn)

        sources = conn.execute(
            """
            SELECT id, name, loop_type, style, bpm, bars, steps_per_bar, root_note, scale, energy_score, is_anchor, payload_json
            FROM loops
            WHERE id > ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (last_id, batch_size),
        ).fetchall()

        if not sources:
            last_id = 0
            sources = conn.execute(
                """
                SELECT id, name, loop_type, style, bpm, bars, steps_per_bar, root_note, scale, energy_score, is_anchor, payload_json
                FROM loops
                ORDER BY id ASC
                LIMIT ?
                """,
                (batch_size,),
            ).fetchall()

        if not sources:
            return {"sources": 0, "upserts": 0, "drum_combos": 0, "last_id": 0}

        pool = conn.execute(
            """
            SELECT id, name, loop_type, style, bpm, bars, steps_per_bar, root_note, scale, energy_score, is_anchor, payload_json
            FROM loops
            ORDER BY is_anchor DESC, id DESC
            LIMIT ?
            """,
            (cand_pool,),
        ).fetchall()

        now = time.time()
        upserts = 0
        drum_combos = 0
        max_seen_id = last_id

        for a in sources:
            id_a = int(a["id"])
            if id_a > max_seen_id:
                max_seen_id = id_a
            type_a = (a["loop_type"] or "").strip().lower()
            a_drum = is_drum(type_a)

            drum_hits = []
            layer_hits = []
            trans_hits = []

            for b in pool:
                id_b = int(b["id"])
                if id_a == id_b:
                    continue
                type_b = (b["loop_type"] or "").strip().lower()
                b_drum = is_drum(type_b)

                if a_drum and b_drum and id_a != id_b:
                    res = score_pair(a, b, "drum_combo")
                    if res:
                        steps_a = _extract_step_set(a["payload_json"], a["steps_per_bar"], a["bars"])
                        steps_b = _extract_step_set(b["payload_json"], b["steps_per_bar"], b["bars"])
                        groove = _drum_groove_score(steps_a, steps_b, type_a, type_b)
                        final_score = res[0] if groove is None else round(0.65 * res[0] + 0.35 * groove, 4)
                        if final_score >= 0.62:
                            drum_hits.append((final_score, id_b, res[1], res[2]))

                if type_a == type_b:
                    res = score_pair(a, b, "transition")
                    if res and res[0] >= 0.60:
                        trans_hits.append((res[0], id_b, res[1], res[2]))
                else:
                    res = score_pair(a, b, "layer_pair")
                    if res and res[0] >= 0.58:
                        layer_hits.append((res[0], id_b, res[1], res[2]))

            for rel, hits, limit_k in (
                ("drum_combo", drum_hits, 5 if a_drum else 2),
                ("layer_pair", layer_hits, 4),
                ("transition", trans_hits, 3),
            ):
                hits.sort(reverse=True)
                for score, id_b, bpm_d, en_d in hits[:limit_k]:
                    conn.execute(
                        """
                        INSERT INTO loop_links (
                            src_loop_id, dst_loop_id, relation, compat_score,
                            bpm_delta, energy_delta, source, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(src_loop_id, dst_loop_id, relation) DO UPDATE SET
                            compat_score = MAX(loop_links.compat_score, excluded.compat_score),
                            bpm_delta = excluded.bpm_delta,
                            energy_delta = excluded.energy_delta,
                            source = 'link_worker'
                        """,
                        (id_a, id_b, rel, score, bpm_d, en_d, "link_worker", now),
                    )
                    upserts += 1
                    if rel == "drum_combo":
                        drum_combos += 1

        conn.commit()
        state["last_id"] = max_seen_id
        state["cycles"] = int(state.get("cycles") or 0) + 1
        save_state(state_path, state)

        return {
            "sources": len(sources),
            "upserts": upserts,
            "drum_combos": drum_combos,
            "last_id": max_seen_id,
            "cycles": state["cycles"],
        }
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DB_DEFAULT)
    ap.add_argument("--state", type=Path, default=STATE_DEFAULT)
    ap.add_argument("--batch-size", type=int, default=80)
    ap.add_argument("--cand-pool", type=int, default=450)
    ap.add_argument("--interval-sec", type=float, default=90.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    while True:
        try:
            summary = run_batch(args.db, args.state, args.batch_size, args.cand_pool)
            print(f"[link_worker] {summary}", flush=True)
        except Exception as exc:
            print(f"[link_worker] error: {exc}", flush=True)
        if args.once:
            break
        time.sleep(max(5.0, args.interval_sec))


if __name__ == "__main__":
    main()
