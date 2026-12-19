from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

DB_PATH = Path("/opt/synapsBrain/data/synaps_brain.db")
MANIFEST_SCRIPT = Path("/opt/synapsBrain/scripts/rebuild_bundles_manifest.py")
VACUUM_THRESHOLD_MB = 128.0
MAX_BUNDLES = 5000
GENERATE_BATCH_PER_RUN = 120

BUNDLE_ID_RE = re.compile(r"\bbnd_[A-Za-z0-9_:-]+\b")


def _collect_protected_bundle_ids(conn: sqlite3.Connection) -> set[str]:
    protected: set[str] = set()

    # Optional explizit gepinnte Bundles
    conn.execute(
        "CREATE TABLE IF NOT EXISTS pinned_bundles ("
        "bundle_id TEXT PRIMARY KEY, reason TEXT DEFAULT '', pinned_at REAL DEFAULT 0)"
    )
    for r in conn.execute("SELECT bundle_id FROM pinned_bundles"):
        if r[0]:
            protected.add(str(r[0]).strip())

    # Aus brain_decisions.control_json referenzierte Bundle-IDs einsammeln
    try:
        rows = conn.execute(
            "SELECT control_json FROM brain_decisions WHERE control_json LIKE '%bnd_%' ORDER BY id DESC LIMIT 5000"
        ).fetchall()
        for (raw,) in rows:
            if not raw:
                continue
            for m in BUNDLE_ID_RE.findall(str(raw)):
                protected.add(m)
    except sqlite3.Error:
        pass

    # Falls Telemetrie-Events Bundle-IDs tragen, ebenfalls schützen
    try:
        rows = conn.execute(
            "SELECT payload_json FROM track_telemetry_events WHERE payload_json LIKE '%bnd_%' ORDER BY rowid DESC LIMIT 5000"
        ).fetchall()
        for (raw,) in rows:
            if not raw:
                continue
            for m in BUNDLE_ID_RE.findall(str(raw)):
                protected.add(m)
    except sqlite3.Error:
        pass

    return protected


def _generate_bundles(conn: sqlite3.Connection, target_new: int = GENERATE_BATCH_PER_RUN) -> int:
    loops = [
        dict(r)
        for r in conn.execute(
            "SELECT id, name, loop_type, style, bpm, bars FROM loops WHERE bpm BETWEEN 80 AND 180"
        )
    ]
    if len(loops) < 4:
        return 0

    by_id = {int(l["id"]): l for l in loops}
    adj: dict[int, list[int]] = defaultdict(list)
    for r in conn.execute(
        "SELECT src_loop_id, dst_loop_id FROM loop_links_v2 ORDER BY compat_score DESC LIMIT 50000"
    ):
        s, d = int(r["src_loop_id"]), int(r["dst_loop_id"])
        if s in by_id and d in by_id:
            adj[s].append(d)
            adj[d].append(s)

    by_role: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for l in loops:
        st = (l.get("style") or "deep_techno").strip().lower()
        lt = (l.get("loop_type") or "rhythm").strip().lower()
        by_role[(st, lt)].append(l)

    existing_sigs = {
        tuple(r)
        for r in conn.execute(
            "SELECT rhythm_loop_id, bass_loop_id, harmonic_loop_id, control_loop_id FROM track_bundles"
        )
    }

    styles = sorted({(l.get("style") or "deep_techno").strip().lower() for l in loops if l.get("style")})
    if not styles:
        styles = ["deep_techno"]

    rng = random.Random(int(time.time()) ^ 420783)
    now = time.time()
    inserted = 0
    attempts = 0
    max_attempts = target_new * 25

    while inserted < target_new and attempts < max_attempts:
        attempts += 1
        st = rng.choice(styles)
        r_pool = by_role.get((st, "rhythm")) or by_role.get((st, "drum")) or loops
        b_pool = by_role.get((st, "bassline")) or by_role.get((st, "bass")) or loops
        h_pool = by_role.get((st, "chord_stab")) or by_role.get((st, "melody")) or loops

        r_loop = rng.choice(r_pool)
        rid = int(r_loop["id"])
        bpm = float(r_loop.get("bpm") or 128.0)

        def pick_near(pool: list[dict], exclude: set[int]) -> int | None:
            cands = [
                int(x["id"])
                for x in pool
                if int(x["id"]) not in exclude
                and abs(float(x.get("bpm") or bpm) - bpm) <= 6.0
            ]
            if not cands:
                cands = [int(x) for x in adj.get(rid, []) if int(x) not in exclude]
            return rng.choice(cands) if cands else None

        used = {rid}
        bid = pick_near(b_pool, used)
        if bid is not None:
            used.add(bid)
        hid = pick_near(h_pool, used)
        if hid is not None:
            used.add(hid)
        cid = pick_near(loops, used)
        if cid is not None:
            used.add(cid)

        sig = (rid, bid, hid, cid)
        if sig in existing_sigs:
            continue
        existing_sigs.add(sig)

        bars = int(r_loop.get("bars") or rng.choice([4, 8, 16, 32, 64]))
        ids_for_hash = [x for x in sig if x is not None]
        h_short = hashlib.sha256(f"{st}:{sig}:{bars}".encode()).hexdigest()[:10]
        bundle_id = f"bnd_auto_{h_short}"

        bpms = [float(by_id[x].get("bpm") or bpm) for x in ids_for_hash]
        spread = (max(bpms) - min(bpms)) if len(bpms) > 1 else 0.0
        diversity = round(max(0.36, min(0.99, 0.72 + 0.06 * len(ids_for_hash) - 0.02 * spread)), 4)
        bundle_score = round(max(0.55, min(0.97, 0.80 + 0.03 * (len(ids_for_hash) - 1) - 0.015 * spread)), 4)

        snapshot = {
            "schema_version": "synaps.track_mix_bridge.v1",
            "bundle_id": bundle_id,
            "master_clock": "synapsTRACK",
            "bpm": bpm,
            "bars": bars,
            "style_primary": st,
            "tracks": {
                "rhythm": rid,
                "bassline": bid,
                "harmonic": hid,
                "control_loop": cid,
            },
            "generated_by": "db_maintain",
        }

        conn.execute(
            """
            INSERT OR IGNORE INTO track_bundles (
                bundle_id, name, style_primary, bpm, bars,
                rhythm_loop_id, bass_loop_id, harmonic_loop_id, control_loop_id,
                bundle_score, interlock_avg, diversity_score, snapshot_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bundle_id,
                f"{st} · {bars}bar (auto)",
                st,
                bpm,
                bars,
                rid,
                bid,
                hid,
                cid,
                bundle_score,
                round(bundle_score * 0.9, 4),
                diversity,
                json.dumps(snapshot),
                now,
                now,
            ),
        )
        inserted += 1

    return inserted


def _prune_bundles(conn: sqlite3.Connection, max_bundles: int = MAX_BUNDLES) -> int:
    total = int(conn.execute("SELECT COUNT(*) FROM track_bundles").fetchone()[0])
    if total <= max_bundles:
        return 0

    protected = _collect_protected_bundle_ids(conn)
    excess = total - max_bundles

    candidates = conn.execute(
        """
        SELECT bundle_id
        FROM track_bundles
        ORDER BY COALESCE(bundle_score, 0.0) ASC, COALESCE(updated_at, 0.0) ASC
        """
    ).fetchall()

    to_delete = [str(r[0]) for r in candidates if str(r[0]) not in protected][:excess]
    if not to_delete:
        return 0

    placeholders = ",".join("?" for _ in to_delete)
    conn.execute(f"DELETE FROM track_bundles WHERE bundle_id IN ({placeholders})", to_delete)
    return len(to_delete)


def main() -> None:
    conn = sqlite3.connect(str(DB_PATH), timeout=60.0)
    conn.row_factory = sqlite3.Row
    try:
        generated = _generate_bundles(conn, GENERATE_BATCH_PER_RUN)
        deleted = _prune_bundles(conn, MAX_BUNDLES)
        conn.commit()
        total_after = int(conn.execute("SELECT COUNT(*) FROM track_bundles").fetchone()[0])
        print(f"bundles: generated={generated} pruned={deleted} total={total_after} cap={MAX_BUNDLES}")

        ckpt = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
        free_pages = int(conn.execute("PRAGMA freelist_count;").fetchone()[0])
        page_size = int(conn.execute("PRAGMA page_size;").fetchone()[0])
        free_mb = (free_pages * page_size) / (1024 * 1024)
        size_mb = DB_PATH.stat().st_size / (1024 * 1024) if DB_PATH.exists() else 0.0

        print(f"wal_checkpoint={ckpt} db_size={size_mb:.2f} MB freelist_count={free_pages} ({free_mb:.2f} MB)")

        if free_mb >= VACUUM_THRESHOLD_MB:
            print(f"Führe VACUUM aus, da {free_mb:.2f} MB >= {VACUUM_THRESHOLD_MB:.1f} MB freie Seiten anliegen...")
            conn.execute("VACUUM;")
            free_after = int(conn.execute("PRAGMA freelist_count;").fetchone()[0])
            size_after_mb = DB_PATH.stat().st_size / (1024 * 1024) if DB_PATH.exists() else 0.0
            print(f"VACUUM abgeschlossen: db_size={size_after_mb:.2f} MB freelist_count={free_after}")
        else:
            print(f"Kein VACUUM nötig (< {VACUUM_THRESHOLD_MB:.1f} MB).")
    finally:
        conn.close()

    if MANIFEST_SCRIPT.exists():
        subprocess.run([sys.executable, str(MANIFEST_SCRIPT)], check=False)


if __name__ == "__main__":
    main()
