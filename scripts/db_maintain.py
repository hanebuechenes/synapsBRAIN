from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path("/opt/synapsBrain/data/synaps_brain.db")
VACUUM_THRESHOLD_MB = 128.0


def main() -> None:
    conn = sqlite3.connect(str(DB_PATH), timeout=60.0)
    try:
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


if __name__ == "__main__":
    main()
