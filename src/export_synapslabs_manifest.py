from __future__ import annotations
import json, sqlite3, time
from pathlib import Path

def _build_item(conn: sqlite3.Connection, r: sqlite3.Row) -> dict:
    snap = {}
    try:
        snap = json.loads(r["snapshot_json"] or "{}")
    except Exception:
        snap = {}
    lanes = conn.execute(
        "SELECT lane_id, track_role, lane_hash, locked, muted "
        "FROM track_automation_lanes WHERE bundle_id=? ORDER BY track_role, lane_id",
        (r["bundle_id"],),
    ).fetchall()
    return {
        "bundle_id": r["bundle_id"],
        "bars": int(r["bars"] or 16),
        "bpm": float(r["bpm"] or 126.0),
        "style": r["style_primary"] or "deep_techno",
        "score": round(float(r["bundle_score"] or 0.0), 4),
        "deterministic_hash": snap.get("deterministic_hash", ""),
        "automation_lanes": [dict(x) for x in lanes],
    }

def export_dub64_manifest(
    db_path: str = "/opt/synapsBrain/data/synaps_brain.db",
    out_path: str = "/opt/synapsBrain/data/dub_techno_64_manifest.json",
    limit: int = 5,
) -> dict:
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        candidates = conn.execute(
            """
            SELECT bundle_id, bars, bpm, style_primary, bundle_score,
                   rhythm_loop_id, bass_loop_id, snapshot_json
            FROM track_bundles
            WHERE style_primary = 'dub_techno' AND bars = 64
            ORDER BY bundle_score DESC
            """
        ).fetchall()

        selected = []
        seen_rhythms = set()
        for r in candidates:
            if len(selected) >= limit:
                break
            rhythm_id = r["rhythm_loop_id"]
            if rhythm_id in seen_rhythms:
                continue
            selected.append(r)
            seen_rhythms.add(rhythm_id)

        items = [_build_item(conn, r) for r in selected]
        payload = {
            "schema_version": "synaps.labs_manifest.v1",
            "profile": "dub_techno_64",
            "generated_at": int(time.time()),
            "bundles": items,
        }
        Path(out_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {"ok": True, "out": out_path, "count": len(items)}
    finally:
        conn.close()

def export_manifest(
    db_path: str = "/opt/synapsBrain/data/synaps_brain.db",
    out_path: str = "/opt/synapsBrain/data/synapslabs_bundles_manifest.json",
    limit: int = 12,
    max_per_style: int = 2,
    dub64_out_path: str | None = "/opt/synapsBrain/data/dub_techno_64_manifest.json",
    dub64_limit: int = 5,
) -> dict:
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        candidates = conn.execute(
            """
            SELECT bundle_id, bars, bpm, style_primary, bundle_score,
                   rhythm_loop_id, bass_loop_id, snapshot_json
            FROM track_bundles
            ORDER BY bundle_score DESC, bars DESC
            """
        ).fetchall()

        selected = []
        seen_cores = set()
        style_counts: dict[str, int] = {}

        # Runde 1: eindeutiger Kern (rhythm, bass) + Stil-Obergrenze
        for r in candidates:
            if len(selected) >= limit:
                break
            core = (r["rhythm_loop_id"], r["bass_loop_id"])
            style = r["style_primary"] or "deep_techno"
            if core in seen_cores or style_counts.get(style, 0) >= max_per_style:
                continue
            selected.append(r)
            seen_cores.add(core)
            style_counts[style] = style_counts.get(style, 0) + 1

        # Runde 2: falls noch Plätze frei sind, ohne Stil-Limit nach Score auffüllen
        if len(selected) < limit:
            picked_ids = {r["bundle_id"] for r in selected}
            for r in candidates:
                if len(selected) >= limit:
                    break
                core = (r["rhythm_loop_id"], r["bass_loop_id"])
                if r["bundle_id"] in picked_ids or core in seen_cores:
                    continue
                selected.append(r)
                picked_ids.add(r["bundle_id"])
                seen_cores.add(core)

        items = [_build_item(conn, r) for r in selected]
        payload = {
            "schema_version": "synaps.labs_manifest.v1",
            "generated_at": int(time.time()),
            "bundles": items,
        }
        Path(out_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        res = {"ok": True, "out": out_path, "count": len(items), "styles": style_counts}
    finally:
        conn.close()

    if dub64_out_path:
        res["dub64"] = export_dub64_manifest(
            db_path=db_path, out_path=dub64_out_path, limit=dub64_limit
        )
    return res

if __name__ == "__main__":
    print(json.dumps(export_manifest(), indent=2))
