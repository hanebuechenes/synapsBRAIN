from __future__ import annotations
import json, sqlite3, time
from pathlib import Path

def export_manifest(db_path: str = "/opt/synapsBrain/data/synaps_brain.db", out_path: str = "/opt/synapsBrain/data/synapslabs_bundles_manifest.json", limit: int = 12) -> dict:
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT bundle_id, bars, bpm, style_primary, bundle_score, snapshot_json FROM track_bundles ORDER BY bundle_score DESC, bars DESC LIMIT ?", (limit,)).fetchall()
        items = []
        for r in rows:
            snap = {}
            try:
                snap = json.loads(r["snapshot_json"] or "{}")
            except Exception:
                snap = {}
            lanes = conn.execute("SELECT lane_id, track_role, lane_hash, locked, muted FROM track_automation_lanes WHERE bundle_id=? ORDER BY track_role, lane_id", (r["bundle_id"],)).fetchall()
            items.append({
                "bundle_id": r["bundle_id"],
                "bars": int(r["bars"] or 16),
                "bpm": float(r["bpm"] or 126.0),
                "style": r["style_primary"] or "deep_techno",
                "score": round(float(r["bundle_score"] or 0.0), 4),
                "deterministic_hash": snap.get("deterministic_hash", ""),
                "automation_lanes": [dict(x) for x in lanes],
            })
        payload = {"schema_version": "synaps.labs_manifest.v1", "generated_at": int(time.time()), "bundles": items}
        Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "out": out_path, "count": len(items)}
    finally:
        conn.close()

if __name__ == "__main__":
    print(json.dumps(export_manifest(), indent=2))
