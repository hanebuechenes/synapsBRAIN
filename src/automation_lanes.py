from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

AUTOMATION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS track_automation_lanes (
    lane_id TEXT PRIMARY KEY,
    bundle_id TEXT NOT NULL,
    track_role TEXT NOT NULL,
    dsp_module TEXT NOT NULL,
    param_key TEXT NOT NULL,
    param_index INTEGER NOT NULL DEFAULT 0,
    unit TEXT NOT NULL DEFAULT 'norm',
    min_val REAL NOT NULL DEFAULT 0.0,
    max_val REAL NOT NULL DEFAULT 1.0,
    default_val REAL NOT NULL DEFAULT 0.5,
    curve_mapping TEXT NOT NULL DEFAULT 'linear',
    slew_ms REAL NOT NULL DEFAULT 8.0,
    target_domain TEXT NOT NULL DEFAULT 'dsp_and_signal',
    bars INTEGER NOT NULL DEFAULT 32,
    resolution_ppq INTEGER NOT NULL DEFAULT 96,
    interp_mode TEXT NOT NULL DEFAULT 'smooth_slew',
    source_control_loop_id INTEGER,
    generator_mode TEXT NOT NULL DEFAULT 'hybrid',
    phase_offset_bars REAL NOT NULL DEFAULT 0.0,
    depth_norm REAL NOT NULL DEFAULT 0.65,
    polarity TEXT NOT NULL DEFAULT 'unipolar',
    section_overrides_json TEXT NOT NULL DEFAULT '[]',
    priority INTEGER NOT NULL DEFAULT 100,
    muted INTEGER NOT NULL DEFAULT 0,
    locked INTEGER NOT NULL DEFAULT 0,
    lane_hash TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS track_automation_keyframes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lane_id TEXT NOT NULL REFERENCES track_automation_lanes(lane_id) ON DELETE CASCADE,
    bar INTEGER NOT NULL,
    step_offset REAL NOT NULL DEFAULT 0.0,
    value_norm REAL NOT NULL,
    tension REAL NOT NULL DEFAULT 0.0,
    curve_type TEXT NOT NULL DEFAULT 'smooth_slew'
);

CREATE TABLE IF NOT EXISTS automation_feedback_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    bundle_id TEXT NOT NULL,
    lane_id TEXT NOT NULL,
    lane_hash TEXT NOT NULL,
    experiment_id TEXT NOT NULL DEFAULT 'track_live_v1',
    interlock_delta REAL NOT NULL DEFAULT 0.0,
    masking_delta REAL NOT NULL DEFAULT 0.0,
    clip_count INTEGER NOT NULL DEFAULT 0,
    reward_score REAL NOT NULL DEFAULT 0.0,
    accepted INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tal_bundle_role
    ON track_automation_lanes(bundle_id, track_role, priority DESC);
CREATE INDEX IF NOT EXISTS idx_tak_lane_pos
    ON track_automation_keyframes(lane_id, bar, step_offset);
CREATE INDEX IF NOT EXISTS idx_afe_lane_time
    ON automation_feedback_events(lane_id, created_at DESC);
"""


def ensure_automation_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(AUTOMATION_SCHEMA_SQL)
    conn.commit()


def _clamp01(val: Any, fallback: float = 0.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return fallback
    return max(0.0, min(1.0, num))


def _compute_lane_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def _normalize_keyframes(raw_kfs: Any, bars: int) -> list[dict[str, Any]]:
    if not isinstance(raw_kfs, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_kfs:
        if not isinstance(item, dict):
            continue
        bar = max(0, min(max(0, bars - 1), int(item.get("bar", 0) or 0)))
        step = max(0.0, float(item.get("step", item.get("step_offset", 0.0)) or 0.0))
        val = _clamp01(item.get("value", item.get("value_norm", 0.5)), 0.5)
        tension = max(-1.0, min(1.0, float(item.get("tension", 0.0) or 0.0)))
        curve_type = str(item.get("curve_type", "smooth_slew") or "smooth_slew")
        out.append({
            "bar": bar,
            "step": round(step, 4),
            "value": round(val, 4),
            "tension": round(tension, 4),
            "curve_type": curve_type,
        })
    out.sort(key=lambda k: (k["bar"], k["step"]))
    return out


def query_track_automation(
    db_path: str | Path,
    *,
    bundle_id: str | None = None,
    track_role: str | None = None,
) -> dict[str, Any]:
    p = Path(db_path)
    if not p.exists():
        return {"ok": False, "error": "db missing", "sub_tracks": []}
    conn = sqlite3.connect(str(p), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        ensure_automation_schema(conn)
        if bundle_id:
            bundle_row = conn.execute(
                "SELECT bundle_id, bpm, bars, style_primary, snapshot_json FROM track_bundles WHERE bundle_id = ?",
                (bundle_id,),
            ).fetchone()
        else:
            bundle_row = conn.execute(
                "SELECT bundle_id, bpm, bars, style_primary, snapshot_json FROM track_bundles ORDER BY bundle_score DESC, bars DESC LIMIT 1"
            ).fetchone()

        resolved_bundle_id = bundle_row["bundle_id"] if bundle_row else (bundle_id or "default")
        bpm = float(bundle_row["bpm"] or 126.0) if bundle_row else 126.0
        default_bars = int(bundle_row["bars"] or 32) if bundle_row else 32
        deterministic_hash = ""
        if bundle_row and bundle_row["snapshot_json"]:
            try:
                deterministic_hash = str(json.loads(bundle_row["snapshot_json"]).get("deterministic_hash", "") or "")
            except Exception:
                deterministic_hash = ""

        clauses = ["bundle_id = ?"]
        params: list[Any] = [resolved_bundle_id]
        if track_role:
            clauses.append("track_role = ?")
            params.append(track_role)

        lanes = conn.execute(
            f"SELECT * FROM track_automation_lanes WHERE {' AND '.join(clauses)} ORDER BY track_role ASC, priority DESC, lane_id ASC",
            params,
        ).fetchall()

        sub_tracks: list[dict[str, Any]] = []
        for lane in lanes:
            kfs = conn.execute(
                "SELECT bar, step_offset, value_norm, tension, curve_type FROM track_automation_keyframes WHERE lane_id = ? ORDER BY bar ASC, step_offset ASC, id ASC",
                (lane["lane_id"],),
            ).fetchall()
            last_fb = conn.execute(
                "SELECT reward_score, accepted, clip_count, created_at FROM automation_feedback_events WHERE lane_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                (lane["lane_id"],),
            ).fetchone()
            try:
                overrides = json.loads(lane["section_overrides_json"] or "[]")
            except Exception:
                overrides = []
            sub_tracks.append({
                "lane_id": lane["lane_id"],
                "track_role": lane["track_role"],
                "enabled": not bool(lane["muted"]),
                "locked": bool(lane["locked"]),
                "priority": int(lane["priority"]),
                "lane_hash": lane["lane_hash"],
                "binding": {
                    "dsp_module": lane["dsp_module"],
                    "param_key": lane["param_key"],
                    "param_index": int(lane["param_index"]),
                    "unit": lane["unit"],
                    "range": [float(lane["min_val"]), float(lane["max_val"])],
                    "curve_mapping": lane["curve_mapping"],
                    "default": float(lane["default_val"]),
                    "slew_ms": float(lane["slew_ms"]),
                    "target_domain": lane["target_domain"],
                },
                "generator": {
                    "mode": lane["generator_mode"],
                    "control_loop_id": lane["source_control_loop_id"],
                    "phase_offset_bars": float(lane["phase_offset_bars"]),
                    "depth_norm": float(lane["depth_norm"]),
                    "polarity": lane["polarity"],
                },
                "automation": {
                    "bars": int(lane["bars"]),
                    "interp_mode": lane["interp_mode"],
                    "keyframes": [
                        {
                            "bar": int(k["bar"]),
                            "step": float(k["step_offset"]),
                            "value": float(k["value_norm"]),
                            "tension": float(k["tension"]),
                            "curve_type": k["curve_type"],
                        }
                        for k in kfs
                    ],
                },
                "section_overrides": overrides,
                "latest_feedback": dict(last_fb) if last_fb else None,
            })

        return {
            "ok": True,
            "schema_version": "synaps.track_automation.v1",
            "bridge_schema": "synaps.track_mix_bridge.v1",
            "bundle_id": resolved_bundle_id,
            "deterministic_hash": deterministic_hash,
            "clock": {"master": "synapsTRACK", "bpm": bpm, "bars": default_bars, "steps_per_bar": 16, "ppq": 96},
            "sub_tracks": sub_tracks,
            "feedback_contract": {
                "endpoint": "/api/track/automation/feedback",
                "sample_rate_hint_hz": 240,
                "metrics_required": ["peak_db", "rms_db", "transient_overlap", "clip_samples"],
            },
        }
    finally:
        conn.close()


def upsert_track_automation(db_path: str | Path, data: dict[str, Any]) -> dict[str, Any]:
    p = Path(db_path)
    if not p.exists():
        return {"ok": False, "error": "db missing"}
    bundle_id = str(data.get("bundle_id") or "").strip()
    incoming = data.get("sub_tracks")
    if not bundle_id or not isinstance(incoming, list) or not incoming:
        return {"ok": False, "error": "bundle_id and non-empty sub_tracks required"}

    force_locked = bool(data.get("force_override_locked", False))
    now = time.time()
    conn = sqlite3.connect(str(p), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        ensure_automation_schema(conn)
        saved: list[dict[str, Any]] = []
        skipped_locked: list[str] = []

        for sub in incoming:
            if not isinstance(sub, dict):
                continue
            lane_id = str(sub.get("lane_id") or "").strip()
            if not lane_id:
                continue
            existing = conn.execute(
                "SELECT locked FROM track_automation_lanes WHERE lane_id = ?",
                (lane_id,),
            ).fetchone()
            if existing and bool(existing["locked"]) and not force_locked:
                skipped_locked.append(lane_id)
                continue

            binding = sub.get("binding") if isinstance(sub.get("binding"), dict) else {}
            gen = sub.get("generator") if isinstance(sub.get("generator"), dict) else {}
            auto = sub.get("automation") if isinstance(sub.get("automation"), dict) else {}
            rng = binding.get("range") if isinstance(binding.get("range"), list) and len(binding.get("range")) >= 2 else [0.0, 1.0]

            bars = max(1, min(256, int(auto.get("bars", sub.get("bars", 32)) or 32)))
            track_role = str(sub.get("track_role") or "master_bus").strip()
            dsp_module = str(binding.get("dsp_module") or "generic_dsp").strip()
            param_key = str(binding.get("param_key") or "param_0").strip()
            param_index = int(binding.get("param_index", 0) or 0)
            unit = str(binding.get("unit") or "norm").strip()
            min_val, max_val = float(rng[0]), float(rng[1])
            default_val = float(binding.get("default", min_val) or min_val)
            curve_mapping = str(binding.get("curve_mapping") or "linear").strip()
            slew_ms = max(0.0, float(binding.get("slew_ms", 8.0) or 8.0))
            target_domain = str(binding.get("target_domain") or "dsp_and_signal").strip()
            interp_mode = str(auto.get("interp_mode") or "smooth_slew").strip()
            priority = int(sub.get("priority", 100) or 100)
            muted = 0 if bool(sub.get("enabled", True)) else 1
            locked = 1 if bool(sub.get("locked", False)) else 0
            ctrl_id = int(gen["control_loop_id"]) if gen.get("control_loop_id") is not None else None
            gen_mode = str(gen.get("mode") or "hybrid").strip()
            phase_offset = float(gen.get("phase_offset_bars", 0.0) or 0.0)
            depth_norm = _clamp01(gen.get("depth_norm", 0.65), 0.65)
            polarity = str(gen.get("polarity") or "unipolar").strip()
            overrides = sub.get("section_overrides") if isinstance(sub.get("section_overrides"), list) else []
            keyframes = _normalize_keyframes(auto.get("keyframes"), bars)

            lane_hash = _compute_lane_hash({
                "bundle_id": bundle_id, "lane_id": lane_id, "track_role": track_role,
                "dsp_module": dsp_module, "param_key": param_key, "param_index": param_index,
                "bars": bars, "interp_mode": interp_mode, "keyframes": keyframes, "overrides": overrides,
            })

            conn.execute(
                """
                INSERT INTO track_automation_lanes (
                    lane_id, bundle_id, track_role, dsp_module, param_key, param_index,
                    unit, min_val, max_val, default_val, curve_mapping, slew_ms, target_domain,
                    bars, resolution_ppq, interp_mode, source_control_loop_id, generator_mode,
                    phase_offset_bars, depth_norm, polarity, section_overrides_json,
                    priority, muted, locked, lane_hash, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 96, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lane_id) DO UPDATE SET
                    bundle_id=excluded.bundle_id, track_role=excluded.track_role,
                    dsp_module=excluded.dsp_module, param_key=excluded.param_key,
                    param_index=excluded.param_index, unit=excluded.unit,
                    min_val=excluded.min_val, max_val=excluded.max_val,
                    default_val=excluded.default_val, curve_mapping=excluded.curve_mapping,
                    slew_ms=excluded.slew_ms, target_domain=excluded.target_domain,
                    bars=excluded.bars, interp_mode=excluded.interp_mode,
                    source_control_loop_id=excluded.source_control_loop_id,
                    generator_mode=excluded.generator_mode,
                    phase_offset_bars=excluded.phase_offset_bars,
                    depth_norm=excluded.depth_norm, polarity=excluded.polarity,
                    section_overrides_json=excluded.section_overrides_json,
                    priority=excluded.priority, muted=excluded.muted, locked=excluded.locked,
                    lane_hash=excluded.lane_hash, updated_at=excluded.updated_at
                """,
                (
                    lane_id, bundle_id, track_role, dsp_module, param_key, param_index,
                    unit, min_val, max_val, default_val, curve_mapping, slew_ms, target_domain,
                    bars, interp_mode, ctrl_id, gen_mode, phase_offset, depth_norm, polarity,
                    json.dumps(overrides), priority, muted, locked, lane_hash, now,
                ),
            )
            conn.execute("DELETE FROM track_automation_keyframes WHERE lane_id = ?", (lane_id,))
            for kf in keyframes:
                conn.execute(
                    "INSERT INTO track_automation_keyframes (lane_id, bar, step_offset, value_norm, tension, curve_type) VALUES (?, ?, ?, ?, ?, ?)",
                    (lane_id, kf["bar"], kf["step"], kf["value"], kf["tension"], kf["curve_type"]),
                )
            saved.append({"lane_id": lane_id, "lane_hash": lane_hash, "keyframes": len(keyframes)})

        conn.commit()
        return {"ok": True, "bundle_id": bundle_id, "saved_count": len(saved), "saved": saved, "skipped_locked": skipped_locked}
    finally:
        conn.close()


def record_automation_feedback(db_path: str | Path, data: dict[str, Any]) -> dict[str, Any]:
    p = Path(db_path)
    if not p.exists():
        return {"ok": False, "error": "db missing"}
    bundle_id = str(data.get("bundle_id") or "").strip()
    lane_id = str(data.get("lane_id") or "").strip()
    if not bundle_id or not lane_id:
        return {"ok": False, "error": "bundle_id and lane_id required"}

    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
    interlock_delta = float(data.get("interlock_delta", metrics.get("interlock_delta", 0.0)) or 0.0)
    masking_delta = float(data.get("masking_delta", metrics.get("transient_overlap_delta", 0.0)) or 0.0)
    clip_count = max(0, int(data.get("clip_samples", metrics.get("clip_samples", 0)) or 0))
    experiment_id = str(data.get("experiment_id") or "track_live_v1").strip()

    clip_penalty = min(1.0, clip_count / 64.0)
    reward = round(
        0.55 * max(-1.0, min(1.0, interlock_delta))
        - 0.45 * max(-1.0, min(1.0, masking_delta))
        - 1.25 * clip_penalty,
        4,
    )
    accepted = 1 if (clip_count == 0 and reward >= -0.05) else 0
    now = time.time()

    conn = sqlite3.connect(str(p), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        ensure_automation_schema(conn)
        lane_row = conn.execute(
            "SELECT lane_hash, locked FROM track_automation_lanes WHERE lane_id = ?",
            (lane_id,),
        ).fetchone()
        lane_hash = str(data.get("lane_hash") or (lane_row["lane_hash"] if lane_row else "unknown"))
        conn.execute(
            """
            INSERT INTO automation_feedback_events (
                bundle_id, lane_id, lane_hash, experiment_id,
                interlock_delta, masking_delta, clip_count, reward_score,
                accepted, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bundle_id, lane_id, lane_hash, experiment_id,
                interlock_delta, masking_delta, clip_count, reward,
                accepted, json.dumps(metrics), now,
            ),
        )
        auto_muted = False
        if clip_count > 128 and lane_row and not bool(lane_row["locked"]):
            conn.execute(
                "UPDATE track_automation_lanes SET muted = 1, updated_at = ? WHERE lane_id = ?",
                (now, lane_id),
            )
            auto_muted = True
        conn.commit()
        return {
            "ok": True,
            "bundle_id": bundle_id,
            "lane_id": lane_id,
            "lane_hash": lane_hash,
            "reward_score": reward,
            "accepted": bool(accepted),
            "auto_muted": auto_muted,
        }
    finally:
        conn.close()


def set_lane_flags(db_path: str, payload: dict) -> dict:
    bundle_id = str(payload.get("bundle_id") or "").strip()
    lane_id = str(payload.get("lane_id") or "").strip()
    if not bundle_id or not lane_id:
        return {"ok": False, "error": "bundle_id and lane_id required"}
    locked = 1 if payload.get("locked") else 0
    muted = 1 if payload.get("muted") else 0
    enabled = 0 if muted else (1 if payload.get("enabled", True) else 0)
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        ensure_automation_schema(conn)
        cur = conn.execute(
            "UPDATE track_automation_lanes SET locked=?, muted=?, enabled=?, updated_at=datetime('now') WHERE bundle_id=? AND lane_id=?",
            (locked, muted, enabled, bundle_id, lane_id),
        )
        conn.commit()
        return {"ok": cur.rowcount > 0, "updated": cur.rowcount, "bundle_id": bundle_id, "lane_id": lane_id, "locked": bool(locked), "muted": bool(muted), "enabled": bool(enabled)}
    finally:
        conn.close()
