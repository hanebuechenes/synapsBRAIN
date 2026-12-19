from __future__ import annotations

import hashlib
import json
import math
import random
import sqlite3
import time
from pathlib import Path
from typing import Any

try:
    from src.tensor_engine import ensure_tensor_v2_schema
except ModuleNotFoundError:
    from tensor_engine import ensure_tensor_v2_schema


def ensure_bundle_schema(conn: sqlite3.Connection) -> None:
    ensure_tensor_v2_schema(conn)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS track_bundles (
            bundle_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            style_primary TEXT NOT NULL DEFAULT 'deep_techno',
            bpm REAL NOT NULL DEFAULT 126.0,
            bars INTEGER NOT NULL DEFAULT 32,
            rhythm_loop_id INTEGER,
            bass_loop_id INTEGER,
            harmonic_loop_id INTEGER,
            control_loop_id INTEGER,
            bundle_score REAL NOT NULL DEFAULT 0.0,
            interlock_avg REAL NOT NULL DEFAULT 0.0,
            diversity_score REAL NOT NULL DEFAULT 0.0,
            snapshot_json TEXT NOT NULL DEFAULT '{}',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_tb_score ON track_bundles(bundle_score DESC, bars DESC);
        """
    )
    conn.commit()


def _score_bundle(
    rhythm: dict[str, Any],
    bass: dict[str, Any] | None,
    harm: dict[str, Any] | None,
    ctrl: dict[str, Any] | None,
    link_map: dict[tuple[int, int], float],
    target_bars: int,
) -> tuple[float, float, float]:
    parts = [rhythm] + [x for x in (bass, harm) if x is not None]
    bpm_ref = float(rhythm["bpm"])
    bpm_pen = sum(min(1.0, abs(float(x["bpm"]) - bpm_ref) / 14.0) for x in parts) / max(1, len(parts))

    pair_scores: list[float] = []
    ids = [int(x["id"]) for x in parts]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            s = link_map.get((ids[i], ids[j])) or link_map.get((ids[j], ids[i]))
            if s is not None:
                pair_scores.append(float(s))
    interlock_avg = (sum(pair_scores) / len(pair_scores)) if pair_scores else 0.45

    roles_present = {x["role"] for x in parts}
    role_bonus = min(1.0, len(roles_present) / 3.0)
    bar_bonus = 1.0 if int(rhythm["bars"]) == target_bars else max(0.35, 1.0 - abs(int(rhythm["bars"]) - target_bars) / 64.0)
    ctrl_bonus = 0.0
    if ctrl is not None:
        ctrl_bonus = 0.12 if int(ctrl["bars"]) >= min(16, target_bars) else 0.06

    styles = {x["style"] for x in parts}
    diversity = min(1.0, 0.5 * (len(styles) / max(1, len(parts))) + 0.5 * (1.0 - bpm_pen))
    total = (
        0.45 * interlock_avg
        + 0.22 * role_bonus
        + 0.18 * bar_bonus
        + 0.15 * diversity
        + ctrl_bonus
        - 0.12 * bpm_pen
    )
    return round(max(0.0, min(1.5, total)), 4), round(interlock_avg, 4), round(diversity, 4)


def _build_track_snapshot(
    bundle_id: str,
    bpm: float,
    bars: int,
    style: str,
    rhythm: dict[str, Any],
    bass: dict[str, Any] | None,
    harm: dict[str, Any] | None,
    ctrl: dict[str, Any] | None,
) -> dict[str, Any]:
    sections = [
        {"name": "intro", "start_bar": 0, "bars": max(4, bars // 8), "active_roles": ["rhythm", "control"]},
        {"name": "groove_lock", "start_bar": max(4, bars // 8), "bars": max(8, bars // 2), "active_roles": ["rhythm", "bassline", "control"]},
        {"name": "peak_arc", "start_bar": max(12, (bars * 5) // 8), "bars": max(4, bars // 4), "active_roles": ["rhythm", "bassline", "harmonic", "control"]},
        {"name": "outro", "start_bar": max(16, (bars * 7) // 8), "bars": max(4, bars // 8), "active_roles": ["rhythm", "control"]},
    ]
    payload = {
        "schema_version": "synaps.track_mix_bridge.v1",
        "bundle_id": bundle_id,
        "master_clock": "synapsTRACK",
        "video_renderer_mode": "timeline_signal_only",
        "bpm": bpm,
        "bars": bars,
        "style_primary": style,
        "tracks": {
            "rhythm": rhythm["id"],
            "bassline": bass["id"] if bass else None,
            "harmonic": harm["id"] if harm else None,
            "control_loop": ctrl["id"] if ctrl else None,
        },
        "control_target": ctrl["target_param"] if ctrl else "cutoff",
        "sections": sections,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    payload["deterministic_hash"] = digest
    return payload


def solve_bundles(
    db_path: str | Path,
    *,
    limit_bundles: int = 24,
    annealing_steps: int = 240,
    seed: int = 20261219,
) -> dict[str, Any]:
    p = Path(db_path)
    if not p.exists():
        return {"ok": False, "error": "db missing"}
    conn = sqlite3.connect(str(p), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        ensure_bundle_schema(conn)
        loop_rows = conn.execute(
                """
                SELECT id, name, loop_type, style, bpm, bars, energy_score
                FROM loops
                ORDER BY (CASE WHEN loop_type IN ('melody', 'chord_stab') THEN 0 ELSE 1 END), id DESC
                LIMIT 2500
                """
            ).fetchall()
        if not loop_rows:
            return {"ok": False, "error": "no loops"}

        by_role: dict[str, list[dict[str, Any]]] = {"rhythm": [], "bassline": [], "harmonic": []}
        for r in loop_rows:
            role = (r["loop_type"] or "rhythm").lower()
            item = {
                "id": int(r["id"]),
                "name": r["name"] or f"loop_{r['id']}",
                "role": role,
                "style": (r["style"] or "deep_techno").lower(),
                "bpm": float(r["bpm"] or 126.0),
                "bars": int(r["bars"] or 2),
                "energy": float(r["energy_score"] or 0.5),
            }
            if role == "rhythm":
                by_role["rhythm"].append(item)
            elif role in ("bassline", "bass"):
                by_role["bassline"].append(item)
            else:
                by_role["harmonic"].append(item)

        ctrl_rows = conn.execute(
            "SELECT id, name, control_type, target_param, style, bpm, bars, polarity FROM control_loops ORDER BY id DESC"
        ).fetchall()
        controls = [dict(r) for r in ctrl_rows]

        link_rows = conn.execute(
            "SELECT src_loop_id, dst_loop_id, MAX(compat_score) AS s FROM loop_links_v2 GROUP BY src_loop_id, dst_loop_id"
        ).fetchall()
        link_map = {(int(r["src_loop_id"]), int(r["dst_loop_id"])): float(r["s"] or 0.0) for r in link_rows}

        rng = random.Random(seed)
        rhythms = by_role["rhythm"] or [dict(r) for r in loop_rows[:20]]
        basses = by_role["bassline"] or [None]
        harms = by_role["harmonic"] or [None]
        ctrls = controls or [None]

        target_bars_cycle = [16, 32, 64]
        now = time.time()
        written = 0
        top_out = []

        for idx in range(max(1, min(500, int(limit_bundles)))):
            target_bars = target_bars_cycle[idx % len(target_bars_cycle)]
            cur_r = rhythms[idx % len(rhythms)]
            cur_b = rng.choice(basses) if basses != [None] else None
            cur_h = rng.choice(harms) if harms != [None] else None
            cur_c = rng.choice(ctrls) if ctrls != [None] else None

            cur_score, cur_il, cur_div = _score_bundle(cur_r, cur_b, cur_h, cur_c, link_map, target_bars)
            best_state = (cur_r, cur_b, cur_h, cur_c, cur_score, cur_il, cur_div)

            # Simulated Annealing über Rollen-Kandidaten
            temp_start, temp_end = 0.25, 0.01
            steps = max(20, min(2400, int(annealing_steps)))
            for step in range(steps):
                t = temp_start * ((temp_end / temp_start) ** (step / max(1, steps - 1)))
                cand_r = rng.choice(rhythms) if rng.random() < 0.25 else cur_r
                cand_b = rng.choice(basses) if (basses != [None] and rng.random() < 0.45) else cur_b
                cand_h = rng.choice(harms) if (harms != [None] and rng.random() < 0.45) else cur_h
                cand_c = rng.choice(ctrls) if (ctrls != [None] and rng.random() < 0.35) else cur_c

                c_score, c_il, c_div = _score_bundle(cand_r, cand_b, cand_h, cand_c, link_map, target_bars)
                delta = c_score - cur_score
                if delta >= 0 or rng.random() < math.exp(delta / max(1e-4, t)):
                    cur_r, cur_b, cur_h, cur_c = cand_r, cand_b, cand_h, cand_c
                    cur_score, cur_il, cur_div = c_score, c_il, c_div
                    if c_score > best_state[4]:
                        best_state = (cand_r, cand_b, cand_h, cand_c, c_score, c_il, c_div)

            br, bb, bh, bc, b_score, b_il, b_div = best_state
            b_id = f"bnd_{target_bars}b_{br['id']}_{bb['id'] if bb else 0}_{bh['id'] if bh else 0}_{bc['id'] if bc else 0}"
            snap = _build_track_snapshot(b_id, float(br["bpm"]), target_bars, br["style"], br, bb, bh, bc)

            conn.execute(
                """
                INSERT INTO track_bundles (
                    bundle_id, name, style_primary, bpm, bars,
                    rhythm_loop_id, bass_loop_id, harmonic_loop_id, control_loop_id,
                    bundle_score, interlock_avg, diversity_score, snapshot_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(bundle_id) DO UPDATE SET
                    bundle_score=excluded.bundle_score,
                    interlock_avg=excluded.interlock_avg,
                    diversity_score=excluded.diversity_score,
                    snapshot_json=excluded.snapshot_json,
                    updated_at=excluded.updated_at
                """,
                (
                    b_id,
                    f"{br['style']} · {target_bars}bar",
                    br["style"],
                    float(br["bpm"]),
                    target_bars,
                    br["id"],
                    bb["id"] if bb else None,
                    bh["id"] if bh else None,
                    bc["id"] if bc else None,
                    b_score,
                    b_il,
                    b_div,
                    json.dumps(snap),
                    now,
                    now,
                ),
            )
            written += 1
            top_out.append({
                "bundle_id": b_id,
                "bars": target_bars,
                "style": br["style"],
                "bundle_score": b_score,
                "interlock_avg": b_il,
                "deterministic_hash": snap["deterministic_hash"],
            })

        conn.commit()
        top_out.sort(key=lambda x: x["bundle_score"], reverse=True)
        return {"ok": True, "bundles_written": written, "top_bundles": top_out[:10]}
    finally:
        conn.close()
