from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def _row_to_loop_dict(row: sqlite3.Row, via: str, compat_score: float = 0.0) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if row["payload_json"]:
        try:
            payload = json.loads(row["payload_json"])
        except Exception:
            payload = {}
    return {
        "id": int(row["id"]),
        "name": row["name"],
        "loop_type": row["loop_type"],
        "style": row["style"],
        "bpm": float(row["bpm"] or 126.0),
        "bars": int(row["bars"] or 1),
        "steps_per_bar": int(row["steps_per_bar"] or 16),
        "root_note": row["root_note"],
        "scale": row["scale"],
        "energy_score": float(row["energy_score"] or 0.0),
        "pattern_sig": row["pattern_sig"],
        "is_anchor": int(row["is_anchor"] or 0),
        "events": payload.get("events") or [],
        "source_via": via,
        "compat_score": float(compat_score),
    }


def select_linked_loops(
    db_path: str | Path,
    *,
    anchor_loop_id: int | None = None,
    role_targets: list[str] | None = None,
    style: str | None = None,
    target_bpm: float = 126.0,
    max_bpm_delta: float = 5.0,
    limit_per_role: int = 2,
    relation_order: tuple[str, ...] = ("layer_pair", "transition"),
    exclude_ids: set[int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Graph-First-Auswahl aus loop_links mit Fallback auf den freien loops-Pool."""
    roles = [r.strip().lower() for r in (role_targets or ("rhythm", "bassline", "chord_stab", "melody"))]
    excluded = set(exclude_ids or ())
    result: dict[str, list[dict[str, Any]]] = {r: [] for r in roles}

    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        has_links = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='loop_links'"
            ).fetchone()
            is not None
        )

        for role in roles:
            picked_ids: set[int] = set(excluded)

            # 1. Graph-Lookup über loop_links (erst layer_pair, dann transition)
            if has_links and anchor_loop_id is not None:
                for rel in relation_order:
                    if len(result[role]) >= limit_per_role:
                        break
                    need = limit_per_role - len(result[role])
                    rows = conn.execute(
                        """
                        SELECT l.*, k.compat_score
                        FROM loop_links k
                        JOIN loops l ON l.id = k.dst_loop_id
                        WHERE k.src_loop_id = ?
                          AND k.relation = ?
                          AND LOWER(l.loop_type) = ?
                          AND ABS(COALESCE(l.bpm, ?) - ?) <= ?
                        ORDER BY k.compat_score DESC, l.is_anchor DESC, l.energy_score DESC
                        LIMIT ?
                        """,
                        (anchor_loop_id, rel, role, target_bpm, target_bpm, max_bpm_delta, need * 3),
                    ).fetchall()
                    for r in rows:
                        lid = int(r["id"])
                        if lid in picked_ids:
                            continue
                        if style and r["style"] and r["style"] != style and float(r["compat_score"] or 0.0) < 0.75:
                            continue
                        result[role].append(_row_to_loop_dict(r, via=f"graph:{rel}", compat_score=r["compat_score"]))
                        picked_ids.add(lid)
                        if len(result[role]) >= limit_per_role:
                            break

            # 2. Fallback auf den freien loops-Pool bei Treffermangel
            if len(result[role]) < limit_per_role:
                need = limit_per_role - len(result[role])
                excl_tuple = tuple(sorted(picked_ids)) if picked_ids else (-1,)
                placeholders = ",".join("?" for _ in excl_tuple)
                params: list[Any] = [role, *excl_tuple]
                style_sql = ""
                if style:
                    style_sql = " AND (style = ? OR is_anchor = 1)"
                    params.append(style)
                params.extend([target_bpm, target_bpm, max_bpm_delta, style or "", target_bpm, target_bpm, need])

                rows = conn.execute(
                    f"""
                    SELECT *, 0.0 AS compat_score
                    FROM loops
                    WHERE LOWER(loop_type) = ?
                      AND id NOT IN ({placeholders})
                      {style_sql}
                      AND ABS(COALESCE(bpm, ?) - ?) <= ?
                    ORDER BY is_anchor DESC,
                             CASE WHEN style = ? THEN 0 ELSE 1 END,
                             ABS(COALESCE(bpm, ?) - ?) ASC,
                             energy_score DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
                for r in rows:
                    lid = int(r["id"])
                    if lid in picked_ids:
                        continue
                    result[role].append(_row_to_loop_dict(r, via="pool:fallback", compat_score=0.0))
                    picked_ids.add(lid)
                    if len(result[role]) >= limit_per_role:
                        break
    finally:
        conn.close()

    return result
