from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

try:
    from src.tensor_engine import ensure_tensor_v2_schema
except ModuleNotFoundError:
    from tensor_engine import ensure_tensor_v2_schema


def _events_to_grid(payload_json: str | None, bars: int, spb: int) -> list[float]:
    total = max(1, bars * spb)
    grid = [0.0] * total
    if not payload_json:
        return grid
    try:
        data = json.loads(payload_json) if isinstance(payload_json, str) else dict(payload_json)
    except Exception:
        return grid
    events = data.get("events") if isinstance(data.get("events"), list) else []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        st = int(ev.get("step", ev.get("start_step", 0)) or 0) % total
        vel = float(ev.get("velocity", ev.get("vel", 0.8)) or 0.8)
        grid[st] = max(grid[st], min(1.5, max(0.0, vel)))
    return grid


def _lag_corr(a: list[float], b: list[float], lag: int) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    sa = [0.0] * n
    sb = [0.0] * n
    for i in range(n):
        j = (i + lag) % n
        sa[i] = a[i]
        sb[i] = b[j]
    ma = sum(sa) / n
    mb = sum(sb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(sa, sb))
    da = math.sqrt(sum((x - ma) ** 2 for x in sa))
    db = math.sqrt(sum((y - mb) ** 2 for y in sb))
    if da == 0.0 or db == 0.0:
        return 0.0
    return max(-1.0, min(1.0, num / (da * db)))


def _transfer_entropy_proxy(src: list[float], dst: list[float], lag: int = 1) -> float:
    n = min(len(src), len(dst))
    if n < 4:
        return 0.0
    lag = max(1, min(n - 1, abs(lag)))
    co_active = 0
    src_active = 0
    for i in range(n):
        s_on = src[i] > 0.15
        d_on = dst[(i + lag) % n] > 0.15
        if s_on:
            src_active += 1
            if d_on:
                co_active += 1
    if src_active == 0:
        return 0.0
    return max(0.0, min(1.0, co_active / src_active))


def seed_control_loops(db_path: str | Path) -> int:
    p = Path(db_path)
    if not p.exists():
        return 0
    conn = sqlite3.connect(str(p), timeout=30.0)
    try:
        ensure_tensor_v2_schema(conn)
        existing = conn.execute("SELECT COUNT(*) FROM control_loops").fetchone()[0]
        if existing >= 8:
            return 0
        now = time.time()
        presets = [
            ("lfo_dub_sweep_16", "lfo", "cutoff", "dub_techno", 126.0, 16, 0.0, "unipolar", "sine_slow"),
            ("env_sub_duck_8", "envelope", "drive", "deep_techno", 128.0, 8, 0.0, "unipolar", "exp_decay"),
            ("gate_ratchet_16", "gate_mask", "send_delay", "hypnotic_techno", 130.0, 16, 0.25, "unipolar", "euclid_5_16"),
            ("curve_filter_arc_32", "curve", "cutoff", "deep_techno", 127.0, 32, 0.0, "bipolar", "rise_drop_32"),
            ("curve_tension_64", "curve", "resonance", "hypnotic_techno", 128.0, 64, 0.5, "bipolar", "arc_64"),
            ("slew_vel_drift_16", "slew", "decay", "minimal_techno", 125.0, 16, 0.125, "bipolar", "walk_slew"),
            ("lfo_chord_wah_32", "lfo", "filter_freq", "dub_techno", 124.0, 32, 0.0, "bipolar", "dual_sine"),
            ("gate_ghost_fill_8", "gate_mask", "transient_shaper", "hardgroove", 134.0, 8, 0.75, "unipolar", "fill_tail"),
        ]
        inserted = 0
        for name, ctype, param, style, bpm, bars, phase, pol, shape in presets:
            steps = bars * 16
            vals = []
            for i in range(steps):
                t = (i / max(1, steps)) + phase
                if shape == "sine_slow":
                    v = 0.5 + 0.5 * math.sin(2.0 * math.pi * t * 2.0)
                elif shape == "exp_decay":
                    v = math.exp(-3.0 * ((i % 16) / 16.0))
                elif shape == "euclid_5_16":
                    v = 1.0 if ((i * 5) % 16) < 5 else 0.0
                elif shape == "rise_drop_32":
                    v = math.sin(math.pi * (i / max(1, steps)))
                elif shape == "arc_64":
                    v = 0.5 * (1.0 - math.cos(2.0 * math.pi * (i / max(1, steps))))
                else:
                    v = 0.5 + 0.5 * math.cos(2.0 * math.pi * t * 4.0)
                vals.append(round(v, 4))
            conn.execute(
                """
                INSERT INTO control_loops (
                    name, control_type, target_param, style, bpm, bars,
                    phase_offset, polarity, curve_json, tensor_f32, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (name, ctype, param, style, bpm, bars, phase, pol, json.dumps({"shape": shape, "values": vals[:256]}), now),
            )
            inserted += 1
        conn.commit()
        return inserted
    finally:
        conn.close()


def run_interlock_matching(
    db_path: str | Path,
    *,
    limit_loops: int = 160,
    experiment_id: str = "v2_balanced",
) -> dict[str, Any]:
    p = Path(db_path)
    if not p.exists():
        return {"ok": False, "error": "db missing"}
    seeded = seed_control_loops(p)
    conn = sqlite3.connect(str(p), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        ensure_tensor_v2_schema(conn)
        rows = conn.execute(
            """
            SELECT id, name, loop_type, style, bpm, bars, steps_per_bar, energy_score, payload_json
            FROM loops
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(8, min(600, int(limit_loops))),),
        ).fetchall()

        items = []
        for r in rows:
            bars = max(1, int(r["bars"] or 2))
            spb = max(1, int(r["steps_per_bar"] or 16))
            items.append({
                "id": int(r["id"]),
                "role": (r["loop_type"] or "rhythm").lower(),
                "style": (r["style"] or "deep_techno").lower(),
                "bpm": float(r["bpm"] or 126.0),
                "bars": bars,
                "spb": spb,
                "energy": float(r["energy_score"] or 0.5),
                "grid": _events_to_grid(r["payload_json"], bars, spb),
            })

        now = time.time()
        links_written = 0
        bundles = []
        lags = (-3, -2, -1, 0, 1, 2, 3)

        for i in range(len(items)):
            a = items[i]
            best_for_a = None
            for j in range(len(items)):
                if i == j:
                    continue
                b = items[j]
                if abs(a["bpm"] - b["bpm"]) > 12.0:
                    continue
                # Bevorzuge Drum-Interlock & Cross-Role-Kombinationen
                if a["role"] not in ("rhythm", "bassline", "dub_chord") and b["role"] not in ("rhythm", "bassline"):
                    continue
                best_lag = 0
                best_corr = -1.0
                for lag in lags:
                    c = _lag_corr(a["grid"], b["grid"], lag)
                    if c > best_corr:
                        best_corr = c
                        best_lag = lag

                n = min(len(a["grid"]), len(b["grid"]))
                overlap = sum(1 for k in range(n) if a["grid"][k] > 0.2 and b["grid"][k] > 0.2) / max(1, n)
                masking_penalty = round(min(1.0, overlap * (1.8 if a["role"] == b["role"] else 0.9)), 4)
                te = round(_transfer_entropy_proxy(a["grid"], b["grid"], lag=max(1, abs(best_lag))), 4)
                style_bonus = 0.12 if a["style"] == b["style"] else 0.0
                neg_space_bonus = 0.18 * (1.0 - masking_penalty)
                compat = max(0.0, min(1.0, 0.45 * ((best_corr + 1.0) * 0.5) + 0.25 * te + neg_space_bonus + style_bonus))
                compat = round(compat, 4)

                rel = "drum_interlock" if (a["role"] == "rhythm" and b["role"] == "rhythm") else "cross_role_lock"
                bundle_id = f"b_{min(a['id'], b['id'])}_{max(a['id'], b['id'])}"

                conn.execute(
                    """
                    INSERT INTO loop_links_v2 (
                        src_loop_id, dst_loop_id, relation, lag_steps, compat_score,
                        cross_corr, transfer_entropy, masking_penalty, bundle_id, experiment_id, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(src_loop_id, dst_loop_id, relation, lag_steps, experiment_id) DO UPDATE SET
                        compat_score=excluded.compat_score,
                        cross_corr=excluded.cross_corr,
                        transfer_entropy=excluded.transfer_entropy,
                        masking_penalty=excluded.masking_penalty,
                        bundle_id=excluded.bundle_id,
                        updated_at=excluded.updated_at
                    """,
                    (a["id"], b["id"], rel, best_lag, compat, round(best_corr, 4), te, masking_penalty, bundle_id, experiment_id, now),
                )
                links_written += 1

                if best_for_a is None or compat > best_for_a["compat_score"]:
                    best_for_a = {"src": a["id"], "dst": b["id"], "relation": rel, "lag": best_lag, "compat_score": compat, "bundle_id": bundle_id}

                if links_written >= 1200:
                    break
            if best_for_a:
                bundles.append(best_for_a)
            if links_written >= 1200:
                break

        conn.commit()
        bundles.sort(key=lambda x: x["compat_score"], reverse=True)
        return {
            "ok": True,
            "seeded_control_loops": seeded,
            "links_written": links_written,
            "top_bundles": bundles[:12],
        }
    finally:
        conn.close()
