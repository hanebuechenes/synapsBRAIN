from __future__ import annotations

import json
import math
import sqlite3
import struct
import time
from pathlib import Path
from typing import Any

TENSOR_VERSION = 2
TENSOR_DIM = 32  # 32 float32 = 128 Bytes pro Pattern/Loop

STYLE_VOCAB: dict[str, list[str]] = {
    "macro": [
        "deep_techno", "dub_techno", "hypnotic_techno", "minimal_techno",
        "hardgroove", "industrial_techno", "detroit", "ambient_dub",
    ],
    "groove": [
        "locked_grid", "swing_pocket", "pushed_ahead", "dragged_behind",
        "polyrhythmic_3v4", "metric_modulation", "euclidean_drift", "micro_rubato",
    ],
    "texture": [
        "sub_canyon", "tape_saturated", "glassy_clicks", "dusty_lo_fi",
        "metallic_ring", "cavern_chord", "liquid_arp", "brittle_perc",
    ],
    "arc": [
        "hypnosis_flat", "slow_burn_32", "tension_build", "call_and_response",
        "ghost_fill", "drop_vacuum", "polyrhythm_lock",
    ],
}


def ensure_tensor_v2_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS pattern_tensors (
            entity_type TEXT NOT NULL,
            entity_key TEXT NOT NULL,
            bars INTEGER NOT NULL DEFAULT 2,
            role TEXT NOT NULL DEFAULT 'rhythm',
            style_primary TEXT NOT NULL DEFAULT 'deep_techno',
            style_tags_json TEXT NOT NULL DEFAULT '[]',
            novelty_score REAL NOT NULL DEFAULT 0.0,
            entropy_score REAL NOT NULL DEFAULT 0.0,
            tension_score REAL NOT NULL DEFAULT 0.0,
            tensor_f32 BLOB NOT NULL,
            features_json TEXT NOT NULL DEFAULT '{}',
            updated_at REAL NOT NULL,
            PRIMARY KEY (entity_type, entity_key)
        );
        CREATE INDEX IF NOT EXISTS idx_pt_role_bars ON pattern_tensors(role, bars);

        CREATE TABLE IF NOT EXISTS control_loops (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            control_type TEXT NOT NULL,
            target_param TEXT NOT NULL DEFAULT 'cutoff',
            style TEXT NOT NULL DEFAULT 'deep_techno',
            bpm REAL NOT NULL DEFAULT 126.0,
            bars INTEGER NOT NULL DEFAULT 4,
            phase_offset REAL NOT NULL DEFAULT 0.0,
            polarity TEXT NOT NULL DEFAULT 'bipolar',
            curve_json TEXT NOT NULL,
            tensor_f32 BLOB,
            created_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS loop_links_v2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            src_loop_id INTEGER NOT NULL,
            dst_loop_id INTEGER NOT NULL,
            relation TEXT NOT NULL DEFAULT 'drum_interlock',
            lag_steps INTEGER NOT NULL DEFAULT 0,
            compat_score REAL NOT NULL DEFAULT 0.0,
            cross_corr REAL NOT NULL DEFAULT 0.0,
            transfer_entropy REAL NOT NULL DEFAULT 0.0,
            masking_penalty REAL NOT NULL DEFAULT 0.0,
            bundle_id TEXT NOT NULL DEFAULT '',
            experiment_id TEXT NOT NULL DEFAULT 'v2_balanced',
            updated_at REAL NOT NULL,
            UNIQUE (src_loop_id, dst_loop_id, relation, lag_steps, experiment_id)
        );
        CREATE INDEX IF NOT EXISTS idx_llv2_pair ON loop_links_v2(src_loop_id, dst_loop_id);

        CREATE TABLE IF NOT EXISTS qd_archive (
            cell_key TEXT NOT NULL,
            bars INTEGER NOT NULL DEFAULT 2,
            role TEXT NOT NULL DEFAULT 'rhythm',
            entity_key TEXT NOT NULL,
            qd_score REAL NOT NULL DEFAULT 0.0,
            novelty_score REAL NOT NULL DEFAULT 0.0,
            style_primary TEXT NOT NULL DEFAULT 'deep_techno',
            updated_at REAL NOT NULL,
            PRIMARY KEY (cell_key, bars, role)
        );

        CREATE TABLE IF NOT EXISTS shadow_experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id TEXT NOT NULL,
            entity_key TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'rhythm',
            bars INTEGER NOT NULL DEFAULT 2,
            hypothesis_score REAL NOT NULL DEFAULT 0.0,
            base_score REAL NOT NULL DEFAULT 0.0,
            delta_score REAL NOT NULL DEFAULT 0.0,
            metrics_json TEXT NOT NULL DEFAULT '{}',
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_se_exp ON shadow_experiments(experiment_id, created_at);
        """
    )
    conn.commit()


def _shannon_entropy(probs: list[float]) -> float:
    total = sum(max(0.0, p) for p in probs)
    if total <= 0.0:
        return 0.0
    h = 0.0
    for p in probs:
        if p > 0.0:
            q = p / total
            h -= q * math.log2(q)
    max_h = math.log2(max(2, len(probs)))
    return max(0.0, min(1.0, h / max_h))


def _lz_complexity_proxy(seq: list[int]) -> float:
    if not seq:
        return 0.0
    s = "".join(chr(65 + (x % 26)) for x in seq)
    n = len(s)
    i, k, l = 0, 1, 1
    c = 1
    while True:
        if i + k > n or l + k > n:
            c += 1
            break
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
        else:
            if k > l:
                l = k
            i += 1
            if i == l:
                c += 1
                l += k
                if l > n:
                    break
                i = 0
                k = 1
            else:
                k = 1
    norm = max(1.0, n / max(1.0, math.log2(max(2, n))))
    return max(0.0, min(1.0, c / norm))


def extract_pattern_tensor(
    payload: dict[str, Any] | str | None,
    *,
    role: str = "rhythm",
    style: str = "deep_techno",
    bars: int = 2,
    steps_per_bar: int = 16,
    bpm: float = 126.0,
) -> dict[str, Any]:
    if isinstance(payload, str):
        try:
            data = json.loads(payload)
        except Exception:
            data = {}
    else:
        data = payload if isinstance(payload, dict) else {}

    events = data.get("events") if isinstance(data.get("events"), list) else []
    bars = max(1, int(bars or data.get("bars") or 2))
    spb = max(1, int(steps_per_bar or data.get("steps_per_bar") or 16))
    total_steps = bars * spb

    step_vel = [0.0] * total_steps
    step_cnt = [0] * total_steps
    pitches: list[int] = []
    velocities: list[float] = []
    durations: list[float] = []
    step_seq: list[int] = []

    for ev in events:
        if not isinstance(ev, dict):
            continue
        st = int(ev.get("step", ev.get("start_step", 0)) or 0) % total_steps
        vel = float(ev.get("velocity", ev.get("vel", 0.8)) or 0.8)
        dur = float(ev.get("duration", ev.get("dur", 0.25)) or 0.25)
        pitch = int(ev.get("note", ev.get("pitch", 36)) or 36)
        step_vel[st] = max(step_vel[st], min(1.5, vel))
        step_cnt[st] += 1
        velocities.append(vel)
        durations.append(dur)
        pitches.append(pitch)
        step_seq.append((st % spb) * 12 + (pitch % 12))

    active_steps = sum(1 for v in step_vel if v > 0.0)
    density = active_steps / max(1, total_steps)
    vel_mean = (sum(velocities) / len(velocities)) if velocities else 0.0
    vel_var = (
        sum((v - vel_mean) ** 2 for v in velocities) / len(velocities)
        if velocities
        else 0.0
    )
    dur_mean = (sum(durations) / len(durations)) if durations else 0.25

    # 1. Metrik & Phrasen-Topologie (6 dims)
    downbeats = sum(1 for i in range(0, total_steps, spb) if step_vel[i] > 0.0) / max(1, bars)
    offbeats = sum(
        1 for i in range(spb // 2, total_steps, spb) if step_vel[i] > 0.0
    ) / max(1, bars)
    bar_energies = [
        sum(step_vel[b * spb : (b + 1) * spb]) / max(1, spb) for b in range(bars)
    ]
    bar_contrast = (max(bar_energies) - min(bar_energies)) if bar_energies else 0.0
    phrase_arc = (
        (bar_energies[-1] - bar_energies[0]) if len(bar_energies) >= 2 else 0.0
    )
    bars_norm = min(1.0, math.log2(max(1, bars)) / 6.0)

    # 2. Groove & Mikro-Timing (5 dims)
    swing_proxy = min(1.0, offbeats / max(0.05, downbeats + 0.05))
    vel_entropy = _shannon_entropy([v for v in step_vel if v > 0.0] or [0.0])
    lz_score = _lz_complexity_proxy(step_seq)
    dur_norm = min(1.0, dur_mean / 2.0)
    vel_std = min(1.0, math.sqrt(max(0.0, vel_var)))

    # 3. Harmonie & Intervallik (5 dims)
    if pitches:
        p_min, p_max = min(pitches), max(pitches)
        pitch_span = min(1.0, (p_max - p_min) / 48.0)
        pc_hist = [0.0] * 12
        for pc in pitches:
            pc_hist[pc % 12] += 1.0
        pitch_entropy = _shannon_entropy(pc_hist)
        intervals = [abs(pitches[i] - pitches[i - 1]) for i in range(1, len(pitches))]
        step_smooth = 1.0 / (1.0 + ((sum(intervals) / len(intervals)) / 12.0 if intervals else 0.0))
        pitch_center = min(1.0, (sum(pitches) / len(pitches)) / 127.0)
    else:
        pitch_span = pitch_entropy = step_smooth = pitch_center = 0.0
    root_lock = 1.0 - pitch_entropy

    # 4. CV-/Modulations-Dynamik & Diffs (5 dims)
    diffs = [abs(step_vel[i] - step_vel[i - 1]) for i in range(1, total_steps)]
    slew_rate = min(1.0, (sum(diffs) / max(1, len(diffs))))
    zero_cross = sum(
        1 for i in range(1, total_steps) if (step_vel[i] > 0.1) != (step_vel[i - 1] > 0.1)
    ) / max(1, total_steps)
    peak_crest = min(1.0, (max(step_vel) if step_vel else 0.0) / max(0.05, vel_mean + 0.05))
    bpm_norm = max(0.0, min(1.0, (bpm - 90.0) / 80.0))
    event_log = min(1.0, math.log1p(len(events)) / 8.0)

    # 5. Proxy-Spektral-Bänder (5 dims)
    role_l = (role or "rhythm").lower()
    sub_w = 0.9 if ("kick" in role_l or "bass" in role_l) else (0.35 if "chord" in role_l else 0.1)
    low_mid_w = 0.75 if ("bass" in role_l or "dub" in role_l or "chord" in role_l) else 0.3
    mid_w = 0.8 if ("melody" in role_l or "chord" in role_l) else 0.45
    high_w = 0.9 if ("hat" in role_l or "perc" in role_l or "rhythm" in role_l) else 0.25
    transient_w = min(1.0, density * peak_crest)

    # 6. Kompositorische Metriken (6 dims -> Summe = 32)
    tension = max(0.0, min(1.0, 0.45 * bar_contrast + 0.35 * slew_rate + 0.20 * pitch_entropy))
    novelty = max(0.0, min(1.0, 0.50 * lz_score + 0.30 * vel_entropy + 0.20 * bars_norm))
    vec = [
        density, downbeats, offbeats, bar_contrast, phrase_arc, bars_norm,
        swing_proxy, vel_entropy, lz_score, dur_norm, vel_std,
        pitch_span, pitch_entropy, step_smooth, pitch_center, root_lock,
        slew_rate, zero_cross, peak_crest, bpm_norm, event_log,
        sub_w, low_mid_w, mid_w, high_w, transient_w,
        tension, novelty, vel_mean,
        float(role_l == "rhythm"), float(role_l == "bassline"), float(role_l in ("melody", "chord_stab")),
    ][:TENSOR_DIM]
    while len(vec) < TENSOR_DIM:
        vec.append(0.0)

    blob = struct.pack(f"<{TENSOR_DIM}f", *vec)

    tags: list[tuple[str, float]] = []
    style_l = (style or "deep_techno").lower()
    tags.append((style_l, 1.0))
    if bars >= 32:
        tags.append(("slow_burn_32", 0.85))
    if tension < 0.32 and density < 0.45:
        tags.append(("hypnosis_flat", 0.8))
    if swing_proxy > 0.55:
        tags.append(("swing_pocket", 0.78))
    if lz_score > 0.65:
        tags.append(("polyrhythmic_3v4", 0.72))
    if sub_w > 0.75:
        tags.append(("sub_canyon", 0.8))
    if high_w > 0.75:
        tags.append(("glassy_clicks", 0.75))

    return {
        "tensor_version": TENSOR_VERSION,
        "tensor_f32": blob,
        "novelty_score": round(novelty, 4),
        "entropy_score": round(vel_entropy, 4),
        "tension_score": round(tension, 4),
        "style_primary": style_l,
        "style_tags": [{"tag": k, "weight": round(w, 2)} for k, w in tags[:6]],
        "features": {
            "density": round(density, 4),
            "lz_complexity": round(lz_score, 4),
            "vel_entropy": round(vel_entropy, 4),
            "bar_contrast": round(bar_contrast, 4),
            "slew_rate": round(slew_rate, 4),
            "events": len(events),
        },
    }


def tensor_cosine_similarity(blob_a: bytes | None, blob_b: bytes | None) -> float:
    if not blob_a or not blob_b or len(blob_a) != len(blob_b):
        return 0.0
    n = len(blob_a) // 4
    a = struct.unpack(f"<{n}f", blob_a)
    b = struct.unpack(f"<{n}f", blob_b)
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def compute_shadow_scores(
    tensor_info: dict[str, Any],
    base_score: float,
) -> list[dict[str, Any]]:
    f = tensor_info.get("features") or {}
    dens = float(f.get("density", 0.0))
    lz = float(f.get("lz_complexity", 0.0))
    ent = float(tensor_info.get("entropy_score", 0.0))
    ten = float(tensor_info.get("tension_score", 0.0))
    nov = float(tensor_info.get("novelty_score", 0.0))

    hyps = {
        "v2_groove_heavy": 0.45 * base_score + 0.30 * ten + 0.25 * (1.0 - abs(dens - 0.45)),
        "v2_entropy_balanced": 0.40 * base_score + 0.35 * lz + 0.25 * ent,
        "v2_dub_space": 0.45 * base_score + 0.30 * (1.0 - dens) + 0.25 * nov,
    }
    out = []
    for exp_id, h_score in hyps.items():
        h_clamped = max(0.0, min(1.5, round(h_score, 4)))
        out.append({
            "experiment_id": exp_id,
            "hypothesis_score": h_clamped,
            "base_score": round(float(base_score), 4),
            "delta_score": round(h_clamped - float(base_score), 4),
        })
    return out


def backfill_tensors_and_qd(db_path: str | Path, limit: int = 1500) -> dict[str, Any]:
    p = Path(db_path)
    if not p.exists():
        return {"ok": False, "error": "db missing"}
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
            (max(1, min(2000, int(limit))),),
        ).fetchall()

        now = time.time()
        indexed = 0
        qd_updated = 0
        for r in rows:
            key = f"loop:{r['id']}"
            info = extract_pattern_tensor(
                r["payload_json"],
                role=r["loop_type"] or "rhythm",
                style=r["style"] or "deep_techno",
                bars=int(r["bars"] or 2),
                steps_per_bar=int(r["steps_per_bar"] or 16),
                bpm=float(r["bpm"] or 126.0),
            )
            conn.execute(
                """
                INSERT INTO pattern_tensors (
                    entity_type, entity_key, bars, role, style_primary, style_tags_json,
                    novelty_score, entropy_score, tension_score, tensor_f32, features_json, updated_at
                ) VALUES ('loop', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_type, entity_key) DO UPDATE SET
                    style_primary=excluded.style_primary,
                    style_tags_json=excluded.style_tags_json,
                    novelty_score=excluded.novelty_score,
                    entropy_score=excluded.entropy_score,
                    tension_score=excluded.tension_score,
                    tensor_f32=excluded.tensor_f32,
                    features_json=excluded.features_json,
                    updated_at=excluded.updated_at
                """,
                (
                    key, int(r["bars"] or 2), r["loop_type"] or "rhythm",
                    info["style_primary"], json.dumps(info["style_tags"]),
                    info["novelty_score"], info["entropy_score"], info["tension_score"],
                    info["tensor_f32"], json.dumps(info["features"]), now,
                ),
            )
            indexed += 1

            # MAP-Elites / QD-Zelle (Tension-Bucket x Novelty-Bucket)
            t_bin = min(3, int(info["tension_score"] * 4))
            n_bin = min(3, int(info["novelty_score"] * 4))
            cell = f"T{t_bin}_N{n_bin}"
            qd_score = round(0.5 * float(r["energy_score"] or 0.5) + 0.5 * info["novelty_score"], 4)
            bars_v = int(r["bars"] or 2)
            role_v = r["loop_type"] or "rhythm"
            cur_qd = conn.execute(
                "SELECT qd_score FROM qd_archive WHERE cell_key=? AND bars=? AND role=?",
                (cell, bars_v, role_v),
            ).fetchone()
            if not cur_qd or qd_score > float(cur_qd["qd_score"]):
                conn.execute(
                    """
                    INSERT INTO qd_archive (cell_key, bars, role, entity_key, qd_score, novelty_score, style_primary, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cell_key, bars, role) DO UPDATE SET
                        entity_key=excluded.entity_key,
                        qd_score=excluded.qd_score,
                        novelty_score=excluded.novelty_score,
                        style_primary=excluded.style_primary,
                        updated_at=excluded.updated_at
                    """,
                    (cell, bars_v, role_v, key, qd_score, info["novelty_score"], info["style_primary"], now),
                )
                qd_updated += 1

            for sh in compute_shadow_scores(info, float(r["energy_score"] or 0.5)):
                conn.execute(
                    """
                    INSERT INTO shadow_experiments (
                        experiment_id, entity_key, role, bars, hypothesis_score, base_score, delta_score, metrics_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sh["experiment_id"], key, r["loop_type"] or "rhythm", int(r["bars"] or 2),
                        sh["hypothesis_score"], sh["base_score"], sh["delta_score"],
                        json.dumps(info["features"]), now,
                    ),
                )

        conn.commit()
        return {"ok": True, "indexed_loops": indexed, "qd_cells_updated": qd_updated}
    finally:
        conn.close()
