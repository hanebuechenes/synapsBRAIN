from collections import deque
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class BrainStorage:
    """Persistenter Speicher für Telemetrie, Brain-Zustände, WAV-Evaluationen und dynamische Verdichtung."""

    def __init__(self, db_path: str, max_db_mb: int = 65536) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_db_bytes = max_db_mb * 1024 * 1024
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA busy_timeout=30000;")
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        self._tel_queue: deque[tuple[float, float, float, int, float, float, str, float, str]] = deque(maxlen=16384)
        self._tel_cv = threading.Condition()
        self._tel_stop = False
        self._tel_thread = threading.Thread(
            target=self._telemetry_flush_loop,
            daemon=True,
            name="synaps-brain-tel-flush",
        )
        self._tel_thread.start()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    rms REAL NOT NULL DEFAULT 0.0,
                    peak REAL NOT NULL DEFAULT 0.0,
                    clipping INTEGER NOT NULL DEFAULT 0,
                    spectral_centroid REAL NOT NULL DEFAULT 0.0,
                    spectral_flux REAL NOT NULL DEFAULT 0.0,
                    goal_profile TEXT NOT NULL DEFAULT 'balanced',
                    relevance REAL NOT NULL DEFAULT 0.5,
                    payload_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_rollups (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    window_start REAL NOT NULL,
                    window_end REAL NOT NULL,
                    sample_count INTEGER NOT NULL,
                    avg_rms REAL NOT NULL,
                    max_peak REAL NOT NULL,
                    avg_centroid REAL NOT NULL,
                    avg_flux REAL NOT NULL,
                    goal_profile TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS brain_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    goal_profile TEXT NOT NULL,
                    novelty REAL NOT NULL,
                    stability REAL NOT NULL,
                    reward REAL NOT NULL,
                    control_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_telemetry_ts_rel ON telemetry_log(ts, relevance);"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS engine_experience (
                    engine TEXT PRIMARY KEY,
                    samples REAL NOT NULL DEFAULT 0.0,
                    avg_fitness REAL NOT NULL DEFAULT 0.5,
                    avg_reward REAL NOT NULL DEFAULT 0.0,
                    bias REAL NOT NULL DEFAULT 0.0,
                    updated_ts REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS wav_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    seed INTEGER NOT NULL DEFAULT 0,
                    dsp_module TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL DEFAULT '',
                    goal_profile TEXT NOT NULL DEFAULT 'balanced',
                    bpm REAL NOT NULL DEFAULT 128.0,
                    key_name TEXT NOT NULL DEFAULT 'F',
                    scale_name TEXT NOT NULL DEFAULT 'minor',
                    pattern_sig TEXT NOT NULL DEFAULT '',
                    rms REAL NOT NULL DEFAULT 0.0,
                    peak REAL NOT NULL DEFAULT 0.0,
                    clipping INTEGER NOT NULL DEFAULT 0,
                    sub_energy REAL NOT NULL DEFAULT 0.0,
                    kick_overlap REAL NOT NULL DEFAULT 0.0,
                    spectral_centroid REAL NOT NULL DEFAULT 0.0,
                    onset_density REAL NOT NULL DEFAULT 0.0,
                    reward_score REAL NOT NULL DEFAULT 0.0,
                    kept_wav_path TEXT NOT NULL DEFAULT '',
                    metrics_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_wav_eval_sig ON wav_evaluations(pattern_sig, dsp_module, goal_profile);"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pattern_scores (
                    pattern_sig TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT '',
                    dsp_module TEXT NOT NULL DEFAULT '',
                    goal_profile TEXT NOT NULL DEFAULT 'balanced',
                    samples INTEGER NOT NULL DEFAULT 0,
                    avg_reward REAL NOT NULL DEFAULT 0.5,
                    best_reward REAL NOT NULL DEFAULT 0.5,
                    weight_bias REAL NOT NULL DEFAULT 0.0,
                    updated_ts REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (pattern_sig, role, dsp_module, goal_profile)
                )
                """
            )

    def record_telemetry(
        self,
        ts: float,
        audio_out: dict[str, Any],
        goal_profile: str,
        relevance: float,
        full_payload: dict[str, Any],
    ) -> None:
        rms = float(audio_out.get("rms", 0.0) or 0.0)
        peak = float(audio_out.get("peak", 0.0) or 0.0)
        clipping = 1 if audio_out.get("clipping") else 0
        centroid = float(audio_out.get("spectral_centroid", 0.0) or 0.0)
        flux = float(audio_out.get("spectral_flux", 0.0) or 0.0)
        payload_str = json.dumps(full_payload, separators=(",", ":"))

        row = (ts, rms, peak, clipping, centroid, flux, goal_profile, relevance, payload_str)
        with self._tel_cv:
            self._tel_queue.append(row)
            if len(self._tel_queue) >= 32:
                self._tel_cv.notify()

    def flush_telemetry(self, max_batch: int = 256) -> int:
        written = 0
        while True:
            batch: list[tuple[float, float, float, int, float, float, str, float, str]] = []
            with self._tel_cv:
                while self._tel_queue and len(batch) < max_batch:
                    batch.append(self._tel_queue.popleft())
            if not batch:
                break
            with self._lock, self._conn:
                self._conn.executemany(
                    """
                    INSERT INTO telemetry_log (
                        ts, rms, peak, clipping, spectral_centroid, spectral_flux,
                        goal_profile, relevance, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
            written += len(batch)
            if len(batch) < max_batch:
                break
        return written

    def _telemetry_flush_loop(self) -> None:
        while True:
            with self._tel_cv:
                if self._tel_stop and not self._tel_queue:
                    break
                if len(self._tel_queue) < 32:
                    self._tel_cv.wait(timeout=0.25)
            try:
                self.flush_telemetry(max_batch=256)
            except Exception:
                time.sleep(0.1)

    def load_engine_experience(self) -> dict[str, dict[str, float]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT engine, samples, avg_fitness, avg_reward, bias FROM engine_experience"
            ).fetchall()
        out: dict[str, dict[str, float]] = {}
        for r in rows:
            eng = str(r["engine"] or "").strip().lower()
            if not eng:
                continue
            out[eng] = {
                "samples": float(r["samples"] or 0.0),
                "avg_fitness": float(r["avg_fitness"] if r["avg_fitness"] is not None else 0.5),
                "avg_reward": float(r["avg_reward"] or 0.0),
                "bias": max(-0.25, min(0.25, float(r["bias"] or 0.0))),
            }
        return out

    def save_engine_experience(self, exp_map: dict[str, dict[str, float]]) -> None:
        if not isinstance(exp_map, dict):
            return
        now = time.time()
        rows = []
        for eng, vals in exp_map.items():
            if not isinstance(vals, dict):
                continue
            name = str(eng or "").strip().lower()
            if not name:
                continue
            rows.append((
                name,
                float(vals.get("samples", 0.0) or 0.0),
                float(vals.get("avg_fitness", 0.5) if vals.get("avg_fitness") is not None else 0.5),
                float(vals.get("avg_reward", 0.0) or 0.0),
                max(-0.25, min(0.25, float(vals.get("bias", 0.0) or 0.0))),
                now,
            ))
        if not rows:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO engine_experience (engine, samples, avg_fitness, avg_reward, bias, updated_ts)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(engine) DO UPDATE SET
                    samples = excluded.samples,
                    avg_fitness = excluded.avg_fitness,
                    avg_reward = excluded.avg_reward,
                    bias = excluded.bias,
                    updated_ts = excluded.updated_ts
                """,
                rows,
            )

    def record_wav_evaluation(
        self,
        ts: float,
        seed: int,
        dsp_module: str,
        role: str,
        goal_profile: str,
        bpm: float,
        key_name: str,
        scale_name: str,
        pattern_sig: str,
        metrics: dict[str, Any],
        reward_score: float,
        kept_wav_path: str = "",
    ) -> int:
        """Speichert einen WAV-Render-Testlauf und aktualisiert den gleitenden Pattern-Score."""
        rms = float(metrics.get("rms", 0.0) or 0.0)
        peak = float(metrics.get("peak", 0.0) or 0.0)
        clipping = 1 if metrics.get("clipping") else 0
        sub_energy = float(metrics.get("sub_energy", 0.0) or 0.0)
        kick_overlap = float(metrics.get("kick_overlap", 0.0) or 0.0)
        centroid = float(metrics.get("spectral_centroid", 0.0) or 0.0)
        onset_density = float(metrics.get("onset_density", 0.0) or 0.0)
        reward = max(0.0, min(1.0, float(reward_score)))
        metrics_str = json.dumps(metrics, separators=(",", ":"))

        role_clean = str(role or "").strip().lower()
        mod_clean = str(dsp_module or "").strip().lower()
        prof_clean = str(goal_profile or "balanced").strip().lower()
        sig_clean = str(pattern_sig or "").strip()

        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO wav_evaluations (
                    ts, seed, dsp_module, role, goal_profile, bpm, key_name, scale_name,
                    pattern_sig, rms, peak, clipping, sub_energy, kick_overlap,
                    spectral_centroid, onset_density, reward_score, kept_wav_path, metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    float(ts),
                    int(seed),
                    mod_clean,
                    role_clean,
                    prof_clean,
                    float(bpm),
                    str(key_name or "F"),
                    str(scale_name or "minor"),
                    sig_clean,
                    rms,
                    peak,
                    clipping,
                    sub_energy,
                    kick_overlap,
                    centroid,
                    onset_density,
                    reward,
                    str(kept_wav_path or ""),
                    metrics_str,
                ),
            )
            eval_id = int(cur.lastrowid or 0)
            if sig_clean:
                has_cand = self._conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pattern_candidates'"
                ).fetchone()
                if has_cand:
                    self._conn.execute(
                        "UPDATE pattern_candidates SET used_for_wav = 1 WHERE pattern_sig = ?",
                        (sig_clean,),
                    )

            if sig_clean:
                prev = self._conn.execute(
                    """
                    SELECT samples, avg_reward, best_reward
                    FROM pattern_scores
                    WHERE pattern_sig = ? AND role = ? AND dsp_module = ? AND goal_profile = ?
                    """,
                    (sig_clean, role_clean, mod_clean, prof_clean),
                ).fetchone()
                if prev is None:
                    new_samples = 1
                    new_avg = reward
                    new_best = reward
                else:
                    old_samples = int(prev["samples"] or 0)
                    old_avg = float(prev["avg_reward"] if prev["avg_reward"] is not None else 0.5)
                    old_best = float(prev["best_reward"] if prev["best_reward"] is not None else 0.5)
                    new_samples = old_samples + 1
                    alpha = min(0.35, 1.0 / max(1, new_samples))
                    new_avg = round((1.0 - alpha) * old_avg + alpha * reward, 5)
                    new_best = round(max(old_best, reward), 5)

                # Gewichtungs-Bias zentriert um 0.5 (-0.25 .. +0.25)
                bias = max(-0.25, min(0.25, round((new_avg - 0.5) * 0.5, 4)))
                self._conn.execute(
                    """
                    INSERT INTO pattern_scores (
                        pattern_sig, role, dsp_module, goal_profile,
                        samples, avg_reward, best_reward, weight_bias, updated_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(pattern_sig, role, dsp_module, goal_profile) DO UPDATE SET
                        samples = excluded.samples,
                        avg_reward = excluded.avg_reward,
                        best_reward = excluded.best_reward,
                        weight_bias = excluded.weight_bias,
                        updated_ts = excluded.updated_ts
                    """,
                    (
                        sig_clean,
                        role_clean,
                        mod_clean,
                        prof_clean,
                        new_samples,
                        new_avg,
                        new_best,
                        bias,
                        float(ts),
                    ),
                )
        return eval_id

    def load_pattern_scores(
        self,
        role: str | None = None,
        dsp_module: str | None = None,
        goal_profile: str | None = None,
    ) -> dict[str, dict[str, float]]:
        """Lädt gespeicherte Pattern-Gewichte (`pattern_sig -> Kennwerte`)."""
        clauses: list[str] = []
        params: list[Any] = []
        if role:
            clauses.append("role = ?")
            params.append(str(role).strip().lower())
        if dsp_module:
            clauses.append("dsp_module = ?")
            params.append(str(dsp_module).strip().lower())
        if goal_profile:
            clauses.append("goal_profile = ?")
            params.append(str(goal_profile).strip().lower())

        sql = (
            "SELECT pattern_sig, samples, avg_reward, best_reward, weight_bias "
            "FROM pattern_scores"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        out: dict[str, dict[str, float]] = {}
        for r in rows:
            sig = str(r["pattern_sig"] or "").strip()
            if not sig:
                continue
            out[sig] = {
                "samples": float(r["samples"] or 0.0),
                "avg_reward": float(r["avg_reward"] if r["avg_reward"] is not None else 0.5),
                "best_reward": float(r["best_reward"] if r["best_reward"] is not None else 0.5),
                "weight_bias": max(-0.25, min(0.25, float(r["weight_bias"] or 0.0))),
            }
        return out

    def close(self) -> None:
        with self._tel_cv:
            self._tel_stop = True
            self._tel_cv.notify_all()
        if self._tel_thread.is_alive():
            self._tel_thread.join(timeout=2.0)
        try:
            self.flush_telemetry(max_batch=1024)
        except Exception:
            pass
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def record_decision(
        self,
        ts: float,
        goal_profile: str,
        novelty: float,
        stability: float,
        reward: float,
        control_msg: dict[str, Any],
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO brain_decisions (
                    ts, goal_profile, novelty, stability, reward, control_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, goal_profile, novelty, stability, reward, json.dumps(control_msg, separators=(",", ":"))),
            )

    def enforce_storage_budget(self, keep_min_relevance: float = 0.65) -> dict[str, Any]:
        """Verdichtet alte Rohdaten in Rollups und löscht unauffällige Einträge bei Speicherknappheit."""
        keep_decisions = 25000
        with self._lock, self._conn:
            self._conn.execute(
                """
                DELETE FROM brain_decisions
                WHERE id NOT IN (
                    SELECT id FROM brain_decisions ORDER BY id DESC LIMIT ?
                )
                """,
                (keep_decisions,),
            )

        current_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        ratio = current_bytes / max(1, self.max_db_bytes)
        if ratio < 0.75:
            return {"action": "none", "usage_ratio": round(ratio, 3), "db_bytes": current_bytes}

        cutoff_ts = time.time() - 900.0  # Älter als 15 Minuten
        with self._lock, self._conn:
            rows = self._conn.execute(
                """
                SELECT id, ts, rms, peak, spectral_centroid, spectral_flux, goal_profile, relevance
                FROM telemetry_log
                WHERE ts < ? AND relevance < ?
                ORDER BY ts ASC
                """,
                (cutoff_ts, keep_min_relevance),
            ).fetchall()

            rollup_count = 0
            if len(rows) >= 10:
                bucket_size = 60.0
                buckets: dict[tuple[int, str], list[sqlite3.Row]] = {}
                for r in rows:
                    key = (int(r["ts"] // bucket_size), str(r["goal_profile"]))
                    buckets.setdefault(key, []).append(r)

                for (bucket_idx, profile), items in buckets.items():
                    w_start = bucket_idx * bucket_size
                    w_end = w_start + bucket_size
                    cnt = len(items)
                    avg_rms = sum(float(x["rms"]) for x in items) / cnt
                    max_peak = max(float(x["peak"]) for x in items)
                    avg_cent = sum(float(x["spectral_centroid"]) for x in items) / cnt
                    avg_flux = sum(float(x["spectral_flux"]) for x in items) / cnt
                    self._conn.execute(
                        """
                        INSERT INTO telemetry_rollups (
                            window_start, window_end, sample_count,
                            avg_rms, max_peak, avg_centroid, avg_flux, goal_profile
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (w_start, w_end, cnt, avg_rms, max_peak, avg_cent, avg_flux, profile),
                    )
                    ids = [(int(x["id"]),) for x in items]
                    self._conn.executemany("DELETE FROM telemetry_log WHERE id = ?", ids)
                    rollup_count += cnt

            if ratio >= 0.90:
                self._conn.execute(
                    """
                    DELETE FROM telemetry_log
                    WHERE id IN (
                        SELECT id FROM telemetry_log
                        WHERE relevance < 0.85
                        ORDER BY relevance ASC, ts ASC
                        LIMIT 2000
                    )
                    """
                )

        new_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "action": "compact",
            "rolled_up_rows": rollup_count,
            "usage_ratio": round(new_bytes / max(1, self.max_db_bytes), 3),
            "db_bytes": new_bytes,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            t_cnt = self._conn.execute("SELECT COUNT(*) FROM telemetry_log").fetchone()[0]
            r_cnt = self._conn.execute("SELECT COUNT(*) FROM telemetry_rollups").fetchone()[0]
            d_cnt = self._conn.execute("SELECT COUNT(*) FROM brain_decisions").fetchone()[0]
            w_cnt = self._conn.execute("SELECT COUNT(*) FROM wav_evaluations").fetchone()[0]
            p_cnt = self._conn.execute("SELECT COUNT(*) FROM pattern_scores").fetchone()[0]
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "db_bytes": db_bytes,
            "max_db_bytes": self.max_db_bytes,
            "telemetry_rows": t_cnt,
            "rollup_rows": r_cnt,
            "decision_rows": d_cnt,
            "wav_evaluation_rows": w_cnt,
            "pattern_score_rows": p_cnt,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
