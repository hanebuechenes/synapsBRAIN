from __future__ import annotations

import json
import math
import random
import sqlite3
import threading
import sys
import time
from pathlib import Path
from typing import Any

DSP_SCRIPTS_DIR = Path("/opt/synapsDSP/scripts")
if str(DSP_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(DSP_SCRIPTS_DIR))

from module_discovery import discover_modules  # type: ignore[import-not-found]


class ModuleRegistry:
    """Verwaltet entdeckte .so-Module, Exploration-Scores und Quarantäne-Zustände."""

    def __init__(
        self,
        db_path: str | Path,
        quarantine_threshold: int = 3,
        quarantine_cooldown_sec: float = 900.0,
        exploration_weight: float = 1.35,
        new_module_bonus: float = 2.5,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.quarantine_threshold = max(1, int(quarantine_threshold))
        self.quarantine_cooldown_sec = max(10.0, float(quarantine_cooldown_sec))
        self.exploration_weight = max(0.0, float(exploration_weight))
        self.new_module_bonus = max(0.0, float(new_module_bonus))
        self._db_lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA busy_timeout=15000;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS dsp_module_registry (
                module_name TEXT PRIMARY KEY,
                so_path TEXT NOT NULL,
                so_rel TEXT NOT NULL,
                sha256_16 TEXT NOT NULL,
                mtime REAL NOT NULL,
                roles_json TEXT NOT NULL,
                presets_json TEXT NOT NULL,
                runs INTEGER NOT NULL DEFAULT 0,
                successes INTEGER NOT NULL DEFAULT 0,
                failures INTEGER NOT NULL DEFAULT 0,
                consecutive_failures INTEGER NOT NULL DEFAULT 0,
                avg_reward REAL NOT NULL DEFAULT 0.0,
                best_reward REAL NOT NULL DEFAULT -1.0,
                quarantined INTEGER NOT NULL DEFAULT 0,
                quarantined_until REAL NOT NULL DEFAULT 0.0,
                last_error TEXT NOT NULL DEFAULT '',
                discovered_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_dsp_mod_quarantine ON dsp_module_registry(quarantined, quarantined_until);"
        )
        self._conn.commit()

    def sync_discovered(self, probe_params: bool = False) -> dict[str, Any]:
        now = time.time()
        discovered = discover_modules(probe_params=probe_params)
        seen_names: set[str] = set()
        added = 0
        rebuilt = 0

        cur = self._conn.cursor()
        for item in discovered:
            m_name = str(item["module"])
            seen_names.add(m_name)
            sha = str(item["sha256_16"])
            mtime = float(item["mtime"])
            so_path = str(item["so_path"])
            so_rel = str(item["so_rel"])
            roles_json = json.dumps(item.get("roles", []))
            presets_json = json.dumps(item.get("presets", []))

            row = cur.execute(
                "SELECT sha256_16, roles_json, quarantined, quarantined_until, consecutive_failures FROM dsp_module_registry WHERE module_name = ?",
                (m_name,),
            ).fetchone()

            if row is None:
                cur.execute(
                    """
                    INSERT INTO dsp_module_registry (
                        module_name, so_path, so_rel, sha256_16, mtime,
                        roles_json, presets_json, discovered_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (m_name, so_path, so_rel, sha, mtime, roles_json, presets_json, now, now),
                )
                added += 1
            else:
                rebuilt_now = str(row["sha256_16"]) != sha
                if rebuilt_now:
                    rebuilt += 1
                q_flag = 0 if rebuilt_now else int(row["quarantined"])
                q_until = 0.0 if rebuilt_now else float(row["quarantined_until"])
                consec_fail = 0 if rebuilt_now else int(row["consecutive_failures"])
                existing_roles_raw = str(row["roles_json"] or "").strip()
                try:
                    existing_roles = json.loads(existing_roles_raw) if existing_roles_raw else []
                except Exception:
                    existing_roles = []
                eff_roles_json = json.dumps(existing_roles) if existing_roles else roles_json
                cur.execute(
                    """
                    UPDATE dsp_module_registry
                    SET so_path = ?, so_rel = ?, sha256_16 = ?, mtime = ?,
                        roles_json = ?, presets_json = ?,
                        quarantined = ?, quarantined_until = ?, consecutive_failures = ?,
                        updated_at = ?
                    WHERE module_name = ?
                    """,
                    (so_path, so_rel, sha, mtime, eff_roles_json, presets_json, q_flag, q_until, consec_fail, now, m_name),
                )

        cur.execute(
            """
            UPDATE dsp_module_registry
            SET quarantined = 0, quarantined_until = 0.0, consecutive_failures = 0, updated_at = ?
            WHERE quarantined = 1 AND quarantined_until > 0 AND quarantined_until <= ?
            """,
            (now, now),
        )
        self._conn.commit()

        active_rows = cur.execute(
            "SELECT * FROM dsp_module_registry WHERE quarantined = 0"
        ).fetchall()
        quarantined_rows = cur.execute(
            "SELECT module_name, consecutive_failures, quarantined_until, last_error FROM dsp_module_registry WHERE quarantined = 1"
        ).fetchall()

        return {
            "total_discovered": len(seen_names),
            "added": added,
            "rebuilt": rebuilt,
            "active_count": len(active_rows),
            "quarantined_count": len(quarantined_rows),
            "quarantined": [dict(r) for r in quarantined_rows],
        }

    def list_modules(self, include_quarantined: bool = True) -> list[dict[str, Any]]:
        sql = "SELECT * FROM dsp_module_registry"
        if not include_quarantined:
            sql += " WHERE quarantined = 0"
        sql += " ORDER BY module_name ASC"
        rows = self._conn.execute(sql).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["roles"] = json.loads(d.pop("roles_json", "[]") or "[]")
            d["presets"] = json.loads(d.pop("presets_json", "[]") or "[]")
            out.append(d)
        return out

    def select_module_for_role(self, role: str, preferred_module: str | None = None) -> dict[str, Any] | None:
        role_key = role.strip().lower()
        mods = self.list_modules(include_quarantined=False)
        if not mods:
            return None

        role_mods = [m for m in mods if role_key in [str(x).lower() for x in m.get("roles", [])]]
        pool = role_mods if role_mods else mods

        if preferred_module:
            pref = next((m for m in pool if m["module_name"].lower() == preferred_module.strip().lower()), None)
            if pref is not None:
                return pref

        import random
        if preferred_module is None and len(pool) > 1:
            if random.random() < 0.15:
                picked = dict(random.choice(pool))
                picked["selection_score"] = 0.0
                return picked

        role_stats: dict[str, tuple[int, float]] = {}
        try:
            names = [str(m["module_name"]) for m in pool]
            ph = ",".join("?" for _ in names)
            rows = self._conn.execute(
                f"""
                SELECT dsp_module, COUNT(*) AS n, AVG(reward_score) AS avg_r
                FROM wav_evaluations
                WHERE role = ? AND dsp_module IN ({ph})
                GROUP BY dsp_module
                """,
                [role_key, *names],
            ).fetchall()
            for r in rows:
                role_stats[str(r[0])] = (int(r[1] or 0), float(r[2] or 0.0))
        except Exception:
            role_stats = {}

        prior_n = 8.0
        prior_r = 0.72
        c_ucb = 0.55
        n_floor = 12.0

        total_n = max(1, sum(role_stats.get(str(m["module_name"]), (max(0, int(m["runs"])), 0.0))[0] for m in pool))

        best_mod: dict[str, Any] | None = None
        best_score = -1e18
        for m in pool:
            mname = str(m["module_name"])
            if mname in role_stats:
                n_role, raw_r = role_stats[mname]
            else:
                n_role = max(0, int(m["runs"]))
                raw_r = float(m["avg_reward"]) if n_role > 0 else prior_r

            shrunk_r = (n_role * raw_r + prior_n * prior_r) / (n_role + prior_n) if n_role > 0 else prior_r
            ucb_bonus = c_ucb * math.sqrt(math.log(total_n + 1.0) / (float(n_role) + n_floor))
            fresh_bonus = self.new_module_bonus if n_role == 0 else (0.2 / (float(n_role) + n_floor))
            score = shrunk_r + ucb_bonus + fresh_bonus
            if score > best_score:
                best_score = score
                best_mod = m

        if pool:
            # Softmax-Sampling ueber Kandidaten-Scores, damit Top-1 nicht dauerhaft 90%+ zieht
            scored = []
            for m in pool:
                mname = str(m["module_name"])
                if mname in role_stats:
                    n_role, raw_r = role_stats[mname]
                else:
                    n_role = max(0, int(m["runs"]))
                    raw_r = float(m["avg_reward"]) if n_role > 0 else prior_r
                shrunk_r = (n_role * raw_r + prior_n * prior_r) / (n_role + prior_n) if n_role > 0 else prior_r
                ucb_bonus = c_ucb * math.sqrt(math.log(total_n + 1.0) / (float(n_role) + n_floor))
                fresh_bonus = self.new_module_bonus if n_role == 0 else (0.2 / (float(n_role) + n_floor))
                scored.append((m, shrunk_r + ucb_bonus + fresh_bonus))
            temp = 0.08
            max_s = max(s for _, s in scored)
            weights = [math.exp((s - max_s) / temp) for _, s in scored]
            total_w = sum(weights) or 1.0
            r_pick = random.random() * total_w
            acc = 0.0
            chosen, chosen_s = scored[-1]
            for (m, s), w in zip(scored, weights):
                acc += w
                if r_pick <= acc:
                    chosen, chosen_s = m, s
                    break
            out_mod = dict(chosen)
            out_mod["selection_score"] = round(chosen_s, 5)
            return out_mod
        return best_mod  # --- synaps_softmax_balance_v1 ---

    def record_outcome(
        self,
        module_name: str,
        success: bool,
        reward: float | None = None,
        error_msg: str = "",
    ) -> dict[str, Any]:
        now = time.time()
        row = self._conn.execute(
            "SELECT * FROM dsp_module_registry WHERE module_name = ?",
            (module_name,),
        ).fetchone()
        if row is None:
            self.sync_discovered(probe_params=False)
            row = self._conn.execute(
                "SELECT * FROM dsp_module_registry WHERE module_name = ?",
                (module_name,),
            ).fetchone()
        if row is None:
            return {"module_name": module_name, "quarantined": False}

        runs = int(row["runs"]) + 1
        successes = int(row["successes"])
        failures = int(row["failures"])
        consec_fail = int(row["consecutive_failures"])
        avg_reward = float(row["avg_reward"])
        best_reward = float(row["best_reward"])
        quarantined = int(row["quarantined"])
        q_until = float(row["quarantined_until"])
        last_error = str(row["last_error"] or "")

        if success and reward is not None and math.isfinite(float(reward)):
            r_val = float(reward)
            successes += 1
            consec_fail = 0
            quarantined = 0
            q_until = 0.0
            avg_reward = r_val if successes == 1 else ((avg_reward * (successes - 1) + r_val) / successes)
            if r_val > best_reward:
                best_reward = r_val
        else:
            failures += 1
            consec_fail += 1
            last_error = (error_msg or "render/eval failed")[:400]
            if consec_fail >= self.quarantine_threshold:
                quarantined = 1
                q_until = now + self.quarantine_cooldown_sec

        self._conn.execute(
            """
            UPDATE dsp_module_registry
            SET runs = ?, successes = ?, failures = ?, consecutive_failures = ?,
                avg_reward = ?, best_reward = ?, quarantined = ?, quarantined_until = ?,
                last_error = ?, updated_at = ?
            WHERE module_name = ?
            """,
            (
                runs,
                successes,
                failures,
                consec_fail,
                avg_reward,
                best_reward,
                quarantined,
                q_until,
                last_error,
                now,
                module_name,
            ),
        )
        self._conn.commit()
        return {
            "module_name": module_name,
            "runs": runs,
            "successes": successes,
            "failures": failures,
            "consecutive_failures": consec_fail,
            "quarantined": bool(quarantined),
            "quarantined_until": q_until,
            "last_error": last_error,
        }

    def close(self) -> None:
        self._conn.close()
