from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import importlib.util as _ilu
_tta_path = Path(__file__).resolve().parent / 'track_telemetry_admin.py'
_tta_spec = _ilu.spec_from_file_location('track_telemetry_admin', _tta_path)
tta = _ilu.module_from_spec(_tta_spec)
_tta_spec.loader.exec_module(tta)
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from typing import Any
from urllib.parse import parse_qs, urlparse

from feature_tensor_tagger import generate_style_and_feeling_tags
from module_registry import ModuleRegistry
from loop_analyzer import ALL_STYLES, analyze_symbolic_loop, save_loop

DEFAULT_DB_PATH = Path("/opt/synapsBrain/data/synaps_brain.db")
DEFAULT_CONFIG_PATH = Path("/opt/synapsBrain/data/admin_config.json")

def _normalize_style_name(raw: Any) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    return s[:48]


def _get_active_styles(cfg: dict[str, Any] | None = None) -> list[str]:
    base = list(ALL_STYLES)
    if isinstance(cfg, dict) and isinstance(cfg.get("active_styles"), list):
        custom = [_normalize_style_name(x) for x in cfg["active_styles"]]
        custom = [x for x in custom if x]
        if custom:
            return list(dict.fromkeys(custom))
    return base

DEFAULT_KEEP_DIR = Path("/opt/synapsBrain/data/top_wavs")

DEFAULT_CONFIG: dict[str, Any] = {
    "keep_top": 3,
    "min_keep_reward": 0.0,
    "keep_per_role": 0,
    "quarantine_threshold": 3,
    "quarantine_cooldown_sec": 900.0,
    "exploration_weight": 1.35,
    "new_module_bonus": 2.5,
    "batch_iterations": 24,
    "loop_sleep_sec": 1.0,
    "pattern_batch_size": 600,
    "promote_enabled": True,
    "promote_pool_limit": 100,
    "promote_top_k": 10,
    "promote_min_score": 0.0,
    "pattern_interval_sec": 2.0,
    "keep_decisions": 2500,
    "default_profile": "hypnotic_techno",
    "seed_mode": "random",
    "selection_mode": "diverse",
    "loop_selector_enabled": 1,
    "trim_trailing_silence_enabled": False,
    "loop_selector_type": "auto",
    "loop_selector_style": "deep_techno",
    "loop_selector_min_energy": 0.25,
    "loop_selector_bpm_tol": 0.0,
    "loop_selector_mode": "diverse",
}


class BrainAdminBackend:
    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        config_path: Path = DEFAULT_CONFIG_PATH,
        keep_dir: Path = DEFAULT_KEEP_DIR,
    ) -> None:
        self.db_path = Path(db_path)
        self.config_path = Path(config_path)
        self.keep_dir = Path(keep_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config = self._load_config()
        self.registry = ModuleRegistry(
            db_path=self.db_path,
            quarantine_threshold=int(self.config.get("quarantine_threshold", 3)),
            quarantine_cooldown_sec=float(self.config.get("quarantine_cooldown_sec", 900.0)),
            exploration_weight=float(self.config.get("exploration_weight", 1.35)),
            new_module_bonus=float(self.config.get("new_module_bonus", 2.5)),
        )

    def _load_config(self) -> dict[str, Any]:
        cfg = dict(DEFAULT_CONFIG)
        if self.config_path.exists():
            try:
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cfg.update(loaded)
            except Exception:
                pass
        return cfg

    def save_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        merged = dict(self.config)
        for k in ("loop_duration_scale", "selector_pool_size", "selector_query_limit"):
            if k in updates and updates[k] is not None:
                merged[k] = updates[k]
        for k in DEFAULT_CONFIG:
            if k in updates and updates[k] is not None:
                merged[k] = updates[k]

        merged["keep_top"] = max(0, int(merged["keep_top"]))
        merged["quarantine_threshold"] = max(1, int(merged["quarantine_threshold"]))
        merged["quarantine_cooldown_sec"] = max(10.0, float(merged["quarantine_cooldown_sec"]))
        merged["exploration_weight"] = max(0.0, float(merged["exploration_weight"]))
        merged["new_module_bonus"] = max(0.0, float(merged["new_module_bonus"]))
        merged["batch_iterations"] = max(1, int(merged["batch_iterations"]))
        merged["loop_sleep_sec"] = max(0.2, float(merged.get("loop_sleep_sec", 1.0)))
        merged["min_keep_reward"] = float(merged.get("min_keep_reward", 0.0))
        merged["pattern_batch_size"] = max(50, min(10000, int(merged.get("pattern_batch_size", 600))))
        merged["pattern_interval_sec"] = max(0.1, min(60.0, float(merged.get("pattern_interval_sec", 2.0))))
        merged["default_profile"] = str(merged["default_profile"] or "hypnotic_techno").strip()
        if str(merged.get("seed_mode", "")) not in {"random", "salt_step", "seq"}:
            merged["seed_mode"] = "random"
        if str(merged.get("selection_mode", "")) not in {"diverse", "random", "top_reward"}:
            merged["selection_mode"] = "diverse"
        merged["loop_selector_enabled"] = 1 if str(merged.get("loop_selector_enabled", 0)).strip().lower() in {"1", "true", "yes", "on"} or merged.get("loop_selector_enabled") is True else 0
        merged["trim_trailing_silence_enabled"] = str(merged.get("trim_trailing_silence_enabled", False)).strip().lower() in {"1", "true", "yes", "on"} or merged.get("trim_trailing_silence_enabled") is True
        merged["loop_selector_type"] = str(merged.get("loop_selector_type", "auto") or "auto").strip().lower()
        merged["loop_selector_style"] = str(merged.get("loop_selector_style", "all") or "all").strip().lower()
        raw_bars = merged.get("generator_bars", [2, 4, 8, 16])
        if isinstance(raw_bars, list):
            bars_clean = sorted({int(b) for b in raw_bars if int(b) in {2, 4, 8, 16, 32, 64}})
            merged["generator_bars"] = bars_clean or [2, 4, 8, 16]
        else:
            merged["generator_bars"] = [2, 4, 8, 16]
        raw_scale = merged.get("loop_duration_scale")
        default_scale = {"bassline": 1.0, "chord_stab": 1.0, "melody": 1.0, "rhythm": 1.0}
        if isinstance(raw_scale, dict):
            merged["loop_duration_scale"] = {
                k: max(0.25, min(4.0, float(raw_scale.get(k, v) or v)))
                for k, v in default_scale.items()
            }
        else:
            merged["loop_duration_scale"] = dict(default_scale)
        merged["selector_pool_size"] = max(1, min(64, int(merged.get("selector_pool_size", 8) or 8)))
        merged["selector_query_limit"] = max(16, min(500, int(merged.get("selector_query_limit", 64) or 64)))
        merged["loop_selector_min_energy"] = max(0.0, min(1.0, float(merged.get("loop_selector_min_energy", 0.25) or 0.0)))
        merged["loop_selector_bpm_tol"] = max(0.0, min(120.0, float(merged.get("loop_selector_bpm_tol", 0.0) or 0.0)))
        if str(merged.get("loop_selector_mode", "")) not in {"top_energy", "newest", "random", "diverse"}:
            merged["loop_selector_mode"] = "top_energy"
        if "active_styles" in updates and isinstance(updates["active_styles"], list):
            merged["active_styles"] = [s for s in (_normalize_style_name(x) for x in updates["active_styles"]) if s]

        self.config = merged
        self.config_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

        self.registry.quarantine_threshold = merged["quarantine_threshold"]
        self.registry.quarantine_cooldown_sec = merged["quarantine_cooldown_sec"]
        self.registry.exploration_weight = merged["exploration_weight"]
        self.registry.new_module_bonus = merged["new_module_bonus"]
        return merged

    def _connect_ro(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _table_names(self, conn: sqlite3.Connection) -> set[str]:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        return {str(r["name"]) for r in rows}

    def get_status(self) -> dict[str, Any]:
        modules = self.registry.list_modules(include_quarantined=True)
        quarantined = [m for m in modules if int(m.get("quarantined", 0)) == 1]
        active = [m for m in modules if int(m.get("quarantined", 0)) == 0]

        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        wal_path = Path(str(self.db_path) + "-wal")
        wal_bytes = wal_path.stat().st_size if wal_path.exists() else 0
        eval_wavs_dir = self.db_path.parent / "eval_wavs"
        _kept_map: dict[Path, Path] = {}
        for _d in (self.keep_dir, eval_wavs_dir):
            if _d.exists():
                for _w in _d.glob("*.wav"):
                    try:
                        _rp = _w.resolve()
                        if _rp.is_file():
                            _kept_map[_rp] = _w
                    except Exception:
                        continue
        kept_wavs = sorted(
    [p for p in _kept_map.values() if p.exists()],
    key=lambda x: (x.stat().st_mtime if x.exists() else 0.0),
) if _kept_map else []

        wav_eval_count = 0
        pat_eval_count = 0
        journal_mode = "unknown"
        if self.db_path.exists():
            with self._connect_ro() as conn:
                journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0])
                tables = self._table_names(conn)
                if "wav_evaluations" in tables:
                    wav_eval_count = int(conn.execute("SELECT COUNT(*) FROM wav_evaluations").fetchone()[0])
                if "pattern_scores" in tables:
                    pat_eval_count = int(conn.execute("SELECT COUNT(*) FROM pattern_scores").fetchone()[0])
                elif "pattern_evaluations" in tables:
                    pat_eval_count = int(conn.execute("SELECT COUNT(*) FROM pattern_evaluations").fetchone()[0])

        return {
            "ts": time.time(),
            "db_path": str(self.db_path),
            "db_size_mb": round(db_bytes / (1024 * 1024), 2),
            "wal_size_mb": round(wal_bytes / (1024 * 1024), 2),
            "journal_mode": journal_mode,
            "modules_total": len(modules),
            "modules_active": len(active),
            "modules_quarantined": len(quarantined),
            "wav_evaluations": wav_eval_count,
            "pattern_evaluations": pat_eval_count,
            "kept_wav_count": len(kept_wavs),
            "kept_wav_files": [p.name for p in kept_wavs[:20]],
            "modules": modules,
            "quarantined_modules": quarantined,
        }

    def release_quarantine(self, module_name: str | None = None) -> dict[str, Any]:
        now = time.time()
        cur = self.registry._conn.cursor()
        if module_name:
            cur.execute(
                """
                UPDATE dsp_module_registry
                SET quarantined = 0, quarantined_until = 0.0, consecutive_failures = 0, updated_at = ?
                WHERE LOWER(module_name) = LOWER(?)
                """,
                (now, module_name.strip()),
            )
            self.registry._conn.commit()
            return {"released": module_name.strip()}
        cur.execute(
            """
            UPDATE dsp_module_registry
            SET quarantined = 0, quarantined_until = 0.0, consecutive_failures = 0, updated_at = ?
            WHERE quarantined = 1
            """,
            (now,),
        )
        self.registry._conn.commit()
        return {"released": "all"}

    def set_module_roles(self, module_name: str, roles: list[str]) -> dict[str, Any]:
        mod = str(module_name or "").strip()
        if not mod:
            raise ValueError("module_name fehlt")
        cleaned: list[str] = []
        for item in roles:
            r = str(item or "").strip().lower()
            if r and r not in cleaned:
                cleaned.append(r)
        now = time.time()
        cur = self.registry._conn.cursor()
        row = cur.execute(
            "SELECT module_name FROM dsp_module_registry WHERE LOWER(module_name) = LOWER(?)",
            (mod,),
        ).fetchone()
        if not row:
            raise KeyError(f"Unbekanntes Modul: {mod}")
        canonical_name = str(row["module_name"])
        cur.execute(
            """
            UPDATE dsp_module_registry
            SET roles_json = ?, updated_at = ?
            WHERE module_name = ?
            """,
            (json.dumps(cleaned), now, canonical_name),
        )
        if bool(False):
            pass
        return {"module_name": canonical_name, "roles": cleaned}

    def set_module_roles_with_opts(
        self,
        module_name: str,
        roles: list[str],
        clear_quarantine: bool = False,
    ) -> dict[str, Any]:
        res = self.set_module_roles(module_name, roles)
        if clear_quarantine:
            self.release_quarantine(res["module_name"])
            res["quarantine_cleared"] = True
        return res

    def reset_module_roles_discovered(self, module_name: str | None = None) -> dict[str, Any]:
        from module_registry import discover_modules
        discovered = {str(d["module"]).lower(): list(d.get("roles") or []) for d in discover_modules(probe_params=False)}
        cur = self.registry._conn.cursor()
        rows = cur.execute("SELECT module_name FROM dsp_module_registry").fetchall()
        now = time.time()
        updated = []
        for r in rows:
            mname = str(r["module_name"])
            if module_name and mname.lower() != module_name.strip().lower():
                continue
            roles = [str(x).strip().lower() for x in discovered.get(mname.lower(), []) if str(x).strip()]
            cur.execute(
                "UPDATE dsp_module_registry SET roles_json = ?, updated_at = ? WHERE module_name = ?",
                (json.dumps(roles), now, mname),
            )
            updated.append({"module_name": mname, "roles": roles})
        self.registry._conn.commit()
        if module_name and not updated:
            raise KeyError(f"Unbekanntes Modul: {module_name}")
        return {"count": len(updated), "updated": updated}

    def bulk_update_module_roles(
        self,
        module_names: list[str],
        add_roles: list[str] | None = None,
        remove_roles: list[str] | None = None,
        set_roles: list[str] | None = None,
        clear_quarantine: bool = False,
    ) -> dict[str, Any]:
        add_set = [str(x).strip().lower() for x in (add_roles or []) if str(x).strip()]
        rem_set = {str(x).strip().lower() for x in (remove_roles or []) if str(x).strip()}
        cur = self.registry._conn.cursor()
        now = time.time()
        changed = []
        for raw_name in module_names:
            row = cur.execute(
                "SELECT module_name, roles_json FROM dsp_module_registry WHERE LOWER(module_name) = LOWER(?)",
                (str(raw_name).strip(),),
            ).fetchone()
            if not row:
                continue
            mname = str(row["module_name"])
            try:
                cur_roles = [str(x).strip().lower() for x in json.loads(row["roles_json"] or "[]") if str(x).strip()]
            except Exception:
                cur_roles = []
            if set_roles is not None:
                nxt = []
                for x in set_roles:
                    rx = str(x).strip().lower()
                    if rx and rx not in nxt:
                        nxt.append(rx)
            else:
                nxt = [r for r in cur_roles if r not in rem_set]
                for rx in add_set:
                    if rx not in nxt:
                        nxt.append(rx)
            cur.execute(
                "UPDATE dsp_module_registry SET roles_json = ?, updated_at = ? WHERE module_name = ?",
                (json.dumps(nxt), now, mname),
            )
            if clear_quarantine:
                cur.execute(
                    "UPDATE dsp_module_registry SET quarantined = 0, quarantined_until = 0.0, consecutive_failures = 0, updated_at = ? WHERE module_name = ?",
                    (now, mname),
                )
            changed.append({"module_name": mname, "roles": nxt})
        self.registry._conn.commit()
        return {"count": len(changed), "updated": changed}

    def list_playable_wavs(self, limit: int = 30) -> list[dict[str, Any]]:
        allowed_roots = [
            self.keep_dir.resolve(),
            (self.db_path.parent / "eval_wavs").resolve(),
            self.db_path.parent.resolve(),
        ]
        candidates: list[tuple[float, Path]] = []
        seen: set[Path] = set()
        for root in allowed_roots:
            if not root.exists():
                continue
            try:
                for cand in root.rglob("*.wav"):
                    rp = cand.resolve()
                    if rp in seen or not rp.is_file():
                        continue
                    seen.add(rp)
                    try:
                        candidates.append((rp.stat().st_mtime, rp))
                    except Exception:
                        continue
            except Exception:
                continue
        candidates.sort(key=lambda t: t[0], reverse=True)
        found: list[Path] = [rp for _, rp in candidates[:limit]]

        items: list[dict[str, Any]] = []
        for p in found[:limit]:
            try:
                st = p.stat()
                items.append({
                    "name": p.name,
                    "path": str(p),
                    "size_kb": round(st.st_size / 1024.0, 1),
                    "mtime": st.st_mtime,
                })
            except Exception:
                continue
        return items

    def resolve_wav_file(self, raw_path: str) -> Path | None:
        if not raw_path or not str(raw_path).strip():
            return None
        s = str(raw_path).strip()
        allowed_roots = [
            self.keep_dir.resolve(),
            (self.db_path.parent / "eval_wavs").resolve(),
            self.db_path.parent.resolve(),
        ]

        def _within_allowed(target: Path) -> Path | None:
            try:
                rt = target.resolve()
            except Exception:
                return None
            if not rt.exists() or not rt.is_file() or rt.suffix.lower() != ".wav":
                return None
            for root in allowed_roots:
                try:
                    rt.relative_to(root)
                    return rt
                except ValueError:
                    continue
            return None

        direct = _within_allowed(Path(s))
        if direct:
            return direct

        fname = Path(s).name
        if fname and fname.lower().endswith(".wav"):
            for root in allowed_roots:
                if not root.exists():
                    continue
                try:
                    for m in root.rglob(fname):
                        found = _within_allowed(m)
                        if found:
                            return found
                except Exception:
                    continue

            parts = fname[:-4].split("_")
            prefixes = []
            if len(parts) >= 3:
                prefixes.append("_".join(parts[:3]) + "_*.wav")
            if len(parts) >= 2:
                prefixes.append("_".join(parts[:2]) + "_*.wav")
            for pat in prefixes:
                for root in allowed_roots:
                    if not root.exists():
                        continue
                    try:
                        matches = sorted(
                            (m for m in root.rglob(pat) if m.is_file()),
                            key=lambda x: x.stat().st_mtime,
                            reverse=True,
                        )
                        for m in matches:
                            found = _within_allowed(m)
                            if found:
                                return found
                    except Exception:
                        continue

            role = parts[1].lower() if len(parts) >= 2 else ""
            if role and self.keep_dir.exists():
                try:
                    for rw in sorted(
                        self.keep_dir.glob(f"top_{role}_*.wav"),
                        key=lambda x: x.stat().st_mtime,
                        reverse=True,
                    ):
                        found = _within_allowed(rw)
                        if found:
                            return found
                except Exception:
                    pass

            if self.keep_dir.exists():
                try:
                    for lw in sorted(
                        self.keep_dir.glob("*.wav"),
                        key=lambda x: x.stat().st_mtime,
                        reverse=True,
                    ):
                        found = _within_allowed(lw)
                        if found:
                            return found
                except Exception:
                    pass
        return None

    def list_generator_plugins(self) -> list[dict[str, Any]]:
        try:
            from src.loop_analyzer import discover_generator_plugins
        except ImportError:
            from loop_analyzer import discover_generator_plugins
        out: list[dict[str, Any]] = []
        for p in discover_generator_plugins():
            out.append({k: v for k, v in p.items() if k != "callable"})
        return out

    def set_generator_plugins_config(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        enabled_ids = body.get("enabled_plugin_ids")
        all_plugins = self.list_generator_plugins()
        all_ids = {str(p["id"]) for p in all_plugins}
        if isinstance(enabled_ids, list):
            keep = {str(x) for x in enabled_ids if str(x) in all_ids}
            self.config["disabled_generator_plugins"] = sorted(all_ids - keep)
            self.save_config(self.config)
        return self.list_generator_plugins()

    def get_loop_generators(self) -> dict[str, Any]:
        default_roles = [
            {"role": "kick", "loop_type": "rhythm", "label": "Kick / Groove"},
            {"role": "bass", "loop_type": "bassline", "label": "Bassline"},
            {"role": "dub_chord", "loop_type": "chord_stab", "label": "Dub Chord / Stab"},
            {"role": "melody", "loop_type": "melody", "label": "Melody / Arp"},
            {"role": "perc", "loop_type": "rhythm", "label": "Percussion"},
            {"role": "hat", "loop_type": "rhythm", "label": "Hi-Hat"},
        ]
        enabled_list = self.config.get("enabled_loop_roles")
        if not isinstance(enabled_list, list):
            enabled_set = {r["role"] for r in default_roles}
        else:
            enabled_set = {str(x) for x in enabled_list}

        counts_by_role: dict[str, int] = {}
        if self.db_path.exists():
            with self._connect_ro() as conn:
                tables = self._table_names(conn)
                if "loops" in tables:
                    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(loops)").fetchall()}
                    if "loop_type" in cols:
                        for row in conn.execute("SELECT loop_type, COUNT(*) AS c FROM loops GROUP BY loop_type"):
                            counts_by_role[str(row["loop_type"] or "")] = int(row["c"] or 0)

        modules = []
        for item in default_roles:
            role = item["role"]
            ltype = item["loop_type"]
            modules.append({
                "role": role,
                "loop_type": ltype,
                "label": item["label"],
                "enabled": role in enabled_set,
                "loop_type_count": counts_by_role.get(ltype, 0),
            })
        return {
            "modules": modules,
            "enabled_roles": sorted(enabled_set),
            "plugins": self.list_generator_plugins(),
        }

    def set_loop_generators_config(self, body: dict[str, Any]) -> dict[str, Any]:
        roles = body.get("enabled_roles")
        if not isinstance(roles, list):
            roles = []
        allowed = {"kick", "bass", "dub_chord", "melody", "perc", "hat"}
        cleaned = [str(r) for r in roles if str(r) in allowed]
        self.config["enabled_loop_roles"] = cleaned
        self.save_config(self.config)
        return self.get_loop_generators()

    def list_scenarios(self) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        with self._connect_ro() as conn:
            if "self_play_scenarios" not in self._table_names(conn):
                return []
            rows = conn.execute(
                """
                SELECT id, task, role, base_key, base_scale, profile, base_bpm, enabled, sort_order
                FROM self_play_scenarios
                ORDER BY sort_order ASC, id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def save_scenarios(self, scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS self_play_scenarios (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task TEXT NOT NULL,
                    role TEXT NOT NULL,
                    base_key TEXT NOT NULL DEFAULT 'F',
                    base_scale TEXT NOT NULL DEFAULT 'minor',
                    profile TEXT NOT NULL DEFAULT 'hypnotic',
                    base_bpm REAL NOT NULL DEFAULT 128.0,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    sort_order INTEGER NOT NULL DEFAULT 0
                );
            """)
            conn.execute("DELETE FROM self_play_scenarios;")
            for idx, item in enumerate(scenarios, start=1):
                if not isinstance(item, dict):
                    continue
                task = str(item.get("task") or "").strip()
                role = str(item.get("role") or "").strip()
                if not task or not role:
                    continue
                base_key = str(item.get("base_key") or "F").strip()
                base_scale = str(item.get("base_scale") or "minor").strip()
                profile = str(item.get("profile") or "hypnotic_techno").strip()
                base_bpm = float(item.get("base_bpm") if item.get("base_bpm") is not None else 128.0)
                enabled = 1 if bool(item.get("enabled", True)) else 0
                sort_order = int(item.get("sort_order") if item.get("sort_order") is not None else idx)
                conn.execute(
                    """
                    INSERT INTO self_play_scenarios
                        (task, role, base_key, base_scale, profile, base_bpm, enabled, sort_order)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (task, role, base_key, base_scale, profile, base_bpm, enabled, sort_order),
                )
            conn.commit()
        finally:
            conn.close()
        return self.list_scenarios()

    def get_top_hits(self, limit: int = 25, role: str = "", min_reward: float = -1e9) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        with self._connect_ro() as conn:
            tables = self._table_names(conn)
            if "wav_evaluations" not in tables:
                return []
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(wav_evaluations)").fetchall()}
            reward_col = "reward_score" if "reward_score" in cols else ("reward" if "reward" in cols else None)
            if not reward_col:
                return []

            clauses = [f"{reward_col} >= ?"]
            params: list[Any] = [float(min_reward)]
            if role and "role" in cols:
                clauses.append("LOWER(role) = LOWER(?)")
                params.append(role.strip())

            where_sql = " AND ".join(clauses)
            rows = conn.execute(
                f"SELECT * FROM wav_evaluations WHERE {where_sql} ORDER BY {reward_col} DESC LIMIT ?",
                (*params, max(1, min(200, int(limit)))),
            ).fetchall()

            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                for json_col in ("metrics_json", "metrics"):
                    if json_col in d and isinstance(d[json_col], str):
                        try:
                            d["metrics_parsed"] = json.loads(d[json_col])
                        except Exception:
                            pass
                out.append(d)
            return out

    def get_tags_summary(self, limit_rows: int = 200) -> dict[str, Any]:
        kw_counter: Counter[str] = Counter()
        role_counter: Counter[str] = Counter()
        if self.db_path.exists():
            with self._connect_ro() as conn:
                tables = self._table_names(conn)
                if "wav_evaluations" in tables:
                    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(wav_evaluations)").fetchall()}
                    rows = conn.execute(
                        "SELECT * FROM wav_evaluations ORDER BY rowid DESC LIMIT ?",
                        (max(1, min(1000, int(limit_rows))),),
                    ).fetchall()
                    for r in rows:
                        d = dict(r)
                        role_val = str(d.get("role") or "")
                        if role_val:
                            role_counter[role_val] += 1
                        raw_m = d.get("metrics_json") or d.get("metrics") or ""
                        metrics_obj: dict[str, Any] = {}
                        if isinstance(raw_m, dict):
                            metrics_obj = raw_m
                        elif isinstance(raw_m, str) and raw_m.strip():
                            try:
                                parsed = json.loads(raw_m)
                                if isinstance(parsed, dict):
                                    metrics_obj = parsed
                            except Exception:
                                pass
                        tags_obj = metrics_obj.get("tags") if isinstance(metrics_obj.get("tags"), dict) else {}
                        kws = tags_obj.get("keywords") if isinstance(tags_obj.get("keywords"), list) else []
                        if not kws and metrics_obj:
                            kws = generate_style_and_feeling_tags(metrics_obj, role=role_val).get("keywords", [])
                        for k in kws:
                            kw_counter[str(k)] += 1

        return {
            "top_keywords": [{"tag": k, "count": v} for k, v in kw_counter.most_common(40)],
            "roles": [{"role": k, "count": v} for k, v in role_counter.most_common()],
            "available_taxonomy": [
                "dub_techno",
                "deep_techno",
                "minimal_hypnotic",
                "ambient_drone",
                "industrial_dark",
                "hypnotisch",
                "tief_unterwasser",
                "kalt_metallisch",
                "warm_analog",
                "schwebend_meditativ",
                "drueckend",
                "sub_dominant",
                "dunkel_gefiltert",
                "transientenreich",
                "flaechenhaft_verwaschen",
            ],
        }



    def _curation_state_path(self) -> Path:
        return Path(self.db_path).resolve().parent / "last_loop_curation.json"

    def get_curation_status(self) -> dict[str, Any]:
        sp = self._curation_state_path()
        last_run: dict[str, Any] = {}
        if sp.exists():
            try:
                data = json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    last_run = data
            except Exception:
                last_run = {}
        return {
            "last_run": last_run,
            "defaults": {
                "min_per_bucket": 3,
                "prune_low_energy_below": 0.0,
                "max_generated_per_cycle": 6,
            },
        }


    def get_styles_state(self) -> dict[str, Any]:
        active = _get_active_styles(self.config)
        known = list(dict.fromkeys(list(ALL_STYLES) + active))
        return {"ok": True, "active_styles": active, "known_styles": known}

    def update_styles_state(self, body: dict[str, Any]) -> dict[str, Any]:
        active = _get_active_styles(self.config)
        action = str(body.get("action") or "set").strip().lower()
        if action == "add":
            st = _normalize_style_name(body.get("style"))
            if not st:
                raise ValueError("Kein gültiger Stilname angegeben.")
            if st not in active:
                active.append(st)
        elif action == "remove":
            st = _normalize_style_name(body.get("style"))
            active = [x for x in active if x != st]
        elif action == "reset":
            active = list(ALL_STYLES)
        elif isinstance(body.get("active_styles"), list):
            active = [s for s in (_normalize_style_name(x) for x in body["active_styles"]) if s]
        self.save_config({"active_styles": active})
        return self.get_styles_state()

    def run_manual_curation(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        min_per_bucket = max(1, min(20, int(body.get("min_per_bucket", 3) or 3)))
        prune_low = max(
            0.0,
            min(0.9, float(body.get("prune_low_energy_below", 0.08) if body.get("prune_low_energy_below") is not None else 0.08)),
        )
        max_gen = max(0, min(50, int(body.get("max_generated_per_cycle", 6) or 6)))
        res = curate_loops_cycle(
            db_path=self.db_path,
            min_per_bucket=min_per_bucket,
            prune_low_energy_below=prune_low,
            max_generated_per_cycle=max_gen,
        )
        record = {
            "ts": time.time(),
            "reanalyzed": int(res.get("reanalyzed", 0) or 0),
            "deduped": int(res.get("deduped", 0) or 0),
            "pruned": int(res.get("pruned", 0) or 0),
            "generated": int(res.get("generated", 0) or 0),
            "min_per_bucket": min_per_bucket,
            "max_generated_per_cycle": max_gen,
        }
        sp = self._curation_state_path()
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return {"ok": True, "curation": record, "loops_overview": self.get_loops_overview(limit=40)}

    def get_styles_state(self) -> dict[str, Any]:
        active = _get_active_styles(self.config)
        known = list(dict.fromkeys(list(ALL_STYLES) + active))
        return {"ok": True, "active_styles": active, "known_styles": known}

    def update_styles_state(self, body: dict[str, Any]) -> dict[str, Any]:
        active = _get_active_styles(self.config)
        action = str(body.get("action") or "set").strip().lower()
        if action == "add":
            st = _normalize_style_name(body.get("style"))
            if not st:
                raise ValueError("Kein gültiger Stilname angegeben.")
            if st not in active:
                active.append(st)
        elif action == "remove":
            st = _normalize_style_name(body.get("style"))
            active = [x for x in active if x != st]
        elif action == "reset":
            active = list(ALL_STYLES)
        elif isinstance(body.get("active_styles"), list):
            active = [s for s in (_normalize_style_name(x) for x in body["active_styles"]) if s]
        self.save_config({"active_styles": active})
        return self.get_styles_state()

    @staticmethod
    def _attach_loop_automation(db_path, rows):
        try:
            from automation_lanes import query_track_automation
        except Exception:
            return rows
        bundle_by_loop = {}
        try:
            conn = sqlite3.connect(str(db_path), timeout=10.0)
            conn.row_factory = sqlite3.Row
            cols = {r[1] for r in conn.execute("PRAGMA table_info(track_bundles)").fetchall()}
            role_cols = [c for c in ("rhythm_loop_id", "bass_loop_id", "harmonic_loop_id", "control_loop_id") if c in cols]
            if "bundle_id" in cols and role_cols:
                order_expr = "COALESCE(bundle_score, 0) DESC, COALESCE(updated_at, 0) DESC" if {"bundle_score", "updated_at"} <= cols else "rowid DESC"
                q_sql = f"SELECT bundle_id, {', '.join(role_cols)} FROM track_bundles ORDER BY {order_expr}"
                for r in conn.execute(q_sql):
                    bid = str(r["bundle_id"] or "").strip()
                    if not bid:
                        continue
                    for rc in role_cols:
                        lid = r[rc]
                        if lid is not None and str(lid) not in bundle_by_loop:
                            bundle_by_loop[str(lid)] = bid
            conn.close()
        except Exception:
            pass
        lane_cache = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            bid = row.get("bundle_id") or row.get("source_bundle_id")
            if not bid and row.get("id") is not None:
                bid = bundle_by_loop.get(str(row.get("id")))
            if not bid:
                continue
            bid = str(bid)
            if bid not in lane_cache:
                try:
                    q = query_track_automation(db_path, bundle_id=bid)
                    subs = q.get("sub_tracks") or []
                    lane_cache[bid] = [
                        {
                            "lane_id": s.get("lane_id"),
                            "track_role": s.get("track_role"),
                            "param_key": s.get("param_key"),
                            "locked": bool(s.get("locked")),
                            "muted": bool(s.get("muted")),
                            "enabled": bool(s.get("enabled", not s.get("muted"))),
                            "latest_feedback": s.get("latest_feedback"),
                        }
                        for s in subs
                    ]
                except Exception:
                    lane_cache[bid] = []
            row["automation"] = {"bundle_id": bid, "sub_tracks": lane_cache[bid]}
        return rows

    def get_loops_overview(self, style: str = "", loop_type: str = "", limit: int = 50) -> dict[str, Any]:
        type_counts: Counter[str] = Counter()
        style_counts: Counter[str] = Counter()
        rows_out: list[dict[str, Any]] = []
        total_loops = 0

        if self.db_path.exists():
            with self._connect_ro() as conn:
                tables = self._table_names(conn)
                if "loops" in tables:
                    total_loops = int(conn.execute("SELECT COUNT(*) FROM loops").fetchone()[0])
                    for r in conn.execute("SELECT loop_type, style FROM loops"):
                        if r["loop_type"]:
                            type_counts[str(r["loop_type"])] += 1
                        if r["style"]:
                            style_counts[str(r["style"])] += 1

                    clauses: list[str] = []
                    params: list[Any] = []
                    if style.strip():
                        clauses.append("LOWER(style) = LOWER(?)")
                        params.append(style.strip())
                    if loop_type.strip():
                        clauses.append("LOWER(loop_type) = LOWER(?)")
                        params.append(loop_type.strip())

                    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
                    sql = (
                        f"SELECT id, name, loop_type, style, bpm, bars, steps_per_bar, "
                        f"energy_score, is_anchor, pattern_sig, payload_json, created_at "
                        f"FROM loops {where_sql} ORDER BY is_anchor DESC, id DESC LIMIT ?"
                    )
                    params.append(max(1, min(200, int(limit))))
                    for r in conn.execute(sql, params):
                        d = dict(r)
                        step_density = None
                        offbeat_ratio = None
                        pitch_span = None
                        note_count = None
                        raw_p = d.pop("payload_json", None)
                        if isinstance(raw_p, str) and raw_p.strip():
                            try:
                                pl = json.loads(raw_p)
                                feat = pl.get("features") if isinstance(pl, dict) else {}
                                if isinstance(feat, dict):
                                    step_density = feat.get("step_density")
                                    offbeat_ratio = feat.get("offbeat_ratio")
                                    pitch_span = feat.get("pitch_span")
                                    note_count = feat.get("note_count")
                            except Exception:
                                pass
                        d["step_density"] = step_density
                        d["offbeat_ratio"] = offbeat_ratio
                        d["pitch_span"] = pitch_span
                        d["note_count"] = note_count
                        d["is_anchor"] = int(d.get("is_anchor") or 0)
                        rows_out.append(d)

        rows_out = self._attach_loop_automation(str(self.db_path), rows_out)
        return {
            "total_loops": total_loops,
            "by_type": [{"loop_type": k, "count": v} for k, v in type_counts.most_common()],
            "top_styles": [{"style": k, "count": v} for k, v in style_counts.most_common(12)],
            "available_styles": ALL_STYLES,
            "loops": rows_out,
        }

    def analyze_pattern_payload(self, body: dict[str, Any]) -> dict[str, Any]:
        raw_events = body.get("events")
        if isinstance(raw_events, str):
            raw_events = json.loads(raw_events)
        if not isinstance(raw_events, list) or not raw_events:
            raise ValueError("events muss ein nicht-leeres JSON-Array sein.")

        bpm = float(body.get("bpm", 126.0) or 126.0)
        bars = max(1, min(64, int(body.get("bars", 2) or 2)))
        steps_per_bar = max(4, min(64, int(body.get("steps_per_bar", 16) or 16)))
        style_hint = str(body.get("style_hint") or "").strip() or None
        role_hint = str(body.get("role_hint") or "").strip() or None
        persist = bool(body.get("persist", False))
        name = str(body.get("name") or f"admin_pat_{int(time.time())}").strip()

        features, payload = analyze_symbolic_loop(
            raw_events,
            bpm=bpm,
            bars=bars,
            steps_per_bar=steps_per_bar,
            style_hint=style_hint,
            role_hint=role_hint,
        )
        saved_loop: dict[str, Any] | None = None
        if persist:
            saved_loop = save_loop(
                name=name,
                events=raw_events,
                db_path=self.db_path,
                bpm=bpm,
                bars=bars,
                steps_per_bar=steps_per_bar,
                style_hint=style_hint,
                role_hint=role_hint,
            )

        return {
            "features": {
                "loop_type": features.loop_type,
                "style": features.style,
                "bpm": features.bpm,
                "bars": features.bars,
                "steps_per_bar": features.steps_per_bar,
                "step_density": features.step_density,
                "offbeat_ratio": features.offbeat_ratio,
                "note_count": features.note_count,
                "unique_pitches": features.unique_pitches,
                "pitch_span": features.pitch_span,
                "avg_velocity": features.avg_velocity,
                "energy_score": features.energy_score,
                "pattern_sig": features.pattern_sig,
            },
            "normalized_events": payload.get("events", []),
            "saved": saved_loop is not None,
            "loop": saved_loop,
        }

    def _run_systemctl_locked(self, args: list[str], timeout: float = 25.0) -> subprocess.CompletedProcess[str]:
        import fcntl
        if not hasattr(self, "_systemctl_lock"):
            self._systemctl_lock = threading.Lock()
        lock_file = Path("/run/synapsbrain-systemctl.lock")
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        with self._systemctl_lock:
            with lock_file.open("w", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    return subprocess.run(
                        ["systemctl", *args],
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def apply_pattern_worker_tuning(self, batch_size: int | None = None, interval_sec: float | None = None, restart: bool = True) -> dict[str, Any]:
        bs = max(50, min(10000, int(batch_size if batch_size is not None else self.config.get("pattern_batch_size", 600))))
        iv = max(0.1, min(60.0, float(interval_sec if interval_sec is not None else self.config.get("pattern_interval_sec", 2.0))))
        self.save_config({"pattern_batch_size": bs, "pattern_interval_sec": iv})
        dropin_dir = Path("/etc/systemd/system/synapsbrain-pattern-worker.service.d")
        dropin_dir.mkdir(parents=True, exist_ok=True)
        dropin_file = dropin_dir / "admin-tuning.conf"
        py_bin = "/opt/synapsNEURO/.venv/bin/python"
        if not Path(py_bin).exists():
            py_bin = sys.executable
        dropin_file.write_text(
            "[Service]\n"
            "ExecStart=\n"
            f"ExecStart={py_bin} -m src.pattern_worker --db {self.db_path} --batch-size {bs} --interval {iv}\n",
            encoding="utf-8",
        )
        reload_res = self._run_systemctl_locked(["daemon-reload"], timeout=20.0)
        restart_res = None
        if restart:
            restart_res = self._run_systemctl_locked(["restart", "synapsbrain-pattern-worker.service"], timeout=25.0)
        if hasattr(self, "_worker_status_cache"):
            delattr(self, "_worker_status_cache")
        return {
            "ok": reload_res.returncode == 0 and (restart_res is None or restart_res.returncode == 0),
            "pattern_batch_size": bs,
            "pattern_interval_sec": iv,
            "dropin": str(dropin_file),
            "status": self.get_worker_status(),
        }

    def control_worker(self, action: str, worker: str = "self_play") -> dict[str, Any]:
        self._init_worker_state()
        act = str(action or "").strip().lower()
        wk = str(worker or "self_play").strip().lower()
        if act not in ("start", "stop", "restart"):
            raise ValueError(f"Ungültige Worker-Aktion: {action}")
        service_name = "synapsbrain-pattern-worker.service" if wk in ("pattern", "pattern_worker", "loops") else "synapsbrain-worker.service"
        res = self._run_systemctl_locked([act, service_name], timeout=25.0)
        if hasattr(self, "_worker_status_cache"):
            delattr(self, "_worker_status_cache")
        return {
            "worker": wk,
            "service": service_name,
            "action": act,
            "returncode": res.returncode,
            "stdout": (res.stdout or "").strip(),
            "stderr": (res.stderr or "").strip(),
            "status": self.get_worker_status(),
        }


HTML_PAGE = """<!doctype html>
<html lang="de">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SynapsLabs · synapsBrain Admin</title>
  <style>
    :root { --bg:#0d1117; --card:#161b22; --line:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#f85149; }
    body { margin:0; padding-bottom:64px; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; background:var(--bg); color:var(--text); }
    header { display:flex; justify-content:space-between; align-items:center; padding:14px 20px; border-bottom:1px solid var(--line); background:var(--card); }
    main { max-width:1280px; margin:0 auto; padding:18px; display:grid; gap:16px; }
    .grid4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; }
    .card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:14px; }
    .kpi { font-size:22px; font-weight:700; margin-top:4px; }
    .muted { color:var(--muted); font-size:12px; }
    button { background:#21262d; color:var(--text); border:1px solid var(--line); border-radius:6px; padding:6px 12px; cursor:pointer; font-family:inherit; }
    button:hover { border-color:var(--accent); }
    button.primary { background:#1f6feb; border-color:#388bfd; color:#fff; }
    table { width:100%; border-collapse:collapse; font-size:12px; }
    th, td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); }
    .pill { display:inline-block; padding:2px 8px; border-radius:12px; font-size:11px; border:1px solid var(--line); margin:2px; }
    .q-bad { color:var(--warn); border-color:var(--warn); }
    .q-ok { color:var(--ok); border-color:var(--ok); }
    .row-form { display:flex; flex-wrap:wrap; gap:10px; align-items:end; }
    label { display:flex; flex-direction:column; gap:4px; font-size:12px; color:var(--muted); }
    input, select { background:var(--bg); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:6px 8px; font-family:inherit; }
    .two-col { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:16px; }
      .tab-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    .tab-btn { background: #181c24; color: #cbd5e1; border: 1px solid #2b3344; padding: 7px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
    .tab-btn.active { background: #0284c7; color: #fff; border-color: #38bdf8; }
    .subview { display: none; }
    .subview.active { display: block; }
    .summary-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 14px; }
  
      /* cfg-tooltip-styles */
      .cfg-stack { display: flex; flex-direction: column; gap: 14px; }
      .cfg-group { border: 1px solid rgba(148,163,184,.24); border-radius: 10px; padding: 12px 14px; background: rgba(15,23,42,.38); }
      .cfg-group-title { font-size: 0.85rem; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; color: #93c5fd; margin-bottom: 10px; }
      .cfg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px 14px; align-items: start; }
      .cfg-field { display: flex; flex-direction: column; gap: 5px; }
      .cfg-label-row { display: inline-flex; align-items: center; gap: 6px; font-size: 0.85rem; color: #cbd5e1; }
      .cfg-hint-btn {
        display: inline-flex; align-items: center; justify-content: center;
        width: 17px; height: 17px; border-radius: 999px; border: 1px solid rgba(56,189,248,.55);
        background: rgba(2,132,199,.22); color: #7dd3fc; font-size: 0.72rem; font-weight: 700;
        cursor: pointer; padding: 0; line-height: 1;
      }
      .cfg-hint-btn:hover { background: rgba(2,132,199,.45); color: #fff; }
      .cfg-help {
        display: none;
        margin-top: 2px;
        padding: 7px 9px;
        border-radius: 7px;
        background: rgba(9,14,26,.92);
        border-left: 3px solid #38bdf8;
        color: #e2e8f0;
        font-size: 0.76rem;
        line-height: 1.35;
      }
      #view-config .cfg-field.is-open .cfg-help,
      #view-config.show-all-help .cfg-help {
        display: block;
      }
      .cfg-range {
        display: block;
        margin-top: 3px;
        color: #7dd3fc;
        font-family: monospace;
        font-size: 0.72rem;
      }
      .cfg-actions { margin-top: 14px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }

      #tab-telemetry { display: none !important; margin-top: 14px; }
      body[data-active-tab="config"] #tab-telemetry, #view-config.active #tab-telemetry { display: block !important; }
      .tel-grid { display: grid; grid-template-columns: minmax(340px, 1.05fr) minmax(340px, 1fr); gap: 14px; align-items: start; }
      .tel-panel { background: #0b101b; border: 1px solid #243047; border-radius: 8px; padding: 12px; }
      .tel-kpi-grid { display: grid; grid-template-columns: repeat(3, minmax(90px, 1fr)); gap: 8px; margin-bottom: 10px; }
      .tel-field-label { display: flex; flex-direction: column; gap: 4px; font-size: 11px; letter-spacing: .04em; text-transform: uppercase; color: #94a3b8; }
      .tel-pre { background: #060911; border: 1px solid #1e293b; border-radius: 6px; padding: 8px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; line-height: 1.45; color: #cbd5e1; overflow: auto; margin: 0; }
      @media (max-width: 960px) { .tel-grid { grid-template-columns: 1fr; } }

</style>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 16 16%27%3E%3Crect width=%2716%27 height=%2716%27 rx=%273%27 fill=%27%230f172a%27/%3E%3Ccircle cx=%278%27 cy=%278%27 r=%274%27 fill=%27%2338bdf8%27/%3E%3C/svg%3E" />


<style id="synaps-layout-polish">
  .subview, .tab-panel, [id^="tab-"] {
    box-sizing: border-box;
  }
  #tab-config .card,
  #tab-telemetry .card,
  #curationControlsCard,
  .card {
    background: #0b1120;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
  }
  .cfg-subtabs {
    display: flex;
    gap: 8px;
    margin: 8px 0 14px 0;
    flex-wrap: wrap;
  }
  .cfg-subtabs button.is-active {
    background: #0284c7;
    border-color: #38bdf8;
    color: #fff;
  }
  #tab-telemetry .telemetry-toolbar,
  #tab-telemetry > div:first-child {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 12px;
  }
  #tab-telemetry pre,
  #tab-telemetry textarea {
    max-height: 340px;
    overflow: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
    line-height: 1.45;
    border-radius: 8px;
    padding: 10px;
  }
  #curationControlsCard .curation-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    align-items: end;
  }
  #curationControlsCard .curation-scale-row {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 12px;
    align-items: end;
    margin-top: 12px;
  }
  @media (max-width: 900px) {
    #curationControlsCard .curation-scale-row {
      grid-template-columns: 1fr;
    }
  }
</style>
</head>
<body data-active-tab="overview">
  <header>
    <div><strong>SynapsLabs · synapsBrain Admin</strong> <span class="muted">audio-Server Live-Steuerung</span></div>
    <div>
      <button onclick="resyncModules()">Discovery / Resync</button>
      <button onclick="releaseQuarantine()">Alle Quarantänen lösen</button>
      <button class="primary" onclick="refreshAll()">Aktualisieren</button>
    </div>
  </header>
  <main>
    <nav class="tab-bar" aria-label="Unterseiten">
      <button type="button" class="tab-btn active" data-tab="overview" onclick="switchTab('overview')">Übersicht</button>
      <button type="button" class="tab-btn" data-tab="loops" onclick="switchTab('loops')">Loops &amp; Kuration</button>
      <button type="button" class="tab-btn" data-tab="modules" onclick="switchTab('modules')">WAVs &amp; Module</button>
      <button type="button" class="tab-btn" data-tab="config" onclick="switchTab('config')">Konfiguration &amp; Logs</button>
    </nav>

    <div id="view-overview" class="subview active">

    

      <section class="grid4" id="kpis"></section>
      <section class="summary-strip" id="overviewSummary">
        <div class="card">
          <h3 onclick="toggleSoModules()" style="cursor:pointer;display:flex;align-items:center;justify-content:space-between;gap:10px;"><span>Loop- &amp; Beat-Pool </h3>
          <div id="overviewLoopBox" class="muted">Lade Loop-Statistiken...</div>
<div id="topWorkersDock" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:12px;margin:12px 0;"></div>
        </div>
        <div class="card">
          <h3>Top-WAV-Treffer (Auszug)</h3>
          <div id="overviewHitsBox" class="muted">Lade Top-Treffer...</div>
        </div>
        <div class="card">
          <h3>DSP-Module &amp; Health</h3>
          <div id="overviewModBox" class="muted">Lade Modul-Status...</div>
        </div>
      </section>
    </div>

    <div id="view-loops" class="subview">
      <section class="card" id="patternAnalyzerCard" style="display:none;">
      <h3>Pattern- &amp; Loop-Analyse (synaps_brain.db)</h3>
      <div id="loopStatsBox" style="margin-bottom:12px;"></div>
      <div class="two-col" style="margin-bottom:14px;">
        <div>
          <div class="muted" style="margin-bottom:6px;">Live-Pattern-Analyzer (Events-JSON)</div>
          <form id="patAnalyzeForm" onsubmit="runPatternAnalyze(event)" style="display:grid;gap:8px;">
            <div class="row-form">
              <label>BPM <input type="number" name="bpm" step="0.5" value="124.0" style="width:85px;" /></label>
              <label>Bars <input type="number" name="bars" min="1" max="64" value="2" style="width:65px;" /></label>
              <label>Steps/Bar <input type="number" name="steps_per_bar" min="4" max="64" value="16" style="width:80px;" /></label>
              <label>Rolle-Hint
                <select name="role_hint">
                  <option value="">auto</option>
                  <option value="rhythm">rhythm</option>
                  <option value="bassline">bassline</option>
                  <option value="melody">melody</option>
                  <option value="chord_stab">chord_stab</option>
                </select>
              </label>
              <label>Stil-Hint <input type="text" name="style_hint" value="dub_techno" style="width:130px;" /></label>
            </div>
            <textarea name="events_json" rows="5" style="width:100%;background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:8px;font-family:inherit;font-size:12px;">[{"step":0,"note":41,"velocity":104,"duration_steps":0.75},{"step":3,"note":44,"velocity":92,"duration_steps":0.5},{"step":6,"note":46,"velocity":98,"duration_steps":0.75},{"step":10,"note":41,"velocity":100,"duration_steps":0.5}]</textarea>
            <div class="row-form">
              <label>Name (bei Save) <input type="text" name="name" placeholder="dub_bass_live_01" style="width:170px;" /></label>
              <label style="flex-direction:row;align-items:center;gap:6px;"><input type="checkbox" name="persist" /> In DB speichern</label>
              <button class="primary" type="submit">Analysieren</button>
            </div>
          </form>
        </div>
        <div>
          <div class="muted" style="margin-bottom:6px;">Analyse-Ergebnis (LoopFeatures)</div>
          <pre id="patAnalyzeResult" style="margin:0;min-height:155px;max-height:220px;overflow:auto;background:#101216;padding:10px;border-radius:6px;border:1px solid var(--line);font-size:12px;">Noch keine Pattern-Analyse ausgeführt.</pre>
        </div>
      </div>
      <div class="row-form" style="margin-bottom:10px;">
        <label>Filter Rolle
          <select id="loopFilterType" onchange="refreshLoops()">
            <option value="">alle</option>
            <option value="rhythm">rhythm</option>
            <option value="bassline">bassline</option>
            <option value="melody">melody</option>
            <option value="chord_stab">chord_stab</option>
          </select>
        </label>
        <label>Filter Stil <input id="loopFilterStyle" type="text" placeholder="z.B. dub_techno" onkeydown="if(event.key==='Enter')refreshLoops()" style="width:150px;" /></label>
        <button type="button" onclick="refreshLoops()">Loops filtern</button>
      </div>
<section class="card" id="patternWorkerControl" style="margin-top:14px;">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;justify-content:space-between;">
        <div>
          <strong>Pattern-Worker (synapsbrain-pattern-worker.service):</strong>
          <span id="pwBadge" style="padding:2px 8px;border-radius:4px;background:#333;margin-left:6px;">lade...</span>
          <div id="pwMeta" style="opacity:0.85;font-size:0.88em;margin-top:6px;">Profile (intern): hypnotic, kinetic, chaotic &bull; <span id="pwStats">lade Pool...</span></div>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
          <button type="button" onclick="wkControl('stop', 'pattern')">Pause (Stop)</button>
          <button type="button" onclick="wkControl('start', 'pattern')">Start</button>
          <button type="button" onclick="wkControl('restart', 'pattern')">Restart</button>
          <label style="margin-left:8px;font-size:0.9em;">Batch Size:
            <input id="pwBatchSize" type="number" min="50" max="10000" step="50" value="600" style="width:76px;padding:2px 4px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
          </label>
          <label style="font-size:0.9em;">Interval (s):
            <input id="pwIntervalSec" type="number" min="0.1" max="60" step="0.1" value="2.0" style="width:68px;padding:2px 4px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
          </label>
          <button type="button" class="primary" onclick="pwApplyTuning()">Speichern &amp; Restart</button>
        </div>
      </div>
      <div id="pwTuningStatus" style="margin-top:6px;font-size:0.85em;opacity:0.85;"></div>
    </section>

      <div class="card" id="curationControlsCard" style="margin-bottom:14px;"><h3 style="margin:0 0 10px 0;">Kuration &amp; Loop-Dynamik</h3><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;align-items:end;"><label style="display:flex;flex-direction:column;gap:4px;">max_generated_per_cycle<input id="curMaxGen" type="number" min="0" max="50" value="6"></label><label style="display:flex;flex-direction:column;gap:4px;">min_per_bucket<input id="curMinBucket" type="number" min="1" max="20" value="3"></label><label style="display:flex;flex-direction:column;gap:4px;">prune_low_energy_below<input id="curPruneEnergy" type="number" step="0.01" min="0" max="0.9" value="0.08"></label><label style="display:flex;flex-direction:column;gap:4px;">selector_pool_size<input id="cfgSelectorPool" type="number" min="1" max="64" value="8"></label><label style="display:flex;flex-direction:column;gap:4px;">selector_query_limit<input id="cfgSelectorLimit" type="number" min="16" max="500" value="64"></label><label style="display:flex;flex-direction:column;gap:4px;">batch_iterations<input id="cfgBatchIter" type="number" min="1" max="2000" value="24"></label><label style="display:flex;flex-direction:column;gap:4px;">pattern_batch_size<input id="cfgPatternBatch" type="number" min="1" max="5000" value="100"></label><label style="display:flex;flex-direction:column;gap:4px;">keep_decisions<input id="cfgKeepDecisions" type="number" min="100" max="50000" value="2500"></label><label style="display:flex;flex-direction:column;gap:4px;">promote_pool_limit<input id="cfgPromoPool" type="number" min="1" max="20000" value="100"></label><label style="display:flex;flex-direction:column;gap:4px;">promote_top_k<input id="cfgPromoTopK" type="number" min="0" max="2000" value="10"></label><label style="display:flex;flex-direction:column;gap:4px;">promote_min_score<input id="cfgPromoMinScore" type="number" step="0.01" min="0" max="1" value="0.0"></label><label style="display:flex;align-items:center;gap:6px;"><input id="cfgPromoEnabled" type="checkbox" checked>promote_enabled</label></div><div style="margin-top:10px;display:grid;grid-template-columns:1fr auto;gap:10px;align-items:end;"><label style="display:flex;flex-direction:column;gap:4px;">loop_duration_scale (JSON)<input id="cfgDurationScale" type="text" value='{"bassline":1.0,"chord_stab":1.0,"melody":1.0,"rhythm":1.0}'></label><button type="button" class="btn" id="btnSaveExtraCfg">Extra-Config speichern</button>
<div id="cfgGeneratorBars" style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:8px;"><span style="font-size:12px;color:#94a3b8;">Generator-Bars:</span><label style="display:inline-flex;align-items:center;gap:4px;font-size:12px;"><input type="checkbox" class="cfg-gen-bar" value="2" checked>2</label><label style="display:inline-flex;align-items:center;gap:4px;font-size:12px;"><input type="checkbox" class="cfg-gen-bar" value="4" checked>4</label><label style="display:inline-flex;align-items:center;gap:4px;font-size:12px;"><input type="checkbox" class="cfg-gen-bar" value="8" checked>8</label><label style="display:inline-flex;align-items:center;gap:4px;font-size:12px;"><input type="checkbox" class="cfg-gen-bar" value="16" checked>16</label><label style="display:inline-flex;align-items:center;gap:4px;font-size:12px;"><input type="checkbox" class="cfg-gen-bar" value="32" checked>32</label><label style="display:inline-flex;align-items:center;gap:4px;font-size:12px;"><input type="checkbox" class="cfg-gen-bar" value="64" checked>64</label></div></div>
<div class="card" id="synapsLiveWorkerParams" style="margin-bottom:14px;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
    <h3 style="margin:0;">Aktive Loop- &amp; Worker-Parameter (Effektiv)</h3>
    <button type="button" class="btn" id="btnRefreshWorkerParams">Neu laden</button>
  </div>
  <div id="synapsWorkerParamsGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px;font-size:12px;"></div>
</div>
</div>
<script>(async function(){const btn=document.getElementById("btnSaveExtraCfg");if(!btn)return;const byId=id=>document.getElementById(id);try{const r=await fetch("/api/config");const d=await r.json();const c=(d&&typeof d.config==="object"&&d.config)||d||{};const setNum=(id,k)=>{const el=byId(id);if(el&&c[k]!=null)el.value=c[k];};setNum("cfgSelectorPool","selector_pool_size");setNum("cfgSelectorLimit","selector_query_limit");setNum("cfgBatchIter","batch_iterations");setNum("cfgPatternBatch","pattern_batch_size");setNum("cfgKeepDecisions","keep_decisions");setNum("cfgPromoPool","promote_pool_limit");setNum("cfgPromoTopK","promote_top_k");setNum("cfgPromoMinScore","promote_min_score");if(byId("cfgPromoEnabled")&&c.promote_enabled!=null)byId("cfgPromoEnabled").checked=Boolean(c.promote_enabled);if(c.loop_duration_scale&&byId("cfgDurationScale"))byId("cfgDurationScale").value=JSON.stringify(c.loop_duration_scale);}catch(_){}btn.addEventListener("click",async()=>{let scale={};try{scale=JSON.parse(byId("cfgDurationScale").value||"{}");}catch(_){alert("Ungültiges JSON bei loop_duration_scale");return;}const payload={selector_pool_size:Number(byId("cfgSelectorPool").value||8),selector_query_limit:Number(byId("cfgSelectorLimit").value||64),batch_iterations:Number(byId("cfgBatchIter").value||24),pattern_batch_size:Number(byId("cfgPatternBatch").value||100),keep_decisions:Number(byId("cfgKeepDecisions").value||2500),promote_pool_limit:Number(byId("cfgPromoPool")?.value||100),promote_top_k:Number(byId("cfgPromoTopK")?.value??10),promote_min_score:Number(byId("cfgPromoMinScore")?.value||0),promote_enabled:Boolean(byId("cfgPromoEnabled")?.checked??true),loop_duration_scale:scale};const r=await fetch("/api/config",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});btn.textContent=r.ok?"Gespeichert":"Fehler";setTimeout(()=>btn.textContent="Extra-Config speichern",1500);});})();</script>
<div id="style-manager-panel" style="margin:10px 0;padding:12px;border:1px solid #334155;border-radius:6px;background:#0f172a;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
    <div>
      <strong style="font-size:13px;">Aktive Stil-Liste (Techno / EDM — Ansehen, Hinzufügen, Löschen)</strong>
      <span id="style-count-badge" class="muted" style="margin-left:8px;font-size:12px;"></span>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
      <input id="newStyleInput" type="text" placeholder="neuer_stil (z.B. hardgroove_techno)" onkeydown="if(event.key==='Enter'){event.preventDefault();addStyleItem();}" style="padding:5px 8px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#f8fafc;width:230px;" />
      <button type="button" onclick="addStyleItem()" style="padding:5px 10px;border-radius:4px;border:1px solid #38bdf8;background:#0284c7;color:#fff;cursor:pointer;">+ Hinzufügen</button>
      <button type="button" onclick="resetDefaultStyles()" style="padding:5px 10px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#e2e8f0;cursor:pointer;">Standard-Stile</button>
      <span id="styleManagerMsg" style="font-size:12px;color:#94a3b8;"></span>
    </div>
  </div>
  <div id="active-styles-list" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
</div>
      <div style="overflow-x:auto;">
<div style="margin-top:6px;font-size:11px;line-height:1.25;"><table>
          <thead><tr><th>ID</th><th>Name</th><th>Typ</th><th>Stil</th><th>BPM</th><th>Energy</th><th>Density</th><th>Offbeat</th><th>Span</th><th>Signatur</th></tr></thead>
          <tbody id="loopsBody"></tbody>
</table>

</div>

    </section>
    </div>

        <div id="view-config" class="subview">
    <section class="card">
      <h3>Konfiguration</h3>
      <form id="cfgForm" onsubmit="saveCfg(event)">
        <div class="cfg-stack">
          <div class="cfg-group">
            <div class="cfg-group-title">WAV-Kuration</div>
            <div class="cfg-grid">
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_keep_top" title="Maximale Anzahl behaltener Top-WAVs (0 = keine behalten). Sinnvoll: 3–30">keep_top</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe zu keep_top ein/ausblenden">?</button>
                </div>
                <input id="cfg_keep_top" type="number" name="keep_top" min="0" max="100" />
                <div class="cfg-help">Legt fest, wie viele beste WAV-Dateien behalten werden. Bei 0 werden keine WAVs gesichert.<span class="cfg-range">Bereich: 0–100 · Sinnvoll: 3–30</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_min_keep_reward" title="Mindest-Reward, ab dem WAVs behalten werden. Sinnvoll: 0.35–0.75">min_keep_reward</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe zu min_keep_reward ein/ausblenden">?</button>
                </div>
                <input id="cfg_min_keep_reward" type="number" name="min_keep_reward" min="0" max="1" step="0.01" />
                <div class="cfg-help">Filtert schwache WAV-Kandidaten heraus. Nur Ergebnisse mit Reward &ge; diesem Wert werden behalten.<span class="cfg-range">Bereich: 0.00–1.00 · Sinnvoll: 0.35–0.75</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_keep_per_role" title="0 = Top-N gesamt über alle Rollen, 1 = Top-N je Rolle. Sinnvoll: 0 oder 1">keep_per_role</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe zu keep_per_role ein/ausblenden">?</button>
                </div>
                <select id="cfg_keep_per_role" name="keep_per_role">
                  <option value="0">0 (gesamt)</option>
                  <option value="1">1 (pro Rolle)</option>
                </select>
                <div class="cfg-help">Steuert, ob keep_top insgesamt über alle Rollen gilt oder getrennt pro Rolle (bass, dub_chord, melody, perc).<span class="cfg-range">Werte: 0 (gesamt) oder 1 (pro Rolle)</span></div>
              </div>
            </div>
            <div class="cfg-grid" style="margin-top:10px;">
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_seed_mode" title="Wie Seeds pro Iteration erzeugt werden">seed_mode</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe zu seed_mode ein/ausblenden">?</button>
                </div>
                <select id="cfg_seed_mode" name="seed_mode">
                  <option value="random">random (jedes Mal neu)</option>
                  <option value="salt_step">salt_step (Zeit-Salt + Schritt)</option>
                  <option value="seq">seq (fest ab base_seed)</option>
                </select>
                <div class="cfg-help">Steuert die Seed-Erzeugung pro Schritt: random erzeugt frische Zufalls-Seeds, salt_step variiert per Zeit-Offset, seq läuft sequenziell.<span class="cfg-range">Werte: random, salt_step, seq</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_selection_mode" title="Wie WAVs für top_wavs ausgewählt werden">selection_mode</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe zu selection_mode ein/ausblenden">?</button>
                </div>
                <select id="cfg_selection_mode" name="selection_mode">
                  <option value="diverse">diverse (bunter Mix)</option>
                  <option value="random">random (zufällig über Schwelle)</option>
                  <option value="top_reward">top_reward (nur höchster Score)</option>
                </select>
                <div class="cfg-help">Steuert die Auswahl für data/top_wavs: diverse mischt Rollen und Varianten, random wählt zufällig, top_reward sortiert strikt nach Reward.<span class="cfg-range">Werte: diverse, random, top_reward</span></div>
              </div>
            </div>
          </div>

          <div class="cfg-group" style="margin-top:10px;">
            <div class="cfg-group-title">Loop-Selektor (Kurator &rarr; WAV-Generator)</div>
            <div class="cfg-grid">
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_loop_selector_enabled" title="Aktiviert die Übernahme kuratierter Loops in die WAV-Synthese">loop_selector_enabled</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe ein/ausblenden">?</button>
                </div>
                <select id="cfg_loop_selector_enabled" name="loop_selector_enabled">
                  <option value="0">0 (aus — nur Kandidaten-Pattern)</option>
                  <option value="1">1 (an — kuratierte Loops nutzen)</option>
                </select>
                <div class="cfg-help">Schaltet den Loop-Selektor vor render_offline.py ein oder aus.<span class="cfg-range">Werte: 0 oder 1</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_trim_trailing_silence_enabled" title="Kürzt End-Stille nach dem Beat-Raster im Self-Play-Worker">trim_trailing_silence_enabled</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe ein/ausblenden">?</button>
                </div>
                <select id="cfg_trim_trailing_silence_enabled" name="trim_trailing_silence_enabled">
                  <option value="0">0 (aus — Standard, kein Trim)</option>
                  <option value="1">1 (an — End-Stille kürzen)</option>
                </select>
                <div class="cfg-help">Schaltet trim_trailing_silence() im Learner für A/B-Tests ein.<span class="cfg-range">Werte: 0 oder 1</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_loop_selector_type" title="Loop-Typ-Filter (auto mappt die Zielrolle)">loop_selector_type</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe ein/ausblenden">?</button>
                </div>
                <select id="cfg_loop_selector_type" name="loop_selector_type">
                  <option value="auto">auto (passend zur Rolle)</option>
                  <option value="any">any (alle Typen)</option>
                  <option value="rhythm">rhythm</option>
                  <option value="bassline">bassline</option>
                  <option value="chord_stab">chord_stab</option>
                  <option value="melody">melody</option>
                </select>
                <div class="cfg-help">Filtert kuratierte Loops nach loop_type oder ordnet auto automatisch der Zielrolle zu.<span class="cfg-range">Werte: auto, any, drums, bass, chords, lead, atmo, fx</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_loop_selector_style" title="Style-Filter für kuratierte Loops">loop_selector_style</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe ein/ausblenden">?</button>
                </div>
                <input id="cfg_loop_selector_style" type="text/input" name="loop_selector_style" placeholder="all" />
                <div class="cfg-help">Filtert nach Style in der loops-Tabelle (z. B. all, deep_techno, dub_techno, minimal, space_drone).<span class="cfg-range">Standard: all</span></div>
              </div>
            </div>
            <div class="cfg-grid" style="margin-top:10px;">
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_loop_selector_min_energy" title="Mindest-energy_score für Loops">loop_selector_min_energy</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe ein/ausblenden">?</button>
                </div>
                <input id="cfg_loop_selector_min_energy" type="number" name="loop_selector_min_energy" min="0" max="1" step="0.01" />
                <div class="cfg-help">Nur Loops mit energy_score ab diesem Schwellwert werden berücksichtigt.<span class="cfg-range">Bereich: 0.00–1.00</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_loop_selector_bpm_tol" title="Maximale BPM-Abweichung (0 = beliebig)">loop_selector_bpm_tol</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe ein/ausblenden">?</button>
                </div>
                <input id="cfg_loop_selector_bpm_tol" type="number" name="loop_selector_bpm_tol" min="0" max="120" step="0.5" />
                <div class="cfg-help">Begrenzt die Abweichung zwischen Loop-BPM und Projekt-BPM (0 = keine Begrenzung).<span class="cfg-range">Bereich: 0–120 BPM</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_loop_selector_mode" title="Auswahlmodus aus den gefilterten Loops">loop_selector_mode</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe ein/ausblenden">?</button>
                </div>
                <select id="cfg_loop_selector_mode" name="loop_selector_mode">
                  <option value="top_energy">top_energy (höchster Score)</option>
                  <option value="newest">newest (neuester Loop)</option>
                  <option value="random">random (zufällig)</option>
                </select>
                <div class="cfg-help">Legt fest, wie aus den passenden Loops der finale Kandidat gewählt wird.<span class="cfg-range">Werte: top_energy, newest, random</span></div>
              </div>
            </div>
          </div>

          

          <div class="cfg-group">
            <div class="cfg-group-title">Modul-Quarantäne &amp; Exploration</div>
            <div class="cfg-grid">
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_quarantine_threshold" title="Fehleranzahl bis zur Quarantäne eines Moduls. Sinnvoll: 2–5">quarantine_threshold</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe zu quarantine_threshold ein/ausblenden">?</button>
                </div>
                <input id="cfg_quarantine_threshold" type="number" name="quarantine_threshold" min="1" max="50" />
                <div class="cfg-help">Nach wie vielen fehlgeschlagenen oder fehlerhaften Runs ein DSP-Modul vorübergehend in Quarantäne geht.<span class="cfg-range">Bereich: 1–50 · Sinnvoll: 2–5</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_quarantine_cooldown_sec" title="Quarantäne-Sperrdauer in Sekunden. Sinnvoll: 300–1800">quarantine_cooldown_sec</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe zu quarantine_cooldown_sec ein/ausblenden">?</button>
                </div>
                <input id="cfg_quarantine_cooldown_sec" type="number" name="quarantine_cooldown_sec" min="10" max="7200" step="10" />
                <div class="cfg-help">Zeit in Sekunden, bevor ein in Quarantäne geschicktes Modul erneut für Tests freigegeben wird.<span class="cfg-range">Bereich: 10–7200 · Sinnvoll: 300–1800</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_exploration_weight" title="Explorationsgewicht für neue/seltenere Varianten. Sinnvoll: 0.80–2.00">exploration_weight</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe zu exploration_weight ein/ausblenden">?</button>
                </div>
                <input id="cfg_exploration_weight" type="number" name="exploration_weight" min="0" max="5" step="0.05" />
                <div class="cfg-help">Höhere Werte fördern das Ausprobieren neuer Kombinationen; niedrigere Werte setzen stärker auf bekannte Top-Treffer.<span class="cfg-range">Bereich: 0.00–5.00 · Sinnvoll: 0.80–2.00</span></div>
              </div>
              <div class="cfg-field">
                <div class="cfg-label-row">
                  <label for="cfg_new_module_bonus" title="Bonus für noch wenig getestete DSP-Module. Sinnvoll: 1.0–4.0">new_module_bonus</label>
                  <button type="button" class="cfg-hint-btn" onclick="toggleCfgHelp(this)" title="Hilfe zu new_module_bonus ein/ausblenden">?</button>
                </div>
                <input id="cfg_new_module_bonus" type="number" name="new_module_bonus" min="0" max="10" step="0.1" />
                <div class="cfg-help">Zusätzlicher Auswahl-Bonus für neue oder selten genutzte Module, damit sie fair evaluiert werden.<span class="cfg-range">Bereich: 0.0–10.0 · Sinnvoll: 1.0–4.0</span></div>
              </div>
            </div>
          </div>
        </div>
        <div class="cfg-actions">
          <button class="primary" type="submit">Speichern</button>
          <button type="button" onclick="toggleAllCfgHelp()">Alle Hilfen ein/aus</button>
        </div>
      </form>
      
    </section>

    <section class="card" id="workerControl" style="margin-top:14px;">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;justify-content:space-between;">
        <div>
          <strong>Self-Play / WAV-Worker (synapsbrain-worker.service):</strong>
          <span id="wkBadge" style="padding:2px 8px;border-radius:4px;background:#333;margin-left:6px;">lade...</span>
          <span id="wkMeta" style="opacity:0.75;font-size:0.9em;margin-left:8px;"></span>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
          <button type="button" onclick="wkControl('stop', 'self_play')">Pause (Stop)</button>
          <button type="button" onclick="wkControl('start', 'self_play')">Start</button>
          <button type="button" onclick="wkControl('restart', 'self_play')">Restart</button>
          <label style="margin-left:8px;font-size:0.9em;">Batch Iters:
            <input id="wkBatchIters" type="number" min="1" max="200" value="24" style="width:64px;padding:2px 4px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
          </label>
          <label style="font-size:0.9em;">Sleep (s):
            <input id="wkSleepSec" type="number" min="0.2" max="60" step="0.5" value="1" style="width:62px;padding:2px 4px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
          </label>
          <label style="font-size:0.9em;">Keep Top:
            <input id="wkKeepTop" type="number" min="0" max="5000" value="100" style="width:68px;padding:2px 4px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
          </label>
          <label style="font-size:0.9em;">Min Reward:
            <input id="wkMinReward" type="number" min="0" max="10" step="0.05" value="0.75" style="width:68px;padding:2px 4px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
          </label>
          <button type="button" onclick="wkSaveWavTuning()">Werte speichern</button>
          <button type="button" class="primary" onclick="wkRunBatch()">Run Batch</button>
        </div>
      </div>
      <div id="wkBatchState" style="margin-top:8px;font-size:0.9em;opacity:0.9;"></div>
      <pre id="wkLogs" style="box-sizing:border-box;width:100%;max-width:100%;margin-top:8px;max-height:220px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;background:#101216;padding:8px;border-radius:6px;font-size:12px;line-height:1.35;"></pre>
    </section>
</div>
<div id="view-modules" class="subview">
<section class="card" id="modLoopSelectorCard" style="margin-bottom:10px;padding:10px 12px;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;">
          <h3 style="margin:0;font-size:14px;">Loop-Selektor (Kurator &rarr; WAV-Generator)</h3>
          <span id="modLsStatus" class="muted" style="font-size:12px;"></span>
        </div>
        <button type="button" class="primary" onclick="modSaveLoopSelector()">Loop-Selektor speichern</button>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end;">
        <label style="font-size:12px;display:flex;flex-direction:column;gap:3px;">Aktiv
          <select id="mod_ls_enabled" style="padding:4px 6px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
            <option value="0">0 (aus)</option>
            <option value="1">1 (an)</option>
          </select>
        </label>
        <label style="font-size:12px;display:flex;flex-direction:column;gap:3px;">Loop-Typ
          <select id="mod_ls_type" style="padding:4px 6px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
            <option value="auto">auto</option>
            <option value="any">any</option>
            <option value="rhythm">rhythm</option>
            <option value="bassline">bassline</option>
            <option value="chord_stab">chord_stab</option>
            <option value="melody">melody</option>
          </select>
        </label>
        <label style="font-size:12px;display:flex;flex-direction:column;gap:3px;">Style
          <input id="mod_ls_style" type="text/input" placeholder="deep_techno" style="width:140px;padding:4px 6px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;" />
        </label>
        <label style="font-size:12px;display:flex;flex-direction:column;gap:3px;">Min Energy
          <input id="mod_ls_min_energy" type="number" min="0" max="1" step="0.01" style="width:82px;padding:4px 6px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;" />
        </label>
        <label style="font-size:12px;display:flex;flex-direction:column;gap:3px;">BPM-Tol
          <input id="mod_ls_bpm_tol" type="number" min="0" max="120" step="0.5" style="width:82px;padding:4px 6px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;" />
        </label>
        <label style="font-size:12px;display:flex;flex-direction:column;gap:3px;">Modus
          <select id="mod_ls_mode" style="padding:4px 6px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
            <option value="top_energy">top_energy</option>
            <option value="weighted_random">weighted_random</option>
          </select>
        </label>
      </div>
    </section>
<section class="card" id="wavBrowserCard" style="margin-bottom:10px;padding:10px 12px;">
      <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;flex:1;min-width:280px;">
          <h3 style="margin:0;font-size:14px;white-space:nowrap;">WAV-Player &amp; Browser</h3>
          <span id="wavCountBadge" class="pill" style="font-size:11px;">0 WAVs</span>
          <button id="wavPrevBtn" type="button" onclick="playAdjacentWav(-1)" title="Vorherige WAV" style="padding:3px 8px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#f8fafc;cursor:pointer;font-size:12px;">⏮ Prev</button>
          <button id="wavNextBtn" type="button" onclick="playAdjacentWav(1)" title="Nächste WAV" style="padding:3px 8px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#f8fafc;cursor:pointer;font-size:12px;">Next ⏭</button>
          <button id="wavLoopBtn" type="button" onclick="toggleWavLoop()" title="Loop umschalten" style="padding:3px 8px;border-radius:4px;border:1px solid #475569;background:#0f172a;color:#cbd5e1;cursor:pointer;font-size:12px;">Loop: Aus</button>
          <button id="wavStopBtn" type="button" onclick="stopWavPlayback()" style="padding:3px 9px;border-radius:4px;border:1px solid #64748b;background:#1e293b;color:#f8fafc;cursor:pointer;font-size:12px;">Stop</button>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
          <input id="wavFilterInput" type="text" placeholder="Suche: kick, bass, top_, r0.8..." oninput="renderWavBrowser()" style="padding:4px 8px;border-radius:4px;border:1px solid #475569;background:#0f172a;color:#f8fafc;width:185px;font-size:12px;" />
          <select id="wavSortSelect" onchange="renderWavBrowser()" style="padding:4px 7px;border-radius:4px;border:1px solid #475569;background:#0f172a;color:#f8fafc;font-size:12px;">
            <option value="newest">Neueste zuerst</option>
            <option value="reward_desc">Reward ↓</option>
            <option value="size_desc">Größe ↓</option>
            <option value="name_asc">Name A-Z</option>
            <option value="name_desc">Name Z-A</option>
          </select>
          <button type="button" onclick="refreshPlayableWavs(true)" style="padding:4px 9px;border-radius:4px;border:1px solid #38bdf8;background:#0284c7;color:#fff;cursor:pointer;font-size:12px;">Aktualisieren</button>
        </div>
      </div>
      <div id="synapsCustomPlayer" style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:7px 10px;margin-bottom:8px;background:#09101d;border:1px solid #1e293b;border-radius:6px;">
        <button id="spPlayBtn" type="button" onclick="spTogglePlay()" style="padding:4px 11px;border-radius:4px;border:1px solid #38bdf8;background:#0284c7;color:#fff;cursor:pointer;font-size:12px;font-weight:600;">Play</button>
        <button id="spStopBtn" type="button" onclick="spStop()" style="padding:4px 9px;border-radius:4px;border:1px solid #475569;background:#0f172a;color:#e2e8f0;cursor:pointer;font-size:12px;">Stop</button>
        <span id="nowPlayingLabel" style="font-size:12px;color:#e2e8f0;font-family:monospace;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:340px;">Keine WAV ausgewählt</span>
        <div id="spSeekBar" onclick="spSeekClick(event)" style="position:relative;flex:1;min-width:140px;height:12px;background:#1e293b;border-radius:999px;cursor:pointer;overflow:hidden;border:1px solid #334155;">
          <div id="spSeekFill" style="width:0%;height:100%;background:linear-gradient(90deg,#0284c7,#38bdf8);transition:width 60ms linear;"></div>
        </div>
        <span id="spTimeLabel" style="font-size:11px;color:#94a3b8;font-family:monospace;white-space:nowrap;">00:00 / 00:00</span>
        <label style="display:flex;align-items:center;gap:4px;font-size:11px;color:#94a3b8;white-space:nowrap;">
          Vol
          <input id="spVolSlider" type="range" min="0" max="1" step="0.02" value="0.85" oninput="spSetVol(this.value)" style="width:68px;cursor:pointer;" />
        </label>
      </div>
      <div style="overflow-x:auto;max-height:320px;overflow-y:auto;border:1px solid #1e293b;border-radius:6px;font-size:12px;">
        <table style="width:100%;border-collapse:collapse;font-size:12px;">
          <thead>
            <tr style="position:sticky;top:0;background:#0f172a;z-index:1;">
              <th style="text-align:left;padding:5px 8px;">Aktion</th>
              <th style="text-align:left;padding:5px 8px;">Datei</th>
              <th style="text-align:left;padding:5px 8px;">Rolle</th>
              <th style="text-align:right;padding:5px 8px;">Reward</th>
              <th style="text-align:right;padding:5px 8px;">Größe</th>
              <th style="text-align:left;padding:5px 8px;">Ordner / Pfad</th>
            </tr>
          </thead>
          <tbody id="wavBrowserBody"></tbody>
        </table>
      </div>
    </section>

    <section class="two-col">
      <div class="card">
        <h3>Stil-, Feeling- &amp; Charakter-Tags</h3>
        <div id="tagsBox"></div>
      </div>
      <div class="card">
        <h3>Quarantäne &amp; Modul-Health</h3>
        <div id="quarantineBox"></div>
      </div>
    </section>

    

    </div>

    

    

    

        
<script>
async function loadCurationStatus() {
  try {
    const r = await fetch('/api/loops/curation');
    if (!r.ok) return;
    const d = await r.json();
    const lr = (d && d.last_run) || {};
    const elR = document.getElementById('cur-reanalyzed');
    const elD = document.getElementById('cur-deduped');
    const elP = document.getElementById('cur-pruned');
    const elG = document.getElementById('cur-generated');
    const elT = document.getElementById('cur-ts');
    if (elR) elR.textContent = lr.reanalyzed ?? 0;
    if (elD) elD.textContent = lr.deduped ?? 0;
    if (elP) elP.textContent = lr.pruned ?? 0;
    if (elG) elG.textContent = lr.generated ?? 0;
    if (elT) elT.textContent = lr.ts ? new Date(lr.ts * 1000).toLocaleString() : 'noch keiner';
  } catch (e) {
    console.error('loadCurationStatus error:', e);
  }
}
async function triggerLoopCuration() {
  const btn = document.getElementById('btn-curate-loops');
  const fb = document.getElementById('curate-feedback');
  if (btn) btn.disabled = true;
  if (fb) fb.textContent = 'Kuratiere...';
  try {
    const r = await fetch('/api/loops/curate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({max_generated_per_cycle: Number(document.getElementById('curMaxGen')?.value || 6),min_per_bucket: Number(document.getElementById('curMinBucket')?.value || 3),prune_low_energy_below: Number(document.getElementById('curPruneEnergy')?.value || 0.08)})
    });
    const d = await r.json();
    await loadCurationStatus();
    if (typeof loadLoops === 'function') {
      await loadLoops();
    }
    if (fb) fb.textContent = r.ok ? 'Erledigt' : (d.error || 'Fehler');
  } catch (e) {
    if (fb) fb.textContent = 'Fehler beim Kuratieren';
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function refreshStylesList() {
  try {
    const res = await fetch('/api/styles', { cache: 'no-store' });
    if (!res.ok) return;
    const d = await res.json();
    const list = Array.isArray(d.active_styles) ? d.active_styles : [];
    const badge = document.getElementById('style-count-badge');
    if (badge) badge.textContent = `(${list.length} aktiv)`;
    const box = document.getElementById('active-styles-list');
    if (!box) return;
    box.innerHTML = list.map(st => {
      const safe = String(st).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
      return `<span style="display:inline-flex;align-items:center;gap:6px;padding:4px 8px;border-radius:999px;border:1px solid #334155;background:#1e293b;font-size:12px;">
        <a href="javascript:void(0)" class="style-filter-chip" data-style="${safe}" style="color:#e2e8f0;text-decoration:none;">${safe}</a>
        <button type="button" title="Stil löschen" class="style-del-btn" data-style="${safe}" style="border:none;background:transparent;color:#f87171;cursor:pointer;font-weight:bold;padding:0 2px;line-height:1;">×</button>
      </span>`;
    }).join('');
  } catch (_) {}
}
function filterByStyleChip(st) {
  const inp = document.getElementById('loopFilterStyle');
  if (inp) inp.value = st;
  if (typeof refreshLoops === 'function') refreshLoops();
}
async function addStyleItem() {
  const inp = document.getElementById('newStyleInput');
  const msg = document.getElementById('styleManagerMsg');
  const raw = (inp?.value || '').trim();
  if (!raw) return;
  const r = await fetch('/api/styles', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ action: 'add', style: raw }),
  });
  const d = await r.json();
  if (r.ok) {
    if (inp) inp.value = '';
    if (msg) msg.textContent = `Stil gespeichert (${(d.active_styles || []).length} aktiv).`;
    await refreshStylesList();
  } else if (msg) {
    msg.textContent = d.error || 'Fehler beim Hinzufügen.';
  }
}
async function removeStyleItem(st) {
  const msg = document.getElementById('styleManagerMsg');
  const r = await fetch('/api/styles', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ action: 'remove', style: st }),
  });
  const d = await r.json();
  if (r.ok) {
    if (msg) msg.textContent = `"${st}" entfernt (${(d.active_styles || []).length} aktiv).`;
    await refreshStylesList();
  }
}
async function resetDefaultStyles() {
  const msg = document.getElementById('styleManagerMsg');
  const r = await fetch('/api/styles', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ action: 'reset' }),
  });
  if (r.ok) {
    if (msg) msg.textContent = 'Standard-Stile geladen.';
    await refreshStylesList();
  }
}
window.addEventListener('DOMContentLoaded', refreshStylesList);

window.addEventListener('DOMContentLoaded', loadCurationStatus);
</script>

<section class="card">
      <h3>Entdeckte .so-Module (dsp_module_registry)</span><button id="toggleSoModulesBtn" type="button" onclick="event.stopPropagation();toggleSoModules()" style="padding:3px 10px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#f8fafc;cursor:pointer;font-size:12px;">Aufklappen</button></h3>
<div id="soModulesBody" style="display:none;margin-top:10px;">
<div id="roleBulkBar" style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px;padding:8px 10px;border-radius:6px;border:1px solid #334155;background:#0f172a;">
  <input id="modFilterInput" type="text" placeholder="Modul/Rolle filtern..." oninput="filterModulesTable()" style="padding:4px 8px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#f8fafc;font-size:12px;min-width:170px;" />
  <select id="bulkRoleSelect" style="padding:4px 8px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#f8fafc;font-size:12px;">
    <option value="kick">kick</option>
    <option value="bass">bass</option>
    <option value="dub_chord">dub_chord</option>
    <option value="melody">melody</option>
    <option value="perc">perc</option>
    <option value="hat">hat</option>
    <option value="atmosphere">atmosphere</option>
    <option value="fx">fx</option>
  </select>
  <button type="button" onclick="applyBulkRole('add')" style="padding:4px 10px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#4ade80;cursor:pointer;font-size:12px;">+ Rolle zu Auswahl</button>
  <button type="button" onclick="applyBulkRole('remove')" style="padding:4px 10px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#f87171;cursor:pointer;font-size:12px;">− Rolle entfernen</button>
  <label style="display:inline-flex;gap:4px;align-items:center;font-size:12px;color:#cbd5e1;"><input id="bulkClearQ" type="checkbox" /> Quarantäne lösen</label>
  <button type="button" onclick="applyBulkResetDiscovered()" style="padding:4px 10px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#f8fafc;cursor:pointer;font-size:12px;">Manifest-Reset (Auswahl/Alle)</button>
  <span id="roleBulkStatus" style="font-size:12px;color:#94a3b8;"></span>
</div>
<table>
        <thead><tr><th><input id="modSelectAll" type="checkbox" onchange="toggleAllModChecks(this.checked)" /></th><th>Modul</th><th>Rollen</th><th>Runs</th><th>OK / Fail</th><th>Avg R</th><th>Best R</th><th>Status</th><th>Aktion</th></tr></thead>
        <tbody id="modulesBody"></tbody>
      </table>
</div>
</section>
  </main>

  <script>
    async function api(path, opts = {}) {
      const r = await fetch(path, opts);
      const txt = await r.text();
      if (!r.ok) {
        throw new Error(`HTTP ${r.status} für ${path}: ${txt.slice(0, 120)}`);
      }
      return txt ? JSON.parse(txt) : {};
    }


    
function stopWavPlayback() {
  const el = document.getElementById('adminAudioPlayer');
  if (el) {
    try { el.pause(); el.currentTime = 0; } catch (_) {}
  }
  const lbl = document.getElementById('nowPlayingLabel');
  if (lbl) lbl.textContent = 'Keine WAV ausgewählt';
}





function toggleSoModules(forceState) {
  const body = document.getElementById('soModulesBody');
  const btn = document.getElementById('toggleSoModulesBtn');
  if (!body) return;
  const cur = body.style.display;
  const isHidden = (cur === 'none') || (cur === '' && window.getComputedStyle(body).display === 'none');
  const nextOpen = (typeof forceState === 'boolean') ? forceState : isHidden;
  body.style.display = nextOpen ? 'block' : 'none';
  if (btn) btn.textContent = nextOpen ? 'Zuklappen' : 'Aufklappen';
}

function switchTab(tabName) {
      const valid = ['overview', 'loops', 'modules', 'config'];
      const target = valid.includes(tabName) ? tabName : 'overview';
      document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.tab === target);
      });
      const vOverview = document.getElementById('view-overview');
      const vLoops = document.getElementById('view-loops');
      const vModules = document.getElementById('view-modules');
      const vConfig = document.getElementById('view-config');
      const secTopHits = document.getElementById('topHitsBody')?.closest('section.card');
      const secPattern = document.getElementById('patternAnalyzerCard');
      const secMods = document.getElementById('modulesBody')?.closest('section.card');
      const secTagsQ = document.getElementById('tagsBox')?.closest('section.two-col');
      const secWorker = document.getElementById('workerControl');
      document.body.dataset.activeTab = target;
      const secTel = document.getElementById('tab-telemetry');

      const subMap = [
        [vOverview, target === 'overview'],
        [vLoops, target === 'loops'],
        [vModules, target === 'modules'],
        [vConfig, target === 'config'],
      ];
      for (const [el, active] of subMap) {
        if (!el) continue;
        el.classList.toggle('active', active);
        el.style.display = active ? 'block' : 'none';
      }

      if (secPattern && vLoops) {
        secPattern.style.display = target === 'loops' ? 'block' : 'none';
        if (secPattern.parentElement !== vLoops) vLoops.appendChild(secPattern);
      }
      const genCard = document.getElementById('synaps-generator-plugins-card');
      if (genCard && vLoops) {
        if (genCard.parentElement !== vLoops) vLoops.appendChild(genCard);
        genCard.style.display = target === 'loops' ? 'block' : 'none';
      }
      if (secTopHits && vModules) {
        secTopHits.style.display = target === 'modules' ? 'block' : 'none';
        if (secTopHits.parentElement !== vModules) vModules.appendChild(secTopHits);
      }
      if (secMods && vModules) {
        secMods.style.display = target === 'modules' ? 'block' : 'none';
        if (secMods.parentElement !== vModules) vModules.appendChild(secMods);
      }
      if (secTagsQ && vModules) {
        if (secTagsQ.parentElement !== vModules) vModules.appendChild(secTagsQ);
        secTagsQ.style.display = target === 'modules' ? 'grid' : 'none';
      }
      const secPatWorker = document.getElementById('patternWorkerControl');
      if (secPatWorker && vLoops) {
        secPatWorker.style.display = target === 'loops' ? 'block' : 'none';
        if (secPatWorker.parentElement !== vLoops) vLoops.appendChild(secPatWorker);
      }
      if (secWorker && vModules) {
        secWorker.style.display = target === 'modules' ? 'block' : 'none';
        if (secWorker.parentElement !== vModules) vModules.appendChild(secWorker);
      }
      if (typeof refreshWorkerUI === 'function') refreshWorkerUI();
      try { localStorage.setItem('synapsbrain_active_tab', target); } catch (_) {}
      if (target === 'loops') {
        if (typeof refreshLoops === 'function') refreshLoops();
        if (typeof loadCurationStatus === 'function') loadCurationStatus();
      } else if (target === 'modules') {
        if (typeof renderWavBrowser === 'function') renderWavBrowser(true);
        if (typeof refreshModules === 'function') refreshModules();
      } else if (target === 'config') {
        if (typeof refreshWorkerUI === 'function') refreshWorkerUI();
        if (typeof loadLogs === 'function') loadLogs();
      }
    }

    function updateOverviewSummaries(st, hits, loopsData) {
      const loopBox = document.getElementById('overviewLoopBox');
      if (loopBox && loopsData) {
        const types = (loopsData.by_type || []).map(x => `<span class="pill q-ok">${x.loop_type}: ${x.count}</span>`).join(' ');
        loopBox.innerHTML = `<div style="margin-bottom:6px;"><strong>Gesamt: ${loopsData.total_loops ?? 0} Loops</strong></div><div>${types || '-'}</div>`;
      }
      const hitsBox = document.getElementById('overviewHitsBox');
      if (hitsBox) {
        const top3 = (hits.hits || []).slice(0, 3);
        hitsBox.innerHTML = top3.length
          ? top3.map((h, i) => `<div>#${i + 1} <strong>${Number(h.reward_score ?? h.reward ?? 0).toFixed(4)}</strong> · ${h.role || '-'} · <span class="muted">${h.dsp_module || '-'}</span></div>`).join('')
          : 'Keine Treffer vorhanden.';
      }
      const modBox = document.getElementById('overviewModBox');
      if (modBox && st) {
        modBox.innerHTML = `<div>Aktiv: <strong>${st.modules_active ?? 0}</strong> / ${st.modules_total ?? 0} · Quarantäne: <strong>${st.modules_quarantined ?? 0}</strong></div><div class="muted" style="margin-top:4px;">DB ${st.db_size_mb} MB (WAL ${st.wal_size_mb} MB)</div>`;
      }
    }

    async function refreshAll() {
      try {
      const [st, cfg, tags, hits] = await Promise.all([
        api('/api/status'),
        api('/api/config'),
        api('/api/tags'),
        api('/api/top-hits?limit=20'),
      ]);

      document.getElementById('kpis').innerHTML = `
        <div class="card"><div class="muted">DB Größe / WAL</div><div class="kpi">${st.db_size_mb} / ${st.wal_size_mb} MB</div><div class="muted">Mode: ${st.journal_mode}</div></div>
        <div class="card"><div class="muted">Module Aktiv / Quarantäne</div><div class="kpi">${st.modules_active} / ${st.modules_quarantined}</div><div class="muted">Gesamt: ${st.modules_total}</div></div>
        <div class="card"><div class="muted">WAV Evaluations</div><div class="kpi">${st.wav_evaluations}</div><div class="muted">Pattern Evals: ${st.pattern_evaluations}</div></div>
        <div class="card"><div class="muted">Behaltene Top-WAVs</div><div class="kpi">${st.kept_wav_count}</div></div>
      `;

        const form = document.getElementById('cfgForm');
        if (form && cfg && typeof cfg === 'object') {
          for (const [k, v] of Object.entries(cfg)) {
            if (form.elements[k]) form.elements[k].value = v;
          }
        }

        const lsMap = {
          mod_ls_enabled: cfg.loop_selector_enabled ?? 1,
          mod_ls_type: cfg.loop_selector_type ?? 'auto',
          mod_ls_style: cfg.loop_selector_style ?? 'deep_techno',
          mod_ls_min_energy: cfg.loop_selector_min_energy ?? 0.25,
          mod_ls_bpm_tol: cfg.loop_selector_bpm_tol ?? 6.0,
          mod_ls_mode: cfg.loop_selector_mode ?? 'top_energy',
        };
        for (const [id, val] of Object.entries(lsMap)) {
          const el = document.getElementById(id);
          if (el) el.value = val;
        }


        const kwHtml = (tags.top_keywords || []).map(x => `<span class="pill">${x.tag} (${x.count})</span>`).join('');
        const taxHtml = (tags.available_taxonomy || []).map(t => `<span class="pill muted">${t}</span>`).join('');
        const tagsEl = document.getElementById('tagsBox');
        if (tagsEl) {
          tagsEl.innerHTML = `<div style="margin-bottom:10px;">${kwHtml || '<span class="muted">Noch keine Eval-Tags in DB</span>'}</div><div class="muted">Taxonomie:</div><div>${taxHtml}</div>`;
        }

        const qMods = st.quarantined_modules || [];
        const qEl = document.getElementById('quarantineBox');
        if (qEl) {
          qEl.innerHTML = qMods.length
            ? qMods.map(m => `<div style="margin-bottom:8px;"><span class="pill q-bad">${m.module_name}</span> <span class="muted">${m.last_error || ''}</span> <button onclick="releaseQuarantine('${m.module_name}')">Freigeben</button></div>`).join('')
            : '<div class="muted">Aktuell keine Module in Quarantäne.</div>';
        }

        const topHitsEl = document.getElementById('topHitsBody');
        if (topHitsEl) {
          topHitsEl.innerHTML = (hits.hits || []).map((h, idx) => {
            const rew = Number(h.reward_score ?? h.reward ?? 0).toFixed(4);
            return `<tr><td>#${idx + 1}</td><td><strong>${rew}</strong></td><td>${h.role || '-'}</td><td>${h.dsp_module || '-'}</td><td>${h.pattern_sig || '-'}</td><td class="muted">${h.kept_wav_path ? h.kept_wav_path : '<span class="muted">nicht behalten</span>'}</td></tr>`;
          }).join('') || '<tr><td colspan="6" class="muted">Noch keine WAV-Evaluations vorhanden.</td></tr>';
        }

        const modsEl = document.getElementById('modulesBody');
        if (modsEl) {
          modsEl.innerHTML = (st.modules || []).map(m => {
            const isQ = Number(m.quarantined) === 1;
            const badge = isQ ? '<span class="pill q-bad">QUARANTÄNE</span>' : '<span class="pill q-ok">AKTIV</span>';
            const relBtn = isQ ? `<button onclick="releaseQuarantine('${m.module_name}')">Lösen</button>` : '';
            const rolesArr = Array.isArray(m.roles) ? m.roles.map(x => String(x).toLowerCase()) : [];
            const rolesList = rolesArr.join(', ');
            const safeMod = String(m.module_name).replace(/'/g, "\\'");
            const safeId = encodeURIComponent(String(m.module_name));
            const allRoles = ['kick','bass','dub_chord','melody','perc','hat','atmosphere','fx'];
            const chips = allRoles.map(r => {
              const active = rolesArr.includes(r);
              return `<button type="button" data-role="${r}" onclick="toggleRoleChip('${safeId}', '${r}', this)" style="padding:1px 6px;border-radius:999px;border:1px solid ${active ? '#38bdf8' : '#475569'};background:${active ? '#0c4a6e' : '#0f172a'};color:${active ? '#e0f2fe' : '#94a3b8'};cursor:pointer;font-size:11px;">${r}</button>`;
            }).join('');
            const roleEditor = `<div style="display:flex;flex-direction:column;gap:4px;"><div style="display:flex;flex-wrap:wrap;gap:3px;">${chips}</div><div style="display:flex;gap:6px;align-items:center;"><input id="roles-input-${safeId}" type="text" value="${rolesList.replace(/"/g, '&quot;')}" placeholder="kick, bass, melody..." style="min-width:140px;padding:3px 6px;border-radius:4px;border:1px solid #475569;background:#0f172a;color:#f8fafc;font-size:12px;" /><button type="button" onclick="saveModuleRoles('${safeMod}', '${safeId}')" style="padding:3px 8px;border-radius:4px;border:1px solid #475569;background:#1e293b;color:#f8fafc;cursor:pointer;font-size:12px;">Speichern</button><span id="roles-status-${safeId}" style="font-size:11px;color:#94a3b8;"></span></div></div>`;
            const actCell = relBtn || '-';
            return `<tr data-mod="${String(m.module_name).toLowerCase()}" data-roles="${rolesList}"><td style="text-align:center;"><input class="mod-role-chk" type="checkbox" value="${String(m.module_name).replace(/"/g, '&quot;')}" /></td><td><strong>${m.module_name}</strong></td><td>${roleEditor}</td><td>${m.runs}</td><td>${m.successes} / ${m.failures}</td><td>${Number(m.avg_reward).toFixed(3)}</td><td>${Number(m.best_reward).toFixed(3)}</td><td>${badge}</td><td>${actCell}</td></tr>`;
          }).join('');
        }

        const loopsData = await api('/api/loops?limit=10').catch(() => null);
        if (typeof updateOverviewSummaries === 'function') {
          updateOverviewSummaries(st, hits, loopsData);
        }

        if (typeof loadCurationStatus === 'function') {
          await loadCurationStatus();
        }
      } catch (err) {
        console.error('refreshAll error:', err);
      }
    }

    async function saveCfg(ev) {
      ev.preventDefault();
      const form = ev.target;
      const curCfg = (typeof lastCfg === 'object' && lastCfg) ? lastCfg : {};
      const numField = (name, fallback, altElId = null) => {
        if (altElId) {
          const alt = document.getElementById(altElId);
          if (alt && alt.value !== '') return Number(alt.value);
        }
        const el = form.elements[name];
        if (el && el.value !== '') return Number(el.value);
        if (curCfg[name] !== undefined && curCfg[name] !== null) return Number(curCfg[name]);
        return fallback;
      };
      const strField = (name, fallback) => {
        const el = form.elements[name];
        if (el && el.value !== undefined && el.value !== '') return String(el.value);
        if (curCfg[name] !== undefined && curCfg[name] !== null) return String(curCfg[name]);
        return fallback;
      };
      const payload = {
        keep_top: numField('keep_top', 150),
        min_keep_reward: numField('min_keep_reward', 0.75),
        keep_per_role: numField('keep_per_role', 0),
        batch_iterations: numField('batch_iterations', 48, 'wkBatchIters'),
        loop_sleep_sec: numField('loop_sleep_sec', 0.35, 'wkSleep'),
        keep_decisions: numField('keep_decisions', 2500),
        default_profile: strField('default_profile', 'deep_techno'),
        seed_mode: strField('seed_mode', 'random'),
        selection_mode: strField('selection_mode', 'diverse'),
        loop_selector_enabled: numField('loop_selector_enabled', 0),
        trim_trailing_silence_enabled: document.getElementById("cfg_trim_trailing_silence_enabled")?.value === "1" ? 1 : 0,
        loop_selector_type: strField('loop_selector_type', 'auto'),
        loop_selector_style: strField('loop_selector_style', 'all'),
        loop_selector_min_energy: numField('loop_selector_min_energy', 0.25),
        loop_selector_bpm_tol: numField('loop_selector_bpm_tol', 0.0),
        loop_selector_mode: strField('loop_selector_mode', 'top_energy'),
        quarantine_threshold: numField('quarantine_threshold', 3),
        quarantine_cooldown_sec: numField('quarantine_cooldown_sec', 900),
        exploration_weight: numField('exploration_weight', 1.35),
        new_module_bonus: numField('new_module_bonus', 2.5),
      };
      await api('/api/config', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
      const msgEl = document.getElementById('cfgMsg');
      if (msgEl) msgEl.textContent = 'Konfiguration gespeichert.';
    }

    async function modSaveLoopSelector() {
      const payload = {
        loop_selector_enabled: Number(document.getElementById('mod_ls_enabled')?.value ?? 1),
        loop_selector_type: String(document.getElementById('mod_ls_type')?.value ?? 'auto'),
        loop_selector_style: String(document.getElementById('mod_ls_style')?.value ?? 'deep_techno').trim() || 'all',
        loop_selector_min_energy: Number(document.getElementById('mod_ls_min_energy')?.value ?? 0.25),
        loop_selector_bpm_tol: Number(document.getElementById('mod_ls_bpm_tol')?.value ?? 6.0),
        loop_selector_mode: String(document.getElementById('mod_ls_mode')?.value ?? 'top_energy'),
      };
      await api('/api/config', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      });
      for (const [k, v] of Object.entries(payload)) {
        const cfgEl = document.getElementById('cfg_' + k);
        if (cfgEl) cfgEl.value = v;
      }
      const stEl = document.getElementById('modLsStatus');
      if (stEl) stEl.textContent = 'Gespeichert (' + payload.loop_selector_style + ', BPM±' + payload.loop_selector_bpm_tol + ')';
    }



async function toggleLaneLock(bundleId, laneId, nextLocked) {
  await fetch('/api/track/automation/flags', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({bundle_id: bundleId, lane_id: laneId, locked: !!nextLocked})
  });
  if (typeof refreshLoops === 'function') await refreshLoops();
  else if (typeof loadLoops === 'function') await loadLoops();
}
async function toggleLaneMute(bundleId, laneId, nextEnabled) {
  await fetch('/api/track/automation/flags', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({bundle_id: bundleId, lane_id: laneId, enabled: !!nextEnabled})
  });
  if (typeof refreshLoops === 'function') await refreshLoops();
  else if (typeof loadLoops === 'function') await loadLoops();
}
function renderAutomationLanesHtml(row) {
  const auto = row && row.automation;
  const subs = (auto && auto.sub_tracks) || [];
  if (!subs.length) return '';
  const bid = String(auto.bundle_id || '');
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  return '<div class="auto-lanes" style="display:flex;flex-wrap:wrap;gap:4px;margin-top:4px;">' + subs.map(s => {
    const lid = String(s.lane_id || '');
    const role = esc(s.track_role || '');
    const param = esc(s.param_key || '');
    const locked = !!s.locked;
    const enabled = s.enabled !== false;
    const fb = s.latest_feedback ? `fb:${esc(s.latest_feedback.score ?? s.latest_feedback.status ?? 'ok')}` : (enabled ? 'on' : 'muted');
    return `<span style="display:inline-flex;align-items:center;gap:4px;padding:1px 6px;border-radius:6px;border:1px solid ${locked ? '#f59e0b' : '#334155'};background:#0f172a;font-size:11px;">` +
      `<span>${esc(lid)}</span><span style="color:#94a3b8;">[${role}:${param} · ${fb}]</span>` +
      `<button type="button" onclick="toggleLaneLock('${esc(bid)}','${esc(lid)}',${!locked})">${locked ? 'unlock' : 'lock'}</button>` +
      `<button type="button" onclick="toggleLaneMute('${esc(bid)}','${esc(lid)}',${!enabled})">${enabled ? 'mute' : 'unmute'}</button>` +
      `</span>`;
  }).join('') + '</div>';
}

    async function refreshLoops() {
      const ltype = encodeURIComponent(document.getElementById('loopFilterType')?.value || '');
      const style = encodeURIComponent(document.getElementById('loopFilterStyle')?.value || '');
      const data = await api(`/api/loops?loop_type=${ltype}&style=${style}&limit=40`);
      const byTypeHtml = (data.by_type || []).map(x => `<span class="pill q-ok">${x.loop_type}: ${x.count}</span>`).join('');
      const topStyleHtml = (data.top_styles || []).slice(0, 6).map(x => `<span class="pill">${x.style} (${x.count})</span>`).join('');
      const statsEl = document.getElementById('loopStatsBox');
      let linksBox = document.getElementById('loopLinksBox');
      if (!linksBox && statsEl && statsEl.parentNode) {
        linksBox = document.createElement('div');
        linksBox.id = 'loopLinksBox';
        linksBox.style.marginTop = '8px';
        statsEl.parentNode.insertBefore(linksBox, statsEl.nextSibling);
      }
      if (statsEl) {
        statsEl.innerHTML = `<div style="margin-bottom:6px;"><strong>Loops gesamt: ${data.total_loops ?? 0}</strong> &nbsp; ${byTypeHtml}</div><div class="muted">Top-Stile: ${topStyleHtml || '-'}
  
</div>`;
      }
      const bodyEl = document.getElementById('loopsBody');
      if (bodyEl) {
        const rows = data.loops || [];
        bodyEl.innerHTML = rows.length
          ? rows.map(lp => { const a = Boolean(lp.is_anchor); return `<tr><td>${lp.id}</td><td><a href="#" onclick="inspectLoopLinks(${lp.id});return false;"><strong>${lp.name}</strong></a></td><td>${lp.loop_type || '-'}</td><td>${lp.style || '-'}</td><td>${Number(lp.bpm || 0).toFixed(1)}</td><td>${lp.energy_score != null ? Number(lp.energy_score).toFixed(3) : '-'}</td><td>${lp.step_density != null ? Number(lp.step_density).toFixed(2) : '-'}</td><td>${lp.offbeat_ratio != null ? Number(lp.offbeat_ratio).toFixed(2) : '-'}</td><td>${lp.pitch_span ?? '-'}</td><td><button type="button" class="btn ${a ? 'active' : ''}" onclick="toggleLoopAnchor(${lp.id}, ${a ? 0 : 1})">${a ? 'Anchor ★' : 'Anchor ☆'}</button></td><td class="muted">${lp.pattern_sig || '-'}</td></tr>`; }).join('')
          : '<tr><td colspan="11" class="muted">Keine passenden Loops gefunden.</td></tr>';
      }
    }

    async function runPatternAnalyze(ev) {
      ev.preventDefault();
      const f = ev.target;
      const resEl = document.getElementById('patAnalyzeResult');
      try {
        const events = JSON.parse(f.events_json.value);
        const payload = {
          bpm: Number(f.bpm.value),
          bars: Number(f.bars.value),
          steps_per_bar: Number(f.steps_per_bar.value),
          role_hint: f.role_hint.value || null,
          style_hint: f.style_hint.value || null,
          name: f.name.value || undefined,
          persist: Boolean(f.persist.checked),
          events,
        };
        const out = await api('/api/loops/analyze', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload),
        });
        if (resEl) resEl.textContent = JSON.stringify(out, null, 2);
        if (out.saved) refreshLoops();
      } catch (err) {
        if (resEl) resEl.textContent = 'Fehler: ' + String(err);
      }
    }

    refreshAll();
    refreshLoops();

    async function resyncModules() {
      await api('/api/resync', { method: 'POST', body: '{}' });
      refreshAll();
    }

    async function releaseQuarantine(modName = '') {
      await api('/api/quarantine/release', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ module_name: modName || null }) });
      refreshAll();
    }

    async function saveModuleRoles(modName, safeId) {
      const inp = document.getElementById('roles-input-' + safeId);
      const stEl = document.getElementById('roles-status-' + safeId);
      if (!inp) return;
      const roles = inp.value.split(',').map(s => s.trim().toLowerCase()).filter(Boolean);
      try {
        if (stEl) stEl.textContent = '...';
        await api('/api/modules/roles', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ module_name: modName, roles }),
        });
        if (stEl) { stEl.textContent = 'OK'; stEl.style.color = '#4ade80'; }
        await refreshAll();
      } catch (err) {
        if (stEl) { stEl.textContent = 'Fehler'; stEl.style.color = '#f87171'; }
        console.error('saveModuleRoles error:', err);
      }
    }

    async function bulkModuleRoles(action, modules, extra = {}) {
      const payload = Object.assign({ action, modules }, extra);
      await api('/api/modules/roles', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      });
      await refreshAll();
    }

    function toggleRoleChip(safeId, role, btn) {
      const inp = document.getElementById('roles-input-' + safeId);
      if (!inp) return;
      const cur = inp.value.split(',').map(s => s.trim().toLowerCase()).filter(Boolean);
      const idx = cur.indexOf(role);
      if (idx >= 0) cur.splice(idx, 1); else cur.push(role);
      inp.value = cur.join(', ');
      const active = cur.includes(role);
      if (btn) {
        btn.style.borderColor = active ? '#38bdf8' : '#475569';
        btn.style.background = active ? '#0c4a6e' : '#0f172a';
        btn.style.color = active ? '#e0f2fe' : '#94a3b8';
      }
    }
    function toggleAllModChecks(checked) {
      document.querySelectorAll('#modulesBody .mod-role-chk').forEach(c => {
        const tr = c.closest('tr');
        if (!tr || tr.style.display === 'none') return;
        c.checked = checked;
      });
    }
    function filterModulesTable() {
      const q = (document.getElementById('modFilterInput')?.value || '').trim().toLowerCase();
      document.querySelectorAll('#modulesBody tr').forEach(tr => {
        const mod = tr.dataset.mod || '';
        const roles = tr.dataset.roles || '';
        tr.style.display = (!q || mod.includes(q) || roles.includes(q)) ? '' : 'none';
      });
    }
    function selectedModules() {
      return Array.from(document.querySelectorAll('#modulesBody .mod-role-chk:checked')).map(c => c.value);
    }
    async function applyBulkRole(mode) {
      const mods = selectedModules();
      const role = document.getElementById('bulkRoleSelect')?.value;
      const clearQ = Boolean(document.getElementById('bulkClearQ')?.checked);
      const st = document.getElementById('roleBulkStatus');
      if (!mods.length) { if (st) st.textContent = 'Bitte Module ankreuzen.'; return; }
      const extra = mode === 'add' ? { add_roles: [role], clear_quarantine: clearQ } : { remove_roles: [role], clear_quarantine: clearQ };
      await bulkModuleRoles('bulk', mods, extra);
      if (st) st.textContent = `${mode === 'add' ? '+' : '-'}${role} auf ${mods.length} Module angewendet.`;
    }
    async function applyBulkResetDiscovered() {
      const mods = selectedModules();
      const st = document.getElementById('roleBulkStatus');
      if (mods.length) {
        for (const m of mods) await resetDiscoveredRoles(m);
        if (st) st.textContent = `Manifest-Reset für ${mods.length} Module.`;
      } else {
        await resetDiscoveredRoles(null);
        if (st) st.textContent = 'Manifest-Reset für alle Module.';
      }
    }

    async function resetDiscoveredRoles(moduleName = null) {
      await api('/api/modules/roles', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ action: 'reset_discovered', module_name: moduleName }),
      });
      await refreshAll();
    }

    const savedTab = (() => { try { return localStorage.getItem('synapsbrain_active_tab') || 'overview'; } catch (_) { return 'overview'; } })();
    switchTab(savedTab);
    function isLoopsTabActive() {
      const vLoops = document.getElementById('view-loops');
      if (vLoops) {
        return vLoops.classList.contains('active') || vLoops.style.display === 'block';
      }
      const activeBtn = document.querySelector('.tab-btn.active');
      if (activeBtn) return activeBtn.dataset.tab === 'loops';
      return false;
    }

    function ensureGeneratorPluginsCard() {
      const vLoops = document.getElementById('view-loops');
      let card = document.getElementById('synaps-generator-plugins-card');
      if (!card) {
        card = document.createElement('section');
        card.id = 'synaps-generator-plugins-card';
        card.style.cssText = 'margin:16px 0;padding:14px 16px;border:1px solid rgba(148,163,184,0.28);border-radius:10px;background:rgba(15,23,42,0.72);display:none;';
        card.innerHTML = `
          <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:10px;">
            <div>
              <strong style="font-size:15px;">Generator-Plugins (/opt/synapsBrain/generator_plugins)</strong>
              <div style="font-size:12px;opacity:0.8;">Aktive Generator-Scripts für Kick, Bass, Melody, Dub Chord, Perc und Hi-Hat</div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;">
              <span id="synaps-plugin-status" style="font-size:12px;opacity:0.85;"></span>
              <button type="button" onclick="refreshGeneratorPlugins()" style="padding:5px 10px;cursor:pointer;">Neu laden</button>
              <button type="button" onclick="saveGeneratorPlugins()" style="padding:5px 12px;cursor:pointer;font-weight:600;">Plugins speichern</button>
            </div>
          </div>
          <div id="synaps-generator-plugins-list" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:10px;"></div>
        `;
      }
      if (vLoops && card.parentElement !== vLoops) {
        vLoops.appendChild(card);
      }
      card.style.display = isLoopsTabActive() ? 'block' : 'none';
      return card;
    }

    async function refreshGeneratorPlugins() {
      const card = ensureGeneratorPluginsCard();
      if (!isLoopsTabActive()) {
        if (card) card.style.display = 'none';
        return;
      }
      if (card) card.style.display = 'block';
      const box = document.getElementById('synaps-generator-plugins-list');
      const st = document.getElementById('synaps-plugin-status');
      if (!box) return;
      try {
        const data = await api('/api/generator-plugins');
        const list = Array.isArray(data && data.plugins) ? data.plugins : [];
        if (!list.length) {
          box.innerHTML = '<div style="font-size:12px;opacity:0.75;">Keine Generator-Plugins gefunden.</div>';
          return;
        }
        box.innerHTML = list.map(p => {
          const pid = String(p.id || p.file || '');
          const checked = p.enabled ? 'checked' : '';
          const roles = Array.isArray(p.roles) ? p.roles.join(', ') : '';
          return `
            <label style="display:flex;gap:8px;align-items:flex-start;padding:10px;border:1px solid rgba(148,163,184,0.22);border-radius:8px;background:rgba(30,41,59,0.55);cursor:pointer;">
              <input type="checkbox" class="synaps-plugin-cb" data-plugin-id="${pid}" ${checked} style="margin-top:3px;" />
              <div style="font-size:12px;line-height:1.35;">
                <div><strong>${p.name || pid}</strong> <span style="opacity:0.7;">(${p.file || pid})</span></div>
                <div style="opacity:0.85;">Rollen: <code>${roles || 'alle'}</code></div>
                <div style="opacity:0.75;margin-top:2px;">${p.description || ''}</div>
              </div>
            </label>
          `;
        }).join('');
        if (st) st.textContent = list.filter(x => x.enabled).length + '/' + list.length + ' aktiv';
      } catch (err) {
        if (st) st.textContent = 'Fehler beim Laden';
        console.error('refreshGeneratorPlugins error:', err);
      }
    }

    async function saveGeneratorPlugins() {
      const st = document.getElementById('synaps-plugin-status');
      const ids = Array.from(document.querySelectorAll('.synaps-plugin-cb'))
        .filter(el => el.checked)
        .map(el => el.getAttribute('data-plugin-id'))
        .filter(Boolean);
      try {
        if (st) st.textContent = 'Speichere...';
        await api('/api/generator-plugins', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ enabled_plugin_ids: ids }),
        });
        await refreshGeneratorPlugins();
        if (st) st.textContent = 'Gespeichert';
      } catch (err) {
        if (st) st.textContent = 'Fehler beim Speichern';
        console.error('saveGeneratorPlugins error:', err);
      }
    }

    const _origRefreshAll = refreshAll;
    refreshAll = async function() {
      await _origRefreshAll();
      await refreshGeneratorPlugins();
    };

    refreshAll();
    setInterval(refreshAll, 5000);
  </script>


<script>
async function refreshWorkerUI() {
  try {
    const res = await fetch('/api/worker/status', { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    const badge = document.getElementById('wkBadge');
    const meta = document.getElementById('wkMeta');
    const bState = document.getElementById('wkBatchState');
    const logsEl = document.getElementById('wkLogs');
    if (badge) {
      badge.textContent = `${data.active_state} (${data.sub_state})`;
      badge.style.background = data.active ? '#1e5631' : '#6e2323';
    }
    if (meta) {
      const dec = data.db && data.db.decision_rows != null ? data.db.decision_rows : '?';
      const wav = data.db && data.db.wav_evaluation_rows != null ? data.db.wav_evaluation_rows : '?';
      meta.textContent = `PID ${data.main_pid || '-'} | decisions: ${dec} | wav_evals: ${wav}`;
      const pwBadge = document.getElementById('pwBadge');
      if (pwBadge && data.db) {
        const pAct = Boolean(data.db.pattern_worker_active);
        pwBadge.textContent = pAct ? 'aktiv' : 'gestoppt';
        pwBadge.style.background = pAct ? '#1e5631' : '#6e2323';
      }
      const pwEl = document.getElementById('pwStats');
      if (pwEl && data.db) {
        const ku = data.db.pattern_kept_unused ?? 0;
        const kd = data.db.pattern_kept_used ?? 0;
        const ds = data.db.pattern_discarded ?? 0;
        pwEl.textContent = `Pool bereit (kept, ungenutzt): ${ku} | an WAV übergeben: ${kd} | verworfen: ${ds}`;
      }
    }
    if (bState && data.batch_job) {
      const bj = data.batch_job;
      const outEl = document.getElementById('batchOutputTail');
      const errEl = document.getElementById('batchErrorBox');
      if (bj.running) {
        bState.textContent = `Batch läuft gerade (${bj.iterations} Iterationen)...`;
      } else if (bj.exit_code !== null) {
        bState.textContent = `Letzter Batch (${bj.iterations} Iters): Exit ${bj.exit_code}`;
      } else {
        bState.textContent = 'Kein manueller Batch aktiv.';
      }
      if (outEl) {
        const tail = (bj.output_tail || '').trim();
        outEl.textContent = tail || (bj.running ? 'Warte auf Ausgabe...' : '(keine output_tail-Ausgabe)');
      }
      if (errEl) {
        const err = (bj.error || '').trim();
        if (err) {
          errEl.style.display = 'block';
          errEl.textContent = err;
        } else {
          errEl.style.display = 'none';
          errEl.textContent = '';
        }
      }
    }
    if (logsEl && Array.isArray(data.logs)) {
      logsEl.textContent = data.logs.join('\\n');
      logsEl.scrollTop = logsEl.scrollHeight;
    }
  } catch (e) {
    console.error('refreshWorkerUI error:', e);
    const badge = document.getElementById('wkBadge');
    if (badge) {
      badge.textContent = 'fehler';
      badge.style.background = '#6e2323';
    }
  }
}
async function wkControl(action, worker = 'self_play') {
  await fetch('/api/worker/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action, worker})
  });
  setTimeout(refreshWorkerUI, 400);
}
async function wkSaveWavTuning() {
  const payload = {
    batch_iterations: parseInt(document.getElementById('wkBatchIters')?.value || '24', 10),
    loop_sleep_sec: parseFloat(document.getElementById('wkSleepSec')?.value || '1'),
    keep_top: parseInt(document.getElementById('wkKeepTop')?.value || '100', 10),
    min_keep_reward: parseFloat(document.getElementById('wkMinReward')?.value || '0.75'),
  };
  await fetch('/api/config', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  setTimeout(refreshWorkerUI, 250);
}
async function pwApplyTuning() {
  const st = document.getElementById('pwTuningStatus');
  if (st) st.textContent = 'Wende Pattern-Worker-Werte an & starte neu...';
  const payload = {
    pattern_batch_size: parseInt(document.getElementById('pwBatchSize')?.value || '600', 10),
    pattern_interval_sec: parseFloat(document.getElementById('pwIntervalSec')?.value || '2.0'),
    restart: true,
  };
  const res = await fetch('/api/worker/pattern-tuning', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await res.json().catch(() => ({}));
  if (st) {
    st.textContent = data.ok
      ? `Aktiv: batch-size=${data.pattern_batch_size}, interval=${data.pattern_interval_sec}s`
      : `Fehler: ${data.error || 'unbekannt'}`;
  }
  setTimeout(refreshWorkerUI, 400);
}
async function wkRunBatch() {
  await wkSaveWavTuning();
  const inp = document.getElementById('wkBatchIters');
  const iterations = inp ? parseInt(inp.value, 10) : 24;
  await fetch('/api/worker/batch', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({iterations})
  });
  setTimeout(refreshWorkerUI, 300);
}
refreshWorkerUI();
setInterval(refreshWorkerUI, 4000);


let _cachedWavs = [];

function _detectWavRole(name) {
  const low = String(name || '').toLowerCase();
  for (const r of ['dub_chord', 'melody', 'bass', 'kick', 'perc', 'hat']) {
    if (low.includes(r)) return r;
  }
  return '-';
}

function _extractWavReward(name) {
  const m = String(name || '').match(/_r([0-9]+(?:\\\\.[0-9]+)?)/i);
  return m ? parseFloat(m[1]) : -1;
}


function playWavFromSelect(wavPath) {
  if (!wavPath) return;
  const sel = document.getElementById('wavQuickSelect');
  const txt = sel && sel.selectedIndex >= 0 ? sel.options[sel.selectedIndex].text : '';
  playWavPath(wavPath, txt);
}

let _activeWavPath = '';
let _renderedWavList = [];
let _wavLoopEnabled = false;

function _getFilteredSortedWavs() {
  const q = (document.getElementById('wavFilterInput')?.value || '').trim().toLowerCase();
  const sortMode = document.getElementById('wavSortSelect')?.value || 'newest';
  const rows = _cachedWavs.filter(w => {
    if (!q) return true;
    const role = _detectWavRole(w.name);
    const dbRew = Number(w.reward_score ?? w.reward);
    const rew = Number.isFinite(dbRew) ? dbRew : _extractWavReward(w.name);
    const rewStr = rew >= 0 ? rew.toFixed(3) : '';
    return String(w.name || '').toLowerCase().includes(q)
      || String(w.path || '').toLowerCase().includes(q)
      || role.includes(q)
      || rewStr.includes(q);
  });
  return rows.slice().sort((a, b) => {
    if (sortMode === 'name_asc') return String(a.name || '').localeCompare(String(b.name || ''));
    if (sortMode === 'name_desc') return String(b.name || '').localeCompare(String(a.name || ''));
    if (sortMode === 'size_desc') return Number(b.size_kb || 0) - Number(a.size_kb || 0);
    if (sortMode === 'reward_desc') return _extractWavReward(b.name) - _extractWavReward(a.name);
    return Number(b.mtime || 0) - Number(a.mtime || 0);
  });
}

let _spCtx = null;
let _spGain = null;
let _spSrcNode = null;
let _spBuffer = null;
let _spPlaying = false;
let _spStartCtxTime = 0;
let _spOffsetSec = 0;
let _spDurationSec = 0;
let _spRafId = null;

function _spFmtTime(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const r = Math.floor(s % 60);
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}


function _spFindLoopBounds(buf) {
  const dur = buf ? (buf.duration || 0) : 0;
  if (!buf || dur <= 0.15) return { start: 0, end: dur };
  const sr = buf.sampleRate || 44100;
  const chs = buf.numberOfChannels || 1;
  const len = buf.length || 0;
  const step = Math.max(1, Math.floor(sr / 1000));
  const thresh = 0.0015;
  let lastActive = 0;
  for (let i = 0; i < len; i += step) {
    for (let c = 0; c < chs; c++) {
      const d = buf.getChannelData(c);
      if (Math.abs(d[i]) > thresh) {
        lastActive = i;
        break;
      }
    }
  }
  if (lastActive <= 0) return { start: 0, end: dur };
  const d0 = buf.getChannelData(0);
  const maxSnap = Math.min(len - 1, lastActive + Math.floor(sr * 0.03));
  let zc = lastActive;
  for (let i = lastActive; i < maxSnap; i++) {
    if ((d0[i] <= 0 && d0[i + 1] >= 0) || (d0[i] >= 0 && d0[i + 1] <= 0)) {
      zc = i;
      break;
    }
  }
  /* synaps_kick_loop_cap */
  const nameL = String(_activeWavPath || '').toLowerCase();
  const isOneShotDrum = nameL.includes('kick') || nameL.includes('perc') || nameL.includes('hat');
  const capSec = isOneShotDrum ? 1.1 : dur;
  const endSec = Math.min(dur, capSec, Math.max(0.25, zc / sr));
  return { start: 0, end: endSec };
}

function _spEnsureCtx() {
  if (!_spCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    _spCtx = new Ctx();
    _spGain = _spCtx.createGain();
    const volEl = document.getElementById('spVolSlider');
    _spGain.gain.value = volEl ? Number(volEl.value || 0.85) : 0.85;
    _spGain.connect(_spCtx.destination);
  }
  if (_spCtx.state === 'suspended') {
    _spCtx.resume().catch(() => {});
  }
}

function _spCurrentPos() {
  if (!_spBuffer) return 0;
  if (!_spPlaying || !_spCtx) return Math.min(_spOffsetSec, _spDurationSec);
  const elapsed = Math.max(0, _spCtx.currentTime - _spStartCtxTime);
  if (_wavLoopEnabled && _spDurationSec > 0) {
    const b = _spFindLoopBounds(_spBuffer);
    const loopLen = Math.max(0.12, (b.end || _spDurationSec) - (b.start || 0));
    return (b.start || 0) + (((_spOffsetSec - (b.start || 0)) + elapsed) % loopLen);
  }
  return Math.min(_spDurationSec, _spOffsetSec + elapsed);
}

function _spUpdateUi() {
  const pos = _spCurrentPos();
  const dur = _spDurationSec || 0;
  const pct = dur > 0 ? Math.min(100, Math.max(0, (pos / dur) * 100)) : 0;
  const fill = document.getElementById('spSeekFill');
  const tLbl = document.getElementById('spTimeLabel');
  const pBtn = document.getElementById('spPlayBtn');
  if (fill) fill.style.width = `${pct.toFixed(2)}%`;
  if (tLbl) tLbl.textContent = `${_spFmtTime(pos)} / ${_spFmtTime(dur)}`;
  if (pBtn) pBtn.textContent = _spPlaying ? 'Pause' : 'Play';
}

function _spTick() {
  if (!_spPlaying) return;
  const pos = _spCurrentPos();
  if (!_wavLoopEnabled && _spDurationSec > 0 && pos >= _spDurationSec - 0.015) {
    _spStopNodeOnly();
    _spPlaying = false;
    _spOffsetSec = 0;
    _spUpdateUi();
    playAdjacentWav(1);
    return;
  }
  _spUpdateUi();
  _spRafId = requestAnimationFrame(_spTick);
}

function _spStopNodeOnly() {
  if (_spRafId) {
    cancelAnimationFrame(_spRafId);
    _spRafId = null;
  }
  if (_spSrcNode) {
    try { _spSrcNode.onended = null; } catch (_) {}
    try { _spSrcNode.stop(); } catch (_) {}
    try { _spSrcNode.disconnect(); } catch (_) {}
    _spSrcNode = null;
  }
}

function _spStartAt(offsetSec) {
  if (!_spBuffer) return;
  _spEnsureCtx();
  _spStopNodeOnly();
  const safeOff = Math.max(0, Math.min(offsetSec || 0, Math.max(0, (_spBuffer.duration || 0) - 0.02)));
  const srcNode = _spCtx.createBufferSource();
  srcNode.buffer = _spBuffer;
  const loopBounds = _spFindLoopBounds(_spBuffer);
  srcNode.loop = Boolean(_wavLoopEnabled);
  if (_wavLoopEnabled && loopBounds.end > loopBounds.start + 0.05) {
    srcNode.loopStart = loopBounds.start;
    srcNode.loopEnd = loopBounds.end;
  }
  srcNode.connect(_spGain);
  if (_wavLoopEnabled && loopBounds.end > 0 && safeOff >= loopBounds.end) {
    srcNode.start(0, loopBounds.start);
  } else {
    srcNode.start(0, safeOff);
  }
  _spSrcNode = srcNode;
  _spOffsetSec = safeOff;
  _spStartCtxTime = _spCtx.currentTime;
  _spPlaying = true;
  _spUpdateUi();
  _spRafId = requestAnimationFrame(_spTick);
}

function spTogglePlay() {
  if (_spPlaying) {
    _spOffsetSec = _spCurrentPos();
    _spStopNodeOnly();
    _spPlaying = false;
    _spUpdateUi();
    return;
  }
  if (_spBuffer) {
    _spStartAt(_spOffsetSec);
    return;
  }
  const list = _renderedWavList.length ? _renderedWavList : _getFilteredSortedWavs();
  if (list.length && list[0].path) {
    playWavPath(list[0].path, list[0].name || '');
  }
}

function spStop() {
  _spStopNodeOnly();
  _spPlaying = false;
  _spOffsetSec = 0;
  _spUpdateUi();
}

function spSeekClick(ev) {
  if (!_spBuffer || !_spDurationSec) return;
  const bar = document.getElementById('spSeekBar');
  if (!bar) return;
  const rect = bar.getBoundingClientRect();
  const ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / Math.max(1, rect.width)));
  const targetSec = ratio * _spDurationSec;
  if (_spPlaying) {
    _spStartAt(targetSec);
  } else {
    _spOffsetSec = targetSec;
    _spUpdateUi();
  }
}

function spSetVol(val) {
  const v = Math.min(1, Math.max(0, Number(val)));
  if (_spGain && _spCtx) {
    _spGain.gain.setValueAtTime(v, _spCtx.currentTime);
  }
}

function toggleWavLoop() {
  _wavLoopEnabled = !_wavLoopEnabled;
  if (_spSrcNode) {
    _spSrcNode.loop = Boolean(_wavLoopEnabled);
  }
  const btn = document.getElementById('wavLoopBtn');
  if (btn) {
    btn.textContent = _wavLoopEnabled ? 'Loop: An' : 'Loop: Aus';
    btn.style.borderColor = _wavLoopEnabled ? '#38bdf8' : '#475569';
    btn.style.background = _wavLoopEnabled ? '#0369a1' : '#0f172a';
  }
}

function playAdjacentWav(delta) {
  const list = _renderedWavList.length ? _renderedWavList : _getFilteredSortedWavs();
  if (!list.length) return;
  const idx = list.findIndex(w => String(w.path || '') === _activeWavPath);
  const nextIdx = idx < 0 ? 0 : (idx + delta + list.length) % list.length;
  const target = list[nextIdx];
  if (target && target.path) playWavPath(target.path, target.name || '');
}

async function playWavPath(wavPath, titleText = '') {
  const lbl = document.getElementById('nowPlayingLabel');
  if (!wavPath) return;
  _activeWavPath = String(wavPath);
  const fname = String(wavPath).split('/').pop() || wavPath;
  if (lbl) lbl.textContent = `Lade: ${titleText || fname}`;
  renderWavBrowser();
  try {
    _spEnsureCtx();
    const url = `/api/wav?path=${encodeURIComponent(wavPath)}&_t=${Date.now()}`;
    const res = await fetch(url, { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const arrBuf = await res.arrayBuffer();
    const decoded = await _spCtx.decodeAudioData(arrBuf.slice(0));
    if (_activeWavPath !== String(wavPath)) return;
    _spBuffer = decoded;
    _spDurationSec = decoded.duration || 0;
    if (lbl) lbl.textContent = titleText || fname;
    _spStartAt(0);
  } catch (err) {
    spStop();
    _spBuffer = null;
    _spDurationSec = 0;
    _spUpdateUi();
    if (lbl) lbl.textContent = `Fehler: ${fname}`;
  }
}

function renderWavBrowser() {
  const tbody = document.getElementById('wavBrowserBody');
  if (!tbody) return;
  const rows = _getFilteredSortedWavs();
  _renderedWavList = rows;

  const badge = document.getElementById('wavCountBadge');
  if (badge) badge.textContent = `${rows.length} / ${_cachedWavs.length} WAVs`;

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted" style="padding:10px;">Keine passenden WAV-Dateien gefunden.</td></tr>';
    return;
  }

  tbody.innerHTML = rows.map(w => {
    const p = String(w.path || '');
    const n = String(w.name || '');
    const role = _detectWavRole(n);
    const dbRew = Number(w.reward_score ?? w.reward);
    const rewVal = Number.isFinite(dbRew) ? dbRew : _extractWavReward(n);
    const rewTxt = rewVal >= 0 ? rewVal.toFixed(3) : '-';
    const sz = Number(w.size_kb || 0).toFixed(1);
    const isCur = p === _activeWavPath;
    const safeP = p.replace(/'/g, "\\'");
    const safeN = n.replace(/'/g, "\\'");
    const rowBg = isCur ? 'background:#0c2d48;' : '';
    const btnTxt = isCur ? '▶ Aktiv' : 'Play';
    const btnBg = isCur ? '#0284c7' : '#1e293b';
    return `<tr style="border-bottom:1px solid #1e293b;${rowBg}">
      <td style="padding:3px 8px;white-space:nowrap;"><button type="button" onclick="playWavPath('${safeP}', '${safeN}')" style="padding:2px 8px;border-radius:3px;border:1px solid #475569;background:${btnBg};color:#f8fafc;cursor:pointer;font-size:11px;">${btnTxt}</button></td>
      <td style="padding:3px 8px;font-family:monospace;font-size:11px;word-break:break-all;">${n}</td>
      <td style="padding:3px 8px;font-size:11px;"><span class="pill">${role}</span></td>
      <td style="padding:3px 8px;font-size:11px;text-align:right;font-family:monospace;">${rewTxt}</td>
      <td style="padding:3px 8px;font-size:11px;text-align:right;white-space:nowrap;">${sz} KB</td>
      <td style="padding:3px 8px;font-size:10px;word-break:break-all;" class="muted">${p}</td>
    </tr>`;
  }).join('');
}

async function refreshPlayableWavs(forceRender = false) {
  try {
    const res = await fetch('/api/wavs?limit=1000', { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    _cachedWavs = Array.isArray(data.wavs) ? data.wavs : [];
    const sel = document.getElementById('wavQuickSelect');
    if (sel) {
      const prev = sel.value;
      const opts = ['<option value="">-- WAV wählen --</option>'];
      for (const w of _cachedWavs) {
        opts.push(`<option value="${w.path}">${w.name} (${w.size_kb} KB)</option>`);
      }
      sel.innerHTML = opts.join('');
      if (prev) sel.value = prev;
    }
    const activeFilter = (document.getElementById('wavFilterInput')?.value || '').trim();
    const isPlaying = Boolean(_spPlaying);
    if (forceRender || (!activeFilter && !isPlaying) || !document.getElementById('wavBrowserBody')?.children.length) {
      renderWavBrowser();
    }
  } catch (_) {}
}


refreshPlayableWavs(true);
</script>


<script>
window.toggleCfgHelp = function(btn) {
  const field = btn && btn.closest('.cfg-field');
  if (field) field.classList.toggle('is-open');
};
window.toggleAllCfgHelp = function() {
  const view = document.getElementById('view-config');
  if (!view) return;
  const willShow = !view.classList.contains('show-all-help');
  view.classList.toggle('show-all-help', willShow);
  if (!willShow) {
    view.querySelectorAll('.cfg-field.is-open').forEach((el) => el.classList.remove('is-open'));
  }
};
</script>




<script>

(function() {
  function applyTabScope() {
    const activeBtn = document.querySelector('.tab-btn.active');
    const tab = activeBtn?.dataset?.tab || 'overview';
    const pat = document.getElementById('patternAnalyzerCard');
    const vLoops = document.getElementById('view-loops');
    if (pat) {
      if (tab === 'loops') {
        if (vLoops && pat.parentElement !== vLoops) vLoops.appendChild(pat);
        pat.style.display = 'block';
      } else {
        pat.style.display = 'none';
      }
    }
    document.querySelectorAll('span, button, a, div').forEach(el => {
      if (el.children.length === 0 && /^role_[a-z0-9_]+(\\s*\\(\\d+\\))?$/i.test((el.textContent || '').trim())) {
        el.style.borderColor = '#38bdf8';
        el.style.opacity = '0.85';
      }
    });
  }

  function ensureActiveTabVisible() {
    const activeBtn = document.querySelector('.tab-btn.active');
    const cur = activeBtn?.dataset?.tab || localStorage.getItem('synapsbrain_active_tab') || 'overview';
    if (typeof window.switchTab === 'function') {
      window.switchTab(cur);
    }
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', ensureActiveTabVisible);
  } else {
    ensureActiveTabVisible();
  }
})();
</script>
<script>

async function loadScenariosEditor() {
  const body = document.getElementById('scenariosEditorBody');
  if (!body) return;
  const data = await api('/api/scenarios');
  renderScenariosTable(data.scenarios || []);
}
function renderScenariosTable(list) {
  const body = document.getElementById('scenariosEditorBody');
  if (!body) return;
  body.innerHTML = list.map((s, idx) => `
    <tr data-scen-row style="border-bottom:1px solid #1e293b;">
      <td style="padding:4px;"><input class="scen-order" type="number" value="${s.sort_order ?? (idx + 1)}" style="width:58px;"></td>
      <td style="padding:4px;"><input class="scen-task" type="text" value="${escapeHtml(s.task || '')}" style="width:110px;"></td>
      <td style="padding:4px;"><input class="scen-role" type="text" value="${escapeHtml(s.role || '')}" style="width:105px;"></td>
      <td style="padding:4px;"><input class="scen-key" type="text" value="${escapeHtml(s.base_key || 'F')}" style="width:54px;"></td>
      <td style="padding:4px;"><input class="scen-scale" type="text" value="${escapeHtml(s.base_scale || 'minor')}" style="width:105px;"></td>
      <td style="padding:4px;"><input class="scen-profile" type="text" value="${escapeHtml(s.profile || 'hypnotic')}" style="width:105px;"></td>
      <td style="padding:4px;"><input class="scen-bpm" type="number" step="0.5" value="${s.base_bpm ?? 128.0}" style="width:72px;"></td>
      <td style="padding:4px;"><input class="scen-enabled" type="checkbox" ${s.enabled ? 'checked' : ''}></td>
      <td style="padding:4px;"><button type="button" onclick="this.closest('tr').remove()">Entfernen</button></td>
    </tr>
  `).join('');
}
function addScenarioRow() {
  const body = document.getElementById('scenariosEditorBody');
  if (!body) return;
  const nextOrder = body.querySelectorAll('tr').length + 1;
  const tr = document.createElement('tr');
  tr.setAttribute('data-scen-row', '');
  tr.style.borderBottom = '1px solid #1e293b';
  tr.innerHTML = `
    <td style="padding:4px;"><input class="scen-order" type="number" value="${nextOrder}" style="width:58px;"></td>
    <td style="padding:4px;"><input class="scen-task" type="text" value="drums" style="width:110px;"></td>
    <td style="padding:4px;"><input class="scen-role" type="text" value="perc" style="width:105px;"></td>
    <td style="padding:4px;"><input class="scen-key" type="text" value="F" style="width:54px;"></td>
    <td style="padding:4px;"><input class="scen-scale" type="text" value="minor" style="width:105px;"></td>
    <td style="padding:4px;"><input class="scen-profile" type="text" value="kinetic" style="width:105px;"></td>
    <td style="padding:4px;"><input class="scen-bpm" type="number" step="0.5" value="130.0" style="width:72px;"></td>
    <td style="padding:4px;"><input class="scen-enabled" type="checkbox" checked></td>
    <td style="padding:4px;"><button type="button" onclick="this.closest('tr').remove()">Entfernen</button></td>
  `;
  body.appendChild(tr);
}
async function saveScenariosEditor() {
  const msg = document.getElementById('scenariosEditorMsg');
  const rows = Array.from(document.querySelectorAll('#scenariosEditorBody tr[data-scen-row]'));
  const scenarios = rows.map((tr, i) => ({
    sort_order: Number(tr.querySelector('.scen-order')?.value || (i + 1)),
    task: (tr.querySelector('.scen-task')?.value || '').trim(),
    role: (tr.querySelector('.scen-role')?.value || '').trim(),
    base_key: (tr.querySelector('.scen-key')?.value || 'F').trim(),
    base_scale: (tr.querySelector('.scen-scale')?.value || 'minor').trim(),
    profile: (tr.querySelector('.scen-profile')?.value || 'hypnotic').trim(),
    base_bpm: Number(tr.querySelector('.scen-bpm')?.value || 128.0),
    enabled: Boolean(tr.querySelector('.scen-enabled')?.checked),
  }));
  const res = await api('/api/scenarios', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ scenarios }),
  });
  if (msg) {
    msg.textContent = res.ok ? `Gespeichert (${(res.scenarios || []).length} Szenarien).` : `Fehler: ${res.error || 'unbekannt'}`;
  }
  if (res.ok) renderScenariosTable(res.scenarios || []);
}
if (typeof refreshAll === 'function') {
  const _origRefreshAll = refreshAll;
  refreshAll = async function(...args) {
    await _origRefreshAll.apply(this, args);
    await loadScenariosEditor();
  };
}
loadScenariosEditor();

</script>

<section class="tab-panel subview" id="tab-telemetry">

  <div class="card">
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px;">
      <button class="btn" id="telRefreshBtn">Refresh</button>
      <button class="btn" id="telCleanupBtn">Cleanup Smoke Data</button>
      <button class="btn" id="telSeedBtn">Seed Tags from Loops</button>
      <span id="telStatus" style="font-family:monospace;opacity:.85;"></span>
    </div>
    <div id="telCounts" style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:12px;font-family:monospace;"></div>
    <div class="tel-grid">
      <div class="tel-panel">
        <label class="tel-field-label" style="margin-bottom:8px;">Profile ID
          <select id="telProfileSelect" style="width:100%;"></select>
        </label>
        <div class="tel-kpi-grid">
          <label class="tel-field-label">BPM Min <input id="telBpmMin" type="number" step="0.5"></label>
          <label class="tel-field-label">BPM Target <input id="telBpmTarget" type="number" step="0.5"></label>
          <label class="tel-field-label">BPM Max <input id="telBpmMax" type="number" step="0.5"></label>
          <label class="tel-field-label">Explore <input id="telExplore" type="number" step="0.01" min="0" max="1"></label>
          <label class="tel-field-label">Wildcard <input id="telWildcard" type="number" step="0.01" min="0" max="1"></label>
          <label class="tel-field-label" style="justify-content:end;padding-bottom:6px;">
            <span style="display:flex;align-items:center;gap:6px;color:#e2e8f0;text-transform:none;">
              <input id="telPreserve" type="checkbox"> Preserve Preset
            </span>
          </label>
        </div>
        <label class="tel-field-label">Full Profile JSON
          <textarea id="telProfileJson" rows="20" class="tel-pre" style="width:100%;"></textarea>
        </label>
        <div style="margin-top:10px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <button class="btn primary" id="telSaveProfileBtn">Save Profile + Sync TRACK</button>
          <span id="telStatus" class="muted" style="font-family:monospace;"></span>
        </div>
      </div>
      <div class="tel-panel" style="display:flex;flex-direction:column;gap:10px;">
        <div>
          <h4 style="margin:0 0 6px 0;color:#93c5fd;font-size:12px;text-transform:uppercase;letter-spacing:.04em;">Take Rollups (Top 50)</h4>
          <pre id="telRollups" class="tel-pre" style="max-height:190px;"></pre>
        </div>
        <div>
          <h4 style="margin:0 0 6px 0;color:#93c5fd;font-size:12px;text-transform:uppercase;letter-spacing:.04em;">Param Biases (EWMA)</h4>
          <pre id="telBiases" class="tel-pre" style="max-height:130px;"></pre>
        </div>
        <div>
          <h4 style="margin:0 0 6px 0;color:#93c5fd;font-size:12px;text-transform:uppercase;letter-spacing:.04em;">Recent Events</h4>
          <pre id="telEvents" class="tel-pre" style="max-height:150px;"></pre>
        </div>
      </div>
    </div>
  </div>
</section>
<script>
(function(){
  let telData = null;
  function renderProfileEditor(p){
    if(!p) return;
    const cfg = p.config || {};
    const bpm = cfg.bpm || {};
    const exp = cfg.exploration || {};
    const hp = cfg.host_policy || {};
    document.getElementById('telBpmMin').value = bpm.min ?? p.bpm_min ?? 124;
    document.getElementById('telBpmTarget').value = bpm.target ?? p.bpm_target ?? 130;
    document.getElementById('telBpmMax').value = bpm.max ?? p.bpm_max ?? 134;
    document.getElementById('telExplore').value = exp.explore_rate ?? p.explore_rate ?? 0.25;
    document.getElementById('telWildcard').value = exp.wildcard_rate ?? p.wildcard_rate ?? 0.15;
    document.getElementById('telPreserve').checked = Boolean(hp.preserve_module_preset ?? p.preserve_preset);
    document.getElementById('telProfileJson').value = JSON.stringify(cfg, null, 2);
  }
  async function loadTelemetry(){
    window.loadTelemetry = loadTelemetry;
    const res = await fetch('/api/telemetry/overview', {cache:'no-store'});
    telData = await res.json();
    const c = telData.counts || {};
    document.getElementById('telCounts').innerHTML = Object.entries(c).map(([k,v]) => `<span>${k}: <b>${v}</b></span>`).join(' · ');
    const sel = document.getElementById('telProfileSelect');
    const prev = sel.value;
    sel.innerHTML = (telData.profiles || []).map(p => `<option value="${p.profile_id}">${p.profile_id}</option>`).join('');
    if(prev && (telData.profiles || []).some(p => p.profile_id === prev)) sel.value = prev;
    const cur = (telData.profiles || []).find(p => p.profile_id === sel.value) || (telData.profiles || [])[0];
    renderProfileEditor(cur);
    document.getElementById('telRollups').textContent = JSON.stringify(telData.rollups || [], null, 2);
    document.getElementById('telBiases').textContent = JSON.stringify(telData.param_biases || [], null, 2);
    document.getElementById('telEvents').textContent = JSON.stringify(telData.events || [], null, 2);
  }
  document.getElementById('telRefreshBtn')?.addEventListener('click', loadTelemetry);
  document.getElementById('telProfileSelect')?.addEventListener('change', (e) => {
    const cur = (telData?.profiles || []).find(p => p.profile_id === e.target.value);
    renderProfileEditor(cur);
  });
  document.getElementById('telSaveProfileBtn')?.addEventListener('click', async () => {
    const cfg = JSON.parse(document.getElementById('telProfileJson').value || '{}');
    cfg.profile_id = document.getElementById('telProfileSelect').value || cfg.profile_id;
    cfg.bpm = Object.assign({}, cfg.bpm || {}, {
      min: Number(document.getElementById('telBpmMin').value),
      target: Number(document.getElementById('telBpmTarget').value),
      max: Number(document.getElementById('telBpmMax').value),
    });
    cfg.exploration = Object.assign({}, cfg.exploration || {}, {
      explore_rate: Number(document.getElementById('telExplore').value),
      wildcard_rate: Number(document.getElementById('telWildcard').value),
    });
    cfg.host_policy = Object.assign({}, cfg.host_policy || {}, {
      preserve_module_preset: document.getElementById('telPreserve').checked,
    });
    const r = await fetch('/api/telemetry/profile', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({config: cfg, sync_track_config: true})
    });
    const out = await r.json();
    document.getElementById('telStatus').textContent = JSON.stringify(out);
    await loadTelemetry();
  });
  document.getElementById('telCleanupBtn')?.addEventListener('click', async () => {
    const r = await fetch('/api/telemetry/cleanup-smoke', {
      method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'
    });
    const out = await r.json();
    document.getElementById('telStatus').textContent = JSON.stringify(out);
    await loadTelemetry();
  });
  document.getElementById('telSeedBtn')?.addEventListener('click', async () => {
    const r = await fetch('/api/telemetry/seed-tags', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
    const out = await r.json();
    document.getElementById('telStatus').textContent = JSON.stringify(out);
    await loadTelemetry();
  });
  document.querySelector('[data-tab="telemetry"]')?.addEventListener('click', loadTelemetry);
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => { loadTelemetry().catch(() => {}); }, { once: true });
  } else {
    loadTelemetry().catch(() => {});
  }
})();
</script>

<script id="synaps-ui-polish">
(function () {
  function ensureOption(sel, val, label) {
    if (!sel) return;
    const sVal = String(val);
    const exists = Array.from(sel.options).some(o => String(o.value) === sVal);
    if (!exists) {
      const opt = document.createElement("option");
      opt.value = sVal;
      opt.textContent = label || sVal;
      sel.appendChild(opt);
    }
  }

  function syncConfigSelects(cfg) {
    if (!cfg || typeof cfg !== "object") return;
    const trimSel =
      document.querySelector('select[name="trim_trailing_silence_enabled"]') ||
      document.getElementById("trim_trailing_silence_enabled") ||
      document.getElementById("cfg_trim_trailing_silence_enabled");
    if (trimSel) {
      const raw = cfg.trim_trailing_silence_enabled;
      const norm = (raw === true || raw === 1 || String(raw).toLowerCase() === "true" || String(raw) === "1")
        ? "true" : "false";
      ensureOption(trimSel, "false", "false (aus)");
      ensureOption(trimSel, "true", "true (an)");
      trimSel.value = norm;
    }

    const modeSel =
      document.querySelector('select[name="loop_selector_mode"]') ||
      document.getElementById("loop_selector_mode") ||
      document.getElementById("cfg_loop_selector_mode");
    if (modeSel && cfg.loop_selector_mode != null) {
      const mVal = String(cfg.loop_selector_mode);
      ensureOption(modeSel, mVal, mVal);
      modeSel.value = mVal;
    }
  }

  const origFetch = window.fetch;
  if (typeof origFetch === "function") {
    window.fetch = async function (...args) {
      const res = await origFetch.apply(this, args);
      try {
        const url = typeof args[0] === "string" ? args[0] : (args[0] && args[0].url) || "";
        if (url.includes("/api/config")) {
          const clone = res.clone();
          clone.json().then(d => syncConfigSelects((d && d.config) || d)).catch(() => {});
        }
      } catch (_) {}
      return res;
    };
  }

  function setupSubTabs() {
    const cfgSec = document.getElementById("tab-config");
    const telSec = document.getElementById("tab-telemetry");
    if (!cfgSec || !telSec || document.getElementById("cfgSubTabsBar")) return;

    const bar = document.createElement("div");
    bar.id = "cfgSubTabsBar";
    bar.className = "cfg-subtabs";
    bar.innerHTML =
      '<button type="button" class="btn is-active" id="subtabCfgBtn">Konfiguration</button>' +
      '<button type="button" class="btn" id="subtabTelBtn">Telemetrie &amp; Logs</button>';

    cfgSec.parentNode.insertBefore(bar, cfgSec);
    const btnCfg = document.getElementById("subtabCfgBtn");
    const btnTel = document.getElementById("subtabTelBtn");

    function show(which) {
      const isTel = which === "tel";
      cfgSec.style.display = isTel ? "none" : "";
      telSec.style.display = isTel ? "" : "none";
      btnCfg.classList.toggle("is-active", !isTel);
      btnTel.classList.toggle("is-active", isTel);
    }

    btnCfg.addEventListener("click", () => show("cfg"));
    btnTel.addEventListener("click", () => show("tel"));
    show("cfg");
  }

  window.addEventListener("DOMContentLoaded", () => {
    setupSubTabs();
    origFetch("/api/config")
      .then(r => r.json())
      .then(d => syncConfigSelects((d && d.config) || d))
      .catch(() => {});
  });
})();
</script>

<script id="synaps-loop-table-collapse">
(function () {
  const KEY = "synaps_loops_table_collapsed";
  function findLoopTableContainer() {
    const stylePanel = document.getElementById("style-manager-panel");
    const tables = Array.from(document.querySelectorAll("table"));
    for (const tbl of tables) {
      const headers = Array.from(tbl.querySelectorAll("th")).map(h => h.textContent.trim().toLowerCase());
      if (headers.includes("signatur") || (headers.includes("id") && headers.includes("energy"))) {
        let el = tbl.parentElement;
        while (el && el !== document.body) {
          if (el.tagName === "SECTION" || el.classList.contains("card")) break;
          if (stylePanel && el.parentElement === stylePanel.parentElement && el !== stylePanel) {
            return el;
          }
          el = el.parentElement;
        }
        return tbl.parentElement || tbl;
      }
    }
    return null;
  }

  function init() {
    const target = findLoopTableContainer();
    if (!target || document.getElementById("toggleLoopsTableBtn")) return;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "toggleLoopsTableBtn";
    btn.className = "btn";
    btn.style.margin = "8px 0";

    let collapsed = localStorage.getItem(KEY) !== "0";
    function apply() {
      target.style.display = collapsed ? "none" : "";
      btn.textContent = collapsed ? "Loop-Liste einblenden" : "Loop-Liste einklappen";
      localStorage.setItem(KEY, collapsed ? "1" : "0");
    }
    btn.addEventListener("click", () => {
      collapsed = !collapsed;
      apply();
    });

    target.parentNode.insertBefore(btn, target);
    apply();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
</script>


<script>
async function inspectLoopLinks(loopId) {
  const box = document.getElementById('loopLinksBox');
  if (!box) return;
  box.innerHTML = `<div class="muted">Lade Links für Loop #${loopId}…</div>`;
  const res = await fetch(`/api/loops/links?loop_id=${encodeURIComponent(loopId)}&limit=15`);
  const data = await res.json();
  const rows = data.links || [];
  if (!rows.length) {
    box.innerHTML = `<div class="muted">Keine Links für Loop #${loopId}.</div>`;
    return;
  }
  box.innerHTML = `<strong>Links für Loop #${loopId}</strong><ul>` + rows.map(l =>
    `<li><code>${l.relation}</code> · <strong>${Number(l.compat_score || 0).toFixed(3)}</strong> → #${l.dst_loop_id} ${l.dst_name || ''} ${l.dst_is_anchor ? '★' : ''}</li>`
  ).join('') + `</ul>`;
}

async function toggleLoopAnchor(id, nextVal) {
  const r = await fetch('/api/loops/anchor', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({id, is_anchor: Boolean(nextVal)})
  });
  if (r.ok) { if (typeof refreshLoops === 'function') refreshLoops(); else if (typeof loadLoops === 'function') loadLoops(); }
}
</script>


<script>
(function attachWorkerStatsAndScopedLogs() {
  let baselineLoops = null;

  function syncLogCardVisibility() {
    const card = document.getElementById('workerLogsCard');
    if (!card) return;
    const activeTab = Array.from(document.querySelectorAll('button, a, [role="tab"]'))
      .find(el => (el.textContent || '').includes('Konfiguration & Logs') && (
        el.classList.contains('active') ||
        el.getAttribute('aria-selected') === 'true' ||
        getComputedStyle(el).backgroundColor.includes('37, 99, 235') ||
        getComputedStyle(el).backgroundColor.includes('59, 130, 246')
      ));
    const cfgSection = Array.from(document.querySelectorAll('h2, h3, .card'))
      .some(el => el.id !== 'workerLogsCard' && (el.textContent || '').includes('WAV-KURATION') && el.offsetParent !== null);
    card.style.display = (activeTab || cfgSection) ? '' : 'none';
  }

  async function refreshWorkerStats() {
    const dock = document.getElementById('topWorkersDock');
    if (!dock) return;
    let bar = document.getElementById('synapsWorkerStatsBar');
    if (!bar) {
      bar = document.createElement('div');
      bar.id = 'synapsWorkerStatsBar';
      bar.style.cssText = 'grid-column:1/-1;display:flex;flex-wrap:wrap;gap:12px;padding:8px 12px;border-radius:8px;background:#0f172a;border:1px solid #334155;font-size:12px;color:#e2e8f0;';
      dock.appendChild(bar);
    }
    try {
      const res = await fetch('/api/status', { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      const total = Number(data.loops_total ?? data.db_loops ?? data.total ?? 0);
      if (baselineLoops === null && total > 0) baselineLoops = total;
      const delta = baselineLoops === null ? 0 : (total - baselineLoops);
      bar.innerHTML = `<span><strong>DB Loops:</strong> ${total}</span><span><strong>Delta (Session):</strong> ${delta >= 0 ? '+' : ''}${delta}</span><span class="muted">Logs: Tab Konfiguration &amp; Logs</span>`;
    } catch (_) {}
  }

  window.switchWorkerLog = async function(unit) {
    const out = document.getElementById('workerLogsOutput');
    if (!out) return;
    out.textContent = `Lade Logs für ${unit}…`;
    try {
      const r = await fetch(`/api/worker/logs?unit=${encodeURIComponent(unit)}&lines=80`, { cache: 'no-store' });
      if (!r.ok) {
        out.textContent = `HTTP ${r.status} beim Laden von ${unit}`;
        return;
      }
      out.textContent = await r.text();
    } catch (e) {
      out.textContent = `Fehler beim Laden: ${e}`;
    }
  };

  setInterval(() => {
    syncLogCardVisibility();
    refreshWorkerStats();
  }, 5000);
  setTimeout(() => {
    syncLogCardVisibility();
    refreshWorkerStats();
    window.switchWorkerLog('synapsbrain-pattern-worker.service');
  }, 400);
  document.addEventListener('click', () => setTimeout(syncLogCardVisibility, 80));
})();
</script>

<div class="card" id="workerLogsCard" style="margin-top:14px;">
  <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:8px;">
    <strong>Worker-Logs (separiert)</strong>
    <div style="display:flex;gap:6px;flex-wrap:wrap;">
      <button type="button" class="btn" onclick="switchWorkerLog('synapsbrain-pattern-worker.service')">Pattern-Worker</button>
      <button type="button" class="btn" onclick="switchWorkerLog('synapsbrain-worker.service')">WAV-Worker</button>
      <button type="button" class="btn" onclick="switchWorkerLog('synaps-link-worker.service')">Link-Worker</button>
    </div>
  </div>
  <pre id="workerLogsOutput" style="max-height:280px;overflow:auto;background:#0b1120;color:#cbd5e1;padding:10px;border-radius:6px;font-size:12px;">Wähle oben einen Worker-Log-Stream…</pre>
</div>


<script>
(function bindWorkerParamsReadout() {
  const keys = [
    'generator_bars', 'batch_iterations', 'pattern_batch_size', 'pattern_interval_sec',
    'loop_sleep_sec', 'keep_top', 'min_keep_reward', 'keep_per_role', 'keep_decisions',
    'promote_enabled', 'promote_pool_limit', 'promote_top_k', 'promote_min_score',
    'prune_low_energy_below', 'max_generated_per_cycle', 'min_per_bucket',
    'selector_pool_size', 'selector_query_limit', 'loop_selector_enabled',
    'loop_selector_type', 'loop_selector_style', 'loop_selector_min_energy',
    'loop_selector_bpm_tol', 'loop_selector_mode', 'trim_trailing_silence_enabled'
  ];

  async function renderWorkerParamsGrid() {
    const grid = document.getElementById('synapsWorkerParamsGrid');
    if (!grid) return;
    let cfg = null;
    for (const url of ['/api/config', '/api/admin/config', '/api/status']) {
      try {
        const r = await fetch(url, { cache: 'no-store' });
        if (!r.ok) continue;
        const raw = await r.json();
        cfg = raw.config || raw.admin_config || raw;
        if (cfg && typeof cfg === 'object') break;
      } catch (_) {}
    }
    if (!cfg) {
      grid.innerHTML = '<span style="color:#94a3b8;">Keine Config-Daten erreichbar.</span>';
      return;
    }
    grid.innerHTML = keys.map(k => {
      const v = cfg[k];
      const disp = v === undefined ? '<span style="color:#64748b;">n/a</span>' : (typeof v === 'object' ? JSON.stringify(v) : String(v));
      return `<div style="padding:6px 8px;border-radius:6px;background:#0f172a;border:1px solid #334155;">
        <div style="color:#94a3b8;font-size:11px;">${k}</div>
        <div style="color:#f8fafc;font-family:monospace;word-break:break-word;">${disp}</div>
      </div>`;
    }).join('');
  }

  document.getElementById('btnRefreshWorkerParams')?.addEventListener('click', renderWorkerParamsGrid);
  setTimeout(renderWorkerParamsGrid, 450);
})();
</script>


<section id="synapsWorkerTabSection" style="display:none;margin-top:12px;">
  <div class="card" style="margin-bottom:14px;">
    <h3 style="margin:0 0 10px 0;">Worker-Tuning (Systemd Drop-In: zz-admin-tuning.conf)</h3>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;align-items:end;">
      <label style="display:flex;flex-direction:column;gap:4px;font-size:12px;">iterations
        <input id="wtIters" type="number" min="1" max="2000" value="96">
      </label>
      <label style="display:flex;flex-direction:column;gap:4px;font-size:12px;">keep_top
        <input id="wtKeepTop" type="number" min="0" max="5000" value="250">
      </label>
      <label style="display:flex;flex-direction:column;gap:4px;font-size:12px;">keep_decisions
        <input id="wtKeepDec" type="number" min="100" max="250000" value="10000">
      </label>
      <label style="display:flex;flex-direction:column;gap:4px;font-size:12px;">sleep_sec
        <input id="wtSleep" type="number" step="0.05" min="0" max="30" value="0.35">
      </label>
      <button type="button" class="btn" id="btnSaveWorkerTuning">Speichern &amp; WAV-Worker neu starten</button>
    </div>
    <div id="wtStatus" style="margin-top:8px;font-size:12px;color:#94a3b8;"></div>
  </div>
  <div id="synapsWorkerCardsHost" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px;margin-bottom:14px;"></div>
  <div id="synapsWorkerLogsHost"></div>
</section>


<script>
(function bindDedicatedWorkerTab() {
  const section = document.getElementById('synapsWorkerTabSection');
  if (!section) return;

  function ensureWorkerTabButton() {
    if (document.getElementById('tabBtnWorkerDedicated')) return null;
    const cfgBtn = Array.from(document.querySelectorAll('button')).find(
      b => (b.textContent || '').trim() === 'Konfiguration & Logs'
    );
    if (!cfgBtn || !cfgBtn.parentElement) return null;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.id = 'tabBtnWorkerDedicated';
    btn.className = cfgBtn.className;
    btn.textContent = 'Worker';
    btn.addEventListener('click', () => activateWorkerTab(true));
    cfgBtn.insertAdjacentElement('afterend', btn);
    return btn;
  }

  function collectWorkerBlocks() {
    const host = document.getElementById('synapsWorkerCardsHost');
    const logsHost = document.getElementById('synapsWorkerLogsHost');
    const logCard = document.getElementById('workerLogsCard');
    if (logCard && logsHost && logCard.parentElement !== logsHost) {
      logCard.style.display = '';
      logsHost.appendChild(logCard);
    }
    if (!host) return;
    const needles = [
      'synapsbrain-pattern-worker.service',
      'synapsbrain-worker.service',
      'synaps-link-worker.service',
    ];
    for (const needle of needles) {
      const card = Array.from(document.querySelectorAll('.card, .panel, section, div')).find(el => {
        if (!el || el === section || el.contains(section) || section.contains(el)) return false;
        if (el.id === 'workerLogsCard' || el.id === 'synapsWorkerTabSection') return false;
        const txt = el.textContent || '';
        return txt.includes(needle) && (txt.includes('Restart') || txt.includes('Start')) && el.querySelector('button');
      });
      if (card && card.parentElement !== host) {
        host.appendChild(card);
      }
    }
    // Verwaiste Inline-Logs unter dem WAV-Worker ebenfalls in den Worker-Tab holen
    const dock = document.getElementById('topWorkersDock');
    if (dock && dock.children.length === 0) dock.style.display = 'none';
  }

  function isWorkerTabActive() {
    const btn = document.getElementById('tabBtnWorkerDedicated');
    return Boolean(btn && (btn.classList.contains('active') || btn.dataset.active === '1'));
  }

  function activateWorkerTab(show) {
    const btn = document.getElementById('tabBtnWorkerDedicated');
    const navParent = btn?.parentElement;
    if (show) {
      collectWorkerBlocks();
      if (navParent) {
        navParent.querySelectorAll('button').forEach(b => {
          if (b !== btn) {
            b.classList.remove('active');
            b.dataset.active = '0';
          }
        });
      }
      if (btn) {
        btn.classList.add('active');
        btn.dataset.active = '1';
      }
      // Alle anderen Haupt-Sektionen nach der Nav ausblenden
      let cur = navParent?.nextElementSibling;
      while (cur) {
        if (cur !== section && cur.id !== 'topWorkersDock') {
          cur.dataset.prevDisplay = cur.style.display;
          cur.style.display = 'none';
        }
        cur = cur.nextElementSibling;
      }
      section.style.display = '';
      if (typeof window.switchWorkerLog === 'function') {
        window.switchWorkerLog('synapsbrain-pattern-worker.service');
      }
    } else {
      if (btn) {
        btn.classList.remove('active');
        btn.dataset.active = '0';
      }
      section.style.display = 'none';
      let cur = navParent?.nextElementSibling;
      while (cur) {
        if (cur !== section && cur.dataset.prevDisplay !== undefined) {
          cur.style.display = cur.dataset.prevDisplay;
          delete cur.dataset.prevDisplay;
        }
        cur = cur.nextElementSibling;
      }
    }
  }

  document.getElementById('btnSaveWorkerTuning')?.addEventListener('click', async () => {
    const st = document.getElementById('wtStatus');
    const payload = {
      iterations: Number(document.getElementById('wtIters')?.value || 96),
      keep_top: Number(document.getElementById('wtKeepTop')?.value || 250),
      keep_decisions: Number(document.getElementById('wtKeepDec')?.value || 10000),
      sleep_sec: Number(document.getElementById('wtSleep')?.value ?? 0.35),
      restart: true,
    };
    if (st) st.textContent = 'Schreibe zz-admin-tuning.conf & starte WAV-Worker neu...';
    try {
      const r = await fetch('/api/worker/tuning', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await r.json();
      if (st) st.textContent = r.ok
        ? `OK: iterations=${data.iterations}, keep_top=${data.keep_top}, keep_decisions=${data.keep_decisions}, sleep=${data.sleep_sec}`
        : `Fehler HTTP ${r.status}`;
    } catch (e) {
      if (st) st.textContent = `Fehler: ${e}`;
    }
  });

  document.addEventListener('click', (ev) => {
    const t = ev.target?.closest('button');
    if (!t || t.id === 'tabBtnWorkerDedicated') return;
    if (t.parentElement && t.parentElement.contains(document.getElementById('tabBtnWorkerDedicated'))) {
      activateWorkerTab(false);
    }
  }, true);

  setTimeout(() => { ensureWorkerTabButton(); collectWorkerBlocks(); }, 350);
  setInterval(() => { ensureWorkerTabButton(); if (isWorkerTabActive()) collectWorkerBlocks(); }, 4000);
})();
</script>

</body>
</html>
"""



try:
    from .self_play_learner import curate_loops_cycle
except ImportError:
    from self_play_learner import curate_loops_cycle

def _init_worker_state(self) -> None:
    if not hasattr(self, "_worker_lock"):
        self._worker_lock = threading.Lock()
    if not hasattr(self, "_batch_job"):
        self._batch_job: dict[str, Any] = {
            "running": False,
            "iterations": None,
            "started_at": None,
            "finished_at": None,
            "exit_code": None,
            "output_tail": "",
            "error": "",
        }

def _format_worker_log_lines(raw_lines: list[str], limit: int = 12) -> list[str]:
    import json as _json
    import re as _re

    cleaned: list[str] = []
    json_buf: list[str] = []
    json_prefix = ""
    brace_depth = 0
    rows_buf: list[str] = []
    rows_prefix = ""

    def _flush_rows() -> None:
        nonlocal rows_buf, rows_prefix
        if not rows_buf:
            return
        cleaned.append(f"{rows_prefix}[db-rows] " + " | ".join(rows_buf))
        rows_buf = []
        rows_prefix = ""

    def _flush_json() -> None:
        nonlocal json_buf, json_prefix, brace_depth
        if not json_buf:
            return
        blob = " ".join(part.strip() for part in json_buf if part.strip())
        json_buf = []
        brace_depth = 0

        candidate = blob
        m_kv = _re.match(r'^"([^"]+)"\s*:\s*(\{.*\})\s*,?$', candidate)
        if m_kv:
            candidate = m_kv.group(2)
        elif candidate.endswith(","):
            candidate = candidate[:-1].strip()

        try:
            parsed = _json.loads(candidate)
            if isinstance(parsed, dict):
                if "db_bytes" in parsed and isinstance(parsed["db_bytes"], (int, float)):
                    parsed = dict(parsed, db_mb=round(parsed["db_bytes"] / (1024 * 1024), 1))
                if "max_db_bytes" in parsed and isinstance(parsed["max_db_bytes"], (int, float)):
                    parsed = dict(parsed, max_db_mb=round(parsed["max_db_bytes"] / (1024 * 1024), 0))
                prio = [
                    "status", "event", "mode", "role", "module",
                    "db_mb", "max_db_mb", "decisions", "decision_rows",
                    "wav_evaluation_rows", "pattern_score_rows", "kept",
                    "discarded", "error", "message"
                ]
                keys = [k for k in prio if k in parsed and parsed[k] is not None]
                if not keys:
                    keys = list(parsed.keys())[:6]
                summary = ", ".join(f"{k}={parsed[k]}" for k in keys)
                cleaned.append(f"{json_prefix}{{ {summary} }}".strip())
                json_prefix = ""
                return
        except Exception:
            pass

        kv_pairs = _re.findall(r'"([a-zA-Z0-9_]+)"\s*:\s*("[^"]*"|-?[0-9]+(?:\.[0-9]+)?)', blob)
        if kv_pairs:
            kv_map = {k: v.strip('"') for k, v in kv_pairs}
            if "db_bytes" in kv_map:
                try:
                    kv_map["db_mb"] = str(round(float(kv_map["db_bytes"]) / (1024 * 1024), 1))
                except Exception:
                    pass
            if "max_db_bytes" in kv_map:
                try:
                    kv_map["max_db_mb"] = str(round(float(kv_map["max_db_bytes"]) / (1024 * 1024), 0))
                except Exception:
                    pass
            summary_keys = [
                k for k in (
                    "status", "event", "mode", "role", "module",
                    "db_mb", "max_db_mb", "telemetry_rows", "rollup_rows",
                    "decision_rows", "wav_evaluation_rows", "pattern_score_rows",
                    "kept", "discarded", "error", "message"
                ) if k in kv_map
            ]
            if summary_keys:
                compact_stats = " | ".join(f"{k}={kv_map[k]}" for k in summary_keys)
                cleaned.append(f"{json_prefix}[stats] {compact_stats}".strip())
                json_prefix = ""
                return
        compact = " ".join(blob.split())
        if compact and compact not in ("{", "}", "[", "]", "],", "},"):
            cleaned.append(f"{json_prefix}{compact}".strip())
        json_prefix = ""

    for raw in raw_lines:
        line = raw.rstrip()
        if not line.strip():
            continue
        prefix = ""
        payload = line
        if ": " in line:
            parts = line.split(": ", 1)
            if len(parts[0]) <= 80:
                prefix = parts[0] + ": "
                payload = parts[1]

        stripped = payload.strip().rstrip(",")

        m_rows = _re.match(r'^"([a-zA-Z0-9_]*_rows)"\s*:\s*([^,}]+)$', stripped)
        if m_rows and not json_buf:
            if not rows_buf:
                rows_prefix = prefix
            rows_buf.append(f"{m_rows.group(1)}={m_rows.group(2).strip()}")
            continue
        else:
            _flush_rows()

        if stripped in ("{", "}", "[", "]") and not json_buf:
            continue

        opens = stripped.count("{")
        closes = stripped.count("}")
        if opens > 0 and not json_buf:
            json_prefix = prefix
            json_buf = [stripped]
            brace_depth = opens - closes
            if brace_depth <= 0:
                _flush_json()
            continue

        if json_buf:
            json_buf.append(stripped)
            brace_depth += opens - closes
            if brace_depth <= 0:
                _flush_json()
            continue

        cleaned.append(f"{prefix}{payload.strip()}".strip())

    _flush_rows()
    _flush_json()
    return cleaned[-limit:]

    def _flush_json() -> None:
        nonlocal json_buf, json_prefix
        if not json_buf:
            return
        blob = " ".join(part.strip() for part in json_buf if part.strip())
        json_buf = []
        import json as _json
        try:
            parsed = _json.loads(blob)
            if isinstance(parsed, dict):
                keys = [
                    k for k in (
                        "status", "event", "mode", "role", "module",
                        "decisions", "decision_rows", "wav_evaluation_rows",
                        "pattern_score_rows", "kept", "discarded", "error", "message"
                    ) if k in parsed and parsed[k] is not None
                ]
                if not keys:
                    keys = list(parsed.keys())[:5]
                summary = ", ".join(f"{k}={parsed[k]}" for k in keys)
                cleaned.append(f"{json_prefix}{{ {summary} }}".strip())
                json_prefix = ""
                return
        except Exception:
            pass
        compact = " ".join(blob.split())
        if compact and compact not in ("{", "}"):
            cleaned.append(f"{json_prefix}{compact}".strip())
        json_prefix = ""

    for raw in raw_lines:
        line = raw.rstrip()
        if not line.strip():
            continue
        # Journalctl-Prefix wie "2026-12-17T09:57:28+00:00 audio python[338175]: " trennen
        prefix = ""
        payload = line
        if ": " in line:
            parts = line.split(": ", 1)
            if len(parts[0]) <= 80:
                prefix = parts[0] + ": "
                payload = parts[1]

        stripped = payload.strip()
        if stripped in ("{", "}") and not json_buf:
            continue

        if stripped.startswith("{") and not stripped.endswith("}"):
            _flush_json()
            json_prefix = prefix
            json_buf = [stripped]
            continue

        if json_buf:
            json_buf.append(stripped)
            if stripped.endswith("}"):
                _flush_json()
            continue

        cleaned.append(f"{prefix}{stripped}".strip())

    _flush_json()
    return cleaned[-limit:]


def get_worker_status(self) -> dict[str, Any]:
    self._init_worker_state()
    now = time.monotonic()
    cached = getattr(self, "_worker_status_cache", None)
    if cached and (now - cached[0]) < 5.0:
        return dict(cached[1])

    service_name = "synapsbrain-worker.service"
    active_state = "unknown"
    sub_state = "unknown"
    main_pid = 0
    try:
        r = subprocess.run(
            ["systemctl", "is-active", service_name],
            capture_output=True,
            text=True,
            timeout=2,
        )
        active_state = (r.stdout or "").strip() or "unknown"
    except Exception as exc:
        active_state = f"error:{exc}"

    try:
        r = subprocess.run(
            ["systemctl", "show", service_name, "--property=MainPID,SubState", "--value"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        lines = (r.stdout or "").strip().splitlines()
        if len(lines) >= 1 and lines[0].strip().isdigit():
            main_pid = int(lines[0].strip())
        if len(lines) >= 2 and lines[1].strip():
            sub_state = lines[1].strip()
    except Exception:
        pass

    logs: list[str] = []
    try:
        r = subprocess.run(
            ["journalctl", "-u", service_name, "-n", "12", "--no-pager", "-o", "short-iso"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        raw_logs = [ln for ln in (r.stdout or "").splitlines() if ln.strip()]
        logs = _format_worker_log_lines(raw_logs, limit=12)
    except Exception as exc:
        logs = [f"log-error: {exc}"]

    db_counts: dict[str, int | bool | str | None] = {
        "decision_rows": None,
        "wav_evaluation_rows": None,
        "pattern_kept_unused": None,
        "pattern_kept_used": None,
        "pattern_discarded": None,
        "pattern_worker_active": False,
    }
    try:
        conn = sqlite3.connect(str(self.db_path), timeout=2.0)
        try:
            conn.execute("PRAGMA busy_timeout = 2000")
            conn.execute("PRAGMA query_only = ON")
            cur = conn.execute("SELECT COUNT(*) FROM brain_decisions")
            db_counts["decision_rows"] = int(cur.fetchone()[0])
            cur = conn.execute("SELECT COUNT(*) FROM wav_evaluations")
            db_counts["wav_evaluation_rows"] = int(cur.fetchone()[0])
            has_pc = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pattern_candidates'"
            ).fetchone()
            if has_pc:
                db_counts["pattern_kept_unused"] = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM pattern_candidates WHERE status='kept' AND used_for_wav=0"
                    ).fetchone()[0]
                )
                db_counts["pattern_kept_used"] = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM pattern_candidates WHERE status='kept' AND used_for_wav=1"
                    ).fetchone()[0]
                )
                db_counts["pattern_discarded"] = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM pattern_candidates WHERE status='discarded'"
                    ).fetchone()[0]
                )
        finally:
            conn.close()
    except Exception as exc:
        db_counts["db_error"] = f"{type(exc).__name__}: {exc}"

    try:
        pw_r = subprocess.run(
            ["systemctl", "is-active", "synapsbrain-pattern-worker.service"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        db_counts["pattern_worker_active"] = (pw_r.stdout or "").strip() == "active"
    except Exception:
        db_counts["pattern_worker_active"] = False

    with self._worker_lock:
        batch_snapshot = dict(self._batch_job)

    payload = {
        "service": service_name,
        "active": active_state == "active",
        "active_state": active_state,
        "sub_state": sub_state,
        "main_pid": main_pid,
        "batch_job": batch_snapshot,
        "db": db_counts,
        "logs": _format_worker_log_lines(logs, limit=12),
    }
    self._worker_status_cache = (time.monotonic(), payload)
    return dict(payload)



def trigger_batch(self, iterations: int | None = None) -> dict[str, Any]:
    self._init_worker_state()
    iters = int(iterations if iterations is not None else self.config.get("batch_iterations", 8))
    iters = max(1, min(200, iters))
    keep_top = int(self.config.get("keep_top", 20))

    with self._worker_lock:
        if self._batch_job.get("running"):
            return {"already_running": True, "job": dict(self._batch_job)}
        self._batch_job = {
            "running": True,
            "iterations": iters,
            "started_at": time.time(),
            "finished_at": None,
            "exit_code": None,
            "output_tail": "",
            "error": "",
        }

    python_bin = "/opt/synapsNEURO/.venv/bin/python"
    if not Path(python_bin).exists():
        python_bin = sys.executable

    cmd = [
        python_bin,
        "-m",
        "src.self_play_learner",
        "--db",
        str(self.db_path),
        "--iterations",
        str(iters),
        "--keep-top",
        str(keep_top),
        "--keep-decisions",
        "2500",
    ]

    def _runner() -> None:
        out_txt = ""
        err_txt = ""
        rc = -1
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                timeout=600,
            )
            rc = proc.returncode
            out_txt = "\n".join((proc.stdout or "").splitlines()[-25:])
            err_txt = "\n".join((proc.stderr or "").splitlines()[-15:])
        except Exception as exc:
            err_txt = str(exc)
        finally:
            with self._worker_lock:
                self._batch_job["running"] = False
                self._batch_job["finished_at"] = time.time()
                self._batch_job["exit_code"] = rc
                self._batch_job["output_tail"] = out_txt
                self._batch_job["error"] = err_txt

    threading.Thread(target=_runner, daemon=True).start()
    with self._worker_lock:
        return {"started": True, "job": dict(self._batch_job)}

    def _init_worker_state(self) -> None:
        if not hasattr(self, "_worker_lock"):
            self._worker_lock = threading.Lock()
        if not hasattr(self, "_batch_job"):
            self._batch_job: dict[str, Any] = {
                "running": False,
                "iterations": None,
                "started_at": None,
                "finished_at": None,
                "exit_code": None,
                "output_tail": "",
                "error": "",
            }

    def get_worker_status(self) -> dict[str, Any]:
        self._init_worker_state()
        service_name = "synapsbrain-worker.service"
        active_state = "unknown"
        sub_state = "unknown"
        main_pid = 0
        try:
            r = subprocess.run(
                ["systemctl", "is-active", service_name],
                capture_output=True,
                text=True,
                timeout=5,
            )
            active_state = (r.stdout or "").strip() or "unknown"
        except Exception as exc:
            active_state = f"error:{exc}"

        try:
            r = subprocess.run(
                ["systemctl", "show", service_name, "--property=MainPID,SubState", "--value"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            lines = (r.stdout or "").strip().splitlines()
            if len(lines) >= 1 and lines[0].strip().isdigit():
                main_pid = int(lines[0].strip())
            if len(lines) >= 2:
                sub_state = lines[1].strip() or "unknown"
        except Exception:
            pass

        logs: list[str] = []
        try:
            r = subprocess.run(
                ["journalctl", "-u", service_name, "-n", "12", "--no-pager", "-o", "short-iso"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            logs = [ln for ln in (r.stdout or "").splitlines() if ln.strip()]
        except Exception as exc:
            logs = [f"log-error: {exc}"]

        db_counts: dict[str, int | None] = {
            "decision_rows": None,
            "wav_evaluation_rows": None,
            "pattern_kept_unused": 0,
            "pattern_kept_used": 0,
            "pattern_discarded": 0,
        }
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=10.0)
            try:
                cur = conn.execute("SELECT COUNT(*) FROM brain_decisions")
                db_counts["decision_rows"] = int(cur.fetchone()[0])
                cur = conn.execute("SELECT COUNT(*) FROM wav_evaluations")
                db_counts["wav_evaluation_rows"] = int(cur.fetchone()[0])
                has_pc = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pattern_candidates'"
                ).fetchone()
                if has_pc:
                    db_counts["pattern_kept_unused"] = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM pattern_candidates WHERE status='kept' AND used_for_wav=0"
                        ).fetchone()[0]
                    )
                    db_counts["pattern_kept_used"] = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM pattern_candidates WHERE status='kept' AND used_for_wav=1"
                        ).fetchone()[0]
                    )
                    db_counts["pattern_discarded"] = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM pattern_candidates WHERE status='discarded'"
                        ).fetchone()[0]
                    )
            finally:
                conn.close()
        except Exception as exc:
            db_counts["db_error"] = str(exc)

        with self._worker_lock:
            batch_snapshot = dict(self._batch_job)

        return {
            "service": service_name,
            "active": active_state == "active",
            "active_state": active_state,
            "sub_state": sub_state,
            "main_pid": main_pid,
            "batch_job": batch_snapshot,
            "db": db_counts,
            "logs": logs[-12:],
        }


    def trigger_batch(self, iterations: int | None = None) -> dict[str, Any]:
        self._init_worker_state()
        iters = int(iterations if iterations is not None else self.config.get("batch_iterations", 8))
        iters = max(1, min(200, iters))
        keep_top = int(self.config.get("keep_top", 20))

        with self._worker_lock:
            if self._batch_job.get("running"):
                return {"already_running": True, "job": dict(self._batch_job)}
            self._batch_job = {
                "running": True,
                "iterations": iters,
                "started_at": time.time(),
                "finished_at": None,
                "exit_code": None,
                "output_tail": "",
                "error": "",
            }

        python_bin = "/opt/synapsNEURO/.venv/bin/python"
        if not Path(python_bin).exists():
            python_bin = sys.executable

        cmd = [
            python_bin,
            "-m",
            "src.self_play_learner",
            "--db",
            str(self.db_path),
            "--iterations",
            str(iters),
            "--keep-top",
            str(keep_top),
            "--keep-decisions",
            "2500",
        ]

        def _runner() -> None:
            out_txt = ""
            err_txt = ""
            rc = -1
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(Path(__file__).resolve().parent.parent),
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                rc = proc.returncode
                out_txt = "\n".join((proc.stdout or "").splitlines()[-25:])
                err_txt = "\n".join((proc.stderr or "").splitlines()[-15:])
            except Exception as exc:
                err_txt = str(exc)
            finally:
                with self._worker_lock:
                    self._batch_job["running"] = False
                    self._batch_job["finished_at"] = time.time()
                    self._batch_job["exit_code"] = rc
                    self._batch_job["output_tail"] = out_txt
                    self._batch_job["error"] = err_txt

        threading.Thread(target=_runner, daemon=True).start()
        with self._worker_lock:
            return {"started": True, "job": dict(self._batch_job)}




for _wk_fn_name in ("_init_worker_state", "get_worker_status", "control_worker", "trigger_batch"):
    if _wk_fn_name in globals() and callable(globals()[_wk_fn_name]):
        setattr(BrainAdminBackend, _wk_fn_name, globals()[_wk_fn_name])



# --- FINAL WAV & LOOP GENERATOR BINDINGS ---
def _fn_list_playable_wavs(self, limit: int = 30) -> list[dict[str, Any]]:
    allowed_roots = [
        self.keep_dir.resolve(),
        (self.db_path.parent / "eval_wavs").resolve(),
        self.db_path.parent.resolve(),
    ]
    found: list[Path] = []
    seen: set[Path] = set()
    for root in allowed_roots:
        if not root.exists():
            continue
        try:
            for p in sorted(root.rglob("*.wav"), key=lambda x: x.stat().st_mtime, reverse=True):
                rp = p.resolve()
                if rp not in seen and rp.is_file():
                    seen.add(rp)
                    found.append(rp)
                    if len(found) >= limit:
                        break
        except Exception:
            continue
        if len(found) >= limit:
            break

    reward_by_path: dict[str, float] = {}
    if self.db_path.exists():
        try:
            with self._connect_ro() as conn:
                tables = self._table_names(conn)
                if "wav_evaluations" in tables:
                    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(wav_evaluations)").fetchall()}
                    rew_col = "reward_score" if "reward_score" in cols else ("reward" if "reward" in cols else None)
                    if rew_col and "kept_wav_path" in cols:
                        rows = conn.execute(
                            f"SELECT kept_wav_path, {rew_col} AS rew FROM wav_evaluations WHERE kept_wav_path IS NOT NULL AND kept_wav_path != ''"
                        ).fetchall()
                        for r in rows:
                            try:
                                k_rp = str(Path(str(r["kept_wav_path"])).resolve())
                                rew_f = float(r["rew"])
                                if k_rp not in reward_by_path or rew_f > reward_by_path[k_rp]:
                                    reward_by_path[k_rp] = rew_f
                            except Exception:
                                continue
        except Exception:
            pass

    items: list[dict[str, Any]] = []
    for p in found[:limit]:
        try:
            st = p.stat()
            rp_str = str(p.resolve())
            db_rew = reward_by_path.get(rp_str)
            item: dict[str, Any] = {
                "name": p.name,
                "path": str(p),
                "size_kb": round(st.st_size / 1024.0, 1),
                "mtime": st.st_mtime,
            }
            if db_rew is not None:
                item["reward_score"] = round(db_rew, 4)
                item["reward"] = round(db_rew, 4)
            items.append(item)
        except Exception:
            continue
    return items


def _fn_resolve_wav_file(self, raw_path: str) -> Path | None:
    if not raw_path or not raw_path.strip():
        return None
    cand = Path(raw_path.strip())
    if not cand.is_absolute():
        cand = (self.db_path.parent / "eval_wavs" / cand.name)
    try:
        resolved = cand.resolve()
    except Exception:
        return None
    if not resolved.exists() or not resolved.is_file() or resolved.suffix.lower() != ".wav":
        return None
    allowed_roots = [
        self.keep_dir.resolve(),
        (self.db_path.parent / "eval_wavs").resolve(),
        self.db_path.parent.resolve(),
    ]
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    return None


def _fn_get_loop_generators(self) -> dict[str, Any]:
    default_roles = [
        {"role": "kick", "loop_type": "rhythm", "label": "Kick / Groove"},
        {"role": "bass", "loop_type": "bassline", "label": "Bassline"},
        {"role": "dub_chord", "loop_type": "chord_stab", "label": "Dub Chord / Stab"},
        {"role": "melody", "loop_type": "melody", "label": "Melody / Arp"},
        {"role": "perc", "loop_type": "rhythm", "label": "Percussion"},
        {"role": "hat", "loop_type": "rhythm", "label": "Hi-Hat"},
    ]
    enabled_list = self.config.get("enabled_loop_roles")
    if not isinstance(enabled_list, list):
        enabled_set = {r["role"] for r in default_roles}
    else:
        enabled_set = {str(x) for x in enabled_list}

    counts_by_type: dict[str, int] = {}
    if self.db_path.exists():
        with self._connect_ro() as conn:
            tables = self._table_names(conn)
            if "loops" in tables:
                cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(loops)").fetchall()}
                if "loop_type" in cols:
                    for row in conn.execute("SELECT loop_type, COUNT(*) AS c FROM loops GROUP BY loop_type"):
                        counts_by_type[str(row["loop_type"] or "")] = int(row["c"] or 0)

    modules = []
    for item in default_roles:
        role = item["role"]
        ltype = item["loop_type"]
        modules.append({
            "role": role,
            "loop_type": ltype,
            "label": item["label"],
            "enabled": role in enabled_set,
            "loop_type_count": counts_by_type.get(ltype, 0),
        })
    return {"modules": modules, "enabled_roles": sorted(enabled_set)}


def _fn_set_loop_generators_config(self, body: dict[str, Any]) -> dict[str, Any]:
    roles = body.get("enabled_roles")
    if not isinstance(roles, list):
        roles = []
    allowed = {"kick", "bass", "dub_chord", "melody", "perc", "hat"}
    cleaned = [str(r) for r in roles if str(r) in allowed]
    self.config["enabled_loop_roles"] = cleaned
    self.save_config(self.config)
    return self.get_loop_generators()


setattr(BrainAdminBackend, "list_playable_wavs", _fn_list_playable_wavs)
setattr(BrainAdminBackend, "resolve_wav_file", _fn_resolve_wav_file)
setattr(BrainAdminBackend, "get_loop_generators", _fn_get_loop_generators)
setattr(BrainAdminBackend, "set_loop_generators_config", _fn_set_loop_generators_config)


def make_handler(backend: BrainAdminBackend) -> type[BaseHTTPRequestHandler]:
    class AdminHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_html(self, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            data = self.rfile.read(length).decode("utf-8", errors="replace")
            parsed = json.loads(data)
            return parsed if isinstance(parsed, dict) else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send_html(HTML_PAGE)
            elif parsed.path == "/api/status":
                self._send_json(200, backend.get_status())
            elif parsed.path == "/api/config":
                self._send_json(200, backend.config)
            elif parsed.path == "/api/tags":
                self._send_json(200, backend.get_tags_summary())
            elif parsed.path == "/api/styles":
                self._send_json(200, backend.get_styles_state())
            elif parsed.path == "/api/loops/links":
                loop_id = int((qs.get("loop_id") or ["0"])[0] or 0)
                limit = max(1, min(100, int((qs.get("limit") or ["20"])[0] or 20)))
                if loop_id <= 0:
                    self._send_json(400, {"ok": False, "error": "invalid loop_id"})
                else:
                    rows = []
                    if backend.db_path.exists():
                        with backend._connect_ro() as conn:
                            tables = backend._table_names(conn)
                            if "loop_links" in tables and "loops" in tables:
                                cur = conn.execute(
                                    """
                                    SELECT l.id, l.src_loop_id, l.dst_loop_id, l.relation,
                                           l.compat_score, l.bpm_delta, l.energy_delta, l.source,
                                           dst.name AS dst_name, dst.loop_type AS dst_type,
                                           dst.style AS dst_style, dst.bpm AS dst_bpm,
                                           dst.is_anchor AS dst_is_anchor
                                    FROM loop_links l
                                    LEFT JOIN loops dst ON dst.id = l.dst_loop_id
                                    WHERE l.src_loop_id = ?
                                    ORDER BY l.compat_score DESC,
                                        CASE l.relation
                                            WHEN 'drum_combo' THEN 0
                                            WHEN 'layer_pair' THEN 1
                                            ELSE 2 END
                                    LIMIT ?
                                    """,
                                    (loop_id, limit),
                                )
                                rows = [dict(r) for r in cur.fetchall()]
                    self._send_json(200, {"ok": True, "loop_id": loop_id, "links": rows})
            elif parsed.path == "/api/loops/curation":
                self._send_json(200, backend.get_curation_status())
            elif parsed.path == "/api/loops":
                ltype = str((qs.get("loop_type") or [""])[0])
                style = str((qs.get("style") or [""])[0])
                limit = int((qs.get("limit") or ["40"])[0])
                self._send_json(200, backend.get_loops_overview(style=style, loop_type=ltype, limit=limit))
            elif parsed.path == "/api/worker/logs":
                allowed_units = {
                    "synapsbrain-pattern-worker.service",
                    "synapsbrain-worker.service",
                    "synaps-link-worker.service",
                }
                qs = parse_qs(parsed.query or "")
                unit = (qs.get("unit") or ["synapsbrain-pattern-worker.service"])[0]
                if unit not in allowed_units:
                    unit = "synapsbrain-pattern-worker.service"
                try:
                    lines = max(10, min(300, int((qs.get("lines") or ["80"])[0])))
                except Exception:
                    lines = 80
                try:
                    proc = subprocess.run(
                        ["journalctl", "-u", unit, "-n", str(lines), "--no-pager", "-o", "short-iso"],
                        capture_output=True,
                        text=True,
                        timeout=6.0,
                    )
                    output = proc.stdout if proc.returncode == 0 else (proc.stderr or proc.stdout or f"exit {proc.returncode}")
                except Exception as exc:
                    output = f"log error: {exc}"
                body = output.encode("utf-8", errors="replace")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            elif parsed.path == "/api/worker/status":
                self._send_json(200, backend.get_worker_status())
            elif parsed.path == "/api/wavs":
                limit = int((qs.get("limit") or ["25"])[0])
                self._send_json(200, {"wavs": backend.list_playable_wavs(limit=limit)})
            elif parsed.path == "/api/wav":
                raw_p = str((qs.get("path") or [""])[0])
                wav_file = backend.resolve_wav_file(raw_p)
                if not wav_file:
                    self._send_json(404, {"error": "wav not found"})
                else:
                    data = wav_file.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        self.wfile.write(data)
                    except (BrokenPipeError, ConnectionResetError):
                        return
            elif parsed.path == "/api/loops/generators":
                self._send_json(200, backend.get_loop_generators())
            elif parsed.path == "/api/generator-plugins":
                self._send_json(200, {"plugins": backend.list_generator_plugins()})
            elif parsed.path == "/api/scenarios":
                self._send_json(200, {"scenarios": backend.list_scenarios()})
            elif parsed.path == "/api/telemetry/overview":
                self._send_json(200, tta.get_overview())
            elif parsed.path == "/api/top-hits":
                limit = int((qs.get("limit") or ["25"])[0])
                role = str((qs.get("role") or [""])[0])
                hits = backend.get_top_hits(limit=limit, role=role)
                self._send_json(200, {"hits": hits})

            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            body = self._read_json_body()
            if parsed.path == "/api/loops/anchor":
                loop_id = int(body.get("id", 0) or 0)
                is_anchor = 1 if body.get("is_anchor") else 0
                if loop_id <= 0:
                    self._send_json(400, {"ok": False, "error": "invalid loop id"})
                    return
                db_file = globals().get("DEFAULT_DB_PATH", "/opt/synapsBrain/data/synaps_brain.db")
                try:
                    conn = sqlite3.connect(str(db_file), timeout=15.0)
                    cur = conn.execute("UPDATE loops SET is_anchor = ? WHERE id = ?", (is_anchor, loop_id))
                    conn.commit()
                    updated = cur.rowcount
                    conn.close()
                    self._send_json(200, {"ok": True, "id": loop_id, "is_anchor": is_anchor, "updated": updated})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return
            elif parsed.path == "/api/config":
                updated = backend.save_config(body)
                self._send_json(200, {"ok": True, "config": updated})
            elif parsed.path == "/api/loops/analyze":
                try:
                    res = backend.analyze_pattern_payload(body)
                    self._send_json(200, {"ok": True, **res})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/loops/curate":
                self._send_json(200, backend.run_manual_curation(body))
            elif parsed.path == "/api/resync":
                res = backend.registry.sync_discovered(probe_params=bool(body.get("probe_params", False)))
                self._send_json(200, {"ok": True, "sync": res})
            elif parsed.path == "/api/quarantine/release":
                mod = body.get("module_name")
                res = backend.release_quarantine(str(mod) if mod else None)
                self._send_json(200, {"ok": True, "result": res})
            elif parsed.path == "/api/modules/roles":
                try:
                    raw_roles = body.get("roles", [])
                    if isinstance(raw_roles, str):
                        roles_list = [x.strip().lower() for x in raw_roles.split(",") if x.strip()]
                    elif isinstance(raw_roles, list):
                        roles_list = [str(x).strip().lower() for x in raw_roles if str(x).strip()]
                    else:
                        raise ValueError("roles muss Liste oder Komma-String sein")
                    action = str(body.get("action") or "set").strip().lower()
                    clear_q = bool(body.get("clear_quarantine", False))
                    if action == "reset_discovered":
                        mod_arg = body.get("module_name")
                        res = backend.reset_module_roles_discovered(str(mod_arg) if mod_arg else None)
                    elif action == "bulk":
                        raw_mods = body.get("modules") or []
                        if isinstance(raw_mods, str):
                            mods_list = [x.strip() for x in raw_mods.split(",") if x.strip()]
                        else:
                            mods_list = [str(x).strip() for x in raw_mods if str(x).strip()]
                        add_r = body.get("add_roles") or []
                        rem_r = body.get("remove_roles") or []
                        set_r = roles_list if "roles" in body and body.get("roles") is not None else None
                        res = backend.bulk_update_module_roles(mods_list, add_roles=add_r, remove_roles=rem_r, set_roles=set_r, clear_quarantine=clear_q)
                    else:
                        res = backend.set_module_roles_with_opts(str(body.get("module_name") or ""), roles_list, clear_quarantine=clear_q)
                    self._send_json(200, {"ok": True, "result": res})
                except KeyError as exc:
                    self._send_json(404, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/worker/control":
                try:
                    res = backend.control_worker(str(body.get("action") or ""), str(body.get("worker") or "self_play"))
                    self._send_json(200, {"ok": res["returncode"] == 0, "result": res})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/worker/pattern-tuning":
                try:
                    bs = body.get("pattern_batch_size")
                    iv = body.get("pattern_interval_sec")
                    restart = bool(body.get("restart", True))
                    res = backend.apply_pattern_worker_tuning(
                        batch_size=int(bs) if bs is not None and str(bs).strip() != "" else None,
                        interval_sec=float(iv) if iv is not None and str(iv).strip() != "" else None,
                        restart=restart,
                    )
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/telemetry/profile":
                code, out = tta.save_profile(body)
                self._send_json(code, out)
            elif parsed.path == "/api/telemetry/seed-tags":
                code, out = tta.seed_take_tags_from_loops()
                self._send_json(code, out)
            elif parsed.path == "/api/telemetry/cleanup-smoke":
                code, out = tta.cleanup_smoke(body)
                self._send_json(code, out)
            elif parsed.path == "/api/worker/tuning":
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    data = {}
                iters = max(1, min(2000, int(data.get("iterations", 96) or 96)))
                keep_top = max(0, min(5000, int(data.get("keep_top", 250) or 250)))
                keep_dec = max(100, min(250000, int(data.get("keep_decisions", 10000) or 10000)))
                sleep_sec = max(0.0, min(30.0, float(data.get("sleep_sec", 0.35) if data.get("sleep_sec") is not None else 0.35)))
                restart_svc = bool(data.get("restart", True))
                dropin_path = Path("/etc/systemd/system/synapsbrain-worker.service.d/zz-admin-tuning.conf")
                dropin_path.parent.mkdir(parents=True, exist_ok=True)
                content = (
                    "[Service]\n"
                    "ExecStart=\n"
                    f"ExecStart=/opt/synapsNEURO/.venv/bin/python -m src.self_play_learner "
                    f"--db /opt/synapsBrain/data/synaps_brain.db --iterations {iters} "
                    f"--keep-top {keep_top} --keep-dir /opt/synapsBrain/data/top_wavs "
                    f"--keep-decisions {keep_dec} "
                    f'--render-cmd "/opt/synapsNEURO/.venv/bin/python /opt/synapsDSP/scripts/render_offline.py '
                    f'--pattern-json {{pattern_json}} --wav-out {{wav_out}}" '
                    f"--loop --sleep {sleep_sec}\n"
                )
                dropin_path.write_text(content, encoding="utf-8")
                subprocess.run(["systemctl", "daemon-reload"], check=False, timeout=10)
                if restart_svc:
                    subprocess.run(["systemctl", "restart", "synapsbrain-worker.service"], check=False, timeout=20)
                body = json.dumps({
                    "ok": True,
                    "iterations": iters,
                    "keep_top": keep_top,
                    "keep_decisions": keep_dec,
                    "sleep_sec": sleep_sec,
                    "restarted": restart_svc,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            elif parsed.path == "/api/worker/batch":
                raw_iters = body.get("iterations")
                iters = int(raw_iters) if raw_iters is not None and str(raw_iters).strip() != "" else None
                res = backend.trigger_batch(iterations=iters)
                self._send_json(200, {"ok": True, "result": res})
            else:
                self._send_json(404, {"error": "not found"})

    return AdminHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="synapsBrain Web Admin Panel")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--keep-dir", default=str(DEFAULT_KEEP_DIR))
    args = parser.parse_args()

    backend = BrainAdminBackend(
        db_path=Path(args.db),
        config_path=Path(args.config),
        keep_dir=Path(args.keep_dir),
    )
    backend.registry.sync_discovered(probe_params=False)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    print(f"synapsBrain Admin Panel läuft auf http://{args.host}:{args.port} (DB: {args.db})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        backend.registry.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
