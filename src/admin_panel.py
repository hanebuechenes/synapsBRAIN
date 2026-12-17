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
DEFAULT_KEEP_DIR = Path("/opt/synapsBrain/data/top_wavs")

DEFAULT_CONFIG: dict[str, Any] = {
    "keep_top": 3,
    "quarantine_threshold": 3,
    "quarantine_cooldown_sec": 900.0,
    "exploration_weight": 1.35,
    "new_module_bonus": 2.5,
    "batch_iterations": 8,
    "default_profile": "hypnotic",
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
        for k in DEFAULT_CONFIG:
            if k in updates and updates[k] is not None:
                merged[k] = updates[k]

        merged["keep_top"] = max(0, int(merged["keep_top"]))
        merged["quarantine_threshold"] = max(1, int(merged["quarantine_threshold"]))
        merged["quarantine_cooldown_sec"] = max(10.0, float(merged["quarantine_cooldown_sec"]))
        merged["exploration_weight"] = max(0.0, float(merged["exploration_weight"]))
        merged["new_module_bonus"] = max(0.0, float(merged["new_module_bonus"]))
        merged["batch_iterations"] = max(1, int(merged["batch_iterations"]))
        merged["default_profile"] = str(merged["default_profile"] or "hypnotic").strip()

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
        kept_wavs = sorted(self.keep_dir.glob("*.wav")) if self.keep_dir.exists() else []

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
                "prune_low_energy_below": 0.08,
                "max_generated_per_cycle": 6,
            },
        }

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
                        f"energy_score, pattern_sig, payload_json, created_at "
                        f"FROM loops {where_sql} ORDER BY id DESC LIMIT ?"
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
                        rows_out.append(d)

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
        bars = max(1, min(32, int(body.get("bars", 2) or 2)))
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


HTML_PAGE = """<!doctype html>
<html lang="de">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SynapsLabs · synapsBrain Admin</title>
  <style>
    :root { --bg:#0d1117; --card:#161b22; --line:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#f85149; }
    body { margin:0; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; background:var(--bg); color:var(--text); }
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
  </style>
</head>
<body>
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
          <h3>Loop- &amp; Beat-Pool</h3>
          <div id="overviewLoopBox" class="muted">Lade Loop-Statistiken...</div>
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

    </div>

    <div id="view-config" class="subview">
    <section class="card">
      <h3>Konfiguration</h3>
      <form class="row-form" id="cfgForm" onsubmit="saveCfg(event)">
        <label>keep_top <input type="number" name="keep_top" min="0" max="100" /></label>
        <label>quarantine_threshold <input type="number" name="quarantine_threshold" min="1" max="50" /></label>
        <label>cooldown_sec <input type="number" name="quarantine_cooldown_sec" min="10" step="10" /></label>
        <label>exploration_weight <input type="number" name="exploration_weight" min="0" step="0.05" /></label>
        <label>new_module_bonus <input type="number" name="new_module_bonus" min="0" step="0.1" /></label>
        <label>batch_iterations <input type="number" name="batch_iterations" min="1" max="500" /></label>
        <label>default_profile
          <select name="default_profile">
            <option value="hypnotic">hypnotic</option>
            <option value="kinetic">kinetic</option>
          </select>
        </label>
        <button class="primary" type="submit">Speichern</button>
      </form>
      <div class="muted" id="cfgMsg" style="margin-top:8px;"></div>
    </section>

    </div>

    <div id="view-modules" class="subview">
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

    <section class="card">
      <h3>Top-Treffer (wav_evaluations)</h3>
      <table>
        <thead><tr><th>Rank</th><th>Reward</th><th>Rolle</th><th>Modul</th><th>Pattern</th><th>Kept WAV</th></tr></thead>
        <tbody id="topHitsBody"></tbody>
      </table>
    </section>

    </div>

        <section class="card" id="patternAnalyzerCard">
      <h3>Pattern- &amp; Loop-Analyse (synaps_brain.db)</h3>
      <div id="loopStatsBox" style="margin-bottom:12px;"></div>
      <div class="two-col" style="margin-bottom:14px;">
        <div>
          <div class="muted" style="margin-bottom:6px;">Live-Pattern-Analyzer (Events-JSON)</div>
          <form id="patAnalyzeForm" onsubmit="runPatternAnalyze(event)" style="display:grid;gap:8px;">
            <div class="row-form">
              <label>BPM <input type="number" name="bpm" step="0.5" value="124.0" style="width:85px;" /></label>
              <label>Bars <input type="number" name="bars" min="1" max="16" value="2" style="width:65px;" /></label>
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
      <div style="overflow:auto;max-height:280px;">
        <table>
          <thead><tr><th>ID</th><th>Name</th><th>Typ</th><th>Stil</th><th>BPM</th><th>Energy</th><th>Density</th><th>Offbeat</th><th>Span</th><th>Signatur</th></tr></thead>
          <tbody id="loopsBody"></tbody>
</table>
<div id="loop-curation-panel" style="margin:10px 0;padding:10px;border:1px solid #334155;border-radius:6px;background:#0f172a;display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;">
  <div id="loop-curation-stats" style="font-size:13px;color:#cbd5e1;">
    Kuration: <b>reanalyzed:</b> <span id="cur-reanalyzed">-</span> ·
    <b>deduped:</b> <span id="cur-deduped">-</span> ·
    <b>pruned:</b> <span id="cur-pruned">-</span> ·
    <b>generated:</b> <span id="cur-generated">-</span> ·
    <b>letzter Lauf:</b> <span id="cur-ts">noch keiner</span>
  </div>
  <div style="display:flex;gap:8px;align-items:center;">
    <button id="btn-curate-loops" type="button" onclick="triggerLoopCuration()" style="padding:6px 12px;border-radius:4px;border:1px solid #38bdf8;background:#0284c7;color:#fff;cursor:pointer;">Jetzt kuratieren</button>
    <span id="curate-feedback" style="font-size:12px;color:#94a3b8;"></span>
  </div>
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
    console.error('refreshWorkerUI error:', e);
    const badge = document.getElementById('wkBadge');
    if (badge) {
      badge.textContent = 'fehler';
      badge.style.background = '#6e2323';
    }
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
      body: JSON.stringify({max_generated_per_cycle: 6})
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
window.addEventListener('DOMContentLoaded', loadCurationStatus);
</script>
<table>
        </table>
      </div>
    </section>

<section class="card">
      <h3>Entdeckte .so-Module (dsp_module_registry)</h3>
      <table>
        <thead><tr><th>Modul</th><th>Runs</th><th>OK / Fail</th><th>Avg R</th><th>Best R</th><th>Status</th><th>Aktion</th></tr></thead>
        <tbody id="modulesBody"></tbody>
      </table>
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
      const secWorker = document.getElementById('workerControl');

      if (vOverview) vOverview.classList.toggle('active', target === 'overview');
      if (vLoops) vLoops.classList.toggle('active', target === 'loops');
      if (vModules) vModules.classList.toggle('active', target === 'modules');
      if (vConfig) vConfig.classList.toggle('active', target === 'config');

      if (secPattern && vLoops) {
        secPattern.style.display = target === 'loops' ? 'block' : 'none';
        if (secPattern.parentElement !== vLoops) vLoops.appendChild(secPattern);
      }
      if (secTopHits && vModules) {
        secTopHits.style.display = target === 'modules' ? 'block' : 'none';
        if (secTopHits.parentElement !== vModules) vModules.appendChild(secTopHits);
      }
      if (secMods && vModules) {
        secMods.style.display = target === 'modules' ? 'block' : 'none';
        if (secMods.parentElement !== vModules) vModules.appendChild(secMods);
      }
      if (secWorker) {
        secWorker.style.display = (target === 'overview' || target === 'config') ? 'block' : 'none';
      }
      try { localStorage.setItem('synapsbrain_active_tab', target); } catch (_) {}
      if (target === 'loops' && typeof refreshLoops === 'function') refreshLoops();
      if (target === 'loops' && typeof loadCurationStatus === 'function') loadCurationStatus();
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
        <div class="card"><div class="muted">Behaltene Top-WAVs</div><div class="kpi">${st.kept_wav_count}</div><div class="muted">${(st.kept_wav_files || []).join(', ') || 'keine'}</div></div>
      `;

        const form = document.getElementById('cfgForm');
        if (form && cfg && typeof cfg === 'object') {
          for (const [k, v] of Object.entries(cfg)) {
            if (form.elements[k]) form.elements[k].value = v;
          }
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
            return `<tr><td>#${idx + 1}</td><td><strong>${rew}</strong></td><td>${h.role || '-'}</td><td>${h.dsp_module || '-'}</td><td>${h.pattern_sig || '-'}</td><td class="muted">${h.kept_wav_path || '-'}</td></tr>`;
          }).join('') || '<tr><td colspan="6" class="muted">Noch keine WAV-Evaluations vorhanden.</td></tr>';
        }

        const modsEl = document.getElementById('modulesBody');
        if (modsEl) {
          modsEl.innerHTML = (st.modules || []).map(m => {
            const isQ = Number(m.quarantined) === 1;
            const badge = isQ ? '<span class="pill q-bad">QUARANTÄNE</span>' : '<span class="pill q-ok">AKTIV</span>';
            const btn = isQ ? `<button onclick="releaseQuarantine('${m.module_name}')">Lösen</button>` : '-';
            return `<tr><td><strong>${m.module_name}</strong></td><td>${m.runs}</td><td>${m.successes} / ${m.failures}</td><td>${Number(m.avg_reward).toFixed(3)}</td><td>${Number(m.best_reward).toFixed(3)}</td><td>${badge}</td><td>${btn}</td></tr>`;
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
      const payload = {
        keep_top: Number(form.keep_top.value),
        quarantine_threshold: Number(form.quarantine_threshold.value),
        quarantine_cooldown_sec: Number(form.quarantine_cooldown_sec.value),
        exploration_weight: Number(form.exploration_weight.value),
        new_module_bonus: Number(form.new_module_bonus.value),
        batch_iterations: Number(form.batch_iterations.value),
        default_profile: form.default_profile.value,
      };
      await api('/api/config', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
      document.getElementById('cfgMsg').textContent = 'Konfiguration gespeichert.';
    }

    async function refreshLoops() {
      const ltype = encodeURIComponent(document.getElementById('loopFilterType')?.value || '');
      const style = encodeURIComponent(document.getElementById('loopFilterStyle')?.value || '');
      const data = await api(`/api/loops?loop_type=${ltype}&style=${style}&limit=40`);
      const byTypeHtml = (data.by_type || []).map(x => `<span class="pill q-ok">${x.loop_type}: ${x.count}</span>`).join('');
      const topStyleHtml = (data.top_styles || []).slice(0, 6).map(x => `<span class="pill">${x.style} (${x.count})</span>`).join('');
      const statsEl = document.getElementById('loopStatsBox');
      if (statsEl) {
        statsEl.innerHTML = `<div style="margin-bottom:6px;"><strong>Loops gesamt: ${data.total_loops ?? 0}</strong> &nbsp; ${byTypeHtml}</div><div class="muted">Top-Stile: ${topStyleHtml || '-'}</div>`;
      }
      const bodyEl = document.getElementById('loopsBody');
      if (bodyEl) {
        const rows = data.loops || [];
        bodyEl.innerHTML = rows.length
          ? rows.map(lp => `<tr><td>${lp.id}</td><td><strong>${lp.name}</strong></td><td>${lp.loop_type || '-'}</td><td>${lp.style || '-'}</td><td>${Number(lp.bpm || 0).toFixed(1)}</td><td>${lp.energy_score != null ? Number(lp.energy_score).toFixed(3) : '-'}</td><td>${lp.step_density != null ? Number(lp.step_density).toFixed(2) : '-'}</td><td>${lp.offbeat_ratio != null ? Number(lp.offbeat_ratio).toFixed(2) : '-'}</td><td>${lp.pitch_span ?? '-'}</td><td class="muted">${lp.pattern_sig || '-'}</td></tr>`).join('')
          : '<tr><td colspan="10" class="muted">Keine passenden Loops gefunden.</td></tr>';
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

    const savedTab = (() => { try { return localStorage.getItem('synapsbrain_active_tab') || 'overview'; } catch (_) { return 'overview'; } })();
    switchTab(savedTab);
    refreshAll();
    setInterval(refreshAll, 5000);
  </script>

<div id="workerControl" style="border:1px solid #444;border-radius:8px;padding:12px;margin:12px 0;background:#181a1f;color:#eee;font-family:sans-serif;">
  <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;justify-content:space-between;">
    <div>
      <strong>24/7 Worker (synapsbrain-worker.service):</strong>
      <span id="wkBadge" style="padding:2px 8px;border-radius:4px;background:#333;margin-left:6px;">lade...</span>
      <span id="wkMeta" style="opacity:0.75;font-size:0.9em;margin-left:8px;"></span>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
      <button type="button" onclick="wkControl('stop')">Pause (Stop)</button>
      <button type="button" onclick="wkControl('start')">Start</button>
      <button type="button" onclick="wkControl('restart')">Restart</button>
      <label style="margin-left:8px;font-size:0.9em;">Batch Iters:
        <input id="wkBatchIters" type="number" min="1" max="200" value="10" style="width:64px;padding:2px 4px;background:#111;color:#eee;border:1px solid #555;border-radius:4px;">
      </label>
      <button type="button" onclick="wkRunBatch()">Run Batch</button>
    </div>
  </div>
  <div id="wkBatchState" style="margin-top:8px;font-size:0.9em;opacity:0.9;"></div>
  <pre id="wkLogs" style="margin-top:8px;max-height:170px;overflow:auto;background:#101216;padding:8px;border-radius:6px;font-size:12px;line-height:1.35;"></pre>
</div>
<script>
async function refreshWorkerUI() {
  try {
    const res = await fetch('/api/worker/status');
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
      logsEl.textContent = data.logs.join('\n');
      logsEl.scrollTop = logsEl.scrollHeight;
    }
  } catch (e) {}
}
async function wkControl(action) {
  await fetch('/api/worker/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action})
  });
  setTimeout(refreshWorkerUI, 400);
}
async function wkRunBatch() {
  const inp = document.getElementById('wkBatchIters');
  const iterations = inp ? parseInt(inp.value, 10) : 10;
  await fetch('/api/worker/batch', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({iterations})
  });
  setTimeout(refreshWorkerUI, 300);
}
refreshWorkerUI();
setInterval(refreshWorkerUI, 4000);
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

    db_counts = {"decision_rows": None, "wav_evaluation_rows": None}
    try:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            cur = conn.execute("SELECT COUNT(*) FROM brain_decisions")
            db_counts["decision_rows"] = int(cur.fetchone()[0])
            cur = conn.execute("SELECT COUNT(*) FROM wav_evaluations")
            db_counts["wav_evaluation_rows"] = int(cur.fetchone()[0])
        finally:
            conn.close()
    except Exception:
        pass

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

def control_worker(self, action: str) -> dict[str, Any]:
    self._init_worker_state()
    act = str(action or "").strip().lower()
    if act not in ("start", "stop", "restart"):
        raise ValueError(f"Ungültige Worker-Aktion: {action}")
    service_name = "synapsbrain-worker.service"
    res = subprocess.run(
        ["systemctl", act, service_name],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return {
        "action": act,
        "returncode": res.returncode,
        "stdout": (res.stdout or "").strip(),
        "stderr": (res.stderr or "").strip(),
        "status": self.get_worker_status(),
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

        db_counts: dict[str, int | None] = {"decision_rows": None, "wav_evaluation_rows": None}
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            try:
                cur = conn.execute("SELECT COUNT(*) FROM brain_decisions")
                db_counts["decision_rows"] = int(cur.fetchone()[0])
                cur = conn.execute("SELECT COUNT(*) FROM wav_evaluations")
                db_counts["wav_evaluation_rows"] = int(cur.fetchone()[0])
            finally:
                conn.close()
        except Exception:
            pass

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

    def control_worker(self, action: str) -> dict[str, Any]:
        self._init_worker_state()
        act = str(action or "").strip().lower()
        if act not in ("start", "stop", "restart"):
            raise ValueError(f"Ungültige Worker-Aktion: {action}")
        service_name = "synapsbrain-worker.service"
        res = subprocess.run(
            ["systemctl", act, service_name],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return {
            "action": act,
            "returncode": res.returncode,
            "stdout": (res.stdout or "").strip(),
            "stderr": (res.stderr or "").strip(),
            "status": self.get_worker_status(),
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
            self.wfile.write(raw)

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
            elif parsed.path == "/api/loops/curation":
                self._send_json(200, backend.get_curation_status())
            elif parsed.path == "/api/loops":
                ltype = str((qs.get("loop_type") or [""])[0])
                style = str((qs.get("style") or [""])[0])
                limit = int((qs.get("limit") or ["40"])[0])
                self._send_json(200, backend.get_loops_overview(style=style, loop_type=ltype, limit=limit))
            elif parsed.path == "/api/worker/status":
                self._send_json(200, backend.get_worker_status())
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
            if parsed.path == "/api/config":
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
            elif parsed.path == "/api/worker/control":
                try:
                    res = backend.control_worker(str(body.get("action") or ""))
                    self._send_json(200, {"ok": res["returncode"] == 0, "result": res})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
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
