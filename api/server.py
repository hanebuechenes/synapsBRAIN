from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

BASE_DIR = Path("/opt/synapsBrain")
if str(BASE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "src"))
from tensor_engine import backfill_tensors_and_qd, ensure_tensor_v2_schema
from interlock_matcher import run_interlock_matching
from bundle_solver import solve_bundles
from automation_lanes import query_track_automation, record_automation_feedback, upsert_track_automation
UI_DIR = BASE_DIR / "ui"
DATA_DIR = BASE_DIR / "data"
TOP_WAVS_DIR = DATA_DIR / "top_wavs"
DB_PATH = DATA_DIR / "synaps_brain.db"
CFG_PATH = DATA_DIR / "admin_config.json"
DROPIN_PATH = Path("/etc/systemd/system/synapsbrain-worker.service.d/zz-admin-tuning.conf")
PATTERN_DROPIN_PATH = Path("/etc/systemd/system/synapsbrain-pattern-worker.service.d/admin-tuning.conf")

UNIT_RE = re.compile(r"^synaps[a-zA-Z0-9_-]*\.(service|timer)$")
ALLOWED_ACTIONS = {"start", "stop", "restart"}

DEFAULT_CFG: dict[str, Any] = {
    "keep_top": 250,
    "min_keep_reward": 0.5,
    "keep_per_role": 1,
    "keep_decisions": 10000,
    "batch_iterations": 96,
    "pattern_batch_size": 400,
    "pattern_interval_sec": 2.0,
    "loop_sleep_sec": 0.35,
    "promote_enabled": True,
    "promote_pool_limit": 100,
    "promote_top_k": 10,
    "promote_min_score": 0.0,
    "prune_low_energy_below": 0.08,
    "max_generated_per_cycle": 6,
    "min_per_bucket": 3,
    "selector_pool_size": 32,
    "selector_query_limit": 256,
    "loop_selector_enabled": 1,
    "loop_selector_type": "auto",
    "loop_selector_style": "deep_techno",
    "loop_selector_min_energy": 0.25,
    "loop_selector_bpm_tol": 6.0,
    "loop_selector_mode": "diverse",
    "trim_trailing_silence_enabled": False,
    "quarantine_threshold": 3,
    "quarantine_cooldown_sec": 900.0,
    "exploration_weight": 1.35,
    "new_module_bonus": 2.5,
    "default_profile": "deep_techno",
    "seed_mode": "random",
    "selection_mode": "diverse",
    "generator_bars": [2, 4, 8, 16, 32, 64],
    "loop_duration_scale": {
        "bassline": 1.0,
        "chord_stab": 1.0,
        "melody": 1.0,
        "rhythm": 1.0,
    },
}


def is_allowed_unit(unit: str) -> bool:
    return bool(UNIT_RE.match(unit or ""))


def load_config() -> dict[str, Any]:
    merged = dict(DEFAULT_CFG)
    if CFG_PATH.exists():
        try:
            disk = json.loads(CFG_PATH.read_text(encoding="utf-8"))
            if isinstance(disk, dict):
                merged.update(disk)
        except Exception:
            pass
    return merged


def save_config(patch: dict[str, Any]) -> dict[str, Any]:
    cfg = load_config()
    for k, v in patch.items():
        if k in DEFAULT_CFG:
            cfg[k] = v
    bars = cfg.get("generator_bars")
    if isinstance(bars, list):
        clean = sorted({int(b) for b in bars if int(b) in {2, 4, 8, 16, 32, 64}})
        cfg["generator_bars"] = clean or [2, 4, 8, 16, 32, 64]
    CFG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def _ro_conn() -> sqlite3.Connection | None:
    if not DB_PATH.exists():
        return None
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5.0)


def query_status() -> dict[str, Any]:
    out: dict[str, Any] = {
        "db_path": str(DB_PATH),
        "db_mb": round(DB_PATH.stat().st_size / (1024 * 1024), 2) if DB_PATH.exists() else 0.0,
        "wal_mb": round(Path(f"{DB_PATH}-wal").stat().st_size / (1024 * 1024), 2)
        if Path(f"{DB_PATH}-wal").exists()
        else 0.0,
        "loops_total": 0,
        "loops_by_type": {},
        "loops_by_bars": {},
        "pattern_candidates_total": 0,
        "pattern_candidates_by_status": {},
        "wav_evaluations": 0,
    }
    conn = _ro_conn()
    if not conn:
        return out
    try:
        cur = conn.cursor()
        out["loops_total"] = cur.execute("SELECT COUNT(*) FROM loops").fetchone()[0]
        out["loops_by_type"] = dict(
            cur.execute("SELECT loop_type, COUNT(*) FROM loops GROUP BY loop_type ORDER BY COUNT(*) DESC").fetchall()
        )
        out["loops_by_bars"] = {
            str(k): v
            for k, v in cur.execute("SELECT bars, COUNT(*) FROM loops GROUP BY bars ORDER BY bars").fetchall()
        }
        out["pattern_candidates_total"] = cur.execute("SELECT COUNT(*) FROM pattern_candidates").fetchone()[0]
        out["pattern_candidates_by_status"] = dict(
            cur.execute("SELECT status, COUNT(*) FROM pattern_candidates GROUP BY status").fetchall()
        )
        try:
            out["wav_evaluations"] = cur.execute("SELECT COUNT(*) FROM wav_evaluations").fetchone()[0]
        except sqlite3.Error:
            out["wav_evaluations"] = 0
    finally:
        conn.close()
    return out


def _attach_loop_automation_api(db_path, rows):
    import sys
    src_dir = str(Path(__file__).resolve().parent.parent / 'src')
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    try:
        import admin_panel
        backend_cls = getattr(admin_panel, 'BrainAdminBackend', None) or getattr(admin_panel, 'AdminBackend', None)
        if backend_cls is None:
            return rows
        return backend_cls._attach_loop_automation(db_path, rows)
    except Exception:
        return rows

def query_loops(loop_type: str = "", style: str = "", bars: str = "", limit: int = 120) -> list[dict[str, Any]]:
    conn = _ro_conn()
    if not conn:
        _rows = []
        return _attach_loop_automation_api(DB_PATH, _rows) if isinstance(_rows, list) else _rows
    try:
        sql = "SELECT id, name, loop_type, style, bpm, bars, energy_score FROM loops WHERE 1=1"
        params: list[Any] = []
        if loop_type:
            sql += " AND loop_type = ?"
            params.append(loop_type)
        if style:
            sql += " AND style LIKE ?"
            params.append(f"%{style}%")
        if bars:
            sql += " AND bars = ?"
            params.append(int(bars))
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(500, limit)))
        rows = conn.execute(sql, params).fetchall()
        _rows = [
            {
                "id": r[0],
                "name": r[1],
                "loop_type": r[2],
                "style": r[3],
                "bpm": r[4],
                "bars": r[5],
                "energy_score": r[6],
            }
            for r in rows
        ]
        return _attach_loop_automation_api(DB_PATH, _rows) if isinstance(_rows, list) else _rows
    finally:
        conn.close()


def query_wavs(limit: int = 120) -> list[dict[str, Any]]:
    if not TOP_WAVS_DIR.exists():
        return []
    files = sorted(TOP_WAVS_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    return [
        {
            "name": f.name,
            "size_kb": round(f.stat().st_size / 1024, 1),
            "url": f"/api/wavs/file/{f.name}",
        }
        for f in files
    ]


def query_modules() -> list[dict[str, Any]]:
    conn = _ro_conn()
    if not conn:
        return []
    try:
        for tbl in ("dsp_module_registry", "dsp_modules", "module_health", "modules"):
            try:
                cols = [c[1] for c in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
                if cols:
                    rows = conn.execute(f"SELECT * FROM {tbl} LIMIT 200").fetchall()
                    return [dict(zip(cols, r)) for r in rows]
            except sqlite3.Error:
                continue
        return []
    finally:
        conn.close()


def discover_synaps_units() -> list[str]:
    proc = subprocess.run(
        ["systemctl", "list-units", "--type=service,timer", "--all", "synaps*", "--no-legend", "--no-pager"],
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    units: list[str] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if parts and is_allowed_unit(parts[0]):
            units.append(parts[0])
    return sorted(set(units))



def query_plugins() -> list[dict[str, Any]]:
    plugin_dir = BASE_DIR / "generator_plugins"
    if not plugin_dir.exists():
        return []
    out = []
    for item in sorted(plugin_dir.iterdir(), key=lambda x: x.name.lower()):
        if item.name.startswith("__"):
            continue
        out.append({
            "name": item.name,
            "kind": "pack" if item.is_dir() else "script",
            "size_bytes": item.stat().st_size if item.is_file() else 0,
        })
    return out

def query_track_profiles() -> list[dict[str, Any]]:
    conn = _ro_conn()
    if not conn:
        return []
    try:
        cols = [c[1] for c in conn.execute("PRAGMA table_info(track_steering_profiles)").fetchall()]
        if not cols:
            return []
        rows = conn.execute("SELECT * FROM track_steering_profiles LIMIT 100").fetchall()
        return [dict(zip(cols, r)) for r in rows]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def query_tensor_summary() -> dict[str, Any]:
    conn = _ro_conn()
    if not conn:
        return {"tensors": [], "qd_cells": [], "experiments": []}
    try:
        tensors, qd_cells, exps = [], [], []
        try:
            cols = [c[1] for c in conn.execute("PRAGMA table_info(pattern_tensors)").fetchall()]
            if cols:
                keep = [c for c in cols if c != "tensor_f32"]
                rows = conn.execute(f"SELECT {','.join(keep)} FROM pattern_tensors ORDER BY updated_at DESC LIMIT 80").fetchall()
                tensors = [dict(zip(keep, r)) for r in rows]
        except sqlite3.Error:
            pass
        try:
            cols = [c[1] for c in conn.execute("PRAGMA table_info(qd_archive)").fetchall()]
            if cols:
                rows = conn.execute(f"SELECT {','.join(cols)} FROM qd_archive ORDER BY qd_score DESC LIMIT 80").fetchall()
                qd_cells = [dict(zip(cols, r)) for r in rows]
        except sqlite3.Error:
            pass
        try:
            rows = conn.execute(
                """
                SELECT experiment_id, COUNT(*) AS n, ROUND(AVG(hypothesis_score),4) AS avg_h,
                       ROUND(AVG(delta_score),4) AS avg_delta
                FROM shadow_experiments
                GROUP BY experiment_id
                ORDER BY experiment_id
                """
            ).fetchall()
            exps = [{"experiment_id": r[0], "samples": r[1], "avg_score": r[2], "avg_delta": r[3]} for r in rows]
        except sqlite3.Error:
            pass
        return {"tensors": tensors, "qd_cells": qd_cells, "experiments": exps}
    finally:
        conn.close()


def query_interlock_summary() -> dict[str, Any]:
    conn = _ro_conn()
    if not conn:
        return {"links": [], "control_loops": []}
    try:
        links, controls = [], []
        try:
            rows = conn.execute(
                """
                SELECT src_loop_id, dst_loop_id, relation, lag_steps, compat_score,
                       cross_corr, transfer_entropy, masking_penalty, bundle_id, experiment_id
                FROM loop_links_v2
                ORDER BY compat_score DESC, updated_at DESC
                LIMIT 60
                """
            ).fetchall()
            cols = ["src_loop_id","dst_loop_id","relation","lag_steps","compat_score","cross_corr","transfer_entropy","masking_penalty","bundle_id","experiment_id"]
            links = [dict(zip(cols, r)) for r in rows]
        except sqlite3.Error:
            pass
        try:
            rows = conn.execute(
                """
                SELECT id, name, control_type, target_param, style, bpm, bars, polarity
                FROM control_loops
                ORDER BY id DESC
                LIMIT 40
                """
            ).fetchall()
            cols = ["id","name","control_type","target_param","style","bpm","bars","polarity"]
            controls = [dict(zip(cols, r)) for r in rows]
        except sqlite3.Error:
            pass
        return {"links": links, "control_loops": controls}
    finally:
        conn.close()


def query_bundle_summary() -> dict[str, Any]:
    conn = _ro_conn()
    if not conn:
        return {"bundles": []}
    try:
        rows = conn.execute(
            """
            SELECT bundle_id, name, style_primary, bpm, bars,
                   rhythm_loop_id, bass_loop_id, harmonic_loop_id, control_loop_id,
                   bundle_score, interlock_avg, diversity_score, snapshot_json
            FROM track_bundles
            ORDER BY bundle_score DESC, bars DESC
            LIMIT 40
            """
        ).fetchall()
        cols = [
            "bundle_id","name","style_primary","bpm","bars",
            "rhythm_loop_id","bass_loop_id","harmonic_loop_id","control_loop_id",
            "bundle_score","interlock_avg","diversity_score","snapshot_json"
        ]
        out = []
        for r in rows:
            d = dict(zip(cols, r))
            try:
                snap = json.loads(d.pop("snapshot_json") or "{}")
            except Exception:
                snap = {}
            d["deterministic_hash"] = snap.get("deterministic_hash", "")
            d["video_renderer_mode"] = snap.get("video_renderer_mode", "timeline_signal_only")
            out.append(d)
        return {"bundles": out}
    except sqlite3.Error:
        return {"bundles": []}
    finally:
        conn.close()

def query_workers() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for unit in discover_synaps_units():
        kind = "timer" if unit.endswith(".timer") else "service"
        props = "ActiveState,SubState,MainPID,ExecStart,DropInPaths,NextElapseUSecRealtime"
        p = subprocess.run(
            ["systemctl", "show", unit, "--no-pager", "-p", props],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        kv: dict[str, str] = {}
        for line in p.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k] = v
        rows.append(
            {
                "unit": unit,
                "kind": kind,
                "active": kv.get("ActiveState", "unknown"),
                "substate": kv.get("SubState", "unknown"),
                "pid": int(kv.get("MainPID", "0") or 0),
                "exec_start": kv.get("ExecStart", ""),
                "dropins": [d for d in kv.get("DropInPaths", "").split() if d],
                "next_elapse": kv.get("NextElapseUSecRealtime", ""),
            }
        )
    return rows


def read_dropins_preview() -> dict[str, str]:
    files = [
        DROPIN_PATH,
        PATTERN_DROPIN_PATH,
        Path("/etc/systemd/system/synapsbrain-worker.service.d/keep-dir.conf"),
        Path("/etc/systemd/system/synapsbrain-worker.service.d/zz-fast-restart.conf"),
    ]
    out: dict[str, str] = {}
    for fp in files:
        if fp.exists():
            try:
                out[str(fp)] = fp.read_text(encoding="utf-8")
            except Exception as exc:
                out[str(fp)] = f"<read error: {exc}>"
    return out



def set_lane_flags(db_path, payload):
    import sqlite3
    bid = str(payload.get("bundle_id") or "").strip()
    lid = str(payload.get("lane_id") or "").strip()
    if not bid or not lid:
        return {"ok": False, "error": "bundle_id and lane_id required"}
    locked = 1 if payload.get("locked") else 0
    muted = 1 if payload.get("muted") else 0
    enabled = 0 if muted else (1 if payload.get("enabled", True) else 0)
    params = [locked]
    params.append(muted)
    
    params.extend([bid, lid])
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        cur = conn.execute(
            "UPDATE track_automation_lanes SET locked=?, muted=?, updated_at=datetime('now') WHERE bundle_id=? AND lane_id=?",
            params,
        )
        conn.commit()
        return {"ok": cur.rowcount > 0, "updated": cur.rowcount, "bundle_id": bid, "lane_id": lid, "locked": bool(locked), "muted": bool(muted), "enabled": bool(enabled)}
    finally:
        conn.close()
class SynapsHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(UI_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query or "")

        if path == "/api/status":
            self._send_json(200, query_status())
            return
        if path == "/api/config":
            self._send_json(200, {"config": load_config()})
            return
        if path == "/api/workers":
            self._send_json(200, {"workers": query_workers(), "dropins": read_dropins_preview()})
            return
        if path == "/api/loops":
            self._send_json(
                200,
                {
                    "loops": query_loops(
                        loop_type=(qs.get("type") or [""])[0],
                        style=(qs.get("style") or [""])[0],
                        bars=(qs.get("bars") or [""])[0],
                        limit=int((qs.get("limit") or ["120"])[0]),
                    )
                },
            )
            return
        if path == "/api/wavs":
            self._send_json(200, {"wavs": query_wavs()})
            return
        if path.startswith("/api/wavs/file/"):
            fname = Path(path.split("/api/wavs/file/", 1)[1]).name
            target = TOP_WAVS_DIR / fname
            if not target.exists() or target.parent != TOP_WAVS_DIR:
                self._send_json(404, {"error": "wav not found"})
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/plugins":
            self._send_json(200, {"plugins": query_plugins()})
            return
        if path == "/api/tensors":
            self._send_json(200, query_tensor_summary())
            return
        if path.startswith("/api/bundles/") and path.endswith("/snapshot"):
            b_id = path[len("/api/bundles/"):-len("/snapshot")].strip("/")
            conn = _ro_conn()
            if not conn:
                self._send_json(503, {"error": "db unavailable"})
                return
            try:
                row = conn.execute("SELECT snapshot_json FROM track_bundles WHERE bundle_id = ?", (b_id,)).fetchone()
            finally:
                conn.close()
            if not row:
                self._send_json(404, {"error": "bundle not found"})
                return
            try:
                snap = json.loads(row[0] or "{}")
            except Exception:
                snap = {}
            self._send_json(200, snap)
            return
        if path == "/api/track/automation":
            qs = parse_qs(parsed.query)
            self._send_json(200, query_track_automation(DB_PATH, bundle_id=(qs.get("bundle_id") or [None])[0], track_role=(qs.get("track_role") or [None])[0]))
            return
        if path == "/api/bundles":
            self._send_json(200, query_bundle_summary())
            return
        if path == "/api/interlock":
            self._send_json(200, query_interlock_summary())
            return
        if path == "/api/track/profiles":
            self._send_json(200, {"profiles": query_track_profiles()})
            return
        if path == "/api/modules":
            self._send_json(200, {"modules": query_modules()})
            return
        if path.startswith("/api/workers/") and path.endswith("/logs"):
            parts = path.strip("/").split("/")
            unit = parts[2] if len(parts) >= 4 else ""
            if not is_allowed_unit(unit):
                self._send_json(400, {"error": "unit not allowed"})
                return
            lines = max(10, min(500, int((qs.get("lines") or ["150"])[0])))
            proc = subprocess.run(
                ["journalctl", "-u", unit, "-n", str(lines), "--no-pager", "-o", "short-iso"],
                capture_output=True,
                text=True,
                timeout=6.0,
            )
            txt = proc.stdout if proc.returncode == 0 else (proc.stderr or proc.stdout)
            self._send_json(200, {"unit": unit, "lines": lines, "text": txt})
            return

        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/config":
            cfg = save_config(self._read_json())
            self._send_json(200, {"ok": True, "config": cfg})
            return
        if parsed.path == "/api/workers/tuning":
            data = self._read_json()
            iters = max(1, min(2000, int(data.get("iterations", 96) or 96)))
            keep_top = max(0, min(5000, int(data.get("keep_top", 250) or 250)))
            keep_dec = max(100, min(250000, int(data.get("keep_decisions", 10000) or 10000)))
            sleep_sec = max(0.0, min(30.0, float(data.get("sleep_sec", 0.35))))
            restart_wav = bool(data.get("restart", True))

            DROPIN_PATH.parent.mkdir(parents=True, exist_ok=True)
            content = (
                "[Service]\n"
                "ExecStart=\n"
                f"ExecStart=/opt/synapsNEURO/.venv/bin/python -m src.self_play_learner "
                f"--db /opt/synapsBrain/data/synaps_brain.db --iterations {iters} "
                f"--keep-top {keep_top} --keep-dir /opt/synapsBrain/data/top_wavs "
                f"--keep-decisions {keep_dec} "
                '--render-cmd "/opt/synapsNEURO/.venv/bin/python /opt/synapsDSP/scripts/render_offline.py '
                '--pattern-json {pattern_json} --wav-out {wav_out}" '
                f"--loop --sleep {sleep_sec}\n"
            )
            DROPIN_PATH.write_text(content, encoding="utf-8")

            p_batch = max(10, min(5000, int(data.get("pattern_batch_size", 400) or 400)))
            p_int = max(0.25, min(60.0, float(data.get("pattern_interval_sec", 2.0))))
            PATTERN_DROPIN_PATH.parent.mkdir(parents=True, exist_ok=True)
            p_content = (
                "[Service]\n"
                "ExecStart=\n"
                f"ExecStart=/opt/synapsNEURO/.venv/bin/python -m src.pattern_worker "
                f"--db /opt/synapsBrain/data/synaps_brain.db --batch-size {p_batch} --interval {p_int}\n"
            )
            PATTERN_DROPIN_PATH.write_text(p_content, encoding="utf-8")

            subprocess.run(["systemctl", "daemon-reload"], check=False, timeout=10)
            if restart_wav:
                subprocess.run(["systemctl", "restart", "synapsbrain-worker.service"], check=False, timeout=20)
            if bool(data.get("restart_pattern", False)):
                subprocess.run(["systemctl", "restart", "synapsbrain-pattern-worker.service"], check=False, timeout=20)
            self._send_json(200, {"ok": True})
            return
        if parsed.path == "/api/tensors/backfill":
            data = self._read_json()
            res = backfill_tensors_and_qd(DB_PATH, limit=int(data.get("limit", 300) or 300))
            self._send_json(200, res)
            return
        if parsed.path == "/api/bundles/solve":
            data = self._read_json()
            res = solve_bundles(DB_PATH, limit_bundles=int(data.get("limit_bundles", 24) or 24), annealing_steps=int(data.get("annealing_steps", 200) or 200))
            self._send_json(200, res)
            return
        if parsed.path == "/api/track/automation":
            r = upsert_track_automation(DB_PATH, self._read_json())
            self._send_json(200 if r.get("ok") else 400, r)
            return
        if parsed.path == "/api/track/automation/flags":
            r = set_lane_flags(str(DB_PATH), self._read_json())
            self._send_json(200 if r.get("ok") else 400, r)
            return
        if parsed.path == "/api/track/automation/feedback":
            r = record_automation_feedback(DB_PATH, self._read_json())
            self._send_json(200 if r.get("ok") else 400, r)
            return
        if parsed.path == "/api/interlock/run":
            data = self._read_json()
            res = run_interlock_matching(DB_PATH, limit_loops=int(data.get("limit_loops", 160) or 160))
            self._send_json(200, res)
            return
        if parsed.path == "/api/db/checkpoint":
            conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
            try:
                res = conn.execute("PRAGMA wal_checkpoint(RESTART)").fetchall()
            finally:
                conn.close()
            self._send_json(200, {"ok": True, "checkpoint": res})
            return
        if parsed.path == "/api/modules/clear-quarantine":
            conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
            try:
                cols = [c[1] for c in conn.execute("PRAGMA table_info(dsp_module_registry)").fetchall()]
                changed = 0
                if "quarantined" in cols:
                    cur = conn.execute("UPDATE dsp_module_registry SET quarantined = 0 WHERE quarantined != 0")
                    changed = cur.rowcount
                elif "status" in cols:
                    cur = conn.execute("UPDATE dsp_module_registry SET status = 'active' WHERE status = 'quarantined'")
                    changed = cur.rowcount
                conn.commit()
            finally:
                conn.close()
            self._send_json(200, {"ok": True, "cleared": changed})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/track/automation":
            r = upsert_track_automation(DB_PATH, self._read_json())
            self._send_json(200 if r.get("ok") else 400, r)
            return
        if parsed.path == "/api/track/automation/flags":
            r = set_lane_flags(DB_PATH, self._read_json())
            self._send_json(200 if r.get("ok") else 400, r)
            return
        if parsed.path == "/api/track/automation/feedback":
            r = record_automation_feedback(DB_PATH, self._read_json())
            self._send_json(200 if r.get("ok") else 400, r)
            return
        if parsed.path == "/api/interlock/run":
            data = self._read_json()
            res = run_interlock_matching(DB_PATH, limit_loops=int(data.get("limit_loops", 160) or 160))
            self._send_json(200, res)
            return
        if parsed.path == "/api/tensors/backfill":
            data = self._read_json()
            res = backfill_tensors_and_qd(DB_PATH, limit=int(data.get("limit", 300) or 300))
            self._send_json(200, res)
            return
        parts = parsed.path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "workers"]:
            unit, action = parts[2], parts[3]
            if not is_allowed_unit(unit) or action not in ALLOWED_ACTIONS:
                self._send_json(400, {"error": "invalid unit or action"})
                return
            if unit.endswith(".timer") and action == "restart":
                subprocess.run(["systemctl", "stop", unit], capture_output=True, text=True, timeout=20)
                proc = subprocess.run(["systemctl", "start", unit], capture_output=True, text=True, timeout=20)
            else:
                proc = subprocess.run(["systemctl", action, unit], capture_output=True, text=True, timeout=20)
            self._send_json(
                200 if proc.returncode == 0 else 500,
                {"ok": proc.returncode == 0, "unit": unit, "action": action, "stderr": proc.stderr.strip()},
            )
            return
        self._send_json(404, {"error": "not found"})


def main() -> None:
    host = os.environ.get("SYNAPS_API_HOST", "0.0.0.0")
    port = int(os.environ.get("SYNAPS_API_PORT", "8778"))
    server = ThreadingHTTPServer((host, port), SynapsHandler)
    print(f"SynapsBrain API+UI listening on http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
