from __future__ import annotations
import json, sqlite3, sys
from pathlib import Path
from typing import Any
BASE = Path("/opt/synapsBrain")
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
try:
    from src.automation_lanes import ensure_automation_schema, upsert_track_automation
except ModuleNotFoundError:
    from automation_lanes import ensure_automation_schema, upsert_track_automation
ROLE_BINDINGS = {
    "rhythm": {"dsp_module": "transient_bus", "param_key": "drive_mix", "param_index": 1, "unit": "norm", "range": [0.0, 1.0], "default": 0.25, "curve_mapping": "linear", "slew_ms": 6.0, "target_domain": "dsp_and_signal", "priority": 110},
    "bassline": {"dsp_module": "filter_svf", "param_key": "cutoff", "param_index": 2, "unit": "hz", "range": [45.0, 4200.0], "default": 320.0, "curve_mapping": "log", "slew_ms": 12.0, "target_domain": "dsp_and_signal", "priority": 120},
    "harmonic": {"dsp_module": "dub_chord", "param_key": "send_delay", "param_index": 4, "unit": "norm", "range": [0.0, 1.0], "default": 0.35, "curve_mapping": "smooth_slew", "slew_ms": 18.0, "target_domain": "dsp_and_signal", "priority": 100},
    "master_bus": {"dsp_module": "master_tone", "param_key": "tilt_db", "param_index": 0, "unit": "db", "range": [-4.0, 4.0], "default": 0.0, "curve_mapping": "linear", "slew_ms": 25.0, "target_domain": "signal_only", "priority": 90},
}
def _fetch_link_metrics(conn, src_id, dst_id):
    if not src_id or not dst_id:
        return {"compat": 0.5, "lag_bars": 0.0, "masking": 0.0, "te": 0.5}
    row = conn.execute("SELECT compat_score, lag_steps, masking_penalty, transfer_entropy FROM loop_links_v2 WHERE (src_loop_id=? AND dst_loop_id=?) OR (src_loop_id=? AND dst_loop_id=?) ORDER BY compat_score DESC LIMIT 1", (src_id, dst_id, dst_id, src_id)).fetchone()
    if not row:
        return {"compat": 0.5, "lag_bars": 0.0, "masking": 0.0, "te": 0.5}
    return {"compat": float(row["compat_score"] or 0.5), "lag_bars": round(float(row["lag_steps"] or 0.0) / 16.0, 3), "masking": float(row["masking_penalty"] or 0.0), "te": float(row["transfer_entropy"] or 0.5)}
def _fetch_control_loop(conn, ctrl_id):
    if not ctrl_id:
        return None
    row = conn.execute("SELECT id, control_type, target_param, polarity, bars FROM control_loops WHERE id=?", (ctrl_id,)).fetchone()
    return dict(row) if row else None
def _build_keyframes(bars, role, compat, masking, polarity):
    b_mid, b_peak, b_tail = max(1, bars // 2), max(2, (bars * 3) // 4), max(3, bars - 2)
    sign = -1.0 if polarity == "bipolar_inv" else 1.0
    c = lambda x: round(max(0.05, min(0.95, x)), 4)
    if role == "rhythm":
        base, peak = c(0.45 - 0.25 * masking), c(0.72 - 0.20 * masking)
        return [{"bar": 0, "step": 0.0, "value": c(base * 0.7), "curve_type": "step"}, {"bar": max(1, bars // 8), "step": 0.0, "value": base, "curve_type": "linear"}, {"bar": b_peak, "step": 0.0, "value": peak, "curve_type": "smooth_slew"}, {"bar": b_tail, "step": 0.0, "value": c(base * 0.65), "curve_type": "linear"}]
    if role == "bassline":
        return [{"bar": 0, "step": 0.0, "value": c(0.22 + 0.10 * compat - 0.15 * masking), "curve_type": "smooth_slew"}, {"bar": b_mid, "step": 0.0, "value": c(0.50 + 0.15 * compat * sign), "curve_type": "smooth_slew"}, {"bar": b_peak, "step": 0.0, "value": c(0.76 - 0.15 * masking), "curve_type": "smooth_slew"}, {"bar": b_tail, "step": 0.0, "value": c(0.25 + 0.10 * compat), "curve_type": "linear"}]
    if role == "harmonic":
        start = c(0.15 + 0.15 * compat)
        return [{"bar": 0, "step": 0.0, "value": start, "curve_type": "smooth_slew"}, {"bar": b_mid, "step": 0.0, "value": c(0.44 + 0.12 * compat), "curve_type": "smooth_slew"}, {"bar": b_peak, "step": 0.0, "value": c(0.68 - 0.18 * masking), "curve_type": "smooth_slew"}, {"bar": b_tail, "step": 0.0, "value": c(start * 0.8), "curve_type": "linear"}]
    return [{"bar": 0, "step": 0.0, "value": 0.45, "curve_type": "linear"}, {"bar": b_peak, "step": 0.0, "value": c(0.58 - 0.10 * masking), "curve_type": "smooth_slew"}, {"bar": b_tail, "step": 0.0, "value": 0.42, "curve_type": "linear"}]
def generate_proposals_for_bundles(db_path="/opt/synapsBrain/data/synaps_brain.db", *, limit_bundles=12, dry_run=False):
    p = Path(db_path)
    if not p.exists():
        return {"ok": False, "error": "db missing"}
    conn = sqlite3.connect(str(p), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        ensure_automation_schema(conn)
        bundles = conn.execute("SELECT bundle_id, bars, rhythm_loop_id, bass_loop_id, harmonic_loop_id, control_loop_id FROM track_bundles ORDER BY bundle_score DESC, bars DESC LIMIT ?", (max(1, min(100, int(limit_bundles))),)).fetchall()
        results, saved_total, skipped_total = [], 0, 0
        for b in bundles:
            bundle_id, bars = str(b["bundle_id"]), int(b["bars"] or 32)
            r_id, b_id, h_id, c_id = b["rhythm_loop_id"], b["bass_loop_id"], b["harmonic_loop_id"], b["control_loop_id"]
            ctrl = _fetch_control_loop(conn, c_id)
            polarity = str((ctrl or {}).get("polarity") or "unipolar")
            ctrl_target = str((ctrl or {}).get("target_param") or "cutoff")
            role_pairs = [("rhythm", _fetch_link_metrics(conn, r_id, b_id)), ("bassline", _fetch_link_metrics(conn, r_id, b_id)), ("harmonic", _fetch_link_metrics(conn, r_id, h_id)), ("master_bus", _fetch_link_metrics(conn, b_id, h_id))]
            sub_tracks = []
            for role, m in role_pairs:
                spec = dict(ROLE_BINDINGS[role])
                if role == "bassline" and ctrl_target in ("cutoff", "resonance", "drive"):
                    spec["param_key"] = ctrl_target
                sub_tracks.append({
                    "lane_id": f"prop_{bundle_id}_{role}_{spec['param_key']}", "track_role": role, "enabled": True, "locked": False, "priority": spec["priority"],
                    "binding": {k: spec[k] for k in ("dsp_module", "param_key", "param_index", "unit", "range", "curve_mapping", "default", "slew_ms", "target_domain")},
                    "generator": {"mode": "proposal_v1", "control_loop_id": c_id, "phase_offset_bars": m["lag_bars"], "depth_norm": round(max(0.2, min(0.95, 0.45 + 0.4 * m["te"])), 3), "polarity": polarity},
                    "automation": {"bars": bars, "interp_mode": "smooth_slew", "keyframes": _build_keyframes(bars, role, m["compat"], m["masking"], polarity)},
                    "section_overrides": [{"section": "intro", "scale": 0.65, "bias_norm": -0.05}, {"section": "peak_arc", "scale": 1.15, "bias_norm": 0.05}, {"section": "outro", "scale": 0.70, "bias_norm": -0.05}],
                })
            if dry_run:
                results.append({"bundle_id": bundle_id, "proposed_lanes": len(sub_tracks)})
                continue
            res = upsert_track_automation(str(p), {"bundle_id": bundle_id, "sub_tracks": sub_tracks})
            saved = int(res.get("saved_count", 0))
            skipped = len(res.get("skipped_locked") or [])
            saved_total += saved
            skipped_total += skipped
            results.append({"bundle_id": bundle_id, "saved": saved, "skipped_locked": skipped})
        return {"ok": True, "dry_run": dry_run, "bundles_processed": len(bundles), "lanes_saved": saved_total, "lanes_skipped_locked": skipped_total, "bundles": results}
    finally:
        conn.close()
if __name__ == "__main__":
    print(json.dumps(generate_proposals_for_bundles(limit_bundles=12), ensure_ascii=False, indent=2))
