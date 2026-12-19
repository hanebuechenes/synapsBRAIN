from __future__ import annotations

import inspect

import json
import sys
import time
from pathlib import Path

BASE = Path("/opt/synapsBrain")
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from src.automation_proposals import generate_proposals_for_bundles
from src.export_synapslabs_manifest import export_manifest
from src.bundle_solver import solve_bundles
from src.interlock_matcher import run_interlock_matching
from src.tensor_engine import backfill_tensors_and_qd


def run_tick(db_path: str = "/opt/synapsBrain/data/synaps_brain.db") -> dict:
    t0 = time.time()
    t_res = backfill_tensors_and_qd(db_path, limit=1500)
    i_res = run_interlock_matching(db_path, limit_loops=160)
    b_res = solve_bundles(db_path, limit_bundles=120, annealing_steps=800)
    p_res = generate_proposals_for_bundles(db_path, limit_bundles=12)
    export_manifest_res = None
    try:
        sig = inspect.signature(export_manifest)
        params = sig.parameters
        if "db_path" in params:
            export_manifest_res = export_manifest(db_path=db_path)
        elif len(params) == 0:
            export_manifest_res = export_manifest()
        else:
            export_manifest_res = export_manifest(db_path)
    except Exception as exc:
        export_manifest_res = {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "elapsed_sec": round(time.time() - t0, 2),
        "tensors": t_res,
        "interlock": {
            "links_written": i_res.get("links_written", 0),
            "seeded_control_loops": i_res.get("seeded_control_loops", 0),
        },
        "bundles": {
            "bundles_written": b_res.get("bundles_written", 0),
        },
        "proposals": {
            "lanes_saved": p_res.get("lanes_saved", 0),
            "lanes_skipped_locked": p_res.get("lanes_skipped_locked", 0),
        },
        "export_manifest": export_manifest_res,
    }


if __name__ == "__main__":
    print(json.dumps(run_tick(), ensure_ascii=False))
