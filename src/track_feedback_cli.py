from __future__ import annotations
import argparse, json, sys, urllib.request
from typing import Any

def _req(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))

def main() -> int:
    ap = argparse.ArgumentParser(description="synapsTRACK automation sync & feedback CLI")
    ap.add_argument("--base-url", default="http://127.0.0.1:8777")
    ap.add_argument("--bundle-id", required=True)
    ap.add_argument("--lane-id", default="")
    ap.add_argument("--interlock-delta", type=float, default=0.0)
    ap.add_argument("--masking-delta", type=float, default=0.0)
    ap.add_argument("--clip-samples", type=int, default=0)
    ap.add_argument("--rms-db", type=float, default=-14.0)
    ap.add_argument("--transient-overlap", type=float, default=0.05)
    ap.add_argument("--fetch-only", action="store_true")
    args = ap.parse_args()

    auto = _req(f"{args.base_url.rstrip('/')}/api/track/automation?bundle_id={args.bundle_id}")
    if args.fetch_only or not args.lane_id:
        print(json.dumps(auto, ensure_ascii=False, indent=2))
        return 0

    lane_hash = ""
    for sub in auto.get("sub_tracks", []):
        if sub.get("lane_id") == args.lane_id:
            lane_hash = str(sub.get("lane_hash") or "")
            break

    payload = {
        "bundle_id": args.bundle_id,
        "lane_id": args.lane_id,
        "lane_hash": lane_hash,
        "experiment_id": "track_cli_v1",
        "interlock_delta": args.interlock_delta,
        "masking_delta": args.masking_delta,
        "clip_samples": args.clip_samples,
        "metrics": {"rms_db": args.rms_db, "transient_overlap": args.transient_overlap},
    }
    res = _req(f"{args.base_url.rstrip('/')}/api/track/automation/feedback", payload)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1

if __name__ == "__main__":
    sys.exit(main())
