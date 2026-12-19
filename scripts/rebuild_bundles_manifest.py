#!/usr/bin/env python3
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from pathlib import Path

DB_PATH = Path("/opt/synapsBrain/data/synaps_brain.db")
OUT_PATH = Path("/opt/synapsBrain/data/synapslabs_bundles_manifest.json")


def main(target_per_style: int = 24, min_loops: int = 4, max_loops: int = 10) -> None:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row

    valid_loops = {
        int(r["id"]): dict(r)
        for r in conn.execute("SELECT id, name, loop_type, style, bpm, bars FROM loops")
    }

    # Nachbar-Loops über loop_links_v2 für 4-10 Loops pro Bundle
    adj: dict[int, list[int]] = defaultdict(list)
    for r in conn.execute(
        "SELECT src_loop_id, dst_loop_id FROM loop_links_v2 ORDER BY compat_score DESC LIMIT 50000"
    ):
        s, d = int(r["src_loop_id"]), int(r["dst_loop_id"])
        if s in valid_loops and d in valid_loops:
            adj[s].append(d)
            adj[d].append(s)

    by_style: dict[str, list[dict]] = defaultdict(list)
    bundles_rows = conn.execute(
        """
        SELECT bundle_id, name, style_primary, bpm, bars,
               rhythm_loop_id, bass_loop_id, harmonic_loop_id, control_loop_id,
               bundle_score, interlock_avg, diversity_score
        FROM track_bundles
        ORDER BY COALESCE(bundle_score, 0) DESC, updated_at DESC
        """
    ).fetchall()
    conn.close()

    for r in bundles_rows:
        st = (r["style_primary"] or "deep_techno").strip().lower()
        by_style[st].append(dict(r))

    out_bundles = []
    for style, rows in sorted(by_style.items()):
        seen_sigs: set[tuple[int, ...]] = set()
        picked = 0
        for row in rows:
            ids: list[int] = []
            for col in ("rhythm_loop_id", "bass_loop_id", "harmonic_loop_id", "control_loop_id"):
                v = row[col]
                if v is not None:
                    iv = int(v)
                    if iv in valid_loops and iv not in ids:
                        ids.append(iv)

            # Mit verlinkten Loops auf 4-10 auffüllen
            for seed_id in list(ids):
                for nxt in adj.get(seed_id, []):
                    if len(ids) >= max_loops:
                        break
                    if nxt not in ids:
                        ids.append(nxt)
                if len(ids) >= max_loops:
                    break

            # Falls immer noch < min_loops, aus gleichem Style auffüllen
            if len(ids) < min_loops:
                for lid, lrec in valid_loops.items():
                    if (lrec.get("style") or "").lower() == style and lid not in ids:
                        ids.append(lid)
                        if len(ids) >= min_loops:
                            break

            if len(ids) < min_loops:
                continue

            sig = tuple(sorted(ids))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)

            bundle_bpm = float(row["bpm"] or 126.0)
            div_score = float(row["diversity_score"] or 0.0)
            b_score = float(row["bundle_score"] or 0.0)
            loop_slice = ids[:max_loops]

            # Quality-Gate: BPM-Plausibilität, Mindest-Diversität & Rollen-Vielfalt
            if not (80.0 <= bundle_bpm <= 180.0):
                continue
            if b_score < 0.50 or div_score < 0.35:
                continue
            bpm_outliers = [
                lid for lid in loop_slice
                if abs(float(valid_loops[lid].get("bpm") or bundle_bpm) - bundle_bpm) > 6.0
            ]
            if len(bpm_outliers) > max(1, len(loop_slice) // 2):
                continue
            types_in_bundle = {
                str(valid_loops[lid].get("loop_type") or "").strip().lower()
                for lid in loop_slice
            }
            if len(types_in_bundle) < 2:
                continue

            out_bundles.append({
                "bundle_id": str(row["bundle_id"]),
                "name": str(row["name"] or row["bundle_id"]),
                "style": style,
                "bpm": bundle_bpm,
                "bars": int(row["bars"] or 4),
                "bundle_score": round(b_score, 4),
                "diversity_score": round(div_score, 4),
                "loop_ids": loop_slice,
            })
            picked += 1
            if picked >= target_per_style:
                break

    payload = {
        "version": 2,
        "source": "track_bundles+loop_links_v2",
        "bundle_count": len(out_bundles),
        "bundles": out_bundles,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sizes = [len(b["loop_ids"]) for b in out_bundles]
    by_out_style: dict[str, set[int]] = defaultdict(set)
    counts_out_style: dict[str, int] = defaultdict(int)
    for b in out_bundles:
        st = b["style"]
        counts_out_style[st] += 1
        by_out_style[st].update(b["loop_ids"])
    print(f"wrote {len(out_bundles)} bundles -> {OUT_PATH} (min={min(sizes or [0])}, max={max(sizes or [0])})")
    for st in sorted(counts_out_style):
        print(f"  {st}: {counts_out_style[st]} bundles, {len(by_out_style[st])} unique loops")


if __name__ == "__main__":
    main()
