#!/usr/bin/env python3
import sqlite3
import subprocess
import sys
from pathlib import Path

def main() -> int:
    if len(sys.argv) < 5:
        return 2
    ro, mod, pjson, wav = sys.argv[1:5]
    so = ""
    try:
        conn = sqlite3.connect("/opt/synapsBrain/data/synaps_brain.db", timeout=5.0)
        row = conn.execute(
            "SELECT so_path FROM dsp_module_registry WHERE module_name=?",
            (mod,),
        ).fetchone()
        conn.close()
        if row and row[0]:
            so = str(row[0])
    except Exception:
        so = ""

    base = Path("/opt/synapsDSP/modules") / f"{mod}.synapsdsp/bin/linux_x86_64"
    cands = [so, str(base / f"lib{mod}_mod.so"), str(base / f"lib{mod}.so")]
    so_resolved = next((c for c in cands if c and Path(c).exists()), "")
    cmd = ["python3", ro, "--pattern-json", pjson, "--wav-out", wav]
    if so_resolved:
        cmd.extend(["--so-path", so_resolved])
    return subprocess.call(cmd)

if __name__ == "__main__":
    raise SystemExit(main())
