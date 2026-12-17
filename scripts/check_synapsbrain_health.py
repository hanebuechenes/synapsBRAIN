#!/usr/bin/env python3
"""Vollautomatischer Herz-und-Nieren-Check für synapsBrain & Admin Panel."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("SYNAPSBRAIN_PORT", "8777"))
BASE_URL = f"http://127.0.0.1:{PORT}"
DB_PATH = ROOT / "data" / "synaps_brain.db"


class DomCheckParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[tuple[str, str | None]] = []
        self.ids: set[str] = set()
        self.parent_map: dict[str, str | None] = {}
        self.unclosed_errors: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_dict = dict(attrs)
        el_id = attr_dict.get("id")
        if el_id:
            self.ids.add(el_id)
            parent_id = next((pid for _, pid in reversed(self.stack) if pid), None)
            self.parent_map[el_id] = parent_id
        if tag not in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}:
            self.stack.append((tag, el_id))

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return
        self.unclosed_errors.append(f"Unerwartetes </{tag}>")


def run_cmd(args: list[str]) -> tuple[int, str, str]:
    p = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def http_get(path: str) -> tuple[int, str]:
    req = urllib.request.Request(f"{BASE_URL}{path}", headers={"User-Agent": "synapsbrain-healthcheck/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except Exception as e:
        return 0, str(e)


def main() -> int:
    failures: list[str] = []
    warnings: list[str] = []

    print("=== 1. Python Syntax & Admin Panel Code ===")
    rc, out, err = run_cmd([sys.executable, "-m", "py_compile", "src/admin_panel.py"])
    if rc != 0:
        failures.append(f"py_compile src/admin_panel.py fehlgeschlagen: {err or out}")
    else:
        print("  [OK] py_compile src/admin_panel.py")

    panel_src = (ROOT / "src" / "admin_panel.py").read_text(encoding="utf-8")
    for req_token in ("secTagsQ", "switchTab", "applyTabScope", "patternAnalyzerCard", "view-config", "view-modules"):
        if req_token not in panel_src:
            failures.append(f"Token '{req_token}' fehlt in src/admin_panel.py")
    if not failures:
        print("  [OK] Tab- & Subview-Logik-Tokens vorhanden")

    print("\n=== 2. HTTP-Endpunkte & DOM-Struktur auf Port " + str(PORT) + " ===")
    status, html_body = http_get("/")
    if status != 200 or not html_body:
        failures.append(f"GET / fehlgeschlagen (HTTP {status}): {html_body[:160]}")
    else:
        print(f"  [OK] GET / -> HTTP {status} ({len(html_body)} Bytes)")
        parser = DomCheckParser()
        parser.feed(html_body)

        required_ids = [
            "view-overview",
            "view-loops",
            "view-config",
            "view-modules",
            "patternAnalyzerCard",
            "wavBrowserCard",
            "tagsBox",
            "quarantineBox",
            "cfgForm",
            "workerControl",
        ]
        missing = [eid for eid in required_ids if eid not in parser.ids]
        if missing:
            failures.append(f"Fehlende DOM-IDs im HTML: {missing}")
        else:
            print("  [OK] Alle erwarteten DOM-IDs vorhanden")

        for leaked_id in ("view-config", "view-modules"):
            if parser.parent_map.get(leaked_id) == "patternAnalyzerCard":
                failures.append(f"{leaked_id} steckt noch fälschlich in patternAnalyzerCard")
        if not any("patternAnalyzerCard" in f for f in failures):
            print("  [OK] view-config & view-modules liegen außerhalb von patternAnalyzerCard")

        if parser.unclosed_errors:
            warnings.append(f"HTML-Tag-Hinweise: {parser.unclosed_errors[:5]}")

    for ep in ("/api/status", "/api/wavs?limit=5", "/api/config"):
        st, body = http_get(ep)
        if st != 200:
            failures.append(f"GET {ep} -> HTTP {st}")
            continue
        try:
            parsed = json.loads(body)
            print(f"  [OK] GET {ep} -> HTTP {st} (JSON)")
        except Exception as e:
            failures.append(f"GET {ep} -> ungültiges JSON: {e}")

    print("\n=== 3. SQLite-Datenbank & WAL ===")
    if not DB_PATH.exists():
        failures.append(f"DB nicht gefunden: {DB_PATH}")
    else:
        try:
            conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
            cur = conn.cursor()
            integ = cur.execute("PRAGMA integrity_check;").fetchone()
            jm = cur.execute("PRAGMA journal_mode;").fetchone()
            conn.close()
            if not integ or str(integ[0]).lower() != "ok":
                failures.append(f"SQLite integrity_check fehlgeschlagen: {integ}")
            else:
                print(f"  [OK] SQLite integrity_check=ok, journal_mode={jm[0] if jm else '?'}")
        except Exception as e:
            failures.append(f"SQLite-Prüfung fehlgeschlagen: {e}")

    print("\n=== 4. Systemd-Services & Admin-Panel-Prozess ===")
    rc_ps, out_ps, _ = run_cmd(["ps", "-ef"])
    running_panel = [ln for ln in out_ps.splitlines() if "src.admin_panel" in ln and "grep" not in ln]
    if not running_panel:
        failures.append("Kein laufender src.admin_panel-Prozess gefunden")
    else:
        print(f"  [OK] src.admin_panel läuft ({len(running_panel)} Prozess)")

    for unit in ("synapsbrain-worker.service", "synapsbrain-pattern-worker.service"):
        rc_u, out_u, _ = run_cmd(["systemctl", "is-active", unit])
        print(f"  [INFO] {unit}: {out_u or 'unbekannt'} (rc={rc_u})")

    print("\n=== 5. Git-Status ===")
    rc_g, out_g, err_g = run_cmd(["git", "status", "--short"])
    if rc_g != 0:
        failures.append(f"git status fehlgeschlagen: {err_g}")
    else:
        print(out_g if out_g else "  [OK] Arbeitsverzeichnis sauber")

    for w in warnings:
        print(f"[WARN] {w}")
    for f in failures:
        print(f"[FAIL] {f}")

    if failures:
        print(f"\nERGEBNIS: FEHLGESCHLAGEN ({len(failures)} Fehler)")
        return 1
    print("\nERGEBNIS: ALLES GRÜN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
