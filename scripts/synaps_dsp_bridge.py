#!/usr/bin/env python3
import argparse
import json
import sqlite3
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

BRAIN_URL = "http://10.1.1.190:8766"
DSP_ROOT = Path("/opt/synapsDSP")
HOST_BIN = DSP_ROOT / "build/bin/linux_x86_64/dsp_test_host"
DB_PATH = Path("/opt/synapsBrain/data/synaps_brain.db")


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_module_so(module_name: str, explicit_so: str | None) -> Path | None:
    if explicit_so:
        p = Path(explicit_so)
        return p if p.is_file() else None
    candidate = DSP_ROOT / f"modules/{module_name}.synapsdsp/bin/linux_x86_64/lib{module_name}.so"
    return candidate if candidate.is_file() else None


def is_module_registered(module_name: str) -> bool:
    if not DB_PATH.is_file():
        return True
    try:
        conn = sqlite3.connect(str(DB_PATH), timeout=3.0)
        try:
            row = conn.execute(
                "SELECT 1 FROM dsp_module_registry WHERE module_name = ?",
                (module_name,),
            ).fetchone()
            return row is not None
        finally:
            conn.close()
    except Exception:
        return True


def _merge_param_dict(target: dict[str, float], raw: object) -> None:
    if not isinstance(raw, dict):
        return
    src = raw.get("params") if isinstance(raw.get("params"), dict) else raw
    for k, v in src.items():
        key = str(k).strip()
        if not key:
            continue
        try:
            target[key] = float(v)
        except (TypeError, ValueError):
            continue


def load_base_params(
    preset_path: str | None,
    base_params_path: str | None,
    base_param_args: list[str],
) -> dict[str, float]:
    values: dict[str, float] = {}
    if preset_path:
        try:
            preset_raw = json.loads(Path(preset_path).read_text(encoding="utf-8"))
            _merge_param_dict(values, preset_raw)
        except Exception as exc:
            print(f"[bridge] WARN: could not read preset base params from {preset_path}: {exc}")
    if base_params_path:
        raw = json.loads(Path(base_params_path).read_text(encoding="utf-8"))
        _merge_param_dict(values, raw)
    for item in base_param_args:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            continue
        try:
            values[k] = float(v)
        except ValueError:
            continue
    return values


def main() -> int:
    ap = argparse.ArgumentParser(description="Bridge synapsBrain plan/hints to dsp_test_host and telemetry.")
    ap.add_argument("profile_id", nargs="?", default="deep_techno")
    ap.add_argument("module_name", nargs="?", default="dub_chord")
    ap.add_argument("param_id", nargs="?", default="cutoff")
    ap.add_argument("delta", nargs="?", type=float, default=-0.12)
    ap.add_argument("--apply-hints", action="store_true", help="Apply param_hints even if preserve_module_preset is true.")
    ap.add_argument("--no-preset-bias", action="store_true", help="Pass --no-preset-bias to dsp_test_host to protect loaded presets.")
    ap.add_argument(
        "--hints-as-delta",
        action="store_true",
        help="Add delta_ewma onto base parameter values instead of setting delta_ewma directly.",
    )
    ap.add_argument("--base-params", default=None, help="JSON file with base parameter values (or {\"params\": {...}}).")
    ap.add_argument(
        "--base-param",
        action="append",
        default=[],
        metavar="ID=VAL",
        help="Base parameter value for --hints-as-delta (repeatable).",
    )
    ap.add_argument("--no-host", action="store_true", help="Skip starting dsp_test_host.")
    ap.add_argument("--module-so", default=None, help="Explicit path to module .so.")
    ap.add_argument("--preset", default=None, help="Optional preset JSON for dsp_test_host.")
    ap.add_argument("--wav", default=None, help="Output WAV path for dsp_test_host.")
    ap.add_argument("--duration", type=float, default=1.0, help="Render duration in seconds.")
    ap.add_argument("--max-hints", type=int, default=8, help="Max param_hints converted to --param.")
    ap.add_argument("--plan-modules", action="store_true", help="Render every module present in param_hints sequentially.")
    args = ap.parse_args()

    plan = post_json(
        f"{BRAIN_URL}/api/track/plan",
        {"profile_id": args.profile_id, "bars": 32, "bpm": 130, "variant_count": 3},
    )
    meta = plan.get("brain_meta", {})
    hints = plan.get("param_hints", [])
    preserve_preset = bool(meta.get("preserve_module_preset", True))
    allow_hints = args.apply_hints or (not preserve_preset)
    base_params = load_base_params(args.preset, args.base_params, args.base_param)

    print(
        f"[bridge] profile={meta.get('profile_id')} steering={meta.get('steering_applied')} "
        f"preserve_preset={preserve_preset} hints={len(hints)} allow_hints={allow_hints} "
        f"hints_as_delta={args.hints_as_delta}"
    )

    target_modules = [args.module_name]
    if args.plan_modules:
        seen_mods = {args.module_name}
        for h in hints:
            m_name = str(h.get("module_name") or "").strip()
            if m_name and m_name not in seen_mods:
                seen_mods.add(m_name)
                target_modules.append(m_name)

    host_ok = True
    if not args.no_host:
        for mod_name in target_modules:
            mod_so = resolve_module_so(mod_name, args.module_so if mod_name == args.module_name else None)
            if not HOST_BIN.is_file():
                print(f"[bridge] WARN: host binary missing: {HOST_BIN}")
                host_ok = False
                continue
            if mod_so is None:
                print(f"[bridge] WARN: module .so not found for {mod_name}")
                host_ok = False
                continue

            out_wav = args.wav if (args.wav and len(target_modules) == 1) else f"/tmp/synaps_bridge_{mod_name}.wav"
            cmd = [str(HOST_BIN), str(mod_so), out_wav, "--duration", str(args.duration)]
            if args.preset:
                cmd.extend(["--preset", args.preset])
            if args.no_preset_bias:
                cmd.append("--no-preset-bias")

            applied = 0
            if allow_hints:
                for h in hints:
                    if applied >= args.max_hints:
                        break
                    h_mod = str(h.get("module_name") or "")
                    h_param = str(h.get("param_id") or "").strip()
                    if not h_param or (h_mod and h_mod != mod_name):
                        continue
                    try:
                        hint_delta = float(h.get("delta_ewma", 0.0))
                    except (TypeError, ValueError):
                        continue
                    if args.hints_as_delta:
                        base_val = base_params.get(h_param, 0.0)
                        target_val = base_val + hint_delta
                    else:
                        target_val = hint_delta
                    cmd.extend(["--param", f"{h_param}={target_val:.6f}"])
                    applied += 1

            print(f"[bridge] host cmd [{mod_name}] ({applied} hints): {' '.join(cmd)}")
            proc = subprocess.run(cmd, text=True, capture_output=True)
            if proc.stdout.strip():
                print("[bridge] host stdout:", proc.stdout.strip())
            if proc.returncode != 0:
                print(f"[bridge] WARN: host exited {proc.returncode}: {proc.stderr.strip()}")
                host_ok = False

    if not is_module_registered(args.module_name):
        print(f"[bridge] WARN: {args.module_name} not in dsp_module_registry; param_delta would be dropped.")

    now = time.time()
    batch = {
        "events": [
            {
                "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                "event_type": "take_keep",
                "ts_unix": now,
                "take_id": f"bridge_{args.module_name}",
                "module_name": args.module_name,
                "context": {"role": args.module_name, "length_bucket": "even_bar"},
                "payload": {"dwell_beats": 16.0, "host_ok": host_ok},
            },
            {
                "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                "event_type": "param_delta",
                "ts_unix": now + 0.01,
                "take_id": f"bridge_{args.module_name}",
                "module_name": args.module_name,
                "context": {"role": args.module_name, "length_bucket": "even_bar"},
                "payload": {"param_id": args.param_id, "delta": args.delta},
            },
        ]
    }
    res = post_json(f"{BRAIN_URL}/v1/telemetry/batch", batch)
    print("[bridge] telemetry:", json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
