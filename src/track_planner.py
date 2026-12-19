from __future__ import annotations
import sqlite3

import json
import random
import time
from pathlib import Path
from typing import Any

import sys as _sys
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in _sys.path:
    _sys.path.insert(0, _SRC_DIR)

from harmony_melody import NOTE_OFFSETS, build_motif_degrees, build_phrase_automation, build_scale_pool, pick_degree_midi
from loop_analyzer import build_track_loop_set, query_loops
from rhythm_engines import build_bar_rhythm, extract_neighbor_masks
from storage import BrainStorage


DATA_PATTERNS_DIR = Path(__file__).resolve().parent.parent / "data" / "patterns"
DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "synaps_brain.db"

_SCORE_CACHE: dict[str, Any] = {
    "ts": 0.0,
    "db_path": str(DEFAULT_DB_PATH),
    "scores": {},
}

TASK_ALIASES: dict[str, str] = {
    "structure": "structure",
    "loop": "loop",
    "melody": "melody",
    "generate_variants": "generate_variants",
    "bassline": "melody",
    "bass": "melody",
    "drums": "loop",
    "beat": "loop",
    "dub_chords": "melody",
    "chords": "melody",
}

FALLBACK_RHYTHM_TEMPLATES: dict[str, list[list[int]]] = {
    "kick_4x4": [[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]],
    "hat_groove": [[0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0]],
    "snare_dub": [[0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1]],
    "perc_poly": [[0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0]],
    "bass_rolling": [[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1]],
    "dub_stab": [[0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0]],
}

FALLBACK_CHORD_PROGS: dict[str, list[list[int]]] = {
    "dub_minor_9": [[0, 2, 4, 6], [3, 5, 0, 2], [4, 6, 1, 3], [0, 4, 6, 1]],
    "hypnotic_fifth": [[0, 4, 7], [2, 6, 9], [3, 7, 10], [4, 8, 11]],
}

FALLBACK_EUCLID_PRESETS: dict[str, dict[str, int]] = {
    "kick": {"pulses": 4, "steps": 16, "rotation": 0},
    "hat": {"pulses": 7, "steps": 16, "rotation": 2},
    "snare": {"pulses": 3, "steps": 16, "rotation": 4},
    "perc": {"pulses": 5, "steps": 16, "rotation": 1},
    "bass": {"pulses": 5, "steps": 16, "rotation": 0},
    "dub_chord": {"pulses": 3, "steps": 16, "rotation": 2},
    "melody": {"pulses": 5, "steps": 16, "rotation": 3},
}


def _load_pattern_library() -> tuple[dict[str, list[list[int]]], dict[str, list[list[int]]], dict[str, dict[str, int]], list[tuple[int, int]]]:
    rhythm_cells: dict[str, list[list[int]]] = {k: list(v) for k, v in FALLBACK_RHYTHM_TEMPLATES.items()}
    chord_progs: dict[str, list[list[int]]] = {k: list(v) for k, v in FALLBACK_CHORD_PROGS.items()}
    euclid_presets: dict[str, dict[str, int]] = {k: dict(v) for k, v in FALLBACK_EUCLID_PRESETS.items()}
    poly_ratios: list[tuple[int, int]] = [(3, 4), (5, 4), (7, 8)]

    if not DATA_PATTERNS_DIR.exists():
        return rhythm_cells, chord_progs, euclid_presets, poly_ratios

    for json_path in sorted(DATA_PATTERNS_DIR.glob("*.json")):
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue

        for cell_name, pats in (data.get("rhythm_cells") or {}).items():
            if isinstance(pats, list) and pats:
                valid_pats = [[int(x) for x in p] for p in pats if isinstance(p, list) and p]
                if valid_pats:
                    rhythm_cells[str(cell_name)] = valid_pats

        for prog_name, prog in (data.get("chord_progressions") or {}).items():
            if isinstance(prog, list) and prog:
                valid_prog = [[int(d) for d in ch] for ch in prog if isinstance(ch, list) and ch]
                if valid_prog:
                    chord_progs[str(prog_name)] = valid_prog

        for role_name, cfg in (data.get("role_presets") or {}).items():
            if isinstance(cfg, dict):
                euclid_presets[str(role_name)] = {
                    "pulses": int(cfg.get("pulses", 4)),
                    "steps": int(cfg.get("steps", 16)),
                    "rotation": int(cfg.get("rotation", 0)),
                }

        for ratio in data.get("polyrhythm_ratios") or []:
            if isinstance(ratio, list) and len(ratio) == 2:
                poly_ratios.append((int(ratio[0]), int(ratio[1])))

    return rhythm_cells, chord_progs, euclid_presets, poly_ratios


RHYTHM_LIBRARY, CHORD_LIBRARY, EUCLID_LIBRARY, POLYRHYTHM_RATIOS = _load_pattern_library()


def _get_learned_pattern_scores(db_path: Path = DEFAULT_DB_PATH, ttl_sec: float = 5.0) -> dict[str, dict[str, float]]:
    """Lädt gespeicherte Pattern-Scores aus BrainStorage mit kurzem TTL-Cache."""
    now = time.time()
    cached_scores = _SCORE_CACHE.get("scores")
    if (
        isinstance(cached_scores, dict)
        and _SCORE_CACHE.get("db_path") == str(db_path)
        and (now - float(_SCORE_CACHE.get("ts", 0.0))) < ttl_sec
    ):
        return cached_scores

    if not db_path.exists():
        _SCORE_CACHE.update({"ts": now, "db_path": str(db_path), "scores": {}})
        return {}

    st: BrainStorage | None = None
    try:
        st = BrainStorage(str(db_path))
        loaded = st.load_pattern_scores()
        _SCORE_CACHE.update({"ts": now, "db_path": str(db_path), "scores": loaded})
        return loaded
    except Exception:
        return cached_scores if isinstance(cached_scores, dict) else {}
    finally:
        if st is not None:
            try:
                st.close()
            except Exception:
                pass


def _detect_role(task: str, dsp_module: str, target: dict[str, Any]) -> str:
    explicit = str(target.get("role") or "").strip().lower()
    if explicit:
        return explicit
    mod_l = dsp_module.lower()
    if "kick" in mod_l:
        return "kick"
    if "hat" in mod_l:
        return "hat"
    if "snare" in mod_l:
        return "snare"
    if "perc" in mod_l or "drum" in mod_l:
        return "perc"
    if "bass" in mod_l:
        return "bass"
    if "dub" in mod_l or "chord" in mod_l or "pad" in mod_l or "drone" in mod_l:
        return "dub_chord"
    return "melody" if task == "melody" else "groove"


def _build_structure_plan(
    rng: random.Random,
    incoming_sections: list[dict[str, Any]],
    goal_profile: str,
) -> list[dict[str, Any]]:
    energy_bias = {
        "balanced": 0.0,
        "kinetic": 0.12,
        "hypnotic": -0.04,
        "chaotic": 0.08,
    }.get(goal_profile, 0.0)

    if incoming_sections:
        plan: list[dict[str, Any]] = []
        for idx, sec in enumerate(incoming_sections):
            base_e = float(sec.get("energy", 0.5))
            jitter = rng.uniform(-0.05, 0.05)
            plan.append(
                {
                    "section_id": str(sec.get("id") or sec.get("section_id") or f"sec_{idx+1}"),
                    "role": str(sec.get("role") or "groove"),
                    "bars": max(1, int(sec.get("bars", 8))),
                    "energy": round(max(0.05, min(1.0, base_e + energy_bias + jitter)), 3),
                }
            )
        return plan

    default_specs = [
        ("sec_intro", "intro", 16, 0.25),
        ("sec_build_1", "build", 8, 0.50),
        ("sec_groove_a", "main_groove", 32, 0.78),
        ("sec_break_1", "break", 8, 0.30),
        ("sec_groove_b", "main_groove", 32, 0.85),
        ("sec_outro", "outro", 16, 0.25),
    ]
    return [
        {
            "section_id": sid,
            "role": role,
            "bars": bars,
            "energy": round(max(0.05, min(1.0, e + energy_bias + rng.uniform(-0.03, 0.03))), 3),
        }
        for sid, role, bars, e in default_specs
    ]




_ROLE_TO_LOOP_TYPES: dict[str, list[str]] = {
    "kick": ["rhythm"],
    "hat": ["rhythm"],
    "snare": ["rhythm"],
    "perc": ["rhythm"],
    "groove": ["rhythm"],
    "bass": ["bassline", "melody"],
    "melody": ["melody", "bassline"],
    "dub_chord": ["chord_stab", "melody"],
    "chord_stab": ["chord_stab", "melody"],
    "bassline": ["bassline", "melody"],
    "rhythm": ["rhythm"],
}



def _load_admin_cfg() -> dict:
    cfg_path = Path("/opt/synapsBrain/data/admin_config.json")
    try:
        if cfg_path.exists():
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _resolve_manifest_loop_ids(db_path: Path, manifest_source: str, bundle_id: str | None = None, style: str | None = None) -> list[int]:
    ms = (manifest_source or "live").strip().lower()
    if ms not in ("bundles", "dub64"):
        return []
    mfile = Path("/opt/synapsBrain/data/dub_techno_64_manifest.json") if ms == "dub64" else Path("/opt/synapsBrain/data/synapslabs_bundles_manifest.json")
    if not mfile.exists():
        return []
    try:
        data = json.loads(mfile.read_text(encoding="utf-8"))
        bundles = data.get("bundles") or []
    except Exception:
        return []

    st_filter = (style or "").strip().lower()
    bid_filter = (bundle_id or "").strip()
    selected: list[dict] = []
    for b in bundles:
        if not isinstance(b, dict):
            continue
        bid = str(b.get("bundle_id") or "").strip()
        bst = str(b.get("style") or "").strip().lower()
        if bid_filter:
            if bid == bid_filter:
                selected.append(b)
        elif not st_filter or bst == st_filter:
            selected.append(b)
    if not selected and not bid_filter:
        selected = [b for b in bundles if isinstance(b, dict)]

    loop_ids: list[int] = []
    fallback_bundle_ids: list[str] = []
    for b in selected:
        raw_lids = b.get("loop_ids")
        if isinstance(raw_lids, list) and raw_lids:
            for lid in raw_lids:
                try:
                    iv = int(lid)
                except (TypeError, ValueError):
                    continue
                if iv not in loop_ids:
                    loop_ids.append(iv)
        else:
            bid = str(b.get("bundle_id") or "").strip()
            if bid:
                fallback_bundle_ids.append(bid)

    if fallback_bundle_ids:
        try:
            conn = sqlite3.connect(str(db_path))
            ph = ",".join("?" for _ in fallback_bundle_ids)
            rows = conn.execute(
                f"SELECT rhythm_loop_id, bass_loop_id, harmonic_loop_id, control_loop_id FROM track_bundles WHERE bundle_id IN ({ph})",
                fallback_bundle_ids,
            ).fetchall()
            conn.close()
            for r in rows:
                for lid in r:
                    if lid is not None and int(lid) not in loop_ids:
                        loop_ids.append(int(lid))
        except Exception:
            pass
    return loop_ids

def _select_db_loop(
    *,
    db_path: Path,
    style: str | None,
    role: str,
    bpm: float,
    idx: int,
    seed: int = 0,
    target_bars: int | None = None,
    manifest_source: str = "live",
    bundle_id: str | None = None,
    used_loop_ids: set[int] | None = None,
) -> dict[str, Any] | None:
    cfg = _load_admin_cfg()
    q_limit = max(16, min(500, int(cfg.get("selector_query_limit", 64) or 64)))
    p_limit = max(1, min(64, int(cfg.get("selector_pool_size", 8) or 8)))
    loop_types = _ROLE_TO_LOOP_TYPES.get(role, ["rhythm", "melody", "bassline", "chord_stab"])
    for ltype in loop_types:
        matches = query_loops(
            db_path=db_path,
            style=style or None,
            loop_type=ltype,
            bpm_min=bpm - 10.0,
            bpm_max=bpm + 10.0,
            limit=q_limit,
        )
        if not matches and style:
            matches = query_loops(
                db_path=db_path,
                style=None,
                loop_type=ltype,
                bpm_min=bpm - 12.0,
                bpm_max=bpm + 12.0,
                limit=q_limit,
            )
        if matches:
            m_ids = _resolve_manifest_loop_ids(db_path, manifest_source, bundle_id, style)
            if m_ids:
                m_set = set(m_ids)
                m_filtered = [r for r in matches if int(r.get("id") or r.get("loop_id") or -1) in m_set]
                if m_filtered:
                    matches = m_filtered
                else:
                    try:
                        conn = sqlite3.connect(str(db_path))
                        conn.row_factory = sqlite3.Row
                        ph = ",".join("?" for _ in m_ids)
                        rows = conn.execute(f"SELECT * FROM loops WHERE id IN ({ph})", m_ids).fetchall()
                        conn.close()
                        by_id = {int(dict(r).get("id") or -1): dict(r) for r in rows}
                        ordered = [by_id[lid] for lid in m_ids if lid in by_id]
                        if ordered:
                            cand_ord = ordered
                            if used_loop_ids:
                                fresh_ord = [r for r in ordered if int(r.get("id") or 0) not in used_loop_ids]
                                if fresh_ord:
                                    cand_ord = fresh_ord
                            chosen_ord = cand_ord[(abs(int(seed)) + int(idx)) % len(cand_ord)]
                            if used_loop_ids is not None and chosen_ord.get("id") is not None:
                                used_loop_ids.add(int(chosen_ord["id"]))
                            return chosen_ord
                    except Exception:
                        pass
            def _score_loop(rec: dict[str, Any]) -> tuple[float, float, int]:
                rec_bpm = float(rec.get("bpm") or bpm)
                bpm_diff = abs(rec_bpm - bpm)
                rec_bars = int(rec.get("bars") or 0)
                if target_bars and target_bars > 0 and rec_bars > 0:
                    if rec_bars == target_bars:
                        bar_pen = 0.0
                    elif (target_bars % rec_bars == 0) or (rec_bars % target_bars == 0):
                        bar_pen = 1.5 + abs(target_bars - rec_bars) * 0.25
                    else:
                        bar_pen = 5.0 + abs(target_bars - rec_bars) * 0.5
                else:
                    bar_pen = 1.0
                return (bar_pen, bpm_diff, int(rec.get("id") or 0))

            combo_dsts = (
                _drum_combo_ids(db_path, [int(m.get("id") or 0) for m in matches[:64]])
                if (role or "").strip().lower() in DRUM_ROLES
                else set()
            )
            def _ranked_key(rec: dict[str, Any]) -> tuple[int, float, float, int]:
                rid = int(rec.get("id") or 0)
                is_anchor = 1 if rec.get("is_anchor") else 0
                has_combo = 1 if rid in combo_dsts else 0
                graph_prio = 0 if (has_combo or is_anchor) else 1
                bar_pen, bpm_diff, _ = _score_loop(rec)
                return (graph_prio, bar_pen, bpm_diff, rid)
            ranked = sorted(matches, key=_ranked_key)
            pool = ranked[:p_limit] if p_limit > 0 else ranked
            if used_loop_ids:
                fresh = [r for r in pool if int(r.get("id") or 0) not in used_loop_ids]
                if not fresh:
                    fresh = [r for r in ranked if int(r.get("id") or 0) not in used_loop_ids]
                if fresh:
                    pool = fresh
            pool_size = len(pool)
            offset = (abs(int(seed)) + int(idx)) % pool_size
            chosen = pool[offset]
            if used_loop_ids is not None and chosen.get("id") is not None:
                used_loop_ids.add(int(chosen["id"]))
            return chosen
    return None


def _map_loop_events_to_pattern(
    loop_rec: dict[str, Any],
    *,
    bars: int,
    steps_per_bar: int,
    ticks_per_step: int,
    key: str,
    scale: str,
    role: str,
    is_pitched: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw_events = loop_rec.get("events")
    if not raw_events and loop_rec.get("payload_json"):
        try:
            import json as _json
            _payload = _json.loads(loop_rec["payload_json"]) if isinstance(loop_rec["payload_json"], str) else loop_rec["payload_json"]
            if isinstance(_payload, dict):
                raw_events = _payload.get("events") or []
        except Exception:
            raw_events = []
    raw_events = raw_events or []
    total_steps = max(1, bars * steps_per_bar)
    src_spb = max(1, int(loop_rec.get("steps_per_bar") or 16))
    scale_scale_ratio = float(steps_per_bar) / float(src_spb)

    low_midi, high_midi = (36, 55) if role == "bass" else (48, 76)
    target_pool = build_scale_pool(key, scale, low_midi=low_midi, high_midi=high_midi)
    src_root_pc = NOTE_OFFSETS.get(str(loop_rec.get("root_note") or key).strip().upper(), NOTE_OFFSETS.get(key.strip().upper(), 5))
    dst_root_pc = NOTE_OFFSETS.get(key.strip().upper(), 5)
    semitone_shift = (dst_root_pc - src_root_pc) % 12
    if semitone_shift > 6:
        semitone_shift -= 12

    steps: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    seen_steps: set[int] = set()

    for ev in raw_events:
        try:
            src_step = float(ev.get("step", 0.0))
        except Exception:
            continue
        mapped_step = int(round(src_step * scale_scale_ratio)) % total_steps
        vel_raw = float(ev.get("velocity", 96))
        vel = round(max(0.25, min(0.99, vel_raw / 127.0)), 2)
        dur_steps = max(0.25, float(ev.get("duration_steps", 0.5)) * scale_scale_ratio)

        if mapped_step not in seen_steps:
            seen_steps.add(mapped_step)
            steps.append({
                "step": mapped_step,
                "gate": True,
                "velocity": vel,
                "accent": vel >= 0.84,
            })

        note_raw = ev.get("note")
        if is_pitched and note_raw is not None:
            midi_val = int(note_raw) + semitone_shift
            if target_pool:
                midi_val = min(target_pool, key=lambda m: abs(m - midi_val))
            midi_val = max(24, min(108, midi_val))
            tick = mapped_step * ticks_per_step
            dur_ticks = max(ticks_per_step // 2, int(round(dur_steps * ticks_per_step)))
            _ltype = str(loop_rec.get("loop_type") or "").strip().lower()
            _lname = str(loop_rec.get("name") or "").strip().lower()
            _is_bass_or_drum = (_ltype in ("bassline", "bass", "kick", "drum", "perc", "rhythm")) or any(
                t in _lname for t in ("bass", "kick", "hat", "snare", "clap", "perc", "drum")
            )
            if is_pitched and role == "dub_chord" and not _is_bass_or_drum:
                for voice_idx, iv in enumerate([0, 3, 7]):
                    v_midi = max(24, min(108, midi_val + iv))
                    notes.append({
                        "tick": tick,
                        "duration_ticks": max(ticks_per_step, dur_ticks),
                        "midi": v_midi,
                        "velocity": round(max(0.3, vel - voice_idx * 0.05), 2),
                    })
            else:
                notes.append({
                    "tick": tick,
                    "duration_ticks": dur_ticks,
                    "midi": midi_val,
                    "velocity": vel,
                })

    steps.sort(key=lambda s: int(s["step"]))
    notes.sort(key=lambda n: (int(n["tick"]), int(n["midi"])))
    return steps, notes


def _generate_single_candidate(
    idx: int,
    seed: int,
    task: str,
    project: dict[str, Any],
    target: dict[str, Any],
    context: dict[str, Any],
    goal_profile: str,
    learned_scores: dict[str, dict[str, float]] | None = None,
    used_loop_ids: set[int] | None = None,
) -> dict[str, Any]:
    rng = random.Random((int(seed) * 1000003) + (idx + 1) * 7919)

    ppqn = max(24, int(project.get("ppqn", 96)))
    time_sig = project.get("time_signature") or [4, 4]
    beats_per_bar = max(1, int(time_sig[0] if isinstance(time_sig, list) and time_sig else 4))
    ticks_per_bar = ppqn * beats_per_bar

    bars = max(1, min(64, int(target.get("bars", 4))))
    steps_per_bar = max(4, min(64, int(target.get("steps_per_bar", 16))))
    ticks_per_step = max(1, ticks_per_bar // steps_per_bar)

    key = str(project.get("key", "F"))
    scale = str(project.get("scale", "minor"))
    dsp_module = str(target.get("dsp_module", "dub_chord"))
    role = _detect_role(task, dsp_module, target)

    low_midi, high_midi = (36, 55) if role == "bass" else (48, 76)
    midi_pool = build_scale_pool(key, scale, low_midi=low_midi, high_midi=high_midi)

    neighbor_masks = extract_neighbor_masks(context.get("neighbor_tracks") or [], steps_per_bar)
    current_params = context.get("current_params") or {}
    base_cutoff = float(current_params.get("cutoff", 0.45))

    template_key = {
        "kick": "kick_4x4",
        "hat": "hat_groove",
        "snare": "snare_dub",
        "perc": "perc_poly",
        "bass": "bass_rolling",
        "dub_chord": "dub_stab",
    }.get(role, "dub_stab" if task == "melody" else "perc_poly")

    template_choices = RHYTHM_LIBRARY.get(template_key) or FALLBACK_RHYTHM_TEMPLATES["perc_poly"]
    primary_pat = template_choices[idx % len(template_choices)]
    alt_pat = template_choices[(idx + 1) % len(template_choices)]
    euclid_cfg = EUCLID_LIBRARY.get(role) or FALLBACK_EUCLID_PRESETS["perc"]
    poly_ratio = POLYRHYTHM_RATIOS[(idx + (1 if goal_profile == "kinetic" else 0)) % len(POLYRHYTHM_RATIOS)]

    motif_degrees = build_motif_degrees(rng, role)
    prog_key = "dub_dorian_drift" if (scale == "dorian" and "dub_dorian_drift" in CHORD_LIBRARY) else (
        "dub_minor_9" if scale != "major" else "hypnotic_fifth"
    )
    chord_prog = CHORD_LIBRARY.get(prog_key) or FALLBACK_CHORD_PROGS["dub_minor_9"]

    steps: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    is_pitched = role in {"bass", "dub_chord", "melody"} or task == "melody"

    for bar_idx in range(bars):
        pat_source = alt_pat if (bar_idx % 2 == 1 and goal_profile != "hypnotic") else primary_pat
        bar_active = build_bar_rhythm(
            rng=rng,
            role=role,
            steps_per_bar=steps_per_bar,
            bar_idx=bar_idx,
            total_bars=bars,
            goal_profile=goal_profile,
            template_mask=pat_source,
            euclid_cfg=euclid_cfg,
            neighbor_masks=neighbor_masks,
            poly_ratio=poly_ratio if goal_profile in {"kinetic", "chaotic"} else None,
        )
        chords_for_bar = chord_prog[bar_idx % len(chord_prog)]
        is_turnaround = ((bar_idx + 1) % 4 == 0) and bars >= 4

        for b_step in range(steps_per_bar):
            if bar_active[b_step] != 1:
                continue

            global_step = bar_idx * steps_per_bar + b_step
            is_downbeat = (b_step == 0) or (b_step == steps_per_bar // 2)
            base_vel = 0.88 if is_downbeat else (0.76 if b_step % 2 == 0 else 0.62)
            if goal_profile == "kinetic":
                base_vel = min(0.98, base_vel + 0.06)
            vel = round(max(0.35, min(0.99, base_vel + rng.uniform(-0.07, 0.07))), 2)
            accent = vel >= 0.84

            steps.append(
                {
                    "step": global_step,
                    "gate": True,
                    "velocity": vel,
                    "accent": accent,
                }
            )

            if is_pitched:
                tick = global_step * ticks_per_step
                if role == "dub_chord":
                    dur_steps = rng.choice([2, 3, 4])
                    dur_ticks = max(ticks_per_step, dur_steps * ticks_per_step)
                    for voice_pos, deg in enumerate(chords_for_bar[:3]):
                        midi_note = pick_degree_midi(midi_pool, deg, octave_shift=voice_pos // 3)
                        notes.append(
                            {
                                "tick": tick,
                                "duration_ticks": dur_ticks,
                                "midi": midi_note,
                                "velocity": round(max(0.3, vel - voice_pos * 0.05), 2),
                            }
                        )
                else:
                    dur_steps = 1 if role == "bass" else rng.choice([1, 2])
                    dur_ticks = max(ticks_per_step // 2, dur_steps * ticks_per_step)
                    deg = chords_for_bar[0] if is_downbeat else motif_degrees[b_step % len(motif_degrees)]
                    oct_shift = 1 if (is_turnaround and b_step >= steps_per_bar - 2 and role == "melody") else 0
                    midi_note = pick_degree_midi(midi_pool, deg, octave_shift=oct_shift)
                    notes.append(
                        {
                            "tick": tick,
                            "duration_ticks": dur_ticks,
                            "midi": midi_note,
                            "velocity": vel,
                        }
                    )

    param_automation = build_phrase_automation(
        rng=rng,
        bars=bars,
        ticks_per_bar=ticks_per_bar,
        base_cutoff=base_cutoff,
        goal_profile=goal_profile,
        role=role,
    )

    style_hint = str(project.get("style") or project.get("genre") or "").strip().lower() or None
    bpm_val = float(project.get("bpm") or 126.0)
    db_path_obj = Path(str(context.get("db_path") or DEFAULT_DB_PATH))
    picked_loop = _select_db_loop(
        db_path=db_path_obj,
        style=style_hint,
        role=role,
        bpm=bpm_val,
        idx=idx,
        seed=int(seed),
        target_bars=bars,
        manifest_source=str(project.get("manifest_source") or "live"),
        bundle_id=str(project.get("bundle_id") or "").strip() or None,
        used_loop_ids=used_loop_ids,
    )
    loop_bonus = 0.0
    if picked_loop is not None:
        loop_type = str(picked_loop.get("loop_type") or "").strip().lower()
        loop_name = str(picked_loop.get("name") or "").strip().lower()
        drum_name_tokens = ("kick", "hat", "snare", "clap", "perc", "drum", "tom", "cymbal")
        pitched_name_tokens = ("melody", "chord", "stab", "arp", "lead", "pad", "synth", "bass", "hook")
        has_drum_name = any(tok in loop_name for tok in drum_name_tokens)
        has_pitched_name = any(tok in loop_name for tok in pitched_name_tokens)
        loop_is_unpitched = (
            has_drum_name
            or loop_type in ("drum", "perc", "kick", "hat", "snare")
            or (loop_type == "rhythm" and not has_pitched_name)
        )
        eff_is_pitched = False if loop_is_unpitched else is_pitched
        eff_role = "rhythm" if loop_is_unpitched else role
        loop_steps, loop_notes = _map_loop_events_to_pattern(
            picked_loop,
            bars=bars,
            steps_per_bar=steps_per_bar,
            ticks_per_step=ticks_per_step,
            key=key,
            scale=scale,
            role=eff_role,
            is_pitched=eff_is_pitched,
        )
        if loop_steps:
            steps = loop_steps
            if loop_is_unpitched:
                notes = []
            elif loop_notes:
                notes = loop_notes
                notes = loop_notes
            loop_bonus = 0.04

    sig_tag = (
        f"loop:{picked_loop['id']}:{picked_loop['name']}"
        if picked_loop is not None
        else f"{role}/{template_key}+euclid"
    )
    pattern_sig = f"{role}:{sig_tag}"
    score_entry = (learned_scores or {}).get(pattern_sig) or {}
    learned_bias = max(-0.20, min(0.20, float(score_entry.get("weight_bias", 0.0) or 0.0)))

    base_score = 0.90 - idx * 0.03 + rng.uniform(-0.015, 0.015) + loop_bonus
    score = round(max(0.1, min(0.99, base_score + learned_bias)), 3)
    bias_suffix = f", bias={learned_bias:+.3f}" if abs(learned_bias) >= 0.001 else ""
    summary = (
        f"{key} {scale} [{sig_tag}] für {dsp_module} "
        f"({bars} Bars, {len(steps)} Steps, {len(notes)} Notes, Profil={goal_profile}{bias_suffix})"
    )

    _voice_dsp = _resolve_voice_dsp(
        Path(DEFAULT_DB_PATH),
        role=eff_role if picked_loop is not None else role,
        style=str((project or {}).get("style") or "") if "project" in locals() else "",
        pattern_sig=pattern_sig,
        loop_name=(picked_loop or {}).get("name", ""),
        loop_is_unpitched=bool(picked_loop is not None and loop_is_unpitched),
    )
    return {
        "candidate_id": f"cand_{idx + 1:02d}",
        "score": score,
        "seed": int(seed) + idx,
        "summary": summary,
        "source_loop_id": picked_loop["id"] if picked_loop is not None else None,        "suggested_module": _voice_dsp[0],
        "suggested_preset": _voice_dsp[1],
        "dsp_match_source": _voice_dsp[2],
        "pattern": {
            "bars": bars,
            "steps_per_bar": steps_per_bar,
            "steps": steps,
            "notes": notes,
            "param_automation": param_automation,
        },
    }



# --- VOICE_DSP_RESOLVER ---
def _resolve_voice_dsp(
    db_path: Path,
    *,
    role: str,
    style: str,
    pattern_sig: str,
    loop_name: str,
    loop_is_unpitched: bool,
) -> tuple[str | None, str | None, str]:
    lname = (loop_name or "").lower()
    if loop_is_unpitched:
        if "kick" in lname:
            voice_role = "kick"
        elif "hat" in lname or "cymbal" in lname:
            voice_role = "hat"
        elif "snare" in lname or "clap" in lname:
            voice_role = "perc"
        else:
            voice_role = "perc"
    else:
        voice_role = role or "dub_chord"

    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            # 1. Bevorzugt bewaehrte WAV-Evaluierungen fuer exakt dieselbe Signatur/Rolle
            cols = {r[1] for r in conn.execute("PRAGMA table_info(wav_evaluations)")}
            if "dsp_module" in cols:
                row = conn.execute(
                    """
                    SELECT w.dsp_module, AVG(COALESCE(w.reward_score, 0.0)) AS avg_r
                    FROM wav_evaluations w
                    JOIN dsp_module_registry m ON m.module_name = w.dsp_module
                    WHERE m.quarantined = 0
                      AND (? != '' AND w.pattern_sig = ?)
                    GROUP BY w.dsp_module
                    ORDER BY avg_r DESC
                    LIMIT 1
                    """,
                    (pattern_sig, pattern_sig),
                ).fetchone()
                if row and row["dsp_module"]:
                    mod = str(row["dsp_module"])
                    preset = _pick_registry_preset(conn, mod)
                    return mod, preset, "wav_eval_sig"

            # 1b. Rollen- & Profil-Evidenz aus WAV-Evaluierungen (Bayesian smoothed)
            if "dsp_module" in cols and "role" in cols:
                role_rows = conn.execute(
                    """
                    SELECT w.dsp_module,
                           COUNT(*) AS n,
                           SUM(COALESCE(w.reward_score, 0.0)) AS sum_r,
                           AVG(COALESCE(w.reward_score, 0.0)) AS avg_r
                    FROM wav_evaluations w
                    JOIN dsp_module_registry m ON m.module_name = w.dsp_module
                    WHERE m.quarantined = 0
                      AND w.role = ?
                      AND w.dsp_module IS NOT NULL AND w.dsp_module != ''
                    GROUP BY w.dsp_module
                    HAVING n >= 15
                    """,
                    (voice_role,),
                ).fetchall()
                if role_rows:
                    prior_m = 25.0
                    prior_r = 0.72
                    best = max(
                        role_rows,
                        key=lambda r: (float(r["sum_r"] or 0.0) + prior_m * prior_r)
                        / (float(r["n"] or 0) + prior_m),
                    )
                    mod = str(best["dsp_module"])
                    preset = _pick_registry_preset(conn, mod)
                    return mod, preset, "wav_eval_role"

            # 2. Fallback: Registry nach Rolle und Style filtern
            mods = conn.execute(
                "SELECT module_name, roles_json, presets_json FROM dsp_module_registry WHERE quarantined = 0"
            ).fetchall()
            import json as _json
            best_mod = None
            best_presets = []
            for m in mods:
                roles = _json.loads(m["roles_json"] or "[]")
                if voice_role in roles or (voice_role == "perc" and "hat" in roles):
                    best_mod = str(m["module_name"])
                    best_presets = _json.loads(m["presets_json"] or "[]")
                    if voice_role in roles:
                        break
            if best_mod:
                preset = best_presets[0] if best_presets else None
                return best_mod, preset, "registry_role"
        finally:
            conn.close()
    except Exception:
        pass

    fallback_map = {
        "kick": ("deep_kick", "trench_sub_hammer"),
        "hat": ("deep_hat", "tight_closed_trench"),
        "perc": ("deep_perc", "dub_rim_ping"),
        "bass": ("deep_sub", "abyss_sine_foundation"),
        "dub_chord": ("dub_chord", "berlin_keller_m7_stab"),
    }
    mod, preset = fallback_map.get(voice_role, ("dub_chord", None))
    return mod, preset, "static_fallback"

def _pick_registry_preset(conn, module_name: str) -> str | None:
    try:
        row = conn.execute(
            "SELECT presets_json FROM dsp_module_registry WHERE module_name = ? AND quarantined = 0",
            (module_name,),
        ).fetchone()
        if row and row[0]:
            import json as _json
            presets = _json.loads(row[0])
            if isinstance(presets, list) and presets:
                for pr in presets:
                    if pr:
                        return str(pr)
    except Exception:
        pass

    # Fallback: bekannte Preset-JSONs nach Modulnamen durchsuchen
    search_roots = [
        Path("/opt/synapsBrain/data"),
        Path("/opt/synapsBrain/presets"),
        Path("/opt/synapsDSP"),
    ]
    mod_l = (module_name or "").strip().lower()
    if mod_l:
        for root in search_roots:
            if not root.exists():
                continue
            try:
                for f in root.rglob("*.json"):
                    if mod_l in f.stem.lower():
                        return f.stem
            except Exception:
                continue
    return "default"

# --- STEERING_TAG_SCORING_HELPER ---
def _load_steering_profile(db_path: Path, profile_id: str | None) -> dict[str, Any] | None:
    if not profile_id:
        return None
    try:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """SELECT profile_id, bpm_min, bpm_max, bpm_target, explore_rate, wildcard_rate, preserve_preset, config_json
               FROM track_steering_profiles WHERE profile_id = ?""",
            (profile_id,),
        ).fetchone()
        conn.close()
        if not row:
            return None
        cfg: dict[str, Any] = {}
        raw_cfg = row["config_json"]
        if raw_cfg:
            try:
                parsed = json.loads(raw_cfg)
                if isinstance(parsed, dict):
                    cfg = parsed
            except Exception:
                cfg = {}
        return {
            "profile_id": row["profile_id"],
            "bpm_min": row["bpm_min"],
            "bpm_max": row["bpm_max"],
            "bpm_target": row["bpm_target"],
            "explore_rate": row["explore_rate"],
            "wildcard_rate": row["wildcard_rate"],
            "preserve_preset": bool(row["preserve_preset"]),
            "weights": cfg.get("weights") if isinstance(cfg.get("weights"), dict) else {},
            "exclude_tags": [str(t).lower() for t in (cfg.get("exclude_tags") or [])],
            "bpm": cfg.get("bpm") if isinstance(cfg.get("bpm"), dict) else {},
        }
    except Exception:
        return None


def _load_param_hints(db_path: Path, candidates: list[dict[str, Any]], limit: int = 32) -> list[dict[str, Any]]:
    modules = sorted({
        str(c.get("module_name") or c.get("role") or "").strip()
        for c in candidates
        if (c.get("module_name") or c.get("role"))
    })
    try:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            if modules:
                placeholders = ",".join("?" for _ in modules)
                rows = conn.execute(
                    f"""SELECT role, module_name, param_id, delta_ewma, samples, updated_at
                        FROM track_param_biases
                        WHERE module_name IN ({placeholders})
                        ORDER BY samples DESC, ABS(delta_ewma) DESC
                        LIMIT ?""",
                    (*modules, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT role, module_name, param_id, delta_ewma, samples, updated_at
                       FROM track_param_biases
                       ORDER BY samples DESC, ABS(delta_ewma) DESC
                       LIMIT ?""",
                    (limit,),
                ).fetchall()
            return [
                {
                    "role": r["role"],
                    "module_name": r["module_name"],
                    "param_id": r["param_id"],
                    "delta_ewma": float(r["delta_ewma"]),
                    "samples": int(r["samples"]),
                }
                for r in rows
            ]
        finally:
            conn.close()
    except Exception:
        return []


def _score_candidates_with_steering(
    db_path: Path,
    candidates: list[dict[str, Any]],
    steering: dict[str, Any] | None,
) -> bool:
    if not steering or not candidates:
        return False
    loop_ids = sorted({int(c["source_loop_id"]) for c in candidates if c.get("source_loop_id") is not None})
    if not loop_ids:
        return False

    weights = steering.get("weights") or {}
    style_w = {str(k).lower(): float(v) for k, v in (weights.get("style") or {}).items()}
    prop_w = {str(k).lower(): float(v) for k, v in (weights.get("property") or {}).items()}
    struct_w = {str(k).lower(): float(v) for k, v in (weights.get("structure") or {}).items()}
    excludes = set(steering.get("exclude_tags") or [])

    tags_by_loop: dict[int, list[tuple[str, str, float]]] = {lid: [] for lid in loop_ids}
    rollups_by_loop: dict[int, float] = {}

    try:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        ph = ",".join("?" for _ in loop_ids)
        for r in conn.execute(
            f"SELECT loop_id, axis, tag, weight FROM track_take_tags WHERE loop_id IN ({ph})",
            loop_ids,
        ):
            tags_by_loop[int(r["loop_id"])].append(
                (str(r["axis"]).lower(), str(r["tag"]).lower(), float(r["weight"] or 1.0))
            )
        rollup_cols = {col["name"] for col in conn.execute("PRAGMA table_info(track_take_rollups)")}
        if "loop_id" in rollup_cols and "score_delta" in rollup_cols:
            for r in conn.execute(
                f"SELECT loop_id, AVG(COALESCE(score_delta, 0.0)) AS avg_delta FROM track_take_rollups WHERE loop_id IN ({ph}) GROUP BY loop_id",
                loop_ids,
            ):
                rollups_by_loop[int(r["loop_id"])] = float(r["avg_delta"] or 0.0)
        conn.close()
    except Exception:
        return False

    applied = False
    for cand in candidates:
        lid = cand.get("source_loop_id")
        if lid is None:
            continue
        lid_i = int(lid)
        delta = 0.0
        matched_tags = []
        for axis, tag, w in tags_by_loop.get(lid_i, []):
            if tag in excludes:
                delta -= 0.25
                matched_tags.append(f"excl:{tag}")
                continue
            if axis == "style":
                sw = style_w.get(tag)
                if sw is None:
                    for wk, wv in style_w.items():
                        if min(len(wk), len(tag)) >= 3 and (wk in tag or tag in wk):
                            sw = wv
                            break
                if sw is not None:
                    delta += 0.08 * sw * min(w, 2.0)
                    matched_tags.append(f"style:{tag}")
            elif axis == "property":
                pw = prop_w.get(tag)
                if pw is None:
                    for wk, wv in prop_w.items():
                        if min(len(wk), len(tag)) >= 3 and (wk in tag or tag in wk):
                            pw = wv
                            break
                if pw is not None:
                    delta += 0.06 * pw * min(w, 2.0)
                    matched_tags.append(f"prop:{tag}")
            elif axis == "structure":
                stw = struct_w.get(tag)
                if stw is not None:
                    delta += 0.04 * stw * min(w, 2.0)
        delta += max(-0.15, min(0.15, rollups_by_loop.get(lid_i, 0.0) * 0.1))
        if delta != 0.0 or matched_tags:
            cand["score"] = round(float(cand.get("score", 0.0)) + delta, 4)
            cand["steering_delta"] = round(delta, 4)
            if matched_tags:
                cand["matched_steering_tags"] = sorted(set(matched_tags))[:6]
            applied = True
    return applied


DRUM_ROLES = {"rhythm", "kick", "hat", "snare", "perc", "drums"}

def prioritize_drum_combos(linked_by_role: dict[str, list[dict]], slot_role: str) -> list[dict]:
    """Bevorzugt bei Drum-Slots drum_combo-Kanten vor layer_pair und Fallback."""
    items = list(linked_by_role.get(slot_role) or [])
    if (slot_role or "").strip().lower() not in DRUM_ROLES:
        return items
    rank = {
        "graph:drum_combo": 0,
        "graph:layer_pair": 1,
        "graph:transition": 2,
        "pool:fallback": 3,
    }
    return sorted(
        items,
        key=lambda x: (
            rank.get(str(x.get("source_via") or ""), 9),
            -float(x.get("compat_score") or 0.0),
        ),
    )

def _drum_combo_ids(db_path: Path, loop_ids: list[int]) -> set[int]:
    """Liefert Loop-IDs mit drum_combo-Kanten in loop_links."""
    if not loop_ids or not db_path.exists():
        return set()
    import sqlite3
    placeholders = ",".join("?" for _ in loop_ids)
    try:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        rows = conn.execute(
            f"""
            SELECT DISTINCT dst_loop_id
            FROM loop_links
            WHERE relation = 'drum_combo' AND src_loop_id IN ({placeholders})
            """,
            loop_ids,
        ).fetchall()
        conn.close()
        return {int(r[0]) for r in rows if r and r[0] is not None}
    except Exception:
        return set()


def plan_track(
    payload: dict[str, Any],
    default_goal_profile: str = "balanced",
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[int, dict[str, Any]]:
    used_loop_ids: set[int] = set()
    version = payload.get("protocol_version", 1)
    if version != 1:
        return 400, {
            "protocol_version": 1,
            "request_id": str(payload.get("request_id", "")),
            "status": "error",
            "error": {
                "code": "UNSUPPORTED_PROTOCOL_VERSION",
                "message": f"Nicht unterstützte protocol_version: {version}",
            },
        }

    raw_task = str(payload.get("task", "generate_variants")).strip().lower()
    task = TASK_ALIASES.get(raw_task)
    if task is None:
        return 400, {
            "protocol_version": 1,
            "request_id": str(payload.get("request_id", "")),
            "status": "error",
            "error": {
                "code": "INVALID_TASK",
                "message": f"Unbekannter task-Wert: {raw_task}",
            },
        }

    request_id = str(payload.get("request_id") or f"req_{int(time.time() * 1000)}")
    seed = int(payload.get("seed", 1337))
    variant_count = max(1, min(8, int(payload.get("variant_count", 3))))

    project = payload.get("project") if isinstance(payload.get("project"), dict) else {}
    target = payload.get("target") if isinstance(payload.get("target"), dict) else {}
    context = payload.get("context") if isinstance(payload.get("context"), dict) else {}

    goal_profile = str(project.get("goal_profile") or default_goal_profile or "balanced").strip().lower()
    profile_id = str(
        payload.get("profile_id")
        or project.get("profile_id")
        or context.get("profile_id")
        or ""
    ).strip()
    steering = _load_steering_profile(db_path=db_path, profile_id=profile_id or None)
    rng = random.Random(seed)
    learned_scores = _get_learned_pattern_scores(db_path=db_path)

    structure_plan: list[dict[str, Any]] | None = None
    if task == "structure":
        structure_plan = _build_structure_plan(rng, context.get("sections") or [], goal_profile)
        candidates: list[dict[str, Any]] = []
    else:
        used_loop_ids: set[int] = set()
        candidates = [
            _generate_single_candidate(
                idx=i,
                seed=seed,
                task=task,
                project=project,
                target=target,
                context=context,
                goal_profile=goal_profile,
                learned_scores=learned_scores,
                used_loop_ids=used_loop_ids,
            )
            for i in range(variant_count)
        ]
        steering_applied = _score_candidates_with_steering(db_path=db_path, candidates=candidates, steering=steering)
        candidates.sort(key=lambda c: float(c.get("score", 0.0)), reverse=True)
        for rank_idx, cand in enumerate(candidates):
            cand["candidate_id"] = f"cand_{rank_idx + 1:02d}"

    response: dict[str, Any] = {
        "protocol_version": 1,
        "request_id": request_id,
        "status": "ok",
        "seed_used": seed,
        "brain_meta": {
            "engine": "synapsBrain",
            "goal_profile": goal_profile,
            "profile_id": steering["profile_id"] if steering else (profile_id or None),
            "steering_applied": bool(locals().get("steering_applied", False)),
            "preserve_module_preset": bool(steering["preserve_preset"]) if steering else True,
            "decision_id": f"dec_{seed}_{int(time.time())}",
        },
        "param_hints": _load_param_hints(db_path, candidates),
        "candidates": candidates,
    }
    if structure_plan is not None:
        response["structure_plan"] = structure_plan

    return 200, response
