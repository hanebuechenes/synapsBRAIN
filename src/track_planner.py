from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import sys as _sys
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in _sys.path:
    _sys.path.insert(0, _SRC_DIR)

from harmony_melody import build_motif_degrees, build_phrase_automation, build_scale_pool, pick_degree_midi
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


def _generate_single_candidate(
    idx: int,
    seed: int,
    task: str,
    project: dict[str, Any],
    target: dict[str, Any],
    context: dict[str, Any],
    goal_profile: str,
    learned_scores: dict[str, dict[str, float]] | None = None,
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

    sig_tag = f"{role}/{template_key}+euclid"
    pattern_sig = f"{role}:{sig_tag}"
    score_entry = (learned_scores or {}).get(pattern_sig) or {}
    learned_bias = max(-0.20, min(0.20, float(score_entry.get("weight_bias", 0.0) or 0.0)))

    base_score = 0.90 - idx * 0.03 + rng.uniform(-0.015, 0.015)
    score = round(max(0.1, min(0.99, base_score + learned_bias)), 3)
    bias_suffix = f", bias={learned_bias:+.3f}" if abs(learned_bias) >= 0.001 else ""
    summary = (
        f"{key} {scale} [{sig_tag}] für {dsp_module} "
        f"({bars} Bars, {len(steps)} Steps, {len(notes)} Notes, Profil={goal_profile}{bias_suffix})"
    )

    return {
        "candidate_id": f"cand_{idx + 1:02d}",
        "score": score,
        "seed": int(seed) + idx,
        "summary": summary,
        "pattern": {
            "bars": bars,
            "steps_per_bar": steps_per_bar,
            "steps": steps,
            "notes": notes,
            "param_automation": param_automation,
        },
    }


def plan_track(
    payload: dict[str, Any],
    default_goal_profile: str = "balanced",
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[int, dict[str, Any]]:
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
    rng = random.Random(seed)
    learned_scores = _get_learned_pattern_scores(db_path=db_path)

    structure_plan: list[dict[str, Any]] | None = None
    if task == "structure":
        structure_plan = _build_structure_plan(rng, context.get("sections") or [], goal_profile)
        candidates: list[dict[str, Any]] = []
    else:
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
            )
            for i in range(variant_count)
        ]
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
            "decision_id": f"dec_{seed}_{int(time.time())}",
        },
        "candidates": candidates,
    }
    if structure_plan is not None:
        response["structure_plan"] = structure_plan

    return 200, response
