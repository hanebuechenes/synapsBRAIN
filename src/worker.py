import math
import os
import random
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def _clamp01(val: float) -> float:
    if not math.isfinite(val):
        return 0.5
    return max(0.0, min(1.0, float(val)))


class BrainEngine:
    """Bewertet Audio-Out, lokales Knoten-Feedback, Zeitbögen und Events für synapsBrain."""

    GOAL_PROFILES: dict[str, dict[str, float]] = {
        "balanced": {"target_rms": 0.25, "target_flux": 0.18, "exploration": 0.04, "damping": 0.15, "arc_sec": 180.0},
        "drift": {"target_rms": 0.18, "target_flux": 0.08, "exploration": 0.02, "damping": 0.25, "arc_sec": 240.0},
        "kinetic": {"target_rms": 0.35, "target_flux": 0.32, "exploration": 0.08, "damping": 0.10, "arc_sec": 120.0},
        "chaotic": {"target_rms": 0.30, "target_flux": 0.45, "exploration": 0.14, "damping": 0.08, "arc_sec": 90.0},
        "harmonic": {"target_rms": 0.22, "target_flux": 0.11, "exploration": 0.02, "damping": 0.28, "arc_sec": 210.0},
        "rhythmic": {"target_rms": 0.32, "target_flux": 0.36, "exploration": 0.06, "damping": 0.14, "arc_sec": 100.0},
    }

    def __init__(
        self,
        max_workers: int | None = None,
        initial_engine_experience: dict[str, dict[str, float]] | None = None,
    ) -> None:
        cores = os.cpu_count() or 4
        self.workers = max_workers or min(32, max(2, cores // 2))
        self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="synaps-brain-w")
        self._lock = threading.Lock()
        self.goal_profile = "balanced"
        self.mode = "co-pilot"
        self._history: deque[dict[str, float]] = deque(maxlen=240)
        self._engine_experience: dict[str, dict[str, float]] = {}
        if isinstance(initial_engine_experience, dict):
            for eng, vals in initial_engine_experience.items():
                if not isinstance(vals, dict):
                    continue
                name = str(eng or "").strip().lower()
                if not name:
                    continue
                self._engine_experience[name] = {
                    "samples": float(vals.get("samples", 0.0) or 0.0),
                    "avg_fitness": float(vals.get("avg_fitness", 0.5) if vals.get("avg_fitness") is not None else 0.5),
                    "avg_reward": float(vals.get("avg_reward", 0.0) or 0.0),
                    "bias": max(-0.25, min(0.25, float(vals.get("bias", 0.0) or 0.0))),
                }
        self._t0 = time.time()
        self._event_seq = 0
        self._last_event: dict[str, Any] | None = None
        self._last_arc_bucket: int = -1

    def get_engine_experience_snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {k: dict(v) for k, v in self._engine_experience.items()}

    def set_goal(self, profile: str) -> str:
        with self._lock:
            if profile in self.GOAL_PROFILES:
                self.goal_profile = profile
            return self.goal_profile

    def set_mode(self, mode: str) -> str:
        m = str(mode or "").strip().lower()
        if m == "observe":
            m = "manual"
        with self._lock:
            if m in {"manual", "co-pilot", "autonomous", "freeze"}:
                self.mode = m
            return self.mode

    def trigger_event(self, event_type: str = "shift", intensity: float = 0.75, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        valid_types = {"shift", "fill", "swell", "pulse"}
        etype = event_type if event_type in valid_types else "shift"
        with self._lock:
            self._event_seq += 1
            self._last_event = {
                "id": self._event_seq,
                "type": etype,
                "intensity": round(_clamp01(intensity), 3),
                "ts": round(ts, 3),
            }
            return dict(self._last_event)

    def _compute_arc(self, now: float, arc_sec: float) -> tuple[float, float, str, dict[str, Any] | None]:
        period = max(20.0, float(arc_sec))
        phase = ((now - self._t0) % period) / period
        # Dramaturgischer Bogen: sanfter Aufbau -> Verdichtung -> Entspannung
        arc_wave = 0.5 + 0.5 * math.sin(2.0 * math.pi * phase - math.pi * 0.5)
        arc_alt = 0.5 + 0.5 * math.cos(2.0 * math.pi * (phase * 1.5 + 0.15))

        if phase < 0.25:
            label = "grounding"
        elif phase < 0.55:
            label = "ascent"
        elif phase < 0.80:
            label = "crest"
        else:
            label = "release"

        bucket = int(phase * 8.0)
        emitted: dict[str, Any] | None = None
        if bucket != self._last_arc_bucket:
            self._last_arc_bucket = bucket
            if label == "crest":
                etype = "fill" if self.goal_profile in {"kinetic", "chaotic"} else "swell"
            elif label == "ascent":
                etype = "shift"
            else:
                etype = "swell"
            self._event_seq += 1
            self._last_event = {
                "id": self._event_seq,
                "type": etype,
                "intensity": round(0.45 + 0.45 * arc_wave, 3),
                "ts": round(now, 3),
            }

        if self._last_event and (now - float(self._last_event["ts"])) <= 10.0:
            emitted = dict(self._last_event)
        else:
            self._last_event = None

        return arc_wave, arc_alt, label, emitted

    def _score_candidate_weights(
        self,
        edge_weights: dict[str, float],
        rms: float,
        flux: float,
        clipping: bool,
        stagnation: float,
        profile: dict[str, float],
        seed: int,
        engine_bias: float = 0.0,
        edge_bias_map: dict[str, float] | None = None,
    ) -> tuple[float, dict[str, float]]:
        rng = random.Random(seed)
        deltas: dict[str, float] = {}
        exp_step = profile["exploration"] * (1.0 + stagnation * 0.75)
        damp = profile["damping"]
        base_bias = max(-0.25, min(0.25, float(engine_bias or 0.0)))
        eb_map = edge_bias_map or {}

        rms_err = profile["target_rms"] - rms
        flux_err = profile["target_flux"] - flux + (stagnation * 0.12)

        for edge_id, w in edge_weights.items():
            cur = float(w)
            edge_bias = float(eb_map.get(edge_id, base_bias) or 0.0)
            bias_clamped = max(-0.25, min(0.25, edge_bias))
            nudge = (rms_err * 0.08 + flux_err * 0.10 + bias_clamped * 0.15) + rng.uniform(-exp_step, exp_step)
            next_w = max(-1.0, min(1.0, cur * (1.0 - damp * 0.05) + nudge))
            if clipping:
                next_w *= 0.85
            deltas[edge_id] = round(next_w - cur, 4)

        fitness = 1.0 - min(
            1.0,
            abs(rms_err) + abs(flux_err) + (0.6 if clipping else 0.0) + stagnation * 0.25,
        )
        return fitness, deltas

    def evaluate_telemetry(self, payload: dict[str, Any]) -> dict[str, Any]:
        audio_out = payload.get("audio_out") or {}
        node_local = payload.get("node_local") or []
        wp = payload.get("weights_and_params") or {}

        rms = float(audio_out.get("rms", 0.0) or 0.0)
        peak = float(audio_out.get("peak", 0.0) or 0.0)
        clip_count = int(audio_out.get("clip_count", 0) or 0)
        clipping = bool(audio_out.get("clipping", False)) or (clip_count > 0) or (peak >= 0.99)
        dyn_range = _clamp01(float(audio_out.get("dynamic_range", 0.0) or 0.0))
        stereo_bal = max(-1.0, min(1.0, float(audio_out.get("stereo_balance", 0.0) or 0.0)))
        master_bands = audio_out.get("bands") if isinstance(audio_out.get("bands"), dict) else {}
        flux = float(audio_out.get("spectral_flux", 0.0) or 0.0)
        edge_weights = dict(wp.get("edge_weights") or {})
        incoming_goal = wp.get("goal_profile")

        now = time.time()
        with self._lock:
            if isinstance(incoming_goal, str) and incoming_goal in self.GOAL_PROFILES:
                self.goal_profile = incoming_goal
            profile_name = self.goal_profile
            mode = self.mode
            profile = dict(self.GOAL_PROFILES[profile_name])
            self._history.append({"ts": now, "rms": rms, "flux": flux})
            hist = list(self._history)
            arc_wave, arc_alt, arc_label, last_event = self._compute_arc(now, profile["arc_sec"])

        n_hist = max(1, len(hist))
        avg_flux = sum(x["flux"] for x in hist) / n_hist
        half = max(1, len(hist) // 2)
        recent_flux = sum(x["flux"] for x in hist[-half:]) / half
        older_flux = sum(x["flux"] for x in hist[:half]) / half
        flux_trend = recent_flux - older_flux

        stagnation = max(0.0, min(1.0, (0.12 - avg_flux) * 5.0)) if avg_flux < 0.12 else 0.0
        low_b = _clamp01(float(master_bands.get("low", 0.33) or 0.33))
        high_b = _clamp01(float(master_bands.get("high", 0.33) or 0.33))
        imbalance_pen = min(0.25, abs(stereo_bal) * 0.20)

        novelty = _clamp01(
            0.40 * flux
            + 0.30 * avg_flux
            + 0.18 * max(0.0, flux_trend)
            + 0.12 * (1.0 - arc_wave)
            + 0.10 * dyn_range
        )
        variance = sum((x["rms"] - profile["target_rms"]) ** 2 for x in hist) / n_hist
        stability = _clamp01(1.0 - math.sqrt(variance) - imbalance_pen * 0.5)

        energy = _clamp01(
            0.45 * min(1.0, rms / max(0.05, profile["target_rms"] * 1.3))
            + 0.35 * arc_wave
            + 0.20 * stability
        )
        clip_penalty = 0.28 if clipping else (0.12 if peak >= 0.90 else 0.0)
        tension = _clamp01(
            0.35 * min(1.0, flux / max(0.05, profile["target_flux"] * 1.4))
            + 0.30 * arc_alt
            + 0.20 * stagnation
            + 0.10 * high_b
            - clip_penalty
        )
        density = _clamp01(0.45 * energy + 0.30 * novelty + 0.25 * arc_alt)
        warmth = _clamp01(
            0.45 * (1.0 - tension)
            + 0.30 * low_b
            + 0.25 * (1.0 - arc_wave * 0.5)
        )
        drift_rate = _clamp01(0.50 * novelty + 0.25 * stagnation + 0.15 * arc_alt + 0.10 * dyn_range)

        node_clip_sum = sum(int(n.get("audio_clips", 0) or 0) for n in node_local)
        sat_count = sum(
            1
            for n in node_local
            if float(n.get("saturation", 0.0) or 0.0) > 0.85
            or float(n.get("audio_peak", 0.0) or 0.0) >= 0.98
            or int(n.get("audio_clips", 0) or 0) > 0
        )
        relevance = _clamp01(
            0.22
            + novelty * 0.28
            + (1.0 - stability) * 0.18
            + stagnation * 0.14
            + dyn_range * 0.10
            + (0.25 if clipping or sat_count > 0 or node_clip_sum > 0 else 0.0)
        )

        node_to_engine: dict[str, str] = {}
        for n in node_local:
            if isinstance(n, dict) and n.get("node_id") and n.get("engine"):
                node_to_engine[str(n["node_id"])] = str(n["engine"]).strip().lower()

        _active_set = sorted(set(node_to_engine.values()))
        with self._lock:
            _engine_bias_map: dict[str, float] = {
                e: round(max(-0.25, min(0.25, float(self._engine_experience[e].get("bias", 0.0) or 0.0))), 4)
                for e in _active_set
                if e in self._engine_experience
            }
        _pre_bias = round(sum(_engine_bias_map.values()) / len(_engine_bias_map), 4) if _engine_bias_map else 0.0
        _edge_bias_map: dict[str, float] = {}
        for _eid in edge_weights:
            _nid = str(_eid).split(":", 1)[0]
            _eng = node_to_engine.get(_nid)
            _edge_bias_map[str(_eid)] = _engine_bias_map.get(_eng or "", _pre_bias)
        candidate_count = min(8, self.workers)
        base_seed = int(now * 1000)
        futures = [
            self._pool.submit(
                self._score_candidate_weights,
                edge_weights,
                rms,
                flux,
                clipping,
                stagnation,
                profile,
                base_seed + i,
                _pre_bias,
                _edge_bias_map,
            )
            for i in range(candidate_count)
        ]
        results = [f.result() for f in futures]
        best_fitness, best_deltas = max(results, key=lambda item: item[0])

        reward = max(-1.0, min(1.0, best_fitness * 2.0 - 1.0))
        active_engines = sorted({
            str(n.get("engine")).strip().lower()
            for n in node_local
            if isinstance(n, dict) and n.get("engine")
        })
        with self._lock:
            biases = [
                float(self._engine_experience[e]["bias"])
                for e in active_engines
                if e in self._engine_experience and "bias" in self._engine_experience[e]
            ]
        active_engine_bias = round(sum(biases) / len(biases), 4) if biases else 0.0
        mean_delta = (sum(best_deltas.values()) / len(best_deltas)) if best_deltas else 0.0
        with self._lock:
            for eng in active_engines:
                exp = self._engine_experience.setdefault(
                    eng,
                    {"samples": 0.0, "avg_fitness": 0.5, "avg_reward": 0.0, "bias": 0.0},
                )
                n_cnt = exp["samples"] + 1.0
                alpha_e = min(0.25, 1.0 / min(n_cnt, 20.0))
                exp["samples"] = n_cnt
                exp["avg_fitness"] = round(exp["avg_fitness"] + alpha_e * (best_fitness - exp["avg_fitness"]), 4)
                exp["avg_reward"] = round(exp["avg_reward"] + alpha_e * (reward - exp["avg_reward"]), 4)
                if reward > 0.05:
                    exp["bias"] = round(max(-0.25, min(0.25, exp["bias"] + alpha_e * mean_delta * 0.5)), 4)
            engine_exp_snap = {k: dict(v) for k, v in self._engine_experience.items()}
        apply_controls = mode in {"co-pilot", "autonomous"}

        control_msg = {
            "type": "control",
            "ts": now,
            "mode": mode,
            "goal_profile": profile_name,
            "edge_weight_deltas": best_deltas if apply_controls else {},
            "engine_bias": active_engine_bias,
            "engine_biases": _engine_bias_map if apply_controls else {},
            "damping": profile["damping"],
            "master_gain_trim": (-0.12 if clipping else (-0.05 if peak >= 0.92 else 0.0)),
        }

        brain_state_msg = {
            "type": "brain_state",
            "ts": now,
            "goal_profile": profile_name,
            "mode": mode,
            "arc_phase": arc_label,
            "energy": round(energy, 4),
            "tension": round(tension, 4),
            "novelty": round(novelty, 4),
            "density": round(density, 4),
            "warmth": round(warmth, 4),
            "drift_rate": round(drift_rate, 4),
            "stability": round(stability, 4),
            "stagnation": round(stagnation, 4),
            "flux_trend": round(flux_trend, 4),
            "reward": round(reward, 4),
            "relevance": round(relevance, 4),
            "peak": peak,
            "clipping": clipping,
            "clip_count": clip_count + node_clip_sum,
            "dynamic_range": round(dyn_range, 4),
            "stereo_balance": round(stereo_bal, 3),
            "last_event": last_event,
            "engine_experience": engine_exp_snap,
        }

        return {
            "relevance": relevance,
            "novelty": novelty,
            "stability": stability,
            "reward": reward,
            "control": control_msg if apply_controls else None,
            "brain_state": brain_state_msg,
        }

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
