from __future__ import annotations

import math
from typing import Any


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def extract_wide_tensor_and_features(
    samples: list[float],
    sample_rate: int = 44100,
    base_metrics: dict[str, Any] | None = None,
    n_segments: int = 8,
    n_bands: int = 6,
) -> tuple[dict[str, float], list[float]]:
    """Extrahiert breite Audio-Kennzahlen und einen kompakten float32-Tensor (n_segments x n_bands)."""
    sr = max(8000, int(sample_rate or 44100))
    n_seg = max(2, int(n_segments))
    n_bnd = max(2, int(n_bands))
    metrics = dict(base_metrics or {})

    if not samples:
        tensor_flat = [0.0] * (n_seg * n_bnd)
        feats = {
            "rms_db": _safe_float(metrics.get("rms_db"), -96.0),
            "peak_db": _safe_float(metrics.get("peak_db"), -96.0),
            "crest_factor_db": _safe_float(metrics.get("crest_factor_db"), 0.0),
            "sub_energy": _safe_float(metrics.get("sub_energy"), 0.0),
            "low_mid_energy": _safe_float(metrics.get("low_mid_energy"), 0.0),
            "high_mid_energy": _safe_float(metrics.get("high_mid_energy"), 0.0),
            "air_energy": _safe_float(metrics.get("air_energy"), 0.0),
            "spectral_centroid_hz": _safe_float(metrics.get("spectral_centroid_hz"), 0.0),
            "spectral_flux": _safe_float(metrics.get("spectral_flux"), 0.0),
            "zero_crossing_rate": 0.0,
            "onset_density": _safe_float(metrics.get("onset_density"), 0.0),
            "dynamic_range_db": 0.0,
            "clipping_ratio": 0.0,
        }
        return feats, tensor_flat

    n_samples = len(samples)
    clean = [s if math.isfinite(s) else 0.0 for s in samples]

    sum_sq = 0.0
    peak = 0.0
    clipped = 0
    zcr_count = 0
    prev = clean[0]

    for idx, s in enumerate(clean):
        a = abs(s)
        if a > peak:
            peak = a
        if a >= 0.999:
            clipped += 1
        sum_sq += s * s
        if idx > 0 and ((prev >= 0.0 and s < 0.0) or (prev < 0.0 and s >= 0.0)):
            zcr_count += 1
        prev = s

    rms = math.sqrt(sum_sq / max(1, n_samples))
    rms_db = 20.0 * math.log10(max(rms, 1e-8))
    peak_db = 20.0 * math.log10(max(peak, 1e-8))
    crest_db = max(0.0, peak_db - rms_db)
    zcr = zcr_count / max(1, n_samples - 1)
    clip_ratio = clipped / max(1, n_samples)

    # Segment-Energien und Envelope-Schwankung (Spectral Flux / Modulationsdynamik)
    seg_len = max(1, n_samples // n_seg)
    seg_rms_db: list[float] = []
    seg_zcr: list[float] = []
    for g in range(n_seg):
        start = g * seg_len
        end = n_samples if g == n_seg - 1 else min(n_samples, (g + 1) * seg_len)
        chunk = clean[start:end]
        if not chunk:
            seg_rms_db.append(-96.0)
            seg_zcr.append(0.0)
            continue
        c_sq = sum(x * x for x in chunk) / len(chunk)
        seg_rms_db.append(20.0 * math.log10(max(math.sqrt(c_sq), 1e-8)))
        c_zc = sum(
            1
            for j in range(1, len(chunk))
            if (chunk[j - 1] >= 0.0 and chunk[j] < 0.0) or (chunk[j - 1] < 0.0 and chunk[j] >= 0.0)
        )
        seg_zcr.append(c_zc / max(1, len(chunk) - 1))

    dyn_range_db = max(seg_rms_db) - min(seg_rms_db) if seg_rms_db else 0.0
    flux_diffs = [abs(seg_rms_db[j] - seg_rms_db[j - 1]) for j in range(1, len(seg_rms_db))]
    spectral_flux = _safe_float(
        metrics.get("spectral_flux"),
        min(1.0, (sum(flux_diffs) / max(1, len(flux_diffs))) / 24.0),
    )

    # Frequenzband-Anteile aus bestehenden Metriken oder ZCR-Heuristik ableiten
    sub_e = _safe_float(metrics.get("sub_energy"), max(0.0, min(1.0, 1.0 - zcr * 8.0)))
    low_mid_e = _safe_float(metrics.get("low_mid_energy"), max(0.0, min(1.0, 0.55 - abs(zcr - 0.08) * 3.0)))
    high_mid_e = _safe_float(metrics.get("high_mid_energy"), max(0.0, min(1.0, zcr * 4.5)))
    air_e = _safe_float(metrics.get("air_energy"), max(0.0, min(1.0, zcr * 6.5)))
    centroid_hz = _safe_float(metrics.get("spectral_centroid_hz"), 180.0 + zcr * sr * 0.5)
    onset_density = _safe_float(metrics.get("onset_density"), min(16.0, dyn_range_db * 0.45))

    feats = {
        "rms_db": round(rms_db, 3),
        "peak_db": round(peak_db, 3),
        "crest_factor_db": round(crest_db, 3),
        "sub_energy": round(sub_e, 4),
        "low_mid_energy": round(low_mid_e, 4),
        "high_mid_energy": round(high_mid_e, 4),
        "air_energy": round(air_e, 4),
        "spectral_centroid_hz": round(centroid_hz, 2),
        "spectral_flux": round(spectral_flux, 4),
        "zero_crossing_rate": round(zcr, 5),
        "onset_density": round(onset_density, 4),
        "dynamic_range_db": round(dyn_range_db, 3),
        "clipping_ratio": round(clip_ratio, 6),
    }

    # Kompakten Tensor (n_seg x n_bnd) aufbauen: [norm_rms, zcr_norm, sub, low_mid, high_mid, air]
    tensor_flat: list[float] = []
    for g in range(n_seg):
        norm_env = max(0.0, min(1.0, (seg_rms_db[g] + 60.0) / 60.0))
        norm_zc = max(0.0, min(1.0, seg_zcr[g] * 6.0))
        band_vec = [
            round(norm_env, 4),
            round(norm_zc, 4),
            round(sub_e * (0.7 + 0.3 * norm_env), 4),
            round(low_mid_e * (0.75 + 0.25 * norm_env), 4),
            round(high_mid_e * (0.6 + 0.4 * norm_zc), 4),
            round(air_e * (0.5 + 0.5 * norm_zc), 4),
        ]
        if len(band_vec) != n_bnd:
            band_vec = (band_vec + [0.0] * n_bnd)[:n_bnd]
        tensor_flat.extend(band_vec)

    return feats, tensor_flat


def generate_style_and_feeling_tags(features: dict[str, Any], role: str = "") -> dict[str, Any]:
    """Leitet deterministische Stil-, Feeling-, Timbre-, Bewegungs- und Qualitäts-Tags mit Konfidenz ab."""
    sub = _safe_float(features.get("sub_energy"))
    low_mid = _safe_float(features.get("low_mid_energy"))
    high_mid = _safe_float(features.get("high_mid_energy"))
    air = _safe_float(features.get("air_energy"))
    centroid = _safe_float(features.get("spectral_centroid_hz"), 500.0)
    flux = _safe_float(features.get("spectral_flux"))
    crest = _safe_float(features.get("crest_factor_db"))
    rms_db = _safe_float(features.get("rms_db"), -24.0)
    onset = _safe_float(features.get("onset_density"))
    clip = _safe_float(features.get("clipping_ratio"))

    style_tags: dict[str, float] = {}
    mood_tags: dict[str, float] = {}
    timbre_tags: dict[str, float] = {}
    motion_tags: dict[str, float] = {}
    quality_tags: dict[str, float] = {}

    # Stil-Affinitäten
    dub_score = min(1.0, max(0.0, 0.55 * sub + 0.25 * low_mid + 0.20 * (1.0 - min(1.0, centroid / 3500.0))))
    if dub_score >= 0.45:
        style_tags["dub_techno"] = round(dub_score, 3)

    deep_score = min(1.0, max(0.0, 0.45 * sub + 0.30 * low_mid + 0.25 * (1.0 - min(1.0, flux * 1.4))))
    if deep_score >= 0.45:
        style_tags["deep_techno"] = round(deep_score, 3)

    hypno_score = min(1.0, max(0.0, 0.5 * flux + 0.3 * min(1.0, onset / 6.0) + 0.2 * (1.0 - abs(centroid - 900.0) / 2500.0)))
    if hypno_score >= 0.45:
        style_tags["minimal_hypnotic"] = round(hypno_score, 3)

    drone_score = min(1.0, max(0.0, 0.65 * (1.0 - min(1.0, onset / 5.0)) + 0.35 * (1.0 - flux)))
    if drone_score >= 0.50:
        style_tags["ambient_drone"] = round(drone_score, 3)

    ind_score = min(1.0, max(0.0, 0.45 * high_mid + 0.30 * min(1.0, crest / 18.0) + 0.25 * min(1.0, air * 1.5)))
    if ind_score >= 0.50:
        style_tags["industrial_dark"] = round(ind_score, 3)

    # Feeling / Stimmung
    if hypno_score >= 0.48:
        mood_tags["hypnotisch"] = round(hypno_score, 3)
    if sub >= 0.55 and centroid < 1600.0:
        mood_tags["tief_unterwasser"] = round(min(1.0, sub * 0.85 + 0.15), 3)
    if air >= 0.35 or high_mid >= 0.45:
        mood_tags["kalt_metallisch"] = round(min(1.0, 0.5 * air + 0.5 * high_mid), 3)
    if sub >= 0.45 and low_mid >= 0.35 and crest < 16.0:
        mood_tags["warm_analog"] = round(min(1.0, 0.5 * sub + 0.5 * low_mid), 3)
    if drone_score >= 0.48 and crest < 12.0:
        mood_tags["schwebend_meditativ"] = round(drone_score, 3)
    if rms_db > -18.0 and sub >= 0.45:
        mood_tags["drueckend"] = round(min(1.0, max(0.4, (rms_db + 30.0) / 20.0)), 3)

    # Timbre / Klangfarbe
    if sub >= 0.5:
        timbre_tags["sub_dominant"] = round(min(1.0, sub), 3)
    if centroid < 1400.0:
        timbre_tags["dunkel_gefiltert"] = round(min(1.0, 1.0 - centroid / 2200.0), 3)
    elif centroid > 2600.0:
        timbre_tags["offen_hell"] = round(min(1.0, centroid / 6000.0), 3)
    if crest >= 14.0 or onset >= 4.0:
        timbre_tags["transientenreich"] = round(min(1.0, 0.5 * min(1.0, crest / 20.0) + 0.5 * min(1.0, onset / 8.0)), 3)
    if air >= 0.3 and flux >= 0.25:
        timbre_tags["flaechenhaft_verwaschen"] = round(min(1.0, 0.5 * air + 0.5 * flux), 3)

    # Bewegung / Rhythmus
    if onset >= 3.5:
        motion_tags["pulsierend_perkussiv"] = round(min(1.0, onset / 8.0), 3)
    if flux >= 0.35:
        motion_tags["morphend_lebendig"] = round(min(1.0, flux), 3)
    if onset < 2.0 and flux < 0.25:
        motion_tags["ruhig_fliessend"] = round(min(1.0, 1.0 - 0.5 * flux), 3)

    # Qualität / Pegel
    if clip > 0.0005 or rms_db > -3.0:
        quality_tags["clipping_warnung"] = round(min(1.0, max(0.5, clip * 200.0)), 3)
    elif rms_db < -48.0:
        quality_tags["sehr_leise"] = round(min(1.0, (-48.0 - rms_db) / 30.0), 3)
    else:
        quality_tags["pegel_sauber"] = 0.85

    if role:
        style_tags[f"role_{role.lower()}"] = 0.7

    all_dicts = (style_tags, mood_tags, timbre_tags, motion_tags, quality_tags)
    flat_keywords = sorted({k for d in all_dicts for k in d.keys()})

    return {
        "style_tags": style_tags,
        "mood_tags": mood_tags,
        "timbre_tags": timbre_tags,
        "motion_tags": motion_tags,
        "quality_tags": quality_tags,
        "keywords": flat_keywords,
    }
