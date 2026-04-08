from __future__ import annotations

import copy
import datetime as dt
import hashlib
import random
from typing import Any, Dict, Optional

import pandas as pd

from .analysis_utils import _project_features
from .scoring import compute_score

DYNAMIC_INDICATORS = [
    "supply_change_24h_pct",
    "tx_anomaly_score",
    "holder_concentration_top10_pct",
    "price_deviation_pct",
    "docs_incompleteness",
    "redemption_unclear",
]

MATERIAL_MOVE_POINTS = 3.0


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value in (None, "", "null"):
            return None
        return float(value)
    except Exception:
        return None


def _deterministic_rng(*parts: Any) -> random.Random:
    seed_text = "|".join(str(part) for part in parts)
    seed_hash = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()
    return random.Random(int(seed_hash[:16], 16))


def _signal_pressure(score) -> float:
    risk_map = getattr(score, "indicator_risk_0_1", None) or getattr(score, "indicator_risks", {}) or {}
    values = []
    for key in DYNAMIC_INDICATORS:
        value = _safe_float(risk_map.get(key))
        if value is not None:
            values.append(value)
    if not values:
        return 0.50
    return sum(values) / len(values)


def _mode_probabilities(signal_pressure: float) -> Dict[str, float]:
    worse = _clip(0.18 + ((signal_pressure - 0.50) * 0.70), 0.12, 0.55)
    better = _clip(0.18 + ((0.50 - signal_pressure) * 0.60), 0.12, 0.50)
    base = max(0.20, 1.0 - worse - better)
    total = better + base + worse
    return {
        "better": better / total,
        "base": base / total,
        "worse": worse / total,
    }


def _sample_mode(rng: random.Random, probabilities: Dict[str, float]) -> str:
    threshold = rng.random()
    running = 0.0
    for mode in ["better", "base", "worse"]:
        running += float(probabilities.get(mode, 0.0))
        if threshold <= running:
            return mode
    return "base"


def _jitter_projected_features(
    projected: Dict[str, Any],
    rng: random.Random,
    signal_pressure: float,
    mode: str,
    horizon_days: int,
) -> Dict[str, Any]:
    out = copy.deepcopy(projected)
    horizon_ratio = min(1.0, max(0.0, float(horizon_days)) / 7.0)
    uncertainty = 0.35 + (0.35 * signal_pressure * horizon_ratio)
    drift = {
        "better": -0.18,
        "base": (signal_pressure - 0.50) * 0.08,
        "worse": 0.18 + max(0.0, signal_pressure - 0.50) * 0.10,
    }.get(mode, 0.0)

    txavg = _safe_float(out.get("tx_avg_30d"))
    tx24 = _safe_float(out.get("tx_count_24h"))
    if txavg not in (None, 0.0) and tx24 is not None:
        deviation = tx24 - txavg
        mult = max(0.20, 1.0 + rng.gauss(drift, 0.20 * uncertainty))
        out["tx_count_24h"] = max(0.0, txavg + (deviation * mult))

    supply = _safe_float(out.get("supply"))
    minted = _safe_float(out.get("minted_24h")) or 0.0
    burned = _safe_float(out.get("burned_24h")) or 0.0
    if supply not in (None, 0.0):
        net = minted - burned
        mult = max(0.20, 1.0 + rng.gauss(drift, 0.16 * uncertainty))
        projected_net = net * mult
        out["minted_24h"] = max(0.0, projected_net)
        out["burned_24h"] = max(0.0, -projected_net)

    token_price = _safe_float(out.get("token_price"))
    underlying = _safe_float(out.get("underlying_price"))
    if token_price is not None and underlying not in (None, 0.0):
        deviation = token_price - underlying
        mult = max(0.15, 1.0 + rng.gauss(drift, 0.18 * uncertainty))
        out["token_price"] = max(0.0001, underlying + (deviation * mult))

    top10 = _safe_float(out.get("top10_holders_pct"))
    if top10 is not None:
        shift = rng.gauss(drift * 5.0, 1.75 * uncertainty)
        out["top10_holders_pct"] = _clip(top10 + shift, 0.0, 100.0)

    docs = _safe_float(out.get("docs_completeness"))
    if docs is not None:
        docs_shift = rng.gauss((-drift) * 0.04, 0.018 * uncertainty)
        out["docs_completeness"] = _clip(docs + docs_shift, 0.0, 1.0)

    redemption = _safe_float(out.get("redemption_clarity"))
    if redemption is not None:
        redemption_shift = rng.gauss((-drift) * 0.05, 0.018 * uncertainty)
        out["redemption_clarity"] = _clip(redemption + redemption_shift, 0.0, 1.0)

    return out


def build_prediction_band(
    asset_id: str,
    features: Dict[str, Any],
    config: Dict[str, Any],
    as_of: dt.datetime | None = None,
    horizon_days: int = 7,
    draws_per_day: int = 81,
) -> pd.DataFrame:
    as_of = as_of or dt.datetime.utcnow()
    current = compute_score(asset_id=asset_id, features=features, config=config, as_of=as_of)
    signal_pressure = _signal_pressure(current)
    probabilities = _mode_probabilities(signal_pressure)

    rows = []
    for day in range(0, int(horizon_days) + 1):
        scores = []
        for draw in range(max(21, int(draws_per_day))):
            rng = _deterministic_rng(asset_id, as_of.date().isoformat(), day, draw)
            mode = _sample_mode(rng, probabilities)
            projected = _project_features(features, day, mode=mode)
            projected = _jitter_projected_features(projected, rng, signal_pressure, mode, day)
            result = compute_score(asset_id=asset_id, features=projected, config=config, as_of=as_of + dt.timedelta(days=day))
            scores.append(float(result.total_risk_0_100))

        dist = pd.Series(scores, dtype=float)
        rows.append(
            {
                "day": day,
                "date": (as_of + dt.timedelta(days=day)).date().isoformat(),
                "expected_score": float(dist.mean()),
                "likely_low": float(dist.quantile(0.10)),
                "likely_high": float(dist.quantile(0.90)),
                "median_score": float(dist.quantile(0.50)),
                "draws": int(len(dist)),
                "signal_pressure": float(signal_pressure),
                "better_week_prob": float(probabilities["better"] * 100.0),
                "base_week_prob": float(probabilities["base"] * 100.0),
                "worse_week_prob": float(probabilities["worse"] * 100.0),
            }
        )
    return pd.DataFrame(rows)


def summarise_prediction_band(
    current_score: float,
    prediction_band_df: pd.DataFrame,
    coverage: float | None = None,
    backtest_rating: str | None = None,
) -> Dict[str, Any]:
    empty = {
        "expected_score": None,
        "expected_change": None,
        "likely_low": None,
        "likely_high": None,
        "probability_higher": None,
        "probability_stable": None,
        "probability_lower": None,
        "probability_high_risk": None,
        "forecast_confidence": "Not available",
        "direction_label": "Not available",
        "plain_english": "A short forecast is not available yet.",
        "better_week_prob": None,
        "base_week_prob": None,
        "worse_week_prob": None,
    }
    if prediction_band_df is None or prediction_band_df.empty:
        return empty

    row = prediction_band_df.sort_values("day").iloc[-1]
    expected_score = _safe_float(row.get("expected_score"))
    likely_low = _safe_float(row.get("likely_low"))
    likely_high = _safe_float(row.get("likely_high"))
    if expected_score is None or likely_low is None or likely_high is None:
        return empty

    spread = likely_high - likely_low
    expected_change = expected_score - float(current_score)
    probability_higher = 100.0 if likely_low >= current_score + MATERIAL_MOVE_POINTS else 0.0
    probability_lower = 100.0 if likely_high <= current_score - MATERIAL_MOVE_POINTS else 0.0

    if probability_higher == 0.0 and probability_lower == 0.0:
        distance_up = max(0.0, (likely_high - current_score) / max(0.1, spread))
        distance_down = max(0.0, (current_score - likely_low) / max(0.1, spread))
        probability_higher = _clip(distance_up * 45.0 + max(0.0, expected_change) * 6.0, 0.0, 100.0)
        probability_lower = _clip(distance_down * 45.0 + max(0.0, -expected_change) * 6.0, 0.0, 100.0)

    probability_stable = _clip(100.0 - probability_higher - probability_lower, 0.0, 100.0)
    probability_high_risk = _clip(((likely_high - 35.0) / 30.0) * 100.0, 0.0, 100.0) if expected_score >= 35 else _clip(((likely_high - 20.0) / 15.0) * 25.0, 0.0, 25.0)

    if expected_change >= 1.0:
        direction_label = "Higher risk likely"
        plain = "The forecast points to slightly higher risk over the next week if current pressure carries on."
    elif expected_change <= -1.0:
        direction_label = "Lower risk likely"
        plain = "The forecast points to slightly lower risk over the next week if current pressure eases."
    else:
        direction_label = "Broadly steady"
        plain = "The forecast points to a broadly steady score over the next week."

    confidence_score = 60.0
    if coverage is not None:
        confidence_score += (float(coverage) - 0.50) * 35.0
    if spread <= 6.0:
        confidence_score += 12.0
    elif spread <= 10.0:
        confidence_score += 5.0
    else:
        confidence_score -= 10.0
    if backtest_rating == "Strong":
        confidence_score += 10.0
    elif backtest_rating == "Useful":
        confidence_score += 4.0
    elif backtest_rating == "Early":
        confidence_score -= 5.0

    if confidence_score >= 75:
        forecast_confidence = "Higher"
    elif confidence_score >= 55:
        forecast_confidence = "Moderate"
    else:
        forecast_confidence = "Lower"

    return {
        "expected_score": expected_score,
        "expected_change": expected_change,
        "likely_low": likely_low,
        "likely_high": likely_high,
        "probability_higher": probability_higher,
        "probability_stable": probability_stable,
        "probability_lower": probability_lower,
        "probability_high_risk": probability_high_risk,
        "forecast_confidence": forecast_confidence,
        "direction_label": direction_label,
        "plain_english": plain,
        "better_week_prob": _safe_float(row.get("better_week_prob")),
        "base_week_prob": _safe_float(row.get("base_week_prob")),
        "worse_week_prob": _safe_float(row.get("worse_week_prob")),
    }
