from __future__ import annotations

import copy
import datetime as dt
from typing import Dict, Any, Iterable

import pandas as pd

from .scoring import compute_score


def _renormalise(weights: Dict[str, float]) -> Dict[str, float]:
    total = sum(float(v) for v in weights.values())
    if total <= 0:
        return {k: 0.0 for k in weights}
    return {k: float(v) / total for k, v in weights.items()}


def compute_with_weights(asset_id: str, features: Dict[str, Any], config: Dict[str, Any], weights_override: Dict[str, float], as_of: dt.datetime):
    cfg = copy.deepcopy(config)
    cfg["weights"] = weights_override
    return compute_score(asset_id=asset_id, features=features, config=cfg, as_of=as_of)


def sensitivity_test(
    asset_id: str,
    features: Dict[str, Any],
    config: Dict[str, Any],
    delta: float = 0.10,
    as_of: dt.datetime | None = None,
) -> pd.DataFrame:
    as_of = as_of or dt.datetime.utcnow()
    base_weights = dict(config["weights"])
    base_weights = _renormalise(base_weights)
    base = compute_with_weights(asset_id, features, config, base_weights, as_of)
    rows = []
    for k in base_weights:
        w = base_weights[k]
        for direction, mult in [("+10%", 1.0 + delta), ("-10%", max(0.0, 1.0 - delta))]:
            w_mod = dict(base_weights)
            w_mod[k] = w * mult
            w_mod = _renormalise(w_mod)
            s = compute_with_weights(asset_id, features, config, w_mod, as_of)
            rows.append({
                "indicator": k,
                "change": direction,
                "baseline": float(base.total_risk_0_100),
                "new_score": float(s.total_risk_0_100),
                "difference": float(s.total_risk_0_100) - float(base.total_risk_0_100),
            })
    return pd.DataFrame(rows).sort_values(["indicator", "change"])


def ablation_test(
    asset_id: str,
    features: Dict[str, Any],
    config: Dict[str, Any],
    as_of: dt.datetime | None = None,
) -> pd.DataFrame:
    as_of = as_of or dt.datetime.utcnow()
    groups = config.get("indicator_groups") or {}
    on_chain = set(groups.get("on_chain") or [])
    off_chain = set(groups.get("off_chain") or [])
    base_weights = _renormalise(dict(config["weights"]))
    base = compute_with_weights(asset_id, features, config, base_weights, as_of)

    def only(group: set[str]) -> float:
        w = {k: (base_weights.get(k, 0.0) if k in group else 0.0) for k in base_weights}
        w = _renormalise(w)
        s = compute_with_weights(asset_id, features, config, w, as_of)
        return float(s.total_risk_0_100)

    return pd.DataFrame([
        {"model": "Combined view", "score": float(base.total_risk_0_100)},
        {"model": "On-chain only", "score": only(on_chain)},
        {"model": "Off-chain only", "score": only(off_chain)},
    ])


def _project_features(features: Dict[str, Any], horizon_days: int, mode: str = "base") -> Dict[str, Any]:
    projected = copy.deepcopy(features)
    h = max(0.0, float(horizon_days))
    horizon_ratio = min(1.0, h / 7.0)

    supply = projected.get("supply")
    minted = projected.get("minted_24h")
    burned = projected.get("burned_24h")
    if supply not in (None, 0) and (minted is not None or burned is not None):
        net = float(minted or 0.0) - float(burned or 0.0)
        supply_change_pct = abs(net) / float(supply) * 100.0
        if supply_change_pct >= 2.0:
            factor = 1.0 + 0.10 * horizon_ratio
        else:
            factor = 1.0 - 0.25 * horizon_ratio
        if mode == "better":
            factor -= 0.10 * horizon_ratio
        elif mode == "worse":
            factor += 0.15 * horizon_ratio
        projected_net = net * max(0.40, factor)
        projected["minted_24h"] = max(projected_net, 0.0)
        projected["burned_24h"] = max(-projected_net, 0.0)

    tx24 = projected.get("tx_count_24h")
    txavg = projected.get("tx_avg_30d")
    if tx24 is not None and txavg not in (None, 0):
        tx24 = float(tx24)
        txavg = float(txavg)
        deviation = tx24 - txavg
        severity = min(abs(deviation) / txavg, 1.0)
        persistence = 0.60 + 0.30 * severity
        factor = max(0.40, persistence - 0.10 * horizon_ratio)
        if mode == "better":
            factor = max(0.30, factor - 0.15 * horizon_ratio)
        elif mode == "worse":
            factor = min(1.10, factor + 0.12 * horizon_ratio)
        projected["tx_count_24h"] = txavg + deviation * factor

    token_price = projected.get("token_price")
    underlying = projected.get("underlying_price")
    if token_price is not None and underlying not in (None, 0):
        token_price = float(token_price)
        underlying = float(underlying)
        deviation = token_price - underlying
        dev_pct = abs(deviation) / underlying * 100.0
        persistence = 0.55 if dev_pct < 1.0 else 0.75 if dev_pct < 3.0 else 0.90
        factor = max(0.40, persistence - 0.08 * horizon_ratio)
        if mode == "better":
            factor = max(0.25, factor - 0.18 * horizon_ratio)
        elif mode == "worse":
            factor = min(1.05, factor + 0.10 * horizon_ratio)
        projected["token_price"] = underlying + deviation * factor

    return projected


def forecast_risk_path(
    asset_id: str,
    features: Dict[str, Any],
    config: Dict[str, Any],
    as_of: dt.datetime | None = None,
    horizons: Iterable[int] = range(0, 8),
) -> pd.DataFrame:
    as_of = as_of or dt.datetime.utcnow()
    rows = []
    baseline_score = None
    for h in horizons:
        h = int(h)
        projected_features = _project_features(features, h, mode="base")
        projected_as_of = as_of + dt.timedelta(days=h)
        s = compute_score(asset_id=asset_id, features=projected_features, config=config, as_of=projected_as_of)
        if baseline_score is None:
            baseline_score = float(s.total_risk_0_100)
        rows.append({
            "day": h,
            "date": projected_as_of.date().isoformat(),
            "projected_score": float(s.total_risk_0_100),
            "change_vs_today": float(s.total_risk_0_100) - float(baseline_score),
            "label": s.label,
            "coverage": float(s.coverage) * 100.0,
        })
    return pd.DataFrame(rows)


def scenario_outlook(
    asset_id: str,
    features: Dict[str, Any],
    config: Dict[str, Any],
    as_of: dt.datetime | None = None,
    horizon_days: int = 7,
) -> pd.DataFrame:
    as_of = as_of or dt.datetime.utcnow()
    rows = []
    labels = [
        ("Better week", "better", "If recent pressure eases and the market steadies."),
        ("Most likely", "base", "If the next few days look broadly like today."),
        ("Worse week", "worse", "If current pressure carries on for a bit longer."),
    ]
    for name, mode, note in labels:
        projected_features = _project_features(features, horizon_days, mode=mode)
        projected_as_of = as_of + dt.timedelta(days=horizon_days)
        s = compute_score(asset_id=asset_id, features=projected_features, config=config, as_of=projected_as_of)
        rows.append({
            "scenario": name,
            "score_in_7_days": float(s.total_risk_0_100),
            "risk_band": s.label,
            "what_it_means": note,
        })
    return pd.DataFrame(rows)
