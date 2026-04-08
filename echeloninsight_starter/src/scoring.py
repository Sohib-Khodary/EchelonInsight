"""
EchelonInsight: explainable scoring engine.

Design notes:
- Each indicator is normalised to a 0..1 risk scale.
- The model combines available indicators into a base score.
- A separate coverage adjustment is added when too many checks are missing.
- Extra fields are returned so the dashboard can show diagnostics clearly.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _minmax_risk(value: Optional[float], vmin: float, vmax: float) -> Optional[float]:
    """Map value to 0..1 where low is good and high is risky."""
    if value is None:
        return None
    if vmax <= vmin:
        raise ValueError("Invalid min/max")
    return _clip((value - vmin) / (vmax - vmin), 0.0, 1.0)


def _bool_risk(flag: Optional[bool], risky_if_true: bool = True) -> Optional[float]:
    if flag is None:
        return None
    return 1.0 if (flag is True and risky_if_true) or (flag is False and not risky_if_true) else 0.0


def _tier_risk(tier: Optional[str]) -> Optional[float]:
    """A = low risk, B = medium, C = high. Unknown returns None."""
    if tier is None:
        return None
    mapping = {"A": 0.0, "B": 0.5, "C": 1.0}
    return mapping.get(str(tier).strip().upper())


@dataclass
class ScoreResult:
    asset_id: str
    as_of: dt.datetime
    total_risk_0_100: float
    base_risk_0_100: float
    trust_score_0_100: float
    label: str
    subscores: Dict[str, float]
    coverage: float
    missing_data_penalty: float
    indicator_risks: Dict[str, Optional[float]]
    indicator_risk_0_1: Dict[str, Optional[float]]
    contributions: Dict[str, float]
    indicator_contributions_pts: Dict[str, float]
    engineered_values: Dict[str, Any]
    available_indicators: List[str]
    missing_indicators: List[str]
    top_reasons: List[str]


def compute_score(
    asset_id: str,
    features: Dict[str, Any],
    config: Dict[str, Any],
    as_of: Optional[dt.datetime] = None,
) -> ScoreResult:
    as_of = as_of or dt.datetime.utcnow()

    weights: Dict[str, float] = config["weights"]
    norm = config["normalization"]
    missing_cfg = config["missing_data"]
    labels = config["labels"]

    supply = features.get("supply")
    minted = features.get("minted_24h")
    burned = features.get("burned_24h")
    supply_change_pct = None
    if supply and supply > 0 and (minted is not None or burned is not None):
        delta = (minted or 0) - (burned or 0)
        supply_change_pct = abs(delta) / float(supply) * 100.0

    tx24 = features.get("tx_count_24h")
    txavg = features.get("tx_avg_30d")
    tx_anom = None
    if tx24 is not None and txavg is not None and txavg > 0:
        tx_anom = abs(tx24 - txavg) / txavg * 3.0

    top10 = features.get("top10_holders_pct")
    contract_verified = features.get("contract_verified")
    proxy_upgradeable = features.get("proxy_upgradeable")

    audit_date = features.get("audit_date")
    audit_age_days = None
    if audit_date:
        if isinstance(audit_date, str):
            audit_date = dt.date.fromisoformat(audit_date)
        if isinstance(audit_date, dt.datetime):
            audit_date = audit_date.date()
        audit_age_days = (as_of.date() - audit_date).days

    custodian_tier = features.get("custodian_tier")
    docs_completeness = features.get("docs_completeness")
    docs_incompleteness = None if docs_completeness is None else (1.0 - float(docs_completeness))

    underlying_price = features.get("underlying_price")
    token_price = features.get("token_price")
    price_dev_pct = None
    if underlying_price and underlying_price > 0 and token_price is not None:
        price_dev_pct = abs(float(token_price) - float(underlying_price)) / float(underlying_price) * 100.0

    redemption_clarity = features.get("redemption_clarity")
    redemption_unclear = None if redemption_clarity is None else (1.0 - float(redemption_clarity))

    engineered_values: Dict[str, Any] = {
        "supply_change_24h_pct": supply_change_pct,
        "tx_anomaly_score": tx_anom,
        "holder_concentration_top10_pct": top10,
        "contract_verified": contract_verified,
        "admin_privileges_risk": proxy_upgradeable,
        "audit_age_days": audit_age_days,
        "custodian_tier_risk": custodian_tier,
        "docs_incompleteness": docs_incompleteness,
        "price_deviation_pct": price_dev_pct,
        "redemption_unclear": redemption_unclear,
    }

    indicator_risks: Dict[str, Optional[float]] = {
        "supply_change_24h_pct": _minmax_risk(supply_change_pct, norm["supply_change_24h_pct"]["min"], norm["supply_change_24h_pct"]["max"]),
        "tx_anomaly_score": _minmax_risk(tx_anom, norm["tx_anomaly_score"]["min"], norm["tx_anomaly_score"]["max"]),
        "holder_concentration_top10_pct": _minmax_risk(top10, norm["holder_concentration_top10_pct"]["min"], norm["holder_concentration_top10_pct"]["max"]),
        "contract_verified": _bool_risk(contract_verified, risky_if_true=False),
        "admin_privileges_risk": _bool_risk(proxy_upgradeable, risky_if_true=True),
        "audit_age_days": _minmax_risk(audit_age_days, norm["audit_age_days"]["min"], norm["audit_age_days"]["max"]),
        "custodian_tier_risk": _tier_risk(custodian_tier),
        "docs_incompleteness": _clip(docs_incompleteness, 0.0, 1.0) if docs_incompleteness is not None else None,
        "price_deviation_pct": _minmax_risk(price_dev_pct, norm["price_deviation_pct"]["min"], norm["price_deviation_pct"]["max"]),
        "redemption_unclear": _clip(redemption_unclear, 0.0, 1.0) if redemption_unclear is not None else None,
    }

    available_indicators = [k for k, v in indicator_risks.items() if v is not None]
    missing_indicators = [k for k, v in indicator_risks.items() if v is None]
    coverage = len(available_indicators) / max(1, len(indicator_risks))

    min_cov = float(missing_cfg["min_coverage_no_penalty"])
    max_pen = float(missing_cfg["max_penalty_points"])
    missing_pen = 0.0
    if coverage < min_cov:
        missing_pen = max_pen * (min_cov - coverage) / min_cov
        missing_pen = _clip(missing_pen, 0.0, max_pen)

    weighted_sum = 0.0
    weight_used = 0.0
    contributions: Dict[str, float] = {}
    for key, weight in weights.items():
        risk_value = indicator_risks.get(key)
        if risk_value is None:
            contributions[key] = 0.0
            continue
        weighted_sum += float(weight) * float(risk_value)
        weight_used += float(weight)
        contributions[key] = float(weight) * float(risk_value) * 100.0

    base_score = (weighted_sum / weight_used) * 100.0 if weight_used > 0 else 0.0
    total = _clip(base_score + missing_pen, 0.0, 100.0)
    trust_score = 100.0 - total

    onchain_keys = [
        "supply_change_24h_pct",
        "tx_anomaly_score",
        "holder_concentration_top10_pct",
        "contract_verified",
        "admin_privileges_risk",
    ]
    offchain_keys = [
        "audit_age_days",
        "custodian_tier_risk",
        "docs_incompleteness",
        "price_deviation_pct",
        "redemption_unclear",
    ]

    def _subscore(keys: List[str]) -> float:
        weighted_score = 0.0
        used_weight = 0.0
        for key in keys:
            risk_value = indicator_risks.get(key)
            weight = float(weights.get(key, 0.0))
            if risk_value is None or weight == 0:
                continue
            weighted_score += weight * risk_value
            used_weight += weight
        return (weighted_score / used_weight) * 100.0 if used_weight > 0 else float("nan")

    subscores = {
        "on_chain_risk": _subscore(onchain_keys),
        "off_chain_risk": _subscore(offchain_keys),
        "data_coverage_pct": coverage * 100.0,
        "missing_data_penalty_points": missing_pen,
        "base_risk_before_coverage": base_score,
    }

    if total >= labels["high"]:
        label = "HIGH"
    elif total >= labels["medium"]:
        label = "MEDIUM"
    else:
        label = "LOW"

    reason_templates = {
        "audit_age_days": "The latest audit or attestation is {audit_age_days} days old.",
        "custodian_tier_risk": "Custodian quality is rated Tier {custodian_tier}.",
        "price_deviation_pct": "The token price differs from its reference asset by about {price_deviation_pct:.2f}%.",
        "docs_incompleteness": "Document coverage is about {docs_completeness_pct:.0f}%.",
        "redemption_unclear": "Redemption clarity is about {redemption_clarity_pct:.0f}%.",
        "supply_change_24h_pct": "Net mint or burn activity was about {supply_change_24h_pct:.2f}% of supply over 24 hours.",
        "tx_anomaly_score": "Transaction activity differs from the recent baseline (score {tx_anomaly_score:.2f}).",
        "holder_concentration_top10_pct": "The top ten holders account for about {top10_holders_pct:.1f}%.",
        "contract_verified": "The smart contract source is not publicly verified.",
        "admin_privileges_risk": "The contract appears to allow upgrade or admin control.",
    }

    context = dict(features)
    context.update(
        {
            "audit_age_days": audit_age_days,
            "custodian_tier": custodian_tier,
            "price_deviation_pct": price_dev_pct or 0.0,
            "docs_completeness": float(docs_completeness) if docs_completeness is not None else float("nan"),
            "docs_completeness_pct": (float(docs_completeness) * 100.0) if docs_completeness is not None else float("nan"),
            "redemption_clarity": float(redemption_clarity) if redemption_clarity is not None else float("nan"),
            "redemption_clarity_pct": (float(redemption_clarity) * 100.0) if redemption_clarity is not None else float("nan"),
            "supply_change_24h_pct": supply_change_pct or 0.0,
            "tx_anomaly_score": tx_anom or 0.0,
            "top10_holders_pct": top10 or 0.0,
        }
    )

    top_reasons: List[str] = []
    for key, pts in sorted(contributions.items(), key=lambda item: item[1], reverse=True):
        if pts <= 0:
            continue
        template = reason_templates.get(key)
        if not template:
            continue
        try:
            top_reasons.append(template.format(**context) + f" (+{pts:.1f} pts)")
        except Exception:
            top_reasons.append(f"{key} added +{pts:.1f} pts")
        if len(top_reasons) >= 5:
            break

    if missing_pen > 0:
        top_reasons.append(f"Coverage adjustment added +{missing_pen:.1f} pts because {coverage * 100:.0f}% of indicators were available.")

    return ScoreResult(
        asset_id=asset_id,
        as_of=as_of,
        total_risk_0_100=total,
        base_risk_0_100=base_score,
        trust_score_0_100=trust_score,
        label=label,
        subscores=subscores,
        coverage=coverage,
        missing_data_penalty=missing_pen,
        indicator_risks=indicator_risks,
        indicator_risk_0_1=indicator_risks,
        contributions=contributions,
        indicator_contributions_pts=contributions,
        engineered_values=engineered_values,
        available_indicators=available_indicators,
        missing_indicators=missing_indicators,
        top_reasons=top_reasons,
    )
