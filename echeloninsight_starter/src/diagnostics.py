from __future__ import annotations

import datetime as dt
from typing import Any, Dict, Iterable, Optional

import pandas as pd


SCENARIO_WEIGHTS = {
    "Better week": 0.25,
    "Most likely": 0.50,
    "Worse week": 0.25,
}


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def expected_scenario_score(scenario_df: pd.DataFrame) -> Optional[float]:
    if scenario_df is None or scenario_df.empty:
        return None
    needed = {"scenario", "score_in_7_days"}
    if not needed.issubset(set(scenario_df.columns)):
        return None

    weighted_total = 0.0
    weight_used = 0.0
    for _, row in scenario_df.iterrows():
        weight = float(SCENARIO_WEIGHTS.get(str(row.get("scenario")), 0.0))
        score = _safe_float(row.get("score_in_7_days"))
        if weight <= 0 or score is None:
            continue
        weighted_total += weight * score
        weight_used += weight
    if weight_used <= 0:
        return None
    return weighted_total / weight_used


def build_robustness_summary(
    current_score: float,
    scenario_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
) -> Dict[str, Any]:
    current_score = float(current_score)

    expected_7d = expected_scenario_score(scenario_df)
    scenario_spread = None
    if scenario_df is not None and not scenario_df.empty and "score_in_7_days" in scenario_df.columns:
        scenario_values = pd.to_numeric(scenario_df["score_in_7_days"], errors="coerce").dropna()
        if not scenario_values.empty:
            scenario_spread = float(scenario_values.max() - scenario_values.min())

    mean_abs_sensitivity = None
    max_abs_sensitivity = None
    if sensitivity_df is not None and not sensitivity_df.empty and "difference" in sensitivity_df.columns:
        sensitivity_values = pd.to_numeric(sensitivity_df["difference"], errors="coerce").abs().dropna()
        if not sensitivity_values.empty:
            mean_abs_sensitivity = float(sensitivity_values.mean())
            max_abs_sensitivity = float(sensitivity_values.max())

    ablation_range = None
    if ablation_df is not None and not ablation_df.empty and "score" in ablation_df.columns:
        ablation_values = pd.to_numeric(ablation_df["score"], errors="coerce").dropna()
        if not ablation_values.empty:
            ablation_range = float(ablation_values.max() - ablation_values.min())

    spread_component = 0.0 if scenario_spread is None else min(35.0, scenario_spread * 2.5)
    sensitivity_component = 0.0 if mean_abs_sensitivity is None else min(35.0, mean_abs_sensitivity * 12.0)
    ablation_component = 0.0 if ablation_range is None else min(30.0, ablation_range * 0.7)
    stability_score = max(0.0, 100.0 - spread_component - sensitivity_component - ablation_component)

    if stability_score >= 75:
        stability_label = "Stable"
        plain_english = "The result stays fairly steady across the model checks."
    elif stability_score >= 50:
        stability_label = "Moderately stable"
        plain_english = "The result moves a little when assumptions change, but not sharply."
    else:
        stability_label = "Sensitive"
        plain_english = "The result moves more when assumptions change, so treat it with extra care."

    return {
        "expected_7d_score": expected_7d,
        "expected_7d_change": None if expected_7d is None else float(expected_7d - current_score),
        "scenario_spread": scenario_spread,
        "mean_abs_sensitivity": mean_abs_sensitivity,
        "max_abs_sensitivity": max_abs_sensitivity,
        "ablation_range": ablation_range,
        "stability_score": stability_score,
        "stability_label": stability_label,
        "plain_english": plain_english,
    }


def _parse_date(value: Any) -> Optional[dt.date]:
    if value in (None, "", "null"):
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value))
    except Exception:
        return None


def build_quality_summary(score: Any, evidence: Dict[str, Any]) -> Dict[str, Any]:
    available = list(getattr(score, "available_indicators", []) or [])
    missing = list(getattr(score, "missing_indicators", []) or [])
    source_count = len((evidence or {}).get("sources", []) or [])

    checked_date = _parse_date((evidence or {}).get("date_checked"))
    freshness_days = None
    freshness_label = "Undated"
    if checked_date is not None:
        freshness_days = max(0, (getattr(score, "as_of", dt.datetime.now(dt.UTC)).date() - checked_date).days)
        if freshness_days <= 30:
            freshness_label = "Recently checked"
        elif freshness_days <= 90:
            freshness_label = "Checked this quarter"
        else:
            freshness_label = "Checked some time ago"

    coverage_pct = float(getattr(score, "coverage", 0.0)) * 100.0
    if coverage_pct >= 80:
        coverage_label = "Broad"
    elif coverage_pct >= 50:
        coverage_label = "Partial"
    else:
        coverage_label = "Limited"

    return {
        "available_count": len(available),
        "missing_count": len(missing),
        "available_indicators": available,
        "missing_indicators": missing,
        "source_count": source_count,
        "coverage_pct": coverage_pct,
        "coverage_label": coverage_label,
        "freshness_days": freshness_days,
        "freshness_label": freshness_label,
    }


def build_peer_snapshot(asset_id: str, latest_scores: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not latest_scores or asset_id not in latest_scores:
        return {
            "rank": None,
            "total": 0,
            "percentile": None,
            "gap_to_best": None,
            "median_risk": None,
        }

    rows = []
    for aid, row in latest_scores.items():
        current_risk = _safe_float((row or {}).get("current_risk"))
        coverage = _safe_float((row or {}).get("coverage"))
        if current_risk is None:
            continue
        rows.append({
            "asset_id": aid,
            "current_risk": current_risk,
            "coverage": 0.0 if coverage is None else coverage,
        })

    if not rows:
        return {
            "rank": None,
            "total": 0,
            "percentile": None,
            "gap_to_best": None,
            "median_risk": None,
        }

    df = pd.DataFrame(rows).sort_values(["current_risk", "coverage"], ascending=[True, False]).reset_index(drop=True)
    rank_series = df.index[df["asset_id"] == asset_id]
    if len(rank_series) == 0:
        return {
            "rank": None,
            "total": int(len(df)),
            "percentile": None,
            "gap_to_best": None,
            "median_risk": float(df["current_risk"].median()),
        }

    rank = int(rank_series[0]) + 1
    total = int(len(df))
    current_risk = float(df.loc[df["asset_id"] == asset_id, "current_risk"].iloc[0])
    best_risk = float(df["current_risk"].iloc[0])
    median_risk = float(df["current_risk"].median())
    percentile = 100.0 if total == 1 else (1.0 - ((rank - 1) / (total - 1))) * 100.0

    return {
        "rank": rank,
        "total": total,
        "percentile": percentile,
        "gap_to_best": current_risk - best_risk,
        "median_risk": median_risk,
    }
