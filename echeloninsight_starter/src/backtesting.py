from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from .analysis_utils import forecast_risk_path
from .scoring import compute_score

BASE_DIR = Path(__file__).resolve().parents[1]
BACKTEST_PATH = BASE_DIR / "data" / "backtest_events.csv"

STRESS_MOVE_THRESHOLD = 5.0
CALM_MOVE_THRESHOLD = 4.0
FOLLOW_THROUGH_THRESHOLD = 3.0


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value in (None, "", "null"):
            return None
        return float(value)
    except Exception:
        return None


def _safe_bool(value: Any) -> Optional[bool]:
    if value in (None, "", "null"):
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "yes", "1"}:
        return True
    if text in {"false", "no", "0"}:
        return False
    return None


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def load_backtest_events() -> pd.DataFrame:
    if not BACKTEST_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(BACKTEST_PATH)
    if "event_date" in df.columns:
        df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")
    return df


def _settle_baseline(features: Dict[str, Any], event_kind: str) -> Dict[str, Any]:
    baseline = copy.deepcopy(features)

    tx24 = _safe_float(baseline.get("tx_count_24h"))
    txavg = _safe_float(baseline.get("tx_avg_30d"))
    if txavg not in (None, 0.0) and tx24 is not None:
        baseline["tx_count_24h"] = txavg + (tx24 - txavg) * (0.25 if event_kind == "stress" else 0.10)

    supply = _safe_float(baseline.get("supply"))
    minted = _safe_float(baseline.get("minted_24h")) or 0.0
    burned = _safe_float(baseline.get("burned_24h")) or 0.0
    if supply not in (None, 0.0):
        baseline["minted_24h"] = minted * (0.30 if event_kind == "stress" else 0.60)
        baseline["burned_24h"] = burned * (0.30 if event_kind == "stress" else 0.60)

    token_price = _safe_float(baseline.get("token_price"))
    underlying = _safe_float(baseline.get("underlying_price"))
    if token_price is not None:
        if underlying in (None, 0.0):
            underlying = token_price
            baseline["underlying_price"] = underlying
        deviation = token_price - underlying
        baseline["token_price"] = underlying + deviation * (0.30 if event_kind == "stress" else 0.60)

    docs = _safe_float(baseline.get("docs_completeness"))
    if docs is not None:
        baseline["docs_completeness"] = _clip(docs + (0.05 if event_kind == "stress" else 0.02), 0.0, 1.0)

    redemption = _safe_float(baseline.get("redemption_clarity"))
    if redemption is not None:
        baseline["redemption_clarity"] = _clip(redemption + (0.05 if event_kind == "stress" else 0.02), 0.0, 1.0)

    top10 = _safe_float(baseline.get("top10_holders_pct"))
    if top10 is not None and event_kind == "stress":
        baseline["top10_holders_pct"] = _clip(top10 - 3.0, 0.0, 100.0)

    return baseline


def _apply_event_profile(features: Dict[str, Any], event_row: Dict[str, Any]) -> Dict[str, Any]:
    shocked = copy.deepcopy(features)

    txavg = _safe_float(shocked.get("tx_avg_30d"))
    tx24 = _safe_float(shocked.get("tx_count_24h"))
    tx_mult = _safe_float(event_row.get("tx_deviation_mult"))
    if tx_mult is not None:
        if txavg not in (None, 0.0):
            if tx24 is None:
                shocked["tx_count_24h"] = txavg * tx_mult
            else:
                deviation = tx24 - txavg
                base_direction = 1.0 if deviation >= 0 else -1.0
                base_magnitude = abs(deviation)
                if base_magnitude < txavg * 0.15:
                    base_magnitude = txavg * 0.25
                shocked["tx_count_24h"] = max(0.0, txavg + (base_direction * base_magnitude * tx_mult))

    supply = _safe_float(shocked.get("supply"))
    supply_change_pct = _safe_float(event_row.get("supply_change_pct"))
    supply_direction = str(event_row.get("supply_direction") or "mint").strip().lower()
    if supply not in (None, 0.0) and supply_change_pct is not None:
        absolute_change = max(0.0, supply * (supply_change_pct / 100.0))
        if supply_direction == "burn":
            shocked["minted_24h"] = 0.0
            shocked["burned_24h"] = absolute_change
        else:
            shocked["minted_24h"] = absolute_change
            shocked["burned_24h"] = 0.0

    holder_shift = _safe_float(event_row.get("holder_shift_pct"))
    top10 = _safe_float(shocked.get("top10_holders_pct"))
    if holder_shift is not None:
        base_top10 = 45.0 if top10 is None else top10
        shocked["top10_holders_pct"] = _clip(base_top10 + holder_shift, 0.0, 100.0)

    price_deviation_pct = _safe_float(event_row.get("price_deviation_pct"))
    token_price = _safe_float(shocked.get("token_price"))
    underlying = _safe_float(shocked.get("underlying_price"))
    if price_deviation_pct is not None and token_price is not None:
        if underlying in (None, 0.0):
            underlying = token_price
            shocked["underlying_price"] = underlying
        price_direction = -1.0 if str(event_row.get("price_direction") or "down").strip().lower() == "down" else 1.0
        shocked["token_price"] = max(0.0001, underlying * (1.0 + price_direction * (price_deviation_pct / 100.0)))

    docs_shift = _safe_float(event_row.get("docs_shift"))
    docs = _safe_float(shocked.get("docs_completeness"))
    if docs_shift is not None:
        shocked["docs_completeness"] = _clip((0.80 if docs is None else docs) + docs_shift, 0.0, 1.0)

    redemption_shift = _safe_float(event_row.get("redemption_shift"))
    redemption = _safe_float(shocked.get("redemption_clarity"))
    if redemption_shift is not None:
        shocked["redemption_clarity"] = _clip((0.80 if redemption is None else redemption) + redemption_shift, 0.0, 1.0)

    custodian_override = str(event_row.get("custodian_tier_override") or "").strip().upper()
    if custodian_override:
        shocked["custodian_tier"] = custodian_override

    contract_verified = _safe_bool(event_row.get("contract_verified_override"))
    if contract_verified is not None:
        shocked["contract_verified"] = contract_verified

    proxy_upgradeable = _safe_bool(event_row.get("proxy_upgradeable_override"))
    if proxy_upgradeable is not None:
        shocked["proxy_upgradeable"] = proxy_upgradeable

    audit_age_add_days = _safe_float(event_row.get("audit_age_add_days"))
    audit_date = shocked.get("audit_date")
    if audit_age_add_days is not None and audit_date not in (None, "", "null"):
        try:
            audit_dt = pd.to_datetime(audit_date).date()
            shocked["audit_date"] = (audit_dt - dt.timedelta(days=int(audit_age_add_days))).isoformat()
        except Exception:
            pass

    return shocked


def summarise_backtest(backtest_df: pd.DataFrame) -> Dict[str, Any]:
    empty = {
        "events": 0,
        "stress_events": 0,
        "calm_events": 0,
        "capture_rate": None,
        "calm_accuracy": None,
        "average_event_move": None,
        "average_follow_through": None,
        "follow_through_rate": None,
        "rating": "Not available",
        "plain_english": "Backtest cases are not available for this asset yet.",
    }
    if backtest_df is None or backtest_df.empty:
        return empty

    stress_df = backtest_df[backtest_df["event_kind"] == "stress"].copy()
    calm_df = backtest_df[backtest_df["event_kind"] == "control"].copy()

    capture_rate = None if stress_df.empty else float(stress_df["pass"].mean() * 100.0)
    calm_accuracy = None if calm_df.empty else float(calm_df["pass"].mean() * 100.0)
    average_event_move = float(backtest_df["event_move"].mean()) if "event_move" in backtest_df else None
    average_follow_through = float(backtest_df["move_after_7d"].mean()) if "move_after_7d" in backtest_df else None
    follow_through_rate = None
    if not stress_df.empty:
        follow_through_rate = float((stress_df["move_after_7d"] >= FOLLOW_THROUGH_THRESHOLD).mean() * 100.0)

    score = 0.0
    components = 0
    for value, weight in [(capture_rate, 0.50), (calm_accuracy, 0.25), (follow_through_rate, 0.25)]:
        if value is not None:
            score += value * weight
            components += 1
    if components == 0:
        rating = "Not available"
        plain = "Backtest cases are not available for this asset yet."
    else:
        if score >= 80:
            rating = "Strong"
            plain = "The score generally rose in stressed windows and stayed calmer in routine windows."
        elif score >= 60:
            rating = "Useful"
            plain = "The score picked up several stressed windows, though not every move was equally clear."
        else:
            rating = "Early"
            plain = "The backtest gives some signal, but it still needs a broader historical sample."

    return {
        "events": int(len(backtest_df)),
        "stress_events": int(len(stress_df)),
        "calm_events": int(len(calm_df)),
        "capture_rate": capture_rate,
        "calm_accuracy": calm_accuracy,
        "average_event_move": average_event_move,
        "average_follow_through": average_follow_through,
        "follow_through_rate": follow_through_rate,
        "rating": rating,
        "plain_english": plain,
    }


def run_event_replay_backtest(
    asset_id: str,
    features: Dict[str, Any],
    config: Dict[str, Any],
    event_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    event_df = load_backtest_events() if event_df is None else event_df.copy()
    if event_df is None or event_df.empty:
        return pd.DataFrame(), summarise_backtest(pd.DataFrame())

    rows = []
    filtered = event_df[event_df["asset_id"] == asset_id].copy()
    if filtered.empty:
        return pd.DataFrame(), summarise_backtest(pd.DataFrame())

    for _, event in filtered.sort_values("event_date").iterrows():
        event_kind = str(event.get("event_kind") or "stress").strip().lower()
        event_date = pd.to_datetime(event.get("event_date"), errors="coerce")
        if pd.isna(event_date):
            continue

        baseline_features = _settle_baseline(features, event_kind)
        event_features = _apply_event_profile(baseline_features, event.to_dict())

        pre_as_of = (event_date - pd.Timedelta(days=7)).to_pydatetime().replace(tzinfo=None)
        event_as_of = event_date.to_pydatetime().replace(tzinfo=None)

        pre_score = compute_score(asset_id, baseline_features, config, as_of=pre_as_of)
        event_score = compute_score(asset_id, event_features, config, as_of=event_as_of)
        replay_path = forecast_risk_path(asset_id, event_features, config, as_of=event_as_of, horizons=[0, 7])
        score_7d = None
        if not replay_path.empty:
            row7 = replay_path[replay_path["day"] == 7]
            if not row7.empty:
                score_7d = float(row7.iloc[0]["projected_score"])

        event_move = float(event_score.total_risk_0_100 - pre_score.total_risk_0_100)
        move_after_7d = None if score_7d is None else float(score_7d - pre_score.total_risk_0_100)

        if event_kind == "stress":
            passed = event_move >= STRESS_MOVE_THRESHOLD
            verdict = "Captured" if passed else "Missed"
        else:
            passed = abs(event_move) <= CALM_MOVE_THRESHOLD
            verdict = "Stable" if passed else "False alarm"

        rows.append(
            {
                "event_date": event_date.date().isoformat(),
                "event_name": event.get("event_name"),
                "event_kind": event_kind,
                "before_event": float(pre_score.total_risk_0_100),
                "at_event": float(event_score.total_risk_0_100),
                "after_7_days": score_7d,
                "event_move": event_move,
                "move_after_7d": move_after_7d,
                "coverage_at_event": float(event_score.coverage) * 100.0,
                "verdict": verdict,
                "pass": bool(passed),
                "notes": event.get("notes") or "",
            }
        )

    backtest_df = pd.DataFrame(rows)
    summary = summarise_backtest(backtest_df)
    return backtest_df, summary
