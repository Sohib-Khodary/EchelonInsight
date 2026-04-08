import copy
import datetime as dt
import math
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from src.analysis_utils import ablation_test, forecast_risk_path, scenario_outlook, sensitivity_test
from src.backtesting import run_event_replay_backtest
from src.data_sources import load_assets, load_features
from src.diagnostics import build_peer_snapshot, build_quality_summary, build_robustness_summary
from src.forecasting import build_prediction_band, summarise_prediction_band
from src.preprocess import coerce_types
from src.scoring import compute_score

st.set_page_config(page_title="EchelonInsight", layout="wide")


@st.cache_data
def load_config():
    config_path = Path(__file__).resolve().parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@st.cache_data
def load_evidence(asset_id: str):
    ev_path = Path(__file__).resolve().parent / "data" / "evidence" / f"{asset_id}.yaml"
    if not ev_path.exists():
        return {}
    try:
        return yaml.safe_load(ev_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


@st.cache_data(ttl=600, show_spinner=False)
def get_live_features(asset_row: dict, cfg_runtime: dict):
    features_raw = load_features(asset_row, cfg_runtime)
    features = coerce_types(features_raw)
    return features_raw, features


@st.cache_data(ttl=600, show_spinner=False)
def get_score(asset_id: str, features: dict, cfg_runtime: dict, as_of_iso: str):
    return compute_score(asset_id=asset_id, features=features, config=cfg_runtime, as_of=dt.datetime.fromisoformat(as_of_iso))


@st.cache_data(ttl=600, show_spinner=False)
def get_forecast(asset_id: str, features: dict, cfg_runtime: dict, as_of_iso: str):
    return forecast_risk_path(asset_id, features, cfg_runtime, as_of=dt.datetime.fromisoformat(as_of_iso))


@st.cache_data(ttl=600, show_spinner=False)
def get_scenarios(asset_id: str, features: dict, cfg_runtime: dict, as_of_iso: str):
    return scenario_outlook(asset_id, features, cfg_runtime, as_of=dt.datetime.fromisoformat(as_of_iso))


@st.cache_data(ttl=600, show_spinner=False)
def get_ablation(asset_id: str, features: dict, cfg_runtime: dict, as_of_iso: str):
    return ablation_test(asset_id, features, cfg_runtime, as_of=dt.datetime.fromisoformat(as_of_iso))


@st.cache_data(ttl=600, show_spinner=False)
def get_sensitivity(asset_id: str, features: dict, cfg_runtime: dict, as_of_iso: str):
    return sensitivity_test(asset_id, features, cfg_runtime, delta=0.10, as_of=dt.datetime.fromisoformat(as_of_iso))


@st.cache_data(ttl=600, show_spinner=False)
def get_backtest(asset_id: str, features: dict, cfg_runtime: dict):
    return run_event_replay_backtest(asset_id, features, cfg_runtime)


@st.cache_data(ttl=600, show_spinner=False)
def get_prediction_band(asset_id: str, features: dict, cfg_runtime: dict, as_of_iso: str):
    return build_prediction_band(asset_id, features, cfg_runtime, as_of=dt.datetime.fromisoformat(as_of_iso))


def preload_case_studies(assets_df: pd.DataFrame, cfg_runtime: dict):
    snapshots = {}
    now_iso = dt.datetime.utcnow().replace(microsecond=0).isoformat()
    for _, row in assets_df.iterrows():
        asset_row = row.to_dict()
        try:
            _, features = get_live_features(asset_row, cfg_runtime)
            score = get_score(asset_row["asset_id"], features, cfg_runtime, now_iso)
            prediction_band_df = get_prediction_band(asset_row["asset_id"], features, cfg_runtime, now_iso)
            forecast_7d = None
            if not prediction_band_df.empty:
                row7 = prediction_band_df[prediction_band_df["day"] == 7]
                if not row7.empty:
                    forecast_7d = float(row7.iloc[0]["expected_score"])
            snapshots[asset_row["asset_id"]] = {
                "name": asset_row.get("name", asset_row["asset_id"]),
                "asset_type": asset_row.get("asset_type"),
                "trust": float(score.trust_score_0_100),
                "current_risk": float(score.total_risk_0_100),
                "next_week_risk": forecast_7d,
                "coverage": float(score.coverage) * 100.0,
            }
        except Exception:
            continue
    return snapshots


INDICATOR_LABELS = {
    "supply_change_24h_pct": "Supply change (24h, %)",
    "tx_anomaly_score": "Transaction anomaly",
    "holder_concentration_top10_pct": "Top-10 holder concentration (%)",
    "contract_verified": "Contract verified",
    "admin_privileges_risk": "Admin or upgrade risk",
    "audit_age_days": "Audit age (days)",
    "custodian_tier_risk": "Custodian quality",
    "docs_incompleteness": "Document gaps",
    "price_deviation_pct": "Price gap (%)",
    "redemption_unclear": "Redemption clarity gap",
}


def _safe_num(value):
    if value is None:
        return None
    try:
        value = float(value)
        if math.isnan(value):
            return None
        return value
    except Exception:
        return None


def _short_addr(addr: str, n=6):
    if not addr or not isinstance(addr, str):
        return "—"
    if len(addr) <= 2 * n + 2:
        return addr
    return addr[: 2 + n] + "…" + addr[-n:]


def _confidence_label(coverage: float):
    try:
        c = float(coverage)
    except Exception:
        return ("Unknown", "Coverage information is not available.")
    if c >= 0.80:
        return ("Strong", "Most checks were available at the latest refresh.")
    if c >= 0.50:
        return ("Moderate", "This result is based on a partial set of checks.")
    return ("Early view", "This result is based on a narrower evidence set, so it should be read as an early view.")



def _traffic_meta(score_value: float):
    if score_value >= 65:
        return {"emoji": "🔴", "label": "High risk", "colour": "#ef4444", "bg": "#fee2e2"}
    if score_value >= 35:
        return {"emoji": "🟠", "label": "Medium risk", "colour": "#f59e0b", "bg": "#fef3c7"}
    return {"emoji": "🟢", "label": "Low risk", "colour": "#10b981", "bg": "#d1fae5"}



def _traffic_box(title: str, score_value: float, subtitle: str = ""):
    meta = _traffic_meta(float(score_value))
    return f"""
    <div style='padding:16px 18px;border-radius:14px;background:{meta['bg']};border:1px solid {meta['colour']};'>
      <div style='font-size:13px;font-weight:600;color:#374151;margin-bottom:6px;'>{title}</div>
      <div style='font-size:24px;font-weight:700;color:{meta['colour']};'>{meta['emoji']} {meta['label']}</div>
      <div style='font-size:14px;color:#374151;'>Score: {float(score_value):.2f}</div>
      <div style='font-size:12px;color:#6b7280;margin-top:4px;'>{subtitle}</div>
    </div>
    """



def _display_df(df: pd.DataFrame, decimals: int = 2):
    show = df.copy()
    numeric_cols = show.select_dtypes(include=["number"]).columns
    if len(numeric_cols) > 0:
        show[numeric_cols] = show[numeric_cols].round(decimals)
    st.dataframe(show, use_container_width=True, hide_index=True)



def _fmt_delta(value):
    if value is None:
        return "—"
    return f"{float(value):+.2f}"



def _metric_text(value, suffix=""):
    if value is None:
        return "—"
    return f"{float(value):.2f}{suffix}"





def _group_base_points(score, cfg_runtime, keys):
    weights = (cfg_runtime or {}).get("weights", {}) or {}
    risks = getattr(score, "indicator_risk_0_1", None) or getattr(score, "indicator_risks", {})
    total_weight_used = 0.0
    for indicator, weight in weights.items():
        if risks.get(indicator) is not None:
            total_weight_used += float(weight)
    if total_weight_used <= 0:
        return 0.0

    weighted_sum = 0.0
    for indicator in keys:
        risk_value = risks.get(indicator)
        weight = float(weights.get(indicator, 0.0))
        if risk_value is None or weight == 0:
            continue
        weighted_sum += weight * float(risk_value)
    return (weighted_sum / total_weight_used) * 100.0

def _build_indicator_table(score, cfg_runtime):
    rows = []
    weights = (cfg_runtime or {}).get("weights", {})
    groups = (cfg_runtime or {}).get("indicator_groups", {})
    order = (groups.get("on_chain", []) or []) + (groups.get("off_chain", []) or [])
    if not order:
        order = list(weights.keys())

    risk_map = getattr(score, "indicator_risk_0_1", None) or getattr(score, "indicator_risks", {})
    contrib_map = getattr(score, "indicator_contributions_pts", None) or getattr(score, "contributions", {})
    raw_map = getattr(score, "engineered_values", {}) or {}
    on_chain_set = set((groups.get("on_chain", []) or []))

    for indicator in order:
        raw_value = raw_map.get(indicator)
        if isinstance(raw_value, bool):
            raw_display = "Yes" if raw_value else "No"
        elif raw_value is None:
            raw_display = "—"
        elif isinstance(raw_value, (int, float)):
            raw_display = round(float(raw_value), 2)
        else:
            raw_display = str(raw_value)
        rows.append(
            {
                "Group": "On-chain" if indicator in on_chain_set else "Off-chain",
                "Indicator": INDICATOR_LABELS.get(indicator, indicator),
                "Raw value": raw_display,
                "Risk (0-1)": _safe_num(risk_map.get(indicator)),
                "Impact (pts)": _safe_num(contrib_map.get(indicator)),
                "Weight": _safe_num(weights.get(indicator)),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty and "Impact (pts)" in df.columns:
        df = df.sort_values(by="Impact (pts)", ascending=False, na_position="last")
    return df


cfg = load_config() or {}
assets_all = load_assets()
cfg_runtime = cfg
assets = assets_all[assets_all["availability"] == "live"].copy()

if "preload_done" not in st.session_state:
    with st.spinner("Preparing the case studies..."):
        st.session_state["latest_scores"] = preload_case_studies(assets, cfg_runtime)
    st.session_state["preload_done"] = True

st.title("EchelonInsight")
st.caption("A live risk view of tokenised assets built from on-chain checks, documented evidence and a next-week forecast.")

with st.sidebar:
    st.header("Case study")
    asset_name = st.selectbox("Choose an asset", assets["name"].tolist())
    asset = assets[assets["name"] == asset_name].iloc[0].to_dict()
    refresh = st.button("Refresh data")
    with st.expander("Connection settings", expanded=False):
        rpc_urls = (cfg.get("live_data", {}) or {}).get("ethereum_rpc_urls", []) or []
        default_rpc = (cfg.get("live_data", {}) or {}).get("ethereum_rpc_url")
        if rpc_urls:
            chosen = st.session_state.get("rpc_url", default_rpc)
            idx = rpc_urls.index(chosen) if chosen in rpc_urls else 0
            rpc_choice = st.selectbox("Ethereum RPC", rpc_urls, index=idx)
            st.session_state["rpc_url"] = rpc_choice
            cfg_runtime = copy.deepcopy(cfg)
            cfg_runtime.setdefault("live_data", {})
            cfg_runtime["live_data"]["ethereum_rpc_url"] = rpc_choice

if refresh:
    st.cache_data.clear()
    st.session_state["preload_done"] = False
    st.rerun()

features_raw, features = get_live_features(asset, cfg_runtime)
ev = load_evidence(asset["asset_id"])
as_of = dt.datetime.utcnow().replace(microsecond=0)
as_of_iso = as_of.isoformat()
score = get_score(asset["asset_id"], features, cfg_runtime, as_of_iso)
forecast_df = get_forecast(asset["asset_id"], features, cfg_runtime, as_of_iso)
prediction_band_df = get_prediction_band(asset["asset_id"], features, cfg_runtime, as_of_iso)
scenario_df = get_scenarios(asset["asset_id"], features, cfg_runtime, as_of_iso)
ab_df = get_ablation(asset["asset_id"], features, cfg_runtime, as_of_iso)
sens_df = get_sensitivity(asset["asset_id"], features, cfg_runtime, as_of_iso)
backtest_df, backtest_summary = get_backtest(asset["asset_id"], features, cfg_runtime)

forecast_7d = None
if not prediction_band_df.empty:
    row7 = prediction_band_df[prediction_band_df["day"] == 7]
    if not row7.empty:
        forecast_7d = float(row7.iloc[0]["expected_score"])

latest_scores = st.session_state.get("latest_scores", {})
latest_scores[asset["asset_id"]] = {
    "name": asset["name"],
    "asset_type": asset.get("asset_type"),
    "trust": float(score.trust_score_0_100),
    "current_risk": float(score.total_risk_0_100),
    "next_week_risk": forecast_7d,
    "coverage": float(score.coverage) * 100.0,
}
st.session_state["latest_scores"] = latest_scores

quality_summary = build_quality_summary(score, ev)
robustness_summary = build_robustness_summary(score.total_risk_0_100, scenario_df, sens_df, ab_df)
predictive_summary = summarise_prediction_band(score.total_risk_0_100, prediction_band_df, coverage=score.coverage, backtest_rating=backtest_summary.get("rating"))
peer_snapshot = build_peer_snapshot(asset["asset_id"], st.session_state.get("latest_scores", {}))

onchain_err = isinstance(features_raw, dict) and features_raw.get("onchain_error")
price_err = isinstance(features_raw, dict) and features_raw.get("price_error")
if onchain_err or price_err:
    st.info("A live data source did not respond just now. The score has still been produced from the checks available at refresh time.")
    with st.expander("More detail"):
        if onchain_err:
            st.write(f"**On-chain:** {features_raw.get('onchain_error')}")
        if price_err:
            st.write(f"**Price:** {features_raw.get('price_error')}")


tab_dashboard, tab_compare, tab_forecast, tab_backtest, tab_evidence = st.tabs(["Dashboard", "Compare", "Forecast", "Backtest", "Evidence"])

with tab_dashboard:
    conf_label, conf_tip = _confidence_label(score.coverage)
    onv = _safe_num(score.subscores.get("on_chain_risk"))
    offv = _safe_num(score.subscores.get("off_chain_risk"))

    box1, box2 = st.columns(2)
    with box1:
        st.markdown(_traffic_box("Current risk", score.total_risk_0_100, "Based on the latest live data and saved evidence."), unsafe_allow_html=True)
    with box2:
        if predictive_summary.get("expected_score") is not None:
            low = predictive_summary.get("likely_low")
            high = predictive_summary.get("likely_high")
            conf = str(predictive_summary.get("forecast_confidence", "Moderate")).lower()
            subtitle = f"Likely range {low:.2f} to {high:.2f} • confidence {conf}."
            st.markdown(_traffic_box("Next-week forecast", predictive_summary.get("expected_score"), subtitle), unsafe_allow_html=True)
        else:
            st.markdown(_traffic_box("Next-week forecast", score.total_risk_0_100, "No forecast is available right now."), unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Risk score", f"{score.total_risk_0_100:.2f}")
    c2.metric("Trust score", f"{score.trust_score_0_100:.2f}")
    c3.metric("Coverage", f"{score.coverage * 100:.0f}%")
    c4.metric("Evidence strength", conf_label)
    if peer_snapshot.get("rank") is not None:
        c5.metric("Peer rank", f"{peer_snapshot['rank']} / {peer_snapshot['total']}")
    else:
        c5.metric("Peer rank", "—")

    st.progress(int(round(score.total_risk_0_100)))
    st.caption(
        f"Last updated: {score.as_of.isoformat(timespec='seconds')} UTC • Coverage adjustment: {score.missing_data_penalty:.2f} points • {conf_tip}"
    )

    st.subheader("Main drivers")
    if score.top_reasons:
        for reason in score.top_reasons[:5]:
            st.write(f"• {reason}")
    else:
        st.write("There is not enough evidence yet to list reliable score drivers.")

    st.subheader("Analytical checks")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Base score", f"{score.base_risk_0_100:.2f}")
    a2.metric("Forecast in 7 days", _metric_text(predictive_summary.get("expected_score")))
    low = predictive_summary.get("likely_low")
    high = predictive_summary.get("likely_high")
    likely_range_text = "—" if low is None else f"{low:.2f} to {high:.2f}"
    a3.metric("Likely range", likely_range_text)
    a4.metric("Forecast confidence", predictive_summary.get("forecast_confidence", "—"))
    st.caption(robustness_summary.get("plain_english", ""))

    st.subheader("Coverage and evidence")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Checks used", str(quality_summary.get("available_count", 0)))
    q2.metric("Checks missing", str(quality_summary.get("missing_count", 0)))
    q3.metric("Sources listed", str(quality_summary.get("source_count", 0)))
    q4.metric("Evidence status", quality_summary.get("freshness_label", "—"))

    if quality_summary.get("missing_indicators"):
        with st.expander("Checks not yet available", expanded=False):
            for item in quality_summary.get("missing_indicators", []):
                st.write(f"• {INDICATOR_LABELS.get(item, item)}")

    groups = (cfg_runtime or {}).get("indicator_groups", {}) or {}
    on_chain_points = _group_base_points(score, cfg_runtime, groups.get("on_chain", []) or [])
    off_chain_points = _group_base_points(score, cfg_runtime, groups.get("off_chain", []) or [])

    st.subheader("Score breakdown")
    bdf = pd.DataFrame(
        {
            "part": ["On-chain share", "Off-chain share", "Coverage adjustment"],
            "points": [
                float(on_chain_points),
                float(off_chain_points),
                float(score.missing_data_penalty),
            ],
        }
    ).set_index("part")
    st.bar_chart(bdf, height=240)

    st.subheader("Next-week forecast")
    if not prediction_band_df.empty:
        chart_df = prediction_band_df.set_index("date")[["likely_low", "expected_score", "likely_high"]]
        chart_df.columns = ["Likely low", "Expected", "Likely high"]
        st.line_chart(chart_df, height=240)
        st.caption(predictive_summary.get("plain_english", ""))

    with st.expander("Indicator table", expanded=False):
        ind_df = _build_indicator_table(score, cfg_runtime)
        _display_df(ind_df, decimals=2)

    st.subheader("Asset details")
    p1, p2, p3, p4 = st.columns(4)
    p1.write(f"**Type:** {asset.get('asset_type', '—')}")
    p2.write(f"**Chain:** {asset.get('chain', '—')}")
    p3.write(f"**Issuer:** {asset.get('issuer', '—')}")
    p4.write(f"**Contract:** `{_short_addr(asset.get('contract_address'))}`")

with tab_compare:
    st.subheader("Case-study comparison")
    latest = st.session_state.get("latest_scores", {})
    rows = []
    for asset_id, row in latest.items():
        row_copy = dict(row)
        row_copy["asset_id"] = asset_id
        rows.append(row_copy)

    if not rows:
        st.info("Case-study summaries will appear here after the first refresh.")
    else:
        df = pd.DataFrame(rows)
        df = df.sort_values(["current_risk", "coverage"], ascending=[True, False]).reset_index(drop=True)
        df.insert(0, "Rank", range(1, len(df) + 1))
        total_assets = max(1, len(df))
        df["Percentile"] = df["Rank"].map(lambda rank: 100.0 if total_assets == 1 else (1.0 - ((rank - 1) / (total_assets - 1))) * 100.0)
        df_show = df[["Rank", "name", "asset_type", "Percentile", "current_risk", "next_week_risk", "coverage"]].copy()
        df_show.columns = ["Rank", "Asset", "Type", "Position (%)", "Risk now", "Risk in 7 days", "Coverage (%)"]
        _display_df(df_show, decimals=2)
        chart_df = df.set_index("name")[["current_risk"]].rename(columns={"current_risk": "Risk score"})
        st.bar_chart(chart_df, height=260)

with tab_forecast:
    st.subheader("Forecast")
    st.write("This page gives a short forecast from live signals, score persistence and archived replay behaviour. It is probabilistic, so the exact outcome can differ.")

    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Expected score in 7 days", _metric_text(predictive_summary.get("expected_score")))
    o2.metric("Expected change", _fmt_delta(predictive_summary.get("expected_change")))
    prob_higher = predictive_summary.get("probability_higher")
    prob_lower = predictive_summary.get("probability_lower")
    prob_stable = predictive_summary.get("probability_stable")
    prob_high_band = predictive_summary.get("probability_high_risk")
    o3.metric("Chance risk rises", "—" if prob_higher is None else f"{prob_higher:.0f}%")
    o4.metric("Forecast confidence", predictive_summary.get("forecast_confidence", "—"))

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Chance of a steadier week", "—" if prob_lower is None else f"{prob_lower:.0f}%")
    p2.metric("Chance of a similar week", "—" if prob_stable is None else f"{prob_stable:.0f}%")
    p3.metric("Chance of high-risk band", "—" if prob_high_band is None else f"{prob_high_band:.0f}%")
    p4.metric("Forecast call", predictive_summary.get("direction_label", "—"))

    if not prediction_band_df.empty:
        st.subheader("Prediction band over 7 days")
        plot_df = prediction_band_df.set_index("date")[["likely_low", "expected_score", "likely_high"]]
        plot_df.columns = ["Likely low", "Expected", "Likely high"]
        st.line_chart(plot_df, height=250)
        st.caption(predictive_summary.get("plain_english", ""))

        band_show = prediction_band_df[["date", "expected_score", "likely_low", "likely_high"]].copy()
        band_show.columns = ["Date", "Expected score", "Predictive low", "Predictive high"]
        _display_df(band_show, decimals=2)

    st.subheader("Scenario view")
    scenario_show = scenario_df.copy()
    if not scenario_show.empty:
        scenario_show.columns = ["Scenario", "Risk in 7 days", "Risk band", "Simple summary"]
        _display_df(scenario_show, decimals=2)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Model checks")
        _display_df(ab_df, decimals=2)
        if not ab_df.empty:
            st.bar_chart(ab_df.set_index("model")[["score"]], height=220)
    with c2:
        st.subheader("Sensitivity check")
        st.write("This shows how much the score moves if one weight is nudged up or down by 10%.")
        sens_small = sens_df.copy()
        sens_small["indicator"] = sens_small["indicator"].map(lambda x: INDICATOR_LABELS.get(x, x))
        sens_small["abs_move"] = sens_small["difference"].abs()
        sens_small = sens_small[["indicator", "change", "new_score", "difference", "abs_move"]]
        sens_small.columns = ["Indicator", "Change", "New score", "Difference", "Absolute move"]
        sens_small = sens_small.sort_values(["Absolute move", "Indicator"], ascending=[False, True])
        _display_df(sens_small, decimals=2)

with tab_backtest:
    st.subheader("Backtest")
    st.write("This replay checks whether the score rises in archived stress windows and stays calmer in routine windows. It is kept local and lightweight, so the app still loads quickly.")

    b1, b2, b3, b4 = st.columns(4)
    capture_rate = backtest_summary.get("capture_rate")
    calm_accuracy = backtest_summary.get("calm_accuracy")
    avg_event_move = backtest_summary.get("average_event_move")
    avg_follow_through = backtest_summary.get("average_follow_through")
    b1.metric("Stress capture", "—" if capture_rate is None else f"{capture_rate:.0f}%")
    b2.metric("Calm-window accuracy", "—" if calm_accuracy is None else f"{calm_accuracy:.0f}%")
    b3.metric("Average event move", _metric_text(avg_event_move))
    b4.metric("Backtest rating", backtest_summary.get("rating", "—"))
    st.caption(backtest_summary.get("plain_english", ""))

    if backtest_df.empty:
        st.info("Backtest cases are not available for this asset yet.")
    else:
        stress_df = backtest_df[backtest_df["event_kind"] == "stress"].copy()
        stress_df["Event"] = stress_df["event_name"]
        stress_df["Risk move"] = stress_df["event_move"]

        if not stress_df.empty:
            st.subheader("Stress windows")
            st.bar_chart(stress_df.set_index("Event")[["Risk move"]], height=260)

        st.subheader("Replay table")
        table_df = backtest_df.copy()
        table_df["event_kind"] = table_df["event_kind"].map({"stress": "Stress", "control": "Routine"})
        table_df["pass"] = table_df["pass"].map(lambda x: "Yes" if x else "No")
        table_df = table_df[[
            "event_date",
            "event_name",
            "event_kind",
            "before_event",
            "at_event",
            "after_7_days",
            "event_move",
            "move_after_7d",
            "verdict",
            "pass",
            "notes",
        ]]
        table_df.columns = [
            "Date",
            "Window",
            "Type",
            "Score before",
            "Score at event",
            "Score after 7 days",
            "Move at event",
            "Move after 7 days",
            "Verdict",
            "Pass",
            "Summary",
        ]
        _display_df(table_df, decimals=2)

        with st.expander("How this backtest works", expanded=False):
            st.write("Each replay starts from a calmer version of the latest feature set, then applies an archived event template for that asset. The pass rule is simple: stress windows should lift the score by at least 5 points, while routine windows should stay within 4 points. This is a fast validation layer rather than a full tick-by-tick historical rebuild.")

with tab_evidence:
    st.subheader("Off-chain evidence")
    date_checked = ev.get("date_checked")
    audit_date = ev.get("audit_date")
    custodian_tier = ev.get("custodian_tier")
    docs_comp = ev.get("docs_completeness")
    red_clarity = ev.get("redemption_clarity")
    source_count = len(ev.get("sources", []) or [])

    a1, a2, a3, a4, a5, a6 = st.columns(6)
    a1.metric("Date checked", "—" if not date_checked else str(date_checked))
    a2.metric("Audit date", "—" if not audit_date else str(audit_date))
    a3.metric("Custodian tier", "—" if not custodian_tier else str(custodian_tier))
    a4.metric("Documents reviewed", "—" if docs_comp is None else f"{float(docs_comp) * 100:.0f}%")
    a5.metric("Redemption clarity", "—" if red_clarity is None else f"{float(red_clarity) * 100:.0f}%")
    a6.metric("Sources", str(source_count))

    if docs_comp is not None:
        st.write("Document coverage")
        st.progress(int(round(float(docs_comp) * 100)))
    if red_clarity is not None:
        st.write("Redemption clarity")
        st.progress(int(round(float(red_clarity) * 100)))

    st.subheader("Sources")
    sources = ev.get("sources", []) or []
    if sources:
        for source in sources:
            title = source.get("title", "Source")
            url = source.get("url", "")
            if url:
                st.markdown(f"- [{title}]({url})")
            else:
                st.write(f"- {title}")
    else:
        st.info("No sources are listed yet for this asset.")
