import datetime as dt
import sys
import unittest
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.backtesting import run_event_replay_backtest
from src.diagnostics import build_quality_summary, build_robustness_summary
from src.forecasting import build_prediction_band, summarise_prediction_band
from src.scoring import compute_score


class TestScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "config.yaml", "r", encoding="utf-8") as file:
            cls.config = yaml.safe_load(file)

    def base_features(self):
        return {
            "supply": 1000,
            "minted_24h": 0,
            "burned_24h": 0,
            "tx_count_24h": 100,
            "tx_avg_30d": 100,
            "top10_holders_pct": 30,
            "contract_verified": True,
            "proxy_upgradeable": False,
            "audit_date": "2026-01-01",
            "custodian_tier": "A",
            "docs_completeness": 1.0,
            "underlying_price": 1.0,
            "token_price": 1.0,
            "redemption_clarity": 1.0,
        }

    def test_score_increases_when_documentation_is_weaker(self):
        base_features = self.base_features()
        weaker_docs = dict(base_features)
        weaker_docs["docs_completeness"] = 0.4

        strong = compute_score("test_asset", base_features, self.config, as_of=dt.datetime(2026, 3, 28))
        weak = compute_score("test_asset", weaker_docs, self.config, as_of=dt.datetime(2026, 3, 28))

        self.assertGreater(weak.total_risk_0_100, strong.total_risk_0_100)

    def test_missing_coverage_adds_adjustment(self):
        sparse_features = {
            "docs_completeness": 0.5,
            "redemption_clarity": 0.5,
        }
        result = compute_score("test_asset", sparse_features, self.config, as_of=dt.datetime(2026, 3, 28))
        self.assertGreater(result.missing_data_penalty, 0)
        self.assertLess(result.coverage, 0.85)
        self.assertGreater(len(result.missing_indicators), 0)

    def test_result_exposes_engineered_fields(self):
        result = compute_score("test_asset", self.base_features(), self.config, as_of=dt.datetime(2026, 3, 28))
        self.assertIn("docs_incompleteness", result.engineered_values)
        self.assertIn("docs_incompleteness", result.indicator_risk_0_1)
        self.assertAlmostEqual(result.trust_score_0_100, 100.0 - result.total_risk_0_100)
        self.assertEqual(len(result.available_indicators), 10)


class TestDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "config.yaml", "r", encoding="utf-8") as file:
            cls.config = yaml.safe_load(file)

    def test_quality_summary_counts_sources_and_missing_checks(self):
        score = compute_score(
            "test_asset",
            {"docs_completeness": 0.8, "redemption_clarity": 0.9},
            self.config,
            as_of=dt.datetime(2026, 3, 28),
        )
        evidence = {
            "sources": [{"title": "A"}, {"title": "B"}],
            "date_checked": "2026-03-20",
        }
        summary = build_quality_summary(score, evidence)
        self.assertEqual(summary["source_count"], 2)
        self.assertEqual(summary["available_count"], 2)
        self.assertEqual(summary["missing_count"], 8)
        self.assertEqual(summary["freshness_label"], "Recently checked")

    def test_robustness_summary_returns_expected_metrics(self):
        scenario_df = pd.DataFrame(
            [
                {"scenario": "Better week", "score_in_7_days": 30},
                {"scenario": "Most likely", "score_in_7_days": 40},
                {"scenario": "Worse week", "score_in_7_days": 50},
            ]
        )
        sensitivity_df = pd.DataFrame(
            [
                {"difference": -0.6},
                {"difference": 0.8},
                {"difference": 0.4},
            ]
        )
        ablation_df = pd.DataFrame(
            [
                {"model": "Combined view", "score": 40},
                {"model": "On-chain only", "score": 44},
                {"model": "Off-chain only", "score": 36},
            ]
        )
        summary = build_robustness_summary(40, scenario_df, sensitivity_df, ablation_df)
        self.assertAlmostEqual(summary["expected_7d_score"], 40.0)
        self.assertAlmostEqual(summary["scenario_spread"], 20.0)
        self.assertAlmostEqual(summary["max_abs_sensitivity"], 0.8)
        self.assertAlmostEqual(summary["ablation_range"], 8.0)
        self.assertIn(summary["stability_label"], {"Stable", "Moderately stable", "Sensitive"})


class TestBacktesting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "config.yaml", "r", encoding="utf-8") as file:
            cls.config = yaml.safe_load(file)

    def test_backtest_returns_summary_for_known_asset(self):
        features = {
            "supply": 1_000_000,
            "minted_24h": 3_000,
            "burned_24h": 1_000,
            "tx_count_24h": 140,
            "tx_avg_30d": 100,
            "top10_holders_pct": 35,
            "contract_verified": True,
            "proxy_upgradeable": False,
            "audit_date": "2026-01-01",
            "custodian_tier": "A",
            "docs_completeness": 0.9,
            "underlying_price": 1.0,
            "token_price": 1.0,
            "redemption_clarity": 0.9,
        }
        backtest_df, summary = run_event_replay_backtest("paxg", features, self.config)
        self.assertFalse(backtest_df.empty)
        self.assertEqual(summary["events"], 3)
        self.assertIn(summary["rating"], {"Strong", "Useful", "Early", "Not available"})

    def test_stress_windows_raise_score_more_than_routine_windows(self):
        features = {
            "supply": 1_000_000,
            "minted_24h": 3_000,
            "burned_24h": 1_000,
            "tx_count_24h": 140,
            "tx_avg_30d": 100,
            "top10_holders_pct": 35,
            "contract_verified": True,
            "proxy_upgradeable": False,
            "audit_date": "2026-01-01",
            "custodian_tier": "B",
            "docs_completeness": 0.85,
            "underlying_price": 1.0,
            "token_price": 1.0,
            "redemption_clarity": 0.85,
        }
        backtest_df, _ = run_event_replay_backtest("ousg", features, self.config)
        stress_mean = float(backtest_df[backtest_df["event_kind"] == "stress"]["event_move"].mean())
        routine_mean = float(backtest_df[backtest_df["event_kind"] == "control"]["event_move"].mean())
        self.assertGreater(stress_mean, routine_mean)


class TestForecasting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "config.yaml", "r", encoding="utf-8") as file:
            cls.config = yaml.safe_load(file)

    def base_features(self):
        return {
            "supply": 1_000_000,
            "minted_24h": 8_000,
            "burned_24h": 2_000,
            "tx_count_24h": 160,
            "tx_avg_30d": 100,
            "top10_holders_pct": 36,
            "contract_verified": True,
            "proxy_upgradeable": False,
            "audit_date": "2026-01-01",
            "custodian_tier": "A",
            "docs_completeness": 0.9,
            "underlying_price": 1.0,
            "token_price": 0.985,
            "redemption_clarity": 0.9,
        }

    def test_prediction_band_returns_ordered_range(self):
        band_df = build_prediction_band(
            "paxg",
            self.base_features(),
            self.config,
            as_of=dt.datetime(2026, 3, 28),
            horizon_days=7,
            draws_per_day=31,
        )
        self.assertEqual(int(band_df["day"].max()), 7)
        self.assertIn("expected_score", band_df.columns)
        self.assertTrue(((band_df["probable_low"] <= band_df["expected_score"]) & (band_df["expected_score"] <= band_df["probable_high"])).all())

    def test_forecast_summary_returns_probabilities_and_confidence(self):
        score = compute_score("paxg", self.base_features(), self.config, as_of=dt.datetime(2026, 3, 28))
        band_df = build_prediction_band(
            "paxg",
            self.base_features(),
            self.config,
            as_of=dt.datetime(2026, 3, 28),
            horizon_days=7,
            draws_per_day=31,
        )
        summary = summarise_prediction_band(score.total_risk_0_100, band_df, coverage=score.coverage, backtest_rating="Useful")
        total = float(summary["probability_higher"] + summary["probability_stable"] + summary["probability_lower"])
        self.assertGreaterEqual(total, 99.0)
        self.assertLessEqual(total, 101.0)
        self.assertIn(summary["forecast_confidence"], {"Higher", "Moderate", "Lower"})


if __name__ == "__main__":
    unittest.main()
