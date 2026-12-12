"""Tests for Colab checkpoint notebook structure and public Streamlit app."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from v1_public.app import (
    _build_price_and_forecast_figure,
    _find_actual_target_outcome,
    _select_best_model_route,
    append_live_forecast_log,
    build_feature_snapshot_table,
    clear_live_forecast_log,
    compute_target_date,
    delete_live_forecast_rows,
    resolve_origin_forecast_row,
    score_live_forecast_log,
)
from v1_public.src.explain import FEATURE_LABELS, get_high_low_note
from v1_public.src.features import FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "colab_train_checkpoint.ipynb"
APP_PATH = PROJECT_ROOT / "v1_public" / "app.py"


class TestAppAndNotebook(unittest.TestCase):
    def test_colab_notebook_structure_and_guardrails(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists(), "Expected colab_train_checkpoint.ipynb to exist")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)

        code_source = "\n".join(
            "".join(cell.get("source", []))
            for cell in nb.get("cells", [])
            if cell.get("cell_type") == "code"
        )
        self.assertIn("REFIT_ON_VAL_BEFORE_TEST = False", code_source)
        self.assertIn("checkpoint_state.json", code_source)
        self.assertIn("train_single_series", code_source)
        self.assertNotIn("private/", code_source)
        self.assertNotIn("private_signals", code_source)

    def test_streamlit_app_renders_cleanly_in_current_mode(self) -> None:
        self.assertTrue(APP_PATH.exists(), "Expected v1_public/app.py to exist")
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=30)
        self.assertFalse(at.exception, f"Streamlit app raised exception: {at.exception}")
        warnings_text = " ".join(w.value for w in at.warning)
        success_text = " ".join(s.value for s in at.success)
        self.assertTrue(
            "SYNTHETIC DEMO MODE" in warnings_text
            or "Loaded verified public Agmarknet artifact" in success_text
        )

    def test_streamlit_app_synthetic_demo_badge_when_artifacts_absent(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            empty_path = Path(empty_dir)
            with (
                patch("v1_public.config.PROCESSED_DATA_DIR", empty_path),
                patch("v1_public.config.ARTIFACTS_DIR", empty_path),
            ):
                import streamlit as st

                st.cache_data.clear()
                st.cache_resource.clear()
                at = AppTest.from_file(str(APP_PATH))
                at.run(timeout=30)
            self.assertFalse(at.exception, f"Streamlit demo fallback raised exception: {at.exception}")
            warnings_text = " ".join(w.value for w in at.warning)
            self.assertIn("SYNTHETIC DEMO MODE", warnings_text)

    def test_best_model_router_selects_champion_or_persistence(self) -> None:
        bench_df = pd.DataFrame(
            [
                {
                    "commodity": "Turmeric",
                    "mandi": "Sangli",
                    "horizon_days": 14,
                    "test_lgbm_mae_kg": 11.62,
                    "test_persistence_mae_kg": 15.66,
                },
                {
                    "commodity": "Tur Dal",
                    "mandi": "Latur",
                    "horizon_days": 7,
                    "test_lgbm_mae_kg": 2.07,
                    "test_persistence_mae_kg": 1.69,
                },
            ]
        )
        champ_route = _select_best_model_route(
            commodity="Turmeric",
            mandi="Sangli",
            horizon_days=14,
            benchmark_df=bench_df,
            report={"test_metrics": {"lightgbm": {"mae_kg": 99.0, "dir_acc": 0.8085}, "persistence": {"mae_kg": 50.0}}},
            lgbm_pred_kg=160.0,
            persistence_kg=150.0,
        )
        self.assertTrue(champ_route["is_champion"])
        self.assertEqual(champ_route["active_label"], "LightGBM Forecast")
        self.assertAlmostEqual(champ_route["primary_pred_kg"], 160.0)
        self.assertAlmostEqual(champ_route["dir_acc"], 0.8085)

        fallback_route = _select_best_model_route(
            commodity="Tur Dal",
            mandi="Latur",
            horizon_days=7,
            benchmark_df=bench_df,
            report={"test_metrics": {"lightgbm": {"mae_kg": 1.0, "dir_acc": 0.4828}, "persistence": {"mae_kg": 2.0}}},
            lgbm_pred_kg=80.0,
            persistence_kg=75.0,
        )
        self.assertFalse(fallback_route["is_champion"])
        self.assertEqual(fallback_route["active_label"], "Persistence (Steady Price)")
        self.assertAlmostEqual(fallback_route["primary_pred_kg"], 75.0)
        self.assertAlmostEqual(fallback_route["dir_acc"], 0.4828)

        empty_route = _select_best_model_route(
            commodity="Turmeric",
            mandi="Sangli",
            horizon_days=14,
            benchmark_df=pd.DataFrame(),
            report={"test_metrics": {"lightgbm": {"mae_kg": float("nan")}, "persistence": {"mae_kg": 10.0}}},
            lgbm_pred_kg=145.0,
            persistence_kg=140.0,
        )
        self.assertFalse(empty_route["is_champion"])
        self.assertFalse(empty_route["valid_metrics"])
        self.assertAlmostEqual(empty_route["primary_pred_kg"], 140.0)

        # Verify directional_acc column alias works cleanly without producing N/A
        alias_df = pd.DataFrame(
            [
                {
                    "commodity": "Tur Dal",
                    "mandi": "Kalaburagi",
                    "horizon_days": 7,
                    "test_lgbm_mae_kg": 2.96,
                    "test_persistence_mae_kg": 3.13,
                    "directional_acc": 0.614,
                }
            ]
        )
        alias_route = _select_best_model_route(
            commodity="Tur Dal",
            mandi="Kalaburagi",
            horizon_days=7,
            benchmark_df=alias_df,
            report={"test_metrics": {"lightgbm": {"mae_kg": 3.0}, "persistence": {"mae_kg": 3.1}}},
            lgbm_pred_kg=74.0,
            persistence_kg=75.0,
        )
        self.assertTrue(alias_route["is_champion"])
        self.assertAlmostEqual(alias_route["dir_acc"], 0.614)

    def test_app_has_zero_private_leaks_and_dual_feature_labels(self) -> None:
        app_text = APP_PATH.read_text(encoding="utf-8")
        self.assertNotIn("v2_private", app_text)
        self.assertNotIn("private/", app_text)
        self.assertIn("plotly.graph_objects", app_text)
        self.assertIn("Refresh Live Agmarknet Data", app_text)

        for required_ui_label in (
            "Starting Price",
            "Forecast Price",
            "Direction Accuracy",
            "Average Price Miss",
            "Price & Chart",
            "Why Price Moves",
            "Saved Predictions",
            "Advanced Model Details (Optional)",
            "Delete Selected",
            "Clear All Saved",
        ):
            self.assertIn(required_ui_label, app_text)

        guide_path = PROJECT_ROOT / "docs" / "TECHNICAL_AND_INTERVIEW_GUIDE.md"
        self.assertTrue(guide_path.exists(), "Expected docs/TECHNICAL_AND_INTERVIEW_GUIDE.md to exist")

        for col in FEATURE_COLUMNS:
            self.assertIn(col, FEATURE_LABELS)
            label = FEATURE_LABELS[col]
            self.assertIn("(", label, f"Expected dual plain+technical label for {col}: {label}")
            self.assertIn(")", label, f"Expected dual plain+technical label for {col}: {label}")
            self.assertGreater(len(get_high_low_note(col)), 15)

    def test_dynamic_target_date_and_feature_snapshot_formatting(self) -> None:
        self.assertEqual(
            compute_target_date(date(2026, 3, 10), 7),
            pd.Timestamp("2026-03-17"),
        )
        self.assertEqual(
            compute_target_date("2026-03-10", 14),
            pd.Timestamp("2026-03-24"),
        )

        row = pd.DataFrame(
            [
                {
                    "anchor_modal_kg": 152.5,
                    "arrival_lag_1d_settled": 84.2,
                    "arrival_surge_ratio": float("nan"),
                    "market_open_flag": 1,
                }
            ]
        )
        snap = build_feature_snapshot_table(
            row,
            [
                "anchor_modal_kg",
                "arrival_lag_1d_settled",
                "arrival_surge_ratio",
                "peer_hub_ret_7d_lag_1d",
                "market_open_flag",
            ],
        )
        self.assertEqual(list(snap.columns), ["Signal", "Value"])
        vals = snap["Value"].tolist()
        self.assertEqual(vals[0], "Rs 152.50/Kg")
        self.assertEqual(vals[1], "84.20 tonnes")
        self.assertEqual(vals[2], "Not recorded")
        self.assertEqual(vals[3], "Not recorded")
        self.assertEqual(vals[4], "1")

    def test_find_actual_target_outcome_handles_exact_closed_and_future(self) -> None:
        series_df = pd.DataFrame(
            [
                {"trade_date": pd.Timestamp("2026-03-14"), "market_open_flag": 1, "modal_price_kg": 150.0},
                {"trade_date": pd.Timestamp("2026-03-15"), "market_open_flag": 0, "modal_price_kg": float("nan")},
                {"trade_date": pd.Timestamp("2026-03-16"), "market_open_flag": 1, "modal_price_kg": 154.0},
            ]
        )
        exact = _find_actual_target_outcome(series_df, pd.Timestamp("2026-03-14"))
        self.assertIsNotNone(exact)
        assert exact is not None
        self.assertTrue(exact["is_exact_date"])
        self.assertAlmostEqual(exact["actual_modal_kg"], 150.0)

        rolled = _find_actual_target_outcome(series_df, pd.Timestamp("2026-03-15"))
        self.assertIsNotNone(rolled)
        assert rolled is not None
        self.assertFalse(rolled["is_exact_date"])
        self.assertEqual(rolled["settled_date"], pd.Timestamp("2026-03-16"))
        self.assertAlmostEqual(rolled["actual_modal_kg"], 154.0)

        future = _find_actual_target_outcome(series_df, pd.Timestamp("2026-03-20"))
        self.assertIsNone(future)

    def test_live_forecast_audit_log_append_dedup_and_auto_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "live_forecast_log.csv"

            verified_entry = {
                "logged_at_utc": "2026-03-01T10:00:00Z",
                "commodity": "Turmeric",
                "mandi": "Sangli",
                "horizon_days": 14,
                "origin_date": "2026-03-01",
                "target_date": "2026-03-15",
                "active_model": "AI Trend Model (LightGBM Champion)",
                "anchor_price_kg": 150.0,
                "predicted_price_kg": 160.0,
                "lgbm_pred_price_kg": 160.0,
                "lgbm_dir_acc": 0.8085,
            }
            df1, updated1 = append_live_forecast_log(verified_entry, log_path=log_path)
            self.assertFalse(updated1)
            self.assertEqual(len(df1), 1)

            # Re-logging the exact same (commodity, mandi, horizon, origin, target) updates rather than duplicating
            updated_entry = dict(verified_entry)
            updated_entry["logged_at_utc"] = "2026-03-01T11:00:00Z"
            updated_entry["predicted_price_kg"] = 162.0
            df2, updated2 = append_live_forecast_log(updated_entry, log_path=log_path)
            self.assertTrue(updated2)
            self.assertEqual(len(df2), 1)
            self.assertAlmostEqual(float(df2.iloc[0]["predicted_price_kg"]), 162.0)

            # Second entry whose target_date is ahead of settled data stays Pending Target Date
            pending_entry = {
                "logged_at_utc": "2026-03-16T09:00:00Z",
                "commodity": "Tur Dal",
                "mandi": "Kalaburagi",
                "horizon_days": 7,
                "origin_date": "2026-03-16",
                "target_date": "2026-03-23",
                "active_model": "AI Trend Model (LightGBM Champion)",
                "anchor_price_kg": 74.0,
                "predicted_price_kg": 76.5,
                "lgbm_pred_price_kg": 76.5,
                "lgbm_dir_acc": 0.614,
            }
            logged_df, updated3 = append_live_forecast_log(pending_entry, log_path=log_path)
            self.assertFalse(updated3)
            self.assertEqual(len(logged_df), 2)

            featured_df = pd.DataFrame(
                [
                    {
                        "commodity_name": "Turmeric",
                        "mandi_name": "Sangli",
                        "trade_date": pd.Timestamp("2026-03-15"),
                        "market_open_flag": 0,
                        "modal_price_kg": float("nan"),
                    },
                    {
                        "commodity_name": "Turmeric",
                        "mandi_name": "Sangli",
                        "trade_date": pd.Timestamp("2026-03-16"),
                        "market_open_flag": 1,
                        "modal_price_kg": 158.0,
                    },
                    {
                        "commodity_name": "Tur Dal",
                        "mandi_name": "Kalaburagi",
                        "trade_date": pd.Timestamp("2026-03-16"),
                        "market_open_flag": 1,
                        "modal_price_kg": 74.0,
                    },
                ]
            )
            scored = score_live_forecast_log(logged_df, featured_df)
            by_comm = scored.set_index("commodity")

            self.assertEqual(by_comm.loc["Turmeric", "status"], "Verified")
            self.assertEqual(by_comm.loc["Turmeric", "settled_target_date"], "2026-03-16")
            self.assertAlmostEqual(float(by_comm.loc["Turmeric", "actual_price_kg"]), 158.0)
            self.assertAlmostEqual(float(by_comm.loc["Turmeric", "abs_error_kg"]), 4.0)

            self.assertEqual(by_comm.loc["Tur Dal", "status"], "Pending Target Date")
            self.assertTrue(np.isnan(float(by_comm.loc["Tur Dal", "actual_price_kg"])))
            self.assertTrue(np.isnan(float(by_comm.loc["Tur Dal", "abs_error_kg"])))

            # Verify row deletion and clear-all controls on live_forecast_log.csv
            after_del = delete_live_forecast_rows(
                [("Turmeric", "Sangli", 14, "2026-03-01", "2026-03-15")],
                log_path=log_path,
            )
            self.assertEqual(len(after_del), 1)
            self.assertEqual(after_del.iloc[0]["commodity"], "Tur Dal")

            after_clear = clear_live_forecast_log(log_path=log_path)
            self.assertTrue(after_clear.empty)

    def test_price_chart_plots_continuous_actual_line_across_target_range(self) -> None:
        dates = pd.date_range("2026-03-01", periods=60, freq="D")
        series_df = pd.DataFrame(
            [
                {
                    "trade_date": dt,
                    "market_open_flag": 0 if dt.day_of_week == 6 else 1,
                    "modal_price_kg": float("nan") if dt.day_of_week == 6 else 140.0 + 0.5 * i,
                }
                for i, dt in enumerate(dates)
            ]
        )
        origin = pd.Timestamp("2026-04-01")
        target = pd.Timestamp("2026-04-15")
        outcome = _find_actual_target_outcome(series_df, target)
        self.assertIsNotNone(outcome)

        fig = _build_price_and_forecast_figure(
            series_df=series_df,
            origin_date=origin,
            target_date=target,
            horizon_days=14,
            anchor_kg=155.0,
            active_pred_kg=163.0,
            active_label="AI",
            lgbm_pred_kg=163.0,
            persistence_kg=155.0,
            seasonal_kg=148.0,
            actual_outcome=outcome,
        )
        actual_trace = next(t for t in fig.data if t.name == "Actual Market Price")
        max_plotted_date = pd.to_datetime(actual_trace.x).max()
        self.assertGreater(max_plotted_date, target)

    def test_future_start_dates_anchor_causally_and_preserve_target_date(self) -> None:
        dates = pd.date_range("2026-03-01", periods=40, freq="D")  # ends 2026-04-09
        series_df = pd.DataFrame(
            [
                {
                    "trade_date": dt,
                    "commodity_name": "Turmeric",
                    "mandi_name": "Sangli",
                    "market_open_flag": 0 if dt.day_of_week == 6 else 1,
                    "modal_price_kg": float("nan") if dt.day_of_week == 6 else 145.0 + 0.2 * i,
                    "anchor_modal_kg": 144.8 + 0.2 * i,
                }
                for i, dt in enumerate(dates)
            ]
        )
        open_origins = series_df[(series_df["market_open_flag"] == 1) & series_df["anchor_modal_kg"].notna()].copy()
        latest_open = pd.Timestamp(open_origins["trade_date"].max()).normalize()

        for future_str, horizon, expected_target_str in (
            ("2026-12-11", 14, "2026-12-25"),
            ("2026-12-20", 7, "2026-12-27"),
        ):
            resolved = resolve_origin_forecast_row(
                series_df=series_df,
                open_origins=open_origins,
                selected_start_date=future_str,
                horizon_days=horizon,
            )
            self.assertTrue(resolved["used_fallback_anchor"])
            self.assertEqual(resolved["selected_date"], pd.Timestamp(future_str))
            self.assertEqual(resolved["target_date"], pd.Timestamp(expected_target_str))
            self.assertEqual(resolved["settled_anchor_date"], latest_open)
            self.assertEqual(pd.Timestamp(resolved["origin_row"]["trade_date"].iloc[0]), pd.Timestamp(future_str))

            # Historical chart still shows pre-anchor actual prices AND future forecast trajectory
            fig = _build_price_and_forecast_figure(
                series_df=series_df,
                origin_date=resolved["selected_date"],
                target_date=resolved["target_date"],
                horizon_days=horizon,
                anchor_kg=float(resolved["origin_row"]["anchor_modal_kg"].iloc[0]),
                active_pred_kg=160.0,
                active_label="AI",
                lgbm_pred_kg=160.0,
                persistence_kg=float(resolved["origin_row"]["anchor_modal_kg"].iloc[0]),
                seasonal_kg=150.0,
                actual_outcome=None,
                anchor_source_date=resolved["settled_anchor_date"],
            )
            actual_trace = next(t for t in fig.data if t.name == "Actual Market Price")
            traj_trace = next(t for t in fig.data if t.name == "Forecast Trajectory")
            self.assertGreater(len(actual_trace.x), 20)
            self.assertEqual(pd.Timestamp(traj_trace.x[0]), pd.Timestamp(future_str))
            self.assertEqual(pd.Timestamp(traj_trace.x[-1]), pd.Timestamp(expected_target_str))

        # End-to-end AppTest check: setting Start Date to 2026-12-11 and 2026-12-20 must never snap back
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=30)
        at.date_input[0].set_value(date(2026, 12, 11)).run(timeout=30)
        self.assertFalse(at.exception, f"App raised exception on 2026-12-11: {at.exception}")
        self.assertEqual(at.date_input[0].value, date(2026, 12, 11))
        markdown_all = " ".join(m.value for m in at.markdown)
        self.assertIn("2026-12-11", markdown_all)
        self.assertIn("2026-12-18", markdown_all)

        at.date_input[0].set_value(date(2026, 12, 20)).run(timeout=30)
        self.assertFalse(at.exception, f"App raised exception on 2026-12-20: {at.exception}")
        self.assertEqual(at.date_input[0].value, date(2026, 12, 20))
        markdown_all_2 = " ".join(m.value for m in at.markdown)
        self.assertIn("2026-12-20", markdown_all_2)
        self.assertIn("2026-12-27", markdown_all_2)


if __name__ == "__main__":
    unittest.main()
