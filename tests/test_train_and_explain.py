"""Tests for causal naive baselines, purged LightGBM training, and SHAP explanations."""

from __future__ import annotations

import json
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from v1_public.src.baselines import (
    evaluate_forecast_metrics,
    predict_persistence,
    predict_seasonal_naive,
)
from v1_public.src.calendar_align import align_daily_calendar
from v1_public.src.explain import compute_global_shap, explain_forecast
from v1_public.src.features import (
    FEATURE_COLUMNS,
    build_features,
    get_feature_target_frames,
)
from v1_public.src.train import train_single_series


def _make_long_synthetic_clean_df(days: int = 480) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    rows: list[dict] = []
    for dt in dates:
        if dt.day_of_week == 6:
            continue
        step = (dt - dates[0]).days
        seasonal = 8.0 * np.sin(2.0 * np.pi * step / 365.25)
        noise = float(rng.normal(0.0, 0.8))
        sangli_p = 140.0 + seasonal + 0.02 * step + noise
        vashi_p = sangli_p + 15.0 + float(rng.normal(0.0, 0.4))
        for mandi, modal in (("Sangli", sangli_p), ("Vashi APMC", vashi_p)):
            rows.append(
                {
                    "trade_date": dt,
                    "commodity_name": "Turmeric",
                    "mandi_name": mandi,
                    "min_price_kg": round(modal - 4.0, 2),
                    "modal_price_kg": round(modal, 2),
                    "max_price_kg": round(modal + 4.0, 2),
                    "arrival_tonnes": round(90.0 + 15.0 * np.cos(2.0 * np.pi * step / 30.0), 2),
                    "market_open_flag": 1,
                    "source_mode": "agmarknet_csv",
                }
            )
    return pd.DataFrame(rows)


class TestTrainAndExplain(unittest.TestCase):
    def test_seasonal_naive_strict_le_dref_and_no_future_leakage(self) -> None:
        clean = _make_long_synthetic_clean_df(days=430)
        aligned = align_daily_calendar(clean)
        featured = build_features(aligned, horizons=(7, 14))

        sangli = featured[featured["mandi_name"] == "Sangli"].copy()
        # Pick an eval row whose d_ref = t + 7 - 364 falls on a closed Sunday
        # 2026-01-04 is Sunday => t = 2026-01-04 + 364 - 7 = 2025-12-27... wait:
        # Let's pick t where t + 7 - 364 == 2025-01-12 (Sunday):
        # t = 2025-01-12 + 357 days = 2026-01-04 (Sunday, closed) or 2025-01-19 (Sun) -> t = 2026-01-11 (Sun)
        # Better: check H=14 where t = 2026-01-05 (Mon, open): d_ref = 2026-01-05 + 14 - 364 = 2025-01-20 (Mon)
        # Check H=7 where t = 2026-01-05 (Mon, open): d_ref = 2026-01-05 + 7 - 364 = 2025-01-13 (Mon)
        # And for t = 2026-01-03 (Sat, open) with H=14 -> d_ref = 2026-01-03 + 14 - 364 = 2025-01-18 (Sat)
        # And for t = 2026-01-10 (Sat, open) with H=8? We use H=7:
        # t = 2026-01-05 (Mon) has H=7 -> d_ref = 2025-01-13 (Mon). If we pick H=7 on 2026-01-04 (Sun), d_ref = 2025-01-12 (Sun).
        # Let's test directly on an eval row where d_ref is Sunday: t = 2026-01-12 (Mon) -> H=7 => 2025-01-20 (Mon).
        #Wait: 2025-01-12 is Sunday; 2025-01-12 + 357 days = 2026-01-04 (Sunday). Let's test eval_row on 2026-01-04 and 2026-01-05!
        eval_rows = sangli[sangli["trade_date"].isin([pd.Timestamp("2026-01-04"), pd.Timestamp("2026-01-05")])].copy()
        preds_base = predict_seasonal_naive(eval_rows, sangli, horizon_days=7)

        # Sunday 2026-01-04 with H=7 has d_ref = 2025-01-12 (closed Sunday):
        # must return Saturday 2025-01-11 settled price, NOT Monday 2025-01-13!
        sat_2025 = float(sangli.loc[sangli["trade_date"] == pd.Timestamp("2025-01-11"), "modal_price_kg"].iloc[0])
        self.assertAlmostEqual(float(preds_base.iloc[0]), sat_2025)

        # Perturb every price strictly > 2025-01-13 by 10x: predictions for 2026-01-04 & 2026-01-05 must NOT change
        perturbed_history = sangli.copy()
        perturbed_history.loc[perturbed_history["trade_date"] > pd.Timestamp("2025-01-13"), "modal_price_kg"] *= 10.0
        preds_pert = predict_seasonal_naive(eval_rows, perturbed_history, horizon_days=7)
        pd.testing.assert_series_equal(preds_base, preds_pert)

        # Persistence equals anchor_modal_kg
        pers = predict_persistence(eval_rows)
        pd.testing.assert_series_equal(pers, eval_rows["anchor_modal_kg"].astype("float64"))

    def test_train_single_series_and_shap_explain(self) -> None:
        clean = _make_long_synthetic_clean_df(days=480)
        featured = build_features(align_daily_calendar(clean), horizons=(7, 14))

        with tempfile.TemporaryDirectory() as tmpdir:
            res = train_single_series(
                featured_df=featured,
                commodity_name="Turmeric",
                mandi_name="Sangli",
                horizon_days=7,
                val_start="2026-01-01",
                test_start="2026-03-01",
                refit_on_val_before_test=False,
                min_train_days=90,
                output_dir=tmpdir,
            )

            self.assertIsNotNone(res.model_path)
            self.assertIsNotNone(res.report_path)
            assert res.model_path is not None and res.report_path is not None
            self.assertTrue(res.model_path.exists())
            self.assertTrue(res.report_path.exists())

            report = json.loads(res.report_path.read_text(encoding="utf-8"))
            self.assertFalse(report["refit_on_val_before_test"])
            self.assertGreater(report["test_metrics"]["lightgbm"]["n_obs"], 10)
            self.assertGreater(report["test_metrics"]["persistence"]["mae_kg"], 0.0)
            self.assertGreater(report["test_metrics"]["seasonal_naive"]["mae_kg"], 0.0)

            bundle = joblib.load(res.model_path)
            self.assertEqual(tuple(bundle["feature_columns"]), FEATURE_COLUMNS)

            # Verify SHAP global + single forecast additivity & INR/Kg reconciliation
            sangli_df = featured[(featured["commodity_name"] == "Turmeric") & (featured["mandi_name"] == "Sangli")]
            x_all, _, meta_all = get_feature_target_frames(sangli_df, horizon_days=7)
            x_trans = res.preprocessor.transform(x_all.iloc[-10:])

            global_shap = compute_global_shap(res.model, x_trans)
            self.assertEqual(len(global_shap), len(FEATURE_COLUMNS))
            self.assertTrue((global_shap["mean_abs_shap"] >= 0.0).all())

            x_one = x_trans.iloc[[0]]
            anchor = float(meta_all.iloc[-10]["anchor_modal_kg"])
            explanation = explain_forecast(res.model, x_one, anchor_modal_kg=anchor, top_k=len(FEATURE_COLUMNS))

            # SHAP additivity in log-return space
            model_pred_log_ret = float(res.model.predict(x_one)[0])
            self.assertAlmostEqual(explanation.pred_log_ret, model_pred_log_ret, places=5)

            # INR/Kg impacts sum to exact pred_modal_kg - baseline_modal_kg
            sum_impact_kg = sum(d.impact_kg for d in explanation.drivers)
            self.assertAlmostEqual(
                sum_impact_kg,
                explanation.pred_modal_kg - explanation.baseline_modal_kg,
                places=4,
            )
            self.assertTrue(all("Rs " in d.summary_text for d in explanation.drivers))

    def test_test_split_never_affects_training_when_refit_false(self) -> None:
        clean_a = _make_long_synthetic_clean_df(days=460)
        clean_b = clean_a.copy()
        # Corrupt Test period prices dramatically (>= 2026-03-01)
        clean_b.loc[clean_b["trade_date"] >= pd.Timestamp("2026-03-01"), "modal_price_kg"] *= 5.0

        feat_a = build_features(align_daily_calendar(clean_a), horizons=(7, 14))
        feat_b = build_features(align_daily_calendar(clean_b), horizons=(7, 14))

        res_a = train_single_series(
            feat_a, "Turmeric", "Sangli", 7, "2026-01-01", "2026-03-01",
            refit_on_val_before_test=False, min_train_days=90, output_dir=None,
        )
        res_b = train_single_series(
            feat_b, "Turmeric", "Sangli", 7, "2026-01-01", "2026-03-01",
            refit_on_val_before_test=False, min_train_days=90, output_dir=None,
        )
        # Validation metrics and chosen hyperparameters must be bit-for-bit identical
        self.assertEqual(res_a.best_params, res_b.best_params)
        self.assertEqual(res_a.val_metrics, res_b.val_metrics)

    def test_evaluate_forecast_metrics_handles_empty(self) -> None:
        empty_m = evaluate_forecast_metrics(np.array([]), np.array([]), np.array([]))
        self.assertEqual(empty_m["n_obs"], 0)
        self.assertTrue(np.isnan(empty_m["mae_kg"]))

    def test_delta_kg_target_mode_and_shap_additivity(self) -> None:
        clean = _make_long_synthetic_clean_df(days=480)
        featured = build_features(align_daily_calendar(clean), horizons=(7, 14))
        res = train_single_series(
            featured_df=featured,
            commodity_name="Turmeric",
            mandi_name="Sangli",
            horizon_days=7,
            val_start="2026-01-01",
            test_start="2026-03-01",
            refit_on_val_before_test=False,
            min_train_days=90,
            output_dir=None,
            target_mode="delta_kg",
        )
        self.assertEqual(res.target_mode, "delta_kg")
        sangli_df = featured[(featured["commodity_name"] == "Turmeric") & (featured["mandi_name"] == "Sangli")]
        x_all, _, meta_all = get_feature_target_frames(sangli_df, horizon_days=7, target_mode="delta_kg")
        x_one = res.preprocessor.transform(x_all.iloc[[-10]])
        anchor = float(meta_all.iloc[-10]["anchor_modal_kg"])
        explanation = explain_forecast(
            res.model,
            x_one,
            anchor_modal_kg=anchor,
            top_k=len(FEATURE_COLUMNS),
            target_mode="delta_kg",
        )
        pred_delta = float(res.model.predict(x_one)[0])
        self.assertAlmostEqual(explanation.pred_modal_kg, anchor + pred_delta, places=4)
        self.assertAlmostEqual(
            sum(d.impact_kg for d in explanation.drivers),
            explanation.pred_modal_kg - explanation.baseline_modal_kg,
            places=4,
        )


if __name__ == "__main__":
    unittest.main()
