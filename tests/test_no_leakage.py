"""Anti-data-leakage tests enforcing causal features, split embargoes, and SQL window guards."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import pandas as pd

from v1_public.src.calendar_align import align_daily_calendar
from v1_public.src.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    build_features,
    get_feature_target_frames,
)
from v1_public.src.splits import (
    FoldPreprocessor,
    iter_purged_walk_forward_folds,
    make_chronological_splits,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _build_synthetic_multi_mandi_clean_df(days: int = 240, start_date: str = "2025-06-01") -> pd.DataFrame:
    dates = pd.date_range(start_date, periods=days, freq="D")
    rows: list[dict] = []
    for dt in dates:
        if dt.day_of_week == 6:
            continue
        step = (dt - dates[0]).days
        for mandi, base_p in (("Sangli", 135.0), ("Vashi APMC", 150.0)):
            rows.append(
                {
                    "trade_date": dt,
                    "commodity_name": "Turmeric",
                    "mandi_name": mandi,
                    "min_price_kg": base_p + 0.1 * step - 5.0,
                    "modal_price_kg": base_p + 0.1 * step,
                    "max_price_kg": base_p + 0.1 * step + 5.0,
                    "arrival_tonnes": 80.0 + (step % 11) * 5.0,
                    "market_open_flag": 1,
                    "source_mode": "agmarknet_csv",
                }
            )
    return pd.DataFrame(rows)


class TestNoLeakage(unittest.TestCase):
    def test_feature_and_target_columns_are_disjoint(self) -> None:
        self.assertEqual(set(FEATURE_COLUMNS).intersection(TARGET_COLUMNS), set())
        self.assertLessEqual(len(FEATURE_COLUMNS), 30, "Parsimony ceiling exceeded (> 30 features)")

    def test_future_perturbation_cannot_alter_production_features(self) -> None:
        # 1,180 days (~3.2 years) ensures 2y/3y seasonal priors & arrival ratio are populated
        base_clean = _build_synthetic_multi_mandi_clean_df(days=1180, start_date="2023-01-01")
        cutoff = pd.Timestamp("2026-02-15")

        perturbed_clean = base_clean.copy()
        future_mask = perturbed_clean["trade_date"] >= cutoff
        for col in ("min_price_kg", "modal_price_kg", "max_price_kg", "arrival_tonnes"):
            perturbed_clean.loc[future_mask, col] *= 10.0

        feat_base = build_features(align_daily_calendar(base_clean), horizons=(7, 14))
        feat_pert = build_features(align_daily_calendar(perturbed_clean), horizons=(7, 14))

        # Verify seasonal priors are actually populated at cutoff in 3+ year history
        sangli_at_cutoff = feat_base[
            (feat_base["mandi_name"] == "Sangli") & (feat_base["trade_date"] == cutoff)
        ].iloc[0]
        for col in ("seasonal_prior_ret_2y", "seasonal_prior_ret_3y", "seasonal_arrival_ratio"):
            self.assertTrue(pd.notna(sangli_at_cutoff[col]), f"Expected finite {col} on 3.2y history")

        # At trade_date <= cutoff, NO feature (including Vashi spread & seasonal priors) may read >= cutoff
        cols = list(FEATURE_COLUMNS)
        past_base = feat_base.loc[feat_base["trade_date"] <= cutoff, cols].reset_index(drop=True)
        past_pert = feat_pert.loc[feat_pert["trade_date"] <= cutoff, cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(past_base, past_pert)

    def test_short_history_seasonal_features_fallback_to_nan_cleanly(self) -> None:
        short_clean = _build_synthetic_multi_mandi_clean_df(days=90, start_date="2026-01-01")
        feat_short = build_features(align_daily_calendar(short_clean), horizons=(7, 14))
        for col in ("seasonal_prior_ret_2y", "seasonal_prior_ret_3y", "seasonal_arrival_ratio"):
            self.assertTrue(feat_short[col].isna().all())

    def test_chronological_splits_and_horizon_embargo(self) -> None:
        featured = build_features(align_daily_calendar(_build_synthetic_multi_mandi_clean_df(days=240)), horizons=(7, 14))
        x_df, _, meta_df = get_feature_target_frames(featured, horizon_days=14)
        modeling_df = pd.concat([meta_df.reset_index(drop=True), x_df.reset_index(drop=True)], axis=1)

        val_start = pd.Timestamp("2025-11-01")
        test_start = pd.Timestamp("2025-12-20")
        splits = make_chronological_splits(
            modeling_df,
            val_start=val_start,
            test_start=test_start,
            horizon_days=14,
        )

        self.assertGreater(len(splits.train_df), 0)
        self.assertGreater(len(splits.val_df), 0)
        self.assertGreater(len(splits.test_df), 0)
        self.assertGreater(splits.purged_train_rows, 0)
        self.assertGreater(splits.purged_val_rows, 0)

        # Strict chronological & embargo assertions: zero target overlap across boundaries
        max_train_target = (splits.train_df["trade_date"] + pd.Timedelta(days=14)).max()
        max_val_target = (splits.val_df["trade_date"] + pd.Timedelta(days=14)).max()
        self.assertLess(max_train_target, val_start)
        self.assertGreaterEqual(splits.val_df["trade_date"].min(), val_start)
        self.assertLess(max_val_target, test_start)
        self.assertGreaterEqual(splits.test_df["trade_date"].min(), test_start)

        # Walk-forward CV inside Train also obeys horizon embargo
        folds = list(iter_purged_walk_forward_folds(splits.train_df, n_splits=3, horizon_days=14, min_train_days=40))
        self.assertEqual(len(folds), 3)
        for _, f_train, f_val in folds:
            fold_val_start = f_val["trade_date"].min()
            self.assertLess((f_train["trade_date"] + pd.Timedelta(days=14)).max(), fold_val_start)

        # Sliding-window train_start trims older training rows while keeping Validation & Test identical
        slid = make_chronological_splits(
            modeling_df,
            train_start="2025-08-01",
            val_start=val_start,
            test_start=test_start,
            horizon_days=14,
        )
        self.assertGreaterEqual(slid.train_df["trade_date"].min(), pd.Timestamp("2025-08-01"))
        self.assertLess(len(slid.train_df), len(splits.train_df))
        pd.testing.assert_frame_equal(slid.val_df, splits.val_df)
        pd.testing.assert_frame_equal(slid.test_df, splits.test_df)

        # Cross-mandi leave-one-out peer-hub anti-leakage check
    def test_cross_mandi_peer_hub_perturbation_cannot_leak_across_cutoff(self) -> None:
        dates = pd.date_range("2025-09-01", periods=160, freq="D")
        rows: list[dict] = []
        for dt in dates:
            if dt.day_of_week == 6:
                continue
            step = (dt - dates[0]).days
            hub_specs = (
                ("Turmeric", "Sangli", 135.0 + 0.15 * step, 85.0 + (step % 7) * 4.0),
                ("Turmeric", "Nizamabad", 128.0 + 0.25 * step, 110.0 + (step % 5) * 6.0),
                ("Turmeric", "Vashi APMC", 155.0 + 0.18 * step, 45.0 + (step % 6) * 2.0),
            )
            for commodity, mandi, modal, arrival in hub_specs:
                rows.append(
                    {
                        "trade_date": dt,
                        "commodity_name": commodity,
                        "mandi_name": mandi,
                        "min_price_kg": modal - 4.0,
                        "modal_price_kg": modal,
                        "max_price_kg": modal + 4.0,
                        "arrival_tonnes": arrival,
                        "market_open_flag": 1,
                        "source_mode": "ceda_api",
                    }
                )
        base_clean = pd.DataFrame(rows)
        cutoff = pd.Timestamp("2025-12-20")

        perturbed_clean = base_clean.copy()
        nizam_future = (perturbed_clean["mandi_name"] == "Nizamabad") & (
            perturbed_clean["trade_date"] >= cutoff
        )
        for col in ("min_price_kg", "modal_price_kg", "max_price_kg", "arrival_tonnes"):
            perturbed_clean.loc[nizam_future, col] *= 10.0

        feat_base = build_features(align_daily_calendar(base_clean), horizons=(7, 14))
        feat_pert = build_features(align_daily_calendar(perturbed_clean), horizons=(7, 14))

        peer_cols = (
            "peer_hub_ret_7d_lag_1d",
            "peer_hub_ret_14d_lag_1d",
            "peer_hub_arrival_surge_lag_1d",
            "spread_vs_peer_hubs_pct_lag_1d",
        )
        at_cut = feat_base[feat_base["trade_date"] == cutoff].set_index("mandi_name")
        for mandi in ("Sangli", "Vashi APMC"):
            for col in peer_cols:
                self.assertTrue(pd.notna(at_cut.loc[mandi, col]), f"Missing {col} for {mandi}")

        # Leave-one-out check: Sangli's peer ret_7d equals Nizamabad's own ret_7d (not diluted by Sangli)
        self.assertAlmostEqual(
            float(at_cut.loc["Sangli", "peer_hub_ret_7d_lag_1d"]),
            float(at_cut.loc["Nizamabad", "ret_7d"]),
            places=8,
        )
        # Vashi APMC (terminal_benchmark) averages both producing hubs Sangli & Nizamabad
        expected_vashi_peer_ret7 = 0.5 * (
            float(at_cut.loc["Sangli", "ret_7d"]) + float(at_cut.loc["Nizamabad", "ret_7d"])
        )
        self.assertAlmostEqual(
            float(at_cut.loc["Vashi APMC", "peer_hub_ret_7d_lag_1d"]),
            expected_vashi_peer_ret7,
            places=8,
        )

        # Future 10x perturbation on Nizamabad >= cutoff must leave Sangli & Vashi features <= cutoff identical
        cols = list(FEATURE_COLUMNS)
        mask_target = (feat_base["trade_date"] <= cutoff) & (
            feat_base["mandi_name"].isin(["Sangli", "Vashi APMC"])
        )
        pd.testing.assert_frame_equal(
            feat_base.loc[mask_target, cols].reset_index(drop=True),
            feat_pert.loc[mask_target, cols].reset_index(drop=True),
        )

    def test_fold_preprocessor_fits_only_on_train_fold(self) -> None:
        x_train = pd.DataFrame({"a": [1.0, 2.0, 3.0, None], "b": [10.0, 20.0, 30.0, 40.0]})
        x_val = pd.DataFrame({"a": [10000.0, None], "b": [50000.0, None]})

        prep = FoldPreprocessor(clip_quantiles=(0.0, 0.95)).fit(x_train)
        expected_medians = dict(prep.medians_)
        expected_bounds = dict(prep.clip_bounds_)

        transformed_val = prep.transform(x_val)
        self.assertEqual(prep.medians_, expected_medians)
        self.assertEqual(prep.clip_bounds_, expected_bounds)
        # Missing val cell filled with train median (2.0), NOT val's 10000.0
        self.assertAlmostEqual(float(transformed_val.loc[1, "a"]), expected_medians["a"])
        # Extreme val outlier clipped strictly to train upper bound
        self.assertLessEqual(float(transformed_val.loc[0, "a"]), expected_bounds["a"][1])

    def test_sql_window_views_never_include_current_row(self) -> None:
        sql_file = PROJECT_ROOT / "sql" / "03_public_window_features.sql"
        sql_text = sql_file.read_text(encoding="utf-8").upper()
        windows = re.findall(r"ROWS\s+BETWEEN\s+[^\n)]+", sql_text)
        self.assertGreater(len(windows), 0, "Expected ROWS BETWEEN clauses in SQL feature view")
        for clause in windows:
            self.assertIn("AND 1 PRECEDING", clause, f"Non-causal SQL window detected: {clause}")
            self.assertNotIn("CURRENT ROW", clause)
            self.assertNotIn("FOLLOWING", clause)


if __name__ == "__main__":
    unittest.main()
