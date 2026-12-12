"""Unit tests for continuous daily calendar alignment, closed-day handling, and feature targets."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from v1_public.src.calendar_align import align_daily_calendar
from v1_public.src.features import (
    FEATURE_COLUMNS,
    build_features,
    get_feature_target_frames,
    implied_price_from_delta,
    implied_price_from_log_return,
)


def _make_sample_clean_df() -> pd.DataFrame:
    """Create sample Turmeric series for Sangli & Vashi APMC with Sunday closures."""
    dates = pd.date_range("2026-01-01", periods=26, freq="D")
    rows: list[dict] = []
    for dt in dates:
        if dt.day_of_week == 6:
            # Closed on Sundays
            continue
        day_idx = (dt - dates[0]).days
        rows.append(
            {
                "trade_date": dt,
                "commodity_name": "Turmeric",
                "mandi_name": "Sangli",
                "min_price_kg": 130.0 + day_idx,
                "modal_price_kg": 140.0 + day_idx,
                "max_price_kg": 150.0 + day_idx,
                "arrival_tonnes": 100.0 + 2.0 * day_idx,
                "market_open_flag": 1,
                "source_mode": "agmarknet_csv",
            }
        )
        rows.append(
            {
                "trade_date": dt,
                "commodity_name": "Turmeric",
                "mandi_name": "Vashi APMC",
                "min_price_kg": 145.0 + day_idx,
                "modal_price_kg": 155.0 + day_idx,
                "max_price_kg": 165.0 + day_idx,
                "arrival_tonnes": 40.0 + day_idx,
                "market_open_flag": 1,
                "source_mode": "agmarknet_csv",
            }
        )
    return pd.DataFrame(rows)


class TestCalendarAndFeatures(unittest.TestCase):
    def test_closed_days_preserve_nan_prices_and_open_flag_zero(self) -> None:
        clean = _make_sample_clean_df()
        aligned = align_daily_calendar(clean)

        # 26 days x 2 mandis = 52 continuous rows
        self.assertEqual(len(aligned), 52)
        sundays = aligned[aligned["is_sunday"] == 1]
        self.assertTrue((sundays["market_open_flag"] == 0).all())
        self.assertTrue(sundays["modal_price_kg"].isna().all())
        self.assertTrue(sundays["arrival_tonnes"].isna().all())

        # Monday after closed Sunday must record 2 days since Saturday open
        sangli = aligned[aligned["mandi_name"] == "Sangli"].set_index("trade_date")
        monday = pd.Timestamp("2026-01-05")  # 2026-01-04 is Sunday
        self.assertEqual(int(sangli.loc[monday, "market_open_flag"]), 1)
        self.assertEqual(float(sangli.loc[monday, "days_since_last_open_lag_1d"]), 2.0)
        self.assertEqual(float(sangli.loc[monday, "closed_streak_before_t"]), 1.0)

    def test_monday_anchor_uses_saturday_price_and_closed_targets_stay_nan(self) -> None:
        clean = _make_sample_clean_df()
        aligned = align_daily_calendar(clean)
        featured = build_features(aligned, horizons=(7, 14))

        sangli = featured[featured["mandi_name"] == "Sangli"].set_index("trade_date")
        saturday = pd.Timestamp("2026-01-03")
        sunday = pd.Timestamp("2026-01-04")
        monday = pd.Timestamp("2026-01-05")

        sat_price = float(sangli.loc[saturday, "modal_price_kg"])
        # Monday's causal anchor must equal Saturday's settled price, NOT Monday's own price
        self.assertAlmostEqual(float(sangli.loc[monday, "anchor_modal_kg"]), sat_price)
        self.assertNotAlmostEqual(float(sangli.loc[monday, "modal_price_kg"]), sat_price)

        # Sunday + 7 days is next Sunday (closed) -> target must stay NaN
        self.assertTrue(pd.isna(sangli.loc[sunday, "target_modal_kg_7d"]))
        self.assertTrue(pd.isna(sangli.loc[sunday, "target_log_ret_7d"]))

        # Round-trip implied price helpers (log_return and delta_kg)
        x_df, y_series, meta_df = get_feature_target_frames(featured, horizon_days=7)
        self.assertEqual(list(x_df.columns), list(FEATURE_COLUMNS))
        reconstructed = implied_price_from_log_return(meta_df["anchor_modal_kg"], y_series)
        np.testing.assert_allclose(reconstructed.to_numpy(), meta_df["target_modal_kg_7d"].to_numpy())

        _, y_delta, meta_delta = get_feature_target_frames(
            featured, horizon_days=7, target_mode="delta_kg"
        )
        reconstructed_delta = implied_price_from_delta(meta_delta["anchor_modal_kg"], y_delta)
        np.testing.assert_allclose(
            reconstructed_delta.to_numpy(), meta_delta["target_modal_kg_7d"].to_numpy()
        )

    def test_seasonal_arrival_ratio_reflects_supply_surge_and_deficit(self) -> None:
        dates = pd.date_range("2024-01-01", periods=780, freq="D")
        rows: list[dict] = []
        for dt in dates:
            if dt.day_of_week == 6:
                continue
            arr = 100.0
            # Double arrivals in late Jan 2026 (surge), halve in mid Feb 2026 (deficit)
            if pd.Timestamp("2026-01-10") <= dt <= pd.Timestamp("2026-01-25"):
                arr = 200.0
            elif pd.Timestamp("2026-02-01") <= dt <= pd.Timestamp("2026-02-18"):
                arr = 50.0
            rows.append(
                {
                    "trade_date": dt,
                    "commodity_name": "Turmeric",
                    "mandi_name": "Sangli",
                    "min_price_kg": 135.0,
                    "modal_price_kg": 140.0,
                    "max_price_kg": 145.0,
                    "arrival_tonnes": arr,
                    "market_open_flag": 1,
                    "source_mode": "agmarknet_csv",
                }
            )
        feat = build_features(align_daily_calendar(pd.DataFrame(rows)), horizons=(7, 14)).set_index("trade_date")
        self.assertGreater(float(feat.loc[pd.Timestamp("2026-01-26"), "seasonal_arrival_ratio"]), 1.5)
        self.assertLess(float(feat.loc[pd.Timestamp("2026-02-18"), "seasonal_arrival_ratio"]), 0.7)


if __name__ == "__main__":
    unittest.main()
