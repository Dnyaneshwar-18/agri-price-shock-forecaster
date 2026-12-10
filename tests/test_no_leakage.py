"""Anti-data-leakage tests enforcing causal .shift(1) features and SQL window guards."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_causal_reference_features(df: pd.DataFrame) -> pd.DataFrame:
    """Reference causal lag & rolling transformation using strict .shift(1)."""
    out = df.sort_values(["commodity_name", "mandi_name", "trade_date"]).copy()
    grp = out.groupby(["commodity_name", "mandi_name"], sort=False)
    out["modal_lag_1d"] = grp["modal_price_kg"].shift(1)
    out["modal_roll_mean_7d"] = grp["modal_price_kg"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )
    return out


class TestNoLeakage(unittest.TestCase):
    def test_future_perturbation_cannot_alter_past_features(self) -> None:
        dates = pd.date_range("2026-01-01", periods=20, freq="D")
        base = pd.DataFrame(
            {
                "trade_date": dates,
                "commodity_name": "Turmeric",
                "mandi_name": "Sangli",
                "modal_price_kg": [140.0 + i * 0.5 for i in range(20)],
            }
        )
        cutoff = pd.Timestamp("2026-01-12")
        perturbed = base.copy()
        perturbed.loc[perturbed["trade_date"] >= cutoff, "modal_price_kg"] *= 10.0

        feat_base = build_causal_reference_features(base)
        feat_pert = build_causal_reference_features(perturbed)

        # Notice: at trade_date == cutoff, causal features ONLY look at < cutoff,
        # so rows <= cutoff must also be identical when prices >= cutoff change!
        check_cols = ["modal_lag_1d", "modal_roll_mean_7d"]
        past_base = feat_base.loc[feat_base["trade_date"] <= cutoff, check_cols].reset_index(drop=True)
        past_pert = feat_pert.loc[feat_pert["trade_date"] <= cutoff, check_cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(past_base, past_pert)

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

