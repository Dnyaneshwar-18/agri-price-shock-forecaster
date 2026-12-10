"""SHAP TreeExplainer utilities turning log-return attributions into INR/Kg drivers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor

from v1_public.src.features import FEATURE_COLUMNS, implied_price_from_log_return

FEATURE_LABELS: dict[str, str] = {
    "anchor_modal_kg": "Latest settled modal price (<= t-1)",
    "modal_lag_7d_settled": "Settled price 7 days ago",
    "modal_lag_14d_settled": "Settled price 14 days ago",
    "modal_lag_30d_settled": "Settled price 30 days ago",
    "ret_1d": "1-day price momentum",
    "ret_7d": "7-day price momentum",
    "ret_14d": "14-day price momentum",
    "ret_30d": "30-day price momentum",
    "roll_mean_7d": "7-day open-market price average",
    "roll_mean_30d": "30-day open-market price average",
    "roll_std_7d": "7-day price volatility",
    "roll_std_14d": "14-day price volatility",
    "price_zscore_30d": "Price deviation vs 30-day average (z-score)",
    "intraday_range_pct_lag_1d": "Prior intraday high-low price spread",
    "arrival_lag_1d_settled": "Latest daily mandi arrivals (tonnes)",
    "arrival_roll_mean_7d": "7-day average daily arrivals",
    "arrival_roll_mean_30d": "30-day average daily arrivals",
    "arrival_surge_ratio": "7-day vs 30-day mandi arrival surge ratio",
    "vashi_anchor_lag_1d": "Vashi APMC terminal modal price (lagged)",
    "vashi_spread_kg": "Price spread vs Vashi APMC (INR/Kg)",
    "vashi_spread_pct": "Relative price spread vs Vashi APMC (%)",
    "market_open_flag": "Mandi trading status flag",
    "days_since_last_open_lag_1d": "Days elapsed since previous open market",
    "day_of_week": "Day of week",
    "doy_sin": "Annual harvest/lean seasonality (sin)",
    "doy_cos": "Annual harvest/lean seasonality (cos)",
    "seasonal_prior_ret_2y": "Historical 2-year seasonal price trend (same calendar window)",
    "seasonal_prior_ret_3y": "Historical 3-year seasonal price trend (same calendar window)",
    "seasonal_arrival_ratio": "Current 14d mandi arrivals vs multi-year seasonal norm",
}


@dataclass(frozen=True)
class DriverContribution:
    feature: str
    label: str
    feature_value: float
    shap_log_ret: float
    impact_kg: float
    summary_text: str


@dataclass(frozen=True)
class ForecastExplanation:
    anchor_modal_kg: float
    baseline_modal_kg: float
    pred_modal_kg: float
    base_log_ret: float
    pred_log_ret: float
    drivers: tuple[DriverContribution, ...]


def compute_global_shap(
    model: LGBMRegressor,
    x_transformed: pd.DataFrame,
) -> pd.DataFrame:
    """Compute global mean |SHAP| and signed SHAP importance across transformed rows."""
    cols = list(x_transformed.columns)
    explainer = shap.TreeExplainer(model)
    shap_vals = np.asarray(explainer.shap_values(x_transformed), dtype="float64")
    if shap_vals.ndim == 1:
        shap_vals = shap_vals.reshape(1, -1)

    rows = [
        {
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "mean_abs_shap": float(np.mean(np.abs(shap_vals[:, idx]))),
            "mean_signed_shap": float(np.mean(shap_vals[:, idx])),
        }
        for idx, col in enumerate(cols)
    ]
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def explain_forecast(
    model: LGBMRegressor,
    x_row_transformed: pd.DataFrame,
    anchor_modal_kg: float,
    top_k: int = 5,
) -> ForecastExplanation:
    """Explain a single forecast row with proportional INR/Kg driver impacts."""
    if len(x_row_transformed) != 1:
        raise ValueError("x_row_transformed must contain exactly 1 row.")

    cols = list(x_row_transformed.columns)
    explainer = shap.TreeExplainer(model)
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    shap_vec = np.asarray(explainer.shap_values(x_row_transformed), dtype="float64").reshape(-1)

    shap_sum = float(np.sum(shap_vec))
    pred_log_ret = base_val + shap_sum
    baseline_kg = float(implied_price_from_log_return(anchor_modal_kg, base_val))
    pred_kg = float(implied_price_from_log_return(anchor_modal_kg, pred_log_ret))
    total_delta_kg = pred_kg - baseline_kg

    # Allocate exact INR/Kg price shift proportionally to SHAP log-return contributions
    if abs(shap_sum) > 1e-12:
        impacts_kg = total_delta_kg * (shap_vec / shap_sum)
    else:
        impacts_kg = anchor_modal_kg * shap_vec

    row_values = x_row_transformed.iloc[0].to_dict()
    all_drivers: list[DriverContribution] = []
    for idx, col in enumerate(cols):
        label = FEATURE_LABELS.get(col, col)
        impact = float(impacts_kg[idx])
        sign = "+" if impact >= 0 else "-"
        all_drivers.append(
            DriverContribution(
                feature=col,
                label=label,
                feature_value=float(row_values[col]),
                shap_log_ret=float(shap_vec[idx]),
                impact_kg=impact,
                summary_text=f"{sign}Rs {abs(impact):.2f}/Kg — {label}",
            )
        )

    ranked = sorted(all_drivers, key=lambda d: abs(d.impact_kg), reverse=True)
    top_drivers = tuple(ranked[:top_k]) if top_k > 0 else tuple(ranked)

    assert set(cols).issubset(FEATURE_COLUMNS) or len(cols) > 0
    return ForecastExplanation(
        anchor_modal_kg=float(anchor_modal_kg),
        baseline_modal_kg=baseline_kg,
        pred_modal_kg=pred_kg,
        base_log_ret=base_val,
        pred_log_ret=pred_log_ret,
        drivers=top_drivers,
    )

