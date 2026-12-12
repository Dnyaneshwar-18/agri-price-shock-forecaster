"""SHAP TreeExplainer utilities turning log-return attributions into INR/Kg drivers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor

from v1_public.src.features import FEATURE_COLUMNS, implied_price_from_target

FEATURE_LABELS: dict[str, str] = {
    "anchor_modal_kg": "Latest settled mandi price (Causal Anchor <= t-1)",
    "ret_1d": "1-day price change rate (1d log return)",
    "ret_7d": "1-week price trend momentum (7d log return)",
    "ret_14d": "2-week price trend momentum (14d log return)",
    "ret_30d": "1-month price trend momentum (30d log return)",
    "roll_mean_7d": "1-week average open-market price (7d rolling mean)",
    "roll_mean_30d": "1-month average open-market price (30d rolling mean)",
    "roll_std_7d": "1-week price swing volatility (7d rolling std dev)",
    "roll_std_14d": "2-week price swing volatility (14d rolling std dev)",
    "price_zscore_30d": "Recent price jump vs 30-day average (30d price z-score)",
    "intraday_range_pct_lag_1d": "Previous day auction high-low gap (Lagged intraday range %)",
    "arrival_lag_1d_settled": "Latest daily mandi supply volume (Lagged arrivals in tonnes)",
    "arrival_roll_mean_7d": "1-week average daily supply (7d rolling arrival mean)",
    "arrival_roll_mean_30d": "1-month average daily supply (30d rolling arrival mean)",
    "arrival_surge_ratio": "Short-term supply spike vs monthly norm (7d/30d arrival surge ratio)",
    "vashi_anchor_lag_1d": "Mumbai terminal benchmark price (Lagged Vashi APMC anchor)",
    "vashi_spread_kg": "Price gap vs Mumbai terminal market (Vashi APMC spread INR/Kg)",
    "vashi_spread_pct": "Relative markup vs Mumbai terminal market (Vashi APMC spread %)",
    "peer_hub_ret_7d_lag_1d": "Nearby producing hubs' 1-week trend (Lagged peer-hub 7d log return)",
    "peer_hub_ret_14d_lag_1d": "Nearby producing hubs' 2-week trend (Lagged peer-hub 14d log return)",
    "peer_hub_arrival_surge_lag_1d": "Nearby producing hubs' supply spike (Lagged peer-hub arrival surge ratio)",
    "spread_vs_peer_hubs_pct_lag_1d": "Local price premium vs peer hubs (Lagged peer-hub spread %)",
    "market_open_flag": "Mandi auction open status (Binary market_open_flag)",
    "days_since_last_open_lag_1d": "Gap days since last mandi auction (Lagged closed-day gap)",
    "day_of_week": "Trading day of the week (Calendar day_of_week)",
    "doy_sin": "Seasonal harvest/lean cycle phase A (Fourier seasonality sin)",
    "doy_cos": "Seasonal harvest/lean cycle phase B (Fourier seasonality cos)",
    "seasonal_prior_ret_2y": "Past 2-year same-season price move (Causal 2y seasonal log-return prior)",
    "seasonal_prior_ret_3y": "Past 3-year same-season price move (Causal 3y seasonal log-return prior)",
    "seasonal_arrival_ratio": "Current 2-week arrivals vs seasonal norm (Causal seasonal arrival ratio)",
}

FACTOR_HIGH_LOW_NOTES: dict[str, str] = {
    "anchor_modal_kg": "High = stronger recent closing price base; Low = softer recent price base.",
    "ret_1d": "High = yesterday jumped up sharply; Low = yesterday dropped sharply.",
    "ret_7d": "High = steady 1-week rally momentum; Low = 1-week downward price slide.",
    "ret_14d": "High = strong 2-week upward trend; Low = 2-week softening trend.",
    "ret_30d": "High = broad 1-month uptrend; Low = 1-month downtrend.",
    "roll_mean_7d": "High = past week traded at higher levels; Low = past week traded cheaper.",
    "roll_mean_30d": "High = past month averaged elevated prices; Low = past month averaged softer prices.",
    "roll_std_7d": "High = bumpy daily price swings (higher volatility); Low = steady, calm auctions.",
    "roll_std_14d": "High = unsettled 2-week price swings; Low = stable buyer-seller pricing.",
    "price_zscore_30d": "High = price jumped well above its 30-day average; Low = price dipped well below average.",
    "intraday_range_pct_lag_1d": "High = wide gap between low and high bids; Low = tight uniform pricing.",
    "arrival_lag_1d_settled": "High = heavy crop volume arrived (can cool rallies); Low = tight daily supply (supports prices).",
    "arrival_roll_mean_7d": "High = heavy 1-week arrivals weighing on buyers; Low = thin 1-week market supply.",
    "arrival_roll_mean_30d": "High = heavy seasonal arrivals over the month; Low = lean monthly supply.",
    "arrival_surge_ratio": "High (>1.0) = sudden supply glut vs monthly norm (bearish risk); Low (<1.0) = supply slowdown (firm support).",
    "vashi_anchor_lag_1d": "High = Mumbai destination market paying strong rates; Low = softer Mumbai buyer demand.",
    "vashi_spread_kg": "High = local market is much cheaper than Mumbai; Low = local market is near or above Mumbai.",
    "vashi_spread_pct": "High = large % discount to Mumbai (room to catch up); Low = tight spread vs Mumbai.",
    "peer_hub_ret_7d_lag_1d": "High = nearby producing mandis rallied this week; Low = nearby mandis weakened this week.",
    "peer_hub_ret_14d_lag_1d": "High = regional producing hubs rose over 2 weeks; Low = regional producing hubs fell.",
    "peer_hub_arrival_surge_lag_1d": "High (>1.0) = heavy supply surge across nearby hubs; Low (<1.0) = tight supply in peer hubs.",
    "spread_vs_peer_hubs_pct_lag_1d": "High = local price trades richer than peer hubs; Low = local price trades at a discount to peers.",
    "market_open_flag": "High (1) = normal open auction day; Low (0) = closed market or holiday.",
    "days_since_last_open_lag_1d": "High = multi-day holiday gap built up backlog; Low (1) = regular back-to-back auction days.",
    "day_of_week": "Tracks weekly buyer settlement and arrival cycles from Monday through Saturday.",
    "doy_sin": "Tracks seasonal harvest-peak vs lean-season calendar timing.",
    "doy_cos": "Tracks seasonal harvest-peak vs lean-season calendar timing.",
    "seasonal_prior_ret_2y": "High = this same week rallied over the past 2 years; Low = this week softened historically.",
    "seasonal_prior_ret_3y": "High = this same week rallied over the past 3 years; Low = this week softened historically.",
    "seasonal_arrival_ratio": "High (>1.0) = arrivals are heavier than past years' norm; Low (<1.0) = arrivals are tighter than norm.",
}


def get_high_low_note(feature_name: str) -> str:
    """Return a concise plain-English explanation of what high vs. low means for supply & price."""
    return FACTOR_HIGH_LOW_NOTES.get(
        feature_name,
        "High vs. low values reflect stronger or weaker recent price or supply pressure.",
    )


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
    target_mode: str = "log_return",
) -> ForecastExplanation:
    """Explain a single forecast row with proportional INR/Kg driver impacts."""
    if len(x_row_transformed) != 1:
        raise ValueError("x_row_transformed must contain exactly 1 row.")

    cols = list(x_row_transformed.columns)
    explainer = shap.TreeExplainer(model)
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    shap_vec = np.asarray(explainer.shap_values(x_row_transformed), dtype="float64").reshape(-1)

    shap_sum = float(np.sum(shap_vec))
    pred_target = base_val + shap_sum
    baseline_kg = float(implied_price_from_target(anchor_modal_kg, base_val, target_mode=target_mode))
    pred_kg = float(implied_price_from_target(anchor_modal_kg, pred_target, target_mode=target_mode))
    total_delta_kg = pred_kg - baseline_kg

    # Allocate exact INR/Kg price shift proportionally (or directly in delta_kg mode)
    if target_mode == "delta_kg":
        impacts_kg = shap_vec
    elif abs(shap_sum) > 1e-12:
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
        pred_log_ret=pred_target,
        drivers=top_drivers,
    )

