"""Strictly causal feature engineering and forward log-return targets for v1_public.

Every predictive feature at forecast date t uses ONLY information realized strictly
prior to t (<= t - 1) via .shift(1) or .shift(k) with k >= 1. Closed-day prices remain
un-imputed in targets so accuracy is evaluated strictly on real trading days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from v1_public.config import CANONICAL_MANDIS, FORECAST_HORIZONS_DAYS

TARGET_MODES: tuple[str, ...] = ("log_return", "delta_kg")

FEATURE_COLUMNS: tuple[str, ...] = (
    "anchor_modal_kg",
    "ret_1d",
    "ret_7d",
    "ret_14d",
    "ret_30d",
    "roll_mean_7d",
    "roll_mean_30d",
    "roll_std_7d",
    "roll_std_14d",
    "price_zscore_30d",
    "intraday_range_pct_lag_1d",
    "arrival_lag_1d_settled",
    "arrival_roll_mean_7d",
    "arrival_roll_mean_30d",
    "arrival_surge_ratio",
    "vashi_anchor_lag_1d",
    "vashi_spread_kg",
    "vashi_spread_pct",
    "peer_hub_ret_7d_lag_1d",
    "peer_hub_ret_14d_lag_1d",
    "peer_hub_arrival_surge_lag_1d",
    "spread_vs_peer_hubs_pct_lag_1d",
    "market_open_flag",
    "days_since_last_open_lag_1d",
    "day_of_week",
    "doy_sin",
    "doy_cos",
    "seasonal_prior_ret_2y",
    "seasonal_prior_ret_3y",
    "seasonal_arrival_ratio",
)

TARGET_COLUMNS: tuple[str, ...] = (
    "target_modal_kg_7d",
    "target_log_ret_7d",
    "target_delta_kg_7d",
    "target_date_7d",
    "target_modal_kg_14d",
    "target_log_ret_14d",
    "target_delta_kg_14d",
    "target_date_14d",
)


def implied_price_from_log_return(
    anchor_modal_kg: pd.Series | np.ndarray | float,
    pred_log_ret: pd.Series | np.ndarray | float,
) -> pd.Series | np.ndarray | float:
    """Convert predicted forward log-return back into INR/Kg modal price."""
    return anchor_modal_kg * np.exp(pred_log_ret)


def implied_price_from_delta(
    anchor_modal_kg: pd.Series | np.ndarray | float,
    pred_delta_kg: pd.Series | np.ndarray | float,
) -> pd.Series | np.ndarray | float:
    """Convert predicted INR/Kg price change back into INR/Kg modal price."""
    return anchor_modal_kg + pred_delta_kg


def implied_price_from_target(
    anchor_modal_kg: pd.Series | np.ndarray | float,
    pred_target: pd.Series | np.ndarray | float,
    target_mode: str = "log_return",
) -> pd.Series | np.ndarray | float:
    """Convert model prediction in either target space back into INR/Kg."""
    if target_mode == "log_return":
        return implied_price_from_log_return(anchor_modal_kg, pred_target)
    if target_mode == "delta_kg":
        return implied_price_from_delta(anchor_modal_kg, pred_target)
    raise ValueError(f"Unsupported target_mode '{target_mode}'. Expected one of {TARGET_MODES}.")


def _safe_log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    valid = (numerator > 0) & (denominator > 0)
    out = pd.Series(np.nan, index=numerator.index, dtype="float64")
    out.loc[valid] = np.log(numerator.loc[valid] / denominator.loc[valid])
    return out


def _build_group_features(grp: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    g = grp.sort_values("trade_date").copy()

    modal = g["modal_price_kg"].astype("float64")
    arrivals = g["arrival_tonnes"].astype("float64")

    # Causal settled series: shifted by 1 BEFORE ffill so day t only sees <= t - 1
    settled_prior = modal.shift(1).ffill()
    g["anchor_modal_kg"] = settled_prior
    lag_7d = modal.ffill().shift(7)
    lag_14d = modal.ffill().shift(14)
    lag_30d = modal.ffill().shift(30)

    # Causal log returns
    g["ret_1d"] = _safe_log_ratio(g["anchor_modal_kg"], modal.ffill().shift(2))
    g["ret_7d"] = _safe_log_ratio(g["anchor_modal_kg"], lag_7d)
    g["ret_14d"] = _safe_log_ratio(g["anchor_modal_kg"], lag_14d)
    g["ret_30d"] = _safe_log_ratio(g["anchor_modal_kg"], lag_30d)

    # Rolling stats over raw NaN-preserving modal prices shifted by 1 (avoids repeating closed days)
    shifted_modal = modal.shift(1)
    g["roll_mean_7d"] = shifted_modal.rolling(7, min_periods=2).mean()
    g["roll_mean_30d"] = shifted_modal.rolling(30, min_periods=5).mean()
    g["roll_std_7d"] = shifted_modal.rolling(7, min_periods=3).std()
    g["roll_std_14d"] = shifted_modal.rolling(14, min_periods=4).std()

    roll_std_30d = shifted_modal.rolling(30, min_periods=5).std()
    g["price_zscore_30d"] = np.where(
        roll_std_30d > 0,
        (g["anchor_modal_kg"] - g["roll_mean_30d"]) / roll_std_30d,
        np.nan,
    )

    intraday_pct = np.where(
        modal > 0,
        (g["max_price_kg"].astype("float64") - g["min_price_kg"].astype("float64")) / modal,
        np.nan,
    )
    g["intraday_range_pct_lag_1d"] = pd.Series(intraday_pct, index=g.index).shift(1).ffill()

    # Causal arrival surge features (.shift(1))
    g["arrival_lag_1d_settled"] = arrivals.shift(1).ffill()
    shifted_arr = arrivals.shift(1)
    g["arrival_roll_mean_7d"] = shifted_arr.rolling(7, min_periods=1).mean()
    g["arrival_roll_mean_30d"] = shifted_arr.rolling(30, min_periods=3).mean()
    g["arrival_surge_ratio"] = np.where(
        g["arrival_roll_mean_30d"] > 0,
        g["arrival_roll_mean_7d"] / g["arrival_roll_mean_30d"],
        np.nan,
    )

    # Calendar cyclicality
    doy = g["trade_date"].dt.day_of_year.astype("float64")
    angle = 2.0 * np.pi * doy / 365.25
    g["doy_sin"] = np.sin(angle)
    g["doy_cos"] = np.cos(angle)

    # Causal multi-year seasonal trend priors (14d forward return from k=1,2,3 years ago; <= t - 350)
    settled_all = modal.ffill()
    seasonal_ret_by_year: list[pd.Series] = []
    for k in (1, 2, 3):
        lag_days = 364 * k
        r_k = _safe_log_ratio(settled_all.shift(lag_days - 14), settled_all.shift(lag_days + 1))
        seasonal_ret_by_year.append(r_k.rolling(7, min_periods=1).mean())

    g["seasonal_prior_ret_2y"] = pd.concat(seasonal_ret_by_year[:2], axis=1).mean(axis=1)
    g["seasonal_prior_ret_3y"] = pd.concat(seasonal_ret_by_year, axis=1).mean(axis=1)

    # Causal current-year vs multi-year same-calendar-window arrival ratio (<= t - 1)
    curr_arr_14d = shifted_arr.rolling(14, min_periods=3).mean()
    prior_arr_mean = pd.concat([curr_arr_14d.shift(364 * k) for k in (1, 2, 3)], axis=1).mean(axis=1)
    g["seasonal_arrival_ratio"] = np.where(
        prior_arr_mean > 0,
        curr_arr_14d / prior_arr_mean,
        np.nan,
    )

    # Forward targets (kept strictly NaN when t + H is a closed market day)
    for h in horizons:
        target_modal = modal.shift(-h)
        g[f"target_modal_kg_{h}d"] = target_modal
        g[f"target_log_ret_{h}d"] = _safe_log_ratio(target_modal, g["anchor_modal_kg"])
        g[f"target_delta_kg_{h}d"] = target_modal - g["anchor_modal_kg"]
        g[f"target_date_{h}d"] = g["trade_date"] + pd.Timedelta(days=h)

    return g


def build_features(
    aligned_df: pd.DataFrame,
    horizons: tuple[int, ...] = FORECAST_HORIZONS_DAYS,
) -> pd.DataFrame:
    """Build strictly causal features, Vashi APMC spreads, and forward targets.

    Args:
        aligned_df: Continuous calendar-aligned DataFrame from align_daily_calendar.
        horizons: Forward forecast horizons in calendar days (default: (7, 14)).

    Returns:
        DataFrame with FEATURE_COLUMNS and TARGET_COLUMNS cleanly separated.
    """
    if aligned_df.empty:
        return aligned_df.copy()

    df = aligned_df.sort_values(["commodity_name", "mandi_name", "trade_date"]).copy()

    featured_parts = [
        _build_group_features(grp, horizons)
        for _, grp in df.groupby(["commodity_name", "mandi_name"], sort=False)
    ]
    out = pd.concat(featured_parts, ignore_index=True)

    # Cross-mandi Vashi APMC spread using ONLY Vashi's causal anchor_modal_kg (<= t - 1)
    vashi_ref = (
        out.loc[out["mandi_name"] == "Vashi APMC", ["commodity_name", "trade_date", "anchor_modal_kg"]]
        .rename(columns={"anchor_modal_kg": "vashi_anchor_lag_1d"})
        .drop_duplicates(subset=["commodity_name", "trade_date"], keep="last")
    )
    out = out.merge(vashi_ref, on=["commodity_name", "trade_date"], how="left")

    out["vashi_spread_kg"] = out["vashi_anchor_lag_1d"] - out["anchor_modal_kg"]
    out["vashi_spread_pct"] = np.where(
        out["anchor_modal_kg"] > 0,
        out["vashi_spread_kg"] / out["anchor_modal_kg"],
        np.nan,
    )

    # Causal leave-one-out producing-hub peer signals (same commodity, <= t - 1)
    producing_hubs = {
        name for name, spec in CANONICAL_MANDIS.items() if spec.role == "producing_hub"
    }
    is_prod = out["mandi_name"].isin(producing_hubs)
    grp_keys = [out["commodity_name"], out["trade_date"]]

    for src_col, peer_col in (
        ("ret_7d", "peer_hub_ret_7d_lag_1d"),
        ("ret_14d", "peer_hub_ret_14d_lag_1d"),
        ("arrival_surge_ratio", "peer_hub_arrival_surge_lag_1d"),
        ("anchor_modal_kg", "_peer_hub_anchor_mean_kg"),
    ):
        valid_prod = is_prod & out[src_col].notna()
        self_val = np.where(valid_prod, out[src_col].astype("float64"), 0.0)
        self_cnt = valid_prod.astype("int64")
        total_val = pd.Series(self_val, index=out.index).groupby(grp_keys).transform("sum").to_numpy()
        total_cnt = pd.Series(self_cnt, index=out.index).groupby(grp_keys).transform("sum").to_numpy()
        peer_sum = total_val - self_val
        peer_cnt = total_cnt - self_cnt
        out[peer_col] = np.where(
            peer_cnt > 0,
            peer_sum / np.where(peer_cnt > 0, peer_cnt, 1),
            np.nan,
        )

    out["spread_vs_peer_hubs_pct_lag_1d"] = np.where(
        out["_peer_hub_anchor_mean_kg"] > 0,
        (out["anchor_modal_kg"] - out["_peer_hub_anchor_mean_kg"]) / out["_peer_hub_anchor_mean_kg"],
        np.nan,
    )
    out = out.drop(columns=["_peer_hub_anchor_mean_kg"])

    return out.sort_values(["commodity_name", "mandi_name", "trade_date"]).reset_index(drop=True)


def get_feature_target_frames(
    featured_df: pd.DataFrame,
    horizon_days: int = 7,
    require_open_origin: bool = True,
    target_mode: str = "log_return",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Extract clean (X, y, meta_df) with targets strictly excluded from X.

    Filters out rows where the target trading day (t + H) was closed (target NaN)
    or where the causal anchor is unavailable.
    """
    if target_mode not in TARGET_MODES:
        raise ValueError(f"Unsupported target_mode '{target_mode}'. Expected one of {TARGET_MODES}.")

    target_col = (
        f"target_log_ret_{horizon_days}d"
        if target_mode == "log_return"
        else f"target_delta_kg_{horizon_days}d"
    )
    target_modal_col = f"target_modal_kg_{horizon_days}d"
    if target_col not in featured_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in featured DataFrame.")

    assert not set(FEATURE_COLUMNS).intersection(TARGET_COLUMNS), (
        "FEATURE_COLUMNS and TARGET_COLUMNS must never overlap."
    )

    mask = featured_df[target_col].notna() & featured_df["anchor_modal_kg"].notna()
    if require_open_origin:
        mask &= featured_df["market_open_flag"] == 1

    valid = featured_df.loc[mask].copy()
    x_df = valid[list(FEATURE_COLUMNS)].copy()
    y_series = valid[target_col].astype("float64").copy()
    meta_cols = [
        "trade_date",
        "commodity_name",
        "mandi_name",
        "anchor_modal_kg",
        target_modal_col,
        f"target_log_ret_{horizon_days}d",
        f"target_delta_kg_{horizon_days}d",
        f"target_date_{horizon_days}d",
    ]
    meta_df = valid[[c for c in meta_cols if c in valid.columns]].copy()
    return x_df, y_series, meta_df

