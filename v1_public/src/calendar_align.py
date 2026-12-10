"""Continuous daily calendar alignment with strict closed-day handling.

Builds a gap-free daily calendar spine per (commodity_name, mandi_name) while
keeping prices and arrivals strictly NaN on closed/holiday days (market_open_flag = 0)
so no synthetic target leakage is introduced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _align_single_group(
    group_df: pd.DataFrame,
    full_dates: pd.DatetimeIndex,
    commodity_name: str,
    mandi_name: str,
) -> pd.DataFrame:
    ordered = group_df.sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")
    indexed = ordered.set_index("trade_date").reindex(full_dates)
    indexed.index.name = "trade_date"
    aligned = indexed.reset_index()

    aligned["commodity_name"] = commodity_name
    aligned["mandi_name"] = mandi_name
    aligned["market_open_flag"] = aligned["market_open_flag"].fillna(0).astype("int8")

    # Keep closed-day market fields strictly NaN (zero synthetic price fabrication)
    closed_mask = aligned["market_open_flag"] == 0
    for col in ("min_price_kg", "modal_price_kg", "max_price_kg", "arrival_tonnes"):
        if col in aligned.columns:
            aligned.loc[closed_mask, col] = np.nan

    aligned["day_of_week"] = aligned["trade_date"].dt.day_of_week.astype("int8")
    aligned["is_sunday"] = (aligned["day_of_week"] == 6).astype("int8")

    # Causal holiday-gap features strictly using open dates < t
    open_dates = aligned["trade_date"].where(aligned["market_open_flag"] == 1)
    last_open_before_t = open_dates.shift(1).ffill()
    days_since = (aligned["trade_date"] - last_open_before_t).dt.days
    aligned["days_since_last_open_lag_1d"] = days_since.astype("float64")
    aligned["closed_streak_before_t"] = (days_since - 1.0).clip(lower=0.0).astype("float64")

    return aligned


def align_daily_calendar(
    clean_df: pd.DataFrame,
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Align cleaned mandi data onto a continuous daily calendar grid.

    Args:
        clean_df: Output DataFrame from normalize_and_clean_agmarknet / ingest_agmarknet.
        start_date: Optional inclusive start date; defaults to min(trade_date) in clean_df.
        end_date: Optional inclusive end date; defaults to max(trade_date) in clean_df.

    Returns:
        DataFrame sorted by (commodity_name, mandi_name, trade_date) with continuous
        daily dates, market_open_flag in {0, 1}, NaN prices on closed days, and causal
        holiday-gap metadata.
    """
    if clean_df.empty:
        return clean_df.copy()

    df = clean_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()

    min_dt = pd.Timestamp(start_date).normalize() if start_date is not None else df["trade_date"].min()
    max_dt = pd.Timestamp(end_date).normalize() if end_date is not None else df["trade_date"].max()
    if min_dt > max_dt:
        raise ValueError(f"start_date ({min_dt.date()}) cannot be after end_date ({max_dt.date()}).")

    full_dates = pd.date_range(min_dt, max_dt, freq="D")

    aligned_groups: list[pd.DataFrame] = []
    for (commodity_name, mandi_name), grp in df.groupby(["commodity_name", "mandi_name"], sort=True):
        aligned_groups.append(
            _align_single_group(grp, full_dates, str(commodity_name), str(mandi_name))
        )

    result = pd.concat(aligned_groups, ignore_index=True)
    return result.sort_values(["commodity_name", "mandi_name", "trade_date"]).reset_index(drop=True)

