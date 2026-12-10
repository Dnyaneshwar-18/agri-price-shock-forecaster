"""Strictly causal naive baselines and INR/Kg evaluation metrics for v1_public.

Implements:
  - Persistence baseline: pred(t + H) = anchor_modal_kg(t) (latest settled price <= t - 1).
  - Causal seasonal naive: looks up settled price <= d_ref where d_ref = t + H - 364
    (never forward-filling across or past d_ref), with causal 28-day and anchor fallbacks
    when early history (< 1 year) is not yet available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def predict_persistence(eval_df: pd.DataFrame) -> pd.Series:
    """Predict no log-return change from the causal anchor (<= t - 1)."""
    if "anchor_modal_kg" not in eval_df.columns:
        raise ValueError("eval_df must include 'anchor_modal_kg'.")
    return eval_df["anchor_modal_kg"].astype("float64").copy()


def _lookup_settled_le_date(
    settled_dates: np.ndarray,
    settled_prices: np.ndarray,
    query_dates: np.ndarray,
) -> np.ndarray:
    """Return latest settled price on or before each query date (NaN if none exists)."""
    out = np.full(len(query_dates), np.nan, dtype="float64")
    if len(settled_dates) == 0:
        return out

    idx = np.searchsorted(settled_dates, query_dates, side="right") - 1
    valid = idx >= 0
    out[valid] = settled_prices[idx[valid]]
    return out


def predict_seasonal_naive(
    eval_df: pd.DataFrame,
    history_df: pd.DataFrame,
    horizon_days: int = 7,
) -> pd.Series:
    """Predict modal price using settled price on or before d_ref = t + H - 364.

    Never forward-fills across or past d_ref. Falls back causally to d_ref_28 = t + H - 28
    (for H < 28) and then anchor_modal_kg only when earlier history does not exist.
    """
    if horizon_days >= 364 or horizon_days < 1:
        raise ValueError("horizon_days must satisfy 1 <= horizon_days < 364 for causal seasonal lookup.")

    required_eval = {"trade_date", "commodity_name", "mandi_name", "anchor_modal_kg"}
    if not required_eval.issubset(eval_df.columns):
        raise ValueError(f"eval_df missing required columns: {sorted(required_eval - set(eval_df.columns))}")

    settled = history_df.loc[
        history_df["modal_price_kg"].notna(),
        ["commodity_name", "mandi_name", "trade_date", "modal_price_kg"],
    ].copy()
    settled["trade_date"] = pd.to_datetime(settled["trade_date"]).dt.normalize()
    settled = settled.sort_values("trade_date")

    history_lookup: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for (comm, mandi), grp in settled.groupby(["commodity_name", "mandi_name"], sort=False):
        history_lookup[(str(comm), str(mandi))] = (
            grp["trade_date"].to_numpy(dtype="datetime64[ns]"),
            grp["modal_price_kg"].to_numpy(dtype="float64"),
        )

    preds = pd.Series(np.nan, index=eval_df.index, dtype="float64")
    eval_dates = pd.to_datetime(eval_df["trade_date"]).dt.normalize()

    for (comm, mandi), idx_labels in eval_df.groupby(["commodity_name", "mandi_name"], sort=False).groups.items():
        sub_dates = eval_dates.loc[idx_labels]
        d_ref_364 = (sub_dates + pd.Timedelta(days=horizon_days - 364)).to_numpy(dtype="datetime64[ns]")
        s_dates, s_prices = history_lookup.get((str(comm), str(mandi)), (np.array([], dtype="datetime64[ns]"), np.array([], dtype="float64")))

        vals = _lookup_settled_le_date(s_dates, s_prices, d_ref_364)

        # Causal fallback to 28-day cycle only where 364-day history does not yet exist
        missing_mask = np.isnan(vals)
        if missing_mask.any() and horizon_days < 28:
            d_ref_28 = (sub_dates + pd.Timedelta(days=horizon_days - 28)).to_numpy(dtype="datetime64[ns]")
            vals_28 = _lookup_settled_le_date(s_dates, s_prices, d_ref_28)
            vals = np.where(missing_mask, vals_28, vals)

        # Final causal fallback to anchor_modal_kg (<= t - 1) if < 28 days of history
        anchor_vals = eval_df.loc[idx_labels, "anchor_modal_kg"].to_numpy(dtype="float64")
        vals = np.where(np.isnan(vals), anchor_vals, vals)
        preds.loc[idx_labels] = vals

    return preds


def evaluate_forecast_metrics(
    y_true_kg: pd.Series | np.ndarray,
    y_pred_kg: pd.Series | np.ndarray,
    anchor_kg: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Compute INR/Kg regression metrics and directional move accuracy."""
    y_true = np.asarray(y_true_kg, dtype="float64")
    y_pred = np.asarray(y_pred_kg, dtype="float64")
    anchor = np.asarray(anchor_kg, dtype="float64")

    valid = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(anchor) & (y_true > 0) & (anchor > 0)
    if not valid.any():
        return {
            "mae_kg": float("nan"),
            "rmse_kg": float("nan"),
            "mape_pct": float("nan"),
            "directional_acc": float("nan"),
            "n_obs": 0,
        }

    yt = y_true[valid]
    yp = y_pred[valid]
    anc = anchor[valid]
    err = yp - yt

    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err) / yt) * 100.0)

    actual_move = yt - anc
    pred_move = yp - anc
    non_flat = actual_move != 0
    dir_acc = float(np.mean(np.sign(pred_move[non_flat]) == np.sign(actual_move[non_flat]))) if non_flat.any() else float("nan")

    return {
        "mae_kg": round(mae, 4),
        "rmse_kg": round(rmse, 4),
        "mape_pct": round(mape, 4),
        "directional_acc": round(dir_acc, 4) if np.isfinite(dir_acc) else float("nan"),
        "n_obs": int(valid.sum()),
    }

