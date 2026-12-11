"""Purged chronological Train / Validation / Test splits and fold-only preprocessing.

Enforces:
  - Strict chronological ordering (no random shuffling).
  - Horizon embargo/purge so no Train label (t + H) crosses into Validation,
    and no Validation label (t + H) crosses into Test.
  - Purged expanding walk-forward CV folds strictly inside the Train split.
  - FoldPreprocessor fitted exclusively on training folds.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_start: pd.Timestamp | None
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    horizon_days: int
    purged_train_rows: int
    purged_val_rows: int


def make_chronological_splits(
    df: pd.DataFrame,
    val_start: pd.Timestamp | str,
    test_start: pd.Timestamp | str,
    horizon_days: int = 7,
    date_col: str = "trade_date",
    train_start: pd.Timestamp | str | None = None,
) -> SplitBundle:
    """Partition data into purged chronological Train / Validation / Test splits.

    A row at date t with forward horizon H evaluates prices at (t + H days).
    To prevent boundary leakage:
      - Train retains rows where (t >= train_start if set) AND (t + H days) < val_start.
      - Validation retains rows where t >= val_start AND (t + H days) < test_start.
      - Test retains rows where t >= test_start.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1.")

    val_ts = pd.Timestamp(val_start).normalize()
    test_ts = pd.Timestamp(test_start).normalize()
    if val_ts >= test_ts:
        raise ValueError(f"val_start ({val_ts.date()}) must be strictly before test_start ({test_ts.date()}).")

    train_ts = pd.Timestamp(train_start).normalize() if train_start is not None else None
    if train_ts is not None and train_ts >= val_ts:
        raise ValueError(f"train_start ({train_ts.date()}) must be strictly before val_start ({val_ts.date()}).")

    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col]).dt.normalize()
    target_end = work[date_col] + pd.Timedelta(days=horizon_days)

    train_mask = target_end < val_ts
    if train_ts is not None:
        train_mask &= work[date_col] >= train_ts
    val_mask = (work[date_col] >= val_ts) & (target_end < test_ts)
    test_mask = work[date_col] >= test_ts

    purged_pre_train = (work[date_col] < val_ts) if train_ts is None else ((work[date_col] >= train_ts) & (work[date_col] < val_ts))
    purged_train_rows = int((purged_pre_train & (target_end >= val_ts)).sum())
    purged_val_rows = int(
        ((work[date_col] >= val_ts) & (work[date_col] < test_ts) & (target_end >= test_ts)).sum()
    )

    return SplitBundle(
        train_df=work.loc[train_mask].sort_values(date_col).reset_index(drop=True),
        val_df=work.loc[val_mask].sort_values(date_col).reset_index(drop=True),
        test_df=work.loc[test_mask].sort_values(date_col).reset_index(drop=True),
        train_start=train_ts,
        val_start=val_ts,
        test_start=test_ts,
        horizon_days=horizon_days,
        purged_train_rows=purged_train_rows,
        purged_val_rows=purged_val_rows,
    )


def iter_purged_walk_forward_folds(
    train_df: pd.DataFrame,
    n_splits: int = 3,
    horizon_days: int = 7,
    min_train_days: int = 60,
    date_col: str = "trade_date",
) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Yield expanding chronological CV folds inside train_df with H-day boundary purge."""
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1.")
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1.")

    work = train_df.copy()
    work[date_col] = pd.to_datetime(work[date_col]).dt.normalize()
    unique_dates = pd.DatetimeIndex(sorted(work[date_col].unique()))

    if len(unique_dates) <= min_train_days + n_splits:
        raise ValueError(
            f"Not enough unique dates ({len(unique_dates)}) for min_train_days={min_train_days} and n_splits={n_splits}."
        )

    remaining_dates = unique_dates[min_train_days:]
    fold_blocks = np.array_split(remaining_dates, n_splits)
    target_end = work[date_col] + pd.Timedelta(days=horizon_days)

    for fold_idx, val_dates in enumerate(fold_blocks, start=1):
        if len(val_dates) == 0:
            continue
        fold_val_start = pd.Timestamp(val_dates[0]).normalize()
        fold_val_end = pd.Timestamp(val_dates[-1]).normalize()

        fold_train = work.loc[target_end < fold_val_start].sort_values(date_col).reset_index(drop=True)
        fold_val = (
            work.loc[(work[date_col] >= fold_val_start) & (work[date_col] <= fold_val_end)]
            .sort_values(date_col)
            .reset_index(drop=True)
        )
        if not fold_train.empty and not fold_val.empty:
            yield fold_idx, fold_train, fold_val


class FoldPreprocessor:
    """Fold-safe preprocessor fitting medians and optional quantile bounds ONLY on train folds."""

    def __init__(self, clip_quantiles: tuple[float, float] | None = None) -> None:
        if clip_quantiles is not None:
            low_q, high_q = clip_quantiles
            if not (0.0 <= low_q < high_q <= 1.0):
                raise ValueError("clip_quantiles must satisfy 0.0 <= low_q < high_q <= 1.0.")
        self.clip_quantiles = clip_quantiles
        self.medians_: dict[str, float] = {}
        self.clip_bounds_: dict[str, tuple[float, float]] = {}
        self.feature_names_: tuple[str, ...] = ()
        self._is_fitted = False

    def fit(self, x_train: pd.DataFrame) -> FoldPreprocessor:
        """Learn clipping thresholds and imputation medians exclusively from x_train."""
        if x_train.columns.has_duplicates:
            raise ValueError("x_train contains duplicate column names.")
        self.feature_names_ = tuple(x_train.columns)
        self.medians_ = {}
        self.clip_bounds_ = {}

        for col in self.feature_names_:
            series = pd.to_numeric(x_train[col], errors="coerce")
            if self.clip_quantiles is not None and series.notna().any():
                low_val = float(series.quantile(self.clip_quantiles[0]))
                high_val = float(series.quantile(self.clip_quantiles[1]))
                self.clip_bounds_[col] = (low_val, high_val)
                series = series.clip(lower=low_val, upper=high_val)
            median_val = float(series.median()) if series.notna().any() else 0.0
            self.medians_[col] = median_val

        self._is_fitted = True
        return self

    def transform(self, x_df: pd.DataFrame) -> pd.DataFrame:
        """Apply train-fitted bounds and medians without refitting."""
        if not self._is_fitted:
            raise RuntimeError("FoldPreprocessor must be fitted on training data before calling transform().")

        out = x_df[list(self.feature_names_)].copy()
        for col in self.feature_names_:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            if col in self.clip_bounds_:
                low_val, high_val = self.clip_bounds_[col]
                out[col] = out[col].clip(lower=low_val, upper=high_val)
            out[col] = out[col].fillna(self.medians_[col])
        return out

    def fit_transform(self, x_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(x_train).transform(x_train)

