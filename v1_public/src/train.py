"""Purged LightGBM training pipeline for v1_public.

Enforces:
  - Purged chronological Train / Validation / Test splits.
  - Hyperparameter screening exclusively inside Train walk-forward CV + Validation.
  - FoldPreprocessor fitted strictly on training folds only.
  - Explicit pre-test training scope (refit_on_val_before_test defaults to False).
  - Single held-out Test evaluation alongside Persistence & Seasonal Naive baselines.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from v1_public.config import ARTIFACTS_DIR
from v1_public.src.baselines import (
    evaluate_forecast_metrics,
    predict_persistence,
    predict_seasonal_naive,
)
from v1_public.src.features import (
    FEATURE_COLUMNS,
    TARGET_MODES,
    get_feature_target_frames,
    implied_price_from_target,
)
from v1_public.src.splits import (
    FoldPreprocessor,
    iter_purged_walk_forward_folds,
    make_chronological_splits,
)

DEFAULT_PARAM_GRID: tuple[dict[str, Any], ...] = (
    {
        "objective": "regression",
        "n_estimators": 120,
        "learning_rate": 0.05,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 15,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
    },
    {
        "objective": "regression_l1",
        "n_estimators": 120,
        "learning_rate": 0.05,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 15,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
    },
    {
        "objective": "regression",
        "n_estimators": 200,
        "learning_rate": 0.03,
        "max_depth": 4,
        "num_leaves": 12,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 1.0,
    },
    {
        "objective": "regression_l1",
        "n_estimators": 200,
        "learning_rate": 0.03,
        "max_depth": 4,
        "num_leaves": 12,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 1.0,
    },
    {
        "objective": "regression",
        "n_estimators": 160,
        "learning_rate": 0.04,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 25,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    },
)


@dataclass(frozen=True)
class TrainingResult:
    commodity_name: str
    mandi_name: str
    horizon_days: int
    best_params: dict[str, Any]
    cv_mean_mae_kg: float
    val_metrics: dict[str, dict[str, float]]
    test_metrics: dict[str, dict[str, float]]
    refit_on_val_before_test: bool
    train_start: str | None
    model_path: Path | None
    report_path: Path | None
    model: LGBMRegressor
    preprocessor: FoldPreprocessor
    target_mode: str = "log_return"


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def _fit_lgbm(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, Any],
    random_state: int = 42,
) -> LGBMRegressor:
    fit_params = {"objective": "regression", **params}
    model = LGBMRegressor(
        random_state=random_state,
        n_jobs=1,
        verbosity=-1,
        **fit_params,
    )
    model.fit(x_train, y_train)
    return model


def _score_model_on_frame(
    model: LGBMRegressor,
    prep: FoldPreprocessor,
    df_eval: pd.DataFrame,
    target_modal_col: str,
    target_mode: str = "log_return",
) -> dict[str, float]:
    x_eval = prep.transform(df_eval[list(FEATURE_COLUMNS)])
    pred_target = model.predict(x_eval)
    pred_kg = implied_price_from_target(
        df_eval["anchor_modal_kg"].to_numpy(),
        pred_target,
        target_mode=target_mode,
    )
    return evaluate_forecast_metrics(
        y_true_kg=df_eval[target_modal_col].to_numpy(),
        y_pred_kg=pred_kg,
        anchor_kg=df_eval["anchor_modal_kg"].to_numpy(),
    )


def _select_best_params(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    horizon_days: int,
    param_grid: tuple[dict[str, Any], ...],
    n_cv_splits: int,
    min_train_days: int,
    target_mode: str = "log_return",
) -> tuple[dict[str, Any], float]:
    """Screen candidate presets using purged walk-forward CV inside Train + Validation."""
    target_col = (
        f"target_log_ret_{horizon_days}d"
        if target_mode == "log_return"
        else f"target_delta_kg_{horizon_days}d"
    )
    target_modal_col = f"target_modal_kg_{horizon_days}d"

    folds = list(
        iter_purged_walk_forward_folds(
            train_df,
            n_splits=n_cv_splits,
            horizon_days=horizon_days,
            min_train_days=min_train_days,
        )
    )
    if not folds:
        raise ValueError("Unable to construct any purged walk-forward folds inside Train.")

    best_params: dict[str, Any] = dict(param_grid[0])
    best_selection_mae = float("inf")
    best_cv_mae = float("inf")

    for candidate in param_grid:
        fold_maes: list[float] = []
        for _, f_train, f_val in folds:
            prep = FoldPreprocessor().fit(f_train[list(FEATURE_COLUMNS)])
            x_tr = prep.transform(f_train[list(FEATURE_COLUMNS)])
            model = _fit_lgbm(x_tr, f_train[target_col], candidate)
            fold_metrics = _score_model_on_frame(
                model, prep, f_val, target_modal_col, target_mode=target_mode
            )
            if np.isfinite(fold_metrics["mae_kg"]):
                fold_maes.append(float(fold_metrics["mae_kg"]))

        cv_mae = float(np.mean(fold_maes)) if fold_maes else float("inf")

        # Confirm on Validation split (Preprocessor fit strictly on Train)
        prep_tr = FoldPreprocessor().fit(train_df[list(FEATURE_COLUMNS)])
        val_model = _fit_lgbm(prep_tr.transform(train_df[list(FEATURE_COLUMNS)]), train_df[target_col], candidate)
        val_metrics = _score_model_on_frame(
            val_model, prep_tr, val_df, target_modal_col, target_mode=target_mode
        )
        val_mae = float(val_metrics["mae_kg"])

        selection_score = 0.5 * cv_mae + 0.5 * val_mae if np.isfinite(val_mae) else cv_mae
        if selection_score < best_selection_mae:
            best_selection_mae = selection_score
            best_cv_mae = cv_mae
            best_params = dict(candidate)

    return best_params, round(best_cv_mae, 4)


def train_single_series(
    featured_df: pd.DataFrame,
    commodity_name: str,
    mandi_name: str,
    horizon_days: int,
    val_start: pd.Timestamp | str,
    test_start: pd.Timestamp | str,
    train_start: pd.Timestamp | str | None = None,
    refit_on_val_before_test: bool = False,
    param_grid: tuple[dict[str, Any], ...] = DEFAULT_PARAM_GRID,
    n_cv_splits: int = 3,
    min_train_days: int = 60,
    output_dir: Path | str | None = ARTIFACTS_DIR,
    target_mode: str = "log_return",
) -> TrainingResult:
    """Train, tune (Train+Val only), and evaluate one (commodity, mandi, horizon) model."""
    if target_mode not in TARGET_MODES:
        raise ValueError(f"Unsupported target_mode '{target_mode}'. Expected one of {TARGET_MODES}.")

    series_df = featured_df[
        (featured_df["commodity_name"] == commodity_name)
        & (featured_df["mandi_name"] == mandi_name)
    ].copy()
    if series_df.empty:
        raise ValueError(f"No rows found for ({commodity_name}, {mandi_name}).")

    x_df, y_series, meta_df = get_feature_target_frames(
        series_df,
        horizon_days=horizon_days,
        require_open_origin=True,
        target_mode=target_mode,
    )
    target_col = (
        f"target_log_ret_{horizon_days}d"
        if target_mode == "log_return"
        else f"target_delta_kg_{horizon_days}d"
    )
    target_modal_col = f"target_modal_kg_{horizon_days}d"

    meta_only = meta_df.drop(
        columns=[c for c in meta_df.columns if c in x_df.columns or c == target_col]
    )
    modeling_df = pd.concat(
        [
            meta_only.reset_index(drop=True),
            y_series.rename(target_col).reset_index(drop=True),
            x_df.reset_index(drop=True),
        ],
        axis=1,
    )

    splits = make_chronological_splits(
        modeling_df,
        val_start=val_start,
        test_start=test_start,
        horizon_days=horizon_days,
        train_start=train_start,
    )
    if splits.train_df.empty or splits.val_df.empty or splits.test_df.empty:
        raise ValueError(
            f"Empty split for ({commodity_name}, {mandi_name}, {horizon_days}d): "
            f"train={len(splits.train_df)}, val={len(splits.val_df)}, test={len(splits.test_df)}."
        )

    best_params, cv_mean_mae_kg = _select_best_params(
        train_df=splits.train_df,
        val_df=splits.val_df,
        horizon_days=horizon_days,
        param_grid=param_grid,
        n_cv_splits=n_cv_splits,
        min_train_days=min_train_days,
        target_mode=target_mode,
    )

    # Validation report (strictly fit on Train only)
    train_prep = FoldPreprocessor().fit(splits.train_df[list(FEATURE_COLUMNS)])
    train_model = _fit_lgbm(
        train_prep.transform(splits.train_df[list(FEATURE_COLUMNS)]),
        splits.train_df[target_col],
        best_params,
    )
    val_metrics = {
        "lightgbm": _score_model_on_frame(
            train_model, train_prep, splits.val_df, target_modal_col, target_mode=target_mode
        ),
        "persistence": evaluate_forecast_metrics(
            splits.val_df[target_modal_col],
            predict_persistence(splits.val_df),
            splits.val_df["anchor_modal_kg"],
        ),
        "seasonal_naive": evaluate_forecast_metrics(
            splits.val_df[target_modal_col],
            predict_seasonal_naive(splits.val_df, series_df, horizon_days=horizon_days),
            splits.val_df["anchor_modal_kg"],
        ),
    }

    # Explicit pre-test training scope (Test itself is never touched before final evaluation)
    if refit_on_val_before_test:
        pre_test_mask = (modeling_df["trade_date"] + pd.Timedelta(days=horizon_days)) < splits.test_start
        if splits.train_start is not None:
            pre_test_mask &= modeling_df["trade_date"] >= splits.train_start
        pre_test_df = modeling_df.loc[pre_test_mask].sort_values("trade_date").reset_index(drop=True)
        final_prep = FoldPreprocessor().fit(pre_test_df[list(FEATURE_COLUMNS)])
        final_model = _fit_lgbm(
            final_prep.transform(pre_test_df[list(FEATURE_COLUMNS)]),
            pre_test_df[target_col],
            best_params,
        )
    else:
        final_prep = train_prep
        final_model = train_model

    # Single held-out Test evaluation
    test_metrics = {
        "lightgbm": _score_model_on_frame(
            final_model, final_prep, splits.test_df, target_modal_col, target_mode=target_mode
        ),
        "persistence": evaluate_forecast_metrics(
            splits.test_df[target_modal_col],
            predict_persistence(splits.test_df),
            splits.test_df["anchor_modal_kg"],
        ),
        "seasonal_naive": evaluate_forecast_metrics(
            splits.test_df[target_modal_col],
            predict_seasonal_naive(splits.test_df, series_df, horizon_days=horizon_days),
            splits.test_df["anchor_modal_kg"],
        ),
    }

    model_path: Path | None = None
    report_path: Path | None = None
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        stem = f"{_slugify(commodity_name)}_{_slugify(mandi_name)}_{horizon_days}d"
        model_path = out_path / f"{stem}.joblib"
        report_path = out_path / f"{stem}_metrics.json"

        joblib.dump(
            {
                "commodity_name": commodity_name,
                "mandi_name": mandi_name,
                "horizon_days": horizon_days,
                "target_mode": target_mode,
                "feature_columns": FEATURE_COLUMNS,
                "best_params": best_params,
                "refit_on_val_before_test": refit_on_val_before_test,
                "preprocessor": final_prep,
                "model": final_model,
            },
            model_path,
        )

        report_payload = {
            "commodity_name": commodity_name,
            "mandi_name": mandi_name,
            "horizon_days": horizon_days,
            "target_mode": target_mode,
            "train_start": str(splits.train_start.date()) if splits.train_start is not None else None,
            "val_start": str(splits.val_start.date()),
            "test_start": str(splits.test_start.date()),
            "purged_train_rows": splits.purged_train_rows,
            "purged_val_rows": splits.purged_val_rows,
            "refit_on_val_before_test": refit_on_val_before_test,
            "best_params": best_params,
            "cv_mean_mae_kg": cv_mean_mae_kg,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    return TrainingResult(
        commodity_name=commodity_name,
        mandi_name=mandi_name,
        horizon_days=horizon_days,
        best_params=best_params,
        cv_mean_mae_kg=cv_mean_mae_kg,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        refit_on_val_before_test=refit_on_val_before_test,
        train_start=str(splits.train_start.date()) if splits.train_start is not None else None,
        model_path=model_path,
        report_path=report_path,
        model=final_model,
        preprocessor=final_prep,
        target_mode=target_mode,
    )

