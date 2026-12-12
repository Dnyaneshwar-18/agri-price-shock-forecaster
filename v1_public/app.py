"""Public Streamlit dashboard for Agri-Commodity Price & Supply Risk Forecaster.

Uses strictly historical Agmarknet daily prices (INR/Kg) and arrival volumes with causal
.shift(1) features, chronological out-of-sample testing, Best-Model Routing, interactive
Plotly charts, and SHAP driver breakdowns.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# Ensure project root is importable regardless of Streamlit working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v1_public.config import (
    ACTIVE_COMMODITY_MANDIS,
    ARTIFACTS_DIR,
    FORECAST_HORIZONS_DAYS,
    PROCESSED_DATA_DIR,
)
from v1_public.src.baselines import predict_persistence, predict_seasonal_naive
from v1_public.src.calendar_align import align_daily_calendar
from v1_public.src.explain import (
    FEATURE_LABELS,
    compute_global_shap,
    explain_forecast,
    get_high_low_note,
)
from v1_public.src.features import (
    FEATURE_COLUMNS,
    build_features,
    implied_price_from_target,
)
from v1_public.src.ingest_agmarknet import refresh_incremental_ceda_data
from v1_public.src.train import train_single_series


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def _artifact_paths(commodity: str, mandi: str, horizon_days: int) -> tuple[Path, Path]:
    stem = f"{_slugify(commodity)}_{_slugify(mandi)}_{horizon_days}d"
    return ARTIFACTS_DIR / f"{stem}.joblib", ARTIFACTS_DIR / f"{stem}_metrics.json"


def compute_target_date(
    origin_date: pd.Timestamp | date | datetime | str,
    horizon_days: int,
) -> pd.Timestamp:
    """Compute Forecast Target Date (t + H) dynamically from origin_date and horizon_days."""
    return pd.Timestamp(origin_date).normalize() + pd.Timedelta(days=int(horizon_days))


def resolve_origin_forecast_row(
    series_df: pd.DataFrame,
    open_origins: pd.DataFrame,
    selected_start_date: pd.Timestamp | date | datetime | str,
    horizon_days: int,
) -> dict[str, Any]:
    """Resolve causal anchor row & exact Target Date for any historical or future Start Date."""
    if open_origins.empty:
        raise ValueError("No settled open-market records available to anchor forecast.")

    selected_ts = pd.Timestamp(selected_start_date).tz_localize(None).normalize()
    target_ts = compute_target_date(selected_ts, int(horizon_days))

    ordered_open = open_origins.copy()
    ordered_open["_dt"] = pd.to_datetime(ordered_open["trade_date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    ordered_open = ordered_open.sort_values("_dt").reset_index(drop=True)

    exact_match = ordered_open[ordered_open["_dt"] == selected_ts]
    if not exact_match.empty:
        row = exact_match.drop(columns=["_dt"]).iloc[[0]].copy()
        row["trade_date"] = selected_ts
        return {
            "selected_date": selected_ts,
            "target_date": target_ts,
            "settled_anchor_date": selected_ts,
            "used_fallback_anchor": False,
            "origin_row": row,
        }

    # Unsettled / holiday / future Start Date: causally anchor on latest open record <= selected_ts
    prior_open = ordered_open[ordered_open["_dt"] <= selected_ts]
    if not prior_open.empty:
        anchor_base = prior_open.iloc[[-1]].copy()
    else:
        anchor_base = ordered_open.iloc[[0]].copy()

    settled_anchor_date = pd.Timestamp(anchor_base["_dt"].iloc[0]).normalize()
    row = anchor_base.drop(columns=["_dt"]).copy()
    row["trade_date"] = selected_ts
    return {
        "selected_date": selected_ts,
        "target_date": target_ts,
        "settled_anchor_date": settled_anchor_date,
        "used_fallback_anchor": True,
        "origin_row": row,
    }


def _plain_feature_name(feature_key: str, raw_label: str | None = None) -> str:
    """Return concise everyday-English label without parenthetical technical suffixes."""
    label = raw_label or FEATURE_LABELS.get(feature_key, feature_key.replace("_", " ").title())
    return re.sub(r"\s*\([^)]*\)\s*$", "", label).strip()


def build_feature_snapshot_table(
    origin_row: pd.DataFrame,
    feature_cols: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Build clean everyday-English feature snapshot table, replacing missing values with 'Not recorded'."""
    rows: list[dict[str, str]] = []
    if origin_row.empty:
        return pd.DataFrame(columns=["Signal", "Value"])

    first_row = origin_row.iloc[0]
    int_like_cols = {"market_open_flag", "day_of_week", "days_since_last_open_lag_1d"}
    for col in feature_cols:
        plain_name = _plain_feature_name(col)
        if col not in origin_row.columns:
            display_val = "Not recorded"
        else:
            raw_val = first_row[col]
            if pd.isna(raw_val):
                display_val = "Not recorded"
            elif isinstance(raw_val, (int, float, np.number)):
                num = float(raw_val)
                if not np.isfinite(num):
                    display_val = "Not recorded"
                elif col in int_like_cols and abs(num - round(num)) < 1e-6:
                    display_val = str(round(num))
                elif "kg" in col or "roll_mean" in col:
                    display_val = f"Rs {num:.2f}/Kg"
                elif "arrival" in col and "ratio" not in col and "surge" not in col:
                    display_val = f"{num:.2f} tonnes"
                else:
                    display_val = f"{num:.4f}"
            else:
                text = str(raw_val).strip()
                display_val = text if text and text.lower() != "none" else "Not recorded"
        rows.append({"Signal": plain_name, "Value": display_val})
    return pd.DataFrame(rows)


def _build_synthetic_demo_clean_df(days: int = 480) -> pd.DataFrame:
    """Generate deterministic synthetic mandi series strictly for fallback demo previews."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    base_map = {
        ("Turmeric", "Sangli"): 142.0,
        ("Turmeric", "Nizamabad"): 138.0,
        ("Turmeric", "Erode"): 145.0,
        ("Turmeric", "Vashi APMC"): 158.0,
        ("Tur Dal", "Kalaburagi"): 108.0,
        ("Tur Dal", "Latur"): 105.0,
        ("Tur Dal", "Vashi APMC"): 122.0,
    }
    rows: list[dict[str, Any]] = []
    for dt in dates:
        if dt.day_of_week == 6:
            continue
        step = (dt - dates[0]).days
        cyc = 7.0 * np.sin(2.0 * np.pi * step / 365.25)
        for (commodity, mandi), base_p in base_map.items():
            modal = base_p + cyc + 0.02 * step + float(rng.normal(0.0, 0.9))
            arr = 85.0 + 18.0 * np.cos(2.0 * np.pi * step / 45.0) + float(rng.normal(0.0, 4.0))
            rows.append(
                {
                    "trade_date": dt,
                    "commodity_name": commodity,
                    "mandi_name": mandi,
                    "min_price_kg": round(modal - 4.0, 2),
                    "modal_price_kg": round(modal, 2),
                    "max_price_kg": round(modal + 4.0, 2),
                    "arrival_tonnes": round(max(10.0, arr), 2),
                    "market_open_flag": 1,
                    "source_mode": "synthetic_demo",
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _read_featured_parquet_cached(parquet_path_str: str, _mtime_ns: int) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path_str)
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    return df


@st.cache_data(show_spinner=False)
def _build_synthetic_demo_featured_cached() -> pd.DataFrame:
    demo_clean = _build_synthetic_demo_clean_df(days=480)
    return build_features(align_daily_calendar(demo_clean), horizons=FORECAST_HORIZONS_DAYS)


def _load_featured_dataset() -> tuple[pd.DataFrame, bool]:
    """Load real processed public parquet (invalidating on mtime changes), else synthetic demo data."""
    parquet_path = PROCESSED_DATA_DIR / "public_featured.parquet"
    if parquet_path.exists():
        mtime_ns = parquet_path.stat().st_mtime_ns
        return _read_featured_parquet_cached(str(parquet_path), mtime_ns), False
    return _build_synthetic_demo_featured_cached(), True


@st.cache_resource(show_spinner="Preparing forecast model...")
def _load_or_train_demo_bundle(
    commodity: str,
    mandi: str,
    horizon_days: int,
    is_demo_data: bool,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Load pre-trained artifact bundle, or train a synthetic demo model when absent."""
    model_path, report_path = _artifact_paths(commodity, mandi, horizon_days)
    if not is_demo_data and model_path.exists() and report_path.exists():
        bundle = joblib.load(model_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        return bundle, report, False

    featured_df, _ = _load_featured_dataset()
    res = train_single_series(
        featured_df=featured_df,
        commodity_name=commodity,
        mandi_name=mandi,
        horizon_days=horizon_days,
        val_start="2026-01-01",
        test_start="2026-03-01",
        refit_on_val_before_test=False,
        min_train_days=90,
        output_dir=None,
    )
    bundle = {
        "commodity_name": commodity,
        "mandi_name": mandi,
        "horizon_days": horizon_days,
        "target_mode": res.target_mode,
        "feature_columns": FEATURE_COLUMNS,
        "preprocessor": res.preprocessor,
        "model": res.model,
    }
    report = {
        "val_start": "2026-01-01",
        "test_start": "2026-03-01",
        "purged_train_rows": horizon_days,
        "purged_val_rows": horizon_days,
        "refit_on_val_before_test": False,
        "cv_mean_mae_kg": res.cv_mean_mae_kg,
        "val_metrics": res.val_metrics,
        "test_metrics": res.test_metrics,
    }
    return bundle, report, True


@st.cache_data(show_spinner=False)
def _read_benchmark_summary_cached(summary_path_str: str, _mtime_ns: int) -> pd.DataFrame:
    return pd.read_csv(summary_path_str)


def _load_benchmark_summary() -> pd.DataFrame:
    """Load consolidated held-out Test benchmarks from benchmark_summary.csv if present."""
    summary_path = ARTIFACTS_DIR / "benchmark_summary.csv"
    if not summary_path.exists():
        return pd.DataFrame()
    return _read_benchmark_summary_cached(str(summary_path), summary_path.stat().st_mtime_ns)


def _extract_valid_dir_acc(source: dict[str, Any] | pd.Series, keys: tuple[str, ...]) -> float:
    """Return finite directional accuracy in [0, 1] across candidate column/key aliases."""
    for key in keys:
        if key not in source:
            continue
        raw = pd.to_numeric(source.get(key), errors="coerce")
        if pd.notna(raw) and np.isfinite(float(raw)):
            val = float(raw)
            return val / 100.0 if val > 1.0 else val
    return float("nan")


def _select_best_model_route(
    commodity: str,
    mandi: str,
    horizon_days: int,
    benchmark_df: pd.DataFrame,
    report: dict[str, Any],
    lgbm_pred_kg: float,
    persistence_kg: float,
) -> dict[str, Any]:
    """Route forecast output to LightGBM when it beats Persistence MAE, else Persistence."""
    test_m = report.get("test_metrics", {})
    lgbm_report = test_m.get("lightgbm", {})
    pers_report = test_m.get("persistence", {})

    lgbm_mae = float(lgbm_report.get("mae_kg", float("nan")))
    persistence_mae = float(pers_report.get("mae_kg", float("nan")))
    dir_acc = _extract_valid_dir_acc(lgbm_report, ("dir_acc", "directional_acc"))
    metrics_source = "artifact_metrics_json"

    if not benchmark_df.empty and {"commodity", "mandi", "horizon_days"}.issubset(benchmark_df.columns):
        match = benchmark_df[
            (benchmark_df["commodity"] == commodity)
            & (benchmark_df["mandi"] == mandi)
            & (benchmark_df["horizon_days"].astype(int) == int(horizon_days))
        ]
        if not match.empty:
            row = match.iloc[0]
            cand_lgbm = pd.to_numeric(row.get("test_lgbm_mae_kg"), errors="coerce")
            cand_pers = pd.to_numeric(row.get("test_persistence_mae_kg"), errors="coerce")
            if pd.notna(cand_lgbm) and pd.notna(cand_pers):
                lgbm_mae = float(cand_lgbm)
                persistence_mae = float(cand_pers)
                metrics_source = "benchmark_summary.csv"
            cand_dir = _extract_valid_dir_acc(
                row,
                ("test_lgbm_dir_acc", "test_lgbm_directional_acc", "directional_acc", "dir_acc"),
            )
            if np.isfinite(cand_dir):
                dir_acc = cand_dir

    valid_metrics = bool(np.isfinite(lgbm_mae) and np.isfinite(persistence_mae))
    is_champion = bool(valid_metrics and lgbm_mae < persistence_mae)
    if is_champion:
        active_model_key = "lightgbm"
        active_label = "LightGBM Forecast"
        primary_pred_kg = float(lgbm_pred_kg)
    else:
        active_model_key = "persistence"
        active_label = "Persistence (Steady Price)"
        primary_pred_kg = float(persistence_kg)

    return {
        "active_model_key": active_model_key,
        "active_label": active_label,
        "is_champion": is_champion,
        "valid_metrics": valid_metrics,
        "primary_pred_kg": primary_pred_kg,
        "lgbm_mae": lgbm_mae,
        "persistence_mae": persistence_mae,
        "dir_acc": dir_acc,
        "metrics_source": metrics_source,
    }


def _find_actual_target_outcome(
    series_df: pd.DataFrame,
    target_date: pd.Timestamp | str,
) -> dict[str, Any] | None:
    """Return actual settled open-market price on or nearest after target_date if available."""
    if series_df.empty:
        return None

    target_norm = pd.to_datetime(target_date, errors="coerce")
    if pd.isna(target_norm):
        return None
    target_norm = target_norm.tz_localize(None).normalize()

    work = series_df.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    work["_open"] = pd.to_numeric(work["market_open_flag"], errors="coerce").fillna(0).astype(int)
    work["_modal"] = pd.to_numeric(work["modal_price_kg"], errors="coerce")

    settled = work[
        (work["_open"] == 1)
        & work["_modal"].notna()
        & work["trade_date"].notna()
        & (work["trade_date"] >= target_norm)
    ].sort_values("trade_date")
    if settled.empty:
        return None
    first = settled.iloc[0]
    settled_ts = pd.Timestamp(first["trade_date"]).normalize()
    return {
        "settled_date": settled_ts,
        "actual_modal_kg": float(first["_modal"]),
        "is_exact_date": settled_ts == target_norm,
    }


AUDIT_LOG_COLUMNS: tuple[str, ...] = (
    "logged_at_utc",
    "commodity",
    "mandi",
    "horizon_days",
    "origin_date",
    "target_date",
    "active_model",
    "anchor_price_kg",
    "predicted_price_kg",
    "lgbm_pred_price_kg",
    "lgbm_dir_acc",
)
AUDIT_DEDUP_KEYS: list[str] = ["commodity", "mandi", "horizon_days", "origin_date", "target_date"]


def load_live_forecast_log(log_path: Path | str | None = None) -> pd.DataFrame:
    """Load persistent live prediction audit log if present and non-empty."""
    path = Path(log_path) if log_path is not None else (ARTIFACTS_DIR / "live_forecast_log.csv")
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(AUDIT_LOG_COLUMNS))
    df = pd.read_csv(path)
    for col in AUDIT_LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[list(AUDIT_LOG_COLUMNS)].copy()
    if not df.empty:
        df["commodity"] = df["commodity"].astype(str)
        df["mandi"] = df["mandi"].astype(str)
        df["horizon_days"] = pd.to_numeric(df["horizon_days"], errors="coerce").astype("Int64")
        df["origin_date"] = df["origin_date"].astype(str)
        df["target_date"] = df["target_date"].astype(str)
    return df


def append_live_forecast_log(
    entry: dict[str, Any],
    log_path: Path | str | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Append a structured forecast entry to live_forecast_log.csv, updating duplicate keys."""
    path = Path(log_path) if log_path is not None else (ARTIFACTS_DIR / "live_forecast_log.csv")
    path.parent.mkdir(parents=True, exist_ok=True)

    existing = load_live_forecast_log(path)
    clean_entry = {col: entry.get(col, np.nan) for col in AUDIT_LOG_COLUMNS}
    clean_entry["commodity"] = str(clean_entry["commodity"])
    clean_entry["mandi"] = str(clean_entry["mandi"])
    clean_entry["horizon_days"] = int(clean_entry["horizon_days"])
    clean_entry["origin_date"] = str(clean_entry["origin_date"])
    clean_entry["target_date"] = str(clean_entry["target_date"])

    was_updated = False
    if not existing.empty:
        dup_mask = (
            (existing["commodity"] == clean_entry["commodity"])
            & (existing["mandi"] == clean_entry["mandi"])
            & (existing["horizon_days"] == clean_entry["horizon_days"])
            & (existing["origin_date"] == clean_entry["origin_date"])
            & (existing["target_date"] == clean_entry["target_date"])
        )
        was_updated = bool(dup_mask.any())

    row_df = pd.DataFrame([clean_entry], columns=list(AUDIT_LOG_COLUMNS))
    combined = row_df if existing.empty else pd.concat([existing, row_df], ignore_index=True)
    combined = (
        combined.drop_duplicates(subset=AUDIT_DEDUP_KEYS, keep="last")
        .sort_values(["logged_at_utc", "target_date"], ascending=[False, False])
        .reset_index(drop=True)
    )
    combined.to_csv(path, index=False)
    return combined, was_updated


def score_live_forecast_log(
    log_df: pd.DataFrame,
    featured_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join logged predictions against settled market prices on/nearest after target_date."""
    out_cols = list(AUDIT_LOG_COLUMNS) + [
        "settled_target_date",
        "actual_price_kg",
        "abs_error_kg",
        "status",
    ]
    if log_df.empty:
        return pd.DataFrame(columns=out_cols)

    work_feat = featured_df.copy()
    if not work_feat.empty:
        work_feat["_comm_norm"] = work_feat["commodity_name"].astype(str).str.strip()
        work_feat["_mandi_norm"] = work_feat["mandi_name"].astype(str).str.strip()

    scored_rows: list[dict[str, Any]] = []
    for _, row in log_df.iterrows():
        rec = {col: row.get(col, np.nan) for col in AUDIT_LOG_COLUMNS}
        comm_key = str(row["commodity"]).strip()
        mandi_key = str(row["mandi"]).strip()
        series_match = (
            work_feat[(work_feat["_comm_norm"] == comm_key) & (work_feat["_mandi_norm"] == mandi_key)]
            if not work_feat.empty
            else work_feat
        )
        target_raw = str(row["target_date"]).strip()
        target_dt = pd.to_datetime(target_raw, errors="coerce")
        outcome = _find_actual_target_outcome(series_match, target_dt) if pd.notna(target_dt) else None
        if outcome is not None:
            actual_kg = float(outcome["actual_modal_kg"])
            pred_kg = float(pd.to_numeric(row.get("predicted_price_kg"), errors="coerce"))
            rec["settled_target_date"] = str(outcome["settled_date"].date())
            rec["actual_price_kg"] = round(actual_kg, 2)
            rec["abs_error_kg"] = round(abs(pred_kg - actual_kg), 2) if np.isfinite(pred_kg) else np.nan
            rec["status"] = "Verified"
        else:
            rec["settled_target_date"] = None
            rec["actual_price_kg"] = np.nan
            rec["abs_error_kg"] = np.nan
            rec["status"] = "Pending Target Date"
        scored_rows.append(rec)

    return pd.DataFrame(scored_rows, columns=out_cols)


def delete_live_forecast_rows(
    row_keys: list[tuple[str, str, int, str, str]],
    log_path: Path | str | None = None,
) -> pd.DataFrame:
    """Remove selected (commodity, mandi, horizon_days, origin_date, target_date) rows from the audit log."""
    path = Path(log_path) if log_path is not None else (ARTIFACTS_DIR / "live_forecast_log.csv")
    existing = load_live_forecast_log(path)
    if existing.empty or not row_keys:
        return existing

    normalized_keys = {
        (str(c).strip(), str(m).strip(), int(h), str(o).strip(), str(t).strip())
        for c, m, h, o, t in row_keys
    }
    keep_mask = [
        (
            str(r["commodity"]).strip(),
            str(r["mandi"]).strip(),
            int(r["horizon_days"]),
            str(r["origin_date"]).strip(),
            str(r["target_date"]).strip(),
        )
        not in normalized_keys
        for _, r in existing.iterrows()
    ]
    remaining = existing.loc[keep_mask].reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    remaining.to_csv(path, index=False)
    return remaining


def clear_live_forecast_log(log_path: Path | str | None = None) -> pd.DataFrame:
    """Clear all saved predictions while keeping clean header schema on disk."""
    path = Path(log_path) if log_path is not None else (ARTIFACTS_DIR / "live_forecast_log.csv")
    empty = pd.DataFrame(columns=list(AUDIT_LOG_COLUMNS))
    path.parent.mkdir(parents=True, exist_ok=True)
    empty.to_csv(path, index=False)
    return empty


def _format_audit_ledger_display(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Format Saved Predictions table with concise everyday-English headers and clean missing values."""
    display = scored_df.copy()

    def _fmt_price(val: object, empty_label: str = "Pending") -> str:
        num = pd.to_numeric(val, errors="coerce")
        return f"Rs {float(num):.2f}" if pd.notna(num) and np.isfinite(float(num)) else empty_label

    display["logged_at_utc"] = display["logged_at_utc"].astype(str).str.slice(0, 16).str.replace("T", " ")
    display["anchor_price_kg"] = display["anchor_price_kg"].map(lambda v: _fmt_price(v, "-"))
    display["predicted_price_kg"] = display["predicted_price_kg"].map(lambda v: _fmt_price(v, "-"))
    display["lgbm_pred_price_kg"] = display["lgbm_pred_price_kg"].map(lambda v: _fmt_price(v, "-"))
    display["actual_price_kg"] = display["actual_price_kg"].map(lambda v: _fmt_price(v, "Pending"))
    display["abs_error_kg"] = display["abs_error_kg"].map(lambda v: _fmt_price(v, "Pending"))

    dir_num = pd.to_numeric(display["lgbm_dir_acc"], errors="coerce")
    display["lgbm_dir_acc"] = np.where(
        dir_num.notna(),
        (dir_num * 100.0).round(1).astype(str) + "%",
        "Not recorded",
    )
    display["settled_target_date"] = display["settled_target_date"].fillna("Pending")
    display["active_model"] = (
        display["active_model"]
        .astype(str)
        .replace(
            {
                "AI Trend Model (LightGBM Champion)": "LightGBM",
                "LightGBM Forecast": "LightGBM",
                "Steady-Price Rule (Persistence Baseline-Anchored)": "Steady Price",
                "Persistence (Steady Price)": "Steady Price",
            }
        )
    )
    display["status"] = display["status"].replace({"Verified": "Settled", "Pending Target Date": "Upcoming"})

    return display.rename(
        columns={
            "logged_at_utc": "Saved UTC",
            "commodity": "Commodity",
            "mandi": "Mandi",
            "horizon_days": "Days",
            "origin_date": "Start Date",
            "target_date": "Target Date",
            "active_model": "Model",
            "anchor_price_kg": "Start (Rs/Kg)",
            "predicted_price_kg": "Forecast (Rs/Kg)",
            "lgbm_pred_price_kg": "AI Price (Rs/Kg)",
            "lgbm_dir_acc": "Dir Acc",
            "settled_target_date": "Settled Date",
            "actual_price_kg": "Actual (Rs/Kg)",
            "abs_error_kg": "Miss (Rs/Kg)",
            "status": "Status",
        }
    )


def _build_price_and_forecast_figure(
    series_df: pd.DataFrame,
    origin_date: pd.Timestamp,
    target_date: pd.Timestamp,
    horizon_days: int,
    anchor_kg: float,
    active_pred_kg: float,
    active_label: str,
    lgbm_pred_kg: float,
    persistence_kg: float,
    seasonal_kg: float,
    actual_outcome: dict[str, Any] | None = None,
    anchor_source_date: pd.Timestamp | None = None,
) -> go.Figure:
    eff_anchor_dt = (
        pd.Timestamp(anchor_source_date).normalize()
        if anchor_source_date is not None
        else pd.Timestamp(origin_date).normalize()
    )
    history_start = min(origin_date, eff_anchor_dt) - pd.Timedelta(days=90)
    chart_end = target_date + pd.Timedelta(days=14)
    if actual_outcome is not None:
        chart_end = max(chart_end, actual_outcome["settled_date"] + pd.Timedelta(days=7))

    window = series_df[
        (series_df["trade_date"] >= history_start)
        & (series_df["trade_date"] <= chart_end)
    ].copy()
    open_pts = window[window["market_open_flag"] == 1].sort_values("trade_date")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=open_pts["trade_date"],
            y=open_pts["modal_price_kg"],
            mode="lines+markers",
            name="Actual Market Price",
            line={"color": "#1f77b4", "width": 2.4},
            marker={"size": 4},
            hovertemplate="%{x|%Y-%m-%d}<br>Actual Market Price: Rs %{y:.2f}/Kg<extra></extra>",
        )
    )

    if eff_anchor_dt < origin_date:
        fig.add_trace(
            go.Scatter(
                x=[eff_anchor_dt, origin_date],
                y=[anchor_kg, anchor_kg],
                mode="lines",
                name="Latest Settled Anchor Carry",
                line={"color": "#94a3b8", "width": 1.6, "dash": "dot"},
                hovertemplate="%{x|%Y-%m-%d}<br>Causal Anchor Carry: Rs %{y:.2f}/Kg<extra></extra>",
            )
        )

    # Interpolate daily path from Start Date (t) to Target Date (t + H) for day-by-day hover comparison
    traj_dates = pd.date_range(origin_date, target_date, freq="D")
    traj_prices = np.linspace(float(anchor_kg), float(active_pred_kg), num=len(traj_dates))
    fig.add_trace(
        go.Scatter(
            x=traj_dates,
            y=traj_prices,
            mode="lines",
            name="Forecast Trajectory",
            line={"color": "#16a34a", "width": 2.4, "dash": "dash"},
            hovertemplate="%{x|%Y-%m-%d}<br>Forecast Trajectory: Rs %{y:.2f}/Kg<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[target_date],
            y=[active_pred_kg],
            mode="markers",
            name=f"Forecast Price ({active_label})",
            marker={"color": "#16a34a", "size": 14, "symbol": "star", "line": {"width": 1.2, "color": "#0f5132"}},
            hovertemplate=f"Target: {target_date.date()}<br>Forecast Price: Rs %{{y:.2f}}/Kg<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[target_date],
            y=[lgbm_pred_kg],
            mode="markers",
            name="AI Price Estimate",
            marker={"color": "#0ea5e9", "size": 10, "symbol": "circle"},
            hovertemplate=f"Target: {target_date.date()}<br>AI Price: Rs %{{y:.2f}}/Kg<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[target_date],
            y=[persistence_kg],
            mode="markers",
            name="Steady-Price Baseline",
            marker={"color": "#f97316", "size": 9, "symbol": "square"},
            hovertemplate=f"Target: {target_date.date()}<br>Steady Price: Rs %{{y:.2f}}/Kg<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[target_date],
            y=[seasonal_kg],
            mode="markers",
            name="Same Time Last Year",
            marker={"color": "#9333ea", "size": 9, "symbol": "diamond"},
            hovertemplate=f"Target: {target_date.date()}<br>Same Time Last Year: Rs %{{y:.2f}}/Kg<extra></extra>",
        )
    )

    if actual_outcome is not None:
        settled_dt = actual_outcome["settled_date"]
        actual_kg = float(actual_outcome["actual_modal_kg"])
        actual_name = (
            "Actual Price (Target Date)"
            if actual_outcome["is_exact_date"]
            else f"Actual Price ({settled_dt.date()})"
        )
        fig.add_trace(
            go.Scatter(
                x=[settled_dt],
                y=[actual_kg],
                mode="markers",
                name=actual_name,
                marker={"color": "#dc2626", "size": 13, "symbol": "x", "line": {"width": 2}},
                hovertemplate=f"Settled: {settled_dt.date()}<br>Actual Price: Rs %{{y:.2f}}/Kg<extra></extra>",
            )
        )

    fig.add_vline(x=origin_date, line_width=1.4, line_dash="dot", line_color="#64748b")
    fig.add_annotation(
        x=origin_date,
        y=1.02,
        yref="paper",
        text=f"Start: {origin_date.date()}",
        showarrow=False,
        font={"size": 11, "color": "#475569"},
    )
    fig.add_vline(x=target_date, line_width=1.2, line_dash="dot", line_color="#16a34a")
    fig.add_annotation(
        x=target_date,
        y=1.02,
        yref="paper",
        text=f"Target: {target_date.date()}",
        showarrow=False,
        font={"size": 11, "color": "#15803d"},
    )

    fig.update_layout(
        template="plotly_white",
        title={
            "text": f"Last 90 Days & {horizon_days}-Day Forecast (Target: {target_date.date()})",
            "x": 0.01,
        },
        yaxis_title="Modal Price (Rs/Kg)",
        xaxis_title="Date",
        hovermode="x unified",
        autosize=True,
        height=450,
        margin={"l": 16, "r": 16, "t": 84, "b": 16},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.06, "xanchor": "left", "x": 0.0},
    )
    return fig


def _build_shap_drivers_figure(explanation_drivers: tuple[Any, ...]) -> go.Figure:
    ordered = list(reversed(explanation_drivers))
    labels = [_plain_feature_name(d.feature, d.label) for d in ordered]
    impacts = [float(d.impact_kg) for d in ordered]
    values = [float(d.feature_value) for d in ordered]
    colors = ["#16a34a" if val >= 0 else "#dc2626" for val in impacts]

    fig = go.Figure(
        go.Bar(
            x=impacts,
            y=labels,
            orientation="h",
            marker_color=colors,
            customdata=values,
            hovertemplate="%{y}<br>Price Push: %{x:+.2f} Rs/Kg<br>Signal Value: %{customdata:.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.2, line_color="#475569")
    fig.update_layout(
        template="plotly_white",
        title={"text": "What Is Moving the Price (Rs/Kg Push Above or Below Average)", "x": 0.01},
        xaxis_title="Price Push (Rs/Kg)",
        yaxis_title="",
        autosize=True,
        height=max(320, 48 * len(ordered) + 110),
        margin={"l": 16, "r": 16, "t": 54, "b": 16},
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Agri-Commodity Price Forecaster",
        layout="wide",
    )
    st.title("Agri-Commodity Price & Supply Risk Forecaster")
    st.caption(
        "Weekly price outlook for Turmeric and Tur Dal mandis driven strictly by historical Agmarknet mandi "
        "prices (Rs/Kg), arrival volumes, calendar seasonality, and cross-mandi spreads "
        "(not external weather forecasts or macro inflation feeds)."
    )

    featured_df, is_demo_data = _load_featured_dataset()
    open_all = featured_df[
        (featured_df["market_open_flag"] == 1) & featured_df["modal_price_kg"].notna()
    ]
    global_max_date = (
        pd.to_datetime(open_all["trade_date"]).max().strftime("%Y-%m-%d")
        if not open_all.empty
        else "Not recorded"
    )

    with st.sidebar:
        st.header("Choose Market")
        commodity = st.selectbox("Commodity", options=list(ACTIVE_COMMODITY_MANDIS.keys()))
        mandi = st.selectbox("Mandi", options=list(ACTIVE_COMMODITY_MANDIS[commodity]))
        horizon_days = st.selectbox("Days Ahead", options=list(FORECAST_HORIZONS_DAYS))

    series_df = featured_df[
        (featured_df["commodity_name"] == commodity)
        & (featured_df["mandi_name"] == mandi)
    ].sort_values("trade_date").reset_index(drop=True)

    open_origins = series_df[
        (series_df["market_open_flag"] == 1) & series_df["anchor_modal_kg"].notna()
    ].copy()
    if open_origins.empty:
        st.error(f"No open-market records found for {commodity} at {mandi}.")
        return

    bundle, report, is_demo_model = _load_or_train_demo_bundle(
        commodity=commodity,
        mandi=mandi,
        horizon_days=int(horizon_days),
        is_demo_data=is_demo_data,
    )

    if is_demo_data or is_demo_model:
        st.warning(
            "**SYNTHETIC DEMO MODE:** Trained historical data files were not found, so sample synthetic prices "
            "are displayed below to preview the forecast charts and driver breakdown."
        )
    else:
        st.success(f"Loaded verified public Agmarknet artifact for **{commodity} — {mandi} ({horizon_days}d)**.")

    available_dates = sorted({d.date() for d in open_origins["trade_date"]})
    min_start_date = available_dates[0]
    latest_settled_date = available_dates[-1]
    max_future_date = max(date.today(), latest_settled_date) + timedelta(days=365)

    with st.sidebar:
        selected_date = st.date_input(
            "Start Date",
            value=latest_settled_date,
            min_value=min_start_date,
            max_value=max_future_date,
            key="forecast_start_date",
        )
        origin_info = resolve_origin_forecast_row(
            series_df=series_df,
            open_origins=open_origins,
            selected_start_date=selected_date,
            horizon_days=int(horizon_days),
        )
        origin_ts = origin_info["selected_date"]
        target_ts = origin_info["target_date"]
        anchor_source_ts = origin_info["settled_anchor_date"]
        used_fallback_anchor = bool(origin_info["used_fallback_anchor"])

        st.markdown(
            f"<div style='white-space: nowrap;'><strong>Target Date:</strong> "
            f"<code>{target_ts.date()}</code> (+{int(horizon_days)}d)</div>",
            unsafe_allow_html=True,
        )

        st.divider()
        st.subheader("Market Data Freshness")
        st.info(
            f"**Latest Settled Dataset Date:** `{global_max_date}`\n\n"
            f"**Selected Market Latest Open Session:** `{latest_settled_date}`\n\n"
            "Forecasts anchor strictly on settled auction records before your chosen Start Date and use only "
            "mandi prices, arrivals, seasonality, and spreads."
        )
        if st.button("Refresh Live Agmarknet Data", use_container_width=True):
            with st.spinner("Checking for new settled mandi prices..."):
                try:
                    refresh_info = refresh_incremental_ceda_data()
                    st.cache_data.clear()
                    if refresh_info.get("updated"):
                        st.success(
                            f"Synced {refresh_info['fetched_clean_rows']} rows; latest date is now {refresh_info['max_date']}."
                        )
                        st.rerun()
                    else:
                        st.info(f"Already up to date through `{refresh_info.get('max_date') or global_max_date}`.")
                except (ValueError, RuntimeError, requests.RequestException) as exc:
                    st.warning(f"Live data refresh skipped: {exc}")

    origin_row = origin_info["origin_row"]

    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    target_mode = str(bundle.get("target_mode", "log_return"))
    feature_cols = list(bundle.get("feature_columns", FEATURE_COLUMNS))
    x_row = preprocessor.transform(origin_row[feature_cols])
    pred_target = float(model.predict(x_row)[0])
    anchor_kg = float(origin_row["anchor_modal_kg"].iloc[0])
    lgbm_pred_kg = float(implied_price_from_target(anchor_kg, pred_target, target_mode=target_mode))
    lgbm_delta_pct = ((lgbm_pred_kg / anchor_kg) - 1.0) * 100.0 if anchor_kg > 0 else 0.0

    persistence_kg = float(predict_persistence(origin_row).iloc[0])
    seasonal_kg = float(predict_seasonal_naive(origin_row, series_df, horizon_days=int(horizon_days)).iloc[0])

    benchmark_df = _load_benchmark_summary()
    route = _select_best_model_route(
        commodity=commodity,
        mandi=mandi,
        horizon_days=int(horizon_days),
        benchmark_df=benchmark_df,
        report=report,
        lgbm_pred_kg=lgbm_pred_kg,
        persistence_kg=persistence_kg,
    )
    active_pred_kg = float(route["primary_pred_kg"])
    active_delta_pct = ((active_pred_kg / anchor_kg) - 1.0) * 100.0 if anchor_kg > 0 else 0.0
    dir_acc = float(route["dir_acc"])
    dir_acc_text = f"{dir_acc * 100.0:.1f}%" if np.isfinite(dir_acc) else "Not recorded"
    lgbm_direction = "UP" if lgbm_pred_kg >= anchor_kg else "DOWN"

    actual_outcome = _find_actual_target_outcome(series_df, target_ts)

    with st.container(border=True):
        if route["is_champion"]:
            st.markdown(
                f"**Active Method: {route['active_label']}**  \n"
                f"**Forecast Window:** `{origin_ts.date()}` to **`{target_ts.date()}`** ({horizon_days} days ahead)  \n"
                f"**Why Selected:** Past unseen tests show the AI forecast had smaller misses than keeping the price steady "
                f"(Average Miss `Rs {route['lgbm_mae']:.2f}/Kg` vs Steady Price `Rs {route['persistence_mae']:.2f}/Kg`).  \n"
                f"**Direction Accuracy:** `{dir_acc_text}` (AI points **{lgbm_direction}** toward `Rs {lgbm_pred_kg:.2f}/Kg`, `{lgbm_delta_pct:+.2f}%`)."
            )
        else:
            mae_cmp = (
                f"Steady Price `Rs {route['persistence_mae']:.2f}/Kg` vs AI `Rs {route['lgbm_mae']:.2f}/Kg`"
                if route["valid_metrics"]
                else "past test misses unavailable"
            )
            st.markdown(
                f"**Active Method: {route['active_label']}**  \n"
                f"**Forecast Window:** `{origin_ts.date()}` to **`{target_ts.date()}`** ({horizon_days} days ahead)  \n"
                f"**Why Selected:** Keeping today's price steady was more accurate on unseen past dates ({mae_cmp}), "
                f"preventing overreaction when sudden weather or policy headlines move this market.  \n"
                f"**AI Price Reference:** `Rs {lgbm_pred_kg:.2f}/Kg` ({lgbm_direction}, `{lgbm_delta_pct:+.2f}%`) | "
                f"**Direction Accuracy:** `{dir_acc_text}`."
            )
        if used_fallback_anchor:
            st.info(
                f"**Future / Unsettled Date Notice:** Live settled auction data for **{commodity} — {mandi}** runs "
                f"through `{anchor_source_ts.date()}` (dataset max: `{global_max_date}`). Because `{origin_ts.date()}` "
                f"has no settled record yet, this outlook causally anchors on `{anchor_source_ts.date()}` rather than "
                "using unverified or simulated future prices."
            )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Starting Price",
        f"Rs {anchor_kg:.2f}/Kg",
        help="Latest settled closing price known before Start Date.",
    )
    c2.metric(
        "Forecast Price",
        f"Rs {active_pred_kg:.2f}/Kg",
        f"{active_delta_pct:+.2f}% (Target {target_ts.date()})",
    )
    c3.metric(
        "Direction Accuracy",
        dir_acc_text,
        f"AI {lgbm_direction} -> Rs {lgbm_pred_kg:.2f}/Kg",
    )
    c4.metric(
        "Average Price Miss",
        f"Rs {route['lgbm_mae']:.2f} vs {route['persistence_mae']:.2f}/Kg",
        "AI vs Steady Price",
        delta_color="off",
    )
    st.caption(
        "**Direction Accuracy** measures how often the AI's Up/Down call matched real price moves on past unseen dates."
    )

    with st.container(border=True):
        st.markdown("**What Happened on the Target Date**")
        if actual_outcome is not None:
            actual_kg = float(actual_outcome["actual_modal_kg"])
            settled_dt = actual_outcome["settled_date"]
            active_err_signed = active_pred_kg - actual_kg
            lgbm_err_abs = abs(lgbm_pred_kg - actual_kg)
            pers_err_abs = abs(persistence_kg - actual_kg)
            date_note = (
                f"Settled {settled_dt.date()}"
                if actual_outcome["is_exact_date"]
                else f"Next open day {settled_dt.date()}"
            )
            v1, v2, v3 = st.columns(3)
            v1.metric(
                f"Actual Price ({date_note})",
                f"Rs {actual_kg:.2f}/Kg",
            )
            v2.metric(
                "Forecast Miss",
                f"{active_err_signed:+.2f} Rs/Kg",
                f"Off by Rs {abs(active_err_signed):.2f}/Kg",
                delta_color="off",
            )
            v3.metric(
                "AI Miss vs Steady Miss",
                f"Rs {lgbm_err_abs:.2f} vs {pers_err_abs:.2f}/Kg",
                "AI Was Closer" if lgbm_err_abs < pers_err_abs else "Steady Price Closer",
                delta_color="off",
            )
        else:
            st.info(
                f"Target Date `{target_ts.date()}` is after the latest market data (`{global_max_date}`). "
                "Actual price and forecast miss will fill in automatically once that market day settles."
            )

        st.divider()
        if st.button("Save Forecast to Saved Predictions"):
            log_entry = {
                "logged_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "commodity": commodity,
                "mandi": mandi,
                "horizon_days": int(horizon_days),
                "origin_date": str(origin_ts.date()),
                "target_date": str(target_ts.date()),
                "active_model": route["active_label"],
                "anchor_price_kg": round(anchor_kg, 2),
                "predicted_price_kg": round(active_pred_kg, 2),
                "lgbm_pred_price_kg": round(lgbm_pred_kg, 2),
                "lgbm_dir_acc": round(dir_acc, 4) if np.isfinite(dir_acc) else np.nan,
            }
            _, was_updated = append_live_forecast_log(log_entry)
            verb = "Updated existing entry" if was_updated else "Saved new forecast"
            st.success(
                f"{verb} in **Saved Predictions** for **{commodity} — {mandi} ({horizon_days}d)** "
                f"(`{origin_ts.date()}` -> `{target_ts.date()}`)."
            )

    test_m = report["test_metrics"]
    tab_forecast, tab_shap, tab_audit = st.tabs(
        [
            "Price & Chart",
            "Why Price Moves",
            "Data & Fairness Check",
        ]
    )

    with tab_forecast:
        price_fig = _build_price_and_forecast_figure(
            series_df=series_df,
            origin_date=origin_ts,
            target_date=target_ts,
            horizon_days=int(horizon_days),
            anchor_kg=anchor_kg,
            active_pred_kg=active_pred_kg,
            active_label="AI" if route["is_champion"] else "Steady Price",
            lgbm_pred_kg=lgbm_pred_kg,
            persistence_kg=persistence_kg,
            seasonal_kg=seasonal_kg,
            actual_outcome=actual_outcome,
            anchor_source_date=anchor_source_ts,
        )
        st.plotly_chart(price_fig, use_container_width=True)

        with st.expander("Advanced Model Details (Optional)", expanded=False):
            bench_df = pd.DataFrame(
                [
                    {"Model": "AI Trend (LightGBM)", **test_m["lightgbm"]},
                    {"Model": "Steady Price (Persistence)", **test_m["persistence"]},
                    {"Model": "Same Time Last Year (Seasonal)", **test_m["seasonal_naive"]},
                ]
            ).rename(
                columns={
                    "mae_kg": "Avg Miss (Rs/Kg)",
                    "rmse_kg": "Shock Miss (RMSE)",
                    "mape_pct": "Miss %",
                    "dir_acc": "Direction Acc",
                    "n_obs": "Days Tested",
                }
            )
            st.subheader("Past Performance on Unseen Dates")
            st.dataframe(bench_df, use_container_width=True, hide_index=True)

    with tab_shap:
        explanation = explain_forecast(
            model=model,
            x_row_transformed=x_row,
            anchor_modal_kg=anchor_kg,
            top_k=6,
            target_mode=target_mode,
        )
        if not route["is_champion"]:
            st.caption(
                "Note: Keeping the Steady Price active is recommended here; "
                "the chart below shows what pushed the AI estimate up or down."
            )
        st.plotly_chart(_build_shap_drivers_figure(explanation.drivers), use_container_width=True)
        st.subheader("Top Reasons Behind Today's AI Price Move")
        for drv in explanation.drivers:
            plain_lbl = _plain_feature_name(drv.feature, drv.label)
            hi_lo = get_high_low_note(drv.feature)
            sign = "+" if drv.impact_kg >= 0 else "-"
            st.write(f"- **{sign}Rs {abs(drv.impact_kg):.2f}/Kg** — {plain_lbl}  \n  *High vs. Low:* {hi_lo}")

        sample_x = preprocessor.transform(open_origins[feature_cols].tail(120))
        global_df = compute_global_shap(model=model, x_transformed=sample_x).head(10).copy()
        global_df["Signal"] = [
            _plain_feature_name(str(f), str(lbl))
            for f, lbl in zip(global_df["feature"], global_df["label"], strict=True)
        ]
        global_df["What High vs. Low Means"] = [get_high_low_note(str(f)) for f in global_df["feature"]]
        global_display = global_df[
            ["Signal", "mean_abs_shap", "mean_signed_shap", "What High vs. Low Means"]
        ].rename(
            columns={
                "mean_abs_shap": "Average Strength",
                "mean_signed_shap": "Typical Push (+Up / -Down)",
            }
        )
        st.subheader("Top Signals Overall (Recent Open Days)")
        st.dataframe(global_display, use_container_width=True, hide_index=True)

    with tab_audit:
        st.write(
            "Every forecast only sees settled mandi prices and crop arrivals recorded **before** your chosen Start Date, "
            "and past model accuracy is measured strictly on chronological future dates withheld from training."
        )
        with st.expander("Advanced Model Details (Optional)", expanded=False):
            st.markdown(
                f"- **Validation Split Starts:** `{report['val_start']}`\n"
                f"- **Unseen Test Split Starts:** `{report['test_start']}`\n"
                f"- **Refit Before Final Test:** `{report['refit_on_val_before_test']}`\n"
                f"- **Mandi Open on Start Date:** `{'Yes' if not used_fallback_anchor else f'No (anchored on {anchor_source_ts.date()})'}`"
            )
            st.subheader("Market Signals Seen Before Start Date")
            snapshot_df = build_feature_snapshot_table(origin_row, feature_cols)
            st.dataframe(snapshot_df, use_container_width=True, hide_index=True)

    with st.container(border=True):
        st.subheader("Saved Predictions")
        raw_log_df = load_live_forecast_log()
        if raw_log_df.empty:
            st.info(
                "No forecasts saved yet. Click **Save Forecast to Saved Predictions** above to store an outlook "
                "and check it automatically once actual prices arrive."
            )
        else:
            scored_log_df = score_live_forecast_log(raw_log_df, featured_df)
            verified_mask = scored_log_df["status"] == "Verified"
            n_verified = int(verified_mask.sum())
            n_pending = int((~verified_mask).sum())
            mean_abs_err = (
                f"Rs {scored_log_df.loc[verified_mask, 'abs_error_kg'].mean():.2f}/Kg"
                if n_verified > 0
                else "Pending"
            )
            l1, l2, l3, l4 = st.columns(4)
            l1.metric("Saved Forecasts", len(scored_log_df))
            l2.metric("Settled", n_verified)
            l3.metric("Upcoming", n_pending)
            l4.metric("Average Verified Miss", mean_abs_err)
            st.dataframe(_format_audit_ledger_display(scored_log_df), use_container_width=True, hide_index=True)

            key_by_label: dict[str, tuple[str, str, int, str, str]] = {}
            for _, lr in scored_log_df.iterrows():
                key = (
                    str(lr["commodity"]).strip(),
                    str(lr["mandi"]).strip(),
                    int(lr["horizon_days"]),
                    str(lr["origin_date"]).strip(),
                    str(lr["target_date"]).strip(),
                )
                label = f"{key[0]} | {key[1]} ({key[2]}d) | {key[3]} -> {key[4]}"
                key_by_label[label] = key

            selected_to_delete = st.multiselect(
                "Remove Saved Predictions",
                options=list(key_by_label.keys()),
                placeholder="Select one or more rows to delete...",
            )
            d1, d2 = st.columns(2)
            with d1:
                if st.button(
                    "Delete Selected",
                    disabled=len(selected_to_delete) == 0,
                    use_container_width=True,
                ):
                    delete_live_forecast_rows([key_by_label[lbl] for lbl in selected_to_delete])
                    st.rerun()
            with d2:
                if st.button("Clear All Saved", use_container_width=True):
                    clear_live_forecast_log()
                    st.rerun()


if __name__ == "__main__":
    main()
