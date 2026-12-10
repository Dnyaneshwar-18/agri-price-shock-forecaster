"""Lightweight public Streamlit app (v1_public) for Streamlit Cloud.

Public-only edition — uses Agmarknet price/arrival artifacts or a clearly badged
synthetic demo dataset when trained artifacts are not yet present.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
from v1_public.src.explain import compute_global_shap, explain_forecast
from v1_public.src.features import (
    FEATURE_COLUMNS,
    build_features,
    implied_price_from_log_return,
)
from v1_public.src.train import train_single_series


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def _artifact_paths(commodity: str, mandi: str, horizon_days: int) -> tuple[Path, Path]:
    stem = f"{_slugify(commodity)}_{_slugify(mandi)}_{horizon_days}d"
    return ARTIFACTS_DIR / f"{stem}.joblib", ARTIFACTS_DIR / f"{stem}_metrics.json"


def _build_synthetic_demo_clean_df(days: int = 480) -> pd.DataFrame:
    """Generate deterministic synthetic mandi series strictly for fallback demo previews."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    base_map = {
        ("Turmeric", "Sangli"): 142.0,
        ("Turmeric", "Nizamabad"): 138.0,
        ("Turmeric", "Erode"): 145.0,
        ("Turmeric", "Vashi APMC"): 158.0,
        ("Tur Dal", "Kalaburagi"): 104.0,
        ("Tur Dal", "Latur"): 102.0,
        ("Tur Dal", "Vashi APMC"): 114.0,
    }
    rows: list[dict[str, Any]] = []
    for dt in dates:
        if dt.day_of_week == 6:
            continue
        step = (dt - dates[0]).days
        seasonal = np.sin(2.0 * np.pi * step / 365.25)
        for (commodity, mandi), base_p in base_map.items():
            amp = 8.0 if commodity == "Turmeric" else 6.0
            modal = base_p + amp * seasonal + 0.015 * step + float(rng.normal(0.0, 0.9))
            arr = 95.0 + 20.0 * np.cos(2.0 * np.pi * step / 45.0) + float(rng.normal(0.0, 6.0))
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
def _load_featured_dataset() -> tuple[pd.DataFrame, bool]:
    """Load real processed public parquet if available, else deterministic synthetic demo data."""
    parquet_path = PROCESSED_DATA_DIR / "public_featured.parquet"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
        return df, False

    demo_clean = _build_synthetic_demo_clean_df(days=480)
    demo_featured = build_features(align_daily_calendar(demo_clean), horizons=FORECAST_HORIZONS_DAYS)
    return demo_featured, True


@st.cache_resource(show_spinner="Preparing forecast model...")
def _load_or_train_demo_bundle(
    commodity: str,
    mandi: str,
    horizon_days: int,
    is_demo_data: bool,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Load pre-trained v1_public artifact, or train an isolated synthetic demo model."""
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


def _plot_price_and_forecast(
    series_df: pd.DataFrame,
    origin_date: pd.Timestamp,
    horizon_days: int,
    pred_kg: float,
    persistence_kg: float,
    seasonal_kg: float,
) -> plt.Figure:
    window = series_df[
        (series_df["trade_date"] <= origin_date)
        & (series_df["trade_date"] >= origin_date - pd.Timedelta(days=90))
    ].copy()
    open_pts = window[window["market_open_flag"] == 1]

    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.plot(
        open_pts["trade_date"],
        open_pts["modal_price_kg"],
        color="#1f77b4",
        linewidth=2.0,
        label="Actual Modal Price (Open Days)",
    )
    target_dt = origin_date + pd.Timedelta(days=horizon_days)
    ax.scatter([target_dt], [pred_kg], color="#2ca02c", s=90, zorder=5, label=f"LightGBM {horizon_days}d Forecast")
    ax.scatter([target_dt], [persistence_kg], color="#ff7f0e", marker="s", s=65, zorder=4, label="Persistence")
    ax.scatter([target_dt], [seasonal_kg], color="#9467bd", marker="^", s=65, zorder=4, label="Seasonal Naive")
    ax.axvline(origin_date, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_ylabel("Modal Price (Rs/Kg)")
    ax.set_title(f"90-Day Price History & {horizon_days}-Day Ahead Forecast")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _plot_shap_drivers(explanation_drivers: tuple[Any, ...]) -> plt.Figure:
    labels = [d.label for d in reversed(explanation_drivers)]
    impacts = [d.impact_kg for d in reversed(explanation_drivers)]
    colors = ["#2ca02c" if val >= 0 else "#d62728" for val in impacts]

    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.barh(labels, impacts, color=colors)
    ax.axvline(0.0, color="#444444", linewidth=1.0)
    ax.set_xlabel("SHAP Contribution (Rs/Kg vs Model Baseline)")
    ax.set_title("Top Causal Feature Drivers for Selected Forecast")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Agri-Commodity Price & Supply Risk Forecaster (v1_public)",
        layout="wide",
    )
    st.title("Agri-Commodity Price & Supply Risk Forecaster (`v1_public`)")
    st.caption(
        "Public portfolio edition trained strictly on Agmarknet daily prices (Rs/Kg) and arrivals "
        "with causal .shift(1) features, purged chronological splits, and SHAP explanations."
    )

    featured_df, is_demo_data = _load_featured_dataset()

    with st.sidebar:
        st.header("Forecast Controls")
        commodity = st.selectbox("Commodity", options=list(ACTIVE_COMMODITY_MANDIS.keys()))
        mandi = st.selectbox("Mandi Hub", options=list(ACTIVE_COMMODITY_MANDIS[commodity]))
        horizon_days = st.selectbox("Forecast Horizon (Days)", options=list(FORECAST_HORIZONS_DAYS))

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
            "**SYNTHETIC DEMO MODE:** Pre-trained real Agmarknet artifacts were not found in "
            "`v1_public/artifacts/` & `v1_public/data/processed/`. Displaying clearly labeled **synthetic "
            "demo data** to demonstrate the full causal pipeline, baseline comparison, and SHAP UI."
        )
    else:
        st.success(f"Loaded verified public Agmarknet artifact for **{commodity} — {mandi} ({horizon_days}d)**.")

    available_dates = [d.date() for d in open_origins["trade_date"]]
    with st.sidebar:
        selected_date = st.selectbox(
            "Forecast Origin Date (t)",
            options=available_dates,
            index=len(available_dates) - 1,
        )

    origin_ts = pd.Timestamp(selected_date).normalize()
    origin_row = open_origins[open_origins["trade_date"] == origin_ts].iloc[[0]]

    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    x_row = preprocessor.transform(origin_row[list(FEATURE_COLUMNS)])
    pred_log_ret = float(model.predict(x_row)[0])
    anchor_kg = float(origin_row["anchor_modal_kg"].iloc[0])
    pred_kg = float(implied_price_from_log_return(anchor_kg, pred_log_ret))
    delta_pct = ((pred_kg / anchor_kg) - 1.0) * 100.0

    persistence_kg = float(predict_persistence(origin_row).iloc[0])
    seasonal_kg = float(predict_seasonal_naive(origin_row, series_df, horizon_days=int(horizon_days)).iloc[0])

    test_m = report["test_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Causal Anchor (<= t-1)", f"Rs {anchor_kg:.2f}/Kg")
    c2.metric(f"{horizon_days}d LightGBM Forecast", f"Rs {pred_kg:.2f}/Kg", f"{delta_pct:+.2f}%")
    c3.metric("Test MAE (LightGBM)", f"Rs {test_m['lightgbm']['mae_kg']:.2f}/Kg")
    c4.metric(
        "Test MAE (Persistence / Seasonal)",
        f"Rs {test_m['persistence']['mae_kg']:.2f} / {test_m['seasonal_naive']['mae_kg']:.2f}",
    )

    tab_forecast, tab_shap, tab_audit = st.tabs(
        ["Price Trajectory & Benchmarks", "SHAP Plain-English Drivers", "Anti-Leakage & Split Audit"]
    )

    with tab_forecast:
        st.pyplot(
            _plot_price_and_forecast(
                series_df=series_df,
                origin_date=origin_ts,
                horizon_days=int(horizon_days),
                pred_kg=pred_kg,
                persistence_kg=persistence_kg,
                seasonal_kg=seasonal_kg,
            )
        )
        bench_df = pd.DataFrame(
            [
                {"Model": "LightGBM (v1_public)", **test_m["lightgbm"]},
                {"Model": "Persistence Baseline", **test_m["persistence"]},
                {"Model": "Seasonal Naive (d_ref <= t+H-364)", **test_m["seasonal_naive"]},
            ]
        )
        st.subheader("Held-Out Test Benchmark Table")
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    with tab_shap:
        explanation = explain_forecast(model=model, x_row_transformed=x_row, anchor_modal_kg=anchor_kg, top_k=6)
        st.pyplot(_plot_shap_drivers(explanation.drivers))
        st.subheader("Plain-English Reason Codes")
        for drv in explanation.drivers:
            st.write(f"- **{drv.summary_text}** (feature value: `{drv.feature_value:.4f}`)")

        sample_x = preprocessor.transform(open_origins[list(FEATURE_COLUMNS)].tail(120))
        global_df = compute_global_shap(model=model, x_transformed=sample_x).head(10)
        st.subheader("Global Top-10 SHAP Drivers (Recent Open Days)")
        st.dataframe(global_df, use_container_width=True, hide_index=True)

    with tab_audit:
        st.markdown(
            f"- **Validation Start:** `{report['val_start']}` | **Test Start:** `{report['test_start']}`\n"
            f"- **Refit on Val Before Test:** `{report['refit_on_val_before_test']}`\n"
            f"- **Origin Market Open Flag:** `{int(origin_row['market_open_flag'].iloc[0])}`"
        )
        st.subheader("Causal .shift(1) Feature Snapshot at Origin Date")
        st.dataframe(origin_row[list(FEATURE_COLUMNS)].T.rename(columns={origin_row.index[0]: "value"}))


if __name__ == "__main__":
    main()
