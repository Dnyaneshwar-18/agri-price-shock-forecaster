"""End-to-end public pipeline runner for v1_public.

Executes:
  ingest_agmarknet -> align_daily_calendar -> build_features
  -> purged chronological training (train_single_series) across viable active pairs
  -> saves artifacts & prints Validation and Held-Out Test benchmark tables.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from v1_public.config import (
    ACTIVE_COMMODITY_MANDIS,
    ARTIFACTS_DIR,
    FORECAST_HORIZONS_DAYS,
    PROCESSED_DATA_DIR,
)
from v1_public.src.calendar_align import align_daily_calendar
from v1_public.src.features import TARGET_MODES, build_features
from v1_public.src.ingest_agmarknet import (
    ingest_agmarknet,
    save_processed_ingestion,
    write_to_postgres,
)
from v1_public.src.train import train_single_series

logger = logging.getLogger(__name__)


def resolve_split_dates(
    series_df: pd.DataFrame,
    horizon_days: int = 7,
    train_start: str | None = None,
    val_start: str | None = None,
    test_start: str | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Use explicit date cutoffs or compute deterministic chronological 70/15/15 boundaries."""
    if val_start is not None and test_start is not None:
        val_ts = pd.Timestamp(val_start).normalize()
        test_ts = pd.Timestamp(test_start).normalize()
        if val_ts >= test_ts:
            raise ValueError(f"val_start ({val_ts.date()}) must precede test_start ({test_ts.date()}).")
        return val_ts, test_ts

    target_col = f"target_log_ret_{horizon_days}d"
    valid_mask = series_df["market_open_flag"] == 1
    if train_start is not None:
        valid_mask &= pd.to_datetime(series_df["trade_date"]).dt.normalize() >= pd.Timestamp(train_start).normalize()
    if target_col in series_df.columns:
        valid_mask &= series_df[target_col].notna() & series_df["anchor_modal_kg"].notna()

    open_dates = sorted(
        pd.to_datetime(series_df.loc[valid_mask, "trade_date"])
        .dt.normalize()
        .unique()
    )
    if len(open_dates) < 30:
        raise ValueError(f"Insufficient valid target dates ({len(open_dates)}) to infer split cutoffs.")

    auto_val = pd.Timestamp(open_dates[int(0.70 * len(open_dates))]).normalize()
    auto_test = pd.Timestamp(open_dates[int(0.85 * len(open_dates))]).normalize()
    resolved_val = pd.Timestamp(val_start).normalize() if val_start is not None else auto_val
    resolved_test = pd.Timestamp(test_start).normalize() if test_start is not None else auto_test
    if resolved_val >= resolved_test:
        raise ValueError(
            f"Resolved split cutoffs invalid: val_start={resolved_val.date()} >= test_start={resolved_test.date()}."
        )
    return resolved_val, resolved_test


def _format_comparison_rows(results: list, split_key: str) -> pd.DataFrame:
    rows: list[dict] = []
    for res in results:
        metrics_map = res.val_metrics if split_key == "val" else res.test_metrics
        for model_name in ("lightgbm", "persistence", "seasonal_naive"):
            m = metrics_map[model_name]
            rows.append(
                {
                    "commodity": res.commodity_name,
                    "mandi": res.mandi_name,
                    "horizon_d": res.horizon_days,
                    "model": model_name,
                    "mae_kg": m["mae_kg"],
                    "rmse_kg": m["rmse_kg"],
                    "mape_pct": m["mape_pct"],
                    "dir_acc": m["directional_acc"],
                    "n_obs": m["n_obs"],
                }
            )
    return pd.DataFrame(rows)


def run_pipeline(
    mode: str = "csv",
    csv_dir: Path | str | None = None,
    price_unit: str = "quintal",
    train_start: str | None = None,
    val_start: str | None = None,
    test_start: str | None = None,
    horizons: tuple[int, ...] = FORECAST_HORIZONS_DAYS,
    min_train_days: int = 90,
    refit_on_val_before_test: bool = False,
    write_db: bool = False,
    processed_dir: Path | str = PROCESSED_DATA_DIR,
    output_dir: Path | str = ARTIFACTS_DIR,
    benchmark_name: str = "benchmark_summary.csv",
    target_mode: str = "log_return",
) -> dict[str, pd.DataFrame]:
    """Execute full public pipeline and return summary DataFrames."""
    ingestion = ingest_agmarknet(mode=mode, csv_dir=csv_dir, price_unit=price_unit)
    if ingestion.clean_df.empty:
        raise RuntimeError("No clean Agmarknet records available after ingestion.")

    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    save_processed_ingestion(ingestion, processed_dir=proc_path)
    if write_db:
        write_to_postgres(ingestion)

    aligned_df = align_daily_calendar(ingestion.clean_df)
    featured_df = build_features(aligned_df, horizons=horizons)
    featured_file = proc_path / "public_featured.parquet"
    featured_df.to_parquet(featured_file, index=False)
    logger.info("Saved causal featured table (%d rows) -> %s", len(featured_df), featured_file)

    viability_lookup = {
        (str(r["commodity_name"]), str(r["mandi_name"])): bool(r["is_viable"])
        for _, r in ingestion.viability_df.iterrows()
    }

    trained_results = []
    split_records: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for commodity, mandis in ACTIVE_COMMODITY_MANDIS.items():
        for mandi in mandis:
            if not viability_lookup.get((commodity, mandi), False):
                logger.warning("Skipping (%s, %s): failed 15%% open-day viability gate.", commodity, mandi)
                continue
            series_df = featured_df[
                (featured_df["commodity_name"] == commodity)
                & (featured_df["mandi_name"] == mandi)
            ]
            for horizon in horizons:
                try:
                    val_ts, test_ts = resolve_split_dates(
                        series_df,
                        horizon_days=horizon,
                        train_start=train_start,
                        val_start=val_start,
                        test_start=test_start,
                    )
                    logger.info(
                        "Training (%s, %s, %dd) | train_start=%s | val_start=%s | test_start=%s | refit_on_val_before_test=%s",
                        commodity,
                        mandi,
                        horizon,
                        train_start or "earliest",
                        val_ts.date(),
                        test_ts.date(),
                        refit_on_val_before_test,
                    )
                    res = train_single_series(
                        featured_df=featured_df,
                        commodity_name=commodity,
                        mandi_name=mandi,
                        horizon_days=horizon,
                        val_start=val_ts,
                        test_start=test_ts,
                        train_start=train_start,
                        refit_on_val_before_test=refit_on_val_before_test,
                        min_train_days=min_train_days,
                        output_dir=output_dir,
                        target_mode=target_mode,
                    )
                except ValueError as exc:
                    logger.warning("Skipping (%s, %s, %dd): %s", commodity, mandi, horizon, exc)
                    continue
                trained_results.append(res)
                split_records.append((val_ts, test_ts))

    if not trained_results:
        raise RuntimeError("No viable active (commodity, mandi) series were trained.")

    val_table = _format_comparison_rows(trained_results, split_key="val")
    test_table = _format_comparison_rows(trained_results, split_key="test")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_rows = [
        {
            "commodity": r.commodity_name,
            "mandi": r.mandi_name,
            "horizon_days": r.horizon_days,
            "target_mode": r.target_mode,
            "train_start": r.train_start or "earliest",
            "val_start": str(val_ts.date()),
            "test_start": str(test_ts.date()),
            "refit_on_val_before_test": r.refit_on_val_before_test,
            "val_lgbm_mae_kg": r.val_metrics["lightgbm"]["mae_kg"],
            "val_persistence_mae_kg": r.val_metrics["persistence"]["mae_kg"],
            "val_seasonal_naive_mae_kg": r.val_metrics["seasonal_naive"]["mae_kg"],
            "test_lgbm_mae_kg": r.test_metrics["lightgbm"]["mae_kg"],
            "test_persistence_mae_kg": r.test_metrics["persistence"]["mae_kg"],
            "test_seasonal_naive_mae_kg": r.test_metrics["seasonal_naive"]["mae_kg"],
        }
        for r, (val_ts, test_ts) in zip(trained_results, split_records, strict=True)
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_file = out_path / benchmark_name
    summary_df.to_csv(summary_file, index=False)
    logger.info("Saved consolidated benchmark summary -> %s", summary_file)

    print("\n=== VALIDATION SPLIT BENCHMARK (INR/Kg) ===")
    print(val_table.to_string(index=False))
    print("\n=== HELD-OUT TEST SPLIT BENCHMARK (INR/Kg) ===")
    print(test_table.to_string(index=False))

    return {"summary": summary_df, "val": val_table, "test": test_table}


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run end-to-end v1_public ingestion, causal features, and purged LightGBM training."
    )
    parser.add_argument("--mode", choices=("csv", "api", "web", "hf", "ceda", "auto", "both"), default="csv")
    parser.add_argument("--csv-dir", type=Path, default=None)
    parser.add_argument("--price-unit", choices=("quintal", "kg"), default="quintal")
    parser.add_argument("--train-start", type=str, default=None, help="Optional YYYY-MM-DD lower bound for training rows.")
    parser.add_argument("--val-start", type=str, default=None, help="YYYY-MM-DD validation start date.")
    parser.add_argument("--test-start", type=str, default=None, help="YYYY-MM-DD held-out test start date.")
    parser.add_argument("--horizons", type=int, nargs="+", default=list(FORECAST_HORIZONS_DAYS))
    parser.add_argument("--min-train-days", type=int, default=90)
    parser.add_argument(
        "--refit-on-val-before-test",
        action="store_true",
        help="Refit locked model on purged data < test_start before Test evaluation (default: False).",
    )
    parser.add_argument("--write-db", action="store_true", help="Also upsert ingested rows into PostgreSQL agri_intel.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--benchmark-name", type=str, default="benchmark_summary.csv")
    parser.add_argument("--target-mode", choices=TARGET_MODES, default="log_return")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = _build_cli_parser().parse_args(argv)
    run_pipeline(
        mode=args.mode,
        csv_dir=args.csv_dir,
        price_unit=args.price_unit,
        train_start=args.train_start,
        val_start=args.val_start,
        test_start=args.test_start,
        horizons=tuple(args.horizons),
        min_train_days=args.min_train_days,
        refit_on_val_before_test=args.refit_on_val_before_test,
        write_db=args.write_db,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        benchmark_name=args.benchmark_name,
        target_mode=args.target_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

