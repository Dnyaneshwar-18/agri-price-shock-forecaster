"""Dual-source Agmarknet ingestion for v1_public.

Supports:
  1. Free data.gov.in Agmarknet API (using DATA_GOV_API_KEY from .env / environment).
  2. Local CSV / Excel drop-in fallback downloaded from Agmarknet 2.0.

Enforces:
  - Canonical commodity & mandi spelling normalization.
  - Price unit standardization: Rs/Quintal -> Rs/Kg (divide by 100.0).
  - Row-level structural validation & quarantine (never silent dropping).
  - Multi-variety daily aggregation per (trade_date, commodity, mandi).
  - 15% open-day trading coverage viability gate (ADR-007).
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from v1_public.config import (
    ACTIVE_COMMODITY_MANDIS,
    COMMODITY_ALIASES,
    DECIMAL_SHIFT_SPIKE_RATIO,
    MANDI_ALIASES,
    MIN_TRADING_DAY_COVERAGE,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    QUINTAL_TO_KG_DIVISOR,
    RAW_DATA_DIR,
)

logger = logging.getLogger(__name__)

DEFAULT_DATA_GOV_RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"
DATA_GOV_BASE_URL = "https://api.data.gov.in/resource/{resource_id}"

# Flexible column alias mapping across data.gov.in JSON & Agmarknet 2.0 CSV/XLSX exports
COLUMN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "trade_date": ("arrival_date", "arrival date", "reported date", "reported_date", "price date", "price_date", "date", "trade_date"),
    "commodity_raw": ("commodity", "commodity name", "commodity_name"),
    "mandi_raw": ("market", "market name", "market_name", "mandi", "apmc"),
    "min_price": (
        "min_price",
        "min price (rs./quintal)",
        "min price",
        "minimum price",
    ),
    "max_price": (
        "max_price",
        "max price (rs./quintal)",
        "max price",
        "maximum price",
    ),
    "modal_price": (
        "modal_price",
        "modal price (rs./quintal)",
        "modal price",
    ),
    "arrival_tonnes": (
        "arrivals (tonnes)",
        "arrival (tonnes)",
        "arrivals",
        "arrival_tonnes",
        "quantity",
    ),
}


@dataclass(frozen=True)
class IngestionResult:
    clean_df: pd.DataFrame
    quarantine_df: pd.DataFrame
    viability_df: pd.DataFrame
    unmatched_mandis: tuple[str, ...]


def _load_project_env() -> None:
    """Safely load local .env variables without logging or printing secrets."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)


def _normalize_text(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return " ".join(str(val).strip().lower().split())


def _parse_agmarknet_dates(series: pd.Series) -> pd.Series:
    """Parse ISO YYYY-MM-DD dates with dayfirst=False and DD/MM/YYYY dates with dayfirst=True."""
    text = series.astype(str).str.strip()
    iso_mask = text.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T\s].*)?$", na=False)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if iso_mask.any():
        parsed.loc[iso_mask] = pd.to_datetime(
            text.loc[iso_mask], format="mixed", dayfirst=False, errors="coerce"
        )
    if (~iso_mask).any():
        parsed.loc[~iso_mask] = pd.to_datetime(
            text.loc[~iso_mask], format="mixed", dayfirst=True, errors="coerce"
        )
    return parsed.dt.normalize()


def canonicalize_commodity(raw_name: object) -> str | None:
    return COMMODITY_ALIASES.get(_normalize_text(raw_name))


def canonicalize_mandi(raw_name: object) -> str | None:
    return MANDI_ALIASES.get(_normalize_text(raw_name))


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map varied Agmarknet 2.0 / data.gov.in column headers to canonical names."""
    lowered = {str(col).strip().lower(): col for col in df.columns}
    rename_map: dict[str, str] = {}
    for canonical_col, aliases in COLUMN_SYNONYMS.items():
        for alias in aliases:
            if alias in lowered:
                rename_map[lowered[alias]] = canonical_col
                break

    standardized = df.rename(columns=rename_map).copy()
    required = {"trade_date", "commodity_raw", "mandi_raw", "min_price", "modal_price", "max_price"}
    missing = required - set(standardized.columns)
    if missing:
        raise ValueError(f"Missing expected Agmarknet columns after header mapping: {sorted(missing)}")

    if "arrival_tonnes" not in standardized.columns:
        standardized["arrival_tonnes"] = np.nan

    keep_cols = [
        "trade_date",
        "commodity_raw",
        "mandi_raw",
        "min_price",
        "modal_price",
        "max_price",
        "arrival_tonnes",
    ]
    return standardized[keep_cols]


def fetch_from_data_gov_api(
    api_key: str | None = None,
    resource_id: str | None = None,
    commodities: Iterable[str] = ("Turmeric", "Arhar (Tur/Red Gram)(Whole)"),
    limit_per_page: int = 1000,
    max_pages: int = 50,
    timeout_sec: int = 20,
) -> pd.DataFrame:
    """Fetch Agmarknet records from data.gov.in API using a free API key."""
    key = api_key or os.getenv("DATA_GOV_API_KEY", "").strip()
    if not key or key == "your_free_data_gov_in_api_key_here":
        raise RuntimeError(
            "DATA_GOV_API_KEY is not configured. Set it in .env or use local Agmarknet 2.0 CSV fallback."
        )

    res_id = resource_id or os.getenv("DATA_GOV_RESOURCE_ID", DEFAULT_DATA_GOV_RESOURCE_ID)
    url = DATA_GOV_BASE_URL.format(resource_id=res_id)

    all_records: list[dict] = []
    for commodity_query in commodities:
        offset = 0
        for _ in range(max_pages):
            params = {
                "api-key": key,
                "format": "json",
                "limit": limit_per_page,
                "offset": offset,
                "filters[commodity]": commodity_query,
            }
            resp = requests.get(url, params=params, timeout=timeout_sec)
            resp.raise_for_status()
            payload = resp.json()
            records = payload.get("records", [])
            if not records:
                break
            all_records.extend(records)
            if len(records) < limit_per_page:
                break
            offset += limit_per_page

    if not all_records:
        return pd.DataFrame()
    raw_df = pd.DataFrame(all_records)
    raw_df["source_mode"] = "data_gov_api"
    return raw_df


def load_local_agmarknet_files(csv_dir: Path | str | None = None) -> pd.DataFrame:
    """Load and concatenate local Agmarknet 2.0 CSV/XLSX files from raw directory."""
    folder = Path(csv_dir or os.getenv("AGMARKNET_CSV_DIR", RAW_DATA_DIR))
    if not folder.exists():
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for path in sorted(folder.iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path)
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        else:
            continue
        df["source_mode"] = "agmarknet_csv"
        df["_source_file"] = path.name
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _flag_reversible_decimal_spikes(
    df: pd.DataFrame, spike_ratio: float = DECIMAL_SHIFT_SPIKE_RATIO
) -> pd.Series:
    """Identify isolated 1-day entry spikes (>=8x jump that revert next day)."""
    flagged = pd.Series(False, index=df.index)
    for _, grp in df.groupby(["commodity_name", "mandi_name"], sort=False):
        ordered = grp.sort_values("trade_date")
        prev_p = ordered["modal_price_kg"].shift(1)
        next_p = ordered["modal_price_kg"].shift(-1)
        curr_p = ordered["modal_price_kg"]
        is_isolated_spike = (
            prev_p.notna()
            & next_p.notna()
            & (curr_p >= spike_ratio * prev_p)
            & (curr_p >= spike_ratio * next_p)
        )
        flagged.loc[ordered.index[is_isolated_spike]] = True
    return flagged


def compute_series_coverage(
    clean_df: pd.DataFrame,
    min_coverage: float = MIN_TRADING_DAY_COVERAGE,
) -> pd.DataFrame:
    """Evaluate active (commodity, mandi) pairs against the 15% open-day viability gate."""
    rows: list[dict] = []
    if clean_df.empty:
        return pd.DataFrame(
            columns=["commodity_name", "mandi_name", "observed_days", "open_calendar_days", "coverage_ratio", "is_viable"]
        )

    global_min = clean_df["trade_date"].min()
    global_max = clean_df["trade_date"].max()
    all_dates = pd.date_range(global_min, global_max, freq="D")
    # Exclude Sundays as baseline non-trading days when computing open-day coverage
    open_calendar_days = int((all_dates.day_of_week != 6).sum()) or 1

    for commodity, mandis in ACTIVE_COMMODITY_MANDIS.items():
        for mandi in mandis:
            subset = clean_df[
                (clean_df["commodity_name"] == commodity) & (clean_df["mandi_name"] == mandi)
            ]
            observed_days = int(subset["trade_date"].nunique())
            ratio = observed_days / open_calendar_days
            rows.append(
                {
                    "commodity_name": commodity,
                    "mandi_name": mandi,
                    "observed_days": observed_days,
                    "open_calendar_days": open_calendar_days,
                    "coverage_ratio": round(ratio, 4),
                    "is_viable": ratio >= min_coverage,
                }
            )
    return pd.DataFrame(rows)


def normalize_and_clean_agmarknet(
    raw_df: pd.DataFrame,
    price_unit: str = "quintal",
) -> IngestionResult:
    """Normalize spellings, convert Rs/Quintal -> Rs/Kg, quarantine invalid rows, and aggregate daily."""
    if raw_df.empty:
        empty = pd.DataFrame()
        return IngestionResult(empty, empty, compute_series_coverage(empty), ())

    source_mode_series = (
        raw_df["source_mode"].astype(str)
        if "source_mode" in raw_df.columns
        else pd.Series("agmarknet_csv", index=raw_df.index)
    )

    df = _standardize_columns(raw_df)
    df["source_mode"] = source_mode_series.values

    # Parse dates safely without swapping month/day on ISO vs DD/MM/YYYY strings
    df["trade_date"] = _parse_agmarknet_dates(df["trade_date"])
    for col in ("min_price", "modal_price", "max_price", "arrival_tonnes"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["commodity_name"] = df["commodity_raw"].map(canonicalize_commodity)
    df["mandi_name"] = df["mandi_raw"].map(canonicalize_mandi)

    unmatched_mandis = tuple(
        sorted({str(x).strip() for x in df.loc[df["mandi_name"].isna(), "mandi_raw"].dropna()})
    )

    # Filter to target active pairs first; non-target commodities/mandis are ignored, not quarantined as corrupt
    target_mask = df["commodity_name"].notna() & df["mandi_name"].notna()
    target_df = df.loc[target_mask].copy()
    if target_df.empty:
        empty = pd.DataFrame()
        return IngestionResult(empty, empty, compute_series_coverage(empty), unmatched_mandis)

    # Enforce active commodity x mandi matrix (ADR-007)
    active_pair_mask = target_df.apply(
        lambda r: r["mandi_name"] in ACTIVE_COMMODITY_MANDIS.get(r["commodity_name"], ()),
        axis=1,
    )
    target_df = target_df.loc[active_pair_mask].copy()

    # Structural validation before unit conversion
    quarantine_reasons = pd.Series("", index=target_df.index)
    quarantine_reasons = quarantine_reasons.mask(target_df["trade_date"].isna(), "invalid_date")
    quarantine_reasons = quarantine_reasons.mask(
        (quarantine_reasons == "")
        & (
            target_df["modal_price"].isna()
            | (target_df["modal_price"] <= 0)
            | (target_df["min_price"] <= 0)
            | (target_df["max_price"] <= 0)
        ),
        "non_positive_or_missing_price",
    )
    quarantine_reasons = quarantine_reasons.mask(
        (quarantine_reasons == "")
        & (
            (target_df["min_price"] > target_df["modal_price"])
            | (target_df["modal_price"] > target_df["max_price"])
        ),
        "inverted_price_bounds",
    )

    divisor = QUINTAL_TO_KG_DIVISOR if price_unit == "quintal" else 1.0
    logger.info(
        "Standardizing Agmarknet prices (%s -> INR/Kg, divisor=%.1f) across %d target rows.",
        price_unit,
        divisor,
        len(target_df),
    )
    target_df["min_price_kg"] = target_df["min_price"] / divisor
    target_df["modal_price_kg"] = target_df["modal_price"] / divisor
    target_df["max_price_kg"] = target_df["max_price"] / divisor

    valid_prelim = target_df.loc[quarantine_reasons == ""].copy()
    quarantine_rows = target_df.loc[quarantine_reasons != ""].copy()
    quarantine_rows["quarantine_reason"] = quarantine_reasons.loc[quarantine_rows.index]

    # Aggregate multiple varieties on the same (trade_date, commodity, mandi) cleanly
    if not valid_prelim.empty:
        valid_prelim["arrival_tonnes"] = valid_prelim["arrival_tonnes"].clip(lower=0)
        valid_prelim["_weight"] = valid_prelim["arrival_tonnes"].fillna(0.0)

        def _agg_day(grp: pd.DataFrame) -> pd.Series:
            weights = grp["_weight"].to_numpy()
            if np.sum(weights) > 0:
                modal_kg = float(np.average(grp["modal_price_kg"], weights=weights))
            else:
                modal_kg = float(grp["modal_price_kg"].median())
            arrivals = grp["arrival_tonnes"].dropna()
            return pd.Series(
                {
                    "min_price_kg": round(float(grp["min_price_kg"].min()), 2),
                    "modal_price_kg": round(modal_kg, 2),
                    "max_price_kg": round(float(grp["max_price_kg"].max()), 2),
                    "arrival_tonnes": round(float(arrivals.sum()), 3) if not arrivals.empty else np.nan,
                    "market_open_flag": 1,
                    "source_mode": str(grp["source_mode"].iloc[0]),
                }
            )

        clean_df = (
            valid_prelim.groupby(["trade_date", "commodity_name", "mandi_name"], as_index=False)
            .apply(_agg_day, include_groups=False)
            .sort_values(["commodity_name", "mandi_name", "trade_date"])
            .reset_index(drop=True)
        )

        # Second-pass check: isolated reversible decimal-shift spikes
        spike_mask = _flag_reversible_decimal_spikes(clean_df)
        if spike_mask.any():
            spike_q = clean_df.loc[spike_mask].copy()
            spike_q["quarantine_reason"] = "reversible_decimal_shift_spike"
            quarantine_rows = pd.concat([quarantine_rows, spike_q], ignore_index=True)
            clean_df = clean_df.loc[~spike_mask].reset_index(drop=True)
    else:
        clean_df = pd.DataFrame()

    viability_df = compute_series_coverage(clean_df)
    return IngestionResult(
        clean_df=clean_df,
        quarantine_df=quarantine_rows.reset_index(drop=True),
        viability_df=viability_df,
        unmatched_mandis=unmatched_mandis,
    )


def _merge_ingestion_results(csv_res: IngestionResult, api_res: IngestionResult) -> IngestionResult:
    """Merge CSV and API ingestion outputs without double-counting overlapping dates."""
    clean_parts = [df for df in (csv_res.clean_df, api_res.clean_df) if not df.empty]
    if clean_parts:
        merged_clean = (
            pd.concat(clean_parts, ignore_index=True)
            .drop_duplicates(subset=["trade_date", "commodity_name", "mandi_name"], keep="last")
            .sort_values(["commodity_name", "mandi_name", "trade_date"])
            .reset_index(drop=True)
        )
    else:
        merged_clean = pd.DataFrame()

    quarantine_parts = [df for df in (csv_res.quarantine_df, api_res.quarantine_df) if not df.empty]
    merged_quarantine = (
        pd.concat(quarantine_parts, ignore_index=True) if quarantine_parts else pd.DataFrame()
    )
    unmatched = tuple(sorted(set(csv_res.unmatched_mandis) | set(api_res.unmatched_mandis)))
    return IngestionResult(
        clean_df=merged_clean,
        quarantine_df=merged_quarantine,
        viability_df=compute_series_coverage(merged_clean),
        unmatched_mandis=unmatched,
    )


def ingest_agmarknet(
    prefer_api: bool = True,
    csv_dir: Path | str | None = None,
    mode: str | None = None,
    price_unit: str = "quintal",
) -> IngestionResult:
    """Run dual-source ingestion supporting 'csv', 'api', 'both', or auto-fallback."""
    _load_project_env()

    resolved_mode = (mode or ("auto" if prefer_api else "csv")).strip().lower()
    if resolved_mode not in {"csv", "api", "both", "auto"}:
        raise ValueError(f"Unsupported ingestion mode: {resolved_mode}")

    if resolved_mode == "csv":
        return normalize_and_clean_agmarknet(
            load_local_agmarknet_files(csv_dir=csv_dir), price_unit=price_unit
        )

    if resolved_mode == "api":
        return normalize_and_clean_agmarknet(fetch_from_data_gov_api(), price_unit=price_unit)

    if resolved_mode == "both":
        csv_res = normalize_and_clean_agmarknet(
            load_local_agmarknet_files(csv_dir=csv_dir), price_unit=price_unit
        )
        api_res = IngestionResult(pd.DataFrame(), pd.DataFrame(), compute_series_coverage(pd.DataFrame()), ())
        try:
            api_raw = fetch_from_data_gov_api()
            api_res = normalize_and_clean_agmarknet(api_raw, price_unit=price_unit)
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            logger.warning("data.gov.in API pull skipped/failed (%s); keeping local CSV records.", exc)
        return _merge_ingestion_results(csv_res, api_res)

    # Legacy 'auto' behavior: try API if key configured, else fallback to local CSV
    raw_df = pd.DataFrame()
    if os.getenv("DATA_GOV_API_KEY", "").strip() not in ("", "your_free_data_gov_in_api_key_here"):
        try:
            raw_df = fetch_from_data_gov_api()
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            logger.warning("data.gov.in API pull failed (%s); falling back to local CSVs.", exc)

    if raw_df.empty:
        raw_df = load_local_agmarknet_files(csv_dir=csv_dir)

    return normalize_and_clean_agmarknet(raw_df, price_unit=price_unit)


def save_processed_ingestion(
    result: IngestionResult,
    processed_dir: Path | str = PROCESSED_DATA_DIR,
) -> tuple[Path | None, Path | None]:
    """Persist cleaned INR/Kg daily records and quarantined rows to processed_dir."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_path: Path | None = None
    quarantine_path: Path | None = None

    if not result.clean_df.empty:
        clean_path = out_dir / "public_clean.parquet"
        result.clean_df.to_parquet(clean_path, index=False)
        logger.info("Saved %d clean daily rows -> %s", len(result.clean_df), clean_path)

    if not result.quarantine_df.empty:
        quarantine_path = out_dir / "public_quarantine.csv"
        result.quarantine_df.to_csv(quarantine_path, index=False)
        logger.info("Saved %d quarantined rows -> %s", len(result.quarantine_df), quarantine_path)

    return clean_path, quarantine_path


def write_to_postgres(result: IngestionResult) -> tuple[int, int]:
    """Upsert cleaned mandi records and insert quarantine rows into local PostgreSQL agri_intel."""
    _load_project_env()
    import psycopg2
    from psycopg2.extras import execute_values

    conn = psycopg2.connect(
        host=os.getenv("AGRI_DB_HOST", "localhost"),
        port=int(os.getenv("AGRI_DB_PORT", "5432")),
        dbname=os.getenv("AGRI_DB_NAME", "agri_intel"),
        user=os.getenv("AGRI_DB_USER", "postgres"),
        password=os.getenv("AGRI_DB_PASSWORD", ""),
    )

    clean_count = 0
    quarantine_count = 0
    try:
        with conn, conn.cursor() as cur:
                if not result.clean_df.empty:
                    clean_records = [
                        (
                            pd.Timestamp(r["trade_date"]).date(),
                            str(r["commodity_name"]),
                            str(r["mandi_name"]),
                            float(r["min_price_kg"]) if pd.notna(r["min_price_kg"]) else None,
                            float(r["modal_price_kg"]) if pd.notna(r["modal_price_kg"]) else None,
                            float(r["max_price_kg"]) if pd.notna(r["max_price_kg"]) else None,
                            float(r["arrival_tonnes"]) if pd.notna(r["arrival_tonnes"]) else None,
                            int(r["market_open_flag"]),
                            str(r["source_mode"]),
                        )
                        for _, r in result.clean_df.iterrows()
                    ]
                    execute_values(
                        cur,
                        """
                        INSERT INTO public_data.fact_mandi_daily (
                            trade_date, commodity_name, mandi_name,
                            min_price_kg, modal_price_kg, max_price_kg,
                            arrival_tonnes, market_open_flag, source_mode
                        ) VALUES %s
                        ON CONFLICT (trade_date, commodity_name, mandi_name)
                        DO UPDATE SET
                            min_price_kg = EXCLUDED.min_price_kg,
                            modal_price_kg = EXCLUDED.modal_price_kg,
                            max_price_kg = EXCLUDED.max_price_kg,
                            arrival_tonnes = EXCLUDED.arrival_tonnes,
                            market_open_flag = EXCLUDED.market_open_flag,
                            source_mode = EXCLUDED.source_mode,
                            ingested_at = NOW();
                        """,
                        clean_records,
                    )
                    clean_count = len(clean_records)

                if not result.quarantine_df.empty:
                    q_records = [
                        (
                            pd.Timestamp(r["trade_date"]).date() if pd.notna(r.get("trade_date")) else None,
                            str(r.get("commodity_raw") or r.get("commodity_name") or ""),
                            str(r.get("mandi_raw") or r.get("mandi_name") or ""),
                            float(r["min_price"]) if pd.notna(r.get("min_price")) else (float(r["min_price_kg"]) if pd.notna(r.get("min_price_kg")) else None),
                            float(r["modal_price"]) if pd.notna(r.get("modal_price")) else (float(r["modal_price_kg"]) if pd.notna(r.get("modal_price_kg")) else None),
                            float(r["max_price"]) if pd.notna(r.get("max_price")) else (float(r["max_price_kg"]) if pd.notna(r.get("max_price_kg")) else None),
                            float(r["arrival_tonnes"]) if pd.notna(r.get("arrival_tonnes")) else None,
                            str(r["quarantine_reason"]),
                            str(r.get("source_mode", "agmarknet_csv")),
                        )
                        for _, r in result.quarantine_df.iterrows()
                    ]
                    execute_values(
                        cur,
                        """
                        INSERT INTO public_data.quarantine_mandi_rows (
                            trade_date, raw_commodity, raw_mandi,
                            min_price_raw, modal_price_raw, max_price_raw,
                            arrival_raw, quarantine_reason, source_mode
                        ) VALUES %s;
                        """,
                        q_records,
                    )
                    quarantine_count = len(q_records)
    finally:
        conn.close()

    logger.info("PostgreSQL write complete: upserted %d clean rows, logged %d quarantine rows.", clean_count, quarantine_count)
    return clean_count, quarantine_count


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest and normalize Agmarknet daily prices (INR/Kg) and arrivals."
    )
    parser.add_argument(
        "--mode",
        choices=("csv", "api", "both"),
        default="csv",
        help="Ingestion source mode: local CSVs, data.gov.in API, or both merged.",
    )
    parser.add_argument("--csv-dir", type=Path, default=None, help="Directory with raw Agmarknet CSV/XLSX files.")
    parser.add_argument(
        "--price-unit",
        choices=("quintal", "kg"),
        default="quintal",
        help="Input price unit before INR/Kg conversion (default: quintal -> divide by 100).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Output directory for public_clean.parquet and public_quarantine.csv.",
    )
    parser.add_argument("--no-save-processed", action="store_true", help="Skip writing processed parquet/CSV files.")
    parser.add_argument("--write-db", action="store_true", help="Upsert normalized rows into PostgreSQL agri_intel.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = _build_cli_parser().parse_args(argv)

    result = ingest_agmarknet(mode=args.mode, csv_dir=args.csv_dir, price_unit=args.price_unit)
    logger.info(
        "Ingestion summary (mode=%s): %d clean rows | %d quarantined rows | %d unmatched mandi strings.",
        args.mode,
        len(result.clean_df),
        len(result.quarantine_df),
        len(result.unmatched_mandis),
    )
    if not result.viability_df.empty:
        logger.info("Series viability report:\n%s", result.viability_df.to_string(index=False))

    if not args.no_save_processed:
        save_processed_ingestion(result, processed_dir=args.processed_dir)
    if args.write_db:
        write_to_postgres(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

