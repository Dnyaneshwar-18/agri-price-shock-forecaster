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

import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from v1_public.config import (
    ACTIVE_COMMODITY_MANDIS,
    COMMODITY_ALIASES,
    DECIMAL_SHIFT_SPIKE_RATIO,
    MANDI_ALIASES,
    MIN_TRADING_DAY_COVERAGE,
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


def _normalize_text(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return " ".join(str(val).strip().lower().split())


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

    # Parse dates cleanly (supports ISO and DD/MM/YYYY common in Agmarknet 2.0)
    df["trade_date"] = pd.to_datetime(df["trade_date"], dayfirst=True, errors="coerce").dt.normalize()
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


def ingest_agmarknet(
    prefer_api: bool = True,
    csv_dir: Path | str | None = None,
) -> IngestionResult:
    """Run dual-source ingestion: tries data.gov.in API if configured, else falls back to local CSV."""
    raw_df = pd.DataFrame()
    if prefer_api and os.getenv("DATA_GOV_API_KEY", "").strip() not in ("", "your_free_data_gov_in_api_key_here"):
        try:
            raw_df = fetch_from_data_gov_api()
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            logger.warning("data.gov.in API pull failed (%s); falling back to local CSVs.", exc)

    if raw_df.empty:
        raw_df = load_local_agmarknet_files(csv_dir=csv_dir)

    return normalize_and_clean_agmarknet(raw_df)

