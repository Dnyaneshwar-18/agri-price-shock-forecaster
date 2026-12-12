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
import io
import json
import logging
import os
import shutil
import time
from collections.abc import Iterable
from dataclasses import dataclass
from html.parser import HTMLParser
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
DEFAULT_CEDA_BASE_URL = "https://api.ceda.ashoka.edu.in/v1"
AGMARKNET_REPORT_URL = "https://agmarknet.gov.in/SearchCmmMdi.aspx"
HF_PARQUET_URL_TEMPLATE = (
    "https://huggingface.co/datasets/Devapriyaraja/mandi-india-daily-prices-2001-2026/"
    "resolve/main/data/mandi_daily_by_year/mandi_daily_{year}.parquet"
)
DEFAULT_HF_YEARS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)


class AgmarknetWebBlockedError(RuntimeError):
    """Raised when Agmarknet web endpoint requires interactive browser/CAPTCHA or times out."""


class _HTMLTableParser(HTMLParser):
    """Minimal stdlib HTML table parser for Agmarknet HTML-wrapped .xls exports."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._current_table: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "table":
            self._in_table = True
            self._current_table = []
        elif t == "tr" and self._in_table:
            self._in_row = True
            self._current_row = []
        elif t in {"th", "td"} and self._in_row:
            self._in_cell = True
            self._current_cell = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"th", "td"} and self._in_cell:
            text = " ".join("".join(self._current_cell).replace("\xa0", " ").split())
            self._current_row.append(text)
            self._in_cell = False
        elif t == "tr" and self._in_row:
            if any(cell != "" for cell in self._current_row):
                self._current_table.append(self._current_row)
            self._in_row = False
        elif t == "table" and self._in_table:
            if self._current_table:
                self.tables.append(self._current_table)
            self._in_table = False


def _parse_html_table_to_df(html_text: str) -> pd.DataFrame:
    """Extract the Agmarknet data table from an HTML-wrapped .xls string."""
    parser = _HTMLTableParser()
    parser.feed(html_text)
    if not parser.tables:
        raise ValueError("No HTML tables found inside Agmarknet .xls export.")

    best_table = max(parser.tables, key=lambda tbl: (len(tbl), len(tbl[0]) if tbl else 0))
    if len(best_table) < 2:
        return pd.DataFrame()

    # Locate the header row containing standard Agmarknet keywords
    header_idx = 0
    for idx, row in enumerate(best_table[:5]):
        joined = " ".join(c.lower() for c in row)
        if ("commodity" in joined or "market" in joined) and ("price" in joined or "date" in joined):
            header_idx = idx
            break

    headers = best_table[header_idx]
    width = len(headers)
    data_rows = [
        (row + [""] * width)[:width]
        for row in best_table[header_idx + 1 :]
        if len(row) >= max(3, width - 2)
    ]
    return pd.DataFrame(data_rows, columns=headers)


def _read_agmarknet_table_file(path: Path) -> pd.DataFrame:
    """Read CSV, XLSX, or HTML-wrapped XLS Agmarknet exports cleanly."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="cp1252")

    if suffix == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")

    if suffix == ".xls":
        raw_head = path.read_bytes()[:1024].decode("utf-8", errors="ignore").lower()
        if any(marker in raw_head for marker in ("<html", "<table", "<!doctype", "<tr")):
            try:
                html_text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                html_text = path.read_text(encoding="cp1252", errors="ignore")
            return _parse_html_table_to_df(html_text)
        return pd.read_excel(path)

    raise ValueError(f"Unsupported Agmarknet file extension: {path.suffix}")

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
    keep_cols = [
        "trade_date",
        "commodity_raw",
        "mandi_raw",
        "min_price",
        "modal_price",
        "max_price",
        "arrival_tonnes",
    ]

    # Coalesce duplicate canonical columns safely when a file/concat contains multiple aliases
    result_cols: dict[str, pd.Series] = {}
    for col in keep_cols:
        matches = standardized.loc[:, standardized.columns == col]
        if matches.shape[1] == 0:
            continue
        if matches.shape[1] == 1:
            result_cols[col] = matches.iloc[:, 0]
        else:
            result_cols[col] = matches.bfill(axis=1).iloc[:, 0]

    required = {"trade_date", "commodity_raw", "mandi_raw", "min_price", "modal_price", "max_price"}
    missing = required - set(result_cols.keys())
    if missing:
        raise ValueError(f"Missing expected Agmarknet columns after header mapping: {sorted(missing)}")

    if "arrival_tonnes" not in result_cols:
        result_cols["arrival_tonnes"] = pd.Series(np.nan, index=standardized.index)

    return pd.DataFrame(result_cols, index=standardized.index)[keep_cols]


def fetch_from_data_gov_api(
    api_key: str | None = None,
    resource_id: str | None = None,
    commodities: Iterable[str] = ("Turmeric", "Arhar (Tur/Red Gram)(Whole)"),
    limit_per_page: int = 1000,
    max_pages: int = 50,
    timeout_sec: int = 30,
    max_retries: int = 2,
) -> pd.DataFrame:
    """Fetch Agmarknet records from data.gov.in API using a free API key with timeout retries."""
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
            payload = None
            for attempt in range(max_retries + 1):
                try:
                    resp = requests.get(url, params=params, timeout=timeout_sec)
                    resp.raise_for_status()
                    payload = resp.json()
                    break
                except (requests.Timeout, requests.ConnectionError):
                    if attempt >= max_retries:
                        raise
                    time.sleep(1.5 * (attempt + 1))

            records = payload.get("records", []) if payload else []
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


def format_manual_agmarknet_checklist() -> str:
    """Return a concise 1-minute manual Agmarknet export checklist."""
    return (
        "\n=== 1-Minute Manual Agmarknet 2.0 Export Checklist ===\n"
        "Open https://agmarknet.gov.in/ (or Agmarknet 2.0 Price & Arrivals report), select Datewise Prices,\n"
        "and export (.csv / .xls / .xlsx) for these active hubs into Downloads or v1_public/data/raw/:\n"
        "  1. Turmeric               -> Sangli (MH), Nizamabad (TG), Erode (TN), Vashi APMC / Navi Mumbai (MH)\n"
        "  2. Arhar (Tur/Red Gram)   -> Kalaburagi / Gulbarga (KA), Latur (MH), Vashi APMC / Navi Mumbai (MH)\n"
        "Then run:\n"
        "  python -m v1_public.src.ingest_agmarknet --mode csv --sync-downloads --write-db\n"
        "  python -m v1_public.src.run_pipeline --mode csv --write-db\n"
    )


def fetch_from_agmarknet_web(timeout_sec: int = 15) -> pd.DataFrame:
    """Probe Agmarknet web endpoint only if directly reachable without CAPTCHA/interactive gate."""
    try:
        resp = requests.get(AGMARKNET_REPORT_URL, timeout=timeout_sec)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise AgmarknetWebBlockedError(
            f"Agmarknet web endpoint unreachable or timed out ({exc})."
        ) from exc

    body_lower = resp.text.lower()
    if any(
        gate in body_lower
        for gate in ("captcha", "__viewstate", "verify you are human", "cloudflare", "select commodity")
    ):
        raise AgmarknetWebBlockedError(
            "Agmarknet web report requires interactive form/CAPTCHA selection in a browser."
        )

    try:
        df = _parse_html_table_to_df(resp.text)
    except ValueError as exc:
        raise AgmarknetWebBlockedError(
            "Agmarknet web page returned an interactive UI shell without direct tabular price data."
        ) from exc
    if df.empty:
        raise AgmarknetWebBlockedError("Agmarknet web response contained no tabular price records.")
    df["source_mode"] = "agmarknet_csv"
    return df


def fetch_from_huggingface_archive(
    years: Iterable[int] = DEFAULT_HF_YEARS,
    save_csv_path: Path | str | None = RAW_DATA_DIR / "hf_agmarknet_historical.csv",
    timeout_sec: int = 90,
) -> pd.DataFrame:
    """Stream yearly Parquet archives from HuggingFace and filter to target commodities/mandis."""
    wanted_cols = ["Arrival_Date", "Market", "Commodity", "Variety", "Min_Price", "Max_Price", "Modal_Price"]
    filtered_parts: list[pd.DataFrame] = []

    for year in years:
        url = HF_PARQUET_URL_TEMPLATE.format(year=int(year))
        logger.info("Fetching HuggingFace historical Agmarknet Parquet for %s...", year)
        resp = requests.get(url, timeout=timeout_sec)
        resp.raise_for_status()

        year_df = pd.read_parquet(io.BytesIO(resp.content), columns=wanted_cols)
        comm_ok = year_df["Commodity"].map(canonicalize_commodity).notna()
        mandi_ok = year_df["Market"].map(canonicalize_mandi).notna()
        subset = year_df.loc[comm_ok & mandi_ok].copy()
        logger.info("Year %s: %d total rows -> %d target mandi rows.", year, len(year_df), len(subset))
        if not subset.empty:
            filtered_parts.append(subset)

    if not filtered_parts:
        return pd.DataFrame()

    combined = pd.concat(filtered_parts, ignore_index=True)
    combined["source_mode"] = "agmarknet_csv"

    if save_csv_path is not None:
        out_path = Path(save_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_path, index=False)
        logger.info("Saved filtered historical CSV (%d rows) -> %s", len(combined), out_path)

    return combined


def _extract_ceda_items(payload: object) -> list[dict]:
    """Extract list payloads across common CEDA JSON response wrappers."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        output = payload.get("output")
        if isinstance(output, dict) and isinstance(output.get("data"), list):
            return [item for item in output["data"] if isinstance(item, dict)]
        for key in ("data", "records", "commodities", "markets", "geographies", "prices", "quantities"):
            val = payload.get(key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, dict)]
    return []


class CedaRateLimitError(RuntimeError):
    """Raised when CEDA API rate limit/hourly quota is exhausted."""


def _parse_retry_after_seconds(resp: requests.Response) -> float:
    raw = resp.headers.get("Retry-After") or resp.headers.get("Ratelimit-Reset") or "60"
    try:
        return max(1.0, float(str(raw).strip()))
    except ValueError:
        return 60.0


def _ceda_post_or_get_json(
    method: str,
    url: str,
    headers: dict[str, str],
    json_body: dict | None = None,
    timeout_sec: int = 30,
    max_retries: int = 2,
    pace_sec: float = 0.35,
) -> list[dict]:
    for attempt in range(max_retries + 1):
        if pace_sec > 0:
            time.sleep(pace_sec)
        resp = requests.request(method, url, headers=headers, json=json_body, timeout=timeout_sec)
        remaining = resp.headers.get("Ratelimit-Remaining")
        if remaining is not None:
            logger.debug("CEDA %s -> status=%s | Ratelimit-Remaining=%s", url, resp.status_code, remaining)
        if resp.status_code == 429:
            retry_after = _parse_retry_after_seconds(resp)
            if retry_after <= 15.0 and attempt < max_retries:
                time.sleep(retry_after + 0.5)
                continue
            raise CedaRateLimitError(
                f"CEDA hourly quota (40 req/hr) exhausted; resets in {int(retry_after)}s "
                f"(~{max(1, round(retry_after / 60))} min)."
            )
        resp.raise_for_status()
        return _extract_ceda_items(resp.json())
    return []


# Primary CEDA commodity -> exact Census 2011 district names (minimizes /markets calls to 7 total)
PRIMARY_CEDA_COMMODITY_DISTRICTS: dict[str, set[str]] = {
    "turmeric": {"sangli", "nizamabad", "erode", "mumbai"},
    "arhar (tur/red gram)(whole)": {"kalaburagi", "gulbarga", "kalburgi", "latur"},
    "arhar dal(tur dal)": {"mumbai"},
    "arhar dal (tur dal)": {"mumbai"},
}

TARGET_CEDA_DISTRICTS: dict[str, str] = {
    "sangli": "Sangli",
    "nizamabad": "Nizamabad",
    "erode": "Erode",
    "kalaburagi": "Kalaburagi",
    "gulbarga": "Kalaburagi",
    "kalburgi": "Kalaburagi",
    "latur": "Latur",
    "mumbai": "Vashi APMC",
}


def _load_ceda_metadata_cache(cache_path: Path | None) -> dict:
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_ceda_metadata_cache(cache_path: Path | None, cache: dict) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def fetch_from_ceda_api(
    api_key: str | None = None,
    base_url: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    save_csv_path: Path | str | None = RAW_DATA_DIR / "ceda_agmarknet_historical.csv",
    timeout_sec: int = 30,
    pace_sec: float = 0.35,
) -> pd.DataFrame:
    """Fetch daily prices & arrival quantities from CEDA Ashoka Agmarknet v1 API."""
    key = (api_key or os.getenv("CEDA_API_KEY", "")).strip()
    if not key or key == "your_free_ceda_api_key_here":
        raise RuntimeError(
            "CEDA_API_KEY is not configured. Add it to .env or use --mode auto/csv."
        )

    root = (base_url or os.getenv("CEDA_BASE_URL", DEFAULT_CEDA_BASE_URL)).rstrip("/")
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }

    end_dt = pd.Timestamp(end_date).normalize() if end_date else pd.Timestamp.today().normalize()
    start_dt = pd.Timestamp(start_date).normalize() if start_date else (end_dt - pd.Timedelta(days=365))
    start_str, end_str = str(start_dt.date()), str(end_dt.date())

    out_path = Path(save_csv_path) if save_csv_path is not None else None
    cache_path = (out_path.parent / "_ceda_metadata_cache.json") if out_path is not None else None
    cache = _load_ceda_metadata_cache(cache_path)

    # 1. Resolve primary target commodity IDs (cached)
    if "target_commodities" in cache:
        target_commodities = [tuple(x) for x in cache["target_commodities"]]
    else:
        comm_items = _ceda_post_or_get_json(
            "GET", f"{root}/agmarknet/commodities", headers, timeout_sec=timeout_sec, pace_sec=pace_sec
        )
        target_commodities = []
        for item in comm_items:
            c_name = item.get("commodity_name") or item.get("commodity") or item.get("name")
            c_id = item.get("commodity_id") or item.get("id")
            norm_name = _normalize_text(c_name)
            canonical_comm = canonicalize_commodity(c_name)
            if c_id is not None and canonical_comm is not None and norm_name in PRIMARY_CEDA_COMMODITY_DISTRICTS:
                target_commodities.append((int(c_id), str(c_name), canonical_comm, norm_name))
        cache["target_commodities"] = target_commodities
        _save_ceda_metadata_cache(cache_path, cache)

    if not target_commodities:
        return pd.DataFrame()

    # 2. Resolve target (state_id, district_id) pairs using CEDA census_* fields (cached)
    if "district_targets" in cache:
        district_targets = [tuple(x) for x in cache["district_targets"]]
    else:
        geo_items = _ceda_post_or_get_json(
            "GET", f"{root}/agmarknet/geographies", headers, timeout_sec=timeout_sec, pace_sec=pace_sec
        )
        district_targets = []
        seen_districts: set[tuple[int, int]] = set()
        for g in geo_items:
            s_id = g.get("census_state_id") or g.get("state_id")
            d_id = g.get("census_district_id") or g.get("district_id")
            d_name = _normalize_text(g.get("census_district_name") or g.get("district_name") or g.get("district"))
            if s_id is not None and d_id is not None and d_name in TARGET_CEDA_DISTRICTS:
                pair = (int(s_id), int(d_id))
                if pair not in seen_districts:
                    seen_districts.add(pair)
                    district_targets.append((int(s_id), int(d_id), d_name))
        cache["district_targets"] = district_targets
        _save_ceda_metadata_cache(cache_path, cache)

    markets_cache: dict[str, dict[str, str]] = cache.setdefault("markets", {})

    # 3. Query markets (cached), prices & arrival quantities per primary (commodity, district) pair
    combined_rows: list[dict] = []
    for comm_id, comm_label, canonical_comm, norm_comm in target_commodities:
        allowed_mandis = set(ACTIVE_COMMODITY_MANDIS.get(canonical_comm, ()))
        allowed_districts = PRIMARY_CEDA_COMMODITY_DISTRICTS.get(norm_comm, set())
        for state_id, district_id, d_name in district_targets:
            if d_name not in allowed_districts:
                continue

            mkt_cache_key = f"{comm_id}:{state_id}:{district_id}"
            if mkt_cache_key in markets_cache:
                matched_markets = {int(k): v for k, v in markets_cache[mkt_cache_key].items()}
            else:
                market_items = _ceda_post_or_get_json(
                    "POST",
                    f"{root}/agmarknet/markets",
                    headers,
                    json_body={
                        "commodity_id": comm_id,
                        "state_id": state_id,
                        "district_id": district_id,
                        "indicator": "price",
                    },
                    timeout_sec=timeout_sec,
                    pace_sec=pace_sec,
                )
                matched_markets = {}
                for m in market_items:
                    m_id = m.get("market_id") or m.get("id")
                    m_name = m.get("market_name") or m.get("market") or m.get("name")
                    if m_id is not None and canonicalize_mandi(m_name) in allowed_mandis:
                        matched_markets[int(m_id)] = str(m_name)
                markets_cache[mkt_cache_key] = {str(k): v for k, v in matched_markets.items()}
                _save_ceda_metadata_cache(cache_path, cache)

            if not matched_markets:
                continue

            query_payload = {
                "commodity_id": comm_id,
                "state_id": state_id,
                "district_id": [district_id],
                "market_id": sorted(matched_markets.keys()),
                "from_date": start_str,
                "to_date": end_str,
            }
            price_rows = _ceda_post_or_get_json(
                "POST", f"{root}/agmarknet/prices", headers, json_body=query_payload, timeout_sec=timeout_sec, pace_sec=pace_sec
            )
            qty_rows = _ceda_post_or_get_json(
                "POST", f"{root}/agmarknet/quantities", headers, json_body=query_payload, timeout_sec=timeout_sec, pace_sec=pace_sec
            )

            qty_by_key: dict[tuple[str, int], float] = {}
            for q in qty_rows:
                q_date = str(q.get("date") or q.get("arrival_date") or q.get("trade_date") or "")[:10]
                q_mkt = q.get("market_id")
                q_val = q.get("quantity") if q.get("quantity") is not None else q.get("arrivals")
                if q_date and q_mkt is not None and q_val is not None:
                    qty_by_key[(q_date, int(q_mkt))] = float(q_val)

            for p in price_rows:
                p_date = str(p.get("date") or p.get("arrival_date") or p.get("trade_date") or "")[:10]
                p_mkt = p.get("market_id")
                if not p_date or p_mkt is None:
                    continue
                mkt_id_int = int(p_mkt)
                mkt_label = matched_markets.get(mkt_id_int, p.get("market_name") or p.get("market"))
                if mkt_label is None:
                    continue
                combined_rows.append(
                    {
                        "trade_date": p_date,
                        "commodity": comm_label,
                        "market": str(mkt_label),
                        "min_price": p.get("min_price") if p.get("min_price") is not None else p.get("min"),
                        "modal_price": p.get("modal_price") if p.get("modal_price") is not None else p.get("modal"),
                        "max_price": p.get("max_price") if p.get("max_price") is not None else p.get("max"),
                        "arrival_tonnes": qty_by_key.get((p_date, mkt_id_int), p.get("arrivals")),
                    }
                )

            if out_path is not None and combined_rows:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(combined_rows).to_csv(out_path, index=False)

    if not combined_rows:
        return pd.DataFrame()

    raw_df = pd.DataFrame(combined_rows)
    if out_path is not None:
        logger.info("Saved CEDA historical raw CSV backup (%d rows) -> %s", len(raw_df), out_path)

    raw_df["source_mode"] = "ceda_api"
    return raw_df


def sync_downloads_to_raw(
    downloads_dir: Path | str | None = None,
    raw_dir: Path | str | None = None,
) -> tuple[Path, ...]:
    """Copy verified Agmarknet CSV/XLS/XLSX exports from Downloads into v1_public/data/raw/."""
    src_dir = Path(downloads_dir) if downloads_dir is not None else (Path.home() / "Downloads")
    dst_dir = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
    if not src_dir.exists():
        return ()

    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for path in sorted(src_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".xls", ".xlsx"}:
            continue
        try:
            df = _read_agmarknet_table_file(path)
            _standardize_columns(df)
        except (ValueError, OSError, UnicodeDecodeError):
            # Skip non-Agmarknet personal spreadsheets silently
            continue
        dest = dst_dir / path.name
        shutil.copy2(path, dest)
        copied.append(dest)
        logger.info("Synced Agmarknet export from Downloads -> %s", dest)

    return tuple(copied)


def load_local_agmarknet_files(csv_dir: Path | str | None = None) -> pd.DataFrame:
    """Load and concatenate local Agmarknet 2.0 CSV/XLS/XLSX files from raw directory."""
    folder = Path(csv_dir or os.getenv("AGMARKNET_CSV_DIR", RAW_DATA_DIR))
    if not folder.exists():
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".xls", ".xlsx"}:
            continue
        raw_file_df = _read_agmarknet_table_file(path)
        std_df = _standardize_columns(raw_file_df)
        std_df["source_mode"] = "agmarknet_csv"
        std_df["_source_file"] = path.name
        frames.append(std_df)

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
    years: Iterable[int] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> IngestionResult:
    """Run ingestion supporting 'csv', 'api', 'web', 'hf', 'ceda', 'both', or 'auto' cascade."""
    _load_project_env()

    resolved_mode = (mode or ("auto" if prefer_api else "csv")).strip().lower()
    if resolved_mode not in {"csv", "api", "web", "hf", "ceda", "both", "auto"}:
        raise ValueError(f"Unsupported ingestion mode: {resolved_mode}")

    if resolved_mode == "csv":
        return normalize_and_clean_agmarknet(
            load_local_agmarknet_files(csv_dir=csv_dir), price_unit=price_unit
        )

    if resolved_mode == "api":
        return normalize_and_clean_agmarknet(fetch_from_data_gov_api(), price_unit=price_unit)

    target_raw_dir = Path(csv_dir or os.getenv("AGMARKNET_CSV_DIR", RAW_DATA_DIR))

    if resolved_mode == "ceda":
        return normalize_and_clean_agmarknet(
            fetch_from_ceda_api(
                start_date=start_date,
                end_date=end_date,
                save_csv_path=target_raw_dir / "ceda_agmarknet_historical.csv",
            ),
            price_unit=price_unit,
        )

    if resolved_mode == "hf":
        hf_df = fetch_from_huggingface_archive(
            years=tuple(years) if years is not None else DEFAULT_HF_YEARS,
            save_csv_path=target_raw_dir / "hf_agmarknet_historical.csv",
        )
        return normalize_and_clean_agmarknet(hf_df, price_unit=price_unit)

    if resolved_mode == "web":
        try:
            web_df = fetch_from_agmarknet_web()
            return normalize_and_clean_agmarknet(web_df, price_unit=price_unit)
        except AgmarknetWebBlockedError as exc:
            logger.warning("%s", exc)
            print(format_manual_agmarknet_checklist())
            return normalize_and_clean_agmarknet(
                load_local_agmarknet_files(csv_dir=csv_dir), price_unit=price_unit
            )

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

    # 'auto' cascade: CEDA API -> data.gov.in API -> local CSV fallback
    raw_df = pd.DataFrame()
    if os.getenv("CEDA_API_KEY", "").strip() not in ("", "your_free_ceda_api_key_here"):
        try:
            raw_df = fetch_from_ceda_api(
                start_date=start_date,
                end_date=end_date,
                save_csv_path=target_raw_dir / "ceda_agmarknet_historical.csv",
            )
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            logger.warning("CEDA API pull failed (%s); trying data.gov.in / local CSVs.", exc)

    if raw_df.empty and os.getenv("DATA_GOV_API_KEY", "").strip() not in ("", "your_free_data_gov_in_api_key_here"):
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


def refresh_incremental_ceda_data(
    processed_dir: Path | str = PROCESSED_DATA_DIR,
    raw_dir: Path | str = RAW_DATA_DIR,
    lookback_days: int = 7,
) -> dict[str, object]:
    """Pull recent daily CEDA records without overwriting historical CSVs, then rebuild features."""
    from v1_public.config import FORECAST_HORIZONS_DAYS
    from v1_public.src.calendar_align import align_daily_calendar
    from v1_public.src.features import build_features

    _load_project_env()
    proc_path = Path(processed_dir)
    raw_path = Path(raw_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    raw_path.mkdir(parents=True, exist_ok=True)

    clean_file = proc_path / "public_clean.parquet"
    if clean_file.exists():
        existing_clean = pd.read_parquet(clean_file)
        existing_clean["trade_date"] = pd.to_datetime(existing_clean["trade_date"]).dt.normalize()
    else:
        local_res = normalize_and_clean_agmarknet(load_local_agmarknet_files(csv_dir=raw_path))
        existing_clean = local_res.clean_df

    today_ts = pd.Timestamp.today().normalize()
    if not existing_clean.empty:
        prev_max = pd.to_datetime(existing_clean["trade_date"]).max().normalize()
        pull_start = (prev_max - pd.Timedelta(days=max(1, int(lookback_days)))).strftime("%Y-%m-%d")
    else:
        prev_max = None
        pull_start = (today_ts - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    pull_end = today_ts.strftime("%Y-%m-%d")

    inc_raw = fetch_from_ceda_api(start_date=pull_start, end_date=pull_end, save_csv_path=None)
    if inc_raw.empty:
        return {
            "updated": False,
            "fetched_clean_rows": 0,
            "total_clean_rows": len(existing_clean),
            "max_date": str(prev_max.date()) if prev_max is not None else None,
        }

    inc_csv_path = raw_path / "ceda_agmarknet_incremental.csv"
    if inc_csv_path.exists():
        prior_inc = pd.read_csv(inc_csv_path)
        combined_inc = pd.concat([prior_inc, inc_raw.drop(columns=["source_mode"], errors="ignore")], ignore_index=True)
    else:
        combined_inc = inc_raw.drop(columns=["source_mode"], errors="ignore")
    combined_inc = combined_inc.drop_duplicates(subset=["trade_date", "commodity", "market"], keep="last")
    combined_inc.to_csv(inc_csv_path, index=False)

    inc_clean = normalize_and_clean_agmarknet(inc_raw, price_unit="quintal").clean_df
    parts = [df for df in (existing_clean, inc_clean) if not df.empty]
    merged_clean = (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(subset=["trade_date", "commodity_name", "mandi_name"], keep="last")
        .sort_values(["commodity_name", "mandi_name", "trade_date"])
        .reset_index(drop=True)
    )
    merged_clean.to_parquet(clean_file, index=False)

    aligned_df = align_daily_calendar(merged_clean)
    featured_df = build_features(aligned_df, horizons=FORECAST_HORIZONS_DAYS)
    featured_df.to_parquet(proc_path / "public_featured.parquet", index=False)

    new_max = pd.to_datetime(merged_clean["trade_date"]).max().normalize()
    return {
        "updated": True,
        "fetched_clean_rows": len(inc_clean),
        "total_clean_rows": len(merged_clean),
        "max_date": str(new_max.date()),
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest and normalize Agmarknet daily prices (INR/Kg) and arrivals."
    )
    parser.add_argument(
        "--mode",
        choices=("csv", "api", "web", "hf", "ceda", "auto", "both"),
        default="csv",
        help="Ingestion source: csv, api, web, hf, ceda, auto (CEDA->data.gov.in->csv), or both.",
    )
    parser.add_argument("--start-date", type=str, default=None, help="Optional YYYY-MM-DD start date (used by --mode ceda/auto).")
    parser.add_argument("--end-date", type=str, default=None, help="Optional YYYY-MM-DD end date (used by --mode ceda/auto).")
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=list(DEFAULT_HF_YEARS),
        help="Years to fetch when --mode hf is selected (default: 2021..2026).",
    )
    parser.add_argument("--csv-dir", type=Path, default=None, help="Directory with raw Agmarknet CSV/XLS/XLSX files.")
    parser.add_argument(
        "--sync-downloads",
        action="store_true",
        help="Copy verified Agmarknet exports from user Downloads into raw directory before ingesting.",
    )
    parser.add_argument("--downloads-dir", type=Path, default=None, help="Optional Downloads directory override.")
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

    if args.sync_downloads:
        sync_downloads_to_raw(downloads_dir=args.downloads_dir, raw_dir=args.csv_dir)

    result = ingest_agmarknet(
        mode=args.mode,
        csv_dir=args.csv_dir,
        price_unit=args.price_unit,
        years=args.years,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    logger.info(
        "Ingestion summary (mode=%s): %d clean rows | %d quarantined rows | %d unmatched mandi strings.",
        args.mode,
        len(result.clean_df),
        len(result.quarantine_df),
        len(result.unmatched_mandis),
    )
    if result.clean_df.empty and args.mode == "csv":
        print(format_manual_agmarknet_checklist())
    if not result.viability_df.empty:
        logger.info("Series viability report:\n%s", result.viability_df.to_string(index=False))

    if not args.no_save_processed:
        save_processed_ingestion(result, processed_dir=args.processed_dir)
    if args.write_db:
        write_to_postgres(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

