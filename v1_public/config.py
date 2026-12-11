"""Canonical public configuration for v1_public.

Contains ONLY public domain constants: target commodities, canonical mandi names,
spelling normalization maps, forecast horizons, unit conversions, and viability gates.
Never store credentials, private trading thresholds, or private/ imports here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V1_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = V1_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = V1_ROOT / "data" / "processed"
ARTIFACTS_DIR = V1_ROOT / "artifacts"

# Unit conversion: Agmarknet reports Rs/Quintal (1 Quintal = 100 Kg)
QUINTAL_TO_KG_DIVISOR: float = 100.0

# Forecast horizons (calendar days ahead) aligned with physical mandi->Vashi cycle (ADR-003)
FORECAST_HORIZONS_DAYS: tuple[int, ...] = (7, 14)

# Series viability gate: minimum share of open calendar days with reported trades (ADR-007)
MIN_TRADING_DAY_COVERAGE: float = 0.15

# Single-day jump multiplier threshold flagged as probable decimal-shift entry typo if reverted next day
DECIMAL_SHIFT_SPIKE_RATIO: float = 8.0


@dataclass(frozen=True)
class MandiSpec:
    canonical_name: str
    state: str
    district: str
    role: str  # "producing_hub" | "terminal_benchmark"


CANONICAL_MANDIS: dict[str, MandiSpec] = {
    "Sangli": MandiSpec("Sangli", "Maharashtra", "Sangli", "producing_hub"),
    "Nizamabad": MandiSpec("Nizamabad", "Telangana", "Nizamabad", "producing_hub"),
    "Erode": MandiSpec("Erode", "Tamil Nadu", "Erode", "producing_hub"),
    "Kalaburagi": MandiSpec("Kalaburagi", "Karnataka", "Kalaburagi", "producing_hub"),
    "Latur": MandiSpec("Latur", "Maharashtra", "Latur", "producing_hub"),
    "Vashi APMC": MandiSpec("Vashi APMC", "Maharashtra", "Thane", "terminal_benchmark"),
}

# Active Commodity x Mandi modeling matrix (ADR-007)
ACTIVE_COMMODITY_MANDIS: dict[str, tuple[str, ...]] = {
    "Turmeric": ("Sangli", "Nizamabad", "Erode", "Vashi APMC"),
    "Tur Dal": ("Kalaburagi", "Latur", "Vashi APMC"),
}

# Spelling normalization maps (lowercased stripped strings -> canonical name)
COMMODITY_ALIASES: dict[str, str] = {
    "turmeric": "Turmeric",
    "turmeric (raw)": "Turmeric",
    "turmeric (finger)": "Turmeric",
    "turmeric (bulb)": "Turmeric",
    "haldi": "Turmeric",
    "arhar (tur/red gram)(whole)": "Tur Dal",
    "arhar (tur/red gram)": "Tur Dal",
    "arhar dal(tur dal)": "Tur Dal",
    "arhar dal (tur dal)": "Tur Dal",
    "arhar dal": "Tur Dal",
    "tur dal": "Tur Dal",
    "tur": "Tur Dal",
    "red gram": "Tur Dal",
    "pigeon pea": "Tur Dal",
}

MANDI_ALIASES: dict[str, str] = {
    "sangli": "Sangli",
    "sangli apmc": "Sangli",
    "sangli(phule market)": "Sangli",
    "sangli (phule market)": "Sangli",
    "sangli (phule, bhajipura market) apmc": "Sangli",
    "nizamabad": "Nizamabad",
    "nizamabad apmc": "Nizamabad",
    "erode": "Erode",
    "erode apmc": "Erode",
    "erode (u.p.)": "Erode",
    "kalaburagi": "Kalaburagi",
    "kalaburagi apmc": "Kalaburagi",
    "gulbarga": "Kalaburagi",
    "gulbarga apmc": "Kalaburagi",
    "kalburgi": "Kalaburagi",
    "kalburgi apmc": "Kalaburagi",
    "latur": "Latur",
    "latur apmc": "Latur",
    "latur(murud)": "Latur",
    "latur (murud)": "Latur",
    "latur(murud) apmc": "Latur",
    "latur (murud) apmc": "Latur",
    "vashi": "Vashi APMC",
    "vashi apmc": "Vashi APMC",
    "vashi new mumbai apmc": "Vashi APMC",
    "navi mumbai": "Vashi APMC",
    "mumbai": "Vashi APMC",
    "mumbai apmc": "Vashi APMC",
    "mumbai (vashi)": "Vashi APMC",
    "vashi (navi mumbai)": "Vashi APMC",
}

