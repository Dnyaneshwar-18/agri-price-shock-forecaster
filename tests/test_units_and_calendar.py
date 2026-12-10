"""Tests for price unit conversion (Rs/Kg), spelling normalization, quarantine, and viability gate."""

from __future__ import annotations

import unittest

import pandas as pd

from v1_public.src.ingest_agmarknet import normalize_and_clean_agmarknet


class TestUnitsAndCleaning(unittest.TestCase):
    def test_quintal_to_kg_and_spelling_normalization(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "Arrival Date": "01/03/2026",
                    "Commodity": "Arhar (Tur/Red Gram)(Whole)",
                    "Market Name": "Gulbarga",
                    "Min Price (Rs./Quintal)": 9500,
                    "Modal Price (Rs./Quintal)": 10000,
                    "Max Price (Rs./Quintal)": 10500,
                    "Arrivals (Tonnes)": 120.5,
                },
                {
                    "Arrival Date": "01/03/2026",
                    "Commodity": "Turmeric",
                    "Market Name": "Navi Mumbai",
                    "Min Price (Rs./Quintal)": 14000,
                    "Modal Price (Rs./Quintal)": 15000,
                    "Max Price (Rs./Quintal)": 16000,
                    "Arrivals (Tonnes)": 40.0,
                },
                # Inactive pair (Turmeric at Latur) should be filtered out by ADR-007 matrix
                {
                    "Arrival Date": "01/03/2026",
                    "Commodity": "Turmeric",
                    "Market Name": "Latur",
                    "Min Price (Rs./Quintal)": 12000,
                    "Modal Price (Rs./Quintal)": 13000,
                    "Max Price (Rs./Quintal)": 14000,
                    "Arrivals (Tonnes)": 5.0,
                },
            ]
        )
        res = normalize_and_clean_agmarknet(raw)
        self.assertEqual(len(res.clean_df), 2)
        tur_row = res.clean_df[res.clean_df["commodity_name"] == "Tur Dal"].iloc[0]
        self.assertEqual(tur_row["mandi_name"], "Kalaburagi")
        self.assertAlmostEqual(tur_row["modal_price_kg"], 100.00)
        self.assertAlmostEqual(tur_row["min_price_kg"], 95.00)
        self.assertAlmostEqual(tur_row["max_price_kg"], 105.00)

        vashi_row = res.clean_df[res.clean_df["commodity_name"] == "Turmeric"].iloc[0]
        self.assertEqual(vashi_row["mandi_name"], "Vashi APMC")
        self.assertAlmostEqual(vashi_row["modal_price_kg"], 150.00)

    def test_quarantine_inverted_bounds_and_reversible_decimal_spike(self) -> None:
        raw = pd.DataFrame(
            [
                # Normal day 1
                {
                    "arrival_date": "2026-03-01",
                    "commodity": "Turmeric",
                    "market": "Sangli",
                    "min_price": 13000,
                    "modal_price": 14000,
                    "max_price": 15000,
                    "arrivals": 50,
                },
                # Isolated 10x decimal shift typo on day 2 that reverts on day 3
                {
                    "arrival_date": "2026-03-02",
                    "commodity": "Turmeric",
                    "market": "Sangli",
                    "min_price": 130000,
                    "modal_price": 140000,
                    "max_price": 150000,
                    "arrivals": 50,
                },
                # Normal day 3
                {
                    "arrival_date": "2026-03-03",
                    "commodity": "Turmeric",
                    "market": "Sangli",
                    "min_price": 13200,
                    "modal_price": 14200,
                    "max_price": 15100,
                    "arrivals": 55,
                },
                # Inverted min > modal row
                {
                    "arrival_date": "2026-03-04",
                    "commodity": "Turmeric",
                    "market": "Sangli",
                    "min_price": 16000,
                    "modal_price": 14000,
                    "max_price": 17000,
                    "arrivals": 20,
                },
            ]
        )
        res = normalize_and_clean_agmarknet(raw)
        self.assertEqual(len(res.clean_df), 2)
        reasons = set(res.quarantine_df["quarantine_reason"])
        self.assertIn("inverted_price_bounds", reasons)
        self.assertIn("reversible_decimal_shift_spike", reasons)


if __name__ == "__main__":
    unittest.main()

