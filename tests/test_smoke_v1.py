"""End-to-end smoke test for v1_public config and CSV fallback ingestion."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from v1_public.config import ACTIVE_COMMODITY_MANDIS, CANONICAL_MANDIS
from v1_public.src.ingest_agmarknet import ingest_agmarknet


class TestSmokeV1(unittest.TestCase):
    def test_active_matrix_references_canonical_mandis(self) -> None:
        for commodity, mandis in ACTIVE_COMMODITY_MANDIS.items():
            self.assertTrue(mandis, f"No mandis defined for {commodity}")
            for mandi in mandis:
                self.assertIn(mandi, CANONICAL_MANDIS)

    def test_csv_fallback_ingestion_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample_agmarknet.csv"
            pd.DataFrame(
                [
                    {
                        "Reported Date": "10/03/2026",
                        "Commodity": "Turmeric",
                        "Market Name": "Erode",
                        "Min Price (Rs./Quintal)": 13500,
                        "Modal Price (Rs./Quintal)": 14500,
                        "Max Price (Rs./Quintal)": 15500,
                        "Arrivals (Tonnes)": 90,
                    },
                    {
                        "Reported Date": "10/03/2026",
                        "Commodity": "Tur Dal",
                        "Market Name": "Latur",
                        "Min Price (Rs./Quintal)": 9800,
                        "Modal Price (Rs./Quintal)": 10200,
                        "Max Price (Rs./Quintal)": 10600,
                        "Arrivals (Tonnes)": 140,
                    },
                ]
            ).to_csv(csv_path, index=False)

            res = ingest_agmarknet(prefer_api=False, csv_dir=tmpdir)
            self.assertEqual(len(res.clean_df), 2)
            self.assertTrue((res.clean_df["market_open_flag"] == 1).all())
            self.assertTrue((res.clean_df["source_mode"] == "agmarknet_csv").all())


if __name__ == "__main__":
    unittest.main()

