"""Tests for ingest_agmarknet CLI/merging and end-to-end run_pipeline execution."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from v1_public.src.ingest_agmarknet import ingest_agmarknet
from v1_public.src.ingest_agmarknet import main as ingest_main
from v1_public.src.run_pipeline import main as pipeline_main


def _write_synthetic_agmarknet_csv(csv_path: Path, days: int = 480) -> None:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    rows: list[dict] = []
    for dt in dates:
        if dt.day_of_week == 6:
            continue
        step = (dt - dates[0]).days
        seasonal = 6.0 * np.sin(2.0 * np.pi * step / 365.25)
        for mandi, base_q in (("Sangli", 14000.0), ("Vashi APMC", 15500.0)):
            modal_q = base_q + seasonal * 100.0 + step * 1.5 + float(rng.normal(0.0, 80.0))
            rows.append(
                {
                    "Arrival Date": dt.strftime("%d/%m/%Y"),
                    "Commodity": "Turmeric",
                    "Market Name": mandi,
                    "Min Price (Rs./Quintal)": round(modal_q - 400.0, 2),
                    "Modal Price (Rs./Quintal)": round(modal_q, 2),
                    "Max Price (Rs./Quintal)": round(modal_q + 400.0, 2),
                    "Arrivals (Tonnes)": round(85.0 + (step % 15) * 3.0, 2),
                }
            )
    pd.DataFrame(rows).to_csv(csv_path, index=False)


class TestPipelineCLI(unittest.TestCase):
    def test_ingest_cli_csv_mode_saves_processed_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            proc_dir = tmp / "processed"
            raw_dir.mkdir()
            _write_synthetic_agmarknet_csv(raw_dir / "turmeric.csv", days=30)

            rc = ingest_main(
                [
                    "--mode",
                    "csv",
                    "--csv-dir",
                    str(raw_dir),
                    "--processed-dir",
                    str(proc_dir),
                ]
            )
            self.assertEqual(rc, 0)
            clean_pq = proc_dir / "public_clean.parquet"
            self.assertTrue(clean_pq.exists())
            df = pd.read_parquet(clean_pq)
            self.assertTrue((df["modal_price_kg"] > 100.0).all())
            self.assertTrue((df["source_mode"] == "agmarknet_csv").all())

    def test_ingest_both_mode_deduplicates_overlapping_dates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir)
            pd.DataFrame(
                [
                    {
                        "Arrival Date": "01/03/2026",
                        "Commodity": "Turmeric",
                        "Market Name": "Sangli",
                        "Min Price (Rs./Quintal)": 13000,
                        "Modal Price (Rs./Quintal)": 14000,
                        "Max Price (Rs./Quintal)": 15000,
                        "Arrivals (Tonnes)": 50.0,
                    },
                    {
                        "Arrival Date": "02/03/2026",
                        "Commodity": "Turmeric",
                        "Market Name": "Sangli",
                        "Min Price (Rs./Quintal)": 13100,
                        "Modal Price (Rs./Quintal)": 14100,
                        "Max Price (Rs./Quintal)": 15100,
                        "Arrivals (Tonnes)": 60.0,
                    },
                ]
            ).to_csv(raw_dir / "hist.csv", index=False)

            mock_api_df = pd.DataFrame(
                [
                    # Overlaps 02/03/2026 -> must NOT double-count arrivals
                    {
                        "arrival_date": "2026-03-02",
                        "commodity": "Turmeric",
                        "market": "Sangli",
                        "min_price": 13100,
                        "modal_price": 14150,
                        "max_price": 15200,
                        "arrivals": 60.0,
                        "source_mode": "data_gov_api",
                    },
                    {
                        "arrival_date": "2026-03-03",
                        "commodity": "Turmeric",
                        "market": "Sangli",
                        "min_price": 13200,
                        "modal_price": 14200,
                        "max_price": 15200,
                        "arrivals": 70.0,
                        "source_mode": "data_gov_api",
                    },
                ]
            )
            with patch("v1_public.src.ingest_agmarknet.fetch_from_data_gov_api", return_value=mock_api_df):
                res = ingest_agmarknet(mode="both", csv_dir=raw_dir)

            self.assertEqual(len(res.clean_df), 3)
            march_2 = res.clean_df[res.clean_df["trade_date"] == pd.Timestamp("2026-03-02")].iloc[0]
            self.assertAlmostEqual(float(march_2["arrival_tonnes"]), 60.0)
            self.assertEqual(str(march_2["source_mode"]), "data_gov_api")

    def test_run_pipeline_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            proc_dir = tmp / "processed"
            art_dir = tmp / "artifacts"
            raw_dir.mkdir()
            _write_synthetic_agmarknet_csv(raw_dir / "turmeric_long.csv", days=460)

            rc = pipeline_main(
                [
                    "--mode",
                    "csv",
                    "--csv-dir",
                    str(raw_dir),
                    "--horizons",
                    "7",
                    "--processed-dir",
                    str(proc_dir),
                    "--output-dir",
                    str(art_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((proc_dir / "public_featured.parquet").exists())
            self.assertTrue((art_dir / "benchmark_summary.csv").exists())
            self.assertTrue((art_dir / "turmeric_sangli_7d.joblib").exists())

            metrics_json = json.loads((art_dir / "turmeric_sangli_7d_metrics.json").read_text(encoding="utf-8"))
            self.assertFalse(metrics_json["refit_on_val_before_test"])


if __name__ == "__main__":
    unittest.main()

