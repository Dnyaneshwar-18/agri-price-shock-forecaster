"""Tests for ingest_agmarknet CLI/merging and end-to-end run_pipeline execution."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import requests

from v1_public.src.ingest_agmarknet import (
    CedaRateLimitError,
    fetch_from_ceda_api,
    ingest_agmarknet,
    sync_downloads_to_raw,
)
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

    def test_html_wrapped_xls_and_downloads_sync(self) -> None:
        html_xls = """<!DOCTYPE html>
        <html><body>
        <table id="cphBody_GridPriceData">
          <tr>
            <th>Sl no.</th><th>District Name</th><th>Market Name</th><th>Commodity</th>
            <th>Variety</th><th>Min Price (Rs./Quintal)</th><th>Max Price (Rs./Quintal)</th>
            <th>Modal Price (Rs./Quintal)</th><th>Price Date</th>
          </tr>
          <tr>
            <td>1</td><td>Sangli</td><td>Sangli</td><td>Turmeric</td>
            <td>Finger</td><td>13000</td><td>15000</td><td>14000</td><td>05 Mar 2026</td>
          </tr>
          <tr>
            <td>2</td><td>Latur</td><td>Latur</td><td>Arhar (Tur/Red Gram)(Whole)</td>
            <td>Red</td><td>9800</td><td>10600</td><td>10200</td><td>05 Mar 2026</td>
          </tr>
        </table></body></html>"""

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dl_dir = tmp / "Downloads"
            raw_dir = tmp / "raw"
            dl_dir.mkdir()

            (dl_dir / "Agmarknet_Price_Report.xls").write_text(html_xls, encoding="utf-8")
            # Unrelated personal spreadsheet must NOT be copied
            pd.DataFrame({"expense": ["rent"], "amount": [12000]}).to_csv(dl_dir / "personal.csv", index=False)

            copied = sync_downloads_to_raw(downloads_dir=dl_dir, raw_dir=raw_dir)
            self.assertEqual(len(copied), 1)
            self.assertEqual(copied[0].name, "Agmarknet_Price_Report.xls")
            self.assertFalse((raw_dir / "personal.csv").exists())

            res = ingest_agmarknet(mode="csv", csv_dir=raw_dir)
            self.assertEqual(len(res.clean_df), 2)
            turmeric_row = res.clean_df[res.clean_df["commodity_name"] == "Turmeric"].iloc[0]
            self.assertAlmostEqual(float(turmeric_row["modal_price_kg"]), 140.0)
            self.assertTrue(pd.isna(turmeric_row["arrival_tonnes"]))

    def test_web_mode_prints_checklist_on_gate_or_timeout(self) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "<html><form><input name='__VIEWSTATE' /><div class='captcha'>Verify</div></form></html>"

        with tempfile.TemporaryDirectory() as tmpdir:
            buf = io.StringIO()
            with (
                patch("v1_public.src.ingest_agmarknet.requests.get", return_value=mock_resp),
                redirect_stdout(buf),
            ):
                res = ingest_agmarknet(mode="web", csv_dir=tmpdir)
            self.assertTrue(res.clean_df.empty)
            self.assertIn("1-Minute Manual Agmarknet 2.0 Export Checklist", buf.getvalue())

            buf_timeout = io.StringIO()
            with (
                patch("v1_public.src.ingest_agmarknet.requests.get", side_effect=requests.ReadTimeout("timed out")),
                redirect_stdout(buf_timeout),
            ):
                res_timeout = ingest_agmarknet(mode="web", csv_dir=tmpdir)
            self.assertIn("Sangli", buf_timeout.getvalue())
            self.assertIn("Kalaburagi", buf_timeout.getvalue())
            self.assertTrue(res_timeout.clean_df.empty)

    def test_hf_mode_filters_and_saves_historical_csv(self) -> None:
        sample_parquet_df = pd.DataFrame(
            [
                {
                    "Arrival_Date": "2026-04-10",
                    "Market": "Sangli APMC",
                    "Commodity": "Turmeric",
                    "Variety": "Finger",
                    "Min_Price": 13500.0,
                    "Max_Price": 15500.0,
                    "Modal_Price": 14500.0,
                },
                {
                    "Arrival_Date": "2026-04-10",
                    "Market": "Mumbai APMC",
                    "Commodity": "Arhar Dal (Tur Dal)",
                    "Variety": "Desi",
                    "Min_Price": 10000.0,
                    "Max_Price": 11200.0,
                    "Modal_Price": 10600.0,
                },
                {
                    "Arrival_Date": "2026-04-10",
                    "Market": "Kalburgi",
                    "Commodity": "Arhar (Tur/Red Gram)(Whole)",
                    "Variety": "Red",
                    "Min_Price": 9400.0,
                    "Max_Price": 10200.0,
                    "Modal_Price": 9800.0,
                },
                # Non-target row must be filtered out before saving CSV
                {
                    "Arrival_Date": "2026-04-10",
                    "Market": "Delhi",
                    "Commodity": "Wheat",
                    "Variety": "Dara",
                    "Min_Price": 2400.0,
                    "Max_Price": 2600.0,
                    "Modal_Price": 2500.0,
                },
            ]
        )
        parquet_bytes = sample_parquet_df.to_parquet(index=False)
        mock_resp = MagicMock()
        mock_resp.content = parquet_bytes
        mock_resp.raise_for_status.return_value = None

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_dir = tmp / "raw"
            proc_dir = tmp / "processed"
            with patch("v1_public.src.ingest_agmarknet.requests.get", return_value=mock_resp):
                rc = ingest_main(
                    [
                        "--mode",
                        "hf",
                        "--years",
                        "2026",
                        "--csv-dir",
                        str(raw_dir),
                        "--processed-dir",
                        str(proc_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            saved_csv = raw_dir / "hf_agmarknet_historical.csv"
            self.assertTrue(saved_csv.exists())
            raw_saved = pd.read_csv(saved_csv)
            self.assertEqual(len(raw_saved), 3)
            self.assertNotIn("Wheat", set(raw_saved["Commodity"]))

            clean_pq = pd.read_parquet(proc_dir / "public_clean.parquet")
            self.assertEqual(set(clean_pq["mandi_name"]), {"Sangli", "Vashi APMC", "Kalaburagi"})
            self.assertTrue(clean_pq["arrival_tonnes"].isna().all())

    def test_ceda_mode_merges_prices_and_quantities_and_auto_cascades(self) -> None:
        def _fake_ceda_request(method: str, url: str, headers: dict, json: dict | None = None, timeout: int = 30) -> MagicMock:
            self.assertIn("Bearer ", headers.get("Authorization", ""))
            resp = MagicMock()
            resp.status_code = 200
            resp.raise_for_status.return_value = None
            if url.endswith("/agmarknet/commodities"):
                resp.json.return_value = {"output": {"data": [{"commodity_id": 39, "commodity_name": "Turmeric"}]}}
            elif url.endswith("/agmarknet/geographies"):
                resp.json.return_value = {
                    "output": {
                        "data": [
                            {
                                "census_state_id": 27,
                                "census_state_name": "Maharashtra",
                                "census_district_id": 531,
                                "census_district_name": "Sangli",
                            }
                        ]
                    }
                }
            elif url.endswith("/agmarknet/markets"):
                self.assertEqual(json["indicator"], "price")
                self.assertIsInstance(json["state_id"], int)
                self.assertIsInstance(json["district_id"], int)
                resp.json.return_value = {
                    "output": {
                        "data": [
                            {
                                "census_state_id": 27,
                                "census_district_id": 531,
                                "market_id": 174,
                                "market_name": "Sangli",
                            }
                        ]
                    }
                }
            elif url.endswith("/agmarknet/prices"):
                self.assertEqual(json["from_date"], "2026-04-01")
                self.assertEqual(json["to_date"], "2026-04-02")
                self.assertEqual(json["district_id"], [531])
                self.assertEqual(json["market_id"], [174])
                resp.json.return_value = {
                    "output": {
                        "data": [
                            {
                                "date": "2026-04-01T00:00:00.000Z",
                                "commodity_id": 39,
                                "census_state_id": 27,
                                "census_district_id": 531,
                                "market_id": 174,
                                "min_price": 13500,
                                "modal_price": 14500,
                                "max_price": 15500,
                            }
                        ]
                    }
                }
            elif url.endswith("/agmarknet/quantities"):
                self.assertEqual(json["from_date"], "2026-04-01")
                self.assertEqual(json["market_id"], [174])
                resp.json.return_value = {
                    "output": {
                        "data": [
                            {
                                "date": "2026-04-01T00:00:00.000Z",
                                "commodity_id": 39,
                                "market_id": 174,
                                "quantity": 125.5,
                            }
                        ]
                    }
                }
            else:
                resp.json.return_value = {}
            return resp

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir)
            with (
                patch.dict(os.environ, {"CEDA_API_KEY": "test_ceda_key"}, clear=False),
                patch("v1_public.src.ingest_agmarknet.requests.request", side_effect=_fake_ceda_request),
            ):
                res = ingest_agmarknet(
                    mode="ceda",
                    csv_dir=raw_dir,
                    start_date="2026-04-01",
                    end_date="2026-04-02",
                )
            backup_csv = raw_dir / "ceda_agmarknet_historical.csv"
            self.assertTrue(backup_csv.exists())
            backup_df = pd.read_csv(backup_csv)
            self.assertEqual(len(backup_df), 1)
            self.assertAlmostEqual(float(backup_df.iloc[0]["arrival_tonnes"]), 125.5)

        self.assertEqual(len(res.clean_df), 1)
        row = res.clean_df.iloc[0]
        self.assertEqual(row["mandi_name"], "Sangli")
        self.assertAlmostEqual(float(row["modal_price_kg"]), 145.0)
        self.assertAlmostEqual(float(row["arrival_tonnes"]), 125.5)
        self.assertEqual(row["source_mode"], "ceda_api")

        # Verify --mode auto cascades: CEDA fails -> data.gov.in fails -> local CSV succeeds
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir)
            _write_synthetic_agmarknet_csv(raw_dir / "fallback.csv", days=10)
            with (
                patch.dict(
                    os.environ,
                    {"CEDA_API_KEY": "bad_key", "DATA_GOV_API_KEY": "bad_key"},
                    clear=False,
                ),
                patch("v1_public.src.ingest_agmarknet.fetch_from_ceda_api", side_effect=RuntimeError("ceda down")),
                patch("v1_public.src.ingest_agmarknet.fetch_from_data_gov_api", side_effect=requests.ReadTimeout("timeout")),
            ):
                auto_res = ingest_agmarknet(mode="auto", csv_dir=raw_dir)
            self.assertFalse(auto_res.clean_df.empty)
            self.assertTrue((auto_res.clean_df["source_mode"] == "agmarknet_csv").all())

    def test_ceda_metadata_cache_and_rate_limit_fail_fast(self) -> None:
        called_urls: list[str] = []

        def _fake_request(method: str, url: str, headers: dict, json: dict | None = None, timeout: int = 30) -> MagicMock:
            called_urls.append(url)
            resp = MagicMock()
            resp.status_code = 200
            resp.headers = {"Ratelimit-Remaining": "35"}
            resp.raise_for_status.return_value = None
            if url.endswith("/agmarknet/commodities"):
                resp.json.return_value = {"output": {"data": [{"commodity_id": 39, "commodity_name": "Turmeric"}]}}
            elif url.endswith("/agmarknet/geographies"):
                resp.json.return_value = {
                    "output": {
                        "data": [
                            {
                                "census_state_id": 27,
                                "census_state_name": "Maharashtra",
                                "census_district_id": 531,
                                "census_district_name": "Sangli",
                            }
                        ]
                    }
                }
            elif url.endswith("/agmarknet/markets"):
                resp.json.return_value = {
                    "output": {"data": [{"market_id": 174, "market_name": "Sangli"}]}
                }
            elif url.endswith("/agmarknet/prices"):
                resp.json.return_value = {
                    "output": {
                        "data": [
                            {
                                "date": "2026-04-01",
                                "market_id": 174,
                                "min_price": 13000,
                                "modal_price": 14000,
                                "max_price": 15000,
                            }
                        ]
                    }
                }
            elif url.endswith("/agmarknet/quantities"):
                resp.json.return_value = {"output": {"data": [{"date": "2026-04-01", "market_id": 174, "quantity": 50.0}]}}
            return resp

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_backup = Path(tmpdir) / "ceda_backup.csv"
            with patch("v1_public.src.ingest_agmarknet.requests.request", side_effect=_fake_request):
                # Cold run hits commodities, geographies, markets, prices, quantities (5 calls)
                fetch_from_ceda_api(
                    api_key="test_key",
                    start_date="2026-04-01",
                    end_date="2026-04-02",
                    save_csv_path=csv_backup,
                    pace_sec=0.0,
                )
                self.assertEqual(len(called_urls), 5)
                self.assertTrue((Path(tmpdir) / "_ceda_metadata_cache.json").exists())

                called_urls.clear()
                # Warm run skips commodities, geographies, markets (only 2 calls: prices + quantities)
                fetch_from_ceda_api(
                    api_key="test_key",
                    start_date="2026-04-01",
                    end_date="2026-04-02",
                    save_csv_path=csv_backup,
                    pace_sec=0.0,
                )
                self.assertEqual(len(called_urls), 2)
                self.assertTrue(all(u.endswith(("/prices", "/quantities")) for u in called_urls))

        # Hourly 429 with Retry-After > 15s fails fast on attempt #1 without retrying
        called_429: list[str] = []

        def _fake_429(*args, **kwargs) -> MagicMock:
            called_429.append("hit")
            r = MagicMock()
            r.status_code = 429
            r.headers = {"Retry-After": "2966", "Ratelimit-Remaining": "0"}
            return r

        with (
            patch("v1_public.src.ingest_agmarknet.requests.request", side_effect=_fake_429),
            self.assertRaises(CedaRateLimitError),
        ):
            fetch_from_ceda_api(api_key="test_key", save_csv_path=None, pace_sec=0.0)
        self.assertEqual(len(called_429), 1)

    def test_mixed_schema_csv_files_concatenate_without_duplicate_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = Path(tmpdir)
            # CEDA-style CSV headers
            pd.DataFrame(
                [
                    {
                        "trade_date": "2026-04-01",
                        "commodity": "Turmeric",
                        "market": "Sangli",
                        "min_price": 13000,
                        "modal_price": 14000,
                        "max_price": 15000,
                        "arrival_tonnes": 42.0,
                    }
                ]
            ).to_csv(raw_dir / "ceda_part.csv", index=False)
            # HuggingFace-style CSV headers (different casing/names, no arrival_tonnes)
            pd.DataFrame(
                [
                    {
                        "Arrival_Date": "2026-04-02",
                        "Market": "Sangli APMC",
                        "Commodity": "Turmeric",
                        "Min_Price": 13100,
                        "Max_Price": 15100,
                        "Modal_Price": 14100,
                    }
                ]
            ).to_csv(raw_dir / "hf_part.csv", index=False)

            res = ingest_agmarknet(mode="csv", csv_dir=raw_dir)
            self.assertEqual(len(res.clean_df), 2)
            self.assertAlmostEqual(float(res.clean_df.iloc[0]["arrival_tonnes"]), 42.0)
            self.assertTrue(pd.isna(res.clean_df.iloc[1]["arrival_tonnes"]))


if __name__ == "__main__":
    unittest.main()

