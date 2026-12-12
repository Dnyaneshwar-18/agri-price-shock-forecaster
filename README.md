# Agri-Commodity Price & Supply Risk Forecaster

7-day and 14-day ahead modal price (`₹/Kg`) forecasting for **Turmeric** and **Tur Dal (Arhar)** across active Indian wholesale hubs (**Sangli, Nizamabad, Erode, Kalaburagi, Latur, and Vashi APMC**).

---

## Architecture & Scope Transparency

1. **`v1_public/` (Public Portfolio & Streamlit Community Cloud App)**
   - **Real Data Scope:** Trained and evaluated on real historical Agmarknet / CEDA records (`2021-01-01` through `2026-04-20`, `6,191` settled open-market observations across `7` active commodity × mandi series).
   - **Features Used:** Driven **strictly** by historical mandi modal/min/max prices (`₹/Kg`), arrival volumes (`tonnes`), calendar seasonality, Vashi APMC terminal spreads, and leave-one-out peer producing-hub signals—**not** external weather forecasts or macro inflation feeds.
   - **Zero Data Leakage:** All features apply `.shift(1)` before rolling/ffill calculations; chronological Train / Validation / Test splits purge horizon overlap (`origin + H < next_split_start`, `refit_on_val_before_test=False`).
   - **Honest Champion/Baseline Routing:** Automatically selects LightGBM where it beats the Persistence baseline on held-out Test MAE (`4/14` series) and transparently falls back to Persistence where steady pricing wins (`10/14` series).
2. **`private/` (Local-Only Trading Engine — Strictly Gitignored)**
   - Proprietary external signals (point-in-time district weather anomalies, crop insurance statistics, RSS news, trade/FX parity, and landed-cost thresholds) remain strictly local in `.gitignore` and never enter `v1_public/`.

---

## Verified Held-Out Test Benchmarks (`v1_public/artifacts/benchmark_summary.csv`)

All metrics below are computed strictly out-of-sample (`refit_on_val_before_test=False`, `target_mode=log_return`, evaluated in `₹/Kg`):

| Commodity | Mandi | Horizon | Test Start | LightGBM Test MAE (`₹/Kg`) | Persistence Test MAE (`₹/Kg`) | Seasonal Naive Test MAE (`₹/Kg`) | Active Dashboard Route |
|---|---|---:|---|---:|---:|---:|---|
| Turmeric | Sangli | 7d | `2024-07-01` | `11.9880` | **`10.5574`** | `39.4016` | Persistence (Steady Price) |
| Turmeric | **Sangli** | **14d** | `2025-01-13` | **`11.6158`** | `15.6550` | `43.2678` | **LightGBM Forecast** |
| Turmeric | Nizamabad | 7d | `2025-05-22` | `8.3129` | **`6.8390`** | `25.2101` | Persistence (Steady Price) |
| Turmeric | **Nizamabad** | **14d** | `2025-05-20` | **`6.6483`** | `7.6877` | `23.8641` | **LightGBM Forecast** |
| Turmeric | **Erode** | **7d** | `2024-01-30` | **`7.2071`** | `7.2713` | `79.1549` | **LightGBM Forecast** |
| Turmeric | Erode | 14d | `2023-12-14` | `9.9083` | **`9.1104`** | `77.5336` | Persistence (Steady Price) |
| Turmeric | Vashi APMC | 7d | `2025-02-07` | `4.7310` | **`4.2373`** | `27.9661` | Persistence (Steady Price) |
| Turmeric | Vashi APMC | 14d | `2025-02-04` | `8.8000` | **`5.9322`** | `27.2669` | Persistence (Steady Price) |
| Tur Dal | **Kalaburagi** | **7d** | `2024-07-06` | **`2.9608`** | `3.1304` | `14.0510` | **LightGBM Forecast** |
| Tur Dal | Kalaburagi | 14d | `2024-06-28` | `4.8632` | **`4.0716`** | `14.2519` | Persistence (Steady Price) |
| Tur Dal | Latur | 7d | `2025-01-16` | `2.0672` | **`1.6869`** | `36.9160` | Persistence (Steady Price) |
| Tur Dal | Latur | 14d | `2025-01-16` | `3.2892` | **`1.6135`** | `37.3428` | Persistence (Steady Price) |
| Tur Dal | Vashi APMC | 7d | `2025-02-21` | `1.8020` | **`1.7662`** | `37.7987` | Persistence (Steady Price) |
| Tur Dal | Vashi APMC | 14d | `2025-02-13` | `3.7224` | **`3.2895`** | `37.6908` | Persistence (Steady Price) |

---

## Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (ensuring [requirements.txt](requirements.txt), [.streamlit/config.toml](.streamlit/config.toml), [v1_public/data/processed/public_featured.parquet](v1_public/data/processed/public_featured.parquet), and [v1_public/artifacts/](v1_public/artifacts/) are committed).
2. Open [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Configure deployment settings:
   - **Repository:** your GitHub repo (`agri-price-shock-forecaster`)
   - **Branch:** `main`
   - **Main file path:** `v1_public/app.py`
4. *(Optional)* Add `CEDA_API_KEY = "..."` in **App settings -> Secrets** if you want the sidebar **Refresh Live Agmarknet Data** button enabled in production; otherwise the app runs standalone using the committed [public_featured.parquet](v1_public/data/processed/public_featured.parquet) and saved LightGBM artifacts.

---

## Local Development Setup (Windows PowerShell)

1. Activate your environment and install development + test dependencies:
   ```powershell
   conda activate agri-env
   pip install -r requirements-dev.txt
   ```
2. Run the dashboard locally:
   ```powershell
   streamlit run v1_public/app.py
   ```
3. Run automated lint, smoke, anti-leakage, isolation, and UI tests:
   ```powershell
   ruff check v1_public tests
   pytest -v tests/
   ```

See [PROJECT_DECISION_LOG.md](PROJECT_DECISION_LOG.md) and [docs/TECHNICAL_AND_INTERVIEW_GUIDE.md](docs/TECHNICAL_AND_INTERVIEW_GUIDE.md) for architecture decisions, feature definitions, and leakage verification details.
