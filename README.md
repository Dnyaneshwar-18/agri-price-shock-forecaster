# Agri-Commodity Price & Supply Risk Forecaster

Forecasting 7-day and 14-day ahead modal prices (`₹/Kg`) and supply-shock risk for **Turmeric** and **Tur Dal (Arhar)** across India's key producing mandis and terminal consumption market (**Sangli, Nizamabad, Erode, Kalaburagi, Latur, and Vashi APMC**).

## Strict Architecture Split

1. **`v1_public/` (Public Portfolio & Streamlit Cloud App)**
   - Uses **only** public historical Agmarknet / `data.gov.in` daily prices (`₹/Kg`) and arrivals.
   - Strictly causal `.shift(1)` lagged price/arrival/spread/seasonality features + LightGBM + SHAP `TreeExplainer`.
   - Zero dependency on `private/` or external live APIs at runtime.
2. **`private/` (Local-Only Proprietary Engine — Strictly Gitignored)**
   - Adds point-in-time (`available_at <= t`) Open-Meteo rainfall/weather anomalies, PMFBY insurance/acreage, Google News/PIB RSS alerts, UN Comtrade/FAOSTAT trade & USD/INR parity, and private freight/commission/moisture thresholds.
   - Never committed to Git or deployed publicly.

## Quick Setup (Windows PowerShell)

1. Copy `.env.example` to `.env` and fill in your free `data.gov.in` API key and local PostgreSQL credentials.
2. Install dev dependencies:
   ```powershell
   pip install -r requirements-dev.txt
   ```
3. Run automated smoke, unit, anti-leakage, and isolation tests:
   ```powershell
   pytest tests/
   ```

See [PROJECT_DECISION_LOG.md](PROJECT_DECISION_LOG.md) for all architecture and modeling decisions.

