# Project Decision Log — Agri-Commodity Price & Supply Risk Forecaster

A living Architecture & Modeling Decision Record (ADR) tracking every major choice, why we made it, what alternatives we rejected, and how it is verified.

---

## 1. Decision Index

| ID | Date | Area | Decision | Status | Summary Rationale |
|----|------|------|----------|--------|-------------------|
| ADR-001 | 2026-12-10 | Architecture | Hard split: `v1_public/` (deployed) vs. gitignored `private/` | Approved | Protects trading thresholds, freight/shrinkage economics & private signals while keeping Streamlit Cloud portfolio lightweight and free |
| ADR-002 | 2026-12-10 | Units & Quality | Standardize all prices to `₹/Kg` (`₹/Quintal ÷ 100`) & quarantine anomalies | Approved | Matches real-world trade/retail units and prevents silent deletion of genuine supply shocks |
| ADR-003 | 2026-12-10 | Target & Horizon | Forecast **7-day & 14-day ahead modal price (`₹/Kg`)** via **forward log-returns** | Approved | Matches physical mandi-to-Vashi transit & settlement cycles without 3d microstructure noise or 30d weather uncertainty |
| ADR-004 | 2026-12-10 | Validation | Chronological walk-forward CV + fixed holdout test + `market_open_flag` | Approved | Prevents temporal leakage and avoids scoring accuracy on closed/holiday synthetic rows |
| ADR-005 | 2026-12-10 | Modeling | LightGBM / HistGradientBoosting + Naive Baselines + SHAP (`TreeExplainer`) | Approved | Captures non-linear arrival shocks & inter-mandi spreads while providing exact per-prediction explanations |
| ADR-006 | 2026-12-10 | Leakage Policy | Mandatory `.shift(1)` features + `available_at <= t` point-in-time joins + CI test | Approved | Enforces strict causality automatically on every commit |
| ADR-007 | 2026-12-10 | Scope & Ingestion | Active hub × commodity matrix (15% viability gate) + dual API/CSV ingestion | Approved | Avoids modeling inactive/sparse mandi pairs; guarantees reproducible data loading with or without API uptime |
| ADR-008 | 2026-12-11 | Feature & Loss Engineering | Cross-mandi producing-hub lead-lag features, raw-lag pruning, `delta_kg` option & L1 screening | Approved | Mitigates cross-regime under-prediction observed in sliding-window ablation while keeping `<= 30` causal features |

---

## 2. Detailed Decision Records

### ADR-001: Hard Isolation Between `v1_public/` and `private/`
- **Context:** We need both a clean, zero-cost public portfolio app on Streamlit Cloud and a proprietary local trading assistant combining weather, PMFBY insurance, RSS policy news, trade/FX parity, and personal freight/commission/moisture thresholds.
- **Decision:** Keep `v1_public/` 100% self-contained on public Agmarknet price/arrival data, and keep `private/` strictly in `.gitignore` and never imported by `v1_public/`.
- **Alternatives Considered & Rejected:**
  - *Single repo with env-flag feature toggles:* Risks leaking proprietary business logic or breaking Streamlit Cloud builds when private dependencies/APIs fail.
  - *Two completely separate Git repos:* Duplicates calendar alignment, unit normalization, and leakage-testing infrastructure.
- **Verification:** `tests/test_public_isolation.py` runs in GitHub Actions and fails the build if any file inside `v1_public/` references `private/`.

### ADR-002: Price Conversion (`₹/Kg`) and Outlier Quarantine Policy
- **Context:** Agmarknet reports daily prices in `₹/Quintal` (`100 Kg`), whereas wholesale/retail buyers and spread calculators commonly reason in `₹/Kg`. Raw mandi feeds also occasionally contain decimal-shift typos or inverted `min > modal` entries.
- **Decision:** Convert all `min`, `modal`, and `max` prices to `₹/Kg` by dividing by `100.0`. Route structurally invalid rows (`min > modal`, `modal > max`, `price <= 0`, or single-day 800%+ decimal-shift spikes that immediately revert) to a quarantine log/table rather than silently dropping genuine price rallies.
- **Alternatives Considered & Rejected:**
  - *Keeping `₹/Quintal`:* Less intuitive for downstream landed-cost per kg comparisons.
  - *3-sigma outlier trimming:* Destroys real supply-shock peaks—the exact events this forecaster is meant to predict.
- **Verification:** `tests/test_units_and_calendar.py` enforces unit conversion and quarantine routing.

### ADR-003: 7-Day & 14-Day Horizons Trained on Forward Log-Returns
- **Context:** Daily mandi trading decisions require choosing a forecast horizon (`H`) and a target representation (raw price level vs. difference vs. log-return).
- **Decision:** Predict **7-day (`H=7`)** and **14-day (`H=14`)** ahead modal price (`₹/Kg`), training models on forward log-returns `ln(P_{t+H} / P_{t-1})` (evaluated strictly on open market days where `market_open_flag = 1`) and converting predictions back via `P_{t-1} * exp(y_hat)`.
- **Why 7d / 14d (and why not 3d or 30d):**
  - **Matches real physical mandi-to-Vashi cycles:** Dispatching, grading, trucking, and settling Turmeric or Tur Dal from producing hubs (Sangli, Nizamabad, Erode, Kalaburagi, Latur) to Vashi APMC (Navi Mumbai) typically spans **4–10 days** (plus 1–2 week inventory holding).
  - **Why not 3-day (`3d`):** 1–3 day swings are dominated by local auction microstructure, truck arrival timing, and holiday bunching—too noisy to trade profitably after freight and mandi commission.
  - **Why not 30-day (`30d`):** At 30+ days out, unmodeled future monsoon shifts, sudden government export/import duty notifications, or MSP/stock-limit announcements dominate historical mandi lag signals, degrading `v1_public` signal-to-noise ratio.
  - **Why forward log-returns:** Stabilizes variance across inflation regimes (e.g., Tur moving from `₹65/Kg` to `₹150/Kg`) and lets tree models generalize relative shock sizes across years.
- **Alternatives Considered & Rejected:** Predicting raw price `P_{t+H}` directly (trees cannot extrapolate outside historical training price ceilings!).

### ADR-004 & ADR-006: Chronological Validation & Anti-Leakage Enforcement
- **Context:** Time-series tabular models easily achieve artificially low error when random splits, unshifted rolling means, or post-dated external reports leak future information.
- **Decision:** Enforce `TimeSeriesSplit` / fixed calendar holdouts, `.shift(1)` prior to all rolling windows, fold-only scaler/imputer fitting, `available_at <= forecast_origin` joins in `v2_private`, and an automated perturbation test in CI.
- **Verification:** `tests/test_no_leakage.py` perturbs future prices `>= T` and asserts features strictly `< T` remain bit-for-bit identical.

### ADR-007: Active Commodity × Mandi Matrix & Dual-Source Ingestion
- **Context:** Not every hub trades both Turmeric and Tur Dal at meaningful daily liquidity, and `data.gov.in` API uptime/rate limits can fluctuate.
- **Decision:**
  - Model only active `(commodity, mandi)` pairs passing a **>= 15% open-day trading density gate**:
    - **Turmeric:** Sangli, Nizamabad, Erode, and Vashi APMC.
    - **Tur Dal (Arhar):** Kalaburagi, Latur, and Vashi APMC.
  - Support **both** automated `data.gov.in` API pulls (via `.env`) **and** manual Agmarknet 2.0 CSV/XLSX drop-ins under `v1_public/data/raw/` using one shared cleaning & normalization contract.
- **Alternatives Considered & Rejected:**
  - *Forcing all 12 pairs (2 × 6):* Injects zero-liquidity noise from inactive mandis (e.g., Turmeric at Latur).
  - *API-only ingestion:* Breaks reproducibility if `data.gov.in` throttles or changes pagination mid-project.

### ADR-008: Sliding-Window Ablation Findings, Cross-Mandi Producing-Hub Features & L1 Screening
- **Empirical Sliding-Window Ablation (`--val-start 2024-06-01 --test-start 2025-02-01 --min-train-days 45`, `refit_on_val_before_test=False`):**
  Comparing identical Held-Out Test MAE (`₹/Kg`) across `--train-start 2021-01-01`, `2022-06-01`, and `2023-06-01` revealed mixed regime sensitivity rather than a monotonic improvement from shrinking history:
  - **Turmeric (`Sangli` 14d, n=47):** Persistence `14.79` vs LightGBM `14.51` (`2021-01-01`), `16.16` (`2022-06-01`), skipped at `2023-06-01` (`41 < 45` rows).
  - **Turmeric (`Sangli` 7d, n=41):** Persistence `9.17` vs LightGBM `15.64` (`2021-01-01`), `11.96` (`2022-06-01`), skipped at `2023-06-01` (`44 < 45` rows).
  - **Turmeric (`Nizamabad` 7d/14d, n=109/111):** Persistence `7.02 / 8.16` vs LightGBM `7.07 / 8.95` (`2021`), `8.41 / 9.40` (`2022`), `7.81 / 8.29` (`2023`).
  - **Turmeric (`Vashi APMC` 7d/14d, n=119/119):** Persistence `4.20 / 6.13` vs LightGBM `8.68 / 10.73` (`2021`), `17.21 / 9.88` (`2022`), `9.17 / 13.53` (`2023`).
  - **Tur Dal (`Kalaburagi` 7d/14d, n=18/13):** Persistence `1.65 / 1.44` vs LightGBM `2.96 / 4.50` (`2021`), `2.06 / 2.86` (`2022`), `1.86 / 1.85` (`2023`) — monotonically improved as stale low-price training rows were trimmed.
  - **Tur Dal (`Latur` 7d/14d, n=86/90):** Persistence `1.66 / 1.59` vs LightGBM `2.15 / 2.79` (`2021`), `2.61 / 5.27` (`2022`), `2.31 / 5.12` (`2023`).
  - **Tur Dal (`Vashi APMC` 7d/14d, n=160/156):** Persistence `1.70 / 3.21` vs LightGBM `2.52 / 5.00` (`2021`), `3.00 / 4.84` (`2022`), `4.46 / 8.13` (`2023`).
  - **Root Diagnosis:** Dropping early years hurts sample-starved hubs (`Sangli`, `Vashi APMC` Tur Dal) while raw lagged price levels (`modal_lag_7d_settled`, `modal_lag_14d_settled`, `modal_lag_30d_settled`) still encourage tree splits tied to historical price ceilings. Moreover, terminal markets (`Vashi APMC`) lacked upstream producing-hub momentum and arrival surges.
- **Decision:**
  1. **Prune raw price lags:** Remove `modal_lag_7d_settled`, `modal_lag_14d_settled`, and `modal_lag_30d_settled` from `FEATURE_COLUMNS` (keeping them only as internal series to compute stationary `ret_*` log-returns).
  2. **Add 4 strictly causal (`<= t - 1`) leave-one-out producing-hub features (30 total features):** `peer_hub_ret_7d_lag_1d`, `peer_hub_ret_14d_lag_1d`, `peer_hub_arrival_surge_lag_1d`, and `spread_vs_peer_hubs_pct_lag_1d`, computed across peer `CANONICAL_MANDIS` with `role == "producing_hub"` for the same `(commodity_name, trade_date)`.
  3. **Support additive `delta_kg` framing (`--target-mode delta_kg`):** Keep `"log_return"` as default alongside optional `target_delta_kg_{H}d = target_modal_kg_{H}d - anchor_modal_kg` reconstructed via `implied_price_from_delta()` and direct SHAP rupee impacts.
  4. **L1 MAE objective screening:** Add `"objective": "regression_l1"` candidates to `DEFAULT_PARAM_GRID` screened strictly via purged Train walk-forward CV + Validation (never Test).
- **Verification:** `tests/test_no_leakage.py::test_cross_mandi_peer_hub_perturbation_cannot_leak_across_cutoff` perturbs `Nizamabad` future prices and arrivals (`>= cutoff`) by 10x and asserts `Sangli` and `Vashi APMC` features `<= cutoff` stay bit-for-bit unchanged.

---

## 3. Baseline & Model Benchmark Ledger

Canonical end-to-end benchmarks are written automatically to `v1_public/artifacts/benchmark_summary.csv` on every `python -m v1_public.src.run_pipeline --mode csv --write-db` run. See `ADR-008` above for the sliding-window (`2021` / `2022` / `2023`) Held-Out Test ablation ledger.

