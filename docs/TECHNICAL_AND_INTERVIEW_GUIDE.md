# Technical & Interview Reference Guide

This guide connects every **simple, everyday English label** in the public dashboard ([v1_public/app.py](../v1_public/app.py)) to its **exact data-science term, formula, and source module**, explains how **zero data leakage** is enforced and verified, and gives ready-to-speak answers for buyers, traders, and technical interviewers.

---

## 1. Word-by-Word Mapping (Simple UI Term ↔ Exact Technical Term & Meaning)

### Top Summary Cards & Router

| Simple UI Term | Exact Technical Term(s) | Exact Formula / Logic & Code Location | Plain-English Meaning |
|---|---|---|---|
| **Starting Price** | `anchor_modal_kg` / Causal Anchor (`<= t - 1`) | Most recent settled daily modal price (`₹/Kg`) strictly prior to forecast origin date `t`: `modal.shift(1).ffill()` ([features.py](../v1_public/src/features.py)). | The last confirmed mandi closing price known **before** today's market opens. Serves as both the baseline reference and the starting point for reconstructed forecasts. |
| **Forecast Price** | Active Routed Prediction (`LightGBM` vs `Persistence` baseline) | **Best-Model Router** (`_select_best_model_route` in [app.py](../v1_public/app.py)): uses `LightGBM` (`anchor_modal_kg * exp(pred_log_ret)` or `anchor + pred_delta`) when `test_lgbm_mae_kg < test_persistence_mae_kg`; otherwise routes to `Persistence` (`anchor_modal_kg`). | The recommended price expected `7` or `14` calendar days later (`Target Date = t + H`). Automatically uses AI only on markets where AI has proven better accuracy on unseen dates. |
| **Direction Accuracy** | `dir_acc` / `directional_acc` (Test Directional Accuracy) | Share of held-out Test forecasts where `sign(pred_kg - anchor_kg) == sign(actual_kg - anchor_kg)` ([baselines.py](../v1_public/src/baselines.py), stored in `*_metrics.json` & [benchmark_summary.csv](../v1_public/artifacts/benchmark_summary.csv)). | Measures how often the AI's **Up / Down** call matched real market price moves on past unseen dates. |
| **Average Price Miss** | Held-Out Test `MAE` (vs `RMSE` and `MAPE`) | `MAE = mean(|actual_kg - pred_kg|)` in `₹/Kg`. (`RMSE = sqrt(mean((actual - pred)^2))` penalizes large shocks more heavily; `MAPE = mean(|actual - pred| / actual) * 100%`). | On average across unseen Test dates, how many rupees per kilogram the forecast missed the actual closing price by. Lower is better. |
| **Target Date** | Forecast Target Horizon (`t + H`) | `origin_date + pd.Timedelta(days=horizon_days)` (`7` or `14` days ahead). Actual outcome lookup checks the first open session with `trade_date >= t + H` (`_find_actual_target_outcome`). | The future date being predicted. If a mandi is closed on `t + H` (Sunday/holiday), actual verification uses the next open auction day. |

### Tabs & Deep-Dive Sections

| Simple UI Term | Exact Technical Term(s) | Exact Code / Artifact Location | Plain-English Meaning |
|---|---|---|---|
| **Price & Chart** | Interactive `plotly.graph_objects` Continuous Actual + Forecast Trajectory | `_build_price_and_forecast_figure` in [app.py](../v1_public/app.py); detailed metrics tucked under `Advanced Model Details (Optional)`. | Plots the continuous **Actual Market Price** line from 90 days before Start Date through and past Target Date (`t + H`) when settled data exists, alongside the dashed **Forecast Trajectory** for day-by-day hover comparison. |
| **Why Price Moves** | Local & Global `SHAP` (`TreeExplainer`) + `High vs. Low` Plain Guides | `explain_forecast`, `compute_global_shap`, `FEATURE_LABELS`, and `FACTOR_HIGH_LOW_NOTES` in [explain.py](../v1_public/src/explain.py). | Breaks the AI forecast into exact `₹/Kg` pushes and adds a plain **High vs. Low** note showing whether a high or low reading usually cools or lifts prices. |
| **Data & Fairness Check** | Purged Chronological Split Dates & Causal `.shift(1)` Feature Snapshot | `make_chronological_splits`, `FoldPreprocessor` ([splits.py](../v1_public/src/splits.py)); snapshot builder under `Advanced Model Details (Optional)` in [app.py](../v1_public/app.py). | Confirms zero future data entered features, and optionally lets technical reviewers inspect split cutoffs and lagged input values (`Not recorded` when absent). |
| **Saved Predictions** | Persistent Out-of-Sample Audit Ledger (`live_forecast_log.csv`) | `append_live_forecast_log`, `score_live_forecast_log`, `delete_live_forecast_rows`, `clear_live_forecast_log` ([app.py](../v1_public/app.py)). | Saves forecasts, lets you delete individual rows or clear all rows, and automatically resolves settled target dates (including April 2026 dates) to `Settled` with `Settled Date`, `Actual (Rs/Kg)`, and `Miss (Rs/Kg)`, keeping only genuine future targets as `Upcoming`. |

### "What Is Moving the Price" — Feature Dictionary & High-vs-Low Supply Guide

| Plain-English Driver | Technical Feature Name | Causal Formula (`<= t - 1`) | What High vs. Low Generally Means |
|---|---|---|---|
| **Recent price momentum** | `ret_1d`, `ret_7d`, `ret_14d`, `ret_30d` | Forward-filled settled price log-returns strictly shifted `>= 1` day before `t`: `ln(anchor_modal_kg / settled_lag_k)`. | **High** = prices climbed recently (uptrend momentum); **Low** = prices slid recently (softening). |
| **Rolling price levels & swings** | `roll_mean_7d`, `roll_mean_30d`, `roll_std_7d`, `roll_std_14d` | Rolling mean/std over `modal.shift(1)` (open days only, never filling closed holidays into rolling averages). | **High std** = choppy auction swings (higher uncertainty); **Low std** = steady pricing. |
| **Price jump vs 30-day average** | `price_zscore_30d` | `(anchor_modal_kg - roll_mean_30d) / roll_std_30d` using `<= t - 1` prices. | **High** = price jumped well above 30d norm (breakout or pullback risk); **Low** = dipped well below norm. |
| **Auction spread** | `intraday_range_pct_lag_1d` | Prior open day's `(max_price - min_price) / modal_price`, shifted `.shift(1)`. | **High** = wide spread between low/high quality bids; **Low** = uniform lot pricing. |
| **Arrival volume & supply surge** | `arrival_lag_1d_settled`, `arrival_roll_mean_7d`, `arrival_roll_mean_30d`, `arrival_surge_ratio` | `arrival_surge_ratio = arrival_roll_mean_7d / arrival_roll_mean_30d` computed over `arrivals.shift(1)` (`tonnes`). | **High (> 1.0)** = sudden supply glut arriving faster than normal (cools rallies); **Low (< 1.0)** = tight supply (supports firmer prices). |
| **Terminal market spread (Mumbai)** | `vashi_anchor_lag_1d`, `vashi_spread_kg`, `vashi_spread_pct` | Difference between Vashi APMC's causal `<= t - 1` price and the local mandi's causal anchor. | **High spread** = local mandi trades at a deep discount to Mumbai (room to catch up); **Low** = tight spread vs Mumbai. |
| **Nearby producing hubs' signals** | `peer_hub_ret_7d_lag_1d`, `peer_hub_ret_14d_lag_1d`, `peer_hub_arrival_surge_lag_1d`, `spread_vs_peer_hubs_pct_lag_1d` | Leave-one-out average of peer `producing_hub` mandis for the same commodity on `<= t - 1` (`Sangli`, `Nizamabad`, `Erode` for Turmeric; `Kalaburagi`, `Latur` for Tur Dal). | **High peer return** = regional rally; **High peer arrival surge** = regional glut pressure; **Low local spread** = discount value support. |
| **Seasonal harvest/lean cycle** | `doy_sin`, `doy_cos`, `day_of_week` | Fourier seasonal harmonics `sin(2π * day_of_year / 365.25)` and `cos(...)` encoding harvest vs lean-season timing smoothly across New Year boundaries. | Tracks recurring seasonal harvest supply waves vs off-season lean months. |
| **Multi-year seasonal history** | `seasonal_prior_ret_2y`, `seasonal_prior_ret_3y`, `seasonal_arrival_ratio` | Average 14-day return from the same calendar window `1–3` years earlier (`shift(364*k - 14)` vs `shift(364*k + 1)`), plus current 14d arrivals divided by multi-year same-week norm (`<= t - 1`). | **High seasonal return** = same calendar week usually rallied; **High seasonal arrival ratio** = heavier arrivals than past years' norm. |
| **Closed-market timing** | `market_open_flag`, `days_since_last_open_lag_1d` | Whether the mandi traded (`1`/`0`) and how many calendar days elapsed since the prior open auction before `t`. | **High gap days** = holiday backlog arriving on reopen; **1** = normal consecutive open days. |

---

## 2. Zero Data Leakage Proof

Data leakage happens when a model accidentally peeks at future prices or future arrivals during training, preprocessing, or feature construction. This project blocks leakage across **five independent layers**:

1. **Strict Causal Feature Lagging (`.shift(1)` Rule):**
   - In `_build_group_features` ([features.py](../v1_public/src/features.py)), **every** price, spread, volatility, and arrival calculation applies `.shift(1)` *before* any rolling window or forward-fill.
   - Example: On Monday after a closed Sunday, `anchor_modal_kg` equals Saturday's closing modal price—never Monday's own closing auction price.
   - Similarly, PostgreSQL analytical views ([sql/03_public_window_features.sql](../sql/03_public_window_features.sql)) enforce `ROWS BETWEEN ... AND 1 PRECEDING` and are checked by automated regex tests to forbid `CURRENT ROW` or `FOLLOWING`.
2. **Causal Cross-Mandi & Seasonal Baselines:**
   - Leave-one-out producing-hub features aggregate only `<= t - 1` series across peer hubs of the same commodity.
   - `Seasonal Naive` ([baselines.py](../v1_public/src/baselines.py)) computes `d_ref = t + H - 364` (always strictly in the past for `H = 7, 14`) and looks up settled prices strictly `<= d_ref`—never forward-filling into or past `d_ref`.
3. **Chronological Splits with Horizon Embargo (Purging):**
   - `make_chronological_splits` and `iter_purged_walk_forward_folds` ([splits.py](../v1_public/src/splits.py)) partition data strictly in time (`Train -> Validation -> Test`) and **purge** boundary training/validation rows whenever `origin_date + horizon_days >= next_split_start`.
   - This guarantees zero overlap between any training target window and any validation or held-out test date.
4. **No Test-Set Contamination (`refit_on_val_before_test=False` & Fold-Only Preprocessing):**
   - `FoldPreprocessor` fits median imputation and quantile clipping bounds **inside each training fold only** (`fit` on train fold, `transform` on val/test).
   - Hyperparameter presets (including L2 `"regression"` and L1 `"regression_l1"`) are screened strictly inside Train walk-forward CV + Validation (`_select_best_params` in [train.py](../v1_public/src/train.py)). The held-out Test set is untouched until the final evaluation, with `refit_on_val_before_test=False` by default.
5. **Automated Perturbation Tests in CI ([tests/test_no_leakage.py](../tests/test_no_leakage.py)):**
   - `test_future_perturbation_cannot_alter_production_features` multiplies all prices and arrivals `>= cutoff` by **10x** and asserts all `30` `FEATURE_COLUMNS` for rows `<= cutoff` remain bit-for-bit identical.
   - `test_cross_mandi_peer_hub_perturbation_cannot_leak_across_cutoff` multiplies peer hub `Nizamabad` future data `>= cutoff` by **10x** and asserts `Sangli` and `Vashi APMC` features `<= cutoff` remain bit-for-bit identical.
   - `test_test_split_never_affects_training_when_refit_false` ([tests/test_train_and_explain.py](../tests/test_train_and_explain.py)) corrupts Test-period prices by **5x** and verifies chosen hyperparameters and Validation metrics stay bit-for-bit identical.

---

## 3. Interview & Buyer Talking Points

### For Agricultural Buyers, Traders & Procurement Teams
- **What does this tool do in one sentence?**
  > "For major Turmeric and Tur Dal mandis, it looks at yesterday's settled price, recent mandi arrival surges, nearby producing hubs, and seasonal harvest timing to estimate where prices are heading 7 or 14 days out—and shows every prediction's historical track record side-by-side."
- **Why does `Persistence` (Steady Price) show up for some markets?**
  > "This public dashboard (`2021-01-01` to `2026-04-20`, `6,191` settled open-market rows) uses strictly historical mandi prices, arrival volumes, seasonality, and cross-mandi spreads—not external weather forecasts or macro inflation feeds. Because historical auction lags only beat Persistence on **4 of 14** pairs on held-out Test MAE (**Turmeric Sangli 14d**, **Turmeric Nizamabad 14d**, **Turmeric Erode 7d**, and **Tur Dal Kalaburagi 7d**), our Best-Model Router transparently defaults the other 10 pairs to the Steady-Price baseline instead of hiding weaker splits."
- **How do I know past results aren't cherry-picked or faked?**
  > "Every date shown is strictly out-of-sample, closed holidays are never faked into synthetic prices (`market_open_flag = 0`), and anyone can log a new forecast into **Saved Predictions** today and watch the dashboard automatically score the true miss once that future market date settles."

### For Technical & Data Science Interviewers
- **Why train on forward log-returns (`ln(P_{t+H} / P_{t-1})`) instead of raw `₹/Kg` prices?**
  > "Tree models like LightGBM cannot extrapolate above historical price ceilings. Predicting forward log-returns (or optional rupee deltas `target_delta_kg_{H}d`) makes targets stationary across multi-year commodity inflation regimes and reconstructs cleanly via `P_{t-1} * exp(y_hat)`."
- **What happened in your sliding-window ablation (`2021` vs `2022` vs `2023` start dates), and how did you iterate?**
  > "Trimming early years alone helped sample-rich inflationary hubs like Kalaburagi (`2.96 -> 1.86 ₹/Kg`), but starved sparser hubs like Sangli. Instead of merely shrinking the window, I pruned raw lagged price levels (`modal_lag_*_settled`), engineered strictly causal leave-one-out peer producing-hub features (`peer_hub_ret_*`, `peer_hub_arrival_surge`), and screened L1 (`regression_l1`) alongside L2 in walk-forward CV. That flipped Sangli 14d (`15.66 -> 11.62 ₹/Kg`), Nizamabad 14d (`7.69 -> 6.65`), Erode 7d (`7.27 -> 7.21`), and Kalaburagi 7d (`3.13 -> 2.96`) into clear Persistence beaters."
- **How do you handle closed auction days and non-trading Sundays?**
  > "We align onto a continuous daily calendar (`align_daily_calendar`) with `market_open_flag`, keep closed-day prices strictly `NaN` so rolling volatilities don't shrink artificially, exclude closed origins/targets during scoring (`get_feature_target_frames`), and resolve historical outcome checks onto the exact Target Date or nearest subsequent open auction day."
- **How do you prove there is zero future leakage?**
  > "Aside from chronological purged splits (`origin + H < next_split_start`), our CI runs automated `10x` future-perturbation tests across both single-mandi features and cross-mandi peer hubs, verifying bit-for-bit invariance at and before the cutoff `T`."
