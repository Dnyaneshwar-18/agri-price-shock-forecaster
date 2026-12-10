-- =============================================================================
-- 03_public_window_features.sql
-- Target database: agri_intel
-- Strictly causal SQL window features (equivalent to .shift(1) in Pandas).
-- Every rolling average/volatility excludes CURRENT ROW (ends at 1 PRECEDING).
-- =============================================================================

CREATE OR REPLACE VIEW public_data.vw_causal_mandi_features AS
WITH base AS (
    SELECT
        f.trade_date,
        f.commodity_name,
        f.mandi_name,
        f.modal_price_kg,
        f.arrival_tonnes,
        f.market_open_flag,
        -- Causal lagged prices (available prior to trade_date t)
        LAG(f.modal_price_kg, 1)  OVER w AS modal_lag_1d,
        LAG(f.modal_price_kg, 7)  OVER w AS modal_lag_7d,
        LAG(f.modal_price_kg, 14) OVER w AS modal_lag_14d,
        -- Causal rolling stats: strictly 1 PRECEDING (never CURRENT ROW)
        AVG(f.modal_price_kg) OVER (
            PARTITION BY f.commodity_name, f.mandi_name
            ORDER BY f.trade_date
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS modal_roll_mean_7d,
        STDDEV_SAMP(f.modal_price_kg) OVER (
            PARTITION BY f.commodity_name, f.mandi_name
            ORDER BY f.trade_date
            ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
        ) AS modal_roll_std_14d,
        AVG(f.arrival_tonnes) OVER (
            PARTITION BY f.commodity_name, f.mandi_name
            ORDER BY f.trade_date
            ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS arrival_roll_mean_30d,
        LAG(f.arrival_tonnes, 1) OVER w AS arrival_lag_1d
    FROM public_data.fact_mandi_daily f
    WINDOW w AS (
        PARTITION BY f.commodity_name, f.mandi_name
        ORDER BY f.trade_date
    )
),
vashi_bench AS (
    SELECT
        trade_date,
        commodity_name,
        LAG(modal_price_kg, 1) OVER (
            PARTITION BY commodity_name
            ORDER BY trade_date
        ) AS vashi_modal_lag_1d
    FROM public_data.fact_mandi_daily
    WHERE mandi_name = 'Vashi APMC'
)
SELECT
    b.trade_date,
    b.commodity_name,
    b.mandi_name,
    b.market_open_flag,
    b.modal_price_kg AS target_modal_kg,
    b.modal_lag_1d,
    b.modal_lag_7d,
    b.modal_lag_14d,
    b.modal_roll_mean_7d,
    b.modal_roll_std_14d,
    b.arrival_lag_1d,
    b.arrival_roll_mean_30d,
    CASE
        WHEN b.arrival_roll_mean_30d > 0
            THEN b.arrival_lag_1d / b.arrival_roll_mean_30d
        ELSE NULL
    END AS arrival_surge_ratio_1d_vs_30d,
    -- Causal inter-mandi parity spread vs Vashi APMC (both lagged by 1 day)
    (v.vashi_modal_lag_1d - b.modal_lag_1d) AS vashi_spread_lag_1d_kg
FROM base b
LEFT JOIN vashi_bench v
    ON b.trade_date = v.trade_date
   AND b.commodity_name = v.commodity_name;

