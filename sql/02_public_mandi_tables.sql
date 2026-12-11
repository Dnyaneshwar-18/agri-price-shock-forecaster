-- =============================================================================
-- 02_public_mandi_tables.sql
-- Target database: agri_intel
-- Daily cleaned mandi fact table (INR/Kg) and anomaly quarantine audit table.
-- =============================================================================

CREATE TABLE IF NOT EXISTS public_data.fact_mandi_daily (
    trade_date          DATE NOT NULL,
    commodity_name      TEXT NOT NULL REFERENCES public_data.dim_commodity(commodity_name),
    mandi_name          TEXT NOT NULL REFERENCES public_data.dim_mandi(mandi_name),
    min_price_kg        NUMERIC(10, 2),
    modal_price_kg      NUMERIC(10, 2),
    max_price_kg        NUMERIC(10, 2),
    arrival_tonnes      NUMERIC(12, 3),
    market_open_flag    SMALLINT NOT NULL CHECK (market_open_flag IN (0, 1)),
    source_mode         TEXT NOT NULL CHECK (source_mode IN ('data_gov_api', 'agmarknet_csv', 'ceda_api')),
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (trade_date, commodity_name, mandi_name)
);

CREATE INDEX IF NOT EXISTS idx_fact_mandi_lookup
    ON public_data.fact_mandi_daily (commodity_name, mandi_name, trade_date);

CREATE TABLE IF NOT EXISTS public_data.quarantine_mandi_rows (
    quarantine_id       BIGSERIAL PRIMARY KEY,
    trade_date          DATE,
    raw_commodity       TEXT,
    raw_mandi           TEXT,
    min_price_raw       NUMERIC(12, 2),
    modal_price_raw     NUMERIC(12, 2),
    max_price_raw       NUMERIC(12, 2),
    arrival_raw         NUMERIC(12, 3),
    quarantine_reason   TEXT NOT NULL,
    source_mode         TEXT NOT NULL,
    quarantined_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

