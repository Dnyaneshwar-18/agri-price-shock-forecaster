-- =============================================================================
-- 01_init_public_schema.sql
-- Target database: agri_intel
-- Initializes the public_data schema and core dimension tables.
-- =============================================================================

CREATE SCHEMA IF NOT EXISTS public_data;

CREATE TABLE IF NOT EXISTS public_data.dim_commodity (
    commodity_id    SMALLSERIAL PRIMARY KEY,
    commodity_name  TEXT NOT NULL UNIQUE,
    unit_standard   TEXT NOT NULL DEFAULT 'INR_per_kg'
);

CREATE TABLE IF NOT EXISTS public_data.dim_mandi (
    mandi_id        SMALLSERIAL PRIMARY KEY,
    mandi_name      TEXT NOT NULL UNIQUE,
    state_name      TEXT NOT NULL,
    district_name   TEXT NOT NULL,
    market_role     TEXT NOT NULL CHECK (market_role IN ('producing_hub', 'terminal_benchmark'))
);

CREATE TABLE IF NOT EXISTS public_data.dim_calendar (
    cal_date        DATE PRIMARY KEY,
    year_num        SMALLINT NOT NULL,
    month_num       SMALLINT NOT NULL,
    week_of_year    SMALLINT NOT NULL,
    day_of_week     SMALLINT NOT NULL, -- ISO: 1=Mon .. 7=Sun
    is_sunday       BOOLEAN NOT NULL
);

-- Seed canonical commodities (ADR-007)
INSERT INTO public_data.dim_commodity (commodity_name, unit_standard)
VALUES
    ('Turmeric', 'INR_per_kg'),
    ('Tur Dal',  'INR_per_kg')
ON CONFLICT (commodity_name) DO NOTHING;

-- Seed canonical mandis (ADR-007)
INSERT INTO public_data.dim_mandi (mandi_name, state_name, district_name, market_role)
VALUES
    ('Sangli',     'Maharashtra', 'Sangli',     'producing_hub'),
    ('Nizamabad',  'Telangana',   'Nizamabad',  'producing_hub'),
    ('Erode',      'Tamil Nadu',  'Erode',      'producing_hub'),
    ('Kalaburagi', 'Karnataka',   'Kalaburagi', 'producing_hub'),
    ('Latur',      'Maharashtra', 'Latur',      'producing_hub'),
    ('Vashi APMC', 'Maharashtra', 'Thane',      'terminal_benchmark')
ON CONFLICT (mandi_name) DO NOTHING;

