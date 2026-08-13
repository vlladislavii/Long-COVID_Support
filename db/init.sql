-- ============================================================
-- Long-COVID Digital Phenotyping Platform
-- TimescaleDB Initialization Script
-- ============================================================

-- Enable TimescaleDB extension
CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ============================================================
-- patients table
-- ============================================================
CREATE TABLE IF NOT EXISTS patients (
    id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    age              INT CHECK (age > 0 AND age < 120),
    sex              VARCHAR(10) CHECK (sex IN ('male', 'female', 'other')),
    onset_date       DATE,
    severity_cluster VARCHAR(20) CHECK (severity_cluster IN ('mild', 'moderate', 'severe')),
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================
-- measurements hypertable (time-series, partitioned by time)
-- ============================================================
CREATE TABLE IF NOT EXISTS measurements (
    time             TIMESTAMPTZ      NOT NULL,
    patient_id       UUID             NOT NULL REFERENCES patients(id) ON DELETE CASCADE,

    -- Wearable signals
    heart_rate       FLOAT,           -- bpm
    hrv_rmssd        FLOAT,           -- ms (Root Mean Square of Successive Differences)
    spo2             FLOAT,           -- % oxygen saturation
    skin_temp        FLOAT,           -- °C delta from personal 7-day baseline
    resp_rate        FLOAT,           -- breaths per minute
    steps            INT,             -- step count per 5-min window
    activity_level   FLOAT,           -- MET-equivalent intensity (0–8 scale)
    sleep_stage      VARCHAR(10),     -- 'wake', 'light', 'deep', 'rem'
    sleep_duration   FLOAT            -- hours (daily aggregate, forward-filled)
);

-- Convert to TimescaleDB hypertable (partitioned by 1-week chunks)
SELECT create_hypertable('measurements', 'time', chunk_time_interval => INTERVAL '1 week', if_not_exists => TRUE);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_measurements_patient_time ON measurements (patient_id, time DESC);
CREATE INDEX IF NOT EXISTS idx_measurements_time ON measurements (time DESC);

-- ============================================================
-- symptoms table (patient-reported outcomes)
-- ============================================================
CREATE TABLE IF NOT EXISTS symptoms (
    id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id   UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    reported_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- 0–10 Likert scale
    fatigue      SMALLINT CHECK (fatigue BETWEEN 0 AND 10),
    pain         SMALLINT CHECK (pain BETWEEN 0 AND 10),
    brain_fog    SMALLINT CHECK (brain_fog BETWEEN 0 AND 10),   -- cognitive symptom proxy

    pem_event    BOOLEAN NOT NULL DEFAULT FALSE,  -- ground-truth PEM label
    notes        TEXT
);

CREATE INDEX IF NOT EXISTS idx_symptoms_patient_time ON symptoms (patient_id, reported_at DESC);

-- ============================================================
-- predictions table (model outputs)
-- ============================================================
CREATE TABLE IF NOT EXISTS predictions (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id      UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    predicted_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Risk scores per forecast horizon
    risk_12h        FLOAT CHECK (risk_12h BETWEEN 0 AND 1),
    risk_24h        FLOAT CHECK (risk_24h BETWEEN 0 AND 1),
    risk_48h        FLOAT CHECK (risk_48h BETWEEN 0 AND 1),
    uncertainty     FLOAT,           -- MC Dropout std dev (mean across horizons)

    model_version   VARCHAR(64),
    shap_values     JSONB            -- {"heart_rate": 0.12, "hrv_rmssd": 0.34, ...}
);

CREATE INDEX IF NOT EXISTS idx_predictions_patient_time ON predictions (patient_id, predicted_at DESC);

-- ============================================================
-- anomalies table (detected physiological anomalies)
-- ============================================================
CREATE TABLE IF NOT EXISTS anomalies (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_id      UUID NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    detected_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    signal          VARCHAR(64),     -- e.g. 'hrv_rmssd', 'spo2'
    anomaly_score   FLOAT,           -- reconstruction error (higher = more anomalous)
    threshold       FLOAT,           -- patient-specific threshold at detection time
    is_confirmed    BOOLEAN          -- NULL = unreviewed, TRUE/FALSE = clinician-reviewed
);

CREATE INDEX IF NOT EXISTS idx_anomalies_patient_time ON anomalies (patient_id, detected_at DESC);
