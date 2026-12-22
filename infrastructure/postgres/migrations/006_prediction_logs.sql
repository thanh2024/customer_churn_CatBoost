CREATE TABLE IF NOT EXISTS prediction_logs (
    prediction_id uuid PRIMARY KEY,
    customer_id text,
    snapshot_date date,
    model_name text NOT NULL,
    model_version text NOT NULL,
    model_run_id text NOT NULL,
    probability double precision NOT NULL CHECK (probability BETWEEN 0 AND 1),
    threshold double precision NOT NULL CHECK (threshold BETWEEN 0 AND 1),
    prediction smallint NOT NULL CHECK (prediction IN (0, 1)),
    predicted_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (prediction = CASE WHEN probability > threshold THEN 1 ELSE 0 END)
);

CREATE INDEX IF NOT EXISTS prediction_logs_by_model_time
    ON prediction_logs (model_name, model_version, predicted_at DESC);

CREATE INDEX IF NOT EXISTS prediction_logs_by_customer_snapshot
    ON prediction_logs (customer_id, snapshot_date)
    WHERE customer_id IS NOT NULL;
