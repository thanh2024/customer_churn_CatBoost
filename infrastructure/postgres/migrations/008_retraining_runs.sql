CREATE TABLE IF NOT EXISTS retraining_runs (
    retraining_key text PRIMARY KEY,
    monitoring_run_id uuid NOT NULL REFERENCES monitoring_runs(run_id),
    batch_id uuid NOT NULL REFERENCES data_batches(batch_id),
    baseline_uri text NOT NULL,
    mlflow_run_id text NOT NULL UNIQUE,
    summary jsonb NOT NULL,
    completed_at timestamptz NOT NULL DEFAULT now()
);
