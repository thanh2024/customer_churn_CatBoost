CREATE TABLE IF NOT EXISTS monitoring_runs (
    run_id uuid PRIMARY KEY,
    run_key text NOT NULL,
    period date NOT NULL CHECK (extract(day FROM period) = 1),
    batch_id uuid REFERENCES data_batches(batch_id),
    model_uri text NOT NULL,
    reference_version text NOT NULL,
    schema_version text NOT NULL,
    threshold double precision NOT NULL,
    status text NOT NULL CHECK (
        status IN ('drift', 'no_drift', 'no_validated_batch', 'ambiguous_batch',
                   'insufficient_data', 'invalid_data', 'error')
    ),
    current_rows bigint,
    drifted_columns integer,
    report_json_uri text,
    report_html_uri text,
    summary jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS monitoring_runs_completed_key
    ON monitoring_runs (run_key) WHERE status <> 'error';

CREATE INDEX IF NOT EXISTS monitoring_runs_by_period
    ON monitoring_runs (period, created_at DESC);
