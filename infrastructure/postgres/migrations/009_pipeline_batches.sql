CREATE TABLE IF NOT EXISTS pipeline_batches (
    batch_id uuid PRIMARY KEY REFERENCES data_batches(batch_id),
    progress jsonb NOT NULL,
    completed boolean NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
