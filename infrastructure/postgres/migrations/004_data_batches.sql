CREATE TABLE IF NOT EXISTS data_batches (
    batch_id uuid PRIMARY KEY,
    drive_batch_id uuid REFERENCES drive_file_versions(batch_id),
    kind text NOT NULL CHECK (kind IN ('training', 'features', 'labels')),
    period date,
    checksum text NOT NULL,
    raw_key text NOT NULL,
    processed_key text,
    report_key text NOT NULL,
    quarantine_key text,
    record_count bigint,
    status text NOT NULL CHECK (status IN ('validated', 'quarantined')),
    schema_version text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS data_batches_by_period ON data_batches (kind, period, status);
