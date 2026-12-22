CREATE TABLE IF NOT EXISTS drive_files (
    file_id text PRIMARY KEY,
    name text NOT NULL,
    mime_type text NOT NULL,
    size_bytes bigint,
    drive_created_at timestamptz,
    drive_modified_at timestamptz,
    drive_version text,
    drive_md5 text,
    drive_sha256 text,
    last_seen_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS drive_file_versions (
    batch_id uuid PRIMARY KEY,
    file_id text NOT NULL REFERENCES drive_files(file_id),
    kind text NOT NULL CHECK (kind IN ('features', 'labels')),
    period date NOT NULL CHECK (extract(day FROM period) = 1),
    checksum text NOT NULL,
    md5 text NOT NULL,
    drive_version text,
    size_bytes bigint NOT NULL,
    staged_path text NOT NULL,
    collected_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (file_id, kind, period, checksum)
);

CREATE INDEX IF NOT EXISTS drive_versions_by_file_and_month
    ON drive_file_versions (file_id, kind, period);

CREATE TABLE IF NOT EXISTS drive_sync_attempts (
    attempt_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    scan_id uuid NOT NULL,
    folder_id text NOT NULL,
    file_id text REFERENCES drive_files(file_id),
    drive_version text,
    kind text,
    period date,
    batch_id uuid REFERENCES drive_file_versions(batch_id),
    status text NOT NULL CHECK (
        status IN ('started', 'downloaded', 'unchanged', 'changed_during_download', 'failed')
    ),
    error text,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz
);

CREATE INDEX IF NOT EXISTS drive_attempts_by_file
    ON drive_sync_attempts (file_id, attempt_id DESC);
