"""PostgreSQL catalog for received Drive snapshots and sync attempts."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from uuid import UUID, uuid4

import psycopg

from churn_mlops.data_collection.google_drive import DriveFile

_SCAN_LOCK = 489713411209981210


@dataclass(frozen=True)
class StoredVersion:
    batch_id: UUID
    checksum: str
    md5: str
    drive_version: str | None
    size: int
    staged_path: str


class SyncHistory:
    def __init__(self, connection: psycopg.Connection):
        self.connection = connection

    def migrate(self, migration: Path) -> None:
        with self.connection.transaction():
            self.connection.execute("SELECT pg_advisory_xact_lock(%s)", (_SCAN_LOCK,))
            self.connection.execute(migration.read_text(encoding="utf-8"))

    def try_lock(self) -> bool:
        return self.connection.execute(
            "SELECT pg_try_advisory_lock(%s)", (_SCAN_LOCK,)
        ).fetchone()[0]

    def recover_interrupted(self) -> None:
        # The scan lock guarantees that no other collector is still writing these rows.
        self.connection.execute(
            """
            UPDATE drive_sync_attempts SET status = 'failed', finished_at = now(),
                error = 'scan interrupted before completion'
            WHERE status = 'started'
            """
        )

    def begin(
        self, scan_id: UUID, folder_id: str, file: DriveFile | None = None,
        kind: str | None = None, period: date | None = None,
    ) -> int:
        with self.connection.transaction():
            if file is not None:
                self.connection.execute(
                    """
                    INSERT INTO drive_files
                        (file_id, name, mime_type, size_bytes, drive_created_at,
                         drive_modified_at, drive_version, drive_md5, drive_sha256)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (file_id) DO UPDATE SET
                        name = excluded.name, mime_type = excluded.mime_type,
                        size_bytes = excluded.size_bytes, drive_created_at = excluded.drive_created_at,
                        drive_modified_at = excluded.drive_modified_at, drive_version = excluded.drive_version,
                        drive_md5 = excluded.drive_md5, drive_sha256 = excluded.drive_sha256,
                        last_seen_at = now()
                    """,
                    (file.file_id, file.name, file.mime_type, file.size, file.created_at,
                     file.modified_at, file.version, file.md5, file.sha256),
                )
            return self.connection.execute(
                """
                INSERT INTO drive_sync_attempts
                    (scan_id, folder_id, file_id, drive_version, kind, period, status)
                VALUES (%s, %s, %s, %s, %s, %s, 'started')
                RETURNING attempt_id
                """,
                (scan_id, folder_id, file.file_id if file else None,
                 file.version if file else None, kind, period),
            ).fetchone()[0]

    def versions(self, file_id: str, kind: str, period: date) -> list[StoredVersion]:
        rows = self.connection.execute(
            """
            SELECT batch_id, checksum, md5, drive_version, size_bytes, staged_path
            FROM drive_file_versions WHERE file_id = %s AND kind = %s AND period = %s
            ORDER BY collected_at DESC
            """,
            (file_id, kind, period),
        ).fetchall()
        return [StoredVersion(*row) for row in rows]

    def finish(self, attempt: int, status: str, batch_id: UUID | None = None,
               error: str | None = None) -> None:
        self.connection.execute(
            """
            UPDATE drive_sync_attempts
            SET status = %s, batch_id = %s, error = %s, finished_at = now()
            WHERE attempt_id = %s
            """,
            (status, batch_id, error, attempt),
        )

    def record_download(
        self, attempt: int, file: DriveFile, kind: str, period: date,
        sha256: str, md5: str, size: int, staged_path: str,
    ) -> None:
        with self.connection.transaction():
            batch_id = self.connection.execute(
                """
                INSERT INTO drive_file_versions
                    (batch_id, file_id, kind, period, checksum, md5,
                     drive_version, size_bytes, staged_path)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (file_id, kind, period, checksum) DO UPDATE SET
                    staged_path = excluded.staged_path, drive_version = excluded.drive_version
                RETURNING batch_id
                """,
                (uuid4(), file.file_id, kind, period, sha256, md5, file.version, size, staged_path),
            ).fetchone()[0]
            self.finish(attempt, "downloaded", batch_id)
