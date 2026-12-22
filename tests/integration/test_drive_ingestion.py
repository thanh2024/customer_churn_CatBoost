from dataclasses import replace
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from psycopg import sql

from churn_mlops.data_collection.google_drive import DriveFile
from churn_mlops.data_collection.ingestion import collect
from churn_mlops.data_collection.scheduler import connect_database
from churn_mlops.storage.metadata import SyncHistory


def snapshot(file_id, name, contents, version="1"):
    return DriveFile(
        file_id, name, "text/csv", len(contents), version=version,
        sha256=hashlib.sha256(contents).hexdigest(),
        md5=hashlib.md5(contents, usedforsecurity=False).hexdigest(),
        parents=("test-folder",),
    )


class FakeDrive:
    folder_id = "test-folder"

    def __init__(self):
        self.files = {}
        self.downloads = []
        self.failed = set()
        self.post_download_metadata = {}
        self.list_error = False

    def put(self, file, contents):
        self.files[file.file_id] = (file, contents)

    def list_files(self):
        if self.list_error:
            raise OSError("fake connection error")
        for file, _ in self.files.values():
            yield file

    def metadata(self, file_id):
        return self.post_download_metadata.get(file_id, self.files[file_id][0])

    def download(self, file_id, output):
        self.downloads.append(file_id)
        if file_id in self.failed:
            raise OSError("fake transient error")
        output.write(self.files[file_id][1])


@unittest.skipUnless(os.environ.get("DRIVE_TEST_POSTGRES") == "1", "requires PostgreSQL")
class CollectorIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.admin = connect_database()
        self.addCleanup(self.admin.close)
        self.schema = sql.Identifier(f"drive_test_{uuid4().hex}")
        self.admin.execute(sql.SQL("CREATE SCHEMA {}").format(self.schema))
        self.addCleanup(self.admin.execute, sql.SQL("DROP SCHEMA {} CASCADE").format(self.schema))
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.spool = Path(self.temp.name)
        self.drive = FakeDrive()
        self.admin.execute(sql.SQL("SET search_path TO {}").format(self.schema))
        migration = Path("infrastructure/postgres/migrations/003_drive_collection.sql")
        SyncHistory(self.admin).migrate(migration)
        SyncHistory(self.admin).migrate(migration)

    def scan(self):
        with connect_database() as connection:
            connection.execute(sql.SQL("SET search_path TO {}").format(self.schema))
            return collect(self.drive, SyncHistory(connection), self.spool)

    def attempts(self):
        return self.admin.execute(
            "SELECT file_id, status FROM drive_sync_attempts ORDER BY attempt_id"
        ).fetchall()

    def versions(self):
        return self.admin.execute(
            """
            SELECT file_id, period, staged_path, batch_id, checksum
            FROM drive_file_versions ORDER BY collected_at, file_id
            """
        ).fetchall()

    def test_new_duplicate_names_unchanged_modified_and_reverted(self):
        name = "churn_features_2026-02.csv"
        first = snapshot("id-a", name, b"x\n1\n")
        second = snapshot("id-b", name, b"x\n1\n")
        self.drive.put(first, b"x\n1\n")
        self.drive.put(second, b"x\n1\n")
        self.drive.put(snapshot("ignored", "churn_features_2026-13.csv", b"x\n1\n"), b"x\n1\n")
        self.assertEqual(self.scan(), {"downloaded": 2, "ignored": 1})
        self.drive.put(replace(first, version="2"), b"x\n1\n")
        self.assertEqual(self.scan(), {"unchanged": 2, "ignored": 1})
        edited = snapshot("id-a", name, b"x\n2\n", version="3")
        self.drive.put(edited, b"x\n2\n")
        self.assertEqual(self.scan(), {"downloaded": 1, "unchanged": 1, "ignored": 1})
        self.drive.put(replace(first, version="4"), b"x\n1\n")
        self.assertEqual(self.scan(), {"unchanged": 2, "ignored": 1})
        self.assertEqual(self.drive.downloads, ["id-a", "id-b", "id-a"])
        rows = self.versions()
        self.assertEqual(len(rows), 3)
        self.assertEqual([str(row[1]) for row in rows], ["2026-02-01"] * 3)
        self.assertEqual(len({row[2] for row in rows}), 3)
        self.assertEqual((self.spool / rows[0][2]).read_bytes(), b"x\n1\n")
        self.assertEqual((self.spool / rows[2][2]).read_bytes(), b"x\n2\n")
        self.assertEqual(rows[2][4], edited.sha256)
        self.assertEqual(len(self.attempts()), 8)

    def test_labels_retry_integrity_and_local_repair(self):
        name = "churn_labels_2026-03.csv"
        file = snapshot("id-a", name, b"churn\n1\n")
        self.drive.put(file, b"churn\n0\n")
        self.assertEqual(self.scan(), {"changed_during_download": 1})
        self.drive.put(file, b"churn\n1\n")
        self.drive.post_download_metadata[file.file_id] = replace(file, version="2")
        self.assertEqual(self.scan(), {"changed_during_download": 1})
        self.drive.post_download_metadata.clear()
        self.drive.failed.add(file.file_id)
        self.assertEqual(self.scan(), {"failed": 1})
        self.assertEqual(self.versions(), [])
        self.assertEqual(list(self.spool.rglob(".download-*")), [])
        self.drive.failed.clear()
        self.assertEqual(self.scan(), {"downloaded": 1})
        (_, _, path, first_batch, _), = self.versions()
        self.assertTrue(path.startswith("labels/2026-03/"))
        (self.spool / path).unlink()
        self.assertEqual(self.scan(), {"downloaded": 1})
        self.assertEqual(self.versions()[0][3], first_batch)
        self.assertEqual((self.spool / path).read_bytes(), b"churn\n1\n")
        self.assertEqual(self.attempts(), [
            ("id-a", "changed_during_download"), ("id-a", "changed_during_download"),
            ("id-a", "failed"), ("id-a", "downloaded"), ("id-a", "downloaded"),
        ])

    def test_lock_and_scan_error_are_recorded_safely(self):
        file = snapshot("id-a", "churn_features_2026-02.csv", b"x\n1\n")
        self.drive.put(file, b"x\n1\n")
        with connect_database() as holder:
            self.assertTrue(SyncHistory(holder).try_lock())
            self.assertEqual(self.scan(), {})
        self.assertEqual(self.attempts(), [])
        self.assertEqual(self.drive.downloads, [])
        SyncHistory(self.admin).begin(uuid4(), self.drive.folder_id, file)
        self.drive.list_error = True
        self.assertEqual(self.scan(), {"failed": 1})
        self.assertEqual(self.attempts(), [("id-a", "failed"), (None, "failed")])

    def test_no_remote_checksums_uses_version_then_hashes_changed_content(self):
        file = replace(
            snapshot("id-a", "churn_features_2026-01.csv", b"x\n1\n"),
            sha256=None, md5=None,
        )
        self.drive.put(file, b"x\n1\n")
        self.assertEqual(self.scan(), {"downloaded": 1})
        self.assertEqual(self.scan(), {"unchanged": 1})
        self.drive.put(replace(file, version="2"), b"x\n1\n")
        self.assertEqual(self.scan(), {"downloaded": 1})
        self.assertEqual(self.scan(), {"unchanged": 1})
        self.assertEqual(len(self.versions()), 1)


if __name__ == "__main__":
    unittest.main()
