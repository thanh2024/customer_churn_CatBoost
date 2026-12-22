from datetime import date
import hashlib
import os
from pathlib import Path
import unittest
from uuid import uuid4

from churn_mlops.data.cli import Batch, _connect, _migrate, publish
from churn_mlops.storage.datasets import DATASETS, REPORTS, dataset_store, put_immutable


@unittest.skipUnless(os.environ.get("DATA_TEST_SERVICES") == "1", "requires MinIO and PostgreSQL")
class DatasetPublishingTest(unittest.TestCase):
    def test_invalid_batch_has_raw_report_and_quarantine_but_no_processed(self):
        store = dataset_store()
        period = date(2026, 3, 1)
        payload = b"customer_id,snapshot_date,Churn\nfixture,2026-03-01,9\n"
        batch = Batch(uuid4(), "labels", Path("unused"), hashlib.sha256(payload).hexdigest(), period)
        with _connect() as connection:
            _migrate(connection)
            connection.execute(
                """
                INSERT INTO drive_files (file_id,name,mime_type)
                VALUES (%s,'test.csv','text/csv')
                """, (str(batch.batch_id),),
            )
            try:
                connection.execute(
                    """
                    INSERT INTO drive_file_versions
                    (batch_id,file_id,kind,period,checksum,md5,size_bytes,staged_path)
                    VALUES (%s,%s,'labels',%s,%s,'fixture',%s,'test.csv')
                    """,
                    (batch.batch_id, str(batch.batch_id), period, batch.checksum, len(payload)),
                )
                for _ in range(2):
                    self.assertEqual(publish(connection, store, batch, payload), "quarantined")
                state, raw, processed, report, quarantine = connection.execute(
                    """
                    SELECT status,raw_key,processed_key,report_key,quarantine_key
                    FROM data_batches WHERE batch_id=%s
                    """, (batch.batch_id,),
                ).fetchone()
                self.assertEqual(state, "quarantined")
                self.assertIsNone(processed)
                with store.get_object(Bucket=DATASETS, Key=raw)["Body"] as body:
                    self.assertEqual(body.read(), payload)
                for bucket, key in ((DATASETS, quarantine), (REPORTS, report)):
                    store.head_object(Bucket=bucket, Key=key)
                with self.assertRaises(RuntimeError):
                    put_immutable(store, DATASETS, raw, b"different content", "text/csv")
            finally:
                connection.execute("DELETE FROM data_batches WHERE batch_id=%s", (batch.batch_id,))
                connection.execute("DELETE FROM drive_file_versions WHERE batch_id=%s", (batch.batch_id,))
                connection.execute("DELETE FROM drive_files WHERE file_id=%s", (str(batch.batch_id),))
                prefix = f"labels/2026-03/{batch.batch_id}/"
                for bucket, key_prefix in (
                    (DATASETS, "raw/" + prefix),
                    (DATASETS, "quarantine/" + prefix),
                    (REPORTS, "data-quality/" + prefix),
                ):
                    for item in store.list_objects_v2(Bucket=bucket, Prefix=key_prefix).get("Contents", ()):
                        store.delete_object(Bucket=bucket, Key=item["Key"])
