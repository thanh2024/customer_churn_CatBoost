from datetime import date
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import unittest
from uuid import uuid4

import pandas as pd
import yaml

from churn_mlops.data.versioning import restore_snapshot
from churn_mlops.monitoring.monthly import migrate, run_month
from churn_mlops.storage.database import connect_operations
from churn_mlops.storage.datasets import DATASETS, REPORTS, dataset_store, put_immutable


@unittest.skipUnless(os.environ.get("MONITORING_TEST_SERVICES") == "1", "requires live Compose services")
class MonitoringIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load(Path("configs/monitoring.yaml").read_text())
        cls.schema = json.loads(Path("configs/schema_v1.json").read_text())
        result = restore_snapshot(Path(cls.config["reference_pointer"]), cls.config["reference_sha256"])
        cls.reference = pd.read_csv(BytesIO(result))

    def setUp(self):
        self.db = connect_operations()
        self.addCleanup(self.db.close)
        migrate(self.db)
        self.storage = dataset_store()
        self.batch_keys = {}
        self.runs = {}
        self.addCleanup(self.cleanup_test_data)

    def cleanup_test_data(self):
        for run_id, month in self.runs.items():
            self.db.execute("DELETE FROM monitoring_runs WHERE run_id = %s", (run_id,))
            for suffix in ("report.json", "report.html"):
                self.storage.delete_object(
                    Bucket=REPORTS, Key=f"evidently/data-drift/{month}/{run_id}/{suffix}"
                )
        for batch_id, key in self.batch_keys.items():
            self.db.execute("DELETE FROM data_batches WHERE batch_id = %s", (batch_id,))
            self.storage.delete_object(Bucket=DATASETS, Key=key)

    def fixture(self, month, frame):
        batch_id = uuid4()
        prefix = f"processed/features/{month.isoformat()[:7]}/{batch_id}/"
        key = prefix + "test.csv"
        payload = frame.to_csv(index=False).encode()
        put_immutable(self.storage, DATASETS, key, payload, "text/csv")
        self.batch_keys[batch_id] = key
        self.db.execute(
            """
            INSERT INTO data_batches
                (batch_id, kind, period, checksum, raw_key, processed_key, report_key,
                 record_count, status, schema_version)
            VALUES (%s, 'features', %s, %s, 'fixture', %s, 'fixture', %s, 'validated', 'test')
            """,
            (batch_id, month, sha256(payload).hexdigest(), key, len(frame)),
        )
        return batch_id

    def execute(self, month, selected=None):
        result = run_month(self.db, self.storage, month, self.config, self.schema, selected)
        self.runs[result["run_id"]] = result["month"]
        return result

    def read_report(self, summary):
        key = summary["report_json_uri"].removeprefix(f"s3://{REPORTS}/")
        with self.storage.get_object(Bucket=REPORTS, Key=key)["Body"] as body:
            return json.load(body)

    def test_stable_batch_and_idempotent_rerun(self):
        month = date(2099, 1, 1)
        batch = self.fixture(month, self.reference)
        result = self.execute(month)
        self.assertEqual(result["status"], "no_drift", result)
        self.assertEqual(result["current_rows"], 3309)
        self.assertEqual(result["reference_rows"], 3309)
        self.assertEqual(result["threshold"], self.config["psi_threshold"])
        self.assertEqual(result["drifted_columns"], 0)
        self.assertEqual(set(result["scores"]), set(self.schema["features"]))
        report = self.read_report(result)
        self.assertEqual(len(report["evidently"]["metrics"]), 12)
        self.assertEqual(result["prediction_drift"]["status"], "no_drift")
        self.assertAlmostEqual(result["prediction_drift"]["psi"], 0)
        self.assertEqual(result["performance"]["status"], "missing_labels")
        self.assertEqual(result["retraining"]["status"], "not_requested")
        self.assertEqual(report["summary"], result)
        html_key = result["report_html_uri"].removeprefix(f"s3://{REPORTS}/")
        body = self.storage.head_object(Bucket=REPORTS, Key=html_key)
        self.assertGreater(body["ContentLength"], 1000)
        replay = self.execute(month, batch)
        self.assertTrue(replay["reused"])
        self.assertEqual(replay["run_id"], result["run_id"])
        stored = self.db.execute(
            "SELECT status, report_html_uri FROM monitoring_runs WHERE batch_id = %s", (batch,)
        ).fetchall()
        self.assertEqual(stored, [("no_drift", result["report_html_uri"])])

    def test_detects_numerical_and_categorical_drift_and_excludes_noncohort(self):
        month = date(2099, 2, 1)
        shifted = self.reference.copy()
        shifted["MonthlyCharges"] += 200
        shifted["Contract"] = "Two year"
        shifted.loc[0, "InternetService"] = "No"
        self.fixture(month, shifted)
        result = self.execute(month)
        self.assertEqual(result["status"], "drift", result)
        self.assertEqual(result["cohort_excluded_rows"], 1)
        self.assertEqual(result["current_rows"], len(shifted) - 1)
        for name in ("MonthlyCharges", "Contract"):
            self.assertGreaterEqual(result["scores"][name]["psi"], self.config["psi_threshold"])
            self.assertTrue(result["scores"][name]["drift"])
        self.assertEqual(self.read_report(result)["summary"]["status"], "drift")
        self.assertGreater(result["prediction_drift"]["psi"], 0)
        self.assertEqual(result["retraining"]["status"], "missing_labels")

    def test_labeled_batch_evaluates_directly_and_requests_retraining_on_feature_drift(self):
        month = date(2099, 4, 1)
        shifted = self.reference.copy()
        shifted["MonthlyCharges"] += 200
        shifted["Churn"] = ["Yes" if index % 2 else "No" for index in range(len(shifted))]
        batch = self.fixture(month, shifted)
        result = self.execute(month, batch)
        performance = result["performance"]
        self.assertEqual(performance["status"], "evaluated")
        self.assertEqual(performance["labeled_rows"], len(shifted))
        self.assertEqual(performance["source"], "batch_churn_column")
        self.assertEqual(sum(map(sum, performance["confusion_matrix"])), len(shifted))
        self.assertIn("roc_auc", performance["metrics"])
        self.assertNotIn("Churn", result["scores"])
        self.assertEqual(result["retraining"]["status"], "requested")
        self.assertIn("MonthlyCharges", result["retraining"]["features_above_threshold"])
        self.assertEqual(self.read_report(result)["summary"]["performance"], performance)
        stored = self.db.execute(
            "SELECT summary->'retraining' FROM monitoring_runs WHERE run_id = %s", (result["run_id"],),
        ).fetchone()
        self.assertEqual(stored[0], result["retraining"])
        self.assertEqual(self.execute(month, batch)["run_id"], result["run_id"])

    def test_missing_ambiguous_small_and_invalid_batches(self):
        month = date(2099, 3, 1)
        self.assertEqual(self.execute(month)["status"], "no_validated_batch")
        small = self.fixture(month, self.reference.head(10))
        broken = self.fixture(month, self.reference.head(100).drop(columns=["TechSupport"]))
        self.assertEqual(self.execute(month)["status"], "ambiguous_batch")
        result = self.execute(month, small)
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["current_rows"], 10)
        self.assertNotIn("report_html_uri", result)
        self.assertEqual(self.read_report(result)["summary"]["status"], "insufficient_data")
        result = self.execute(month, broken)
        self.assertEqual(result["status"], "invalid_data")
        self.assertTrue(result["issues"])
