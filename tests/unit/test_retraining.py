from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from churn_mlops.model import retrain
from churn_mlops.model.retrain import common_partitions


class RetrainingSplitTest(unittest.TestCase):
    def test_promoted_baseline_excludes_its_training_and_validation_rows(self):
        features = pd.DataFrame({"tenure": [2, 4, 8]}, index=[0, 2, 6])
        partitions = pd.DataFrame({"partition": ["train", "validation", "test"], "source_row": [0, 6, 2]})
        with patch.object(retrain, "candidate_training_data", return_value=(features, partitions)) as recover:
            seen = retrain._baseline_seen("registry", SimpleNamespace(version="2", run_id="promoted"), {}, {})
        recover.assert_called_once_with("registry", "promoted", {})
        pd.testing.assert_series_equal(seen, pd.util.hash_pandas_object(features.loc[[0, 6]], index=False))

    def test_holdout_excludes_v1_seen_vectors_and_keeps_duplicates_together(self):
        features = pd.DataFrame({"example": [index // 3 for index in range(180)]})
        labels = pd.Series([index % 2 for index in range(len(features))])
        seen = pd.util.hash_pandas_object(features.iloc[:60], index=False)
        partitions, unseen = common_partitions(
            features, labels, seen, seed=42, test_fraction=0.2, validation_fraction=0.2,
        )
        self.assertEqual(unseen, 120)
        self.assertEqual(sum(len(indices) for indices in partitions.values()), len(features))
        groups = {name: set(features.loc[rows, "example"]) for name, rows in partitions.items()}
        self.assertTrue(groups["test"].isdisjoint(range(20)))
        self.assertTrue(groups["test"].isdisjoint(groups["train"] | groups["validation"]))
        self.assertTrue(groups["train"].isdisjoint(groups["validation"]))
        for rows in partitions.values():
            self.assertEqual(set(labels.loc[rows]), {0, 1})

        # The holdout target should never pull rows from the V1-seen pool.
        seen = pd.util.hash_pandas_object(features.iloc[:-30], index=False)
        partitions, unseen = common_partitions(
            features, labels, seen, seed=42, test_fraction=0.2, validation_fraction=0.2,
        )
        self.assertEqual(unseen, 30)
        self.assertEqual(partitions["test"].tolist(), list(range(150, 180)))


class RetrainingSnapshotTest(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.search_runs.return_value = []
        self.mlflow = self.enterContext(patch.object(retrain, "mlflow"))
        self.mlflow.start_run.return_value.__enter__.return_value.info.run_id = "new-run"
        self.payload = b"tenure,Churn\n1,0\n2,1\n"
        self.checksum = sha256(self.payload).hexdigest()

    def compare(self):
        features = pd.DataFrame({"tenure": [1, 2]})
        return retrain._log_comparison(
            self.client, "experiment", "request", {"period": "2026-12-01", "monitoring_run_id": "monitor",
                                                     "processed_sha256": self.checksum},
            features, pd.Series([0, 1]), {"test": features.index}, SimpleNamespace(uri="models:/churn/1"),
            {"catboost": {}, "split_seed": 42}, Path("schema.json"), payload=self.payload,
        )

    def test_snapshot_is_logged_before_fitting_and_in_comparison(self):
        pointer_name = f"retraining-{self.checksum}.csv.dvc"

        def publish(content, workspace):
            self.assertEqual(content, self.payload)
            return workspace / pointer_name

        scores = np.array([0.2, 0.8])
        expected_classes = np.array([0, 1])
        restored = self.mlflow.catboost.load_model.return_value
        restored.predict_proba.return_value = np.column_stack((1 - scores, scores))
        restored.predict.return_value = expected_classes
        restored.feature_names_ = ["tenure"]
        restored.get_probability_threshold.return_value = 0.5

        def fit(features, *_):
            pointer, directory = self.mlflow.log_artifact.call_args.args
            self.assertEqual((Path(pointer).name, directory), (pointer_name, "dataset"))
            self.mlflow.log_params.assert_called_once_with({
                "dataset_dvc_pointer": f"dataset/{pointer_name}", "dataset_sha256": self.checksum,
            })
            metrics = {name: {"threshold": 0.5, "metrics": {"average_precision": 1.0}}
                       for name in ("v1", "challenger")}
            return Mock(), features, scores, metrics

        with patch.object(retrain, "publish_retraining_snapshot", side_effect=publish), \
                patch.object(retrain, "_fit", side_effect=fit), patch.object(retrain, "infer_signature"):
            summary = self.compare()

        self.assertEqual(summary["dataset_dvc_pointer"], f"dataset/{pointer_name}")
        self.assertEqual(summary["processed_sha256"], self.checksum)
        self.mlflow.log_dict.assert_any_call(summary, "evaluation/comparison.json")

    def test_snapshot_upload_failure_prevents_fitting(self):
        with patch.object(retrain, "publish_retraining_snapshot", side_effect=RuntimeError("DVC unavailable")), \
                patch.object(retrain, "_fit") as fit:
            with self.assertRaisesRegex(RuntimeError, "DVC unavailable"):
                self.compare()
        fit.assert_not_called()
