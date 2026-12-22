import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from catboost import CatBoostClassifier
import numpy as np

from churn_mlops.data.preprocessing import prepare_training, stratified_partitions
from churn_mlops.data.validation import feature_definition
from churn_mlops.model.evaluate import candidate_eligible, choose_threshold, classification_metrics, matrix


class V1TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads(Path("configs/model_v1.json").read_text())
        path = Path(config["dataset_pointer"]).with_suffix("")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != config["dataset_sha256"]:
            raise RuntimeError("Local dataset does not match the configured DVC snapshot")
        schema_path = Path("configs/schema_v1.json")
        cls.schema = json.loads(schema_path.read_text())
        cls.columns = feature_definition(schema_path)
        cls.features, cls.labels = prepare_training(payload, cls.schema)

    def test_contract_cohort_and_reproducible_disjoint_split(self):
        self.assertEqual(list(self.features), list(self.columns))
        self.assertEqual(self.features.shape, (5517, 11))
        self.assertTrue(set(self.features.InternetService) <= {"DSL", "Fiber optic"})
        self.assertFalse(self.features.isna().any().any())
        parts = stratified_partitions(self.labels, 42, 0.2, 0.2)
        again = stratified_partitions(self.labels, 42, 0.2, 0.2)
        self.assertEqual([len(indices) for indices in parts.values()], [3309, 1104, 1104])
        for name, indices in parts.items():
            np.testing.assert_array_equal(indices, again[name])
            self.assertEqual(set(self.labels.loc[indices]), {0, 1})
        self.assertEqual(set(np.concatenate(list(parts.values()))), set(self.labels.index))

    def test_threshold_and_metrics(self):
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.35, 0.8])
        cutoff = choose_threshold(labels, probabilities)
        self.assertAlmostEqual(cutoff, 0.275)
        metrics = classification_metrics(labels, probabilities, cutoff)
        self.assertEqual(metrics["f1"], 1)
        self.assertTrue(candidate_eligible(metrics))
        self.assertEqual(matrix(labels, probabilities, cutoff), [[2, 0], [0, 2]])
        self.assertFalse(candidate_eligible({"average_precision": 0.5, "churn_prevalence": 0.5, "roc_auc": 0.5}))

    def test_native_catboost_retains_feature_order_and_threshold(self):
        rows = self.features.head(150)
        types = [name for name, kind in self.columns.items() if kind == "categorical"]
        model = CatBoostClassifier(
            iterations=3, verbose=False, thread_count=2, allow_writing_files=False, cat_features=types,
        )
        model.fit(rows, self.labels.loc[rows.index])
        model.set_probability_threshold(0.37)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.cbm"
            model.save_model(str(path))
            restored = CatBoostClassifier().load_model(str(path))
        self.assertEqual(restored.feature_names_, list(self.columns))
        self.assertEqual(restored.get_probability_threshold(), 0.37)
        np.testing.assert_array_equal(model.predict_proba(rows), restored.predict_proba(rows))
        np.testing.assert_array_equal(model.predict(rows), restored.predict(rows))
