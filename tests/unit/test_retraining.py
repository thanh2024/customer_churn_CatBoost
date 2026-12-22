import unittest

import pandas as pd

from churn_mlops.model.retrain import common_partitions


class RetrainingSplitTest(unittest.TestCase):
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
