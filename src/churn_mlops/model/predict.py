"""Load the exact registered CatBoost model together with its training contract."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from catboost import CatBoostClassifier
import mlflow
import numpy as np
import pandas as pd

from churn_mlops.data.preprocessing import prepare_features


@dataclass(frozen=True)
class ServingModel:
    name: str
    version: str
    run_id: str
    uri: str
    schema_version: str
    features: dict[str, str]
    threshold: float
    estimator: CatBoostClassifier

    def probability(self, inputs: dict) -> float:
        return float(self.probabilities(pd.DataFrame([inputs]))[0])

    def probabilities(self, frame: pd.DataFrame) -> np.ndarray:
        features = prepare_features(frame, self.features)
        return self.estimator.predict_proba(features, thread_count=1)[:, 1]


def load_serving_model(tracking_uri: str, name: str, version: str) -> ServingModel:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = mlflow.MlflowClient()
    metadata = client.get_model_version(name, version)
    if metadata.status != "READY" or not metadata.run_id:
        raise RuntimeError(f"Model {name}/{version} is not ready or has no training run")

    with TemporaryDirectory(prefix="churn-contract-") as directory:
        contract = Path(client.download_artifacts(metadata.run_id, "contract", directory))
        schema = json.loads((contract / "schema_v1.json").read_text(encoding="utf-8"))
        decision = json.loads((contract / "decision_threshold.json").read_text(encoding="utf-8"))
    features = schema["features"]
    if len(features) != 11 or not set(features.values()) <= {"integer", "number", "categorical"}:
        raise RuntimeError("Registry schema does not define the expected 11 feature types")
    threshold = float(decision["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise RuntimeError("Registry decision threshold is out of range")
    if decision["comparison"] != ">" or decision["positive_class"] != 1:
        raise RuntimeError("Unsupported model decision rule")

    uri = f"models:/{metadata.name}/{metadata.version}"
    estimator = mlflow.catboost.load_model(uri)
    categorical_indices = [i for i, kind in enumerate(features.values()) if kind == "categorical"]
    if (
        estimator.feature_names_ != list(features)
        or estimator.get_cat_feature_indices() != categorical_indices
        or estimator.classes_.tolist() != [0, 1]
        or estimator.get_probability_threshold() != threshold
    ):
        raise RuntimeError("Loaded model does not match the stored training contract")
    return ServingModel(
        metadata.name, metadata.version, metadata.run_id, uri,
        schema["schema_version"], features, threshold, estimator,
    )
