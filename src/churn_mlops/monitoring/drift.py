"""Evaluate the V1 input features with Evidently's population stability index."""

from math import isfinite

from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
import pandas as pd


def classify_psi(scores: dict[str, float], threshold: float) -> list[str]:
    if not all(isfinite(score) for score in scores.values()):
        raise ValueError("Evidently returned a non-finite PSI")
    return [column for column, score in scores.items() if score >= threshold]


def evaluate_drift(
    reference: pd.DataFrame, current: pd.DataFrame,
    features: dict[str, str], threshold: float,
):
    definition = DataDefinition(
        numerical_columns=[name for name, kind in features.items() if kind != "categorical"],
        categorical_columns=[name for name, kind in features.items() if kind == "categorical"],
    )
    report = Report([ValueDrift(column=name, method="psi", threshold=threshold) for name in features])
    snapshot = report.run(
        current_data=Dataset.from_pandas(current.loc[:, list(features)], data_definition=definition),
        reference_data=Dataset.from_pandas(reference.loc[:, list(features)], data_definition=definition),
    )
    result = snapshot.dict()
    scores = {row["config"]["column"]: float(row["value"]) for row in result["metrics"]}
    if set(scores) != set(features):
        raise RuntimeError("Evidently did not return a PSI value for every feature")
    return snapshot, result, {column: scores[column] for column in features}
