"""Recover an evaluated challenger's input and training split from DVC and MLflow."""

from datetime import date
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

from churn_mlops.data.preprocessing import prepare_features
from churn_mlops.data.validation import validate_csv
from churn_mlops.data.versioning import restore_snapshot


def monthly_training_data(payload, period, schema, min_rows=0):
    frame = validate_csv(payload, "features", period, schema["features"])
    cohort = schema["cohort"]
    frame = frame.loc[frame[cohort["column"]].isin(cohort["allowed"])]
    if "Churn" not in frame or set(frame["Churn"]) != {0, 1} or len(frame) < min_rows:
        raise ValueError("Retraining needs the monitored cohort with both churn classes and enough rows")
    return prepare_features(frame, schema["features"]), frame["Churn"]


def candidate_snapshot(client, run_id):
    with TemporaryDirectory(prefix="churn-lineage-") as directory:
        path = client.download_artifacts(run_id, "evaluation/comparison.json", directory)
        summary = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = summary["processed_sha256"]
    if (summary["mlflow_run_id"] != run_id or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or summary["dataset_dvc_pointer"] != f"dataset/retraining-{digest}.csv.dvc"):
        raise ValueError("The candidate DVC snapshot does not match its run")
    return summary


def partition_manifest(client, run_id, index):
    with TemporaryDirectory(prefix="churn-lineage-") as directory:
        path = client.download_artifacts(run_id, "dataset/partitions.csv", directory)
        partitions = pd.read_csv(path, dtype={"source_row": int})
    if (not partitions["source_row"].is_unique or set(partitions["source_row"]) != set(index)
            or set(partitions["partition"]) != {"train", "validation", "test"}):
        raise RuntimeError("Saved partition manifest does not match the training cohort")
    return partitions


def candidate_training_data(client, run_id, schema, summary=None):
    summary = summary if summary is not None else candidate_snapshot(client, run_id)
    with TemporaryDirectory(prefix="churn-lineage-") as directory:
        path = client.download_artifacts(run_id, summary["dataset_dvc_pointer"], directory)
        payload = restore_snapshot(Path(path), summary["processed_sha256"])
    features, _ = monthly_training_data(payload, date.fromisoformat(summary["period"]), schema)
    return features, partition_manifest(client, run_id, features.index)
