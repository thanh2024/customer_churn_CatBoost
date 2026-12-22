"""Restore required V1 DVC snapshots and MLflow lineage without replacing the model."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd

from churn_mlops.data.preprocessing import prepare_training
from churn_mlops.data.validation import feature_definition
from churn_mlops.data.versioning import publish_snapshot, restore_snapshot


def main():
    bundle = Path("/bootstrap")
    config = json.loads(Path("configs/model_v1.json").read_text(encoding="utf-8"))
    schema_path = Path("configs/schema_v1.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["features"] = feature_definition(schema_path)
    manifest = json.loads((bundle / "lineage.json").read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = mlflow.MlflowClient()
    model = client.get_model_version(config["registered_model"], "1")
    run = client.get_run(model.run_id)
    if (model.status != "READY" or manifest["source_run_id"] not in
            {model.run_id, run.data.tags.get("migration.source_run_id")}):
        raise RuntimeError("The lineage bundle does not match the registered V1")

    snapshots = {
        "training.csv": (Path(config["dataset_pointer"]), config["dataset_sha256"]),
        "reference.csv": (Path(manifest["reference_pointer"]), manifest["reference_sha256"]),
    }
    for name, (pointer, digest) in snapshots.items():
        content = (bundle / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"The V1 {name} checksum is incorrect")
        with TemporaryDirectory(prefix="churn-bootstrap-") as directory:
            publish_snapshot(content, Path(directory), pointer.with_suffix("").name)
        restore_snapshot(pointer, digest)

    partition_file = bundle / "partitions.csv"
    features, _ = prepare_training((bundle / "training.csv").read_bytes(), schema)
    partitions = pd.read_csv(partition_file, dtype={"source_row": int})
    if (hashlib.sha256(partition_file.read_bytes()).hexdigest() != manifest["partitions_sha256"]
            or not partitions["source_row"].is_unique or set(partitions["source_row"]) != set(features.index)
            or set(partitions["partition"]) != {"train", "validation", "test"}):
        raise RuntimeError("The split manifest does not match the V1 training dataset")
    client.log_artifact(model.run_id, str(partition_file), "dataset")
    client.set_tag(model.run_id, "dataset.sha256", config["dataset_sha256"])
    print("V1 training and reference restored from DVC and split manifest attached to the current V1 run")


if __name__ == "__main__":
    main()
