"""Train the first V1 baseline, log its evaluation and check artifact parity."""

import json
from pathlib import Path

from catboost import CatBoostClassifier
import mlflow
from mlflow.models import infer_signature
import numpy as np
import pandas as pd

from churn_mlops.data.preprocessing import prepare_training, stratified_partitions
from churn_mlops.data.validation import feature_definition
from churn_mlops.data.versioning import publish_reference, restore_snapshot
from churn_mlops.model.evaluate import candidate_eligible, choose_threshold, classification_metrics, matrix


def _log_partitions(splits: dict) -> None:
    manifest = "\n".join(
        f"{name},{index}" for name, indices in splits.items() for index in indices
    )
    mlflow.log_text("partition,source_row\n" + manifest + "\n", "dataset/partitions.csv")


def train_v1(config_path: str, schema_path: str) -> dict:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    schema_file = Path(schema_path)
    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    columns = feature_definition(schema_file)
    data_pointer = Path(config["dataset_pointer"])
    payload = restore_snapshot(data_pointer, config["dataset_sha256"])
    features, labels = prepare_training(payload, schema)
    splits = stratified_partitions(
        labels, config["split_seed"], config["validation_fraction"], config["test_fraction"],
    )
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    reference = features.loc[train]
    reference_pointer, reference_sha256 = publish_reference(
        reference.to_csv(index=False, lineterminator="\n").encode("utf-8")
    )
    model = CatBoostClassifier(
        **config["catboost"],
        cat_features=[name for name, kind in columns.items() if kind == "categorical"],
    )
    model.fit(reference, labels.loc[train])
    validation_scores = model.predict_proba(features.loc[validation])[:, 1]
    threshold = choose_threshold(labels.loc[validation], validation_scores)
    model.set_probability_threshold(threshold)
    test_scores = model.predict_proba(features.loc[test])[:, 1]
    expected_classes = (test_scores > threshold).astype("int64")
    np.testing.assert_array_equal(model.predict(features.loc[test]), expected_classes)
    metrics = {
        "validation": classification_metrics(labels.loc[validation], validation_scores, threshold),
        "test": classification_metrics(labels.loc[test], test_scores, threshold),
    }
    matrices = {
        "validation": matrix(labels.loc[validation], validation_scores, threshold),
        "test": matrix(labels.loc[test], test_scores, threshold),
    }
    sizes = {name: len(indices) for name, indices in splits.items()}
    eligible = candidate_eligible(metrics["test"])
    mlflow.set_experiment(config["experiment"])
    with mlflow.start_run(run_name="catboost-v1-phase5") as run:
        run_id = run.info.run_id
        mlflow.set_tags({
            "model.release": "v1", "training.origin": "phase5_new_training",
            "dataset.sha256": config["dataset_sha256"], "reference.sha256": reference_sha256,
            "model.approval": "pending",
        })
        mlflow.log_params({
            **config["catboost"], "split_seed": config["split_seed"], "feature_count": len(columns),
            "cohort_count": len(features), "dataset_dvc_pointer": str(data_pointer),
            "reference_dvc_pointer": str(reference_pointer),
            "decision_threshold": threshold, **{f"{name}_rows": size for name, size in sizes.items()},
        })
        mlflow.log_metrics({
            f"{partition}_{name}": value
            for partition, values in metrics.items() for name, value in values.items()
        })
        mlflow.log_artifact(str(data_pointer), "dataset")
        mlflow.log_artifact(str(reference_pointer), "dataset")
        _log_partitions(splits)
        mlflow.log_artifact(schema_path, "contract")
        mlflow.log_artifact(config_path, "contract")
        mlflow.log_dict(model.get_all_params(), "contract/catboost_effective_params.json")
        mlflow.log_dict({
            "threshold": threshold, "comparison": ">", "positive_class": 1,
            "selected_on": "validation", "objective": "max_f1_higher_threshold_tiebreak",
        }, "contract/decision_threshold.json")
        mlflow.log_dict(
            {"partitions": sizes, "metrics": metrics, "confusion_matrices": matrices,
             "candidate_eligible": eligible, "reference_sha256": reference_sha256},
            "evaluation/results.json",
        )
        artifact = mlflow.catboost.log_model(
            model, name="catboost-v1",
            signature=infer_signature(features.loc[test], expected_classes),
            pip_requirements=["catboost==1.2.8", f"pandas=={pd.__version__}", f"numpy=={np.__version__}"],
        )
        restored = mlflow.catboost.load_model(artifact.model_uri)
        np.testing.assert_allclose(restored.predict_proba(features.loc[test])[:, 1], test_scores,
                                   rtol=0, atol=1e-12)
        np.testing.assert_array_equal(restored.predict(features.loc[test]), expected_classes)
        if restored.get_probability_threshold() != threshold or restored.feature_names_ != list(columns):
            raise RuntimeError("MLflow artifact lost the decision threshold or feature order")
        mlflow.set_tag("artifact.parity", "passed")

    return {
        "run_id": run_id, "model_uri": artifact.model_uri, "model_name": config["registered_model"],
        "eligible": eligible, "metrics": metrics, "threshold": threshold, "sizes": sizes,
        "reference_file": str(reference_pointer.with_suffix("")),
        "reference_pointer": str(reference_pointer), "reference_sha256": reference_sha256,
        "smoke_scores": model.predict_proba(reference.head(12))[:, 1].tolist(),
    }
