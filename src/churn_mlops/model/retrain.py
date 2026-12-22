"""Train a CatBoost challenger and compare both models on the same holdout."""

from functools import partial
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from catboost import CatBoostClassifier
import mlflow
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb
from sklearn.model_selection import GroupShuffleSplit

from churn_mlops.data.preprocessing import prepare_features, prepare_training
from churn_mlops.data.validation import feature_definition, validate_csv
from churn_mlops.data.versioning import publish_retraining_snapshot, restore_snapshot
from churn_mlops.model.approval import previous_approval, review_candidate
from churn_mlops.model.evaluate import choose_threshold, classification_metrics, matrix
from churn_mlops.model.predict import load_serving_model
from churn_mlops.storage.database import connect_operations
from churn_mlops.storage.datasets import DATASETS, dataset_store, read_verified

_MIGRATION = Path("infrastructure/postgres/migrations/008_retraining_runs.sql")
_EXPERIMENT = "telco-churn-retraining"
_REVISION = 1


def _holdout(labels, groups, target_rows, seed):
    group_count = groups.nunique()
    if group_count < 2 or labels.nunique() != 2:
        raise ValueError("A split requires at least two distinct feature vectors and both classes")
    test_groups = min(group_count - 1, max(1, round(target_rows * group_count / len(labels))))
    splitter = GroupShuffleSplit(n_splits=32, test_size=test_groups, random_state=seed)
    prevalence = labels.mean()
    candidates = (
        labels.iloc[held]
        for rest, held in splitter.split(labels, groups=groups)
        if labels.iloc[rest].nunique() == 2 and labels.iloc[held].nunique() == 2
    )
    best = min(candidates, key=lambda held: abs(len(held) - target_rows) / target_rows
               + abs(held.mean() - prevalence), default=None)
    if best is None:
        raise ValueError("Could not create a group-disjoint split containing both churn classes")
    return best.index


def common_partitions(features, labels, baseline_seen, *, seed, test_fraction, validation_fraction):
    """Hold out December rows not used to fit or calibrate V1, with disjoint feature groups."""
    groups = pd.util.hash_pandas_object(features, index=False)
    test_pool = labels.loc[~groups.isin(baseline_seen)]
    test_target = ceil(len(labels) * test_fraction)
    if test_pool.nunique() != 2:
        raise ValueError("The V1-unseen test pool must contain both churn classes")
    test = (test_pool.index if len(test_pool) <= test_target
            else _holdout(test_pool, groups.loc[test_pool.index], test_target, seed))
    development = labels.drop(test)
    validation = _holdout(development, groups.loc[development.index], ceil(len(labels) * validation_fraction), seed)
    return {"train": development.index.drop(validation), "validation": validation, "test": test}, len(test_pool)


def _baseline_seen(client, baseline, config, schema):
    original = client.get_run(baseline.run_id)
    if original.data.tags.get("dataset.sha256") != config["dataset_sha256"]:
        raise RuntimeError("The original training dataset does not match the pinned V1 run")
    payload = restore_snapshot(Path(config["dataset_pointer"]), config["dataset_sha256"])
    features, _ = prepare_training(payload, schema)
    with TemporaryDirectory(prefix="churn-v1-partitions-") as directory:
        path = client.download_artifacts(baseline.run_id, "dataset/partitions.csv", directory)
        partitions = pd.read_csv(path, dtype={"source_row": int})
    if (partitions["source_row"].duplicated().any()
            or set(partitions["source_row"]) != set(features.index)
            or set(partitions["partition"]) != {"train", "validation", "test"}):
        raise RuntimeError("The V1 split manifest does not match the original dataset")
    seen = partitions.loc[partitions["partition"].isin(["train", "validation"]), "source_row"]
    return pd.util.hash_pandas_object(features.loc[seen], index=False)


def _trigger(connection, run_id):
    row = connection.execute(
        """
        SELECT b.batch_id, b.period, b.checksum, b.processed_key, m.model_uri, m.summary
        FROM monitoring_runs m JOIN data_batches b USING (batch_id)
        WHERE m.run_id = %s AND m.status = 'drift' AND b.kind = 'features' AND b.status = 'validated'
          AND m.period = b.period
        """, (run_id,),
    ).fetchone()
    if row is None:
        raise ValueError("Monitoring run does not point to a validated drifting feature batch")
    batch_id, period, checksum, key, model_uri, summary = row
    if (summary.get("retraining", {}).get("status") != "requested"
            or summary.get("batch_sha256") != checksum or summary.get("processed_key") != key):
        raise ValueError("Monitoring run does not request retraining on the current revision of this batch")
    return batch_id, period, checksum, key, model_uri, summary


def _fit(features, labels, splits, baseline, config):
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    model = CatBoostClassifier(**config["catboost"], cat_features=baseline.estimator.get_cat_feature_indices())
    model.fit(features.loc[train], labels.loc[train])
    threshold = choose_threshold(labels.loc[validation], model.predict_proba(features.loc[validation])[:, 1])
    model.set_probability_threshold(threshold)
    test_features = features.loc[test]
    test_labels = labels.loc[test].to_numpy()
    candidate_scores = model.predict_proba(test_features)[:, 1]
    metrics = {}
    for name, scores, cutoff in (("v1", baseline.probabilities(test_features), baseline.threshold),
                                 ("challenger", candidate_scores, threshold)):
        metrics[name] = {
            "threshold": cutoff, "metrics": classification_metrics(test_labels, scores, cutoff),
            "confusion_matrix": matrix(test_labels, scores, cutoff),
        }
    return model, test_features, candidate_scores, metrics


def _log_comparison(client, experiment, key, metadata, features, labels, splits, baseline, config, schema_path,
                    *, payload):
    previous = client.search_runs(
        [experiment], f"tags.`retraining.key` = '{key}' and attributes.status = 'FINISHED'", max_results=1,
    )
    if previous:
        return mlflow.artifacts.load_dict(f"runs:/{previous[0].info.run_id}/evaluation/comparison.json")

    with mlflow.start_run(experiment_id=experiment, run_name=f"catboost-retraining-{metadata['period']}") as run:
        mlflow.set_tags({"retraining.key": key, "training.origin": "phase8_drift_batch",
                         "model.approval": "pending", "monitoring.run_id": metadata["monitoring_run_id"]})
        with TemporaryDirectory(prefix="churn-retraining-dvc-") as directory:
            pointer = publish_retraining_snapshot(payload, Path(directory))
            mlflow.log_artifact(str(pointer), "dataset")
        metadata = {**metadata, "dataset_dvc_pointer": f"dataset/{pointer.name}"}
        mlflow.log_params({"dataset_dvc_pointer": metadata["dataset_dvc_pointer"],
                           "dataset_sha256": metadata["processed_sha256"]})
        model, test, scores, metrics = _fit(features, labels, splits, baseline, config)
        threshold = metrics["challenger"]["threshold"]
        predicted = (scores > threshold).astype("int64")
        artifact = mlflow.catboost.log_model(
            model, name="catboost-challenger", signature=infer_signature(test, predicted),
            pip_requirements=["catboost==1.2.8", f"pandas=={pd.__version__}", f"numpy=={np.__version__}"],
        )
        restored = mlflow.catboost.load_model(artifact.model_uri)
        np.testing.assert_allclose(restored.predict_proba(test)[:, 1], scores, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(restored.predict(test), predicted)
        if restored.feature_names_ != list(features) or restored.get_probability_threshold() != threshold:
            raise RuntimeError("Saved challenger lost the evaluated feature order or cutoff")

        sizes = {name: len(indices) for name, indices in splits.items()}
        delta = {name: value - metrics["v1"]["metrics"][name]
                 for name, value in metrics["challenger"]["metrics"].items()}
        summary = {**metadata, "mlflow_run_id": run.info.run_id, "model_uri": artifact.model_uri,
                   "sizes": sizes, "models": metrics, "challenger_minus_v1": delta}
        mlflow.log_params({**config["catboost"], "split_seed": config["split_seed"],
                           "baseline_uri": baseline.uri, **{f"{name}_rows": size for name, size in sizes.items()}})
        mlflow.log_metrics({f"{model_name}_{metric}": value for model_name, result in metrics.items()
                            for metric, value in result["metrics"].items()})
        mlflow.log_artifact(schema_path, "contract")
        mlflow.log_dict({"threshold": threshold, "comparison": ">", "positive_class": 1,
                         "selected_on": "validation"}, "contract/decision_threshold.json")
        manifest = "".join(f"{name},{row}\n" for name, indices in splits.items() for row in indices)
        mlflow.log_text("partition,source_row\n" + manifest, "dataset/partitions.csv")
        mlflow.log_dict(summary, "evaluation/comparison.json")
        mlflow.set_tag("artifact.parity", "passed")
    return summary


def retrain_from_monitoring(run_id: UUID, config_path: str, schema_path: str, tracking_uri: str) -> dict:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    schema["features"] = feature_definition(Path(schema_path))
    mlflow.set_tracking_uri(tracking_uri)

    with connect_operations() as db:
        with db.transaction():
            db.execute("SELECT pg_advisory_xact_lock(%s)", (489713411209981218,))
            db.execute(_MIGRATION.read_text(encoding="utf-8"))
        with db.transaction():
            batch_id, period, checksum, path, baseline_uri, signal = _trigger(db, run_id)
            if baseline_uri != f"models:/{config['registered_model']}/1":
                raise ValueError("This retraining pipeline compares against the pinned CatBoost V1")
            key_data = [_REVISION, str(run_id), checksum, path, config, schema, list(schema["features"])]
            key = sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
            db.execute("SELECT pg_advisory_xact_lock(%s)", (int.from_bytes(bytes.fromhex(key[:16]), signed=True),))
            prior = db.execute("SELECT summary FROM retraining_runs WHERE retraining_key = %s", (key,)).fetchone()
            client = mlflow.MlflowClient()
            if prior:
                approval = previous_approval(client, prior[0]["mlflow_run_id"])
                if approval is not None:
                    return {**prior[0], "approval": approval, "reused": True}

            load_baseline = partial(load_serving_model, tracking_uri, config["registered_model"], "1")
            baseline = load_baseline()
            if (baseline.run_id != signal["model_run_id"] or baseline.schema_version != schema["schema_version"]
                    or list(baseline.features.items()) != list(schema["features"].items())):
                raise RuntimeError("Baseline does not match the monitoring run and schema")
            payload = read_verified(dataset_store(), DATASETS, path)
            data = validate_csv(payload, "features", period, schema["features"])
            cohort = schema["cohort"]
            data = data.loc[data[cohort["column"]].isin(cohort["allowed"])]
            if "Churn" not in data or set(data["Churn"]) != {0, 1} or len(data) < signal["min_rows"]:
                raise ValueError("Retraining needs the monitored cohort with both churn classes and enough rows")
            features = prepare_features(data, schema["features"])
            labels = data["Churn"]
            baseline_seen = _baseline_seen(client, baseline, config, schema)
            if prior:
                summary = prior[0]
                if sha256(payload).hexdigest() != summary["processed_sha256"]:
                    raise RuntimeError("Validated batch no longer matches the saved comparison")
                approval = review_candidate(client, summary, features, labels, baseline, baseline_seen, load_baseline)
                return {**summary, "approval": approval, "reused": True}

            splits, unseen = common_partitions(
                features, labels, baseline_seen, seed=config["split_seed"],
                test_fraction=config["test_fraction"], validation_fraction=config["validation_fraction"],
            )
            metadata = {"monitoring_run_id": str(run_id), "batch_id": str(batch_id), "period": str(period),
                        "baseline_uri": baseline.uri, "baseline_mlflow_run_id": baseline.run_id,
                        "batch_sha256": checksum, "processed_sha256": sha256(payload).hexdigest(),
                        "processed_uri": f"s3://{DATASETS}/{path}", "v1_unseen_rows": unseen,
                        "test_class_counts": {str(label): int(count) for label, count in labels.loc[splits["test"]].value_counts().items()},
                        "drifted_features": signal["retraining"]["features_above_threshold"]}
            experiment = mlflow.set_experiment(_EXPERIMENT).experiment_id
            summary = _log_comparison(
                client, experiment, key, metadata, features, labels, splits, baseline, config, schema_path,
                payload=payload,
            )
            approval = previous_approval(client, summary["mlflow_run_id"])
            if approval is None:
                approval = review_candidate(client, summary, features, labels, baseline, baseline_seen, load_baseline)
            db.execute(
                """
                INSERT INTO retraining_runs (retraining_key, monitoring_run_id, batch_id, baseline_uri, mlflow_run_id, summary)
                VALUES (%s, %s, %s, %s, %s, %s)
                """, (key, run_id, batch_id, baseline.uri, summary["mlflow_run_id"], Jsonb(summary)),
            )
            return {**summary, "approval": approval}
