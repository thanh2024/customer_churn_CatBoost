"""Phase 8 approval checks and their audit record in MLflow."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from churn_mlops.model.evaluate import choose_threshold, classification_metrics, matrix

_POLICY = "phase8-v1"
_REPORT = "evaluation/approval.json"
_RESAMPLES = 2000
_SEED = 42


def _check(passed, reason, **details):
    return {"status": "passed" if passed else "failed", "reason": reason, **details}


def compare_quality(labels, baseline_scores, challenger_scores, groups, models):
    """Apply paired AP inference and the operational precision/recall guards."""
    group_index, unique_groups = pd.factorize(groups, sort=False)
    differences = []
    rng = np.random.default_rng(_SEED)
    for _ in range(_RESAMPLES):
        sampled = rng.integers(len(unique_groups), size=len(unique_groups))
        weights = np.bincount(sampled, minlength=len(unique_groups))[group_index]
        if np.unique(labels[weights > 0]).size == 2:
            differences.append(average_precision_score(labels, challenger_scores, sample_weight=weights)
                               - average_precision_score(labels, baseline_scores, sample_weight=weights))

    lower, upper = (np.quantile(differences, [0.025, 0.975]).tolist() if differences else (None, None))
    baseline, challenger = (models[key]["metrics"] for key in ("v1", "challenger"))
    ap_passes = lower is not None and lower > 0
    checks = {"average_precision": _check(
        ap_passes, "95% paired bootstrap lower bound is positive" if ap_passes
        else "95% paired bootstrap does not establish an AP improvement",
        incumbent=baseline["average_precision"], challenger=challenger["average_precision"],
        delta=challenger["average_precision"] - baseline["average_precision"],
        ci95=[lower, upper], resamples=_RESAMPLES, valid_resamples=len(differences),
        seed=_SEED, feature_groups=len(unique_groups),
    )}
    for metric in ("recall", "precision"):
        passes = challenger[metric] >= baseline[metric]
        checks[metric] = _check(passes, f"Challenger {metric} {'meets' if passes else 'is below'} incumbent",
                                incumbent=baseline[metric], challenger=challenger[metric],
                                delta=challenger[metric] - baseline[metric])
    return checks


def _default_checks():
    return {name: {"status": "skipped", "reason": "A prerequisite has not passed"}
            for name in ("common_holdout", "artifact_parity", "average_precision", "recall", "precision",
                         "staging_api", "rollback")}


def _common_test(client, run_id, comparison, features, labels, baseline_seen):
    with TemporaryDirectory(prefix="phase8-review-") as directory:
        path = client.download_artifacts(run_id, "dataset/partitions.csv", directory)
        manifest = pd.read_csv(path, dtype={"source_row": int})
    partitions = {name: rows["source_row"].tolist() for name, rows in manifest.groupby("partition")}
    if ({name: len(rows) for name, rows in partitions.items()} != comparison["sizes"]
            or not manifest["source_row"].is_unique or set(manifest["source_row"]) != set(features.index)):
        raise ValueError("Saved partition manifest does not match the comparison cohort")
    group_ids = pd.util.hash_pandas_object(features, index=False)
    train, validation, test = (partitions[name] for name in ("train", "validation", "test"))
    if (group_ids.loc[test].isin(baseline_seen).any() or group_ids.loc[test].isin(group_ids.loc[train + validation]).any()
            or set(labels.loc[test]) != {0, 1}):
        raise ValueError("Common holdout overlaps development groups or lacks a churn class")
    return validation, test, group_ids.loc[test]


def _verified_scores(client, run, comparison, features, labels, validation, test, baseline):
    run_id = run.info.run_id
    with TemporaryDirectory(prefix="phase8-contract-") as directory:
        path = Path(client.download_artifacts(run_id, "contract", directory))
        schema = json.loads((path / "schema_v1.json").read_text(encoding="utf-8"))
        decision = json.loads((path / "decision_threshold.json").read_text(encoding="utf-8"))
    estimator = mlflow.catboost.load_model(comparison["model_uri"])
    challenger = replace(baseline, uri=comparison["model_uri"], version=comparison["model_uri"].removeprefix("models:/"),
                         run_id=run_id, threshold=decision["threshold"], estimator=estimator)
    if (run.info.status != "FINISHED" or run.data.tags.get("artifact.parity") != "passed"
            or schema["schema_version"] != baseline.schema_version
            or list(schema["features"].items()) != list(baseline.features.items())
            or estimator.feature_names_ != list(baseline.features)
            or estimator.get_cat_feature_indices() != baseline.estimator.get_cat_feature_indices()
            or estimator.classes_.tolist() != [0, 1]
            or challenger.threshold != estimator.get_probability_threshold()
            or decision["selected_on"] != "validation" or decision["comparison"] != ">" or decision["positive_class"] != 1):
        raise ValueError("Candidate artifact does not match the saved serving contract")
    cutoff = choose_threshold(labels.loc[validation], challenger.probabilities(features.loc[validation]))
    if not np.isclose(cutoff, challenger.threshold, rtol=0, atol=1e-12):
        raise ValueError("Candidate threshold could not be reproduced from validation")
    scored = {}
    for name, model in (("v1", baseline), ("challenger", challenger)):
        scores = model.probabilities(features.loc[test])
        original = comparison["models"][name]
        metrics = classification_metrics(labels.loc[test], scores, model.threshold)
        if (model.threshold != original["threshold"]
                or matrix(labels.loc[test], scores, model.threshold) != original["confusion_matrix"]
                or not all(np.isclose(value, original["metrics"][key], rtol=0, atol=1e-12)
                           for key, value in metrics.items())):
            raise ValueError(f"Reloaded {name} did not reproduce the saved test results")
        scored[name] = scores
    return challenger, scored


def previous_approval(client, run_id):
    tags = client.get_run(run_id).data.tags
    if tags.get("approval.policy") == _POLICY and tags.get("model.approval") in ("rejected", "eligible_for_promotion"):
        return mlflow.artifacts.load_dict(f"runs:/{run_id}/{_REPORT}")
    return None


def review_candidate(client, comparison, features, labels, baseline, baseline_seen, reload_baseline):
    run_id = comparison["mlflow_run_id"]
    checks = _default_checks()
    stage = "common_holdout"
    try:
        validation, test, groups = _common_test(client, run_id, comparison, features, labels, baseline_seen)
        checks[stage] = _check(True, "Both models use the same labeled holdout with disjoint development groups",
                               rows=len(test))
        stage = "artifact_parity"
        challenger, scored = _verified_scores(client, client.get_run(run_id), comparison, features, labels,
                                               validation, test, baseline)
        checks[stage] = _check(True, "Schema, thresholds and saved test metrics reproduced from MLflow artifacts")
        stage = "average_precision"
        quality = compare_quality(labels.loc[test].to_numpy(), scored["v1"], scored["challenger"],
                                  groups, comparison["models"])
        checks.update(quality)
        if all(check["status"] == "passed" for check in quality.values()):
            stage = "staging_api"
            from churn_mlops.model.serving_check import smoke_rollout

            checks.update(smoke_rollout(challenger, reload_baseline))
    except ValueError as error:
        checks[stage] = _check(False, str(error))
    except Exception as error:
        checks[stage] = {"status": "blocked", "reason": f"Check could not complete ({type(error).__name__})"}

    statuses = {check["status"] for check in checks.values()}
    status = ("eligible_for_promotion" if statuses == {"passed"}
              else "rejected" if "failed" in statuses else "blocked")
    report = {"policy": _POLICY, "status": status, "mlflow_run_id": run_id,
              "baseline_uri": baseline.uri, "candidate_uri": comparison["model_uri"],
              "selected_for_serving": baseline.uri, "checks": checks,
              "blocking_checks": [name for name, check in checks.items() if check["status"] in {"failed", "blocked"}]}
    client.log_dict(run_id, report, _REPORT)
    client.set_tag(run_id, "approval.policy", _POLICY)
    client.set_tag(run_id, "approval.reasons", ",".join(report["blocking_checks"]))
    client.set_tag(run_id, "model.approval", status)
    return report
