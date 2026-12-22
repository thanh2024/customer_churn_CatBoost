"""Register evaluated CatBoost candidates and check the registry download."""

import mlflow
import numpy as np
import pandas as pd


def register_candidate(result: dict) -> dict:
    if not result["eligible"]:
        raise RuntimeError(f"Holdout did not pass candidate checks (MLflow run {result['run_id']})")
    client = mlflow.MlflowClient()
    model_name = result["model_name"]
    versions = client.search_model_versions(f"name = '{model_name}'")
    previous = next((version for version in versions if version.run_id == result["run_id"]), None)
    version = previous or mlflow.register_model(
        result["model_uri"], model_name,
        tags={"release": "v1", "approval": "pending", "reference.sha256": result["reference_sha256"]},
        await_registration_for=60,
    )
    uri = f"models:/{model_name}/{version.version}"
    loaded = mlflow.catboost.load_model(uri)
    frame = pd.read_csv(result["reference_file"], nrows=len(result["smoke_scores"]))
    np.testing.assert_allclose(loaded.predict_proba(frame)[:, 1], result["smoke_scores"], rtol=0, atol=1e-12)
    if loaded.get_probability_threshold() != result["threshold"]:
        raise RuntimeError("Registry artifact decision threshold differs from the evaluated model")
    client.set_model_version_tag(model_name, version.version, "registry.parity", "passed")
    client.set_tag(result["run_id"], "registered.version", str(version.version))
    summary = {key: result[key] for key in (
        "run_id", "metrics", "threshold", "sizes", "reference_pointer",
    )}
    summary.update(registry_uri=uri, registry_version=str(version.version))
    return summary
