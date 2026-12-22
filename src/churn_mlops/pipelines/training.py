"""Run CatBoost baseline training or drift-based retraining on ZenML."""

import argparse
import json
import os
from uuid import UUID

import mlflow
from zenml import pipeline, step
from zenml.client import Client

from churn_mlops.model.registry import register_candidate
from churn_mlops.model.retrain import retrain_from_monitoring
from churn_mlops.model.train import train_v1


@step(enable_cache=False)
def train_and_evaluate(config_path: str, schema_path: str) -> dict:
    return train_v1(config_path, schema_path)


@step(enable_cache=False)
def register(result: dict) -> dict:
    summary = register_candidate(result)
    print("PHASE_5_RESULT " + json.dumps(summary, sort_keys=True), flush=True)
    return summary


@pipeline(enable_cache=False)
def telco_v1_training(config_path: str, schema_path: str):
    register(train_and_evaluate(config_path, schema_path))


@step(enable_cache=False)
def compare_challenger(monitoring_run_id: str, config_path: str, schema_path: str) -> dict:
    result = retrain_from_monitoring(UUID(monitoring_run_id), config_path, schema_path, os.environ["MLFLOW_TRACKING_URI"])
    print("PHASE_8_RESULT " + json.dumps(result, sort_keys=True), flush=True)
    return result


@pipeline(enable_cache=False)
def telco_retraining(monitoring_run_id: str, config_path: str, schema_path: str):
    compare_challenger(monitoring_run_id, config_path, schema_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model_v1.json")
    parser.add_argument("--schema", default="configs/schema_v1.json")
    parser.add_argument("--monitoring-run-id", type=UUID, help="retrain on the batch requested by this monitoring run")
    args = parser.parse_args()
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        parser.error("set MLFLOW_TRACKING_URI to the tracking server")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    Client().activate_stack("churn-local")
    if args.monitoring_run_id:
        telco_retraining(str(args.monitoring_run_id), args.config, args.schema)
    else:
        telco_v1_training(args.config, args.schema)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
