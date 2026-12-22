"""Explicit approval and fail-closed promotion for the local Docker Compose stack."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import pwd
import re
import signal
import subprocess
import time
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from uuid import UUID, uuid4


ROOT = Path(__file__).resolve().parents[1]
ALIAS = "production"
POLICY = "phase8-v1"
CHECKS = {"common_holdout", "artifact_parity", "average_precision", "recall", "precision", "staging_api", "rollback"}
SAMPLE = {
    "tenure": 12, "MonthlyCharges": 68.5, "TotalCharges": 822.0, "Contract": "Month-to-month",
    "InternetService": "DSL", "PaymentMethod": "Electronic check", "PaperlessBilling": "Yes",
    "OnlineSecurity": "No", "TechSupport": "No", "SeniorCitizen": 0, "Dependents": "No",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def request_json(base, path, *, method="GET", body=None, content_type="application/json"):
    request = Request(base.rstrip("/") + path, data=body, method=method, headers={"Content-Type": content_type})
    with urlopen(request, timeout=15) as response:
        payload = response.read()
    return json.loads(payload) if payload else None


class Registry:
    def __init__(self, base):
        self.base = base

    def call(self, path, params=None, *, write=False):
        full = "/api/2.0/mlflow/" + path
        if write:
            return request_json(self.base, full, method="POST", body=encoded(params))
        return request_json(self.base, full + ("?" + urlencode(params) if params else ""))

    def artifact_path(self, run, filename):
        prefix = "mlflow-artifacts:/"
        root = run["info"]["artifact_uri"]
        if not root.startswith(prefix):
            raise ValueError("Promotion requires the Compose MLflow artifact proxy")
        return "/api/2.0/mlflow-artifacts/artifacts/" + quote(root[len(prefix):].rstrip("/") + "/" + filename)

    def eligible(self, run_id):
        run = self.call("runs/get", {"run_id": run_id})["run"]
        tags = {item["key"]: item["value"] for item in run["data"].get("tags", [])}
        if (run["info"]["status"] != "FINISHED" or tags.get("model.approval") != "eligible_for_promotion"
                or tags.get("approval.policy") != POLICY):
            raise ValueError("MLflow run is not eligible for promotion")
        report = request_json(self.base, self.artifact_path(run, "evaluation/approval.json"))
        candidate = re.fullmatch(r"models:/(m-[0-9a-f]{32})", report["candidate_uri"])
        baseline = re.fullmatch(r"models:/([A-Za-z0-9_.-]+)/([1-9][0-9]*)", report["baseline_uri"])
        if (report.get("policy") != POLICY or report.get("status") != "eligible_for_promotion"
                or report.get("mlflow_run_id") != run_id or set(report["checks"]) != CHECKS
                or any(check["status"] != "passed" for check in report["checks"].values())
                or report.get("blocking_checks") != [] or not candidate or not baseline):
            raise ValueError("MLflow approval report does not verify eligibility")
        logged = self.call("logged-models/" + candidate[1])["model"]
        if logged["info"].get("source_run_id") != run_id or logged["info"].get("status") != "LOGGED_MODEL_READY":
            raise ValueError("Candidate model is not ready or belongs to another run")
        identity = {"run_id": run_id, "model_name": baseline[1], "baseline_version": baseline[2],
                    "model_id": candidate[1], "report_sha256": sha256(encoded(report)).hexdigest()}
        return run, tags, identity

    def tag(self, run_id, key, value):
        self.call("runs/set-tag", {"run_id": run_id, "key": key, "value": value}, write=True)

    def approve(self, run_id, reason, *, automated=False):
        _, _, identity = self.eligible(run_id)
        record = {**identity, "approved_at": now(), "approved_by": pwd.getpwuid(os.getuid()).pw_name,
                  "reason": reason, "decision_source": "policy" if automated else "operator"}
        self.tag(run_id, "promotion.approval", encoded(record).decode())
        return record

    def alias(self, name):
        model = self.call("registered-models/get", {"name": name})["registered_model"]
        return next((str(item["version"]) for item in model.get("aliases", []) if item["alias"] == ALIAS), None)

    def set_alias(self, name, version):
        self.call("registered-models/alias", {"name": name, "alias": ALIAS, "version": str(version)}, write=True)

    def version(self, name, version):
        return self.call("model-versions/get", {"name": name, "version": str(version)})["model_version"]

    def register(self, identity):
        name, model_id, run_id = (identity[key] for key in ("model_name", "model_id", "run_id"))
        source = f"models:/{model_id}"
        params = {"filter": f"name = '{name}' and run_id = '{run_id}'"}
        versions = self.call("model-versions/search", params).get("model_versions", [])
        version = next((item for item in versions if item.get("model_id") == model_id or item["source"] == source), None)
        if version is None:
            version = self.call("model-versions/create", {"name": name, "source": source,
                                "run_id": run_id, "model_id": model_id}, write=True)["model_version"]
        number = str(version["version"])
        for _ in range(15):
            version = self.version(name, number)
            if version.get("status") == "READY":
                if version.get("run_id") != run_id or not (version.get("model_id") == model_id or version["source"] == source):
                    raise ValueError("Registered model version does not match the approved artifact")
                return number
            if version.get("status") == "FAILED_REGISTRATION":
                break
            time.sleep(2)
        raise RuntimeError("Candidate Registry version did not become ready")

    def record(self, event):
        run_id = event["run_id"]
        run = self.call("runs/get", {"run_id": run_id})["run"]
        path = self.artifact_path(run, f"deployment/{event['id']}.json")
        request_json(self.base, path, method="PUT", body=encoded(event), content_type="application/octet-stream")
        self.tag(run_id, "promotion.status", event["status"])


class Serving:
    def __init__(self, base, timeout):
        self.base = base
        self.timeout = timeout
        self.compose = ["docker", "compose", "--env-file", ".env", "-f", "infrastructure/compose.yaml"]

    def info(self):
        return request_json(self.base, "/model-info")

    def preflight(self, name, version, run_id):
        # The candidate is loaded with the same image and contract loader before changing the alias.
        command = ("import os, sys; from churn_mlops.api.main import _production_model, resolve_serving_version; "
                   "os.environ.pop('CHURN_MODEL_ALIAS', None); "
                   "os.environ['CHURN_MODEL_NAME'], os.environ['CHURN_MODEL_VERSION'] = sys.argv[1:3]; "
                   "model = _production_model(); "
                   "sys.exit(0 if (model.name, model.version, model.run_id) == tuple(sys.argv[1:4]) else 1)")
        subprocess.run(self.compose + ["run", "--rm", "--no-deps", "--pull", "never", "-T", "--entrypoint", "python",
                                       "api", "-c", command, name, version, run_id],
                       cwd=ROOT, timeout=self.timeout, check=True)

    def restart(self):
        subprocess.run(self.compose + ["up", "-d", "--no-deps", "--no-build", "--force-recreate", "--wait",
                                       "--wait-timeout", str(self.timeout), "api"],
                       cwd=ROOT, timeout=self.timeout + 25, check=True)

    def smoke(self, name, version, run_id):
        expected = {"model_name": name, "model_version": version}
        health = request_json(self.base, "/health")
        if health != {"status": "ok", "model_loaded": True, "database": "ok"}:
            raise RuntimeError("Smoke /health failed")
        if request_json(self.base, "/model-version") != expected:
            raise RuntimeError("Smoke /model-version failed")
        info = self.info()
        if (info.get("run_id") != run_id or info.get("model_uri") != f"models:/{name}/{version}"
                or any(info.get(key) != value for key, value in expected.items())):
            raise RuntimeError("Smoke /model-info failed")
        marker = f"phase8-promotion-{uuid4().hex}"
        try:
            result = request_json(self.base, "/predict", method="POST", body=encoded({**SAMPLE, "customer_id": marker}))
        finally:
            # The generated marker restricts cleanup to this smoke request even if HTTP fails after commit.
            sql = (f"DELETE FROM prediction_logs WHERE customer_id = '{marker}' "
                   "RETURNING prediction_id, model_name, model_version, model_run_id, probability, threshold, prediction")
            row = subprocess.run(self.compose + ["exec", "-T", "postgres", "psql", "-qXAt", "-v", "ON_ERROR_STOP=1",
                                                "-U", "postgres", "-d", "churn_ops", "-c", sql], cwd=ROOT,
                                 timeout=15, check=True, capture_output=True, text=True).stdout.splitlines()
        prediction_id = str(UUID(result["prediction_id"]))
        probability, threshold = result["probability"], info["threshold"]
        values = row[0].split("|") if len(row) == 1 else []
        if (len(values) != 7 or values[:4] != [prediction_id, name, version, run_id] or not math.isfinite(probability)
                or not 0 <= probability <= 1 or float(values[4]) != probability or float(values[5]) != threshold
                or int(values[6]) != result["prediction"] or result["prediction"] != int(probability > threshold)
                or any(result.get(key) != value for key, value in expected.items())):
            raise RuntimeError("Smoke /predict or committed prediction log verification failed")


class Promotion:
    def __init__(self, registry, serving, journal):
        self.registry, self.serving, self.journal = registry, serving, journal

    def save(self, event):
        tmp = self.journal.with_suffix(".tmp")
        with tmp.open("wb") as file:
            file.write(encoded(event))
            file.flush()
            os.fsync(file.fileno())
        tmp.replace(self.journal)
        directory = os.open(self.journal.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def finish(self, event):
        self.save(event)
        self.registry.record(event)
        self.journal.unlink()
        return event

    def rollback(self, event):
        name, previous = event["model_name"], event["previous_version"]
        try:
            if self.registry.alias(name) not in (None, previous, event["candidate_version"]):
                raise RuntimeError("Production alias changed outside this rollout")
            self.registry.set_alias(name, previous)
            self.serving.restart()
            self.serving.smoke(name, previous, event["previous_run_id"])
        except (Exception, KeyboardInterrupt) as error:
            event.update(status="rollback_failed", rollback_error=str(error), updated_at=now())
            self.save(event)
            self.registry.record(event)
            raise RuntimeError("Rollback could not be verified. Retry the recover command.") from error
        return self.finish({**event, "status": "rolled_back", "updated_at": now()})

    def recover(self):
        event = json.loads(self.journal.read_text())
        if event["status"] in ("promoted", "rolled_back"):
            return self.finish(event)
        return self.rollback(event)

    def promote(self, run_id):
        if self.journal.exists():
            raise ValueError("An unfinished promotion must be handled with recover first")
        _, tags, identity = self.registry.eligible(run_id)
        approval = json.loads(tags.get("promotion.approval", "{}"))
        if any(approval.get(key) != value for key, value in identity.items()) or not approval.get("approved_by"):
            raise ValueError("No explicit approval matches this candidate and eligibility report")

        live = self.serving.info()
        name, version = identity["model_name"], str(live["model_version"])
        alias = self.registry.alias(name)
        if (live.get("model_name") != name or live.get("model_uri") != f"models:/{name}/{version}"
                or self.registry.version(name, version).get("run_id") != live.get("run_id") or alias not in (None, version)):
            raise ValueError("Current serving version and Registry state disagree")
        if live["run_id"] == run_id and alias == version:
            self.serving.smoke(name, version, run_id)
            return {"status": "already_serving", "run_id": run_id, "version": version}
        if version != identity["baseline_version"]:
            raise ValueError("Candidate was not evaluated against the current serving version")

        candidate = self.registry.register(identity)
        self.serving.preflight(name, candidate, run_id)
        self.serving.preflight(name, version, live["run_id"])
        _, latest_tags, latest_identity = self.registry.eligible(run_id)
        if latest_identity != identity or json.loads(latest_tags.get("promotion.approval", "{}")) != approval:
            raise ValueError("Eligibility or approval changed during promotion preflight")
        if self.serving.info() != live or self.registry.alias(name) != alias:
            raise ValueError("Serving version changed during promotion preflight")
        event = {**identity, "id": str(uuid4()), "previous_version": version, "candidate_version": candidate,
                 "previous_run_id": live["run_id"], "approval": approval, "status": "switching", "started_at": now()}
        self.save(event)
        try:
            self.registry.set_alias(name, candidate)
            self.serving.restart()
            self.serving.smoke(name, candidate, run_id)
        except (Exception, KeyboardInterrupt) as error:
            return self.rollback({**event, "deployment_error": str(error)})
        return self.finish({**event, "status": "promoted", "updated_at": now()})


@contextmanager
def exclusive(directory):
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / "lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlflow-url", default="http://127.0.0.1:5500")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=90)
    subparsers = parser.add_subparsers(dest="action", required=True)
    approve = subparsers.add_parser("approve")
    approve.add_argument("run_id", type=UUID)
    approve.add_argument("--reason", required=True)
    subparsers.add_parser("promote").add_argument("run_id", type=UUID)
    subparsers.add_parser("recover")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    registry = Registry(args.mlflow_url)
    directory = ROOT / ".promotion"
    promotion = Promotion(registry, Serving(args.api_url, args.timeout), directory / "pending.json")

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt("Promotion interrupted")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        with exclusive(directory):
            if args.action == "approve":
                if not args.reason.strip():
                    parser.error("--reason must describe the approval")
                result = registry.approve(args.run_id.hex, args.reason.strip())
            elif args.action == "promote":
                result = promotion.promote(args.run_id.hex)
            else:
                result = promotion.recover()
    except (Exception, KeyboardInterrupt) as error:
        parser.exit(1, f"Promotion error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return int(args.action == "promote" and result["status"] == "rolled_back")


if __name__ == "__main__":
    raise SystemExit(main())
