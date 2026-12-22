"""Run one scheduled Drive-to-production cycle using existing Compose services."""

import argparse
import json
import subprocess
import sys
from uuid import UUID

from scripts.promote_model import POLICY, ROOT, Promotion, Registry, Serving, exclusive


class Pipeline:
    def __init__(self, mlflow_url, api_url, timeout):
        self.compose = ["docker", "compose", "--env-file", ".env", "-f", "infrastructure/compose.yaml",
                        "-f", "infrastructure/compose.pipeline.yaml",
                        "--profile", "drive", "--profile", "training", "--profile", "monitoring", "--profile", "serving"]
        self.registry = Registry(mlflow_url)
        self.serving = Serving(api_url, timeout)
        self.serving.compose = self.compose
        self.promotion_dir = ROOT / ".promotion"
        self.promotion = Promotion(self.registry, self.serving, self.promotion_dir / "pending.json")

    def compose_run(self, *args, stdin=None, timeout=3600, allowed=(0,)):
        result = subprocess.run(self.compose + list(args), cwd=ROOT, input=stdin, text=True,
                                timeout=timeout, stdout=subprocess.PIPE)
        if result.returncode not in allowed:
            result.check_returncode()
        return result.stdout

    def job(self, service, *args, allowed=(0,)):
        return self.compose_run("run", "--rm", "--no-deps", "--pull", "never", "-T", service, *args,
                                allowed=allowed)

    def query(self, sql, **variables):
        options = [item for key, value in variables.items() for item in ("-v", f"{key}={value}")]
        return self.compose_run("exec", "-T", "postgres", "psql", "-qXAt", "-v", "ON_ERROR_STOP=1", "-U", "postgres",
                                "-d", "churn_ops", *options, stdin=sql, timeout=30).strip()

    def pending(self):
        return json.loads(self.query("""
            SELECT COALESCE(json_agg(batch ORDER BY period, collected_at, batch_id), '[]') FROM (
                SELECT b.batch_id, to_char(b.period, 'YYYY-MM') AS period, d.collected_at,
                       COALESCE(p.progress, '{}'::jsonb) AS progress
                FROM data_batches b JOIN drive_file_versions d USING (batch_id)
                LEFT JOIN pipeline_batches p USING (batch_id)
                WHERE b.kind = 'features' AND b.status = 'validated' AND NOT COALESCE(p.completed, false)
                  AND (p.batch_id IS NOT NULL OR NOT EXISTS (
                      SELECT 1 FROM drive_file_versions newer WHERE newer.file_id = d.file_id
                        AND newer.period = d.period AND (newer.collected_at, newer.batch_id) > (d.collected_at, d.batch_id)
                  ))
            ) batch;
        """))

    def save(self, batch_id, progress, completed=False):
        self.query("""
            INSERT INTO pipeline_batches (batch_id, progress, completed)
            VALUES (:'batch', :'progress', :'completed')
            ON CONFLICT (batch_id) DO UPDATE SET progress = excluded.progress,
                completed = excluded.completed, updated_at = now();
        """, batch=batch_id, progress=json.dumps(progress, allow_nan=False), completed=completed)
        print(json.dumps({"batch_id": batch_id, **progress}, sort_keys=True), flush=True)

    def rollout(self, run_id):
        with exclusive(self.promotion_dir):
            if self.promotion.journal.exists():
                pending = json.loads(self.promotion.journal.read_text())
                if pending["run_id"] != run_id:
                    raise RuntimeError("Recover the other pending model promotion before deploying this candidate")
                return self.promotion.recover()
            _, tags, identity = self.registry.eligible(run_id)
            if tags.get("promotion.status") in {"promoted", "rolled_back"}:
                return {"status": tags["promotion.status"]}
            live = self.serving.info()
            if live["run_id"] != run_id and (live["model_name"], str(live["model_version"])) != (
                identity["model_name"], identity["baseline_version"],
            ):
                return {"status": "stale_baseline"}
            self.registry.approve(run_id, f"Automatic approval after all checks passed under {POLICY}", automated=True)
            return self.promotion.promote(run_id)

    def process(self, batch):
        batch_id = str(UUID(batch["batch_id"]))
        progress = batch["progress"]
        if not progress.get("candidate_run_id"):
            live = self.serving.info()
            observation = json.loads(self.job("monitoring", "--month", batch["period"], "--batch-id", batch_id,
                                              "--model-uri", live["model_uri"], "--model-run-id", live["run_id"],
                                              allowed=(0, 1))
                                     .strip().splitlines()[-1])
            if observation["batch_id"] != batch_id or observation["model_uri"] != live["model_uri"]:
                raise RuntimeError("Monitoring did not use the requested batch and serving model")
            if observation["status"] == "error":
                raise RuntimeError("Monitoring infrastructure failed for this batch")
            progress = {"monitoring_run_id": observation["run_id"], "baseline_uri": live["model_uri"],
                        "status": observation["retraining"]["status"]}
            if progress["status"] != "requested":
                self.save(batch_id, progress, completed=True)
                return
            output = self.job("training", "--monitoring-run-id", observation["run_id"])
            comparison = next(json.JSONDecoder().raw_decode(line.split("PHASE_8_RESULT ", 1)[1])[0]
                              for line in reversed(output.splitlines()) if "PHASE_8_RESULT " in line)
            if (comparison["batch_id"] != batch_id or comparison["baseline_mlflow_run_id"] != live["run_id"]
                    or comparison["monitoring_run_id"] != observation["run_id"]):
                raise RuntimeError("Training result does not match the monitoring run")
            progress.update(candidate_run_id=UUID(comparison["mlflow_run_id"]).hex,
                            status=comparison["approval"]["status"])
            if progress["status"] == "blocked":
                progress["blocked_run_id"] = progress.pop("candidate_run_id")
                self.save(batch_id, progress)
                return
            if progress["status"] != "eligible_for_promotion" or not comparison.get("dataset_dvc_pointer"):
                if progress["status"] == "eligible_for_promotion":
                    progress["status"] = "missing_dvc_snapshot"
                self.save(batch_id, progress, completed=True)
                return
            if comparison["sizes"]["train"] < observation["min_rows"]:
                self.save(batch_id, {**progress, "status": "insufficient_reference_rows"}, completed=True)
                return
            self.save(batch_id, progress)
        result = self.rollout(progress["candidate_run_id"])
        self.save(batch_id, {**progress, "status": result["status"], "rollout": result}, completed=True)

    def run(self):
        failed = False
        try:
            print(self.job("collector", "--once").strip(), flush=True)
        except subprocess.CalledProcessError:
            failed = True
            print("Drive scan reported a failure. Processing batches already in staging.", file=sys.stderr, flush=True)
        print(self.job("data", "staged", "--pending").strip(), flush=True)
        migration = ROOT / "infrastructure/postgres/migrations/009_pipeline_batches.sql"
        self.query(migration.read_text(encoding="utf-8"))
        for batch in self.pending():
            try:
                self.process(batch)
            except (RuntimeError, ValueError, OSError, KeyError, StopIteration, subprocess.SubprocessError) as error:
                failed = True
                print(f"Pipeline batch {batch['batch_id']} will retry after failure: {error}", file=sys.stderr, flush=True)
        return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlflow-url", default="http://127.0.0.1:5500")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    try:
        with exclusive(ROOT / ".automation"):
            return Pipeline(args.mlflow_url, args.api_url, args.timeout).run()
    except BlockingIOError:
        print("A release or pipeline cycle is still running", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
