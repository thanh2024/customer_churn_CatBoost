#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
compose=(docker compose --env-file .env -f infrastructure/compose.yaml)
"${compose[@]}" --profile '*' config --quiet
"${compose[@]}" -f infrastructure/compose.pipeline.yaml --profile '*' config --quiet
if [[ ${1:-} == --build ]]; then
  "${compose[@]}" --profile training build collector monitoring training
fi
mounts=(-v "$PWD/tests:/tests:ro" -v "$PWD/scripts:/app/scripts:ro" -v "$PWD/configs/schema_v1.json:/app/configs/schema_v1.json:ro" -v "$PWD/configs/model_v1.json:/app/configs/model_v1.json:ro" -v "$PWD/src:/app/src:ro")
run_tests() {
  docker run --rm --network none "${mounts[@]}" -e PYTHONPATH=/app/src:/app:/tests/unit \
    --entrypoint python "$1" -m unittest -v "${@:2}"
}
modules=()
for file in tests/unit/test_*.py; do
  case "$file" in
    */test_google_drive.py|*/test_monthly_drift.py|*/test_training_v1.py) continue ;;
  esac
  name=$(basename "$file" .py)
  modules+=("$name")
done
run_tests churn-drive-collector:phase-3 test_google_drive
run_tests churn-monitoring:phase-7 test_monthly_drift
run_tests churn-training:phase-5 "${modules[@]}"
if [[ ${1:-} == --with-data ]]; then
  mounts+=(-v "$PWD/data/versioned/training:/app/data/versioned/training:ro")
  run_tests churn-training:phase-5 test_training_v1
fi
