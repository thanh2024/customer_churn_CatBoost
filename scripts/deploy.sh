#!/usr/bin/env bash
# Update an existing VPS with a provisioned MLflow registry.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CHURN_DOMAIN:?missing domain}"
: "${EXPECTED_VERSION:?missing approved version}"
: "${CHURN_NETRC:?missing path to protected curl netrc}"
[[ -s .env && -s "$CHURN_NETRC" && ! -e .promotion/pending.json ]]
compose=(docker compose --env-file .env -f infrastructure/compose.yaml --profile serving --profile monitoring)
"${compose[@]}" config --quiet
"${compose[@]}" build api monitoring
"${compose[@]}" up -d --no-deps --wait --wait-timeout 180 api
curl -fsS --max-time 15 --netrc-file "$CHURN_NETRC" "https://$CHURN_DOMAIN/health" >/dev/null
curl -fsS --max-time 15 --netrc-file "$CHURN_NETRC" "https://$CHURN_DOMAIN/model-version" |
  python3 -c 'import sys,json
if json.load(sys.stdin) != {"model_name":"telco-churn-catboost","model_version":sys.argv[1]}:
    sys.exit("Unexpected serving version")' "$EXPECTED_VERSION"
"${compose[@]}" up -d --no-deps --wait monitoring
