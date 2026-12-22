#!/usr/bin/env bash
# Update an existing VPS with a provisioned MLflow registry.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -s .env && ! -e .promotion/pending.json ]]
if [[ -n ${CHURN_DOMAIN:-} || -n ${CHURN_NETRC:-} ]]; then
  : "${CHURN_DOMAIN:?missing domain}"
  : "${CHURN_NETRC:?missing path to protected curl netrc}"
  [[ -s $CHURN_NETRC ]]
fi

compose=(docker compose --env-file .env -f infrastructure/compose.yaml
  --profile serving --profile training --profile monitoring --profile drive)
"${compose[@]}" config --quiet
if [[ ${EXPECTED_VERSION:-auto} == auto ]]; then
  live_address=$("${compose[@]}" port api 8000)
  EXPECTED_VERSION=$(curl -fsS --max-time 15 "http://$live_address/model-version" |
    python3 -c 'import json,re,sys
model = json.load(sys.stdin)
version = model["model_version"]
if model["model_name"] != "telco-churn-catboost" or not re.fullmatch(r"[1-9][0-9]*", version):
    sys.exit("Invalid current serving model")
print(version)')
fi
running_services=$("${compose[@]}" ps --status running --services)
services=(api)
for service in collector monitoring; do
  if grep -Fxq "$service" <<< "$running_services"; then
    services+=("$service")
  fi
done

verify_api() {
  local base_url=$1
  shift
  curl -fsS --max-time 15 "$@" "$base_url/health" >/dev/null
  curl -fsS --max-time 15 "$@" "$base_url/model-version" |
    python3 -c 'import sys,json
if json.load(sys.stdin) != {"model_name":"telco-churn-catboost","model_version":sys.argv[1]}:
    sys.exit("Unexpected serving version")' "$EXPECTED_VERSION"
}

"${compose[@]}" build training api collector monitoring
"${compose[@]}" up -d --no-deps --wait --wait-timeout 180 api
api_address=$("${compose[@]}" port api 8000)
verify_api "http://$api_address"
if [[ -n ${CHURN_DOMAIN:-} ]]; then
  verify_api "https://$CHURN_DOMAIN" --netrc-file "$CHURN_NETRC"
fi
if ((${#services[@]} > 1)); then
  "${compose[@]}" up -d --no-deps --wait --wait-timeout 180 "${services[@]:1}"
fi
