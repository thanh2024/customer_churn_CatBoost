#!/usr/bin/env bash
# Stream dumps into isolated, disposable storage. No persistent backup is retained.
set -euo pipefail
cd "$(dirname "$0")/.."
source_db=(docker compose --env-file .env -f infrastructure/compose.yaml exec -T postgres)
target=$(docker run --rm -d --network none --tmpfs /var/lib/postgresql/data:rw,size=1g \
  -e POSTGRES_HOST_AUTH_METHOD=trust postgres:16.13-alpine)
trap 'docker stop "$target" >/dev/null' EXIT
for i in {1..60}; do
  if docker exec "$target" pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; then break; fi
  sleep 1
done
for db in churn_ops mlflow; do
  docker exec "$target" createdb -U postgres "$db"
  "${source_db[@]}" pg_dump -U postgres -Fc --no-acl "$db" |
    docker exec -i "$target" pg_restore --exit-on-error --no-owner --no-acl -U postgres -d "$db"
  if [[ $db == churn_ops ]]; then
    query='SELECT count(*) FROM prediction_logs'
  else
    query='SELECT count(*) FROM model_versions'
  fi
  expected=$("${source_db[@]}" psql -XAt -U postgres -d "$db" -c "$query")
  actual=$(docker exec "$target" psql -XAt -U postgres -d "$db" -c "$query")
  [[ $actual == "$expected" ]] || { echo "$db count mismatch" >&2; exit 1; }
  echo "$db restored and sample table count verified"
done
