#!/usr/bin/env bash
set -euo pipefail
[[ $EUID == 0 ]] || { echo "Run this installer as root on the VPS" >&2; exit 1; }
bundle=${1:?path to validated V1 lineage archive}
bundle=$(realpath "$bundle")
worktree=/opt/churn
cd "$worktree"
getent passwd churn-deploy >/dev/null
runuser -u churn-deploy -- test -r "$worktree/.env"
install -d -m 0700 -o churn-deploy -g churn-deploy .automation
staging=$(mktemp -d "$worktree/.automation/lineage.XXXXXXXX")
trap 'rm -f -- "$staging"/{training.csv,reference.csv,partitions.csv,lineage.json}; rmdir -- "$staging"' EXIT
tar --extract --gzip --file "$bundle" --directory "$staging" --no-same-owner --no-same-permissions \
  training.csv reference.csv partitions.csv lineage.json
for file in training.csv reference.csv partitions.csv lineage.json; do
  [[ -f "$staging/$file" && ! -L "$staging/$file" ]]
done
chown -R churn-deploy:churn-deploy "$staging"

compose=(runuser -u churn-deploy -- docker compose --env-file .env -f infrastructure/compose.yaml
  --profile drive --profile training --profile monitoring --profile serving)
"${compose[@]}" build collector training monitoring
"${compose[@]}" -f infrastructure/compose.pipeline.yaml run --rm --no-deps --pull never -T --entrypoint python \
  -v "$staging:/bootstrap:ro" -v "$worktree/scripts/bootstrap_v1_lineage.py:/bootstrap_v1_lineage.py:ro" \
  training /bootstrap_v1_lineage.py

install -m 0755 -o root -g root scripts/churn-release.sh /opt/churn-release.sh
install -d -m 0755 /etc/churn
touch /etc/churn/deploy.env
if grep -q '^EXPECTED_VERSION=' /etc/churn/deploy.env; then
  sed -i 's/^EXPECTED_VERSION=.*/EXPECTED_VERSION=auto/' /etc/churn/deploy.env
else
  printf 'EXPECTED_VERSION=auto\n' >> /etc/churn/deploy.env
fi
chown root:churn-deploy /etc/churn/deploy.env
chmod 0640 /etc/churn/deploy.env
install -m 0644 infrastructure/systemd/churn-pipeline.{service,timer} /etc/systemd/system/
systemctl daemon-reload
"${compose[@]}" stop collector monitoring
systemctl enable --now churn-pipeline.timer
systemctl start --no-block churn-pipeline.service
