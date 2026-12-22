#!/usr/bin/env bash
set -euo pipefail
revision=${1:-}
if [[ -n ${SSH_ORIGINAL_COMMAND:-} ]]; then
  [[ $SSH_ORIGINAL_COMMAND =~ ^bash\ /opt/churn-release\.sh\ ([0-9a-f]{40})$ ]] || exit 2
  revision=${BASH_REMATCH[1]}
fi
[[ $revision =~ ^[0-9a-f]{40}$ ]] || exit 2
cd /opt/churn
mkdir -p .automation
exec 9>>.automation/lock
flock -w 900 9
[[ -z $(git status --porcelain) ]]
git fetch origin main
if [[ $(git rev-parse FETCH_HEAD) != "$revision" ]]; then
  echo "Skipping $revision because it is no longer the tip of main."
  exit 0
fi
git switch main
git merge --ff-only "$revision"
[[ $(git rev-parse HEAD) == "$revision" ]]
source /etc/churn/deploy.env
export CHURN_DOMAIN EXPECTED_VERSION CHURN_NETRC
bash scripts/deploy.sh
echo "Deployed $revision"
