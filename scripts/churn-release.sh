#!/usr/bin/env bash
set -euo pipefail
[[ $1 =~ ^[0-9a-f]{40}$ ]]
cd /opt/churn
[[ -z $(git status --porcelain) ]]
git fetch origin main
[[ $(git rev-parse FETCH_HEAD) == "$1" ]]
git switch main
git merge --ff-only "$1"
[[ $(git rev-parse HEAD) == "$1" ]]
source /etc/churn/deploy.env
export CHURN_DOMAIN EXPECTED_VERSION CHURN_NETRC
bash scripts/deploy.sh
