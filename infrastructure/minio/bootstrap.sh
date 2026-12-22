#!/bin/sh
set -eu

mc alias set churn http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null
for bucket in mlops-datasets mlops-artifacts mlops-monitoring mlops-reports; do
    mc mb --ignore-existing "churn/$bucket"
done

configure_writer() {
    identity=$1
    secret=$2
    bucket=$3
    prefixes=$4
    policy=${5:-$identity}
    list_prefixes=$(printf "%s" "$prefixes" | jq -Rc 'split(" ") | map(., . + "/*")')
    objects=$(printf "%s" "$prefixes" | jq -Rc --arg bucket "$bucket" 'split(" ") | map("arn:aws:s3:::" + $bucket + "/" + . + "/*")')
    policy_file=$(mktemp)
    cat > "$policy_file" <<JSON
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetBucketLocation", "s3:GetBucketVersioning"],
      "Resource": ["arn:aws:s3:::$bucket"]
    },
    {
      "Effect": "Allow",
      "Action": ["s3:ListBucket"],
      "Resource": ["arn:aws:s3:::$bucket"],
      "Condition": {"StringLike": {"s3:prefix": $list_prefixes}}
    },
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"],
      "Resource": $objects
    }
  ]
}
JSON
    mc admin policy create churn "$policy" "$policy_file" >/dev/null
    rm -f "$policy_file"
    mc admin user add churn "$identity" "$secret" >/dev/null
    policies=$(mc admin user info --json churn "$identity" | jq -r '.policyName // ""')
    case ",$policies," in
        *,"$policy",*) ;;
        *) mc admin policy attach churn "$policy" --user "$identity" >/dev/null ;;
    esac
}

configure_writer "$MLFLOW_S3_ACCESS_KEY" "$MLFLOW_S3_SECRET_KEY" mlops-artifacts experiments
configure_writer "$ZENML_S3_ACCESS_KEY" "$ZENML_S3_SECRET_KEY" mlops-artifacts zenml

if [ -n "${CHURN_DATA_SECRET_KEY:-}" ] && [ -n "${DVC_SECRET_KEY:-}" ]; then
    configure_writer "$CHURN_DATA_ACCESS_KEY" "$CHURN_DATA_SECRET_KEY" mlops-datasets "raw processed production quarantine"
    configure_writer "$CHURN_DATA_ACCESS_KEY" "$CHURN_DATA_SECRET_KEY" mlops-reports "data-quality evidently" churn-data-reports
    configure_writer "$DVC_ACCESS_KEY" "$DVC_SECRET_KEY" mlops-datasets dvc
fi
