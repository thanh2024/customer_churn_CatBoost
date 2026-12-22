"""Immutable dataset and data-quality writes to the configured MinIO service."""

import hashlib
import os

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

DATASETS = "mlops-datasets"
REPORTS = "mlops-reports"


def dataset_store():
    return boto3.client(
        "s3",
        endpoint_url=os.environ.get("CHURN_MINIO_ENDPOINT", "http://minio:9000"),
        aws_access_key_id=os.environ["CHURN_DATA_ACCESS_KEY"],
        aws_secret_access_key=os.environ["CHURN_DATA_SECRET_KEY"],
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}),
    )


def read_verified(client, bucket: str, key: str) -> bytes:
    obj = client.get_object(Bucket=bucket, Key=key)
    with obj["Body"] as body:
        content = body.read()
    if hashlib.sha256(content).hexdigest() != obj["Metadata"].get("sha256"):
        raise RuntimeError(f"MinIO object failed its SHA-256 check: s3://{bucket}/{key}")
    return content


def put_immutable(client, bucket: str, key: str, content: bytes, content_type: str) -> None:
    digest = hashlib.sha256(content).hexdigest()
    try:
        client.put_object(
            Bucket=bucket, Key=key, Body=content, ContentType=content_type,
            Metadata={"sha256": digest}, IfNoneMatch="*",
        )
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
            raise
        previous = client.head_object(Bucket=bucket, Key=key)
        if previous["ContentLength"] != len(content) or previous["Metadata"].get("sha256") != digest:
            raise RuntimeError(f"Different content already exists at s3://{bucket}/{key}") from error
