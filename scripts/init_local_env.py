"""Create a local Compose environment once without printing secrets."""

from os import open as open_file
from pathlib import Path
from secrets import token_hex

ROOT = Path(__file__).resolve().parents[1]
LOCAL_SECRETS = {
    "POSTGRES_PASSWORD",
    "CHURN_DB_PASSWORD",
    "MLFLOW_DB_PASSWORD",
    "MINIO_ROOT_PASSWORD",
    "MLFLOW_S3_SECRET_KEY",
    "ZENML_S3_SECRET_KEY",
    "ZENML_ADMIN_PASSWORD",
    "ZENML_JWT_SECRET",
    "CHURN_DATA_SECRET_KEY",
    "DVC_SECRET_KEY",
}
template = (ROOT / ".env.example").read_text()
lines = [
    f"{line}{token_hex(24)}" if line.endswith("=") and line[:-1] in LOCAL_SECRETS else line
    for line in template.splitlines()
]

try:
    with open(
        ROOT / ".env", mode="x", encoding="utf-8",
        opener=lambda path, flags: open_file(path, flags, 0o600),
    ) as output:
        output.write("\n".join(lines) + "\n")
except FileExistsError:
    print("Using existing .env")
else:
    print("Created local .env")
