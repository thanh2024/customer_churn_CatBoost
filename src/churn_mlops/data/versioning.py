"""Restore and publish DVC snapshots with the MinIO DVC service identity."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def _dvc(command: str, pointer: Path, workspace: Path) -> None:
    environment = {
        **os.environ,
        "AWS_ACCESS_KEY_ID": os.environ["DVC_ACCESS_KEY"],
        "AWS_SECRET_ACCESS_KEY": os.environ["DVC_SECRET_KEY"],
    }
    subprocess.run(["dvc", command, str(pointer)], cwd=workspace, env=environment, check=True)


def restore_snapshot(pointer: Path, expected_sha256: str | None = None) -> bytes:
    """Pull from MinIO using a fresh DVC cache and verify against the pinned hash."""
    root = Path.cwd()
    with TemporaryDirectory(prefix="churn-dvc-") as directory:
        workspace = Path(directory)
        (workspace / ".dvc").mkdir()
        shutil.copyfile(root / ".dvc/config", workspace / ".dvc/config")
        restored_pointer = workspace / pointer.name
        shutil.copyfile(root / pointer, restored_pointer)
        _dvc("pull", Path(pointer.name), workspace)
        content = restored_pointer.with_suffix("").read_bytes()
    if expected_sha256 and hashlib.sha256(content).hexdigest() != expected_sha256:
        raise RuntimeError(f"DVC snapshot does not match the pinned SHA-256: {pointer}")
    return content


def publish_reference(content: bytes) -> tuple[Path, str]:
    checksum = hashlib.sha256(content).hexdigest()
    target = Path("data/versioned/reference") / f"catboost-v1-{checksum[:16]}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != content:
            raise RuntimeError("Existing DVC reference file has different contents")
    else:
        target.write_bytes(content)
    _dvc("add", target, Path.cwd())
    pointer = target.with_suffix(".csv.dvc")
    _dvc("push", pointer, Path.cwd())
    return pointer, checksum


def publish_snapshot(content: bytes, workspace: Path, name: str) -> Path:
    """Push the validated CSV from a fresh DVC workspace and return its pointer."""
    (workspace / ".dvc").mkdir()
    shutil.copyfile(Path(".dvc/config"), workspace / ".dvc/config")
    target = Path(name)
    (workspace / target).write_bytes(content)
    _dvc("add", target, workspace)
    pointer = target.with_suffix(".csv.dvc")
    _dvc("push", pointer, workspace)
    return workspace / pointer


def publish_retraining_snapshot(content: bytes, workspace: Path) -> Path:
    checksum = hashlib.sha256(content).hexdigest()
    return publish_snapshot(content, workspace, f"retraining-{checksum}.csv")
