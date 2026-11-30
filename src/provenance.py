"""Content fingerprints for local research inputs."""

import hashlib
from pathlib import Path
from typing import Sequence


TRAINING_FILES = (
    "alta_repo/adapter_block.py", "alta_repo/cxrbert.py", "alta_repo/loss_functions.py",
    "alta_repo/model.py", "alta_repo/pretrain_datasets.py", "alta_repo/util/lr_sched.py",
    "alta_repo/util/pos_embed.py", "alta_repo/util/trainable_params.py",
    "src/alta_experiments.py", "src/peft_modules.py", "src/provenance.py",
    "src/train_alta.py", "src/validate_data.py",
)
EVALUATION_FILES = ("src/evaluate_alta.py", "src/metrics.py", "src/provenance.py")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_sha256(path: Path) -> str:
    if not path.is_dir():
        raise ValueError("The model directory does not exist")
    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise ValueError("The model directory must not be empty")
    digest = hashlib.sha256()
    for item in files:
        digest.update(str(item.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(item).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def files_sha256(root: Path, relative_paths: Sequence[str]) -> str:
    if not relative_paths:
        raise ValueError("At least one source file is required")
    digest = hashlib.sha256()
    for name in sorted(relative_paths):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(root / name).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()
