"""Validate ALTA CSV splits against an independently prepared image index."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Mapping, Set, Tuple


INDEX_FIELDS = {"image_path", "subject_id", "study_id", "study_datetime"}
SPLIT_FIELDS = {
    "subject_id", "study_id", "image_path", "auxview_image_path",
    "last_image_path", "last_auxview_image_path", "report",
}


def _read_rows(path: Path, fields: Set[str]):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not fields.issubset(reader.fieldnames):
            raise ValueError(f"{path.name} is missing required columns")
        for row in reader:
            if any(row.get(field) is None or not row[field].strip() for field in fields):
                raise ValueError(f"{path.name} contains an empty required field")
            yield row


def _image_path(value: str, must_exist: bool = False) -> Path:
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        raise ValueError("Image paths must be absolute")
    path = path.resolve(strict=False)
    if must_exist and not path.is_file():
        raise FileNotFoundError("A referenced image file is missing")
    return path


def _timestamp(value: str) -> datetime:
    if "T" not in value and " " not in value:
        raise ValueError("study_datetime must include both date and time")
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("study_datetime must use ISO 8601 format") from exc


def validate_splits(
    split_paths: Mapping[str, Path], image_index_path: Path
) -> Dict[str, Dict[str, int]]:
    """Check patient, study, image and prior-view consistency without logging records.

    The image index must be derived independently from trusted dataset metadata.
    All referenced files are checked for existence, not decoded or inspected.
    """
    if set(split_paths) != {"train", "valid", "test"}:
        raise ValueError("Exactly train, valid and test splits are required")
    index: Dict[Path, Tuple[str, str, datetime]] = {}
    for row in _read_rows(image_index_path, INDEX_FIELDS):
        image = _image_path(row["image_path"])
        if image in index:
            raise ValueError("The image index contains duplicate paths")
        index[image] = (
            row["subject_id"].strip(), row["study_id"].strip(),
            _timestamp(row["study_datetime"]),
        )
    if not index:
        raise ValueError("The image index must not be empty")

    patient_split: Dict[str, str] = {}
    image_split: Dict[Path, str] = {}
    result: Dict[str, Dict[str, int]] = {}
    for split in ("train", "valid", "test"):
        patients = set()
        studies = set()
        records = 0
        prior_records = 0
        for row in _read_rows(Path(split_paths[split]), SPLIT_FIELDS):
            subject = row["subject_id"].strip()
            study = row["study_id"].strip()
            if subject in patient_split and patient_split[subject] != split:
                raise ValueError("A patient appears in more than one split")
            patient_split[subject] = split
            patients.add(subject)
            if (subject, study) in studies:
                raise ValueError(f"{split} contains duplicate studies")
            studies.add((subject, study))

            current_images = [
                row["image_path"].strip(), row["auxview_image_path"].strip()
            ]
            prior_images = [
                row["last_image_path"].strip(), row["last_auxview_image_path"].strip()
            ]
            for name in (
                "image_path", "auxview_image_path", "last_image_path", "last_auxview_image_path"
            ):
                if row[name] != row[name].strip():
                    raise ValueError("Image paths must not contain surrounding whitespace")
            if current_images[0] == "-1":
                raise ValueError("The current frontal image is required")
            current_time = None
            prior_study = None
            for position, raw_path in enumerate(current_images + prior_images):
                if raw_path == "-1":
                    continue
                image = _image_path(raw_path, must_exist=True)
                if image not in index:
                    raise ValueError("A referenced image is missing from the image index")
                if image in image_split and image_split[image] != split:
                    raise ValueError("An image appears in more than one split")
                image_split[image] = split
                indexed_subject, indexed_study, indexed_time = index[image]
                if indexed_subject != subject:
                    raise ValueError("A referenced image belongs to a different patient")
                if position < 2:
                    if indexed_study != study:
                        raise ValueError("A current view belongs to a different study")
                    if current_time is not None and indexed_time != current_time:
                        raise ValueError("Current views have inconsistent study times")
                    current_time = indexed_time
                else:
                    if indexed_study == study:
                        raise ValueError("A prior view belongs to the current study")
                    if prior_study is not None and prior_study != indexed_study:
                        raise ValueError("Prior views belong to different studies")
                    prior_study = indexed_study
                    if current_time is None:
                        raise ValueError("The current study timestamp is missing")
                    try:
                        earlier = indexed_time < current_time
                    except TypeError as exc:
                        raise ValueError("Study timestamps must use consistent time zones") from exc
                    if not earlier:
                        raise ValueError("A prior view is not earlier than the current study")
            records += 1
            prior_records += int(prior_study is not None)
        if not records:
            raise ValueError(f"{split} split must not be empty")
        result[split] = {
            "records": records, "patients": len(patients), "records_with_prior": prior_records
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Validate ALTA data splits and temporal views.")
    for name in ("train", "valid", "test"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--image-index", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = validate_splits(
            {"train": args.train, "valid": args.valid, "test": args.test}, args.image_index
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Data validation failed: {exc}\n")
    print(json.dumps({"splits": report, "image_files_checked": True}, indent=2))


if __name__ == "__main__":
    main()
