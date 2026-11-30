"""Tests for patient-level and temporal split validation."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.validate_data import INDEX_FIELDS, SPLIT_FIELDS, validate_splits


class DataValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)
        self.images = {}
        self.index = []
        for name, patient, study, date in (
            ("train", "p1", "s1", "2020-02-01T10:00:00"),
            ("prior", "p1", "s0", "2020-01-01T10:00:00"),
            ("valid", "p2", "s2", "2020-02-01T10:00:00"),
            ("test", "p3", "s3", "2020-02-01T10:00:00"),
        ):
            path = self.root / f"{name}.jpg"
            path.touch()
            self.images[name] = str(path)
            self.index.append({
                "image_path": str(path), "subject_id": patient,
                "study_id": study, "study_datetime": date,
            })
        self.rows = {
            "train": self.row("p1", "s1", self.images["train"], self.images["prior"]),
            "valid": self.row("p2", "s2", self.images["valid"]),
            "test": self.row("p3", "s3", self.images["test"]),
        }

    def row(self, subject, study, image, prior="-1"):
        return {
            "subject_id": subject, "study_id": study, "image_path": image,
            "auxview_image_path": "-1", "last_image_path": prior,
            "last_auxview_image_path": "-1", "report": "synthetic report",
        }

    def validate(self):
        index_path = self.root / "image_index.csv"
        with index_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(INDEX_FIELDS))
            writer.writeheader()
            writer.writerows(self.index)
        paths = {}
        for split, row in self.rows.items():
            path = self.root / f"{split}.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(SPLIT_FIELDS))
                writer.writeheader()
                writer.writerow(row)
            paths[split] = path
        return validate_splits(paths, index_path)

    def test_valid_splits_and_prior_view(self):
        report = self.validate()
        self.assertEqual(report["train"]["records_with_prior"], 1)
        self.assertEqual(report["test"]["patients"], 1)

    def test_patient_leakage_fails_without_exposing_identifier(self):
        self.rows["valid"]["subject_id"] = "p1"
        with self.assertRaisesRegex(ValueError, "patient appears in more than one split") as error:
            self.validate()
        self.assertNotIn("p1", str(error.exception))

    def test_prior_from_another_patient_is_rejected(self):
        self.index[1]["subject_id"] = "p2"
        with self.assertRaisesRegex(ValueError, "different patient"):
            self.validate()

    def test_future_prior_is_rejected(self):
        self.index[1]["study_datetime"] = "2021-01-01T10:00:00"
        with self.assertRaisesRegex(ValueError, "not earlier"):
            self.validate()

    def test_empty_report_and_missing_file_are_rejected(self):
        self.rows["train"]["report"] = ""
        with self.assertRaisesRegex(ValueError, "empty required field"):
            self.validate()
        self.rows["train"]["report"] = "synthetic report"
        Path(self.images["prior"]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.validate()


if __name__ == "__main__":
    unittest.main()
