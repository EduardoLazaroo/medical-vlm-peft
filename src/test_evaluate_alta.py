"""Synthetic tests for ALTA retrieval evaluation."""

import os
import subprocess
import sys
import unittest

import torch
import torch.nn as nn

from src.evaluate_alta import evaluate_model


class FakeModel(nn.Module):
    def forward_img_feature(self, images, _view_count):
        return images

    def forward_txt_feature_single(self, tokens):
        return tokens["input_ids"].float()


class FakeTokenizer:
    def __call__(self, reports, **_kwargs):
        vectors = {"a": [1., 0.], "b": [0., 1.]}
        return {"input_ids": torch.tensor([vectors[report] for report in reports])}


class ALTAEvaluationTests(unittest.TestCase):
    def test_exact_study_retrieval_supports_multiple_positive_queries(self):
        loader = [{
            "images": torch.tensor([[1., 0.], [1., 0.], [0., 1.]]),
            "reports": ["a", "a", "b"],
            "studies": [("p1", "s1"), ("p1", "s1"), ("p2", "s2")],
            "patients": ["p1", "p1", "p2"],
        }]
        metrics, ranks = evaluate_model(FakeModel(), loader, FakeTokenizer(), torch.device("cpu"))
        self.assertEqual(metrics["i2t_recall@1"], 100.0)
        self.assertEqual(metrics["t2i_recall@1"], 100.0)
        self.assertEqual(len(ranks), 3)
        self.assertNotIn("report", ranks[0])

    def test_category_precision_is_reported_separately(self):
        loader = [{
            "images": torch.tensor([[1., 0.], [1., 0.], [0., 1.]]),
            "reports": ["a", "a", "b"],
            "studies": [("p1", "s1"), ("p2", "s2"), ("p3", "s3")],
            "patients": ["p1", "p2", "p3"],
            "categories": ["a", "a", "b"],
        }]
        metrics, _ = evaluate_model(
            FakeModel(), loader, FakeTokenizer(), torch.device("cpu"), category_ranks=(1, 2)
        )
        self.assertEqual(metrics["i2t_category_precision@1"], 100.0)
        self.assertIn("i2t_recall@1", metrics)

    def test_test_split_requires_explicit_protocol_confirmation(self):
        command = [
            sys.executable, "-m", "src.evaluate_alta",
            "--train", "train.csv", "--valid", "valid.csv", "--test", "test.csv",
            "--image-index", "index.csv", "--checkpoint", "model.pt",
            "--output-dir", "result", "--strategy", "alta", "--split", "test",
        ]
        result = subprocess.run(
            command, capture_output=True, text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Confirm the final protocol", result.stderr)


if __name__ == "__main__":
    unittest.main()
