"""
Testes de validação para as funções de cálculo de métricas de recuperação cruzada.
"""

import os
import sys
import unittest
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.metrics import (
    compute_category_precision,
    compute_retrieval_metrics,
    format_retrieval_table,
    paired_patient_bootstrap,
)


def run_synthetic_tests():
    num_samples = 200
    embedding_dim = 128
    torch.manual_seed(42)

    # 1. Teste de alinhamento ideal
    perfect_images = torch.randn(num_samples, embedding_dim)
    perfect_texts = perfect_images.clone()

    metrics_perfect = compute_retrieval_metrics(perfect_images, perfect_texts)
    print("\n[INFO] Cenário 1: Alinhamento ideal")
    print(format_retrieval_table(metrics_perfect))
    assert metrics_perfect["i2t_recall@1"] == 100.0, "Recall@1 deve ser 100% para alinhamento idêntico."
    assert metrics_perfect["i2t_medr"] == 1.0, "Median rank deve ser 1.0."

    # 2. Teste de alinhamento nulo (ruído aleatório)
    random_images = torch.randn(num_samples, embedding_dim)
    random_texts = torch.randn(num_samples, embedding_dim)

    metrics_random = compute_retrieval_metrics(random_images, random_texts)
    print("\n[INFO] Cenário 2: Baseline aleatório")
    print(format_retrieval_table(metrics_random))

    # 3. Teste com sinal calibrado e ruído gaussiano
    base_signal = torch.randn(num_samples, embedding_dim)
    noise_img = torch.randn(num_samples, embedding_dim) * 0.7
    noise_txt = torch.randn(num_samples, embedding_dim) * 0.7

    realistic_images = base_signal + noise_img
    realistic_texts = base_signal + noise_txt

    metrics_realistic = compute_retrieval_metrics(realistic_images, realistic_texts)
    print("\n[INFO] Cenário 3: Sinal calibrado com ruído")
    print(format_retrieval_table(metrics_realistic))

    print("\n[OK] Validação das métricas concluída com sucesso.")


class RetrievalMetricsTests(unittest.TestCase):
    def test_multiple_positives_and_rectangular_inputs(self):
        images = torch.tensor([[1., 0.], [1., 0.], [0., 1.]], requires_grad=True)
        texts = torch.tensor([[1., 0.], [0., 1.]])
        options = {
            "ranks": (1, 2),
            "image_ids": [("patient-a", "study-a"), ("patient-a", "study-a"), ("patient-b", "study-b")],
            "text_ids": [("patient-a", "study-a"), ("patient-b", "study-b")],
        }
        chunked = compute_retrieval_metrics(images, texts, chunk_size=1, **options)
        unchunked = compute_retrieval_metrics(images, texts, chunk_size=10, **options)
        self.assertEqual(chunked, unchunked)
        self.assertEqual(chunked["i2t_recall@1"], 100.0)
        self.assertEqual(chunked["t2i_recall@1"], 100.0)
        self.assertIn("Recall@2", format_retrieval_table(chunked))

    def test_duplicate_positives_are_not_false_negatives(self):
        embeddings = torch.tensor([[1., 0.], [1., 0.]])
        metrics = compute_retrieval_metrics(
            embeddings, embeddings, ranks=(1,),
            image_ids=["same", "same"], text_ids=["same", "same"],
        )
        self.assertEqual(metrics["i2t_recall@1"], 100.0)
        self.assertEqual(metrics["t2i_recall@1"], 100.0)

    def test_invalid_or_incomplete_inputs_fail_explicitly(self):
        images = torch.eye(2)
        with self.assertRaisesRegex(ValueError, "equal numbers"):
            compute_retrieval_metrics(images, torch.ones(3, 2))
        with self.assertRaisesRegex(ValueError, "matching study"):
            compute_retrieval_metrics(images, images, image_ids=["a", "b"], text_ids=["a", "c"])
        with self.assertRaisesRegex(ValueError, "positive integers"):
            compute_retrieval_metrics(images, images, ranks=(0,))
        with self.assertRaisesRegex(ValueError, "non-zero"):
            compute_retrieval_metrics(images, torch.zeros(2, 2))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            format_retrieval_table({})

    def test_category_precision_is_not_pair_recall(self):
        query = torch.tensor([[1., 0.]])
        candidates = torch.tensor([[1., 0.], [0.8, 0.2], [0., 1.]])
        metrics = compute_category_precision(
            query, candidates, ["a"], ["a", "b", "a"], ranks=(1, 2, 3)
        )
        self.assertEqual(metrics["precision@1"], 100.0)
        self.assertEqual(metrics["precision@2"], 50.0)
        self.assertAlmostEqual(metrics["precision@3"], 200.0 / 3.0)

    def test_paired_bootstrap_resamples_patients_not_individual_queries(self):
        reference = np.array([[1, 1, 1], [1, 1, 1]])
        candidate = np.array([[1, 2, 1], [1, 2, 1]])
        result = paired_patient_bootstrap(
            reference, candidate, ["a", "a", "b"], k=1, repetitions=1000, seed=7
        )
        self.assertAlmostEqual(result["difference_pp"], -100.0 / 3.0)
        self.assertAlmostEqual(result["two_sided_lower_pp"], -50.0)
        self.assertAlmostEqual(result["two_sided_upper_pp"], 0.0)
        self.assertEqual(
            result, paired_patient_bootstrap(
                reference, candidate, ["a", "a", "b"], k=1, repetitions=1000, seed=7
            )
        )
        with self.assertRaisesRegex(ValueError, "At least two patients"):
            paired_patient_bootstrap(reference, candidate, ["a", "a", "a"])


if __name__ == "__main__":
    run_synthetic_tests()
