"""
Testes de validação para as funções de cálculo de métricas de recuperação cruzada.
"""

import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.metrics import compute_retrieval_metrics, format_retrieval_table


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


if __name__ == "__main__":
    run_synthetic_tests()
