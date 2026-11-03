"""
Metrics calculation module for Cross-Modal Retrieval and Multi-Label Zero-Shot Evaluation.
"""

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def compute_retrieval_metrics(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    ranks: Tuple[int, ...] = (1, 5, 10),
) -> Dict[str, float]:
    """
    Computes bidirectional cross-modal retrieval metrics:
    - Image-to-Text (I -> T) Recall@K and Median Rank
    - Text-to-Image (T -> I) Recall@K and Median Rank

    Args:
        image_embeddings: Tensor of shape (N, D)
        text_embeddings: Tensor of shape (N, D)
        ranks: Tuple of K values for Recall@K (default: 1, 5, 10)

    Returns:
        Dictionary containing all metrics.
    """
    # Normalize embeddings to unit sphere
    image_norm = F.normalize(image_embeddings, p=2, dim=-1)
    text_norm = F.normalize(text_embeddings, p=2, dim=-1)

    # Similarity matrix of shape (N, N)
    sim_matrix = torch.matmul(image_norm, text_norm.t()).cpu().numpy()
    num_samples = sim_matrix.shape[0]

    # Ground truth: sample i corresponds to text i (diagonal elements)
    gt_indices = np.arange(num_samples)

    metrics: Dict[str, float] = {}

    # -------------------------------------------------------------
    # 1. Image-to-Text (I -> T) Retrieval
    # -------------------------------------------------------------
    # For each image (row), rank texts (columns) descending
    i2t_sorted_indices = np.argsort(-sim_matrix, axis=1)

    # Find the position of the correct text for each image
    i2t_ranks = np.zeros(num_samples, dtype=np.int32)
    for i in range(num_samples):
        # Position where ground truth index appears (1-based ranking)
        pos = np.where(i2t_sorted_indices[i] == gt_indices[i])[0][0] + 1
        i2t_ranks[i] = pos

    for k in ranks:
        metrics[f"i2t_recall@{k}"] = float(np.mean(i2t_ranks <= k) * 100.0)
    metrics["i2t_medr"] = float(np.median(i2t_ranks))
    metrics["i2t_meanr"] = float(np.mean(i2t_ranks))

    # -------------------------------------------------------------
    # 2. Text-to-Image (T -> I) Retrieval
    # -------------------------------------------------------------
    # For each text (column), rank images (rows) descending
    t2i_sorted_indices = np.argsort(-sim_matrix.T, axis=1)

    t2i_ranks = np.zeros(num_samples, dtype=np.int32)
    for i in range(num_samples):
        pos = np.where(t2i_sorted_indices[i] == gt_indices[i])[0][0] + 1
        t2i_ranks[i] = pos

    for k in ranks:
        metrics[f"t2i_recall@{k}"] = float(np.mean(t2i_ranks <= k) * 100.0)
    metrics["t2i_medr"] = float(np.median(t2i_ranks))
    metrics["t2i_meanr"] = float(np.mean(t2i_ranks))

    # Overall average Recall
    metrics["mean_recall@1"] = (metrics["i2t_recall@1"] + metrics["t2i_recall@1"]) / 2.0
    metrics["mean_recall@5"] = (metrics["i2t_recall@5"] + metrics["t2i_recall@5"]) / 2.0
    metrics["mean_recall@10"] = (metrics["i2t_recall@10"] + metrics["t2i_recall@10"]) / 2.0

    return metrics


def format_retrieval_table(metrics: Dict[str, float]) -> str:
    """Formats metrics dictionary into a clean markdown table."""
    table = [
        "| Direção | Recall@1 (%) | Recall@5 (%) | Recall@10 (%) | Median Rank |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Imagem $\\to$ Texto (I $\\to$ T) | {metrics.get('i2t_recall@1', 0.0):.2f} | {metrics.get('i2t_recall@5', 0.0):.2f} | {metrics.get('i2t_recall@10', 0.0):.2f} | {metrics.get('i2t_medr', 0.0):.1f} |",
        f"| Texto $\\to$ Imagem (T $\\to$ I) | {metrics.get('t2i_recall@1', 0.0):.2f} | {metrics.get('t2i_recall@5', 0.0):.2f} | {metrics.get('t2i_recall@10', 0.0):.2f} | {metrics.get('t2i_medr', 0.0):.1f} |",
        f"| **Média Bidirecional** | **{metrics.get('mean_recall@1', 0.0):.2f}** | **{metrics.get('mean_recall@5', 0.0):.2f}** | **{metrics.get('mean_recall@10', 0.0):.2f}** | **-** |",
    ]
    return "\n".join(table)

