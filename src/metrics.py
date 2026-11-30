"""Metrics for paired and multi-positive image-text retrieval."""

import math
import re
from numbers import Real
from typing import Dict, Hashable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _embeddings(values: torch.Tensor, name: str) -> np.ndarray:
    if not isinstance(values, torch.Tensor) or values.ndim != 2 or not values.shape[0]:
        raise ValueError(f"{name} must be a non-empty matrix")
    values = values.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(values).all() or torch.any(torch.linalg.vector_norm(values, dim=1) == 0):
        raise ValueError(f"{name} must contain finite, non-zero embeddings")
    return F.normalize(values, p=2, dim=1).numpy()


def _identifiers(values: Sequence[Hashable], size: int, name: str) -> np.ndarray:
    if len(values) != size:
        raise ValueError(f"{name} must contain one identifier per embedding")
    result = np.empty(size, dtype=object)
    for index, value in enumerate(values):
        try:
            hash(value)
        except TypeError as exc:
            raise ValueError(f"{name} identifiers must be hashable") from exc
        if value is None or value == "" or (isinstance(value, Real) and not math.isfinite(value)):
            raise ValueError(f"{name} contains a missing or invalid identifier")
        result[index] = value
    return result


def _validate_ranks(ranks: Tuple[int, ...]) -> Tuple[int, ...]:
    if not ranks or any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in ranks):
        raise ValueError("ranks must contain positive integers")
    return tuple(sorted(set(ranks)))


def _encode_identifiers(left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mapping: Dict[Hashable, int] = {}

    def encode(values: np.ndarray) -> np.ndarray:
        encoded = np.empty(len(values), dtype=np.int64)
        for index, value in enumerate(values):
            if value not in mapping:
                mapping[value] = len(mapping)
            encoded[index] = mapping[value]
        return encoded

    return encode(left), encode(right)


def _ordered_candidates(
    queries: np.ndarray, candidates: np.ndarray, chunk_size: int,
):
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    for start in range(0, len(queries), chunk_size):
        scores = queries[start:start + chunk_size] @ candidates.T
        yield start, np.argsort(-scores, axis=1, kind="stable")


def _first_positive_ranks(
    queries: np.ndarray,
    candidates: np.ndarray,
    query_ids: np.ndarray,
    candidate_ids: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    ranks = np.empty(len(queries), dtype=np.int64)
    for start, order in _ordered_candidates(queries, candidates, chunk_size):
        for offset, indices in enumerate(order):
            matches = candidate_ids[indices] == query_ids[start + offset]
            if not np.any(matches):
                raise ValueError("Every query must have at least one matching candidate")
            ranks[start + offset] = int(np.flatnonzero(matches)[0]) + 1
    return ranks


def compute_retrieval_ranks(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    image_ids: Optional[Sequence[Hashable]] = None,
    text_ids: Optional[Sequence[Hashable]] = None,
    chunk_size: int = 256,
) -> Dict[str, np.ndarray]:
    """Return one-based rank of the first matching study in each direction.

    With no IDs, equal-sized inputs are assumed to be paired by row. Otherwise,
    repeated IDs express multiple positive images or texts for the same study.
    """
    images = _embeddings(image_embeddings, "image_embeddings")
    texts = _embeddings(text_embeddings, "text_embeddings")
    if images.shape[1] != texts.shape[1]:
        raise ValueError("Image and text embedding dimensions must match")
    if (image_ids is None) != (text_ids is None):
        raise ValueError("Provide both image_ids and text_ids, or neither")
    if image_ids is None:
        if len(images) != len(texts):
            raise ValueError("Diagonal pairing requires equal numbers of images and texts")
        image_ids = list(range(len(images)))
        text_ids = list(range(len(texts)))
    image_keys = _identifiers(image_ids, len(images), "image_ids")
    text_keys = _identifiers(text_ids, len(texts), "text_ids")
    if set(image_keys) != set(text_keys):
        raise ValueError("Every image and text must have at least one matching study")
    image_keys, text_keys = _encode_identifiers(image_keys, text_keys)
    return {
        "i2t": _first_positive_ranks(images, texts, image_keys, text_keys, chunk_size),
        "t2i": _first_positive_ranks(texts, images, text_keys, image_keys, chunk_size),
    }


def compute_retrieval_metrics(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    ranks: Tuple[int, ...] = (1, 5, 10),
    image_ids: Optional[Sequence[Hashable]] = None,
    text_ids: Optional[Sequence[Hashable]] = None,
    chunk_size: int = 256,
) -> Dict[str, float]:
    """Calculate bidirectional Recall@K and ranks in percent and one-based positions."""
    positions = compute_retrieval_ranks(
        image_embeddings, text_embeddings, image_ids, text_ids, chunk_size
    )
    return summarize_retrieval_ranks(positions, ranks)


def summarize_retrieval_ranks(
    positions: Dict[str, np.ndarray], ranks: Tuple[int, ...] = (1, 5, 10)
) -> Dict[str, float]:
    """Summarize already-computed ranks without repeating the similarity search."""
    ks = _validate_ranks(ranks)
    if set(positions) != {"i2t", "t2i"}:
        raise ValueError("Both retrieval directions are required")
    metrics: Dict[str, float] = {}
    for direction, values in positions.items():
        values = np.asarray(values)
        if (
            values.ndim != 1 or not values.size
            or not np.issubdtype(values.dtype, np.integer) or np.any(values < 1)
        ):
            raise ValueError("Retrieval ranks must be non-empty positive integer vectors")
        for k in ks:
            metrics[f"{direction}_recall@{k}"] = float(np.mean(values <= k) * 100.0)
        metrics[f"{direction}_medr"] = float(np.median(values))
        metrics[f"{direction}_meanr"] = float(np.mean(values))
    for k in ks:
        metrics[f"mean_recall@{k}"] = (
            metrics[f"i2t_recall@{k}"] + metrics[f"t2i_recall@{k}"]
        ) / 2.0
    return metrics


def compute_category_precision(
    query_embeddings: torch.Tensor,
    candidate_embeddings: torch.Tensor,
    query_labels: Sequence[Hashable],
    candidate_labels: Sequence[Hashable],
    ranks: Tuple[int, ...] = (5, 10, 100),
    chunk_size: int = 256,
) -> Dict[str, float]:
    """Compute P@K by category, separately from exact-pair Recall@K."""
    queries = _embeddings(query_embeddings, "query_embeddings")
    candidates = _embeddings(candidate_embeddings, "candidate_embeddings")
    if queries.shape[1] != candidates.shape[1]:
        raise ValueError("Query and candidate embedding dimensions must match")
    ks = _validate_ranks(ranks)
    if max(ks) > len(candidates):
        raise ValueError("Precision@K requires at least K candidates")
    query_keys = _identifiers(query_labels, len(queries), "query_labels")
    candidate_keys = _identifiers(candidate_labels, len(candidates), "candidate_labels")
    query_keys, candidate_keys = _encode_identifiers(query_keys, candidate_keys)
    totals = {k: 0.0 for k in ks}
    for start, order in _ordered_candidates(queries, candidates, chunk_size):
        for offset, indices in enumerate(order):
            relevant = candidate_keys[indices] == query_keys[start + offset]
            for k in ks:
                totals[k] += float(np.mean(relevant[:k]))
    return {f"precision@{k}": totals[k] / len(queries) * 100.0 for k in ks}


def paired_patient_bootstrap(
    reference_ranks: np.ndarray,
    candidate_ranks: np.ndarray,
    patient_ids: Sequence[Hashable],
    k: int = 5,
    repetitions: int = 10000,
    seed: int = 42,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """Bootstrap paired query-level Recall@K differences by patient.

    Rank arrays have shape (seeds, queries), or (queries,) for one seed.
    The confidence interval concerns sampled patients conditional on the
    supplied trained models; it does not estimate variability across seeds.
    """
    _validate_ranks((k,))
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1000:
        raise ValueError("repetitions must be an integer of at least 1000")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    reference = np.asarray(reference_ranks)
    candidate = np.asarray(candidate_ranks)
    if reference.ndim == 1:
        reference = reference[None, :]
    if candidate.ndim == 1:
        candidate = candidate[None, :]
    if reference.ndim != 2 or reference.shape != candidate.shape or not reference.size:
        raise ValueError("Rank arrays must have matching non-empty (seeds, queries) shapes")
    if (
        not np.issubdtype(reference.dtype, np.integer)
        or not np.issubdtype(candidate.dtype, np.integer)
        or np.any(reference < 1)
        or np.any(candidate < 1)
    ):
        raise ValueError("Retrieval ranks must be positive integers")
    patient_keys = _identifiers(patient_ids, reference.shape[1], "patient_ids")
    encoded, _ = _encode_identifiers(patient_keys, patient_keys)
    patient_count = int(encoded.max()) + 1
    if patient_count < 2:
        raise ValueError("At least two patients are required for bootstrap")
    counts = np.bincount(encoded, minlength=patient_count)
    differences = (candidate <= k).astype(np.int8) - (reference <= k).astype(np.int8)
    patient_sums = np.zeros((patient_count, reference.shape[0]), dtype=np.int64)
    for seed_index in range(reference.shape[0]):
        np.add.at(patient_sums[:, seed_index], encoded, differences[seed_index])

    generator = np.random.default_rng(seed)
    bootstrapped = np.empty(repetitions, dtype=np.float64)
    batch_size = max(1, min(128, 1_000_000 // patient_count))
    for start in range(0, repetitions, batch_size):
        size = min(batch_size, repetitions - start)
        selected = generator.integers(0, patient_count, size=(size, patient_count))
        numerator = patient_sums[selected].sum(axis=(1, 2))
        denominator = counts[selected].sum(axis=1) * reference.shape[0]
        bootstrapped[start:start + size] = 100.0 * numerator / denominator
    tail = (1.0 - confidence) / 2.0
    return {
        "difference_pp": float(differences.mean() * 100.0),
        "two_sided_lower_pp": float(np.quantile(bootstrapped, tail)),
        "two_sided_upper_pp": float(np.quantile(bootstrapped, 1.0 - tail)),
        "one_sided_lower_pp": float(np.quantile(bootstrapped, 1.0 - confidence)),
    }


def format_retrieval_table(metrics: Dict[str, float]) -> str:
    """Format the available Recall@K values without inventing missing metrics."""
    ranks = sorted(
        int(match.group(1))
        for key in metrics
        for match in [re.fullmatch(r"i2t_recall@(\d+)", key)]
        if match
    )
    required = ["i2t_medr", "t2i_medr"] + [
        f"{prefix}_recall@{k}"
        for k in ranks
        for prefix in ("i2t", "t2i", "mean")
    ]
    if not ranks or any(key not in metrics or not math.isfinite(metrics[key]) for key in required):
        raise ValueError("Retrieval metrics are incomplete or non-finite")
    headers = [f"Recall@{k} (%)" for k in ranks]
    lines = [
        "| Direção | " + " | ".join(headers) + " | Median Rank |",
        "| :--- | " + " | ".join([":---:"] * len(headers)) + " | :---: |",
    ]
    for label, direction in (
        ("Imagem $\\to$ Texto", "i2t"),
        ("Texto $\\to$ Imagem", "t2i"),
    ):
        recalls = " | ".join(f"{metrics[f'{direction}_recall@{k}']:.2f}" for k in ranks)
        lines.append(f"| {label} | {recalls} | {metrics[f'{direction}_medr']:.1f} |")
    means = " | ".join(f"{metrics[f'mean_recall@{k}']:.2f}" for k in ranks)
    lines.append(f"| **Média Bidirecional** | {means} | - |")
    return "\n".join(lines)
