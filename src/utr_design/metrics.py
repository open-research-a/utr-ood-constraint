"""Pure distance functions for UTR sequence similarity metrics.

All distances use "smaller = more similar" convention.
These functions are stateless and have no side effects.

Three feature types are supported:
  - identity     : position-aligned character matching
  - embedding    : encoder hidden-state vectors (1-D float arrays)
  - accessibility: per-position unpaired probability profiles (1-D float arrays)
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Scalar distances (single pair)
# ---------------------------------------------------------------------------

def identity_distance(seq1: str, seq2: str) -> float:
    """1 - position-aligned identity.  Range [0, 1], 0 = identical.

    Aligns from 5' end; comparison length = min(len(seq1), len(seq2)).
    Consistent with SimilarityAdapter._compute_identity().
    """
    min_len = min(len(seq1), len(seq2))
    if min_len == 0:
        return 1.0
    matches = sum(a == b for a, b in zip(seq1, seq2))
    return 1.0 - matches / min_len


def cosine_distance(x: np.ndarray, y: np.ndarray) -> float:
    """1 - cosine_similarity.  Range [0, 2], 0 = identical direction."""
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    if nx < 1e-12 or ny < 1e-12:
        return 1.0
    return float(1.0 - np.dot(x, y) / (nx * ny))


def euclidean_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Euclidean (L2) distance between two vectors."""
    return float(np.linalg.norm(x - y))


def embedding_distance(
    x: np.ndarray, y: np.ndarray, metric: str = "cosine"
) -> float:
    """Distance between two embedding vectors.

    Args:
        x, y   : 1-D float arrays of equal length.
        metric : "cosine" (default) or "euclidean".
    """
    if metric == "cosine":
        return cosine_distance(x, y)
    if metric == "euclidean":
        return euclidean_distance(x, y)
    raise ValueError(f"Unknown metric '{metric}'. Use 'cosine' or 'euclidean'.")


def profile_distance(
    prof1: np.ndarray, prof2: np.ndarray, mode: str = "mae"
) -> float:
    """Distance between two accessibility profiles.

    Variable-length profiles are compared over their overlapping prefix
    (min of the two lengths).

    Args:
        prof1, prof2 : 1-D float arrays (may differ in length).
        mode         : "mae" (mean absolute error, default) or
                       "mse" (mean squared error).
    """
    n = min(len(prof1), len(prof2))
    if n == 0:
        return 0.0
    diff = prof1[:n].astype(np.float64) - prof2[:n].astype(np.float64)
    if mode == "mae":
        return float(np.mean(np.abs(diff)))
    if mode == "mse":
        return float(np.mean(diff ** 2))
    raise ValueError(f"Unknown mode '{mode}'. Use 'mae' or 'mse'.")


# ---------------------------------------------------------------------------
# Batch distances: (N, D) candidates vs (D,) single reference → (N,) result
# ---------------------------------------------------------------------------

def batch_cosine_distances(
    embeddings: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Cosine distances from each row of *embeddings* to *reference*.

    Args:
        embeddings : (N, D) float array.
        reference  : (D,) float array.
    Returns:
        (N,) float32 array.
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_norm = embeddings / np.maximum(norms, 1e-12)
    ref_norm = reference / max(float(np.linalg.norm(reference)), 1e-12)
    return (1.0 - emb_norm @ ref_norm).astype(np.float32)


def batch_euclidean_distances(
    embeddings: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Euclidean distances from each row of *embeddings* to *reference*.

    Args:
        embeddings : (N, D) float array.
        reference  : (D,) float array.
    Returns:
        (N,) float32 array.
    """
    diff = embeddings - reference[np.newaxis, :]
    return np.linalg.norm(diff, axis=1).astype(np.float32)


def batch_embedding_distances(
    embeddings: np.ndarray, reference: np.ndarray, metric: str = "cosine"
) -> np.ndarray:
    """Batch embedding distances: (N, D) vs (D,) → (N,) float32."""
    if metric == "cosine":
        return batch_cosine_distances(embeddings, reference)
    if metric == "euclidean":
        return batch_euclidean_distances(embeddings, reference)
    raise ValueError(f"Unknown metric '{metric}'.")


# ---------------------------------------------------------------------------
# Pairwise distances: (N, D) × (M, D) → (N, M)
# ---------------------------------------------------------------------------

def pairwise_cosine_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine distances between all pairs: (N, D) × (M, D) → (N, M) float32."""
    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return (1.0 - a_norm @ b_norm.T).astype(np.float32)


def pairwise_euclidean_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distances: (N, D) × (M, D) → (N, M) float32."""
    a2 = (a ** 2).sum(axis=1, keepdims=True)        # (N, 1)
    b2 = (b ** 2).sum(axis=1, keepdims=True).T      # (1, M)
    return np.sqrt(np.maximum(a2 + b2 - 2.0 * (a @ b.T), 0.0)).astype(np.float32)


def pairwise_embedding_distances(
    a: np.ndarray, b: np.ndarray, metric: str = "cosine"
) -> np.ndarray:
    """Pairwise embedding distances: (N, D) × (M, D) → (N, M) float32."""
    if metric == "cosine":
        return pairwise_cosine_distances(a, b)
    if metric == "euclidean":
        return pairwise_euclidean_distances(a, b)
    raise ValueError(f"Unknown metric '{metric}'.")


def pairwise_profile_distances(
    profiles_a: list[np.ndarray],
    profiles_b: list[np.ndarray],
    mode: str = "mae",
) -> np.ndarray:
    """Pairwise accessibility profile distances: list[N] × list[M] → (N, M) float32."""
    n, m = len(profiles_a), len(profiles_b)
    result = np.empty((n, m), dtype=np.float32)
    for i, pa in enumerate(profiles_a):
        for j, pb in enumerate(profiles_b):
            result[i, j] = profile_distance(pa, pb, mode=mode)
    return result


# ---------------------------------------------------------------------------
# Min-distance-to-set aggregation
# ---------------------------------------------------------------------------

def min_distances_to_set_emb(
    candidates: np.ndarray,
    references: np.ndarray,
    metric: str = "cosine",
) -> np.ndarray:
    """Minimum embedding distance from each candidate to any reference.

    Args:
        candidates : (N, D) float array.
        references : (M, D) float array.
        metric     : "cosine" or "euclidean".
    Returns:
        (N,) float32 minimum distances.
    """
    dist_matrix = pairwise_embedding_distances(candidates, references, metric)
    return dist_matrix.min(axis=1)


def min_distances_to_set_profile(
    candidates: list[np.ndarray],
    references: list[np.ndarray],
    mode: str = "mae",
) -> np.ndarray:
    """Minimum profile distance from each candidate to any reference.

    Returns:
        (N,) float32 minimum distances.
    """
    dist_matrix = pairwise_profile_distances(candidates, references, mode)
    return dist_matrix.min(axis=1)
