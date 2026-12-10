"""GA constraint evaluator for sequence similarity.

Converts feature-space distances into pymoo-style constraint violation
scores (G[:,k] where G <= 0 means feasible).

Usage
-----
Building the evaluator from config (once, before the GA loop):

    from utr_design.providers import OodEmbeddingProvider, CachedEmbeddingProvider
    from utr_design.constraints import build_similarity_constraint_evaluator

    raw_provider = OodEmbeddingProvider(ood_encoder, l2_normalize=True)
    cached_provider = CachedEmbeddingProvider(raw_provider)
    evaluator = build_similarity_constraint_evaluator(
        cfg=app_config.similarity_constraint,
        ref_seqs=reference_sequences,
        provider=cached_provider,
    )

Each generation:
    violations = evaluator.compute_violations(current_seqs)  # (N,) float32
    # 0.0 = feasible, positive = violation magnitude

Distance → violation:
  max_distance mode (must be close to reference):
      violation = max(0, distance - threshold)
  min_distance mode (must be far from reference):
      violation = max(0, threshold - distance)
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .metrics import (
    identity_distance,
    min_distances_to_set_emb,
    min_distances_to_set_profile,
)

if TYPE_CHECKING:
    from .config import SimilarityConstraintConfig
    from .providers import (
        CachedEmbeddingProvider,
        CachedProfileProvider,
        GAEmbeddingProvider,
        OodEmbeddingProvider,
    )


class SimilarityConstraintEvaluator:
    """Pairwise-distance-based constraint evaluator for GA.

    Supports three feature types: "identity", "embedding", "accessibility".

    For GA efficiency:
      - Candidate features are extracted via an (optionally cached) provider.
      - Reference features are precomputed once at construction time.
      - Violation computation per generation avoids redundant feature
        extraction for already-seen sequences when a CachedProvider is used.

    Parameters
    ----------
    feature_type     : "identity", "embedding", or "accessibility".
    constraint_mode  : "near" – candidate must be within *threshold* of at
                       least one reference (similarity constraint).
                       "far"  – candidate must be at least *threshold* away
                       from all references (dissimilarity constraint).
    threshold        : Distance threshold for feasibility.
    aggregation      : How to reduce the (N, M) distance matrix to (N,).
                       Only "min" (minimum over references) is supported.
    provider         : Feature provider with ``extract_batch(seqs)`` method.
                       Required for "embedding" and "accessibility".
                       None for "identity" (sequences are used directly).
    ref_features     : Precomputed reference features:
                         - embedding     : np.ndarray (M, D)
                         - accessibility : list[np.ndarray]
                         - identity      : list[str]
    distance_metric  : "cosine" or "euclidean" (embedding only).
    profile_mode     : "mae" or "mse" (accessibility only).
    """

    def __init__(
        self,
        *,
        feature_type: str,
        constraint_mode: str,
        threshold: float,
        aggregation: str = "min",
        provider=None,
        ref_features,
        distance_metric: str = "cosine",
        profile_mode: str = "mae",
    ) -> None:
        if feature_type not in ("identity", "embedding", "accessibility"):
            raise ValueError(
                "feature_type must be 'identity', 'embedding', or "
                f"'accessibility', got '{feature_type}'"
            )
        if constraint_mode not in ("near", "far"):
            raise ValueError(
                f"constraint_mode must be 'near' or 'far', got '{constraint_mode}'"
            )
        if aggregation != "min":
            raise ValueError(
                f"Only aggregation='min' is supported, got '{aggregation}'"
            )

        self.feature_type = feature_type
        self.constraint_mode = constraint_mode
        self.threshold = threshold
        self.aggregation = aggregation
        self.provider = provider
        self.ref_features = ref_features
        self.distance_metric = distance_metric
        self.profile_mode = profile_mode

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _min_distances(self, seqs: list[str]) -> np.ndarray:
        """Compute minimum distance from each candidate to the reference set.

        Returns
        -------
        np.ndarray of shape (N,), float32.
        """
        if self.feature_type == "identity":
            refs: list[str] = self.ref_features  # type: ignore[assignment]
            result = np.empty(len(seqs), dtype=np.float32)
            for i, seq in enumerate(seqs):
                dists = [identity_distance(seq, r) for r in refs]
                result[i] = float(min(dists))
            return result

        if self.feature_type == "embedding":
            cand_embs: np.ndarray = self.provider.extract_batch(seqs)  # (N, D)
            refs_embs: np.ndarray = self.ref_features                   # (M, D)
            return min_distances_to_set_emb(
                cand_embs, refs_embs, metric=self.distance_metric
            )

        # "accessibility"
        cand_profiles: list[np.ndarray] = self.provider.extract_batch(seqs)
        ref_profiles: list[np.ndarray] = self.ref_features
        return min_distances_to_set_profile(
            cand_profiles, ref_profiles, mode=self.profile_mode
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_violations(self, seqs: list[str]) -> np.ndarray:
        """Compute constraint violations for a batch of sequences.

        Follows the pymoo convention: G <= 0 is feasible.

        Returns
        -------
        np.ndarray of shape (N,), float32.
        0.0 = feasible, positive = violation magnitude.
        """
        dists = self._min_distances(seqs)
        if self.constraint_mode == "near":
            # Must be within threshold of at least one reference
            return np.maximum(0.0, dists - self.threshold).astype(np.float32)
        else:  # "far"
            # Must be at least threshold away from all references
            return np.maximum(0.0, self.threshold - dists).astype(np.float32)


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def build_similarity_constraint_evaluator(
    cfg: "SimilarityConstraintConfig",
    ref_seqs: list[str],
    provider=None,
) -> SimilarityConstraintEvaluator:
    """Build a SimilarityConstraintEvaluator from config and provider.

    Reference features are precomputed once here using *provider*, so
    the returned evaluator can call compute_violations() per generation
    without repeating reference-side extraction.

    Parameters
    ----------
    cfg      : SimilarityConstraintConfig parsed from TOML.
    ref_seqs : Reference sequences.  Used to precompute reference features.
    provider : Feature provider for embeddings or accessibility.
               - Required when cfg.feature_type != "identity".
               - Wrap in CachedEmbeddingProvider / CachedProfileProvider for
                 GA use to avoid re-computing candidate features between gens.

    Returns
    -------
    SimilarityConstraintEvaluator ready for ``compute_violations()``.
    """
    ft = cfg.feature_type

    if ft == "identity":
        ref_features: object = ref_seqs  # strings passed directly

    elif ft == "embedding":
        if provider is None:
            raise ValueError(
                "provider is required when feature_type='embedding'"
            )
        ref_features = provider.extract_batch(ref_seqs)  # (M, D)

    elif ft == "accessibility":
        if provider is None:
            raise ValueError(
                "provider is required when feature_type='accessibility'"
            )
        ref_features = provider.extract_batch(ref_seqs)  # list[np.ndarray]

    else:
        raise ValueError(f"Unknown feature_type: '{ft}'")

    profile_mode = (
        cfg.accessibility.profile_mode
        if cfg.accessibility is not None
        else "mae"
    )

    return SimilarityConstraintEvaluator(
        feature_type=ft,
        constraint_mode=cfg.constraint_mode,
        threshold=cfg.threshold,
        aggregation=cfg.aggregation,
        provider=provider,
        ref_features=ref_features,
        distance_metric=cfg.distance_metric,
        profile_mode=profile_mode,
    )
