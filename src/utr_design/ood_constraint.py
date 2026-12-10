"""
OOD-based constraint evaluator for NSGA-II optimization.

Uses pre-computed reference embeddings (kNN cache) to flag sequences
that are out-of-distribution as infeasible constraints during GA search.
The cache must be built ahead of time via the ``ood`` subcommand.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .config import OodAppConfig, OodConstraintConfig, load_ood_config
from .encoders import build_ood_encoder, encoder_identity


class OodConstraintEvaluator:
    """
    Evaluates kNN-distance OOD violation for sequences during optimization.

    Loaded once at optimization startup; ``compute_violations()`` is called
    every generation with the current population batch.

    Violation value: ``max(0, knn_dist - threshold)``
    - 0.0 = in-distribution (feasible contribution)
    - positive = OOD (infeasible; added to pymoo G[:,1])
    """

    def __init__(
        self,
        ood_constraint_cfg: OodConstraintConfig,
        ood_app_cfg: OodAppConfig,
    ) -> None:
        # Locate the reference dataset by label
        matching = [
            ds for ds in ood_app_cfg.reference_datasets
            if ds.label == ood_constraint_cfg.reference_dataset_label
        ]
        if not matching:
            available = [ds.label for ds in ood_app_cfg.reference_datasets]
            raise ValueError(
                f"reference_dataset_label '{ood_constraint_cfg.reference_dataset_label}' "
                f"not found in ood_config. Available: {available}"
            )
        ref_cfg = matching[0]

        # Lazy import to avoid circular dependency (commands.ood -> commands.__init__ -> optimize -> ood_constraint)
        from .commands.ood import _cache_exists, _load_reference_cache, l2_normalize

        if ref_cfg.cache_dir is None:
            raise RuntimeError(
                f"Reference dataset '{ref_cfg.label}' has no cache_dir configured. "
                "Add cache_dir to the [[reference_datasets]] entry in your ood config."
            )

        if not _cache_exists(ref_cfg.cache_dir):
            raise RuntimeError(
                f"OOD cache not found at: {ref_cfg.cache_dir}\n"
                "Build the cache first with:\n"
                "  PYTHONPATH=src python -m utr_design.cli ood "
                "--archive-dir <archive> --config configs/ood.toml"
            )

        # Cache identity: a mismatch here would mean the reference vectors and the
        # per-generation query vectors come from different encoders, so the hard
        # constraint would be meaningless.  _load_reference_cache raises on mismatch.
        current_meta = {
            "source_path": str(ref_cfg.path),
            "model_path": str(ood_app_cfg.model.model_path),
            "l2_normalized": ood_app_cfg.knn.embedding_l2_normalize,
            "knn_k": ood_app_cfg.knn.k,
            "knn_metric": ood_app_cfg.knn.embedding_knn_metric,
            **encoder_identity(ood_app_cfg.model),
        }

        print(f"  Loading OOD reference cache: {ref_cfg.cache_dir}")
        ref_embeddings, knn_thresholds = _load_reference_cache(
            ref_cfg.cache_dir, current_meta
        )
        print(f"    Reference embeddings : {ref_embeddings.shape}")
        print(f"    kNN thresholds       : {knn_thresholds}")

        # Retrieve threshold for the selected percentile
        percentile_key = ood_constraint_cfg.threshold_percentile
        self.threshold: float = knn_thresholds[percentile_key]
        print(f"    Using threshold ({percentile_key}): {self.threshold:.6f}")

        # Encoder for query embeddings (GPU if available)
        self.encoder = build_ood_encoder(ood_app_cfg.model)
        self.do_normalize: bool = ood_app_cfg.knn.embedding_l2_normalize

        # Fit kNN once on reference embeddings (already L2-normalized in cache)
        k = ood_app_cfg.knn.k
        metric = ood_app_cfg.knn.embedding_knn_metric
        self.nbrs = NearestNeighbors(n_neighbors=k, metric=metric, n_jobs=1)
        self.nbrs.fit(ref_embeddings)
        print(f"    kNN fitted (k={k}, metric={metric})")

    def compute_violations(self, seqs: list[str]) -> np.ndarray:
        """
        Compute OOD violation scores for a batch of sequences.

        Returns:
            Array of shape (N,) with values >= 0.
            0.0 means in-distribution (feasible); positive means OOD.
        """
        from .commands.ood import l2_normalize
        embeddings = self.encoder.extract_embeddings(seqs)
        if self.do_normalize:
            embeddings = l2_normalize(embeddings)
        distances, _ = self.nbrs.kneighbors(embeddings)
        knn_dists = distances.mean(axis=1)  # mean over k neighbors
        return np.maximum(0.0, knn_dists - self.threshold)


def build_ood_constraint_evaluator(cfg: OodConstraintConfig) -> OodConstraintEvaluator:
    """
    Build an OodConstraintEvaluator from an OodConstraintConfig.

    Loads the OOD app config from ``cfg.ood_config_path`` (ood.toml format)
    and constructs the evaluator.
    """
    ood_app_cfg = load_ood_config(cfg.ood_config_path)
    return OodConstraintEvaluator(cfg, ood_app_cfg)
