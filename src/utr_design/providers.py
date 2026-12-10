"""Feature extraction providers for sequence similarity metrics.

Providers wrap existing feature computation infrastructure without
re-implementing the underlying logic:
  - OodEncoder          → mean-pooled ESM2 embeddings (OOD pipeline)
  - UTRInsightAdapter   → same embeddings via predict_with_embeddings()
  - ViennaRNAPythonAdapter → per-position accessibility profiles

Two usage patterns:
  1. On-demand (selection / clustering):
       provider = OodEmbeddingProvider(encoder)
       embs = provider.extract_batch(seqs)      # (N, embed_dim)

  2. GA constraint (with caching):
       cached = CachedEmbeddingProvider(provider)
       embs = cached.extract_batch(seqs)         # same API, caches by seq string

Provider return types:
  - Embedding providers : np.ndarray  (N, embed_dim), float32
  - Accessibility provider: list[np.ndarray]  N arrays of per-position probabilities

Convenience functions (on-demand, no caching):
  extract_embeddings()             → wrapper around OodEmbeddingProvider
  extract_accessibility_profiles() → wrapper around AccessibilityProfileProvider
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .encoders import OodEncoder
    from .adapters import UTRInsightAdapter

if TYPE_CHECKING:
    from .encoders import OodEncoderLike
    from .vienna_python_adapter import ViennaRNAPythonAdapter
    from .config import ObjectiveConfig


# ---------------------------------------------------------------------------
# Embedding providers
# ---------------------------------------------------------------------------

class OodEmbeddingProvider:
    """Extract mean-pooled ESM2 embeddings via OodEncoder.

    Reuses OodEncoder.extract_embeddings() without duplication.
    Optionally L2-normalises the output (consistent with the OOD pipeline
    default where embedding_l2_normalize = True).

    Args:
        encoder      : An already-loaded OodEncoder instance.
        l2_normalize : L2-normalize output embeddings.  Default True.
        batch_size   : Sequences per GPU forward pass.  Default 256.
    """

    def __init__(
        self,
        encoder: "OodEncoder",
        l2_normalize: bool = True,
        batch_size: int = 256,
    ) -> None:
        self._encoder = encoder
        self.l2_normalize = l2_normalize
        self.batch_size = batch_size

    def extract_batch(self, seqs: list[str]) -> np.ndarray:
        """Extract embeddings for a list of sequences.

        Returns:
            np.ndarray of shape (N, embed_dim), float32.
        """
        embs = self._encoder.extract_embeddings(seqs, batch_size=self.batch_size)
        if self.l2_normalize:
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            embs = embs / np.maximum(norms, 1e-12)
        return embs.astype(np.float32)


class GAEmbeddingProvider:
    """Extract embeddings via UTRInsightAdapter.predict_with_embeddings().

    Shares the same forward pass that computes translation scores, so
    embeddings are obtained at no extra model cost when predictions are
    needed alongside.  Use this when the UTRInsightAdapter is already
    loaded for GA objectives.

    Args:
        utr_adapter  : A loaded UTRInsightAdapter.
        l2_normalize : L2-normalize output embeddings.  Default False
                       (UTR-Insight representations are not normalised by
                       default in the GA pipeline).
        batch_size   : Sequences per forward pass.  Default 32.
    """

    def __init__(
        self,
        utr_adapter: "UTRInsightAdapter",
        l2_normalize: bool = False,
        batch_size: int = 32,
    ) -> None:
        self._adapter = utr_adapter
        self.l2_normalize = l2_normalize
        self.batch_size = batch_size

    def extract_batch(self, seqs: list[str]) -> np.ndarray:
        """Extract embeddings (translation scores are discarded).

        Returns:
            np.ndarray of shape (N, embed_dim), float32.
        """
        _, embs = self._adapter.predict_with_embeddings(
            seqs, batch_size=self.batch_size
        )
        if self.l2_normalize:
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            embs = embs / np.maximum(norms, 1e-12)
        return embs.astype(np.float32)


# ---------------------------------------------------------------------------
# Accessibility profile provider
# ---------------------------------------------------------------------------

class AccessibilityProfileProvider:
    """Extract per-position unpaired probability profiles via ViennaRNAPythonAdapter.

    Reuses calc_accessibility() which is already LRU-cached inside the adapter,
    so repeated calls for the same sequence incur no re-computation.

    Returns raw per-position profiles (not aggregated scalars) so that callers
    can choose their own distance function (e.g., MAE, MSE, cosine).

    Args:
        vienna  : An already-created ViennaRNAPythonAdapter instance.
        obj_cfg : ObjectiveConfig with RNAplfold params and CDS/window settings.
        region  : "aug_window" (default) – around the AUG start site, or
                  "full" – entire UTR sequence.
    """

    def __init__(
        self,
        vienna: "ViennaRNAPythonAdapter",
        obj_cfg: "ObjectiveConfig",
        region: str = "aug_window",
    ) -> None:
        if region not in ("aug_window", "full"):
            raise ValueError(
                f"region must be 'aug_window' or 'full', got '{region}'"
            )
        self._vienna = vienna
        self._cfg = obj_cfg
        self.region = region

    def _region_for_seq(self, seq: str) -> tuple[str, int, int]:
        """Return (target_seq, region_start, region_end) for one UTR sequence.

        region_start and region_end are 1-based, inclusive.
        """
        cfg = self._cfg
        cds_seq: str = getattr(cfg, "cds_seq", "")

        if self.region == "aug_window":
            full_seq = seq + cds_seq if cds_seq else seq
            window_up: int = getattr(cfg, "accessibility_window_up", 15)
            window_down: int = getattr(cfg, "accessibility_window_down", 15)
            eval_start = max(1, len(seq) - window_up + 1)
            eval_end = min(len(full_seq), len(seq) + window_down)
            return full_seq, eval_start, eval_end

        # "full": evaluate entire UTR
        return seq, 1, len(seq)

    def extract_batch(self, seqs: list[str]) -> list[np.ndarray]:
        """Extract accessibility profiles for a list of sequences.

        Returns:
            List of N np.ndarray, each containing per-position unpaired
            probabilities for the configured region.

            For "aug_window": each array has length ≈ window_up + window_down
            (constant when UTR length >= window_up).

            For "full": each array has length len(seq) (varies per sequence
            but is constant within a single GA run because utr_length is fixed).
        """
        cfg = self._cfg
        W: int = getattr(cfg, "rnaplfold_window", 120)
        L: int = getattr(cfg, "rnaplfold_max_span", 120)
        u: int = getattr(cfg, "rnaplfold_max_unpaired", 30)

        profiles: list[np.ndarray] = []
        for seq in seqs:
            target_seq, eval_start, eval_end = self._region_for_seq(seq)
            result = self._vienna.calc_accessibility(
                seq=target_seq,
                region_start=eval_start,
                region_end=eval_end,
                window_size=W,
                max_bp_span=L,
                ulength=u,
            )
            raw = result.per_position_unpaired
            if raw is not None:
                profiles.append(np.array(raw, dtype=np.float32))
            else:
                # calc_accessibility fallback returns a default list, but guard anyway
                profiles.append(
                    np.full(eval_end - eval_start + 1, 0.5, dtype=np.float32)
                )
        return profiles


# ---------------------------------------------------------------------------
# Caching wrappers (for GA use — avoid re-computing seen sequences)
# ---------------------------------------------------------------------------

class CachedEmbeddingProvider:
    """Embedding provider with sequence-keyed in-memory cache.

    Wraps OodEmbeddingProvider or GAEmbeddingProvider and avoids
    re-computing embeddings for sequences already seen in prior generations.

    Args:
        inner : Any object with ``extract_batch(seqs) -> np.ndarray``.
    """

    def __init__(
        self, inner: "OodEmbeddingProvider | GAEmbeddingProvider"
    ) -> None:
        self._inner = inner
        self._cache: dict[str, np.ndarray] = {}

    def extract_batch(self, seqs: list[str]) -> np.ndarray:
        """Return embeddings, running the model only for uncached sequences."""
        uncached = [s for s in seqs if s not in self._cache]
        if uncached:
            embs = self._inner.extract_batch(uncached)
            for seq, emb in zip(uncached, embs):
                self._cache[seq] = emb
        return np.stack([self._cache[s] for s in seqs])

    def clear(self) -> None:
        """Discard all cached embeddings."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Number of sequences currently cached."""
        return len(self._cache)


class CachedProfileProvider:
    """Accessibility profile provider with sequence-keyed in-memory cache.

    Wraps AccessibilityProfileProvider.  ViennaRNAPythonAdapter already has
    an internal LRU cache keyed on (seq, params), so this layer primarily
    avoids the repeated Python-level dispatch cost inside extract_batch().

    Args:
        inner : AccessibilityProfileProvider instance.
    """

    def __init__(self, inner: AccessibilityProfileProvider) -> None:
        self._inner = inner
        self._cache: dict[str, np.ndarray] = {}

    def extract_batch(self, seqs: list[str]) -> list[np.ndarray]:
        """Return profiles, computing only for uncached sequences."""
        uncached = [s for s in seqs if s not in self._cache]
        if uncached:
            profiles = self._inner.extract_batch(uncached)
            for seq, prof in zip(uncached, profiles):
                self._cache[seq] = prof
        return [self._cache[s] for s in seqs]

    def clear(self) -> None:
        """Discard all cached profiles."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Number of sequences currently cached."""
        return len(self._cache)


# ---------------------------------------------------------------------------
# On-demand convenience functions (no caching; for selection / clustering)
# ---------------------------------------------------------------------------

def extract_embeddings(
    seqs: list[str],
    encoder: "OodEncoder",
    l2_normalize: bool = True,
    batch_size: int = 256,
) -> np.ndarray:
    """Extract mean-pooled ESM2 embeddings using OodEncoder.

    Args:
        seqs         : List of RNA sequences.
        encoder      : A loaded OodEncoder instance.
        l2_normalize : L2-normalize output.  Default True.
        batch_size   : Sequences per forward pass.

    Returns:
        np.ndarray of shape (N, embed_dim), float32.
    """
    return OodEmbeddingProvider(
        encoder, l2_normalize=l2_normalize, batch_size=batch_size
    ).extract_batch(seqs)


def extract_accessibility_profiles(
    seqs: list[str],
    vienna: "ViennaRNAPythonAdapter",
    obj_cfg: "ObjectiveConfig",
    region: str = "aug_window",
) -> list[np.ndarray]:
    """Extract per-position accessibility profiles using ViennaRNAPythonAdapter.

    Args:
        seqs    : List of UTR RNA sequences.
        vienna  : ViennaRNAPythonAdapter instance.
        obj_cfg : ObjectiveConfig with RNAplfold parameters.
        region  : "aug_window" (default) or "full".

    Returns:
        List of N per-position unpaired-probability arrays.
    """
    return AccessibilityProfileProvider(
        vienna, obj_cfg, region=region
    ).extract_batch(seqs)
