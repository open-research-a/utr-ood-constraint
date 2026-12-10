"""Encoder backend selection for OOD scoring and embedding visualisation.

``clean`` -- the clean-room reimplementation in :mod:`utrinsight_clean` -- is
the only backend.  It produces the body-only mean of the final encoder hidden
states.

A second backend, ``legacy-utr-insight``, reaches a vendored fork of the
original authors' code.  That fork is not redistributable (the upstream
repository states no licence), so the backend is absent here and selecting it
raises.

Callers should go through :func:`build_ood_encoder` rather than instantiating a
backend directly, so that the backend, precision and pooling recorded in an
embedding cache always match what actually ran.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .config import OodModelConfig


class OodEncoderLike(Protocol):
    """The part of the encoder API that OOD scoring and UMAP actually use."""

    device: object

    def extract_embeddings(
        self, seqs: list[str], batch_size: int = ..., use_autocast: bool = ...
    ) -> np.ndarray: ...


def build_ood_encoder(model_cfg: "OodModelConfig") -> OodEncoderLike:
    """Instantiate the encoder backend named by the config."""
    backend = model_cfg.backend

    if backend == "clean":
        from .ood_encoder_clean import CleanOodEncoder

        return CleanOodEncoder(
            model_path=model_cfg.model_path,
            device=model_cfg.device,
            precision=model_cfg.precision,
            pooling=model_cfg.pooling,
        )

    if backend == "legacy-utr-insight":
        raise ValueError(
            "the 'legacy-utr-insight' backend is not part of the publication "
            "package: it reaches a vendored fork of the original authors' code, "
            "which states no licence and cannot be redistributed. Use "
            "backend = \"clean\"."
        )

    raise ValueError(f"Unknown encoder backend: {backend!r}")


def checkpoint_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """Content hash of a checkpoint, for embedding-cache identity."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def encoder_identity(model_cfg: "OodModelConfig") -> dict[str, str]:
    """Keys that must match between an embedding cache and the current run.

    A mismatch means the cached vectors and the freshly computed ones live in
    different spaces, which would silently corrupt kNN distances and UMAP
    coordinates -- hence these are compared as errors, not warnings.
    """
    return {
        "encoder_backend": model_cfg.backend,
        "precision": model_cfg.precision,
        "pooling": model_cfg.pooling,
        "checkpoint_sha256": checkpoint_sha256(model_cfg.model_path),
    }
