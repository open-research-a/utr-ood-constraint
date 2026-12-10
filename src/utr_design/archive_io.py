"""Loaders for an optimisation archive directory.

Extracted verbatim from ``utr_design.commands.select`` in the research
repository.  The publication package does not ship the candidate-selection
command, because no figure or reported number in the manuscript depends on it,
but the OOD scoring and the UMAP projection both read archives through these
two functions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_archive(
    archive_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Load archive data from directory.

    Returns:
        (archive_X, archive_F, archive_gen, archive_F_full, archive_G)
        archive_F_full is None if archive_F_full.npy does not exist (older runs).
        archive_G is None if archive_G.npy does not exist (runs without constraints or older runs).
    """
    archive_X = np.load(archive_dir / "archive_X.npy")
    archive_F = np.load(archive_dir / "archive_F.npy")
    archive_gen = np.load(archive_dir / "archive_gen.npy")
    full_path = archive_dir / "archive_F_full.npy"
    archive_F_full = np.load(full_path) if full_path.exists() else None
    g_path = archive_dir / "archive_G.npy"
    archive_G = np.load(g_path) if g_path.exists() else None
    return archive_X, archive_F, archive_gen, archive_F_full, archive_G


def load_config_from_archive(archive_dir: Path) -> dict:
    """Load original optimization config from archive directory."""
    import sys

    if sys.version_info >= (3, 11):
        import tomllib
    else:
        try:
            import tomli as tomllib
        except ImportError:
            # Fallback: return empty dict if TOML not available
            return {}

    config_path = archive_dir / "config.toml"
    if not config_path.exists():
        return {}

    with open(config_path, "rb") as f:
        return tomllib.load(f)
