"""
OOD (Out-of-Distribution) evaluation command.

Scores GA/NSGA-II archive sequences against reference datasets
using kNN distance in the UTR-Insight encoder's embedding space.

Pseudo-perplexity is not computed here (it was never wired as a GA constraint);
see ood_encoder_clean.PPPL_RETIRED_MESSAGE and scripts/pppl/.

Usage:
    python -m utr_design.cli ood \\
        --archive-dir runs/my_opt_run \\
        --config configs/ood.toml

Output: TSV in <archive_dir>/ood/ (or --output-dir) with per-sequence scores.
"""
from __future__ import annotations

import atexit
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from ..config import OodAppConfig, ReferenceDatasetConfig
from ..encoders import build_ood_encoder, encoder_identity
from ..run_env import save_run_env
from ..pymoo_operators import int_array_to_seq
from ..archive_io import load_archive, load_config_from_archive


# ---------------------------------------------------------------------------
# Archive loading
# ---------------------------------------------------------------------------

def load_archive_sequences(
    archive_dir: Path,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """
    Load archive and decode integer arrays to RNA sequences.

    Reads the fixed_suffix from the archived optimization config if present.

    Args:
        archive_dir: Directory containing archive_X.npy, archive_F.npy, archive_gen.npy

    Returns:
        (sequences, archive_F, archive_gen)
    """
    archive_X, archive_F, archive_gen, _archive_F_full, _archive_G = load_archive(archive_dir)

    orig_config = load_config_from_archive(archive_dir)
    fixed_suffix = orig_config.get("constraints", {}).get("fixed_suffix", "")

    seqs = [int_array_to_seq(x, fixed_suffix=fixed_suffix) for x in archive_X]
    return seqs, archive_F, archive_gen


# ---------------------------------------------------------------------------
# Reference dataset loading
# ---------------------------------------------------------------------------

def _load_fasta(path: Path) -> list[str]:
    seqs: list[str] = []
    current: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current).upper().replace("T", "U"))
                    current = []
            else:
                current.append(line)
    if current:
        seqs.append("".join(current).upper().replace("T", "U"))
    return seqs


def _load_plain_text(path: Path) -> list[str]:
    seqs = []
    with open(path) as f:
        for line in f:
            seq = line.strip()
            if seq:
                seqs.append(seq.upper().replace("T", "U"))
    return seqs


def _load_csv(path: Path, sequence_column: str) -> list[str]:
    sep = "\t" if path.suffix in (".tsv", ".tab") else ","
    df = pd.read_csv(path, sep=sep)
    if sequence_column not in df.columns:
        # Try common alternatives
        candidates = [c for c in df.columns if "seq" in c.lower() or "utr" in c.lower()]
        if candidates:
            sequence_column = candidates[0]
        else:
            raise ValueError(
                f"Column '{sequence_column}' not found in {path}. "
                f"Available columns: {list(df.columns)}"
            )
    return [s.upper().replace("T", "U") for s in df[sequence_column].dropna()]


def load_reference_sequences(ds_config: ReferenceDatasetConfig) -> list[str]:
    """
    Load sequences from a reference dataset file.

    Supports: FASTA (.fa/.fasta), CSV/TSV (.csv/.tsv/.tab/.txt with columns),
    and plain text (one sequence per line).

    Args:
        ds_config: ReferenceDatasetConfig with path and optional sequence_column

    Returns:
        List of RNA sequences (AGCU alphabet, uppercase)
    """
    path = ds_config.path
    suffix = path.suffix.lower()

    if suffix in (".fa", ".fasta"):
        seqs = _load_fasta(path)
    elif suffix in (".csv", ".tsv", ".tab"):
        seqs = _load_csv(path, ds_config.sequence_column)
    elif suffix == ".txt":
        # Try CSV first (with tab separator); fall back to plain text
        try:
            seqs = _load_csv(path, ds_config.sequence_column)
            if not seqs:
                raise ValueError("Empty CSV result")
        except Exception:
            seqs = _load_plain_text(path)
    else:
        seqs = _load_plain_text(path)

    return seqs


# ---------------------------------------------------------------------------
# Embedding normalization
# ---------------------------------------------------------------------------

def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    """
    L2-normalize each row of an embedding matrix.

    With normalized vectors, cosine distance = 1 - dot(u, v), which is
    equivalent to (Euclidean distance)**2 / 2. Using metric="cosine" after
    normalization makes the intent explicit and is consistent with deep kNN
    OOD literature for Transformer-based representations.

    Args:
        embeddings: (N, D) float array

    Returns:
        Row-wise L2-normalized array of the same shape
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
    return embeddings / norms


# ---------------------------------------------------------------------------
# kNN index
# ---------------------------------------------------------------------------

def fit_reference_index(
    embeddings: np.ndarray,
    k: int,
    metric: str = "cosine",
) -> NearestNeighbors:
    """
    Fit a sklearn NearestNeighbors index on reference embeddings.

    Args:
        embeddings: (N_ref, embed_dim) float array (pre-normalized if applicable)
        k: number of neighbors
        metric: distance metric — "cosine" or "euclidean"

    Returns:
        Fitted NearestNeighbors index
    """
    nn = NearestNeighbors(n_neighbors=min(k, len(embeddings)), metric=metric, algorithm="auto")
    nn.fit(embeddings)
    return nn


def compute_knn_distance(
    query_embeddings: np.ndarray,
    index: NearestNeighbors,
    k: int,
) -> np.ndarray:
    """
    Compute mean kNN distance from query to reference index.

    Args:
        query_embeddings: (N_query, embed_dim) (pre-normalized if applicable)
        index: Fitted NearestNeighbors
        k: number of neighbors

    Returns:
        Array of shape (N_query,) with mean distance to k nearest neighbors
    """
    k_actual = min(k, index.n_samples_fit_)
    distances, _ = index.kneighbors(query_embeddings, n_neighbors=k_actual)
    return distances.mean(axis=1)


# ---------------------------------------------------------------------------
# Reference distribution thresholds (leave-one-out)
# ---------------------------------------------------------------------------

def compute_reference_thresholds(scores: np.ndarray) -> dict[str, float]:
    """
    Compute reference distribution percentiles for a score array.

    Uses all-vs-all kNN on the reference set itself.
    Returns p90, p95, p99 as thresholds.

    Args:
        scores: 1-D array of reference self-scores

    Returns:
        Dict with keys 'p90', 'p95', 'p99'
    """
    valid = scores[np.isfinite(scores)]
    if len(valid) == 0:
        return {"p90": float("nan"), "p95": float("nan"), "p99": float("nan")}
    return {
        "p90": float(np.percentile(valid, 90)),
        "p95": float(np.percentile(valid, 95)),
        "p99": float(np.percentile(valid, 99)),
    }


def _reference_knn_self_scores(
    ref_embeddings: np.ndarray,
    k: int,
    metric: str = "cosine",
) -> np.ndarray:
    """
    Compute leave-one-out kNN self-distances for reference embeddings.

    Uses k+1 neighbors and drops the nearest (self), so each point's
    distance is the mean of its k nearest *other* reference points.
    """
    k1 = min(k + 1, len(ref_embeddings))
    nn = NearestNeighbors(n_neighbors=k1, metric=metric, algorithm="auto")
    nn.fit(ref_embeddings)
    distances, _ = nn.kneighbors(ref_embeddings, n_neighbors=k1)
    # Drop column 0 (self = distance 0), keep k columns
    return distances[:, 1:].mean(axis=1)


# ---------------------------------------------------------------------------
# OOD plots
# ---------------------------------------------------------------------------

def _save_ood_plots(
    df: pd.DataFrame,
    labels: list[str],
    output_dir: Path,
) -> list[Path]:
    """
    Save per-generation OOD monitoring plots, one file per threshold percentile.

    Outputs: ood_plots_p90.png, ood_plots_p95.png, ood_plots_p99.png

    Each file contains two subplots:
      1. kNN distance mean ± std per generation (one line per reference dataset)
      2. OOD fraction at the given percentile — kNN per dataset

    Args:
        df: DataFrame with 'generation' column and OOD score/flag columns
        labels: Ordered list of reference dataset labels
        output_dir: Directory where plots are saved

    Returns:
        List of paths to saved PNGs
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_ds = len(labels)

    def _palette(cmap_name: str, n: int) -> list:
        cmap = plt.get_cmap(cmap_name)
        vals = np.linspace(0.45, 0.85, max(n, 1))
        return [cmap(v) for v in vals]

    knn_colors = _palette("Blues", n_ds)

    gen_grp = df.groupby("generation")
    gens    = np.array(sorted(df["generation"].unique()))

    saved_paths = []
    for pct in ("p90", "p95", "p99"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # ---- Plot 1: kNN distance (same for all percentiles) ----
        ax = axes[0]
        for i, label in enumerate(labels):
            col   = f"knn_distance__{label}"
            mean  = gen_grp[col].mean().reindex(gens).values
            std   = gen_grp[col].std().reindex(gens).values
            color = knn_colors[i]
            ax.plot(gens, mean, color=color, linewidth=1.2, label=label)
            ax.fill_between(gens, mean - std, mean + std, color=color, alpha=0.18)
        ax.set_xlabel("Generation")
        ax.set_ylabel("kNN Distance")
        ax.set_title("kNN Distance (mean ± std)")
        if labels:
            ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ---- Plot 2: OOD fraction at this percentile ----
        ax = axes[1]
        for i, label in enumerate(labels):
            knn_frac = gen_grp[f"is_ood_knn_{pct}__{label}"].mean().reindex(gens).values
            ax.plot(gens, knn_frac, color=knn_colors[i], linewidth=1.2, label=f"kNN {label}")
        ax.set_xlabel("Generation")
        ax.set_ylabel(f"OOD fraction (> {pct} threshold)")
        ax.set_title(f"OOD Fraction at {pct}")
        ax.set_ylim(0, 1)
        if labels:
            ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        plt.suptitle(f"OOD Monitoring: per-generation statistics ({pct})", fontsize=12)
        plt.tight_layout()

        plot_path = output_dir / f"ood_plots_{pct}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(plot_path)

    return saved_paths


# ---------------------------------------------------------------------------
# Real-time log tee (mirrors optimize.py pattern)
# ---------------------------------------------------------------------------

class _Tee:
    """Write to multiple streams simultaneously with immediate flushing."""
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()

    def isatty(self):
        return False


# ---------------------------------------------------------------------------
# Reference cache helpers
# ---------------------------------------------------------------------------

_CACHE_FILES = ("embeddings_l2norm.npy", "knn_thresholds.json", "meta.json")

# Keys that define the identity of a cached embedding space.  A mismatch means
# the cached reference vectors and the freshly computed query vectors were
# produced by different instruments, so kNN distances -- and the GA hard
# constraint derived from them -- would be meaningless.  These are therefore
# errors, not warnings (CLAUDE.md research rule 5: fail loudly).
_ENCODER_IDENTITY_KEYS = (
    "encoder_backend",
    "checkpoint_sha256",
    "precision",
    "pooling",
)
_CACHE_IDENTITY_KEYS = (
    "source_path",
    *_ENCODER_IDENTITY_KEYS,
    "l2_normalized",
    "knn_k",
    "knn_metric",
)


def _is_pre_identity_cache(cached_meta: dict) -> bool:
    """True for a legacy cache written before encoder identity was recorded."""
    return not any(key in cached_meta for key in _ENCODER_IDENTITY_KEYS)


def _cache_exists(cache_dir: Path) -> bool:
    """Return True if all required cache files are present in cache_dir."""
    return all((cache_dir / f).exists() for f in _CACHE_FILES)


def guard_cache_overwrite(cache_dir: Path, meta: dict) -> None:
    """Refuse to overwrite a cache that was produced by a different instrument.

    ``--rebuild-cache`` writes into ``cache_dir`` in place.  The caches under
    ``data/ood_reference_cache/<label>/`` are the artifacts behind every published
    OOD threshold, and the reference embeddings take GPU hours to recompute, so an
    accidental rebuild with a legacy config would be unrecoverable.

    Overwriting is allowed only when the existing cache carries the *same* encoder
    identity: then it is a refresh of the same instrument and nothing unique is
    lost.  Everything else -- a pre-identity (published) cache, or a cache from a
    different backend/precision/pooling/checkpoint -- must be moved out of the way
    by hand, so that discarding it is a deliberate act.
    """
    # Deliberately not _cache_exists(): that encodes the *reference* cache contract
    # (which includes knn_thresholds.json), while archive embedding caches under
    # runs/*/embedding_cache/ hold only the embeddings and meta -- and those are
    # exactly what the published UMAP coordinates were transformed from.
    if not ((cache_dir / "embeddings_l2norm.npy").exists() and (cache_dir / "meta.json").exists()):
        return

    try:
        with open(cache_dir / "meta.json") as f:
            existing = json.load(f)
    except Exception:
        existing = {}

    if _is_pre_identity_cache(existing):
        raise RuntimeError(
            f"Refusing to overwrite {cache_dir}: it predates encoder-identity recording, "
            "i.e. it is one of the published caches that current OOD thresholds and figures "
            "rest on, and it cannot be regenerated bit-for-bit (bf16 autocast).\n"
            "  Point [[reference_datasets]] cache_dir at a new path (see configs/ood.toml), "
            "or move this directory aside yourself if you really mean to discard it."
        )

    differing = [
        f"    {k}: existing={existing.get(k, '<absent>')!r} new={meta.get(k)!r}"
        for k in _ENCODER_IDENTITY_KEYS
        if str(existing.get(k, "<absent>")) != str(meta.get(k))
    ]
    if differing:
        raise RuntimeError(
            f"Refusing to overwrite {cache_dir}: it was built by a different encoder.\n"
            + "\n".join(differing)
            + "\n  Two instruments must not share a cache_dir. Point this dataset at a new "
            "cache_dir, or move the existing directory aside yourself."
        )


def _save_reference_cache(
    cache_dir: Path,
    embeddings: np.ndarray,
    knn_thresholds: dict,
    meta: dict,
) -> None:
    """Save reference embeddings, kNN thresholds, and meta to cache_dir."""
    guard_cache_overwrite(cache_dir, meta)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "embeddings_l2norm.npy", embeddings.astype(np.float32))
    with open(cache_dir / "knn_thresholds.json", "w") as f:
        json.dump(knn_thresholds, f, indent=2)
    with open(cache_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def check_cache_identity(cache_dir: Path, cached_meta: dict, current_meta: dict) -> None:
    """Raise if a cache was built by a different encoder/config than the current run.

    Legacy caches record no encoder identity (only source_path, model_path,
    l2_normalized, seq_count, created_by).  Such a cache is an error under the
    clean backend, which is the only backend here: accepting it would mix two
    embedding spaces silently.  The caches this package ships all carry the full
    identity, so the check compares every key.
    """
    keys = _CACHE_IDENTITY_KEYS
    grandfathered = (
        _is_pre_identity_cache(cached_meta)
        and current_meta.get("encoder_backend") == "legacy-utr-insight"
    )

    if grandfathered:
        # Compare only what this cache actually recorded; treating unrecorded keys
        # as mismatches would reject the very artifacts we need to read.
        keys = tuple(
            k for k in ("source_path", "model_path", "l2_normalized") if k in cached_meta
        )
        unchecked = [k for k in _ENCODER_IDENTITY_KEYS if k not in cached_meta]
        print(
            f"  NOTE: {cache_dir} predates encoder-identity recording; "
            f"unverifiable: {unchecked}. The caches shipped with this package all "
            "record their identity, so this cache was not built here."
        )

    mismatches = []
    for key in keys:
        if key not in current_meta:
            continue
        cached_val = cached_meta.get(key, "<absent>")
        current_val = current_meta[key]
        if str(cached_val) != str(current_val):
            mismatches.append(f"    {key}: cached={cached_val!r} current={current_val!r}")

    if mismatches:
        hint = (
            "  Rebuild with --rebuild-cache (write to a new cache_dir so the old "
            "artifacts stay available for reproducing published runs)."
        )
        if _is_pre_identity_cache(cached_meta):
            hint = (
                "  This cache predates encoder-identity recording and was not built by "
                "this package. Fetch the caches with scripts/fetch/reference_cache.sh, "
                "or rebuild with scripts/build_reference_cache.sh under a new cache_dir."
            )
        raise RuntimeError(
            f"Embedding cache identity mismatch at {cache_dir}:\n"
            + "\n".join(mismatches)
            + "\n  The cached vectors and the current encoder are not in the same space; "
            "kNN distances and UMAP coordinates would be meaningless.\n"
            + hint
        )


def _load_reference_cache(
    cache_dir: Path,
    current_meta: dict,
) -> tuple[np.ndarray, dict]:
    """
    Load cached reference embeddings and kNN thresholds.

    Raises RuntimeError if the cache was produced by a different encoder or
    config than the current run.

    Returns:
        (embeddings, knn_thresholds)
    """
    embeddings = np.load(cache_dir / "embeddings_l2norm.npy")
    with open(cache_dir / "knn_thresholds.json") as f:
        knn_thresholds = json.load(f)
    with open(cache_dir / "meta.json") as f:
        cached_meta = json.load(f)

    check_cache_identity(cache_dir, cached_meta, current_meta)

    return embeddings, knn_thresholds


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

def score_archive_ood(
    archive_dir: Path,
    config: OodAppConfig,
    output_dir: Path | None = None,
    rebuild_cache: bool = False,
) -> None:
    """
    Score all archive sequences for OOD with respect to reference datasets.

    Output columns, per reference dataset:
      - knn_distance__<label>: mean kNN distance in encoder embedding space
      - is_ood_knn_p{90,95,99}__<label>: flag indicating kNN distance > reference pXX

    Reference embeddings and thresholds are cached in ds_config.cache_dir
    (if set) to avoid recomputation across runs.  Use rebuild_cache=True to
    force recomputation even when a valid cache exists.

    Args:
        archive_dir: Directory containing archive_X.npy, archive_F.npy, archive_gen.npy
        config: OodAppConfig
        output_dir: Output directory (default: archive_dir/ood/)
        rebuild_cache: If True, ignore existing cache and recompute reference data
    """
    if output_dir is None:
        output_dir = archive_dir / "ood"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup real-time logging to file (same pattern as optimize.py)
    log_path = output_dir / "ood.log"
    try:
        log_file = open(log_path, "w", buffering=1)  # line-buffered for real-time output
        _orig_stdout = sys.stdout
        _orig_stderr = sys.stderr
        sys.stdout = _Tee(_orig_stdout, log_file)
        sys.stderr = _Tee(_orig_stderr, log_file)

        def _cleanup():
            sys.stdout = _orig_stdout
            sys.stderr = _orig_stderr
            log_file.close()

        atexit.register(_cleanup)
        print(f"Real-time logging enabled: {log_path}")
    except Exception as e:
        print(f"Warning: could not open log file {log_path}: {e}")

    print("=" * 80)
    print("UTR-Insight OOD Evaluation")
    print("=" * 80)
    print(f"Archive directory : {archive_dir}")
    print(f"Output directory  : {output_dir}")
    print(f"Model path        : {config.model.model_path}")
    print(f"Encoder backend   : {config.model.backend}")
    print(f"Precision         : {config.model.precision}")
    print(f"Pooling           : {config.model.pooling}")
    print(f"Device            : {config.model.device}")
    print(f"kNN k             : {config.knn.k}")
    print(f"kNN metric        : {config.knn.embedding_knn_metric}")
    print(f"L2 normalize      : {config.knn.embedding_l2_normalize}")
    print(f"Reference datasets: {[ds.label for ds in config.reference_datasets]}")

    metric = config.knn.embedding_knn_metric
    do_normalize = config.knn.embedding_l2_normalize
    identity = encoder_identity(config.model)
    print("=" * 80)

    # ------------------------------------------------------------------
    # 1. Load archive sequences
    # ------------------------------------------------------------------
    print("\nLoading archive sequences...")
    seqs, archive_F, archive_gen = load_archive_sequences(archive_dir)
    n_seqs = len(seqs)
    print(f"  {n_seqs} sequences from generations "
          f"{archive_gen.min()}-{archive_gen.max()}")

    # ------------------------------------------------------------------
    # 2. Load encoder
    # ------------------------------------------------------------------
    print(f"\nLoading encoder (backend={config.model.backend})...")
    encoder = build_ood_encoder(config.model)
    print(f"  Loaded: {config.model.model_path}")

    # ------------------------------------------------------------------
    # 3. Extract archive embeddings (shared across all reference datasets)
    # ------------------------------------------------------------------
    print("\nExtracting archive embeddings...")
    archive_embeddings = encoder.extract_embeddings(seqs)
    if do_normalize:
        archive_embeddings = l2_normalize(archive_embeddings)
        print("  L2-normalized archive embeddings")
    print(f"  Shape: {archive_embeddings.shape}")

    # ------------------------------------------------------------------
    # 4. Per-dataset scoring
    # ------------------------------------------------------------------
    all_columns: dict[str, list] = {
        "sequence": seqs,
        "generation": archive_gen.tolist(),
    }
    # Add objective columns
    n_obj = archive_F.shape[1] if archive_F.ndim == 2 else 1
    obj_names = ["translation", "similarity", "accessibility", "looseness"]
    for obj_idx in range(n_obj):
        name = obj_names[obj_idx] if obj_idx < len(obj_names) else f"obj_{obj_idx}"
        # Objectives stored as minimization (negated), restore to maximization
        all_columns[f"obj_{name}"] = (-archive_F[:, obj_idx]).tolist()

    thresholds_meta: dict[str, dict[str, float]] = {}

    for ds_config in config.reference_datasets:
        label = ds_config.label
        print(f"\n--- Reference dataset: '{label}' ---")

        cache_dir = ds_config.cache_dir
        current_meta = {
            "source_path": str(ds_config.path),
            "model_path": str(config.model.model_path),
            "l2_normalized": do_normalize,
            "knn_k": config.knn.k,
            "knn_metric": metric,
            **identity,
        }
        use_cache = cache_dir is not None and _cache_exists(cache_dir) and not rebuild_cache

        if use_cache:
            print(f"  Loading reference data from cache: {cache_dir}")
            ref_embeddings, knn_thresholds = _load_reference_cache(cache_dir, current_meta)
            n_ref = ref_embeddings.shape[0]
            print(f"  {n_ref} reference sequences (from cache)")
            print(f"    kNN thresholds: p90={knn_thresholds['p90']:.4f}, "
                  f"p95={knn_thresholds['p95']:.4f}, p99={knn_thresholds['p99']:.4f}")
        else:
            # Load reference sequences
            print(f"  Loading sequences from {ds_config.path} ...")
            ref_seqs = load_reference_sequences(ds_config)
            n_ref = len(ref_seqs)
            print(f"  {n_ref} reference sequences")

            # Extract reference embeddings
            print("  Extracting reference embeddings...")
            ref_embeddings = encoder.extract_embeddings(ref_seqs)
            if do_normalize:
                ref_embeddings = l2_normalize(ref_embeddings)
            print(f"  Shape: {ref_embeddings.shape}")

            # kNN self-distances (leave-one-out) → thresholds
            print("  Computing kNN self-distances (reference, leave-one-out)...")
            ref_self_dists = _reference_knn_self_scores(ref_embeddings, config.knn.k, metric=metric)
            knn_thresholds = compute_reference_thresholds(ref_self_dists)
            print(f"    kNN thresholds: p90={knn_thresholds['p90']:.4f}, "
                  f"p95={knn_thresholds['p95']:.4f}, p99={knn_thresholds['p99']:.4f}")

            # Save to cache if cache_dir is configured
            if cache_dir is not None:
                meta_to_save = {
                    **current_meta,
                    "n_seqs": n_ref,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                _save_reference_cache(
                    cache_dir, ref_embeddings, knn_thresholds, meta_to_save
                )
                print(f"  Reference cache saved: {cache_dir}")

        # Fit kNN index (always, from embeddings)
        print(f"  Fitting kNN index (k={config.knn.k}, metric={metric})...")
        ref_index = fit_reference_index(ref_embeddings, config.knn.k, metric=metric)

        # kNN distances for archive
        print("  Computing kNN distances (archive)...")
        knn_dists = compute_knn_distance(archive_embeddings, ref_index, config.knn.k)

        # OOD flags at p90 / p95 / p99
        all_columns[f"knn_distance__{label}"] = knn_dists.tolist()
        for pct in ("p90", "p95", "p99"):
            all_columns[f"is_ood_knn_{pct}__{label}"] = (knn_dists > knn_thresholds[pct]).astype(int).tolist()

        # Store thresholds metadata
        thresholds_meta[label] = {
            "knn_distance": knn_thresholds,
            "n_reference_seqs": n_ref,
            "cache_used": use_cache,
            "cache_dir": str(cache_dir) if cache_dir else None,
        }

    # ------------------------------------------------------------------
    # 5. Export results
    # ------------------------------------------------------------------
    print("\nExporting results...")

    df = pd.DataFrame(all_columns)
    tsv_path = output_dir / "ood_scores.tsv"
    df.to_csv(tsv_path, sep="\t", index=False)
    print(f"  Saved: {tsv_path}")

    # Export thresholds and metadata
    meta = {
        "archive_dir": str(archive_dir),
        "model_path": str(config.model.model_path),
        **identity,
        "knn_k": config.knn.k,
        "knn_metric": metric,
        "embedding_l2_normalize": do_normalize,
        "n_archive_seqs": n_seqs,
        "reference_datasets": thresholds_meta,
    }
    meta_path = output_dir / "ood_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Saved: {meta_path}")

    env_path = save_run_env(
        output_dir,
        archive_dir=str(archive_dir),
        model_path=str(config.model.model_path),
        encoder_backend=config.model.backend,
        precision=config.model.precision,
        pooling=config.model.pooling,
        knn_k=config.knn.k,
        knn_metric=metric,
        rebuild_cache=rebuild_cache,
    )
    if env_path is not None:
        print(f"  Saved: {env_path}")

    # Summary statistics
    print("\nSummary (OOD fractions):")
    for ds_config in config.reference_datasets:
        label = ds_config.label
        print(f"  {label}:")
        for pct in ("p90", "p95", "p99"):
            knn_frac = np.mean(all_columns[f"is_ood_knn_{pct}__{label}"])
            print(f"    {pct}: kNN={knn_frac:.3f}")

    # ------------------------------------------------------------------
    # 6. Plots
    # ------------------------------------------------------------------
    print("\nGenerating plots...")
    try:
        plot_paths = _save_ood_plots(
            df,
            labels=[ds.label for ds in config.reference_datasets],
            output_dir=output_dir,
        )
        for p in plot_paths:
            print(f"  Saved: {p}")
    except Exception as e:
        print(f"  Warning: could not generate plots: {e}")

    print("\nOOD evaluation complete!")
    print(f"Results saved to: {output_dir}")


# ---------------------------------------------------------------------------
# Standalone reference cache builder (no archive required)
# ---------------------------------------------------------------------------

def build_reference_cache(
    config: OodAppConfig,
    rebuild_cache: bool = False,
    log_path: Path | None = None,
) -> None:
    """
    Build OOD reference caches for all datasets in config, without an archive.

    For each [[reference_datasets]] entry that has a cache_dir:
      1. Load reference sequences
      2. Extract embeddings via the configured encoder backend
      3. Compute kNN self-distance thresholds (leave-one-out)
      4. Save cache files (embeddings_l2norm.npy, knn_thresholds.json, meta.json)

    Args:
        config: OodAppConfig (loaded from ood.toml)
        rebuild_cache: If True, overwrite existing caches
        log_path: If set, tee all stdout/stderr to this file
    """
    # Set up log file tee
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            log_file = open(log_path, "w", buffering=1)
            _orig_stdout = sys.stdout
            _orig_stderr = sys.stderr
            sys.stdout = _Tee(_orig_stdout, log_file)
            sys.stderr = _Tee(_orig_stderr, log_file)

            def _cleanup():
                sys.stdout = _orig_stdout
                sys.stderr = _orig_stderr
                log_file.close()

            atexit.register(_cleanup)
            print(f"Logging to: {log_path}")
        except Exception as e:
            print(f"Warning: could not open log file {log_path}: {e}")

    metric = config.knn.embedding_knn_metric
    do_normalize = config.knn.embedding_l2_normalize
    identity = encoder_identity(config.model)

    print("=" * 80)
    print("Build OOD Reference Cache")
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]")
    print("=" * 80)
    print(f"Model path        : {config.model.model_path}")
    print(f"Encoder backend   : {config.model.backend}")
    print(f"Precision         : {config.model.precision}")
    print(f"Pooling           : {config.model.pooling}")
    print(f"Device            : {config.model.device}")
    print(f"kNN k             : {config.knn.k}")
    print(f"kNN metric        : {metric}")
    print(f"L2 normalize      : {do_normalize}")
    print(f"Reference datasets: {[ds.label for ds in config.reference_datasets]}")
    print(f"Rebuild cache     : {rebuild_cache}")
    print("=" * 80)

    # Load encoder
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Loading encoder "
          f"(backend={config.model.backend})...")
    encoder = build_ood_encoder(config.model)
    print(f"  Loaded: {config.model.model_path}")

    for ds_config in config.reference_datasets:
        label = ds_config.label
        cache_dir = ds_config.cache_dir
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] --- Reference dataset: '{label}' ---")

        if cache_dir is None:
            print("  WARNING: no cache_dir configured, skipping.")
            continue

        if not rebuild_cache and _cache_exists(cache_dir):
            print(f"  Cache already exists: {cache_dir} (use --rebuild-cache to overwrite)")
            continue

        # Load reference sequences
        print(f"  Loading sequences from {ds_config.path} ...")
        ref_seqs = load_reference_sequences(ds_config)
        n_ref = len(ref_seqs)
        print(f"  {n_ref} reference sequences")

        # Extract embeddings
        print(f"  [{datetime.now().strftime('%H:%M:%S')}] Extracting reference embeddings...")
        ref_embeddings = encoder.extract_embeddings(ref_seqs)
        if do_normalize:
            ref_embeddings = l2_normalize(ref_embeddings)
        print(f"  [{datetime.now().strftime('%H:%M:%S')}] Shape: {ref_embeddings.shape}")

        # kNN self-distances → thresholds
        print(f"  [{datetime.now().strftime('%H:%M:%S')}] Computing kNN self-distances (leave-one-out)...")
        ref_self_dists = _reference_knn_self_scores(ref_embeddings, config.knn.k, metric=metric)
        knn_thresholds = compute_reference_thresholds(ref_self_dists)
        print(f"    kNN thresholds: p90={knn_thresholds['p90']:.4f}, "
              f"p95={knn_thresholds['p95']:.4f}, p99={knn_thresholds['p99']:.4f}")

        # Save cache
        current_meta = {
            "source_path": str(ds_config.path),
            "model_path": str(config.model.model_path),
            "l2_normalized": do_normalize,
            "knn_k": config.knn.k,
            "knn_metric": metric,
            **identity,
            "n_seqs": n_ref,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_reference_cache(cache_dir, ref_embeddings, knn_thresholds, current_meta)
        print(f"  [{datetime.now().strftime('%H:%M:%S')}] Cache saved: {cache_dir}")

    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Done.")
