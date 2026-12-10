"""
UMAP visualization command for GA optimization results.

Maps the UTR sequence search space using UTR-Insight encoder embeddings,
showing how GA generations move relative to reference training data.

Usage:
    python -m utr_design.cli umap \\
        --archive-dir runs/my_opt_run \\
        --config configs/umap.toml

Output: TSV of UMAP coords + PNG plots in <archive_dir>/umap/ (or --output-dir).
"""
from __future__ import annotations

import atexit
import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "font.family":      "sans-serif",
    "font.size":        9,
    "axes.labelsize":   10,
    "axes.titlesize":   11,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
})
import pandas as pd
from sklearn.decomposition import PCA

try:
    import umap as umap_lib
except ImportError:
    raise ImportError(
        "umap-learn is required. Install with: pip install umap-learn"
    )

# Python 3.11+ has tomllib, older versions need tomli
if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomli as tomllib
    except ImportError:
        raise ImportError(
            "tomli is required for Python < 3.11. Install with: pip install tomli"
        )

from ..config import OodAppConfig, ReferenceDatasetConfig, load_ood_config
from ..encoders import OodEncoderLike, build_ood_encoder, encoder_identity
from .ood import (
    check_cache_identity,
    guard_cache_overwrite,
    l2_normalize,
    load_archive_sequences,
    load_reference_sequences,
)
from ..archive_io import load_archive, load_config_from_archive


# ---------------------------------------------------------------------------
# Column label mapping (raw column name -> human-readable label for plots)
# ---------------------------------------------------------------------------

_COLUMN_LABELS: dict[str, str] = {
    # Optimization objectives
    "obj_translation":  "Predicted mean ribosome load (MRL)",
    "obj_similarity":   "Sequence similarity to reference",
    "obj_accessibility":"5′ UTR accessibility",
    "obj_looseness":    "Loop energy (structure looseness)",
    # OOD: pre-trained encoder — continuous scores
    "knn_distance__encoder_pretrain":          "kNN distance (UTR-LM pre-trained)",
    # OOD: pre-trained encoder — binary flags (p90 / p95 / p99)
    "is_ood_knn_p90__encoder_pretrain":        "OOD flag — kNN p90 (UTR-LM pre-trained)",
    "is_ood_knn_p95__encoder_pretrain":        "OOD flag — kNN p95 (UTR-LM pre-trained)",
    "is_ood_knn_p99__encoder_pretrain":        "OOD flag — kNN p99 (UTR-LM pre-trained)",
    # OOD: UTR-Insight supervised — continuous scores
    "knn_distance__utrinsight_supervised_train":      "kNN distance (UTR-Insight supervised)",
    # OOD: UTR-Insight supervised — binary flags (p90 / p95 / p99)
    "is_ood_knn_p90__utrinsight_supervised_train":    "OOD flag — kNN p90 (UTR-Insight supervised)",
    "is_ood_knn_p95__utrinsight_supervised_train":    "OOD flag — kNN p95 (UTR-Insight supervised)",
    "is_ood_knn_p99__utrinsight_supervised_train":    "OOD flag — kNN p99 (UTR-Insight supervised)",
    # Misc
    "generation":        "Generation",
    "pareto_rank":       "Pareto rank",
    "crowding_distance": "Crowding distance",
}

# Prefix patterns used to auto-detect OOD score columns
_OOD_PREFIXES = ("knn_distance__", "is_ood_knn_")

# Pseudo-perplexity columns are not produced by the ood subcommand.  Asking to
# colour by one of them is an error rather than a silently blank plot.  Reading a
# file that does contain them is unaffected -- only the colour axis fails.
_RETIRED_COLUMN_PREFIXES = ("pseudo_perplexity", "is_ood_pppl_")

# Columns that are binary 0/1 OOD flags — need fixed vmin/vmax for colormap
_OOD_FLAG_PREFIX = "is_ood_"


def _col_label(col: str) -> str:
    """Return a human-readable axis/colorbar label for a column name."""
    return _COLUMN_LABELS.get(col, col)


def reject_retired_columns(columns: list[str], *, context: str) -> None:
    """Raise if a retired pseudo-perplexity column is requested."""
    retired = [c for c in columns if c.startswith(_RETIRED_COLUMN_PREFIXES)]
    if retired:
        from ..ood_encoder_clean import PPPL_RETIRED_MESSAGE

        raise ValueError(
            f"{context} requests retired column(s): {retired}\n  {PPPL_RETIRED_MESSAGE}"
        )


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class UmapDimReduceConfig:
    """Dimensionality reduction configuration."""
    use_pca: bool = True
    n_pca_components: int = 50
    n_umap_components: int = 2
    umap_metric: str = "cosine"
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_random_state: int = 42
    fit_on: str = "pretrain_plus_supervised"
    # fit_on: "pretrain_plus_supervised" | "pretrain_only" | "supervised_only"

    def validate(self) -> list[str]:
        errors = []
        valid_fit_on = {"pretrain_plus_supervised", "pretrain_only", "supervised_only"}
        if self.fit_on not in valid_fit_on:
            errors.append(f"fit_on must be one of {sorted(valid_fit_on)}, got '{self.fit_on}'")
        if self.n_pca_components < 1:
            errors.append(f"n_pca_components must be >= 1, got {self.n_pca_components}")
        if self.n_umap_components < 2:
            errors.append(f"n_umap_components must be >= 2, got {self.n_umap_components}")
        return errors


@dataclass
class UmapPlotConfig:
    """Plotting configuration."""
    show_centroid_trajectory: bool = True
    show_variance_ellipse: bool = False
    alpha_background: float = 0.05
    background_point_size: float = 1.0
    ga_point_size: float = 5.0
    reference_marker_size: float = 150.0
    selected_marker_size: float = 100.0
    color_columns: list[str] = field(default_factory=lambda: [
        "obj_translation",
        "obj_similarity",
        "obj_accessibility",
        "obj_looseness",
    ])


@dataclass
class UmapAppConfig:
    """Top-level UMAP command configuration."""
    ood_config_path: Path
    dim_reduce: UmapDimReduceConfig
    plot: UmapPlotConfig
    output_dir: Path | None = None
    save_models: bool = True

    def validate(self) -> None:
        errors: list[str] = []
        if not self.ood_config_path.exists():
            errors.append(f"ood_config_path not found: {self.ood_config_path}")
        errors.extend(self.dim_reduce.validate())
        if errors:
            raise ValueError(
                "UMAP configuration validation failed:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )


def load_umap_config(toml_path: Path) -> UmapAppConfig:
    """Load UMAP configuration from a TOML file."""
    if not toml_path.exists():
        raise FileNotFoundError(f"UMAP config file not found: {toml_path}")

    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    umap_data = data.get("umap", {})
    ood_config_path_str = umap_data.get("ood_config_path")
    if ood_config_path_str is None:
        raise ValueError("umap.toml must specify [umap] ood_config_path")

    dr_data = data.get("dim_reduce", {})
    dim_reduce = UmapDimReduceConfig(
        use_pca=dr_data.get("use_pca", True),
        n_pca_components=dr_data.get("n_pca_components", 50),
        n_umap_components=dr_data.get("n_umap_components", 2),
        umap_metric=dr_data.get("umap_metric", "cosine"),
        umap_n_neighbors=dr_data.get("umap_n_neighbors", 15),
        umap_min_dist=dr_data.get("umap_min_dist", 0.1),
        umap_random_state=dr_data.get("umap_random_state", 42),
        fit_on=dr_data.get("fit_on", "pretrain_plus_supervised"),
    )

    plot_data = data.get("plot", {})
    default_color_cols = ["obj_translation", "obj_similarity", "obj_accessibility", "obj_looseness"]
    plot = UmapPlotConfig(
        show_centroid_trajectory=plot_data.get("show_centroid_trajectory", True),
        show_variance_ellipse=plot_data.get("show_variance_ellipse", False),
        alpha_background=plot_data.get("alpha_background", 0.05),
        background_point_size=plot_data.get("background_point_size", 1.0),
        ga_point_size=plot_data.get("ga_point_size", 5.0),
        reference_marker_size=plot_data.get("reference_marker_size", 150.0),
        selected_marker_size=plot_data.get("selected_marker_size", 100.0),
        color_columns=plot_data.get("color_columns", default_color_cols),
    )
    reject_retired_columns(plot.color_columns, context=f"[plot] color_columns in {toml_path}")

    output_dir_str = umap_data.get("output_dir")

    config = UmapAppConfig(
        ood_config_path=Path(ood_config_path_str),
        dim_reduce=dim_reduce,
        plot=plot,
        output_dir=Path(output_dir_str) if output_dir_str else None,
        save_models=umap_data.get("save_models", True),
    )
    return config


# ---------------------------------------------------------------------------
# Embedding cache helpers (OOD-compatible: embeddings_l2norm.npy + meta.json)
# ---------------------------------------------------------------------------

_EMBED_CACHE_FILES = ("embeddings_l2norm.npy", "meta.json")
_META_CHECK_KEYS = ("source_path", "model_path", "seq_count")


def _embedding_cache_exists(cache_dir: Path) -> bool:
    """Return True if the minimal embedding cache files are present."""
    return all((cache_dir / f).exists() for f in _EMBED_CACHE_FILES)


def _load_embedding_cache(cache_dir: Path, current_meta: dict[str, Any]) -> np.ndarray:
    """
    Load L2-normalized embeddings from cache_dir.

    Encoder identity mismatches raise (mixing embedding spaces would put the GA
    solutions and the fitted reference manifold in different coordinate systems).
    Non-identity keys only warn.
    """
    embeddings = np.load(cache_dir / "embeddings_l2norm.npy")
    with open(cache_dir / "meta.json") as f:
        cached_meta = json.load(f)

    check_cache_identity(cache_dir, cached_meta, current_meta)

    for key in _META_CHECK_KEYS:
        cached_val = str(cached_meta.get(key, ""))
        current_val = str(current_meta.get(key, ""))
        if cached_val != current_val:
            print(
                f"  WARNING: embedding cache meta mismatch [{key}]: "
                f"cached={cached_val!r}, current={current_val!r}"
            )
            print("  WARNING: cache may be stale; use --rebuild-cache to recompute.")

    return embeddings.astype(np.float32)


def _save_embedding_cache(
    cache_dir: Path,
    embeddings: np.ndarray,
    meta: dict[str, Any],
) -> None:
    """Save L2-normalized embeddings and meta to cache_dir (OOD-compatible format).

    Guarded like the reference caches: the archive embedding caches under
    ``runs/*/embedding_cache/`` are what the published UMAP coordinates were
    transformed from, so a rebuild with a different encoder must not silently
    replace them.
    """
    guard_cache_overwrite(cache_dir, meta)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "embeddings_l2norm.npy", embeddings.astype(np.float32))
    with open(cache_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


# ---------------------------------------------------------------------------
# Embedding loading: reference datasets (reuse OOD cache)
# ---------------------------------------------------------------------------

def load_or_compute_reference_embeddings(
    ds_config: ReferenceDatasetConfig,
    get_encoder: Callable[[], OodEncoderLike],
    ood_config: OodAppConfig,
    rebuild_cache: bool = False,
) -> np.ndarray:
    """
    Return L2-normalized embeddings for a reference dataset.

    Cache priority:
    1. ds_config.cache_dir exists and not rebuild_cache -> [CACHE HIT]
    2. Otherwise compute via OodEncoder and save to cache_dir -> [CACHE MISS]

    Raises:
        ValueError: If ds_config.cache_dir is None and cache cannot be found.
    """
    cache_dir = ds_config.cache_dir

    current_meta = {
        "source_path": str(ds_config.path),
        "model_path": str(ood_config.model.model_path),
        "l2_normalized": True,
        **encoder_identity(ood_config.model),
    }

    if cache_dir is not None and not rebuild_cache and _embedding_cache_exists(cache_dir):
        embeddings = _load_embedding_cache(cache_dir, current_meta)
        print(f"  [CACHE HIT]  label={ds_config.label!r}, n={len(embeddings)}, cache={cache_dir}")
        return embeddings

    # Cache miss: compute embeddings
    print(f"  [CACHE MISS] label={ds_config.label!r}, loading sequences from {ds_config.path} ...")
    seqs = load_reference_sequences(ds_config)
    print(f"               n_seqs={len(seqs)}, extracting embeddings ...")
    raw_emb = get_encoder().extract_embeddings(seqs)
    embeddings = l2_normalize(raw_emb)

    if cache_dir is not None:
        meta = {**current_meta, "seq_count": len(seqs), "created_by": "umap_viz"}
        _save_embedding_cache(cache_dir, embeddings, meta)
        print(f"               saved cache -> {cache_dir}")

    return embeddings


# ---------------------------------------------------------------------------
# Embedding loading: GA archive
# ---------------------------------------------------------------------------

def _archive_cache_key(seqs: list[str]) -> str:
    """Cheap integrity key: SHA256 of first 10 sequences."""
    sample = "".join(seqs[:10])
    return hashlib.sha256(sample.encode()).hexdigest()[:16]


def load_or_compute_archive_embeddings(
    seqs: list[str],
    archive_dir: Path,
    get_encoder: Callable[[], OodEncoderLike],
    ood_config: OodAppConfig,
    rebuild_cache: bool = False,
) -> np.ndarray:
    """
    Return L2-normalized embeddings for GA archive sequences.

    Cache is stored at archive_dir/embedding_cache/.
    """
    cache_dir = archive_dir / "embedding_cache"
    current_meta: dict[str, Any] = {
        "seq_count": len(seqs),
        "source_path": str(archive_dir),
        "model_path": str(ood_config.model.model_path),
        "seq_hash": _archive_cache_key(seqs),
        **encoder_identity(ood_config.model),
    }

    if not rebuild_cache and _embedding_cache_exists(cache_dir):
        embeddings = _load_embedding_cache(cache_dir, current_meta)
        if len(embeddings) == len(seqs):
            print(
                f"  [CACHE HIT]  archive embeddings, n={len(embeddings)}, "
                f"cache={cache_dir}"
            )
            return embeddings
        print(
            f"  [CACHE MISS] archive embedding count mismatch "
            f"(cached={len(embeddings)}, current={len(seqs)}), recomputing ..."
        )

    print(f"  [CACHE MISS] archive embeddings, n={len(seqs)}, extracting ...")
    raw_emb = get_encoder().extract_embeddings(seqs)
    embeddings = l2_normalize(raw_emb)

    _save_embedding_cache(cache_dir, embeddings, current_meta)
    print(f"               saved archive embedding cache -> {cache_dir}")
    return embeddings


def load_or_compute_reference_seq_embedding(
    reference_seq: str,
    archive_dir: Path,
    get_encoder: Callable[[], OodEncoderLike],
    ood_config: OodAppConfig,
    rebuild_cache: bool = False,
) -> np.ndarray:
    """L2-normalized embedding of the run's reference sequence, cached.

    Cached alongside the archive embeddings so that a fully warm run needs no
    model load at all.
    """
    cache_dir = archive_dir / "embedding_cache" / "reference_seq"
    current_meta: dict[str, Any] = {
        "source_path": str(archive_dir),
        "model_path": str(ood_config.model.model_path),
        "reference_seq": reference_seq,
        **encoder_identity(ood_config.model),
    }

    if not rebuild_cache and _embedding_cache_exists(cache_dir):
        emb = _load_embedding_cache(cache_dir, current_meta)
        if emb.shape[0] == 1:
            print(f"  [CACHE HIT]  reference-seq embedding, cache={cache_dir}")
            return emb

    print("  [CACHE MISS] reference-seq embedding, extracting ...")
    emb = l2_normalize(get_encoder().extract_embeddings([reference_seq]))
    _save_embedding_cache(cache_dir, emb, current_meta)
    return emb


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------

def fit_pca_umap(
    embeddings: np.ndarray,
    config: UmapDimReduceConfig,
) -> tuple[PCA | None, umap_lib.UMAP]:
    """
    Fit PCA (optional) followed by UMAP on the given embeddings.

    Args:
        embeddings: L2-normalized embeddings, shape (N, embed_dim)
        config: Dimensionality reduction configuration

    Returns:
        (pca, umap_model) — pca is None when config.use_pca is False
    """
    pca: PCA | None = None
    fit_input = embeddings

    if config.use_pca:
        n_components = min(config.n_pca_components, embeddings.shape[1], embeddings.shape[0] - 1)
        print(f"  Fitting PCA: n_components={n_components}, n_samples={len(embeddings)} ...")
        pca = PCA(n_components=n_components, random_state=config.umap_random_state)
        fit_input = pca.fit_transform(embeddings)
        explained = pca.explained_variance_ratio_.sum()
        print(f"  PCA done. Explained variance: {explained:.3f}")

    print(
        f"  Fitting UMAP: n_components={config.n_umap_components}, "
        f"metric={config.umap_metric}, n_neighbors={config.umap_n_neighbors}, "
        f"min_dist={config.umap_min_dist}, random_state={config.umap_random_state} ..."
    )
    umap_model = umap_lib.UMAP(
        n_components=config.n_umap_components,
        metric=config.umap_metric,
        n_neighbors=config.umap_n_neighbors,
        min_dist=config.umap_min_dist,
        random_state=config.umap_random_state,
    )
    umap_model.fit(fit_input)
    print(f"  UMAP fit done. n_fit={len(fit_input)}")
    return pca, umap_model


def transform_with_pca_umap(
    embeddings: np.ndarray,
    pca: PCA | None,
    umap_model: umap_lib.UMAP,
) -> np.ndarray:
    """Transform embeddings through PCA (if fitted) and UMAP to 2D coords."""
    x = embeddings
    if pca is not None:
        x = pca.transform(x)
    return umap_model.transform(x)


def save_umap_models(
    pca: PCA | None,
    umap_model: umap_lib.UMAP,
    model_dir: Path,
    identity: dict[str, Any] | None = None,
) -> None:
    """Save fitted PCA and UMAP models to model_dir using joblib.

    These models *are* the published coordinate system: every figure that maps new
    sequences into the Fig. 3 space loads them.  A re-run re-fits and would
    overwrite them, and a re-fit on a different reference embedding space
    necessarily yields different coordinates -- so writing over a set of models
    built by another instrument is refused.  Legacy models carry no identity file
    and are never overwritten.
    """
    guard_model_overwrite(model_dir, identity or {})
    model_dir.mkdir(parents=True, exist_ok=True)
    if pca is not None:
        joblib.dump(pca, model_dir / "pca.joblib")
    joblib.dump(umap_model, model_dir / "umap_model.joblib")
    if identity:
        with open(model_dir / "encoder_identity.json", "w", encoding="utf-8") as f:
            json.dump(identity, f, indent=2)
    print(f"  Saved UMAP models to {model_dir}")


def guard_model_overwrite(model_dir: Path, identity: dict[str, Any]) -> None:
    """Refuse to replace fitted UMAP models produced by a different instrument."""
    existing_model = model_dir / "umap_model.joblib"
    if not existing_model.exists():
        return

    identity_path = model_dir / "encoder_identity.json"
    if not identity_path.exists():
        raise RuntimeError(
            f"Refusing to overwrite {model_dir}: it holds fitted UMAP models from before "
            "encoder identity was recorded, i.e. the coordinate system the published "
            "figures use. A re-fit on a different reference embedding space would move "
            "every published point.\n"
            "  Use --output-dir to write elsewhere, or move this directory aside yourself."
        )

    with open(identity_path) as f:
        existing = json.load(f)
    differing = [
        f"    {k}: existing={existing.get(k, '<absent>')!r} new={identity.get(k)!r}"
        for k in sorted(set(existing) | set(identity))
        if str(existing.get(k, "<absent>")) != str(identity.get(k, "<absent>"))
    ]
    if differing:
        raise RuntimeError(
            f"Refusing to overwrite {model_dir}: the fitted models belong to a different "
            "encoder.\n" + "\n".join(differing)
            + "\n  Use --output-dir to write elsewhere, or move this directory aside yourself."
        )


def load_umap_models(model_dir: Path) -> tuple[PCA | None, umap_lib.UMAP]:
    """Load previously saved PCA and UMAP models."""
    pca_path = model_dir / "pca.joblib"
    pca = joblib.load(pca_path) if pca_path.exists() else None
    umap_model = joblib.load(model_dir / "umap_model.joblib")
    return pca, umap_model


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------

def load_selected_set(archive_dir: Path) -> set[str]:
    """
    Return set of selected candidate sequences from selection output.

    Returns empty set (with warning) if selection has not been run yet.
    """
    tsv_path = archive_dir / "selection" / "selected_candidates.tsv"
    if not tsv_path.exists():
        print(
            f"  WARNING: selected_candidates.tsv not found at {tsv_path}. "
            "Run the 'select' command first to enable selected-candidate highlighting."
        )
        return set()
    df = pd.read_csv(tsv_path, sep="\t")
    return set(df["sequence"].dropna().tolist())


def load_reference_seq(archive_dir: Path) -> str | None:
    """
    Extract the similarity reference sequence from the archived optimization config.

    Looks for config["similarity"]["reference_seq"].
    """
    raw = load_config_from_archive(archive_dir)
    ref_seq = raw.get("similarity", {}).get("reference_seq", "")
    if not ref_seq:
        return None
    return ref_seq.upper().replace("T", "U")


def build_plot_dataframe(
    bg_seqs_by_label: dict[str, list[str]],
    bg_coords_by_label: dict[str, np.ndarray],
    archive_seqs: list[str],
    archive_coords: np.ndarray,
    archive_F: np.ndarray,
    archive_gen: np.ndarray,
    selected_set: set[str],
    reference_seq: str | None,
    reference_coords: np.ndarray | None,
    ood_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Assemble a single DataFrame covering all data sources.

    Columns:
        umap_x, umap_y, sequence, dataset, generation,
        is_reference, is_selected,
        obj_translation, obj_similarity, obj_accessibility, obj_looseness

    dataset values: "pretrain", "supervised", "ga", "reference"
    Objectives are negated from minimization storage (archive_F is in min space).
    """
    rows: list[dict] = []

    # Background reference datasets
    label_to_dataset = {
        "encoder_pretrain": "pretrain",
        "utrinsight_supervised_train": "supervised",
    }
    _ALL_OBJ_NAMES = ["obj_translation", "obj_similarity", "obj_accessibility", "obj_looseness"]
    n_obj = archive_F.shape[1]
    obj_names = _ALL_OBJ_NAMES[:n_obj]

    for label, seqs in bg_seqs_by_label.items():
        coords = bg_coords_by_label[label]
        ds_name = label_to_dataset.get(label, label)
        null_objs = {name: None for name in obj_names}
        for i, seq in enumerate(seqs):
            rows.append({
                "umap_x": float(coords[i, 0]),
                "umap_y": float(coords[i, 1]),
                "sequence": seq,
                "dataset": ds_name,
                "generation": None,
                "is_reference": False,
                "is_selected": False,
                **null_objs,
            })

    # GA archive sequences (negate objectives: archive_F is in minimization space)
    for i, seq in enumerate(archive_seqs):
        obj_vals = {
            obj_names[j]: float(-archive_F[i, j])
            for j in range(n_obj)
        }
        rows.append({
            "umap_x": float(archive_coords[i, 0]),
            "umap_y": float(archive_coords[i, 1]),
            "sequence": seq,
            "dataset": "ga",
            "generation": int(archive_gen[i]),
            "is_reference": False,
            "is_selected": seq in selected_set,
            **obj_vals,
        })

    # Reference sequence (single point)
    if reference_seq is not None and reference_coords is not None:
        rows.append({
            "umap_x": float(reference_coords[0, 0]),
            "umap_y": float(reference_coords[0, 1]),
            "sequence": reference_seq,
            "dataset": "reference",
            "generation": None,
            "is_reference": True,
            "is_selected": False,
            "obj_translation": None,
            "obj_similarity": None,
            "obj_accessibility": None,
            "obj_looseness": None,
        })

    df = pd.DataFrame(rows)

    # Merge OOD scores if available (join on sequence).
    # ood_scores.tsv contains generation/obj_* columns that already exist in df —
    # keep only OOD-specific columns and deduplicate on sequence first to avoid
    # a many-to-many explosion when the same sequence appears in multiple generations.
    if ood_df is not None:
        existing_cols = set(df.columns) - {"sequence"}
        ood_only_cols = [c for c in ood_df.columns if c not in existing_cols and c != "sequence"]
        if ood_only_cols:
            ood_dedup = ood_df[["sequence"] + ood_only_cols].drop_duplicates(subset="sequence")
            df = df.merge(ood_dedup, on="sequence", how="left")

    return df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _scatter_background(
    ax: plt.Axes,
    df: pd.DataFrame,
    config: UmapPlotConfig,
) -> None:
    """Draw pretrain + supervised points as gray background."""
    bg = df[df["dataset"].isin(["pretrain", "supervised"])]
    if len(bg) > 0:
        ax.scatter(
            bg["umap_x"],
            bg["umap_y"],
            c="#D9D9D9",
            s=config.background_point_size,
            alpha=config.alpha_background,
            rasterized=True,
            linewidths=0,
            label="Reference corpus (pre-training + supervised)",
        )


def _scatter_reference(
    ax: plt.Axes,
    df: pd.DataFrame,
    config: UmapPlotConfig,
) -> None:
    """Draw reference sequence as a gold star."""
    ref = df[df["is_reference"]]
    if len(ref) > 0:
        ax.scatter(
            ref["umap_x"],
            ref["umap_y"],
            c="gold",
            s=config.reference_marker_size,
            marker="*",
            zorder=10,
            edgecolors="black",
            label="Reference sequence",
            linewidths=0.5,
        )


def _scatter_selected(
    ax: plt.Axes,
    df: pd.DataFrame,
    config: UmapPlotConfig,
) -> None:
    """Draw selected candidates as red diamonds."""
    sel = df[(df["dataset"] == "ga") & df["is_selected"]]
    if len(sel) > 0:
        ax.scatter(
            sel["umap_x"],
            sel["umap_y"],
            c="red",
            s=config.selected_marker_size,
            marker="D",
            zorder=9,
            edgecolors="darkred",
            linewidths=0.5,
            label="Selected candidates",
        )


def plot_background_with_ga(
    df: pd.DataFrame,
    output_dir: Path,
    config: UmapPlotConfig,
) -> Path:
    """
    Fig A: Gray background + GA colored by generation + reference star + selected diamonds.
    Saves to output_dir/umap_overview.png.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    _scatter_background(ax, df, config)

    ga = df[df["dataset"] == "ga"]
    if len(ga) > 0:
        gens = ga["generation"].values.astype(float)
        sc = ax.scatter(
            ga["umap_x"],
            ga["umap_y"],
            c=gens,
            s=config.ga_point_size,
            cmap="cividis",
            alpha=0.6,
            rasterized=True,
            linewidths=0,
            zorder=3,
        )
        plt.colorbar(sc, ax=ax, label="Generation")

    _scatter_reference(ax, df, config)
    _scatter_selected(ax, df, config)

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("UMAP projection of GA search trajectory")
    ax.legend(loc="best", fontsize=8, markerscale=1.2)
    plt.tight_layout()

    out_path = output_dir / "umap_overview.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_generation_colored(
    df: pd.DataFrame,
    output_dir: Path,
    config: UmapPlotConfig,
) -> Path:
    """
    Fig B: GA sequences only, colored by generation index.
    Saves to output_dir/umap_generation.png.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    ga = df[df["dataset"] == "ga"]
    if len(ga) > 0:
        gens = ga["generation"].values.astype(float)
        sc = ax.scatter(
            ga["umap_x"],
            ga["umap_y"],
            c=gens,
            s=config.ga_point_size,
            cmap="cividis",
            alpha=0.7,
            rasterized=True,
            linewidths=0,
        )
        plt.colorbar(sc, ax=ax, label="Generation")

    _scatter_reference(ax, df, config)
    _scatter_selected(ax, df, config)

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("GA population in UTR embedding space, colored by generation")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()

    out_path = output_dir / "umap_generation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_colored_umap(
    df: pd.DataFrame,
    color_col: str,
    output_dir: Path,
    config: UmapPlotConfig,
) -> Path | None:
    """
    Fig C: Gray background + GA colored by a continuous scalar column.
    Saves to output_dir/umap_color_<col>.png.
    Returns None if column is missing or has no valid GA values.
    """
    ga = df[df["dataset"] == "ga"].copy()
    if color_col not in ga.columns:
        print(f"  WARNING: color column '{color_col}' not found, skipping plot.")
        return None

    valid = ga[color_col].notna()
    if valid.sum() == 0:
        print(f"  WARNING: column '{color_col}' has no valid GA values, skipping plot.")
        return None

    fig, ax = plt.subplots(figsize=(10, 8))
    _scatter_background(ax, df, config)

    # Plot GA points without valid values in gray
    invalid_ga = ga[~valid]
    if len(invalid_ga) > 0:
        ax.scatter(
            invalid_ga["umap_x"],
            invalid_ga["umap_y"],
            c="lightgray",
            s=config.ga_point_size,
            alpha=0.3,
            rasterized=True,
            linewidths=0,
        )

    # Determine colormap and normalization based on column type.
    # Binary OOD flag columns (is_ood_*):
    #   ListedColormap(["#BBBBBB", "#EE6677"]) + BoundaryNorm; OOD=1 gets edge.
    # Continuous OOD scores (knn_distance__*): magma
    # Performance / structure quantities (obj_*, everything else): cividis
    valid_ga = ga[valid]
    values = valid_ga[color_col].values

    is_binary_flag = color_col.startswith(_OOD_FLAG_PREFIX)
    is_ood_continuous = color_col.startswith("knn_distance__")

    if is_binary_flag:
        flag_cmap = mcolors.ListedColormap(["#BBBBBB", "#EE6677"])
        flag_norm = mcolors.BoundaryNorm(boundaries=[-0.5, 0.5, 1.5], ncolors=2)
        sc = ax.scatter(
            valid_ga["umap_x"],
            valid_ga["umap_y"],
            c=values,
            s=config.ga_point_size,
            cmap=flag_cmap,
            norm=flag_norm,
            alpha=0.7,
            rasterized=True,
            linewidths=0,
            zorder=3,
        )
        # Add edge to OOD=1 points for color-vision accessibility
        ood_mask = values == 1
        if ood_mask.any():
            ax.scatter(
                valid_ga["umap_x"].values[ood_mask],
                valid_ga["umap_y"].values[ood_mask],
                c="#EE6677",
                s=config.ga_point_size,
                edgecolors="black",
                linewidths=0.3,
                rasterized=True,
                zorder=4,
            )
        cbar = plt.colorbar(sc, ax=ax, ticks=[0, 1], shrink=0.7, aspect=20)
        cbar.ax.set_yticklabels(["In-dist.", "OOD"])
        cbar.set_label(_col_label(color_col))
    else:
        if is_ood_continuous:
            cmap = "magma"
        else:
            cmap = "cividis"
        vmin = float(np.nanpercentile(values, 1))
        vmax = float(np.nanpercentile(values, 99))
        if vmin == vmax:
            vmin -= 0.5
            vmax += 0.5
        sc = ax.scatter(
            valid_ga["umap_x"],
            valid_ga["umap_y"],
            c=values,
            s=config.ga_point_size,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=0.7,
            rasterized=True,
            linewidths=0,
            zorder=3,
        )
        plt.colorbar(sc, ax=ax, label=_col_label(color_col))

    _scatter_reference(ax, df, config)
    _scatter_selected(ax, df, config)

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(f"GA population in UTR embedding space: {_col_label(color_col)}")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()

    safe_col = color_col.replace("/", "_").replace(" ", "_")
    out_path = output_dir / f"umap_color_{safe_col}.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_final_selected(
    df: pd.DataFrame,
    output_dir: Path,
    config: UmapPlotConfig,
) -> Path:
    """
    Fig D: Background + all GA in light gray + selected candidates highlighted.
    Saves to output_dir/umap_selected.png.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    _scatter_background(ax, df, config)

    # All GA as small gray dots
    ga = df[df["dataset"] == "ga"]
    if len(ga) > 0:
        ax.scatter(
            ga["umap_x"],
            ga["umap_y"],
            c="lightblue",
            s=config.ga_point_size * 0.5,
            alpha=0.3,
            rasterized=True,
            linewidths=0,
            label="GA archive",
            zorder=2,
        )

    _scatter_reference(ax, df, config)
    _scatter_selected(ax, df, config)

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Final selected candidates in UTR embedding space")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()

    out_path = output_dir / "umap_selected.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def compute_generation_centroids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-generation centroids from GA rows.

    Returns DataFrame with columns: generation, centroid_x, centroid_y.
    Sorted by generation.
    """
    ga = df[df["dataset"] == "ga"].copy()
    centroids = (
        ga.groupby("generation")[["umap_x", "umap_y"]]
        .mean()
        .reset_index()
        .rename(columns={"umap_x": "centroid_x", "umap_y": "centroid_y"})
        .sort_values("generation")
    )
    return centroids


def plot_generation_trajectory(
    df: pd.DataFrame,
    centroids: pd.DataFrame,
    output_dir: Path,
    config: UmapPlotConfig,
) -> Path:
    """
    Centroid trajectory across generations, with optional variance ellipses.
    Saves to output_dir/umap_trajectory.png.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    _scatter_background(ax, df, config)

    # Light gray GA scatter
    ga = df[df["dataset"] == "ga"]
    if len(ga) > 0:
        ax.scatter(
            ga["umap_x"],
            ga["umap_y"],
            c="#D9D9D9",
            s=config.ga_point_size * 0.5,
            alpha=0.2,
            rasterized=True,
            linewidths=0,
        )

    # Variance ellipses (50th-percentile extent, axis-aligned)
    if config.show_variance_ellipse and len(centroids) > 0:
        ga_grp = ga.groupby("generation")
        for _, row in centroids.iterrows():
            gen = row["generation"]
            if gen not in ga_grp.groups:
                continue
            g = ga_grp.get_group(gen)
            sx = g["umap_x"].quantile(0.75) - g["umap_x"].quantile(0.25)
            sy = g["umap_y"].quantile(0.75) - g["umap_y"].quantile(0.25)
            ellipse = mpatches.Ellipse(
                (row["centroid_x"], row["centroid_y"]),
                width=sx,
                height=sy,
                linewidth=0.5,
                edgecolor="steelblue",
                facecolor="steelblue",
                alpha=0.08,
            )
            ax.add_patch(ellipse)

    # Centroid trajectory line with arrows
    if len(centroids) > 1:
        cx = centroids["centroid_x"].values
        cy = centroids["centroid_y"].values

        n_colors = len(cx)
        colors = cm.cividis(np.linspace(0, 1, n_colors))

        for i in range(len(cx) - 1):
            ax.annotate(
                "",
                xy=(cx[i + 1], cy[i + 1]),
                xytext=(cx[i], cy[i]),
                arrowprops=dict(
                    arrowstyle="->",
                    color=colors[i],
                    lw=1.2,
                ),
            )

        sc_traj = ax.scatter(
            cx,
            cy,
            c=centroids["generation"].values,
            s=20,
            cmap="cividis",
            zorder=8,
        )
        plt.colorbar(sc_traj, ax=ax, label="Generation (centroid)")

    _scatter_reference(ax, df, config)
    _scatter_selected(ax, df, config)

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("Generation centroid trajectory in UTR embedding space")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()

    out_path = output_dir / "umap_trajectory.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Log tee (mirrors ood.py pattern)
# ---------------------------------------------------------------------------

class _Tee:
    """Write to multiple streams simultaneously with immediate flushing."""
    def __init__(self, *files: Any) -> None:
        self.files = files

    def write(self, data: str) -> None:
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self) -> None:
        for f in self.files:
            f.flush()

    def isatty(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_umap_viz(
    archive_dir: Path,
    config: UmapAppConfig,
    output_dir: Path | None = None,
    rebuild_cache: bool = False,
) -> None:
    """
    Full UMAP visualization pipeline for a GA optimization run.

    Steps:
      1. Load OOD config (model + reference datasets + cache dirs)
      2. Load/compute reference dataset embeddings (reuse OOD cache)
      3. Fit PCA + UMAP on reference embeddings
      4. Load/compute archive embeddings
      5. Transform all embeddings to 2D
      6. Assemble DataFrame
      7. Generate all plots
      8. Save coords TSV + meta JSON

    Args:
        archive_dir: Path to optimization run directory (contains archive_*.npy)
        config: UMAP application configuration
        output_dir: Output directory (default: archive_dir/umap)
        rebuild_cache: If True, ignore existing embedding caches
    """
    # Resolve output directory
    if output_dir is None:
        if config.output_dir is not None:
            output_dir = config.output_dir
        else:
            output_dir = archive_dir / "umap"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set up log tee
    log_path = output_dir / "umap.log"
    log_file = open(log_path, "w")
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    tee = _Tee(original_stdout, log_file)
    sys.stdout = tee  # type: ignore[assignment]
    sys.stderr = tee  # type: ignore[assignment]

    def _restore_streams() -> None:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()

    atexit.register(_restore_streams)

    try:
        start_time = datetime.now(timezone.utc)
        print(f"=== UMAP Visualization ===")
        print(f"archive_dir : {archive_dir}")
        print(f"output_dir  : {output_dir}")
        print(f"started     : {start_time.isoformat()}")
        print(f"rebuild_cache: {rebuild_cache}")
        print()

        # 1. Load OOD config
        print(f"[1/9] Loading OOD config from {config.ood_config_path} ...")
        ood_config = load_ood_config(config.ood_config_path)
        ood_config.validate()

        # 2. Encoder: built on first use only.  With every embedding cache warm
        #    this command needs no model at all, which is what keeps `umap` off
        #    the vendored fork of the original authors' code, which is absent here.
        print(f"[2/9] Encoder backend={ood_config.model.backend} "
              f"(loaded lazily from {ood_config.model.model_path})")
        _encoder_cell: list[OodEncoderLike] = []

        def get_encoder() -> OodEncoderLike:
            if not _encoder_cell:
                print(f"  Loading encoder ({ood_config.model.backend}) ...")
                _encoder_cell.append(build_ood_encoder(ood_config.model))
            return _encoder_cell[0]

        # 3. Load/compute reference embeddings
        print("[3/9] Loading reference embeddings ...")
        ref_embs: dict[str, np.ndarray] = {}
        ref_seqs_by_label: dict[str, list[str]] = {}
        for ds in ood_config.reference_datasets:
            emb = load_or_compute_reference_embeddings(ds, get_encoder, ood_config, rebuild_cache)
            ref_embs[ds.label] = emb
            # Load sequence list for DataFrame (needed for build_plot_dataframe)
            seqs = load_reference_sequences(ds)
            ref_seqs_by_label[ds.label] = seqs

        # 4. Assemble fit embeddings
        print(f"[4/9] Assembling fit embeddings (fit_on={config.dim_reduce.fit_on}) ...")
        fit_on = config.dim_reduce.fit_on
        if fit_on == "pretrain_plus_supervised":
            parts = list(ref_embs.values())
            if len(parts) == 0:
                raise ValueError("No reference embeddings available for fitting.")
            fit_embeddings = np.concatenate(parts, axis=0)
        elif fit_on == "pretrain_only":
            label = "encoder_pretrain"
            if label not in ref_embs:
                raise ValueError(
                    f"fit_on='pretrain_only' but label '{label}' not in reference_datasets. "
                    "Check ood.toml [[reference_datasets]] entries."
                )
            fit_embeddings = ref_embs[label]
        elif fit_on == "supervised_only":
            label = "utrinsight_supervised_train"
            if label not in ref_embs:
                raise ValueError(
                    f"fit_on='supervised_only' but label '{label}' not in reference_datasets."
                )
            fit_embeddings = ref_embs[label]
        else:
            raise ValueError(f"Unknown fit_on value: '{fit_on}'")
        print(f"  fit_embeddings shape: {fit_embeddings.shape}")

        # 5. Fit PCA + UMAP
        print("[5/9] Fitting PCA + UMAP ...")
        pca, umap_model = fit_pca_umap(fit_embeddings, config.dim_reduce)

        if config.save_models:
            save_umap_models(
                pca,
                umap_model,
                output_dir / "models",
                identity=encoder_identity(ood_config.model),
            )

        # 6. Transform reference embeddings to 2D
        print("[6/9] Transforming reference embeddings ...")
        bg_coords_by_label: dict[str, np.ndarray] = {}
        for label, emb in ref_embs.items():
            print(f"  Transforming {label} (n={len(emb)}) ...")
            bg_coords_by_label[label] = transform_with_pca_umap(emb, pca, umap_model)

        # 7. Load archive sequences + embeddings + transform
        print("[7/9] Loading archive sequences and embeddings ...")
        archive_seqs, archive_F, archive_gen = load_archive_sequences(archive_dir)
        # archive_F contains only active objectives (similarity may be excluded when
        # used as a constraint).  archive_F_full always has all 4 columns in the
        # canonical order [translation, similarity, accessibility, looseness], so
        # use it when available to ensure correct column-to-objective mapping.
        _, _af, _, archive_F_full, _archive_G = load_archive(archive_dir)
        if archive_F_full is not None:
            archive_F = archive_F_full
            print("  Using archive_F_full (4-column) for objective mapping.")
        else:
            print("  WARNING: archive_F_full.npy not found; objective labels may be wrong "
                  "when similarity is used as a constraint.")
        print(f"  archive: n_seqs={len(archive_seqs)}, generations={archive_gen.min()}-{archive_gen.max()}")
        archive_emb = load_or_compute_archive_embeddings(
            archive_seqs, archive_dir, get_encoder, ood_config, rebuild_cache
        )
        print(f"  Transforming archive embeddings (n={len(archive_emb)}) ...")
        archive_coords = transform_with_pca_umap(archive_emb, pca, umap_model)

        # 8. Load reference sequence from run config
        reference_seq = load_reference_seq(archive_dir)
        reference_coords: np.ndarray | None = None
        if reference_seq is not None:
            print(f"  Reference seq: {reference_seq[:30]}... (len={len(reference_seq)})")
            ref_emb_single = load_or_compute_reference_seq_embedding(
                reference_seq, archive_dir, get_encoder, ood_config, rebuild_cache
            )
            reference_coords = transform_with_pca_umap(ref_emb_single, pca, umap_model)
        else:
            print("  WARNING: No reference_seq found in archive config.")

        # 9. Load optional OOD scores
        ood_scores_path = archive_dir / "ood" / "ood_scores.tsv"
        ood_df: pd.DataFrame | None = None
        if ood_scores_path.exists():
            print(f"  Merging OOD scores from {ood_scores_path}")
            ood_df = pd.read_csv(ood_scores_path, sep="\t")

        # 10. Load selected set
        selected_set = load_selected_set(archive_dir)
        print(f"  n_selected={len(selected_set)}")

        # 11. Build plot DataFrame
        print("[8/9] Building plot DataFrame ...")
        df = build_plot_dataframe(
            bg_seqs_by_label=ref_seqs_by_label,
            bg_coords_by_label=bg_coords_by_label,
            archive_seqs=archive_seqs,
            archive_coords=archive_coords,
            archive_F=archive_F,
            archive_gen=archive_gen,
            selected_set=selected_set,
            reference_seq=reference_seq,
            reference_coords=reference_coords,
            ood_df=ood_df,
        )
        print(f"  DataFrame shape: {df.shape}")

        # Save coordinates TSV: GA + reference rows only (background pretrain/supervised
        # rows are 500k+ and carry no meaningful metadata beyond UMAP coords).
        coords_path = output_dir / "umap_coords.tsv"
        df_save = df[df["dataset"].isin(["ga", "reference"])].copy()
        df_save.to_csv(coords_path, sep="\t", index=False)
        print(f"  Saved coords (ga+reference only, n={len(df_save)}) -> {coords_path}")

        # 12. Generate plots
        print("[9/9] Generating plots ...")

        p = plot_background_with_ga(df, output_dir, config.plot)
        print(f"  -> {p.name}")

        p = plot_generation_colored(df, output_dir, config.plot)
        print(f"  -> {p.name}")

        # Config-specified color columns
        for col in config.plot.color_columns:
            result = plot_colored_umap(df, col, output_dir, config.plot)
            if result is not None:
                print(f"  -> {result.name}")

        # Auto-generate plots for OOD score columns present in df
        # (populated from ood_scores.tsv merge or selected_candidates.tsv merge)
        ood_cols_in_df = [
            c for c in df.columns
            if any(c.startswith(pfx) for pfx in _OOD_PREFIXES)
            and c not in config.plot.color_columns
        ]
        if ood_cols_in_df:
            print(f"  Auto-plotting {len(ood_cols_in_df)} OOD score column(s) ...")
        for col in ood_cols_in_df:
            result = plot_colored_umap(df, col, output_dir, config.plot)
            if result is not None:
                print(f"  -> {result.name}")

        p = plot_final_selected(df, output_dir, config.plot)
        print(f"  -> {p.name}")

        if config.plot.show_centroid_trajectory or config.plot.show_variance_ellipse:
            centroids = compute_generation_centroids(df)
            p = plot_generation_trajectory(df, centroids, output_dir, config.plot)
            print(f"  -> {p.name}")
            centroids.to_csv(output_dir / "generation_centroids.tsv", sep="\t", index=False)

        # Save meta JSON
        end_time = datetime.now(timezone.utc)
        meta = {
            "archive_dir": str(archive_dir),
            "output_dir": str(output_dir),
            "ood_config_path": str(config.ood_config_path),
            "fit_on": config.dim_reduce.fit_on,
            "n_fit_points": int(len(fit_embeddings)),
            "umap_random_state": config.dim_reduce.umap_random_state,
            "umap_metric": config.dim_reduce.umap_metric,
            "umap_n_neighbors": config.dim_reduce.umap_n_neighbors,
            "umap_min_dist": config.dim_reduce.umap_min_dist,
            "use_pca": config.dim_reduce.use_pca,
            "n_pca_components": config.dim_reduce.n_pca_components if config.dim_reduce.use_pca else None,
            "n_archive_seqs": len(archive_seqs),
            "n_selected": len(selected_set),
            "has_reference_seq": reference_seq is not None,
            "started": start_time.isoformat(),
            "finished": end_time.isoformat(),
        }
        with open(output_dir / "umap_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        print()
        print(f"=== UMAP Visualization complete ===")
        print(f"Output: {output_dir}")
        print(f"Duration: {(end_time - start_time).total_seconds():.1f}s")

    finally:
        _restore_streams()
        atexit.unregister(_restore_streams)
