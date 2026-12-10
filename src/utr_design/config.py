# Configuration management for multi-objective optimization
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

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



@dataclass
class FixedMotif:
    """Fixed motif at a specific position in the sequence."""
    motif: str
    start: int | None = None
    start_from_3prime: int | None = None

    def __post_init__(self):
        """Normalize motif to RNA format (uppercase, T->U)."""
        self.motif = self.motif.upper().replace('T', 'U')

    def validate(self, utr_length: int) -> list[str]:
        """Validate fixed motif parameters. Returns list of error messages."""
        errors = []

        # Exactly one of start or start_from_3prime must be specified
        if self.start is None and self.start_from_3prime is None:
            errors.append("Fixed motif must specify either 'start' or 'start_from_3prime'")
        elif self.start is not None and self.start_from_3prime is not None:
            errors.append("Fixed motif cannot specify both 'start' and 'start_from_3prime'")

        # Validate motif sequence (after normalization, should be ACGU only)
        if not self.motif:
            errors.append("Fixed motif sequence cannot be empty")
        else:
            invalid_chars = set(self.motif) - set('ACGU')
            if invalid_chars:
                errors.append(f"Fixed motif contains invalid characters: {invalid_chars}")

        # Validate position
        if self.start is not None:
            if self.start < 0:
                errors.append(f"Fixed motif start must be >= 0, got {self.start}")
            if self.start + len(self.motif) > utr_length:
                errors.append(f"Fixed motif at start={self.start} with length {len(self.motif)} exceeds utr_length {utr_length}")

        if self.start_from_3prime is not None:
            if self.start_from_3prime < 0:
                errors.append(f"Fixed motif start_from_3prime must be >= 0, got {self.start_from_3prime}")
            # Convert to actual position to check bounds
            actual_start = utr_length - 1 - self.start_from_3prime
            if actual_start < 0:
                errors.append(f"Fixed motif start_from_3prime={self.start_from_3prime} exceeds sequence length {utr_length}")
            if actual_start + len(self.motif) > utr_length:
                errors.append(f"Fixed motif from 3' end at offset {self.start_from_3prime} with length {len(self.motif)} exceeds utr_length {utr_length}")

        return errors

    def get_start_position(self, utr_length: int) -> int:
        """
        Get the actual start position (0-based) in the sequence.

        Args:
            utr_length: Total length of the UTR sequence

        Returns:
            0-based start position
        """
        if self.start is not None:
            return self.start
        elif self.start_from_3prime is not None:
            return utr_length - 1 - self.start_from_3prime
        else:
            raise ValueError("Fixed motif must have either start or start_from_3prime")

    def get_range(self, utr_length: int) -> tuple[int, int]:
        """
        Get the range [start, end) that this motif occupies.

        Args:
            utr_length: Total length of the UTR sequence

        Returns:
            Tuple of (start, end) where end is exclusive
        """
        start_pos = self.get_start_position(utr_length)
        return (start_pos, start_pos + len(self.motif))


@dataclass
class SequenceConstraints:
    utr_length: int
    fixed_suffix: str = ""
    fixed_motifs: tuple[FixedMotif, ...] = ()
    forbidden_motifs: tuple[str, ...] = ("AUG",)
    gc_min: float = 0.25
    gc_max: float = 0.75
    max_homopolymer_run: int = 5

    def __post_init__(self):
        """Normalize sequences to RNA format (uppercase, T->U)."""
        # Normalize fixed_suffix
        if self.fixed_suffix:
            self.fixed_suffix = self.fixed_suffix.upper().replace('T', 'U')

        # Normalize forbidden_motifs
        if self.forbidden_motifs:
            self.forbidden_motifs = tuple(m.upper().replace('T', 'U') for m in self.forbidden_motifs)

    def fixed_positions(self) -> frozenset[int]:
        """1-based UTR positions pinned by a fixed motif or the fixed suffix.

        Reuses :meth:`FixedMotif.get_range` so there is one source of truth for
        motif placement.
        """
        positions: set[int] = set()
        for motif in self.fixed_motifs:
            try:
                start, end = motif.get_range(self.utr_length)
            except ValueError:
                # Invalid motif; already reported by validate().
                continue
            positions.update(range(start + 1, min(end, self.utr_length) + 1))
        if self.fixed_suffix:
            suffix_start = self.utr_length - len(self.fixed_suffix)
            positions.update(range(suffix_start + 1, self.utr_length + 1))
        return frozenset(positions)

    def validate(self) -> list[str]:
        """Validate constraint parameters. Returns list of error messages."""
        errors = []

        if self.utr_length <= 0:
            errors.append(f"utr_length must be positive, got {self.utr_length}")

        if not 0.0 <= self.gc_min <= 1.0:
            errors.append(f"gc_min must be in [0, 1], got {self.gc_min}")

        if not 0.0 <= self.gc_max <= 1.0:
            errors.append(f"gc_max must be in [0, 1], got {self.gc_max}")

        if self.gc_min >= self.gc_max:
            errors.append(f"gc_min ({self.gc_min}) must be < gc_max ({self.gc_max})")

        if self.max_homopolymer_run < 1:
            errors.append(f"max_homopolymer_run must be >= 1, got {self.max_homopolymer_run}")

        # Validate fixed_suffix (after normalization, should be ACGU only)
        if self.fixed_suffix:
            invalid_chars = set(self.fixed_suffix) - set('ACGU')
            if invalid_chars:
                errors.append(f"fixed_suffix contains invalid characters: {invalid_chars}")

        if len(self.fixed_suffix) >= self.utr_length:
            errors.append(f"fixed_suffix length ({len(self.fixed_suffix)}) must be < utr_length ({self.utr_length})")

        # Validate each fixed motif
        for i, motif in enumerate(self.fixed_motifs):
            motif_errors = motif.validate(self.utr_length)
            for err in motif_errors:
                errors.append(f"Fixed motif {i}: {err}")

        # Check for overlaps between fixed_motifs
        if len(self.fixed_motifs) > 1:
            ranges = []
            for i, motif in enumerate(self.fixed_motifs):
                try:
                    start, end = motif.get_range(self.utr_length)
                    ranges.append((i, start, end))
                except ValueError:
                    # Skip if motif is invalid (already caught above)
                    continue

            # Check pairwise overlaps
            for i in range(len(ranges)):
                for j in range(i + 1, len(ranges)):
                    idx_i, start_i, end_i = ranges[i]
                    idx_j, start_j, end_j = ranges[j]
                    # Check if ranges overlap: [start_i, end_i) and [start_j, end_j)
                    if not (end_i <= start_j or end_j <= start_i):
                        errors.append(
                            f"Fixed motif {idx_i} (positions {start_i}-{end_i-1}) overlaps with "
                            f"fixed motif {idx_j} (positions {start_j}-{end_j-1})"
                        )

        # Check for overlap between fixed_motifs and fixed_suffix
        if self.fixed_suffix and self.fixed_motifs:
            suffix_start = self.utr_length - len(self.fixed_suffix)
            suffix_end = self.utr_length

            for i, motif in enumerate(self.fixed_motifs):
                try:
                    motif_start, motif_end = motif.get_range(self.utr_length)
                    # Check overlap with suffix range
                    if not (motif_end <= suffix_start or suffix_end <= motif_start):
                        errors.append(
                            f"Fixed motif {i} (positions {motif_start}-{motif_end-1}) overlaps with "
                            f"fixed_suffix (positions {suffix_start}-{suffix_end-1})"
                        )
                except ValueError:
                    # Skip if motif is invalid
                    continue

        return errors


@dataclass
class ObjectiveConfig:
    maximize_translation_score: bool = True
    maximize_similarity: bool = True
    maximize_accessibility: bool = True
    maximize_structure_looseness: bool = True
    local_window_size: int = 30
    accessibility_window_size: int = 30

    # CDS sequence for context-aware accessibility calculation
    cds_seq: str = ""  # Optional CDS sequence to append after UTR

    # RNAplfold parameters (matching compute_rna_accessibility.py)
    rnaplfold_window: int = 120      # -W: folding window size
    rnaplfold_max_span: int = 120    # -L: maximum base pair span
    rnaplfold_max_unpaired: int = 30 # -u: maximum unpaired region length
    accessibility_window_up: int = 15    # Nucleotides upstream of start codon
    accessibility_window_down: int = 15  # Nucleotides downstream of start codon

    def __post_init__(self):
        """Normalize CDS sequence to RNA format (uppercase, T->U)."""
        if self.cds_seq:
            self.cds_seq = self.cds_seq.upper().replace('T', 'U')

    def validate(self, utr_length: int) -> list[str]:
        """Validate objective parameters. Returns list of error messages."""
        errors = []

        if self.local_window_size <= 0:
            errors.append(f"local_window_size must be positive, got {self.local_window_size}")

        if self.accessibility_window_size <= 0:
            errors.append(f"accessibility_window_size must be positive, got {self.accessibility_window_size}")

        if self.local_window_size > utr_length:
            errors.append(f"local_window_size ({self.local_window_size}) must be <= utr_length ({utr_length})")

        if self.accessibility_window_size > utr_length:
            errors.append(f"accessibility_window_size ({self.accessibility_window_size}) must be <= utr_length ({utr_length})")

        # Validate CDS sequence if provided
        if self.cds_seq:
            invalid_chars = set(self.cds_seq.upper()) - set('ACGU')
            if invalid_chars:
                errors.append(f"cds_seq contains invalid characters: {invalid_chars}")

        # Validate RNAplfold parameters
        if self.rnaplfold_window <= 0:
            errors.append(f"rnaplfold_window must be positive, got {self.rnaplfold_window}")

        if self.rnaplfold_max_span <= 0:
            errors.append(f"rnaplfold_max_span must be positive, got {self.rnaplfold_max_span}")

        if self.rnaplfold_max_unpaired <= 0:
            errors.append(f"rnaplfold_max_unpaired must be positive, got {self.rnaplfold_max_unpaired}")

        if self.accessibility_window_up < 0:
            errors.append(f"accessibility_window_up must be >= 0, got {self.accessibility_window_up}")

        if self.accessibility_window_down < 0:
            errors.append(f"accessibility_window_down must be >= 0, got {self.accessibility_window_down}")

        return errors


@dataclass
class OptimizationConfig:
    population_size: int = 128
    n_generations: int = 100
    seed: int = 42
    sampling_random_fraction: float = 1.0
    crossover_prob: float = 0.9
    mutation_prob_per_base: float = 0.03
    archive_start_generation: int = 60
    archive_collect_every: int = 1
    deduplication: bool = True

    # Improved operator settings (inspired by optimize_utr_ga.py)
    crossover_mode: str = "adaptive"  # "single", "two_point", "uniform", "adaptive"
    mutation_adaptive: bool = True    # Use adaptive mutation rate
    mutation_base_rate: float = 0.05  # Base rate for adaptive mutation (will decrease to 50% by final generation)

    # Two-stage optimization mode
    mode: str = "single_stage"  # "single_stage" or "two_stage"
    phase1_objectives: str = "te_similarity"  # "te_only" or "te_similarity" (only for two_stage mode)
    phase1_generations: int = 40
    phase2_generations: int = 120
    phase1_population_size: int = 256
    phase2_population_size: int = 256
    phase2_random_injection_ratio: float = 0.2

    def validate(self) -> list[str]:
        """Validate optimization parameters. Returns list of error messages."""
        errors = []

        if self.population_size < 2:
            errors.append(f"population_size must be >= 2, got {self.population_size}")

        if self.n_generations < 1:
            errors.append(f"n_generations must be >= 1, got {self.n_generations}")

        if not 0.0 <= self.sampling_random_fraction <= 1.0:
            errors.append(f"sampling_random_fraction must be in [0, 1], got {self.sampling_random_fraction}")

        if not 0.0 <= self.crossover_prob <= 1.0:
            errors.append(f"crossover_prob must be in [0, 1], got {self.crossover_prob}")

        if not 0.0 <= self.mutation_prob_per_base <= 1.0:
            errors.append(f"mutation_prob_per_base must be in [0, 1], got {self.mutation_prob_per_base}")

        if self.archive_start_generation < 0:
            errors.append(f"archive_start_generation must be >= 0, got {self.archive_start_generation}")

        if self.archive_start_generation > self.n_generations:
            errors.append(f"archive_start_generation ({self.archive_start_generation}) must be <= n_generations ({self.n_generations})")

        if self.archive_collect_every < 1:
            errors.append(f"archive_collect_every must be >= 1, got {self.archive_collect_every}")

        # Validate improved operator settings
        valid_crossover_modes = ["single", "two_point", "uniform", "adaptive"]
        if self.crossover_mode not in valid_crossover_modes:
            errors.append(f"crossover_mode must be one of {valid_crossover_modes}, got '{self.crossover_mode}'")

        if not 0.0 <= self.mutation_base_rate <= 1.0:
            errors.append(f"mutation_base_rate must be in [0, 1], got {self.mutation_base_rate}")

        # Validate two-stage optimization settings
        valid_modes = ["single_stage", "two_stage"]
        if self.mode not in valid_modes:
            errors.append(f"mode must be one of {valid_modes}, got '{self.mode}'")

        valid_phase1_objectives = ["te_only", "te_similarity"]
        if self.phase1_objectives not in valid_phase1_objectives:
            errors.append(f"phase1_objectives must be one of {valid_phase1_objectives}, got '{self.phase1_objectives}'")

        if self.phase1_generations < 1:
            errors.append(f"phase1_generations must be >= 1, got {self.phase1_generations}")

        if self.phase2_generations < 1:
            errors.append(f"phase2_generations must be >= 1, got {self.phase2_generations}")

        if self.phase1_population_size < 2:
            errors.append(f"phase1_population_size must be >= 2, got {self.phase1_population_size}")

        if self.phase2_population_size < 2:
            errors.append(f"phase2_population_size must be >= 2, got {self.phase2_population_size}")

        if not 0.0 <= self.phase2_random_injection_ratio <= 1.0:
            errors.append(f"phase2_random_injection_ratio must be in [0, 1], got {self.phase2_random_injection_ratio}")

        return errors


@dataclass
class SimilarityConfig:
    reference_utrs_fasta: Path | None = None
    reference_seq: str = ""  # Direct reference sequence (alternative to FASTA file)
    mode: str = "max_identity"
    target_band_min: float | None = None
    target_band_max: float | None = None
    # Constraint mode: use similarity as a hard constraint instead of an objective
    as_constraint: bool = False   # If True, similarity is excluded from F and added to G
    constraint_min: float = 0.8   # Minimum similarity for feasibility (G = constraint_min - sim <= 0)

    def __post_init__(self):
        """Normalize reference sequence to RNA format (uppercase, T->U)."""
        if self.reference_seq:
            self.reference_seq = self.reference_seq.upper().replace('T', 'U')

    def validate(self) -> list[str]:
        """Validate similarity parameters. Returns list of error messages."""
        errors = []

        valid_modes = ["max_identity", "mean_topk_identity"]
        if self.mode not in valid_modes:
            errors.append(f"mode must be one of {valid_modes}, got '{self.mode}'")

        if self.target_band_min is not None:
            if not 0.0 <= self.target_band_min <= 1.0:
                errors.append(f"target_band_min must be in [0, 1], got {self.target_band_min}")

        if self.target_band_max is not None:
            if not 0.0 <= self.target_band_max <= 1.0:
                errors.append(f"target_band_max must be in [0, 1], got {self.target_band_max}")

        if self.target_band_min is not None and self.target_band_max is not None:
            if self.target_band_min >= self.target_band_max:
                errors.append(f"target_band_min ({self.target_band_min}) must be < target_band_max ({self.target_band_max})")

        if not 0.0 <= self.constraint_min <= 1.0:
            errors.append(f"constraint_min must be in [0, 1], got {self.constraint_min}")

        return errors


@dataclass
class IOConfig:
    output_dir: Path
    run_name: str = "multiobj_run"
    add_timestamp: bool = True  # Automatically append timestamp to run_name
    log_file: str = "optimization.log"  # Log file name for real-time progress
    debug: bool = False  # Enable performance profiling and detailed logging


@dataclass
class OodConstraintConfig:
    """Configuration for OOD-based constraint during GA optimization."""
    enabled: bool = False
    ood_config_path: Path | None = None
    reference_dataset_label: str = "utrinsight_supervised_train"
    threshold_percentile: str = "p99"  # p90 / p95 / p99

    def validate(self) -> list[str]:
        errors = []
        if self.enabled:
            if self.ood_config_path is None:
                errors.append(
                    "ood_constraint.ood_config_path is required when ood_constraint.enabled = true"
                )
            elif not self.ood_config_path.exists():
                errors.append(
                    f"ood_constraint.ood_config_path not found: {self.ood_config_path}"
                )
            if self.threshold_percentile not in ("p90", "p95", "p99"):
                errors.append(
                    f"ood_constraint.threshold_percentile must be one of p90/p95/p99, "
                    f"got '{self.threshold_percentile}'"
                )
        return errors


# ---------------------------------------------------------------------------
# MRL distribution percentiles from GSE114002 combined training dataset
# (Random 50 nt + Variable length 25–100 nt, N=432,563)
# Source: docs/dataset/gse114002_rl_distribution.md
# ---------------------------------------------------------------------------
MRL_PERCENTILES: dict[str, float] = {
    "p50": 6.42,
    "p75": 7.63,
    "p90": 8.08,
    "p95": 8.28,
    "p99": 8.93,
}


@dataclass
class MrlConstraintConfig:
    """Constraint to keep predicted MRL within the training data distribution.

    Translation scores (predicted MRL) are already computed each generation,
    so this constraint adds no extra model call.

    Modes:
      "upper" : MRL ≤ threshold  — stay within training distribution
      "lower" : MRL ≥ threshold  — require minimum translation efficiency
      "range" : lower ≤ MRL ≤ upper — both bounds simultaneously

    Threshold specification (for each bound, specify exactly one):
      *_value      : absolute MRL value  (e.g. upper_value = 10.0)
      *_percentile : percentile key from the GSE114002 combined dataset
                     (p50=6.42 / p75=7.63 / p90=8.08 / p95=8.28 / p99=8.93)
    """
    enabled: bool = False
    # "upper" | "lower" | "range"
    mode: str = "upper"

    # Upper bound — specify value OR percentile, not both
    upper_value: float | None = None
    upper_percentile: str | None = None  # p50 | p75 | p90 | p95 | p99

    # Lower bound (for "lower" and "range" modes) — specify value OR percentile
    lower_value: float | None = None
    lower_percentile: str | None = None  # p50 | p75 | p90 | p95 | p99

    def resolve_upper(self) -> float:
        """Return the effective upper threshold as a float."""
        if self.upper_value is not None:
            return self.upper_value
        if self.upper_percentile is not None:
            return MRL_PERCENTILES[self.upper_percentile]
        raise ValueError(
            "mrl_constraint: upper_value or upper_percentile must be set "
            "when mode is 'upper' or 'range'"
        )

    def resolve_lower(self) -> float:
        """Return the effective lower threshold as a float."""
        if self.lower_value is not None:
            return self.lower_value
        if self.lower_percentile is not None:
            return MRL_PERCENTILES[self.lower_percentile]
        raise ValueError(
            "mrl_constraint: lower_value or lower_percentile must be set "
            "when mode is 'lower' or 'range'"
        )

    def validate(self) -> list[str]:
        errors = []
        if not self.enabled:
            return errors
        if self.mode not in ("upper", "lower", "range"):
            errors.append(
                f"mrl_constraint.mode must be 'upper', 'lower', or 'range', "
                f"got '{self.mode}'"
            )
        if self.mode in ("upper", "range"):
            n = sum(x is not None for x in [self.upper_value, self.upper_percentile])
            if n == 0:
                errors.append(
                    "mrl_constraint: upper_value or upper_percentile is required "
                    "for mode='upper' or 'range'"
                )
            elif n == 2:
                errors.append(
                    "mrl_constraint: set only one of upper_value or upper_percentile"
                )
            if (self.upper_percentile is not None
                    and self.upper_percentile not in MRL_PERCENTILES):
                errors.append(
                    f"mrl_constraint.upper_percentile must be one of "
                    f"{list(MRL_PERCENTILES)}, got '{self.upper_percentile}'"
                )
        if self.mode in ("lower", "range"):
            n = sum(x is not None for x in [self.lower_value, self.lower_percentile])
            if n == 0:
                errors.append(
                    "mrl_constraint: lower_value or lower_percentile is required "
                    "for mode='lower' or 'range'"
                )
            elif n == 2:
                errors.append(
                    "mrl_constraint: set only one of lower_value or lower_percentile"
                )
            if (self.lower_percentile is not None
                    and self.lower_percentile not in MRL_PERCENTILES):
                errors.append(
                    f"mrl_constraint.lower_percentile must be one of "
                    f"{list(MRL_PERCENTILES)}, got '{self.lower_percentile}'"
                )
        return errors


@dataclass
class EmbeddingDistanceConfig:
    """Configuration for UTR-Insight embedding distance constraint/objective."""
    enabled: bool = False
    # Reference sequence for distance computation.
    # If empty, falls back to similarity.reference_seq at runtime.
    reference_seq: str = ""
    # "cosine" (default) or "euclidean"
    distance_metric: str = "cosine"
    # True  → hard constraint: distance <= constraint_max required (G = dist - constraint_max)
    # False → soft objective:  minimize distance (added to F)
    as_constraint: bool = True
    # Maximum allowed distance when as_constraint = true
    constraint_max: float = 0.5

    def __post_init__(self):
        if self.reference_seq:
            self.reference_seq = self.reference_seq.upper().replace('T', 'U')

    def validate(self) -> list[str]:
        errors = []
        if not self.enabled:
            return errors
        if self.distance_metric not in ("cosine", "euclidean"):
            errors.append(
                f"embedding_distance.distance_metric must be 'cosine' or 'euclidean', "
                f"got '{self.distance_metric}'"
            )
        if not 0.0 <= self.constraint_max <= 2.0:
            errors.append(
                f"embedding_distance.constraint_max must be in [0, 2], got {self.constraint_max}"
            )
        return errors


@dataclass
class SimilarityConstraintEmbeddingConfig:
    """Sub-config for embedding-based similarity constraint."""
    # Which embedding extractor to use: "ood" (OodEncoder) or "ga" (UTRInsightAdapter)
    source: str = "ood"
    # Pooling strategy: only "mean" is supported now (matches OodEncoder behaviour)
    pooling: str = "mean"
    cache: bool = True

    def validate(self) -> list[str]:
        errors = []
        if self.source not in ("ood", "ga"):
            errors.append(
                f"similarity_constraint.embedding.source must be 'ood' or 'ga', "
                f"got '{self.source}'"
            )
        if self.pooling not in ("mean",):
            errors.append(
                f"similarity_constraint.embedding.pooling must be 'mean', "
                f"got '{self.pooling}'"
            )
        return errors


@dataclass
class SimilarityConstraintAccessibilityConfig:
    """Sub-config for accessibility-based similarity constraint."""
    # "full" – entire UTR; "aug_window" – region around the AUG start site
    region: str = "aug_window"
    # Distance aggregation across profile positions: "mae" or "mse"
    profile_mode: str = "mae"
    cache: bool = True

    def validate(self) -> list[str]:
        errors = []
        if self.region not in ("full", "aug_window"):
            errors.append(
                f"similarity_constraint.accessibility.region must be "
                f"'full' or 'aug_window', got '{self.region}'"
            )
        if self.profile_mode not in ("mae", "mse"):
            errors.append(
                f"similarity_constraint.accessibility.profile_mode must be "
                f"'mae' or 'mse', got '{self.profile_mode}'"
            )
        return errors


@dataclass
class SimilarityConstraintConfig:
    """Unified similarity constraint using embedding or accessibility features.

    Supports three feature types:
      - "identity"      : position-aligned character identity (no sub-config needed)
      - "embedding"     : ESM2 mean-pooled encoder vectors
      - "accessibility" : per-position unpaired probability profiles

    Distance convention: all distances are "smaller = more similar".

    Constraint modes:
      - "near" : candidate must be within *threshold* of ≥1 reference
                 violation = max(0, distance - threshold)
      - "far"  : candidate must be at least *threshold* from all refs
                 violation = max(0, threshold - distance)
    """
    enabled: bool = False
    # "identity" | "embedding" | "accessibility"
    feature_type: str = "embedding"
    # "cosine" | "euclidean"  (used only for embedding; ignored for identity)
    distance_metric: str = "cosine"
    # "near"  - distance <= threshold (stay close to the reference)
    # "far"   - distance >= threshold (stay away from the reference)
    constraint_mode: str = "near"
    threshold: float = 0.2
    # How to reduce (N, M) distance matrix → (N,): only "min" is supported
    aggregation: str = "min"
    # Optional FASTA override for reference sequences.
    # When None, falls back to similarity.reference_utrs_fasta at runtime.
    reference_fasta: Path | None = None

    embedding: SimilarityConstraintEmbeddingConfig = field(
        default_factory=SimilarityConstraintEmbeddingConfig
    )
    accessibility: SimilarityConstraintAccessibilityConfig = field(
        default_factory=SimilarityConstraintAccessibilityConfig
    )

    def validate(self) -> list[str]:
        errors = []
        if not self.enabled:
            return errors
        if self.feature_type not in ("identity", "embedding", "accessibility"):
            errors.append(
                f"similarity_constraint.feature_type must be "
                f"'identity', 'embedding', or 'accessibility', "
                f"got '{self.feature_type}'"
            )
        if self.distance_metric not in ("cosine", "euclidean"):
            errors.append(
                f"similarity_constraint.distance_metric must be "
                f"'cosine' or 'euclidean', got '{self.distance_metric}'"
            )
        if self.constraint_mode not in ("near", "far"):
            errors.append(
                f"similarity_constraint.constraint_mode must be "
                f"'near' or 'far', got '{self.constraint_mode}'"
            )
        if self.aggregation != "min":
            errors.append(
                f"similarity_constraint.aggregation must be 'min', "
                f"got '{self.aggregation}'"
            )
        if self.reference_fasta is not None and not self.reference_fasta.exists():
            errors.append(
                f"similarity_constraint.reference_fasta not found: "
                f"{self.reference_fasta}"
            )
        if self.feature_type == "embedding":
            errors.extend(self.embedding.validate())
        if self.feature_type == "accessibility":
            errors.extend(self.accessibility.validate())
        return errors



@dataclass
class SplicingFilterConfig:
    """Disabled placeholder for a splicing risk filter.

    None of the nineteen published conditions names a profile, so the filter is
    off in every run reproduced here and the repair operator receives an empty
    forbidden-ALT map.  The section is kept so that the repair operator reads the
    same field it reads in the runs being reproduced; naming a profile is an error
    rather than a silently ignored setting, because the risk profiles and the
    splice-site scoring behind them are not part of this package.
    """
    profile: str = ""
    gain_threshold: float = 0.10

    @property
    def enabled(self) -> bool:
        return bool(self.profile)

    def validate(self) -> list[str]:
        if self.enabled:
            return [
                f"splicing_filter.profile={self.profile!r}: the splicing risk "
                f"filter is not part of this package. Remove the "
                f"[splicing_filter] section."
            ]
        return []

    def resolve_forbidden_alts(self) -> dict[int, frozenset[str]]:
        """0-based sequence index -> bases forbidden there. Always empty here."""
        return {}


@dataclass
class AppConfig:
    constraints: SequenceConstraints
    objectives: ObjectiveConfig
    optimization: OptimizationConfig
    similarity: SimilarityConfig
    io: IOConfig
    ood_constraint: OodConstraintConfig = field(default_factory=OodConstraintConfig)
    embedding_distance: EmbeddingDistanceConfig = field(default_factory=EmbeddingDistanceConfig)
    similarity_constraint: SimilarityConstraintConfig = field(default_factory=SimilarityConstraintConfig)
    mrl_constraint: MrlConstraintConfig = field(default_factory=MrlConstraintConfig)
    splicing_filter: SplicingFilterConfig = field(default_factory=SplicingFilterConfig)

    @property
    def variable_length(self) -> int:
        return self.constraints.utr_length - len(self.constraints.fixed_suffix)

    def validate(self) -> None:
        """
        Validate all configuration parameters.

        Raises:
            ValueError: If any parameter is invalid
        """
        all_errors = []

        # Validate each section
        all_errors.extend(self.constraints.validate())
        all_errors.extend(self.objectives.validate(self.constraints.utr_length))
        all_errors.extend(self.optimization.validate())
        all_errors.extend(self.similarity.validate())
        all_errors.extend(self.ood_constraint.validate())
        all_errors.extend(self.embedding_distance.validate())
        all_errors.extend(self.similarity_constraint.validate())
        all_errors.extend(self.mrl_constraint.validate())

        all_errors.extend(self.splicing_filter.validate())

        # Cross-section warnings (non-fatal)
        import warnings

        if all_errors:
            error_msg = "Configuration validation failed:\n" + "\n".join(f"  - {err}" for err in all_errors)
            raise ValueError(error_msg)


def load_config(toml_path: Path) -> AppConfig:
    """
    Load configuration from TOML file.

    Args:
        toml_path: Path to TOML configuration file

    Returns:
        AppConfig instance

    Raises:
        FileNotFoundError: If config file does not exist
        ValueError: If config is invalid
    """
    if not toml_path.exists():
        raise FileNotFoundError(f"Config file not found: {toml_path}")

    with open(toml_path, 'rb') as f:
        data = tomllib.load(f)

    # The translation-efficiency objective ("tie") belongs to a separate line of
    # work and no published condition uses it, so it is not part of this package.
    # A config that names it is rejected rather than silently stripped.
    if 'tie' in data or data.get('objectives', {}).get('maximize_tie_score'):
        raise ValueError(
            "this config names the 'tie' objective, which is not part of the "
            "publication package: it needs a model from a separate project that "
            "is not published here. None of the nineteen reproduced conditions "
            "uses it."
        )

    # Parse constraints
    constraints_data = data.get('constraints', {})

    # Parse fixed_motifs from TOML [[fixed_motifs]] array
    fixed_motifs_list = []
    for motif_data in data.get('fixed_motifs', []):
        fixed_motif = FixedMotif(
            motif=motif_data['motif'],
            start=motif_data.get('start'),
            start_from_3prime=motif_data.get('start_from_3prime'),
        )
        fixed_motifs_list.append(fixed_motif)

    constraints = SequenceConstraints(
        utr_length=constraints_data['utr_length'],
        fixed_suffix=constraints_data.get('fixed_suffix', ''),
        fixed_motifs=tuple(fixed_motifs_list),
        forbidden_motifs=tuple(constraints_data.get('forbidden_motifs', ['AUG'])),
        gc_min=constraints_data.get('gc_min', 0.25),
        gc_max=constraints_data.get('gc_max', 0.75),
        max_homopolymer_run=constraints_data.get('max_homopolymer_run', 5),
    )

    # Parse objectives
    objectives_data = data.get('objectives', {})
    objectives = ObjectiveConfig(
        maximize_translation_score=objectives_data.get('maximize_translation_score', True),
        maximize_similarity=objectives_data.get('maximize_similarity', True),
        maximize_accessibility=objectives_data.get('maximize_accessibility', True),
        maximize_structure_looseness=objectives_data.get('maximize_structure_looseness', True),
        local_window_size=objectives_data.get('local_window_size', 30),
        accessibility_window_size=objectives_data.get('accessibility_window_size', 30),
        cds_seq=objectives_data.get('cds_seq', ''),
        rnaplfold_window=objectives_data.get('rnaplfold_window', 120),
        rnaplfold_max_span=objectives_data.get('rnaplfold_max_span', 120),
        rnaplfold_max_unpaired=objectives_data.get('rnaplfold_max_unpaired', 30),
        accessibility_window_up=objectives_data.get('accessibility_window_up', 15),
        accessibility_window_down=objectives_data.get('accessibility_window_down', 15),
    )

    # Parse optimization
    optimization_data = data.get('optimization', {})
    optimization = OptimizationConfig(
        population_size=optimization_data.get('population_size', 128),
        n_generations=optimization_data.get('n_generations', 100),
        seed=optimization_data.get('seed', 42),
        sampling_random_fraction=optimization_data.get('sampling_random_fraction', 1.0),
        crossover_prob=optimization_data.get('crossover_prob', 0.9),
        mutation_prob_per_base=optimization_data.get('mutation_prob_per_base', 0.03),
        archive_start_generation=optimization_data.get('archive_start_generation', 60),
        archive_collect_every=optimization_data.get('archive_collect_every', 1),
        deduplication=optimization_data.get('deduplication', True),
        crossover_mode=optimization_data.get('crossover_mode', 'adaptive'),
        mutation_adaptive=optimization_data.get('mutation_adaptive', True),
        mutation_base_rate=optimization_data.get('mutation_base_rate', 0.05),
        mode=optimization_data.get('mode', 'single_stage'),
        phase1_objectives=optimization_data.get('phase1_objectives', 'te_similarity'),
        phase1_generations=optimization_data.get('phase1_generations', 40),
        phase2_generations=optimization_data.get('phase2_generations', 120),
        phase1_population_size=optimization_data.get('phase1_population_size', 256),
        phase2_population_size=optimization_data.get('phase2_population_size', 256),
        phase2_random_injection_ratio=optimization_data.get('phase2_random_injection_ratio', 0.2),
    )

    # Parse similarity
    similarity_data = data.get('similarity', {})
    reference_fasta = similarity_data.get('reference_utrs_fasta')
    similarity = SimilarityConfig(
        reference_utrs_fasta=Path(reference_fasta) if reference_fasta else None,
        reference_seq=similarity_data.get('reference_seq', ''),
        mode=similarity_data.get('mode', 'max_identity'),
        target_band_min=similarity_data.get('target_band_min', 0.70),
        target_band_max=similarity_data.get('target_band_max', 0.90),
        as_constraint=similarity_data.get('as_constraint', False),
        constraint_min=similarity_data.get('constraint_min', 0.8),
    )

    # Parse I/O
    io_data = data.get('io', {})
    io = IOConfig(
        output_dir=Path(io_data.get('output_dir', 'runs')),
        run_name=io_data.get('run_name', 'utr_multiopt'),
        add_timestamp=io_data.get('add_timestamp', True),
        log_file=io_data.get('log_file', 'optimization.log'),
    )

    # Parse OOD constraint (optional; disabled by default)
    ood_c_data = data.get('ood_constraint', {})
    ood_constraint = OodConstraintConfig(
        enabled=ood_c_data.get('enabled', False),
        ood_config_path=Path(ood_c_data['ood_config_path']) if ood_c_data.get('ood_config_path') else None,
        reference_dataset_label=ood_c_data.get('reference_dataset_label', 'utrinsight_supervised_train'),
        threshold_percentile=ood_c_data.get('threshold_percentile', 'p99'),
    )

    # Parse embedding distance constraint/objective (optional; disabled by default)
    emb_data = data.get('embedding_distance', {})
    embedding_distance = EmbeddingDistanceConfig(
        enabled=emb_data.get('enabled', False),
        reference_seq=emb_data.get('reference_seq', ''),
        distance_metric=emb_data.get('distance_metric', 'cosine'),
        as_constraint=emb_data.get('as_constraint', True),
        constraint_max=emb_data.get('constraint_max', 0.5),
    )

    # Parse unified similarity constraint (optional; disabled by default)
    sc_data = data.get('similarity_constraint', {})
    sc_emb_data = sc_data.get('embedding', {})
    sc_acc_data = sc_data.get('accessibility', {})
    sc_ref_fasta = sc_data.get('reference_fasta')
    similarity_constraint = SimilarityConstraintConfig(
        enabled=sc_data.get('enabled', False),
        feature_type=sc_data.get('feature_type', 'embedding'),
        distance_metric=sc_data.get('distance_metric', 'cosine'),
        constraint_mode=sc_data.get('constraint_mode', 'max_distance'),
        threshold=sc_data.get('threshold', 0.2),
        aggregation=sc_data.get('aggregation', 'min'),
        reference_fasta=Path(sc_ref_fasta) if sc_ref_fasta else None,
        embedding=SimilarityConstraintEmbeddingConfig(
            source=sc_emb_data.get('source', 'ood'),
            pooling=sc_emb_data.get('pooling', 'mean'),
            cache=sc_emb_data.get('cache', True),
        ),
        accessibility=SimilarityConstraintAccessibilityConfig(
            region=sc_acc_data.get('region', 'aug_window'),
            profile_mode=sc_acc_data.get('profile_mode', 'mae'),
            cache=sc_acc_data.get('cache', True),
        ),
    )

    # Parse MRL constraint (optional; disabled by default)
    mrl_data = data.get('mrl_constraint', {})
    mrl_constraint = MrlConstraintConfig(
        enabled=mrl_data.get('enabled', False),
        mode=mrl_data.get('mode', 'upper'),
        upper_value=mrl_data.get('upper_value'),
        upper_percentile=mrl_data.get('upper_percentile'),
        lower_value=mrl_data.get('lower_value'),
        lower_percentile=mrl_data.get('lower_percentile'),
    )


    # Parse splicing risk filter (optional; disabled when no profile is named)
    splicing_data = data.get('splicing_filter', {})
    splicing_filter = SplicingFilterConfig(
        profile=splicing_data.get('profile', ''),
        gain_threshold=splicing_data.get('gain_threshold', 0.10),
    )

    config = AppConfig(
        constraints=constraints,
        objectives=objectives,
        optimization=optimization,
        similarity=similarity,
        io=io,
        ood_constraint=ood_constraint,
        embedding_distance=embedding_distance,
        similarity_constraint=similarity_constraint,
        mrl_constraint=mrl_constraint,
        splicing_filter=splicing_filter,
    )

    # Validate configuration
    config.validate()

    return config

# ============================================================================
# OOD (Out-of-Distribution) evaluation configuration
# ============================================================================

@dataclass
class ReferenceDatasetConfig:
    """Configuration for a single reference dataset."""
    label: str
    path: Path
    sequence_column: str = "utr"  # column name when loading CSV/TSV
    cache_dir: Path | None = None  # directory for caching reference embeddings and thresholds


ENCODER_BACKENDS = ("clean", "legacy-utr-insight")
ENCODER_PRECISIONS = ("fp32", "bf16")
ENCODER_POOLINGS = ("body_mean",)

# [model] keys that configured pseudo-perplexity, which the ood subcommand does
# not compute.  Presence in a config is an error rather than a silently ignored
# key: a config that asks for PPPL cannot be honoured here.
RETIRED_OOD_MODEL_KEYS = {
    "pppl_workers": "pseudo-perplexity was removed (it was never wired as a GA constraint)",
    "mask_batch_size": "pseudo-perplexity was removed (it was never wired as a GA constraint)",
    "pppl_percentiles": "pseudo-perplexity was removed (it was never wired as a GA constraint)",
    "compute_pppl": "pseudo-perplexity was removed (it was never wired as a GA constraint)",
}


@dataclass
class OodModelConfig:
    """Model configuration for OOD evaluation."""
    model_path: Path
    device: str = "cuda"
    layers: int = 6
    embed_dim: int = 128
    heads: int = 16
    # Encoder implementation.  "clean" (utrinsight_clean) is the only backend
    # here; "legacy-utr-insight" reaches a fork that states no licence and is
    # not redistributable, so selecting it raises.
    backend: str = "clean"
    # Forward-pass precision.  Fixed and recorded because the embedding is the
    # instrument: bf16 autocast perturbs cosine distances by up to ~2.6e-3,
    # which is a double-digit percentage of the p90 OOD threshold (~0.023).
    precision: str = "fp32"
    # Pooling definition.  "body_mean" = mean over nucleotide positions only,
    # excluding CLS, EOS and left padding.
    pooling: str = "body_mean"

    def validate(self) -> list[str]:
        errors = []
        if self.backend not in ENCODER_BACKENDS:
            errors.append(
                f"[model] backend must be one of {list(ENCODER_BACKENDS)}, got '{self.backend}'"
            )
        if self.precision not in ENCODER_PRECISIONS:
            errors.append(
                f"[model] precision must be one of {list(ENCODER_PRECISIONS)}, "
                f"got '{self.precision}'"
            )
        if self.pooling not in ENCODER_POOLINGS:
            errors.append(
                f"[model] pooling must be one of {list(ENCODER_POOLINGS)}, got '{self.pooling}'"
            )
        return errors


@dataclass
class OodKnnConfig:
    """kNN configuration for OOD evaluation."""
    k: int = 5
    # Distance metric for NearestNeighbors: "cosine" or "euclidean"
    # "cosine" is the default; pair with embedding_l2_normalize=True
    # (with L2-normalized vectors, cosine and euclidean are equivalent up
    # to a scale factor, but "cosine" makes the intent explicit).
    # Future: "mahalanobis" is kept as a separate scorer, not wired here.
    embedding_knn_metric: str = "cosine"
    # L2-normalize embeddings before kNN fitting and querying.
    # Recommended for Transformer-based representations.
    embedding_l2_normalize: bool = True

    def validate(self) -> list[str]:
        errors = []
        if self.k < 1:
            errors.append(f"k must be >= 1, got {self.k}")
        valid_metrics = ["cosine", "euclidean"]
        if self.embedding_knn_metric not in valid_metrics:
            errors.append(
                f"embedding_knn_metric must be one of {valid_metrics}, "
                f"got '{self.embedding_knn_metric}'"
            )
        return errors


@dataclass
class OodAppConfig:
    """Configuration for OOD evaluation tool."""
    model: OodModelConfig
    knn: OodKnnConfig
    reference_datasets: list[ReferenceDatasetConfig]
    output_dir: Path | None = None

    def validate(self) -> None:
        errors = []
        if not self.model.model_path.exists():
            errors.append(f"model_path not found: {self.model.model_path}")
        errors.extend(self.model.validate())
        errors.extend(self.knn.validate())
        if not self.reference_datasets:
            errors.append("reference_datasets must not be empty")
        for ds in self.reference_datasets:
            if not ds.path.exists():
                errors.append(f"reference dataset '{ds.label}' path not found: {ds.path}")
        if errors:
            raise ValueError(
                "OOD configuration validation failed:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )


def load_ood_config(toml_path: Path) -> OodAppConfig:
    """
    Load OOD evaluation configuration from TOML file.

    Args:
        toml_path: Path to TOML configuration file

    Returns:
        OodAppConfig instance
    """
    if not toml_path.exists():
        raise FileNotFoundError(f"Config file not found: {toml_path}")

    with open(toml_path, 'rb') as f:
        data = tomllib.load(f)

    # Parse model config
    model_data = data.get('model', {})
    model_path = model_data.get('model_path')
    if model_path is None:
        raise ValueError("OOD config must specify [model] model_path")

    retired = sorted(k for k in model_data if k in RETIRED_OOD_MODEL_KEYS)
    if retired:
        raise ValueError(
            f"OOD config {toml_path} uses retired [model] keys: {retired}\n"
            + "\n".join(f"  - {k}: {RETIRED_OOD_MODEL_KEYS[k]}" for k in retired)
            + "\nRemove the key(s). OOD scoring uses kNN distance only."
        )

    model = OodModelConfig(
        model_path=Path(model_path),
        device=model_data.get('device', 'cuda'),
        layers=model_data.get('layers', 6),
        embed_dim=model_data.get('embed_dim', 128),
        heads=model_data.get('heads', 16),
        backend=model_data.get('backend', 'clean'),
        precision=model_data.get('precision', 'fp32'),
        pooling=model_data.get('pooling', 'body_mean'),
    )

    # Parse kNN config
    knn_data = data.get('knn', {})
    knn = OodKnnConfig(
        k=knn_data.get('k', 5),
        embedding_knn_metric=knn_data.get('embedding_knn_metric', 'cosine'),
        embedding_l2_normalize=knn_data.get('embedding_l2_normalize', True),
    )

    # Parse reference datasets (array of tables [[reference_datasets]])
    ref_datasets = []
    for ds in data.get('reference_datasets', []):
        if 'label' not in ds or 'path' not in ds:
            raise ValueError("Each [[reference_datasets]] entry must have 'label' and 'path'")
        ref_datasets.append(ReferenceDatasetConfig(
            label=ds['label'],
            path=Path(ds['path']),
            sequence_column=ds.get('sequence_column', 'utr'),
            cache_dir=Path(ds['cache_dir']) if ds.get('cache_dir') else None,
        ))

    if not ref_datasets:
        raise ValueError("OOD config must have at least one [[reference_datasets]] entry")

    # Parse output dir
    output_dir_str = data.get('output', {}).get('output_dir')
    output_dir = Path(output_dir_str) if output_dir_str else None

    return OodAppConfig(
        model=model,
        knn=knn,
        reference_datasets=ref_datasets,
        output_dir=output_dir,
    )
