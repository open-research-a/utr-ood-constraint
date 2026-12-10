# Optimize command implementation
from __future__ import annotations

import atexit
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.optimize import minimize

from ..adapters import EmbeddingDistanceAdapter, SimilarityAdapter, ViennaRNAAdapter
from ..archive import SolutionArchive
from ..config import AppConfig
from ..constraints import build_similarity_constraint_evaluator
from ..objectives import ObjectiveEvaluator
from ..ood_constraint import build_ood_constraint_evaluator
from ..providers import (
    AccessibilityProfileProvider,
    CachedEmbeddingProvider,
    CachedProfileProvider,
    GAEmbeddingProvider,
    OodEmbeddingProvider,
)
from ..profiling import set_debug_mode
from ..pymoo_operators import (
    UTRCrossover,
    UTRCrossoverImproved,
    UTRMutation,
    UTRMutationAdaptive,
    UTRRepair,
    UTRSampling,
    int_array_to_seq,
)
from ..pymoo_problem import UTRMultiObjectiveProblem
from ..run_env import save_run_env


class Tee:
    """
    Split output to multiple destinations (e.g., stdout and log file).

    This class wraps multiple file-like objects and writes to all of them,
    ensuring immediate flushing for real-time logging.
    """
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()  # Flush immediately for real-time output

    def flush(self):
        for f in self.files:
            f.flush()

    def isatty(self):
        # Return False to prevent color codes in log files
        return False


class ArchiveCallback(Callback):
    """Callback to collect solutions into archive during optimization."""

    def __init__(self, archive: SolutionArchive, problem: UTRMultiObjectiveProblem) -> None:
        super().__init__()
        self.archive = archive
        self.problem = problem

    def notify(self, algorithm):
        pop_X = algorithm.pop.get("X")
        # Collect full objective F values from problem cache
        _n = self.problem._n_full
        pop_F_full = np.array([
            self.problem._full_F_lookup.get(x.tobytes(), np.zeros(_n))
            for x in pop_X
        ])
        self.archive.update(
            generation=algorithm.n_gen,
            population_X=pop_X,
            population_F=algorithm.pop.get("F"),
            population_G=algorithm.pop.get("G"),
            population_F_full=pop_F_full,
        )


def _load_fasta_sequences(fasta_path) -> list[str]:
    """Load sequences from a FASTA file. Returns list of RNA sequences (U not T)."""
    seqs = []
    current = []
    with open(fasta_path) as f:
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


def _build_sim_constraint_evaluator(config: AppConfig, utr_adapter, vienna_adapter, ood_evaluator):
    """Build SimilarityConstraintEvaluator from config.similarity_constraint.

    Returns None when similarity_constraint.enabled = false.
    """
    sc_cfg = config.similarity_constraint
    if not sc_cfg.enabled:
        return None

    # --- Load reference sequences ---
    ref_fasta = sc_cfg.reference_fasta or config.similarity.reference_utrs_fasta
    if ref_fasta is not None:
        ref_seqs = _load_fasta_sequences(ref_fasta)
        print(f"    Reference sequences loaded from FASTA: {len(ref_seqs)} seqs")
    elif config.similarity.reference_seq:
        ref_seqs = [config.similarity.reference_seq]
        print(f"    Reference sequence: 1 seq from similarity.reference_seq")
    else:
        raise ValueError(
            "similarity_constraint.enabled=true requires reference sequences. "
            "Set similarity_constraint.reference_fasta, similarity.reference_utrs_fasta, "
            "or similarity.reference_seq."
        )

    # --- Build feature provider ---
    ft = sc_cfg.feature_type
    provider = None

    if ft == "embedding":
        src = sc_cfg.embedding.source
        if src == "ood" and ood_evaluator is not None:
            raw = OodEmbeddingProvider(ood_evaluator.encoder, l2_normalize=True)
            print(f"    Embedding provider: OodEncoder (reused from ood_constraint)")
        else:
            if src == "ood":
                print(f"    Warning: source='ood' but ood_constraint not loaded; falling back to 'ga'")
            if utr_adapter is None:
                raise ValueError(
                    "similarity_constraint with feature_type='embedding' and source='ga' "
                    "requires a loaded UTR-Insight model."
                )
            raw = GAEmbeddingProvider(utr_adapter, l2_normalize=False)
            print(f"    Embedding provider: UTRInsightAdapter (GA)")
        provider = CachedEmbeddingProvider(raw) if sc_cfg.embedding.cache else raw

    elif ft == "accessibility":
        if vienna_adapter is None or vienna_adapter._python_adapter is None:
            raise ValueError(
                "similarity_constraint with feature_type='accessibility' "
                "requires ViennaRNA Python API."
            )
        region = sc_cfg.accessibility.region
        raw = AccessibilityProfileProvider(
            vienna_adapter._python_adapter, config.objectives, region=region
        )
        provider = CachedProfileProvider(raw) if sc_cfg.accessibility.cache else raw
        print(f"    Accessibility provider: region={region}")

    elif ft == "identity":
        provider = None  # SimilarityConstraintEvaluator handles sequences directly
        print(f"    Identity provider: no model needed")

    evaluator = build_similarity_constraint_evaluator(sc_cfg, ref_seqs, provider)
    print(
        f"    feature_type={ft}, constraint_mode={sc_cfg.constraint_mode}, "
        f"threshold={sc_cfg.threshold}"
    )
    return evaluator


def run_optimize(
    config: AppConfig,
    config_path: Path | None = None,
    model_path: str | None = None,
    reference_seq: str | None = None,
    adapter_type: str = "clean-room",
) -> None:
    """
    Run multi-objective optimization.

    Args:
        config: Application configuration
        config_path: Path to configuration file (for copying to output)
        model_path: Path to UTR-Insight model checkpoint
        reference_seq: Reference UTR sequence for similarity objective (CLI argument, optional)
        adapter_type: Which UTR-Insight adapter to use ('clean-room' default, or
            'original' for reproducing published runs)
    """
    if not model_path:
        raise ValueError(
            "model_path is required. Cannot run optimization without a UTR-Insight model."
        )

    # Dispatch to single-stage or two-stage optimization
    if config.optimization.mode == "single_stage":
        _run_single_stage_optimize(config, config_path, model_path, reference_seq, adapter_type)
    elif config.optimization.mode == "two_stage":
        raise ValueError(
            "optimization.mode='two_stage' is not part of this package: all "
            "nineteen published conditions run the single-stage search, and the "
            "two-stage path belongs to a separate line of work."
        )
    else:
        raise ValueError(f"Unknown optimization mode: {config.optimization.mode}")


def _run_single_stage_optimize(
    config: AppConfig,
    config_path: Path | None = None,
    model_path: str | None = None,
    reference_seq: str | None = None,
    adapter_type: str = "clean-room",
) -> None:
    """
    Run single-stage 4-objective optimization (original behavior).

    Args:
        config: Application configuration
        config_path: Path to configuration file (for copying to output)
        model_path: Path to UTR-Insight model checkpoint
        reference_seq: Reference UTR sequence for similarity objective (CLI argument, optional)
    """
    # Enable debug mode if specified in config
    set_debug_mode(config.io.debug)
    if config.io.debug:
        print("Debug mode enabled: Performance profiling active")

    # Prioritize config reference_seq over CLI argument
    if config.similarity.reference_seq:
        reference_seq = config.similarity.reference_seq
        print(f"Using reference sequence from config (length: {len(reference_seq)})")
    elif reference_seq:
        print(f"Using reference sequence from CLI argument (length: {len(reference_seq)})")
    else:
        print("No reference sequence provided. Similarity scores will be neutral.")

    # Create output directory with optional timestamp
    if config.io.add_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name_with_timestamp = f"{config.io.run_name}_{timestamp}"
        output_dir = config.io.output_dir / run_name_with_timestamp
        print(f"Timestamp appended to run name: {run_name_with_timestamp}")
    else:
        output_dir = config.io.output_dir / config.io.run_name
        print(f"Using fixed run name: {config.io.run_name}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup real-time logging to file
    log_path = output_dir / config.io.log_file
    try:
        log_file = open(log_path, 'w', buffering=1)  # Line buffering for real-time output
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)

        # Register cleanup function to close log file on exit
        def cleanup():
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            log_file.close()

        atexit.register(cleanup)
        print(f"Real-time logging enabled: {log_path}")
    except Exception as e:
        print(f"Warning: Could not open log file {log_path}: {e}")
        print("Continuing without file logging...")

    print("=" * 80)
    print("Multi-objective UTR Optimization")
    print("=" * 80)
    print(f"Output directory: {output_dir}")
    print(f"Population size: {config.optimization.population_size}")
    print(f"Generations: {config.optimization.n_generations}")
    print(f"UTR length: {config.constraints.utr_length}")
    print(f"Variable length: {config.variable_length}")
    print("=" * 80)

    # Copy config file to output directory
    if config_path and config_path.exists():
        import shutil
        config_copy_path = output_dir / "config.toml"
        shutil.copy2(config_path, config_copy_path)
        print(f"\nConfiguration saved to: {config_copy_path}")

    # The copied config is the *input*; CLI overrides are not in it.  Record what
    # actually ran so a run can be attributed to an implementation later.
    env_path = save_run_env(
        output_dir,
        config_path=str(config_path) if config_path else None,
        model_path=str(model_path) if model_path else None,
        adapter=adapter_type,
        reference_seq=reference_seq,
        seed=config.optimization.seed,
        optimization_mode=config.optimization.mode,
        ood_constraint_enabled=config.ood_constraint.enabled,
    )
    if env_path is not None:
        print(f"Run environment saved to: {env_path}")

    # Initialize adapters
    print("\nInitializing adapters...")

    # UTR-Insight adapter
    if model_path:
        print(f"  Loading UTR-Insight model from {model_path}...")
        if adapter_type != "clean-room":
            raise ValueError(
                f"adapter={adapter_type!r} is not available in this package: the "
                f"only other adapter loads the original authors' code from a "
                f"vendored fork that states no licence and is not "
                f"redistributable. Every run reproduced here used 'clean-room'."
            )
        from ..adapters import CleanRoomUTRInsightAdapter
        utr_adapter = CleanRoomUTRInsightAdapter(model_path=model_path)
        print("  Using clean-room adapter (utrinsight_clean)")
    else:
        raise ValueError(
            "model_path is required. Cannot run optimization without a UTR-Insight model."
        )

    # ViennaRNA adapter: only initialize when accessibility/looseness are active objectives.
    # When inactive, the GA loop skips structure evaluation; post-optimization enrichment
    # computes structure scores for all archive solutions after the GA finishes.
    obj_cfg = config.objectives
    need_structure = obj_cfg.maximize_accessibility or obj_cfg.maximize_structure_looseness
    if need_structure:
        vienna_adapter = ViennaRNAAdapter(config=config)
        print("  ViennaRNA adapter initialized.")
    else:
        print("  ViennaRNA adapter skipped (accessibility/looseness not active; will compute post-GA).")
        vienna_adapter = None

    # Similarity adapter
    similarity_adapter = SimilarityAdapter(
        reference_seq=reference_seq,
        mode=config.similarity.mode,
        target_band_min=config.similarity.target_band_min,
        target_band_max=config.similarity.target_band_max,
    )
    if reference_seq:
        print(f"  Similarity adapter initialized (reference length: {len(reference_seq)}).")
    else:
        print("  Warning: No reference sequence. Using neutral similarity scores.")

    # OOD constraint evaluator (optional; Phase2 / single-stage only)
    ood_evaluator = None
    if config.ood_constraint.enabled:
        print("  Initializing OOD constraint evaluator...")
        ood_evaluator = build_ood_constraint_evaluator(config.ood_constraint)
        print(f"    Reference dataset : {config.ood_constraint.reference_dataset_label}")
        print(f"    Threshold         : {config.ood_constraint.threshold_percentile}")
        print(f"    OOD config        : {config.ood_constraint.ood_config_path}")

    # Embedding distance adapter (optional)
    emb_distance_adapter = None
    if config.embedding_distance.enabled:
        print("  Initializing embedding distance adapter...")
        emb_ref_seq = config.embedding_distance.reference_seq or reference_seq
        if not emb_ref_seq:
            raise ValueError(
                "embedding_distance.enabled=true requires either "
                "embedding_distance.reference_seq or similarity.reference_seq to be set."
            )
        emb_distance_adapter = EmbeddingDistanceAdapter(
            utr_adapter=utr_adapter,
            reference_seq=emb_ref_seq,
            distance_metric=config.embedding_distance.distance_metric,
        )
        mode_str = "constraint" if config.embedding_distance.as_constraint else "objective"
        print(f"    metric={config.embedding_distance.distance_metric}, as={mode_str}")
        if config.embedding_distance.as_constraint:
            print(f"    constraint_max={config.embedding_distance.constraint_max}")

    # Similarity constraint evaluator (optional)
    sim_constraint_evaluator = None
    if config.similarity_constraint.enabled:
        print("  Initializing similarity constraint evaluator...")
        sim_constraint_evaluator = _build_sim_constraint_evaluator(
            config, utr_adapter, vienna_adapter, ood_evaluator
        )

    # Initialize evaluator
    evaluator = ObjectiveEvaluator(
        config=config,
        utr_adapter=utr_adapter,
        vienna_adapter=vienna_adapter,
        similarity_adapter=similarity_adapter,
        ood_evaluator=ood_evaluator,
        emb_distance_adapter=emb_distance_adapter,
        sim_constraint_evaluator=sim_constraint_evaluator,
    )

    # Initialize problem
    problem = UTRMultiObjectiveProblem(config=config, evaluator=evaluator)

    # Initialize genetic operators
    # Crossover: use improved operator if mode is not "single"
    if config.optimization.crossover_mode == "single":
        crossover = UTRCrossover(prob=config.optimization.crossover_prob)
        print(f"  Using single-point crossover (prob={config.optimization.crossover_prob})")
    else:
        crossover = UTRCrossoverImproved(
            prob=config.optimization.crossover_prob,
            mode=config.optimization.crossover_mode
        )
        print(f"  Using improved crossover (mode={config.optimization.crossover_mode}, prob={config.optimization.crossover_prob})")

    # Mutation: use adaptive operator if enabled
    if config.optimization.mutation_adaptive:
        mutation = UTRMutationAdaptive(
            base_prob_per_base=config.optimization.mutation_base_rate,
            max_generations=config.optimization.n_generations
        )
        print(f"  Using adaptive mutation (base_rate={config.optimization.mutation_base_rate}, will decrease to {config.optimization.mutation_base_rate * 0.5})")
    else:
        mutation = UTRMutation(prob_per_base=config.optimization.mutation_prob_per_base)
        print(f"  Using fixed mutation (rate={config.optimization.mutation_prob_per_base})")

    # Initialize algorithm
    algorithm = NSGA2(
        pop_size=config.optimization.population_size,
        sampling=UTRSampling(config),
        crossover=crossover,
        mutation=mutation,
        repair=UTRRepair(config),
        eliminate_duplicates=config.optimization.deduplication,
    )

    # Initialize archive
    archive = SolutionArchive(
        start_generation=config.optimization.archive_start_generation,
        collect_every=config.optimization.archive_collect_every,
    )

    # Run optimization
    print("\nStarting optimization...")
    result = minimize(
        problem=problem,
        algorithm=algorithm,
        termination=("n_gen", config.optimization.n_generations),
        seed=config.optimization.seed,
        callback=ArchiveCallback(archive, problem),
        verbose=True,
        save_history=False,
    )

    # Post-optimization: compute structure scores for archive if not active during GA.
    # This ensures archive_F_full.npy always contains real accessibility/looseness values.
    if not need_structure and len(archive) > 0 and archive.solutions[0].F_full is not None:
        print("\nComputing structure scores for archive solutions (post-optimization)...")
        try:
            _post_vienna = ViennaRNAAdapter(config=config)
            archive_seqs_post = [
                int_array_to_seq(sol.X, fixed_suffix=config.constraints.fixed_suffix)
                for sol in archive.solutions
            ]
            structure_results = _post_vienna.batch_evaluate_structure(
                seqs=archive_seqs_post,
                local_window_size=config.objectives.local_window_size,
                accessibility_window_size=config.objectives.accessibility_window_size,
            )
            for sol, struct in zip(archive.solutions, structure_results):
                sol.F_full[2] = -struct.accessibility
                sol.F_full[3] = -struct.mfe
            print(f"  Structure scores computed for {len(archive_seqs_post)} archive solutions.")
        except Exception as e:
            raise RuntimeError(
                f"Post-optimization structure scoring failed: {e}"
            ) from e

    # Save results (output_dir already created at start)
    print(f"\nSaving results to {output_dir}...")

    _OBJ_COL_FULL = evaluator.full_obj_columns
    _n_full = len(_OBJ_COL_FULL)

    # Save final population
    if result.X is not None:
        # result.X may be 1D when Pareto front has a single solution
        final_X = np.atleast_2d(result.X)
        np.save(output_dir / "final_X.npy", final_X)
        np.save(output_dir / "final_F.npy", result.F)

        # Save final population as CSV using full objective values
        final_seqs = [
            int_array_to_seq(x, fixed_suffix=config.constraints.fixed_suffix)
            for x in final_X
        ]
        final_data: dict = {'sequence': final_seqs}
        for i, col in enumerate(_OBJ_COL_FULL):
            final_data[col] = [
                -problem._full_F_lookup.get(x.tobytes(), np.zeros(_n_full))[i]
                for x in final_X
            ]
        final_df = pd.DataFrame(final_data)
        final_df.to_csv(output_dir / "final_population.csv", index=False)

    # Save archive
    print(f"Archive contains {len(archive)} solutions")
    if len(archive) > 0:
        archive_X = np.array([sol.X for sol in archive.solutions])
        archive_F = np.array([sol.F for sol in archive.solutions])
        archive_gen = np.array([sol.generation for sol in archive.solutions])

        np.save(output_dir / "archive_X.npy", archive_X)
        np.save(output_dir / "archive_F.npy", archive_F)
        np.save(output_dir / "archive_gen.npy", archive_gen)

        # Save constraint values if available
        if archive.solutions[0].G is not None:
            archive_G = np.array([sol.G for sol in archive.solutions])
            np.save(output_dir / "archive_G.npy", archive_G)

        # Save full 4-objective archive if available
        if archive.solutions[0].F_full is not None:
            archive_F_full = np.array([sol.F_full for sol in archive.solutions])
            np.save(output_dir / "archive_F_full.npy", archive_F_full)

        # Select diverse candidates
        n_candidates = 10
        diverse_candidates = archive.get_diverse_candidates(n_candidates, method="spread")
        print(f"Selected {len(diverse_candidates)} diverse candidates")

        # Save candidates as CSV using full 4-objective values
        candidates_seqs = [
            int_array_to_seq(sol.X, fixed_suffix=config.constraints.fixed_suffix)
            for sol in diverse_candidates
        ]
        candidates_data: dict = {
            'generation': [sol.generation for sol in diverse_candidates],
            'sequence': candidates_seqs,
        }
        for i, col in enumerate(_OBJ_COL_FULL):
            if diverse_candidates[0].F_full is not None:
                candidates_data[col] = [-sol.F_full[i] for sol in diverse_candidates]
            else:
                candidates_data[col] = [float("nan")] * len(diverse_candidates)
        candidates_df = pd.DataFrame(candidates_data)
        candidates_df.to_csv(output_dir / "diverse_candidates.csv", index=False)

    # Save summary
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_final_solutions": int(len(result.X)) if result.X is not None else 0,
                "n_archived_solutions": len(archive),
                "population_size": config.optimization.population_size,
                "n_generations": config.optimization.n_generations,
                "utr_length": config.constraints.utr_length,
                "variable_length": config.variable_length,
                "obj_columns": _OBJ_COL_FULL,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nOptimization complete!")
    print(f"Results saved to: {output_dir}")

