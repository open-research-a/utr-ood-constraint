# Command-line interface for multi-objective optimization
#
# Subcommands: optimize, ood, umap, build-ood-cache.
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .commands import ood, optimize, umap_viz
from .config import load_config, load_ood_config


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Separate from main() so the CLI contract (defaults, choices) is testable
    without dispatching a command.
    """
    parser = argparse.ArgumentParser(
        description="Multi-objective 5'UTR optimisation with a distribution (OOD) constraint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run optimization
  python -m utr_design.cli optimize \\
      --config configs/runs/fp32/knnpr-p95_seed42.toml \\
      --model-path checkpoints/model_epoch199.pkl

  # Evaluate OOD (out-of-distribution) scores for archive sequences
  python -m utr_design.cli ood \\
      --archive-dir runs/fp32/knnpr-p95_seed42 \\
      --config configs/ood.toml

  # UMAP visualization of GA search trajectory
  python -m utr_design.cli umap \\
      --archive-dir runs/fp32/knnpr-p95_seed42 \\
      --config configs/umap.toml
"""
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ========================================================================
    # Optimize subcommand
    # ========================================================================
    optimize_parser = subparsers.add_parser(
        "optimize",
        help="Run multi-objective optimization",
        description="Run multi-objective UTR optimization with NSGA-II"
    )
    optimize_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to optimization TOML configuration file",
    )
    optimize_parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to UTR-Insight model checkpoint (optional for testing)",
    )
    optimize_parser.add_argument(
        "--reference-seq",
        type=str,
        default=None,
        help="Reference UTR sequence for similarity objective (optional)",
    )
    optimize_parser.add_argument(
        "--adapter",
        type=str,
        default="clean-room",
        choices=["clean-room"],
        help=(
            "MRL predictor implementation. Only 'clean-room' (utrinsight_clean) "
            "is available: the alternative loads the original authors' code from "
            "a fork that states no licence and is not redistributable. Every run "
            "reproduced here used 'clean-room'; against the authors' own "
            "implementation the two agree to max|diff| = 4.6e-5 MRL."
        ),
    )

    # ========================================================================
    # OOD subcommand
    # ========================================================================
    ood_parser = subparsers.add_parser(
        "ood",
        help="Evaluate out-of-distribution (OOD) scores for archive sequences",
        description="Compute kNN distance to reference datasets for archive sequences"
    )
    ood_parser.add_argument(
        "--archive-dir",
        type=Path,
        required=True,
        help="Directory containing optimization results (archive_*.npy files)",
    )
    ood_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to OOD TOML configuration file",
    )
    ood_parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to UTR-Insight model checkpoint (overrides config file value)",
    )
    ood_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for OOD results (default: <archive-dir>/ood)",
    )
    ood_parser.add_argument(
        "--embedding-knn-metric",
        type=str,
        default=None,
        choices=["cosine", "euclidean"],
        help="Distance metric for kNN (overrides config; default in config: cosine)",
    )
    ood_parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        default=False,
        help="Ignore existing reference cache and recompute from scratch",
    )

    # ========================================================================
    # UMAP subcommand
    # ========================================================================
    umap_parser = subparsers.add_parser(
        "umap",
        help="UMAP visualization of GA search trajectory in embedding space",
        description="Map GA optimization results in the encoder embedding space",
    )
    umap_parser.add_argument(
        "--archive-dir",
        type=Path,
        required=True,
        help="Directory containing optimization results (archive_*.npy files)",
    )
    umap_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to UMAP TOML configuration file (references ood_config_path for model/cache)",
    )
    umap_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for UMAP results (default: <archive-dir>/umap)",
    )
    umap_parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        default=False,
        help="Ignore existing embedding caches and recompute from scratch",
    )

    # ========================================================================
    # Build OOD cache subcommand
    # ========================================================================
    build_ood_cache_parser = subparsers.add_parser(
        "build-ood-cache",
        help="Build OOD reference caches without an archive",
        description=(
            "Pre-compute reference embeddings and kNN thresholds for all "
            "[[reference_datasets]] in the OOD config. Required before running "
            "optimization with ood_constraint.enabled = true."
        ),
    )
    build_ood_cache_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to OOD TOML configuration file (e.g. configs/ood.toml)",
    )
    build_ood_cache_parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to UTR-Insight model checkpoint (overrides config file value)",
    )
    build_ood_cache_parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        default=False,
        help="Overwrite existing caches",
    )
    build_ood_cache_parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Path to log file (for background execution with nohup)",
    )

    return parser


def main():
    """Command-line entry point with subcommand support."""
    parser = build_parser()

    # Parse arguments
    args = parser.parse_args()

    # Require a subcommand
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # ========================================================================
    # Dispatch to appropriate command
    # ========================================================================
    if args.command == "optimize":
        # Load optimization config
        print(f"Loading optimization configuration from {args.config}...")
        config = load_config(args.config)

        # Run optimization
        optimize.run_optimize(
            config=config,
            config_path=args.config,
            model_path=args.model_path,
            reference_seq=args.reference_seq,
            adapter_type=args.adapter,
        )

    elif args.command == "ood":
        # Validate archive directory
        if not args.archive_dir.exists():
            print(f"Error: Archive directory not found: {args.archive_dir}", file=sys.stderr)
            sys.exit(1)

        required_files = ["archive_X.npy", "archive_F.npy", "archive_gen.npy"]
        missing_files = [f for f in required_files if not (args.archive_dir / f).exists()]
        if missing_files:
            print(f"Error: Missing required archive files: {missing_files}", file=sys.stderr)
            sys.exit(1)

        # Load OOD config
        print(f"Loading OOD configuration from {args.config}...")
        ood_config = load_ood_config(args.config)

        # CLI overrides for config values
        if args.model_path is not None:
            from pathlib import Path as _Path
            ood_config.model.model_path = _Path(args.model_path)
        if args.embedding_knn_metric is not None:
            ood_config.knn.embedding_knn_metric = args.embedding_knn_metric

        # Validate after potential override
        ood_config.validate()

        # Run OOD evaluation
        ood.score_archive_ood(
            archive_dir=args.archive_dir,
            config=ood_config,
            output_dir=args.output_dir,
            rebuild_cache=args.rebuild_cache,
        )

    elif args.command == "umap":
        # Validate archive directory
        if not args.archive_dir.exists():
            print(f"Error: Archive directory not found: {args.archive_dir}", file=sys.stderr)
            sys.exit(1)

        required_files = ["archive_X.npy", "archive_F.npy", "archive_gen.npy"]
        missing_files = [f for f in required_files if not (args.archive_dir / f).exists()]
        if missing_files:
            print(f"Error: Missing required archive files: {missing_files}", file=sys.stderr)
            sys.exit(1)

        # Load UMAP config
        print(f"Loading UMAP configuration from {args.config}...")
        umap_config = umap_viz.load_umap_config(args.config)
        umap_config.validate()

        # Run UMAP visualization
        umap_viz.run_umap_viz(
            archive_dir=args.archive_dir,
            config=umap_config,
            output_dir=args.output_dir,
            rebuild_cache=args.rebuild_cache,
        )

    elif args.command == "build-ood-cache":
        print(f"Loading OOD configuration from {args.config}...")
        ood_config = load_ood_config(args.config)

        if args.model_path is not None:
            ood_config.model.model_path = Path(args.model_path)

        ood_config.validate()

        ood.build_reference_cache(
            config=ood_config,
            rebuild_cache=args.rebuild_cache,
            log_path=args.log,
        )

    else:
        print(f"Error: Unknown command '{args.command}'", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
