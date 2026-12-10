"""Pseudo-perplexity of reference sequences and of GA candidates, per checkpoint.

PPPL is no part of the OOD score or of the GA constraint.  This script measures
it anyway, for one purpose: the manuscript reports that PPPL has no
power to separate GA candidates from the training distribution, and that finding
was obtained with the published checkpoint.  That checkpoint is fetched rather
than shipped (scripts/fetch/checkpoint.sh), and the same measurement runs on the
retrained checkpoint in armB/, so the finding is reproducible either way.

For each source it writes one row per sequence, so thresholds and exceedance can
be recomputed downstream from the raw values.

Reference percentiles are leave-one-out-free here: PPPL does not depend on the
other reference sequences, so the p90/p95/p99 of the reference set are taken
directly.  --sample-size 0 uses the whole corpus, which is what the published
thresholds were computed from; a positive value samples that many sequences with
--sample-seed (defaults for the sampling path; the reported numbers use the
full set).

Usage (from the repository root):
    PYTHONPATH=src python scripts/pppl/compute_pppl.py \
        --ood-config configs/ood_armB.toml --tag armB
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

PRETRAIN_FASTA = ROOT / (
    "data/utrlm/Fivespecies_Cao_energy_structure_CaoEnergyNormalDist_255795sequence.fasta"
)
SUPERVISED_CSV = ROOT / "data/GSE114002/gse114002_merged.csv"
SUPERVISED_COLUMN = "utr"
SAMPLE_SEED = 42
GENERATIONS = (1, 1000)

# Condition -> run directory, with the lineage suffix filled in from --tag.
CONDITIONS = {  # {tag} is the evaluator lineage: fp32 or armB
    "base": "runs/{tag}/base_seed42",
    "knnpr-p95": "runs/{tag}/knnpr-p95_seed42",
    "knnsv-p95": "runs/{tag}/knnsv-p95_seed42",
}


def read_supervised(path: Path, column: str = SUPERVISED_COLUMN) -> list[str]:
    """The MPRA reference corpus, in file order, as the cache builder reads it."""
    with open(path, newline="") as fh:
        return [row[column] for row in csv.DictReader(fh)]


def read_fasta(path: Path) -> list[str]:
    seqs, cur = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                cur = []
            else:
                cur.append(line.strip())
    if cur:
        seqs.append("".join(cur))
    return seqs


def archive_sequences(run_dir: Path, generation: int | None) -> list[str]:
    """Sequences from the run's OOD score table; generation None means all."""
    path = run_dir / "ood/ood_scores.tsv"
    with open(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if "sequence" not in (reader.fieldnames or []):
            raise ValueError(f"{path} has no 'sequence' column")
        return [
            r["sequence"]
            for r in reader
            if generation is None or int(r["generation"]) == generation
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ood-config", type=Path, required=True)
    parser.add_argument("--tag", required=True, help="label for the output files")
    parser.add_argument(
        "--runs-suffix",
        default=None,
        help="run-directory suffix for the GA conditions (default: --tag)",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/pppl")
    parser.add_argument("--mask-batch-size", type=int, default=512)
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2000,
        help="reference sequences to score; 0 means the whole corpus",
    )
    parser.add_argument("--sample-seed", type=int, default=SAMPLE_SEED)
    parser.add_argument(
        "--generations",
        default=",".join(str(g) for g in GENERATIONS),
        help='comma-separated generations, or "all" for every generation',
    )
    parser.add_argument(
        "--conditions",
        default=",".join(CONDITIONS),
        help="comma-separated condition keys to score",
    )
    parser.add_argument(
        "--skip-reference",
        action="store_true",
        help="score only the GA conditions; the reference percentiles are then "
        "taken from an earlier full-corpus run",
    )
    parser.add_argument(
        "--reference",
        choices=("pretrain", "supervised"),
        default="pretrain",
        help="which reference corpus to score; the manuscript's PPPL p90 is the "
        "supervised one (72.843), the pretraining one is 437.269",
    )
    args = parser.parse_args()

    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from utr_design.config import load_ood_config
    from utr_design.encoders import build_ood_encoder

    runs_suffix = args.runs_suffix or args.tag
    cfg = load_ood_config(args.ood_config)
    encoder = build_ood_encoder(cfg.model)
    if not hasattr(encoder, "compute_pseudo_perplexity"):
        raise SystemExit(f"backend {cfg.model.backend!r} cannot compute pseudo-perplexity")

    generations: list[int | None]
    if args.generations.strip().lower() == "all":
        generations = [None]
    else:
        generations = [int(g) for g in args.generations.split(",")]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = sorted(set(conditions) - set(CONDITIONS))
    if unknown:
        raise SystemExit(f"unknown condition keys: {unknown}")

    sources: dict[str, list[str]] = {}
    label = None
    reference_path = None
    if args.skip_reference:
        print("skipping the reference corpus; percentiles come from a full-corpus run")
    elif args.reference == "pretrain":
        reference_path = PRETRAIN_FASTA
        corpus = read_fasta(reference_path)
    else:
        reference_path = SUPERVISED_CSV
        corpus = read_supervised(reference_path)
    if args.skip_reference:
        pass
    elif args.sample_size <= 0:
        label = f"reference_{args.reference}_full"
        sources[label] = corpus
    else:
        label = f"reference_{args.reference}_sample"
        rng = np.random.default_rng(args.sample_seed)
        idx = rng.choice(len(corpus), size=args.sample_size, replace=False)
        sources[label] = [corpus[i] for i in sorted(idx)]
    for name in conditions:
        run_dir = ROOT / CONDITIONS[name].format(tag=runs_suffix)
        for gen in generations:
            suffix = "all" if gen is None else str(gen)
            sources[f"{name}_gen{suffix}"] = archive_sequences(run_dir, gen)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"pppl_{args.tag}.tsv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["source", "index", "n_nucleotides", "pppl"])
        for name, seqs in sources.items():
            print(f"=== {name}: {len(seqs)} sequences")
            values = encoder.compute_pseudo_perplexity(
                seqs, mask_batch_size=args.mask_batch_size
            )
            for i, (seq, value) in enumerate(zip(seqs, values)):
                w.writerow([name, i, len(encoder.prepare_sequence(seq)), repr(float(value))])
            finite = values[np.isfinite(values)]
            print(f"    median {np.median(finite):.3f}  max {finite.max():.3f}")

    meta = {
        "ood_config": str(args.ood_config),
        "tag": args.tag,
        "model_path": str(cfg.model.model_path),
        "backend": cfg.model.backend,
        "precision": cfg.model.precision,
        "reference": None if args.skip_reference else args.reference,
        "reference_path": None if reference_path is None else str(reference_path),
        "reference_source": label,
        "n_reference_seqs": None if label is None else len(sources[label]),
        "sample_size": args.sample_size,
        "sample_seed": args.sample_seed,
        "generations": args.generations,
        "conditions_scored": conditions,
        "runs_suffix": runs_suffix,
        "conditions": {k: v.format(tag=runs_suffix) for k, v in CONDITIONS.items()},
        "note": (
            "Sampling uses the default size and seed below. PPPL is not used by OOD "
            "scoring or by the GA; this is a measurement of the retired quantity only."
        ),
    }
    (args.out_dir / f"pppl_{args.tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
