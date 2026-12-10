"""Compare a freshly re-run condition with the archive frozen in repro/data/.

The package ships the per-individual results of all nineteen conditions.  This
script checks that re-running one of them from the config reproduces those
numbers, which is the claim the package makes about its own code.

    python scripts/verify_rerun.py fp32 knnpr-p95_seed42

The GA is seeded, so the sequences and objectives should match exactly.  The
OOD distances go through a GPU forward pass, so they are compared with a
tolerance; the default is a thousand times smaller than the p90 threshold, which
is what the constraint is measured against.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

COL_MRL = "obj_translation"
COL_PR = "knn_distance__encoder_pretrain"
COL_SV = "knn_distance__utrinsight_supervised_train"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lineage", choices=("fp32", "armB"))
    ap.add_argument("key")
    ap.add_argument("--knn-atol", type=float, default=2e-5,
                    help="absolute tolerance on kNN distance (default 2e-5, "
                         "about 1/1000 of the p90 threshold)")
    ap.add_argument("--mrl-atol", type=float, default=1e-4,
                    help="absolute tolerance on predicted MRL (default 1e-4)")
    a = ap.parse_args()

    frozen_path = ROOT / "repro/data" / a.lineage / "runs" / f"{a.key}.tsv.gz"
    fresh_path = ROOT / "runs" / a.lineage / a.key / "ood" / "ood_scores.tsv"
    for p in (frozen_path, fresh_path):
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 2

    frozen = pd.read_csv(frozen_path, sep="\t")
    fresh = pd.read_csv(fresh_path, sep="\t")

    bad = []
    if len(frozen) != len(fresh):
        bad.append(f"row count: frozen {len(frozen)}, fresh {len(fresh)}")
    if not bad and not (frozen["generation"].values == fresh["generation"].values).all():
        bad.append("generation column differs")

    if not bad:
        for col, atol in ((COL_MRL, a.mrl_atol), (COL_PR, a.knn_atol), (COL_SV, a.knn_atol)):
            if col not in fresh.columns:
                bad.append(f"{col}: absent from the fresh scores")
                continue
            d = np.abs(frozen[col].values - fresh[col].values)
            print(f"{col:48s} max|diff| = {d.max():.3e}  (tolerance {atol:.0e})")
            if d.max() > atol:
                worst = int(np.argmax(d))
                bad.append(
                    f"{col}: max|diff| {d.max():.3e} > {atol:.0e} "
                    f"at row {worst} (generation {frozen['generation'][worst]})"
                )

    if bad:
        print("\nMISMATCH")
        for b in bad:
            print("  " + b)
        return 1
    print(f"\n{a.lineage}/{a.key}: the re-run reproduces the frozen archive")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
