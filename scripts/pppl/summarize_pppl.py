"""Reference percentiles and GA exceedance rates from the raw PPPL tables.

The reference percentiles come from whatever reference set each run scored:
"clean" and "armB" sampled 2,000 pretraining sequences, "clean_full" took all
255,795 of them, and "clean_sv_full" all 432,563 supervised ones.  The two full
runs are what validate the implementation -- 438.0 against the published cache's
437.3 for the pretraining p90, 73.8 against 72.8 for the supervised one -- while
the sampled runs are for comparing the two lineages.

Usage (from utr-design/):
    python scripts/pppl/summarize_pppl.py > results/pppl/pppl_summary.tsv
"""
from __future__ import annotations

import collections
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_PREFIX = "reference_"
TAGS = ("clean", "clean_full", "clean_sv_full", "armB")


def main() -> None:
    print("\t".join(
        ["lineage", "source", "n", "median", "max", "ref_p90", "ref_p95", "ref_p99",
         "pct_above_p90", "pct_above_p95", "pct_above_p99"]
    ))
    for tag in TAGS:
        path = ROOT / f"results/pppl/pppl_{tag}.tsv"
        if not path.exists():
            print(f"# missing: {path}")
            continue
        rows: dict[str, list[float]] = collections.defaultdict(list)
        with open(path) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                rows[row["source"]].append(float(row["pppl"]))
        reference_key = next(k for k in rows if k.startswith(REFERENCE_PREFIX))
        ref = np.array(rows[reference_key])
        ref = ref[np.isfinite(ref)]
        p90, p95, p99 = np.percentile(ref, [90, 95, 99])
        for source, values in rows.items():
            v = np.array(values)
            v = v[np.isfinite(v)]
            print("\t".join([
                tag, source, str(len(v)),
                f"{np.median(v):.4g}", f"{v.max():.4g}",
                f"{p90:.4g}", f"{p95:.4g}", f"{p99:.4g}",
                f"{100 * np.mean(v > p90):.1f}",
                f"{100 * np.mean(v > p95):.1f}",
                f"{100 * np.mean(v > p99):.1f}",
            ]))


if __name__ == "__main__":
    main()
