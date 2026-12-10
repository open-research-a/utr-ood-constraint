"""Compare the recomputed values with the manuscript values.

Reads results/<lineage>/values.tsv and expected/paper_values.<lineage>.tsv,
where the lineage comes from the LINEAGE environment variable (default fp32).

A value matches when it equals the manuscript value after rounding to the
number of decimals shown in the manuscript. Mismatches are reported, not fixed.
Writes results/check.tsv and exits with status 1 if any value mismatches.

Usage (from the package root):
    python scripts/check_values.py
    LINEAGE=armB python scripts/check_values.py
"""
from __future__ import annotations

import csv
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXPECTED, RESULTS_DIR  # noqa: E402


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main() -> None:
    values = {r["id"]: r["value"] for r in read(RESULTS_DIR / "values.tsv")}
    rows, n_bad, n_na = [], 0, 0
    for e in read(EXPECTED):
        q = Decimal(1).scaleb(-int(e["decimals"]))
        got = values.get(e["id"])
        shown = None if got is None else Decimal(got).quantize(q, rounding=ROUND_HALF_UP)
        # A blank expected value marks a quantity this lineage cannot produce at
        # all (pseudo-perplexity was retired; the enrichment ratio divides by a
        # count that is 0).  That is a documented gap, not a disagreement, so it
        # is reported as N/A and does not fail the check.  Every row of the
        # published package carries a value, so nothing changes there.
        if not e["expected"]:
            n_na += 1
            status = "N/A"
        else:
            ok = shown is not None and shown == Decimal(e["expected"]).quantize(q)
            n_bad += not ok
            status = "OK" if ok else "MISMATCH"
        rows.append([e["id"], e["location"], e["expected"], "" if shown is None else str(shown),
                     "" if got is None else got, status])
    with open(RESULTS_DIR / "check.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "location", "expected", "recomputed_rounded", "recomputed", "status"])
        w.writerows(rows)
    for r in rows:
        if r[-1] == "MISMATCH":
            print("MISMATCH", r[0], "expected", r[2], "got", r[3] or "(missing)")
        elif r[-1] == "N/A":
            print("N/A", r[0], "- not available for this lineage")
    print(f"{len(rows) - n_bad - n_na}/{len(rows) - n_na} values match"
          + (f" ({n_na} not applicable)" if n_na else ""))
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
