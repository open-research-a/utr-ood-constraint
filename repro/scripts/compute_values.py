"""Recompute the numbers quoted in the manuscript from data/runs/.

Every id this writes is defined in expected/paper_values.<lineage>.tsv, and
check_values.py compares the two.

Writes results/values.tsv (id, value). Definitions of each id are in
expected/paper_values.tsv. Percentages are written in percent.

Usage (from the package root):
    python scripts/compute_values.py
"""
from __future__ import annotations

import csv
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COL_MRL, COL_PPPL, COL_PR, COL_SIM, COL_SV, PR, SV,  # noqa: E402
                    RESULTS_DIR, knn_threshold, load_run, pppl_thresholds,
                    pppl_values, thresholds)

SEEDS = (42, 43, 44)
OUTEX_TAU = 8.28  # p95 of predicted MRL on the supervised training data (manuscript, OutEx)

TABLE_ROWS = [  # tab:threshold, in manuscript order
    ("base", "base_seed42"),
    ("knnpr_p90", "knnpr-p90_seed42"),
    ("knnpr_p95", "knnpr-p95_seed42"),
    ("knnpr_p99", "knnpr-p99_seed42"),
    ("knnsv_p90", "knnsv-p90_seed42"),
    ("knnsv_p95", "knnsv-p95_seed42"),
    ("knnsv_p99", "knnsv-p99_seed42"),
    ("sim_0.70", "sim-0.70_seed42"),
    ("sim_0.80", "sim-0.80_seed42"),
    ("sim_0.90", "sim-0.90_seed42"),
]


@lru_cache(maxsize=None)
def full(key):
    return load_run(key)


def last(key):
    df = full(key)
    return df[df["generation"] == df["generation"].max()]


def pct(mask) -> float:
    return 100.0 * float(np.mean(mask))


def main() -> None:
    v = {}
    t_pr95 = knn_threshold(PR)

    # --- 3.1 OOD score selection ---
    base_exceed = [pct(last(f"base_seed{s}")[COL_PR] > t_pr95) for s in SEEDS]
    v["s31_base_pr_p95_exceed_min"] = min(base_exceed)
    v["s31_base_pr_p95_exceed_max"] = max(base_exceed)
    v["s31_base_pr_p95_exceed_median"] = float(np.median(base_exceed))
    b42 = last("base_seed42")
    v["s31_base_pr_p90_exceed_seed42"] = pct(b42[COL_PR] > knn_threshold(PR, "p90"))
    v["s31_base_pr_p99_exceed_seed42"] = pct(b42[COL_PR] > knn_threshold(PR, "p99"))
    f42 = full("base_seed42")
    med = f42.groupby("generation")[COL_PR].median()
    v["s31_base_pr_knn_median_fold_gen1_to_last"] = med.iloc[-1] / med.loc[f42["generation"].min()]
    # Pseudo-perplexity is not part of the run tables.
    # A lineage may still carry it as a separate measurement (data/pppl_*.tsv.gz
    # plus data/pppl_thresholds.json); where it does not, the two ids below are
    # left out rather than filled in and check_values.py reports them as N/A.
    thr = thresholds()
    if COL_PPPL in f42.columns:
        for ref, name in ((PR, "pr"), (SV, "sv")):
            v[f"s31_base_pppl_within_p90_{name}_all_gen"] = pct(
                f42[COL_PPPL] <= thr[ref]["pseudo_perplexity"]["p90"]
            )
    elif (pppl := pppl_values("base_seed42")) is not None:
        pppl_thr = pppl_thresholds()
        if len(pppl) != len(f42):
            raise SystemExit(
                f"PPPL table has {len(pppl)} rows, base_seed42 has {len(f42)}"
            )
        for ref, name in ((PR, "pr"), (SV, "sv")):
            v[f"s31_base_pppl_within_p90_{name}_all_gen"] = pct(
                pppl <= pppl_thr[ref]["p90"]
            )
    else:
        print(f"{COL_PPPL} absent from data/runs/: skipping the 2 PPPL values")

    # --- 3.2 OOD constraints ---
    pr_mrl = [float(last(f"knnpr-p95_seed{s}")[COL_MRL].median()) for s in SEEDS]
    v["s32_knnpr_mrl_median_min"] = min(pr_mrl)
    v["s32_knnpr_mrl_median_max"] = max(pr_mrl)
    v["s32_knnpr_mrl_median_halfrange_pct"] = 100.0 * (max(pr_mrl) - min(pr_mrl)) / 2 / np.mean(pr_mrl)
    # Single-reference satisfaction, reported per reference corpus rather than as
    # a count inside both thresholds at once: that joint quantity describes a
    # relationship between the two corpora in one checkpoint's embedding space,
    # not a property of the method.  No ratio is reported either -- one seed's
    # Base count inside the Sv threshold is 0, so a ratio would be undefined.
    for ref, name, col in ((PR, "pr", COL_PR), (SV, "sv", COL_SV)):
        thr_ref = knn_threshold(ref)
        base_inside = [pct(last(f"base_seed{s}")[col] <= thr_ref) for s in SEEDS]
        v[f"s32_base_inside_{name}_p95_median"] = float(np.median(base_inside))
        v[f"s32_base_inside_{name}_p95_min"] = min(base_inside)
        v[f"s32_base_inside_{name}_p95_max"] = max(base_inside)
        constrained = "knnpr" if ref == PR else "knnsv"
        v[f"s32_{constrained}_inside_{name}_p95_min"] = min(
            pct(last(f"{constrained}-p95_seed{s}")[col] <= thr_ref) for s in SEEDS
        )

    # --- 3.4 output extrapolation guard ---
    ox = last("outex-p95_seed42")
    v["s34_outex_mrl_below_tau"] = pct(ox[COL_MRL] < OUTEX_TAU)
    v["s34_outex_pr_knn_median"] = float(ox[COL_PR].median())
    v["s34_knnpr_pr_knn_median"] = float(last("knnpr-p95_seed42")[COL_PR].median())
    v["s34_knnsv_pr_knn_median"] = float(last("knnsv-p95_seed42")[COL_PR].median())

    # --- 3.6 similarity ---
    v["s36_sim_mrl_median"] = float(last("sim-0.80_seed42")[COL_MRL].median())
    ms = last("mosim-0.80_seed42")
    v["s36_mosim_pr_p95_exceed"] = pct(ms[COL_PR] > t_pr95)
    v["s36_mosim_identity_1"] = pct(np.isclose(ms[COL_SIM], 1.0))

    # --- tab:threshold ---
    for name, key in TABLE_ROWS:
        d = last(key)
        v[f"tab_{name}_mrl"] = float(d[COL_MRL].median())
        v[f"tab_{name}_pr_knn"] = float(d[COL_PR].median())
        v[f"tab_{name}_sv_knn"] = float(d[COL_SV].median())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "values.tsv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "value"])
        for k, x in v.items():
            w.writerow([k, repr(float(x))])
    print(f"Wrote {len(v)} values to {out}")


if __name__ == "__main__":
    main()
