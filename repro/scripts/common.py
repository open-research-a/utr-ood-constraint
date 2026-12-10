"""Shared paths and loaders for the reproduction package."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Which evaluator produced the archives being summarised.  Both lineages use the
# same scripts; only the inputs and the manuscript values differ.
#
#   fp32  the published checkpoint run through the clean-room encoder at fp32.
#         This is the lineage the manuscript reports.
#   armB  a checkpoint retrained from public data only, also at fp32.  An
#         independent evaluator, used as a robustness check.
#
# docs/precision.md explains why the encoder runs at fp32.
LINEAGES = ("fp32", "armB")
LINEAGE = os.environ.get("LINEAGE", "fp32")
if LINEAGE not in LINEAGES:
    raise SystemExit(f"LINEAGE must be one of {LINEAGES}, got {LINEAGE!r}")

DATA = ROOT / "data" / LINEAGE
FIG_DIR = ROOT / "figures" / LINEAGE
RESULTS_DIR = ROOT / "results" / LINEAGE
EXPECTED = ROOT / "expected" / f"paper_values.{LINEAGE}.tsv"

LAST_GEN = 1000
COL_MRL = "obj_translation"
COL_PPPL = "pseudo_perplexity"
COL_PR = "knn_distance__encoder_pretrain"
COL_SV = "knn_distance__utrinsight_supervised_train"
COL_SIM = "similarity"

PR = "encoder_pretrain"
SV = "utrinsight_supervised_train"


def load_run(key: str, last_gen_only: bool = False) -> pd.DataFrame:
    df = pd.read_csv(DATA / "runs" / f"{key}.tsv.gz", sep="\t")
    if last_gen_only:
        df = df[df["generation"] == LAST_GEN].reset_index(drop=True)
    return df


def pppl_values(key: str) -> pd.Series | None:
    """Per-individual PPPL for one run, if the package carries the measurement.

    PPPL is not part of the OOD score tables, so it is exported separately by
    scripts/export/export_pppl.py.  Absent in lineages that never measured it.
    """
    path = DATA / f"pppl_{key}.tsv.gz"
    if not path.exists():
        return None
    return pd.read_csv(path, sep="\t")["pppl"]


def pppl_thresholds() -> dict | None:
    path = DATA / "pppl_thresholds.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def thresholds() -> dict:
    return json.loads((DATA / "thresholds.json").read_text())


def knn_threshold(ref: str, q: str = "p95") -> float:
    return thresholds()[ref]["knn_distance"][q]
