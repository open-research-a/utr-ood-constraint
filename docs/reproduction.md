# Reproduction

Three tiers, each a superset of the one before.

## Tier 1 — figures and reported numbers

Self-contained. `repro/data/<lineage>/runs/` holds one gzipped table per
condition: 256,000 rows (256 individuals × 1,000 generations) with the
generation, the predicted MRL, the kNN distance to each reference corpus, and
the similarity to the reference sequence. `thresholds.json` holds the
leave-one-out self-kNN percentiles of both corpora, and `umap_coords.npz` the
fitted 2-D coordinates.

```sh
pip install -r requirements.txt
bash repro/run_all.sh fp32
bash repro/run_all.sh armB
```

Each run writes `repro/figures/<lineage>/` and `repro/results/<lineage>/`,
then compares the recomputed values with `repro/expected/paper_values.<lineage>.tsv`
and exits non-zero on any mismatch. Both are committed, so `git diff` after a
run shows whether anything moved.

A value matches when it equals the manuscript value after rounding to the
decimals the manuscript shows. Mismatches are reported, never fixed to agree.

| Lineage | Values | Result |
|---|---|---|
| fp32 | 56 | 56/56 match |
| armB | 56 | 54/54 match, 2 not applicable (pseudo-perplexity not measured for this lineage) |

## Tier 2 — re-score an archive

Recomputes the OOD distances from sequences, through the predictor's encoder.
This is the step that turns a sequence into the quantity the constraint acts on.

```sh
conda env create -f environment.yml && conda activate utr-ood-constraint
bash scripts/fetch/checkpoint.sh                  # 9 MB, hash-verified
bash scripts/fetch/reference_cache.sh fp32        # 337 MB
```

The reference cache holds the L2-normalised embeddings of both corpora plus
their self-kNN percentiles. Fetching it is the supported path; rebuilding it
from the corpora needs both corpora and about an hour of GPU time:

```sh
bash scripts/fetch/corpora.sh                     # see docs/data_provenance.md
bash scripts/build_reference_cache.sh fp32
```

Then, for one condition:

```sh
export PYTHONPATH=src
python -m utr_design.cli ood \
    --archive-dir runs/fp32/knnpr-p95_seed42 \
    --config configs/ood.toml
```

The scoring refuses to run if the cache was built with a different checkpoint,
precision or pooling than the config asks for: a cached vector and a fresh one
from a different encoder live in different spaces, and mixing them would corrupt
the distances silently rather than loudly.

## Tier 3 — re-run the search

```sh
bash scripts/run_condition.sh fp32 knnpr-p95_seed42
python scripts/verify_rerun.py fp32 knnpr-p95_seed42
```

`run_condition.sh` runs the GA from the config and then scores the archive;
`verify_rerun.py` compares the result with the frozen table in `repro/data/`.
The GA is seeded, so sequences and objectives are expected to match exactly;
the kNN distances go through a GPU forward pass and are compared with a
tolerance about a thousand times smaller than the p90 threshold.

All nineteen conditions are in `configs/runs/<lineage>/`. Ten of them carry an
`[ood_constraint]`; the other nine never reach the encoder during the search.

### What has been verified here

`fp32 / knnpr-p95_seed42` was re-run from a clean checkout and compared against
the frozen archive. The other eighteen conditions ship with their configs and
the same driver, but were not re-run for this package.

## Pseudo-perplexity

The paper reports that pseudo-perplexity (PPPL) fails to separate GA candidates
from the training distribution, which is why the kNN distance is used instead.
PPPL is not part of the OOD scoring, so `ood_scores.tsv` carries no such column;
the measurement is shipped separately as
`repro/data/fp32/pppl_base_seed42.tsv.gz` (all 256,000 individuals of Base seed
42) and `pppl_thresholds.json` (both corpora, in full). Re-measure with
`scripts/pppl/compute_pppl.py`.
