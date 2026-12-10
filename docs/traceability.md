# Traceability

What each reported artifact is produced from, and at which tier.

## Figures

| Figure | Paper | Script | Inputs | Tier |
|---|---|---|---|---|
| Distribution comparison (violins) | Fig. violins | `repro/scripts/fig_violins.py` | `repro/data/<L>/runs/*.tsv.gz`, `thresholds.json` | 1 |
| UMAP of the candidate distribution | Fig. umap | `repro/scripts/fig_umap.py` | `repro/data/<L>/umap_coords.npz` | 1 |
| Similarity distribution | Fig. sim_distribution | `repro/scripts/fig_sim_distribution.py` | `repro/data/<L>/runs/*.tsv.gz` | 1 |
| kNN distance per generation | Fig. generation | `repro/scripts/fig_generation.py` | `repro/data/<L>/runs/*.tsv.gz` | 1 |
| Conceptual figure (abstract) | Fig. abstract | — | drawn by hand | out of scope |

`umap_coords.npz` holds coordinates, not the fitted model: PCA(50) → UMAP is
fitted on the two reference corpora combined (255,795 + 432,563 sequences) and
the candidates are projected onto that fixed system. Refitting it is a tier-2
operation (`python -m utr_design.cli umap`), because it needs the reference
embeddings.

## Reported numbers

All 56 values of each lineage are recomputed by `repro/scripts/compute_values.py`
from `repro/data/<lineage>/` and compared against
`repro/expected/paper_values.<lineage>.tsv`, whose `description` column defines
each quantity and whose `decimals` column sets the rounding the comparison uses.

| Group | Paper | Count |
|---|---|---|
| `tab_*` threshold sensitivity table | `tab:threshold` | 30 |
| `s32_*` OOD constraint | §3.2 | 11 |
| `s31_*` OOD score selection | §3.1 | 8 |
| `s34_*` similarity as constraint vs objective | §3.4 | 4 |
| `s36_*` similarity as constraint vs objective, candidate distribution | §3.6 | 3 |

The correlation between the two reference corpora, and the count of candidates
satisfying both thresholds at once, are not reported: they describe the geometry
of one checkpoint's embedding space rather than a property of the method, and
they do not survive a change of evaluator (Pearson r = 0.94 under the published
checkpoint, 0.64 under arm B).

Out of scope and absent: the PCA variance explained and the §3.5 accessibility
correlation, both of which need the embeddings and the accessibility values
rather than the per-individual tables.

## Conditions

Nineteen runs, from `configs/runs/<lineage>/`.

| Purpose | Conditions | Seeds |
|---|---|---|
| Figures and most reported numbers | Base, KNN-Pr p95, KNN-Sv p95, OutEx, Sim 0.80, MO-Acc, MO-Sim | 42 |
| Seed reproducibility | Base, KNN-Pr p95, KNN-Sv p95 | 43, 44 |
| Threshold sensitivity | KNN-Pr p90/p99, KNN-Sv p90/p99, Sim 0.70/0.90 | 42 |

`docs/source_manifest.tsv` lists every file here with its sha256 and whether it
is a verbatim copy of the authors' working code or was modified for publication,
and what the modification was.

`repro/data/<lineage>/MANIFEST.tsv` records, for every shipped table, the sha256
of the artifact it was exported from and the sha256 of the shipped file itself, so
a reader can check that the two match what the authors' runs produced.
