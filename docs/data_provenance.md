# Reference corpora

The OOD score is a kNN distance to a reference corpus, and the threshold is a
percentile of that same corpus. Both therefore depend on the exact corpus, not
only on its description.

## Where the files must go

`data/utrlm/` and `data/GSE114002/` are not free choices. A reference cache
records the corpus path it was built from, and the OOD scoring compares that
path as part of the cache's identity: a cache built from a different corpus must
not be read as if it described this one. Moving the corpora elsewhere makes the
shipped caches fail the identity check, loudly, at startup.

| Label | In the paper | Sequences | sha256 |
|---|---|---|---|
| `encoder_pretrain` (Pr) | UTR-LM pretraining sequences; unlabelled native UTRs | 255,795 | `061ad863a9fdd675…` |
| `utrinsight_supervised_train` (Sv) | GSE114002, the MPRA the predictor was trained on | 432,563 | `2f2f9311a0ce19f9…` |

## Sv — reproducible

Built from two GEO libraries of GSE114002 (Sample et al. 2019):
`GSM3130435_egfp_unmod_1` (random 50-mers) and
`GSM4084997_varying_length_25to100`. `scripts/fetch/gse114002.sh` downloads them
and `scripts/gse114002/preprocess.py` produces `gse114002_merged.csv`, which the
fetch script then checks against the hash above.

## Pr — not reproducible from a public deposit

This is a documented gap, not an omission.

The corpus used is UTR-LM's combined pretraining FASTA: 255,795 sequences,
214,349 from Ensembl across five species interleaved with 41,446 from Cao et al.
The two groups are distinguishable by their headers (`|FiveSpecies|<species>|`
versus `|Cao|<value>`) and are interleaved rather than concatenated, so the file
is the authors' own combined artifact.

Searching for a public source of that file found:

| Source | Content |
|---|---|
| Zenodo 10.5281/zenodo.10621605 (CC-BY-4.0) | `Fivespecies_species_energy_structure_energyNormalDist_214349sequence.fasta` — the five-species part only, 214,349 sequences |
| github.com/a96123155/UTR-LM | model weights and notebooks; no sequence data |
| github.com/pansaichao/UTR_Insight | `Result/utr_lm/{human,random}_7600.fasta` only |

No deposit of the 255,795-sequence combined file was found.

**Do not substitute the 214,349-sequence file.** It is a subset with a different
size, so its self-kNN percentiles differ from the thresholds every Pr number in
this package is measured against, and nothing in the pipeline would raise an
error.

### What to do instead

The OOD scoring does not read the corpus; it reads the reference cache
(embeddings plus percentiles). `scripts/fetch/reference_cache.sh` downloads that
cache from this repository's `reference-cache-v1` release (337 MB per lineage)
and verifies every file against `docs/checksums/ood_reference_cache_<lineage>.sha256`;
the two archives themselves are listed in `docs/checksums/release_artifacts.sha256`.
So every reported number is reproducible without the corpus. Only rebuilding the
cache from sequences needs the corpus itself, and only for Pr.

To close the gap properly, request the combined corpus from the UTR-LM authors.
