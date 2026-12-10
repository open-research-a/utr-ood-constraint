# utr-ood-constraint

Reproduction package for *Distribution (OOD) constraints in genetic-algorithm
5′ UTR design*.

A genetic algorithm driven by a learned translation-efficiency predictor drifts
out of the predictor's training distribution as it optimises. This repository
contains the search, the out-of-distribution (OOD) scoring, the predictor, and
the frozen results, so that the paper's figures and numbers can be regenerated
and the method itself can be re-run.

## What you can reproduce, and what it costs

| Tier | What | Needs | Time |
|---|---|---|---|
| 1 | Every figure and every reported number, from the frozen per-individual results | this repository only | minutes, CPU |
| 2 | Re-score an archive's OOD distances with the evaluator | + checkpoint, reference cache, GPU | ~55 min per condition |
| 3 | Re-run the genetic algorithm from the config | + the above | ~45 min per condition |

Tier 1 is self-contained: `repro/data/` holds all 256,000 individuals of each of
the 19 conditions (predicted MRL, kNN distance to both references, similarity),
so no model, no download and no GPU are involved.

```sh
git clone https://github.com/open-research-a/utr-ood-constraint.git
cd utr-ood-constraint
pip install -r requirements.txt
bash repro/run_all.sh          # 56 values, 4 figures; exits 0 when all match
bash repro/run_all.sh armB     # the same against the independently retrained evaluator
```

For tiers 2 and 3, see [docs/reproduction.md](docs/reproduction.md).

## Evaluator lineages

The predictor is UTR-Insight (Pan et al. 2025). Two lineages are shipped.

| Lineage | Evaluator | Role |
|---|---|---|
| `fp32` | the authors' published checkpoint, run through our clean-room encoder at fp32 | **the lineage the paper reports** |
| `armB` | a checkpoint retrained from public data only, also fp32 | independent evaluator; robustness check |

The published checkpoint's weights are **not redistributed here**. They are
fetched from the original repository and verified by hash
(`scripts/fetch/checkpoint.sh`). The retrained checkpoint ships in `armB/`,
which is licensed GPL-3.0 rather than Apache-2.0: its encoder was warm-started
from UTR-LM's GPL-3.0 release, and that directory carries its own `LICENSE` and
`NOTICE` so the terms travel with the weights.

Both lineages run the encoder at fp32, which is the precision at which the
embedding — and therefore the OOD score — is reproducible across
implementations. See [docs/precision.md](docs/precision.md).

## Layout

```
src/utr_design/          genetic algorithm, OOD scoring, UMAP projection
src/utrinsight_clean/    clean-room reimplementation of the MRL predictor
configs/
  ood.toml               OOD scoring: encoder, kNN, reference corpora
  ood_armB.toml          the same against the retrained evaluator
  runs/fp32/, runs/armB/ one config per condition (19 each)
repro/                   tier 1: frozen results, figures, manuscript values
  data/<lineage>/        per-individual results, thresholds, UMAP coordinates
  expected/              the manuscript's values, per lineage
  scripts/               figure and value scripts (shared by both lineages)
scripts/
  fetch/                 checkpoint, corpora, reference cache
  run_condition.sh       re-run one condition (GA + scoring)
  verify_rerun.py        compare a re-run with the frozen archive
  pppl/                  pseudo-perplexity, the OOD score the paper rejects
armB/                    the retrained checkpoint (GPL-3.0)
tests/                   the predictor's unit tests
docs/
```

## Licence

Apache-2.0 (`LICENSE`), except `armB/`, which is GPL-3.0 (`armB/LICENSE`). The
code loads checkpoints as data at run time and does not incorporate them. See
`NOTICE` for the third-party material and its provenance.

## Scope

Out of scope, and absent here: the conceptual figure, the PDF typesetting, and
the correlation between structural accessibility and OOD score in §3.5 of the
paper, which needs the raw embeddings rather than the per-individual tables.
Everything the figures and the reported numbers depend on is included.

## Citation

If you use this repository, please cite:

> Yamaguchi, R., Mori, C., and Inoue, S. (2026). Distribution-Constrained
> Optimization for Reliable ML-Guided 5′UTR Sequence Design. *bioRxiv*
> 2026.08.03.742388. <https://doi.org/10.64898/2026.08.03.742388>

```bibtex
@article{Yamaguchi2026utrood,
  author    = {Yamaguchi, Ryohei and Mori, Chinatsu and Inoue, Sota},
  title     = {Distribution-Constrained Optimization for Reliable ML-Guided 5'UTR Sequence Design},
  journal   = {bioRxiv},
  year      = {2026},
  doi       = {10.64898/2026.08.03.742388},
  elocation-id = {2026.08.03.742388},
  publisher = {Cold Spring Harbor Laboratory},
  url       = {https://www.biorxiv.org/content/early/2026/08/07/2026.08.03.742388}
}
```
