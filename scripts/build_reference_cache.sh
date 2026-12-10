#!/bin/bash
# Build the OOD reference caches from the corpora (embeddings + self-kNN
# percentiles).  Needs a GPU and both corpora; about one hour, dominated by the
# leave-one-out kNN over 432,563 sequences.
#
#   bash scripts/build_reference_cache.sh [fp32|armB]
set -euo pipefail
cd "$(dirname "$0")/.."

L="${1:-fp32}"
case "$L" in
    fp32) CFG=configs/ood.toml ;;
    armB) CFG=configs/ood_armB.toml ;;
    *) echo "lineage must be fp32 or armB, got $L" >&2; exit 1 ;;
esac

export PYTHONPATH="src:${PYTHONPATH:-}"
python -m utr_design.cli build-ood-cache --config "$CFG"
