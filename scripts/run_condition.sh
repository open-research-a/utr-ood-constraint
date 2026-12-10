#!/bin/bash
# Re-run one condition end to end: GA search, then OOD scoring of the archive.
#
#   bash scripts/run_condition.sh <lineage> <key>
#   bash scripts/run_condition.sh fp32 knnpr-p95_seed42
#
# <key> is a file name in configs/runs/<lineage>/ without the .toml suffix.
# Needs a GPU, the checkpoint, and the reference cache.  About 45 min for the GA
# and 55 min for the scoring, at population 256 x 1000 generations.
set -euo pipefail
cd "$(dirname "$0")/.."

L="${1:?lineage: fp32 or armB}"
KEY="${2:?condition key, e.g. knnpr-p95_seed42}"
CFG="configs/runs/$L/$KEY.toml"
[ -f "$CFG" ] || { echo "no such config: $CFG" >&2; exit 1; }

case "$L" in
    fp32) OOD_CFG=configs/ood.toml;      CKPT=checkpoints/model_epoch199.pkl ;;
    armB) OOD_CFG=configs/ood_armB.toml; CKPT=armB/checkpoints/best.pt ;;
    *) echo "lineage must be fp32 or armB, got $L" >&2; exit 1 ;;
esac
[ -f "$CKPT" ] || { echo "missing checkpoint: $CKPT (see scripts/fetch/)" >&2; exit 1; }

export PYTHONPATH="src:${PYTHONPATH:-}"
ARCHIVE="runs/$L/$KEY"

echo "== GA: $CFG"
python -m utr_design.cli optimize --config "$CFG" --model-path "$CKPT"

echo "== OOD scoring: $ARCHIVE"
python -m utr_design.cli ood --archive-dir "$ARCHIVE" --config "$OOD_CFG"

echo "done: $ARCHIVE/ood/ood_scores.tsv"
