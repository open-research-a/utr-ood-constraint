#!/bin/bash
# Fetch UTR-LM's released pretraining weights, used to warm-start arm B.
#
#   bash scripts/fetch/utrlm_weights.sh
#
# Needed only to retrain arm B from scratch; the trained checkpoint itself is in
# armB/checkpoints/best.pt.  The file is GPL-3.0 (github.com/a96123155/UTR-LM).
set -euo pipefail
cd "$(dirname "$0")/../.."

NAME="ESM2SISS_FS4.22_fiveSpeciesCao_6layers_16heads_128embedsize_4096batchToks_lr1e-05_supervisedweight1.0_structureweight1.0_MLMLossMin_epoch115.pkl"
URL="https://github.com/a96123155/UTR-LM/raw/main/Model/Pretrained/$NAME"
OUT="checkpoints/utrlm_pretrain_epoch115.pkl"
WANT="1aaddcf323e92c8785eef0afafa19d30b7f7422d057a9fa6eb7a14c89275fb91"

mkdir -p checkpoints
if [ -f "$OUT" ] && [ "$(sha256sum "$OUT" | cut -d' ' -f1)" = "$WANT" ]; then
    echo "already present and verified: $OUT"
    exit 0
fi
echo "fetching UTR-LM pretraining weights"
curl -fL --retry 3 -o "$OUT.part" "$URL"
GOT=$(sha256sum "$OUT.part" | cut -d' ' -f1)
if [ "$GOT" != "$WANT" ]; then
    rm -f "$OUT.part"
    echo "sha256 mismatch: expected $WANT, got $GOT" >&2
    exit 1
fi
mv "$OUT.part" "$OUT"
echo "verified: $OUT ($WANT)"
