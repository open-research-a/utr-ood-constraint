#!/bin/bash
# Fetch the published UTR-Insight checkpoint and verify it byte for byte.
#
# This repository does not redistribute the original authors' weights.  The
# upstream repository states no licence, so it is fetched from source and
# checked against the hash every number in this package was produced with.
#
#   bash scripts/fetch/checkpoint.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

URL="https://github.com/pansaichao/UTR_Insight/raw/main/Model/utr_insight/model_epoch199.pkl"
OUT="checkpoints/model_epoch199.pkl"
WANT="48a97ed71eb228fa217674d0f2e0e91a75b7ea4c48036ad8434b7a52480a5445"

mkdir -p checkpoints
if [ -f "$OUT" ] && [ "$(sha256sum "$OUT" | cut -d' ' -f1)" = "$WANT" ]; then
    echo "already present and verified: $OUT"
    exit 0
fi

echo "fetching $URL"
curl -fL --retry 3 -o "$OUT.part" "$URL"
GOT=$(sha256sum "$OUT.part" | cut -d' ' -f1)
if [ "$GOT" != "$WANT" ]; then
    rm -f "$OUT.part"
    echo "sha256 mismatch." >&2
    echo "  expected $WANT" >&2
    echo "  got      $GOT" >&2
    echo "The upstream file has changed, or the download was truncated. Stopping:" >&2
    echo "a different checkpoint would silently change every number here." >&2
    exit 1
fi
mv "$OUT.part" "$OUT"
echo "verified: $OUT ($WANT)"
