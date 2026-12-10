#!/bin/bash
# Fetch the prebuilt OOD reference caches from this repository's GitHub release.
#
#   bash scripts/fetch/reference_cache.sh [fp32|armB|all]
#
# A cache holds the L2-normalised embeddings of one reference corpus plus the
# leave-one-out self-kNN percentiles.  It is what the OOD scoring reads; the
# corpora themselves are needed only to rebuild it (scripts/build_reference_cache.sh).
# Total 337 MB per lineage, too large for the git tree.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"

TAG="${REFCACHE_TAG:-reference-cache-v1}"
REPO="${REFCACHE_REPO:-open-research-a/utr-ood-constraint}"
WHICH="${1:-fp32}"

for L in $( [ "$WHICH" = all ] && echo "fp32 armB" || echo "$WHICH" ); do
    out="data/ood_reference_cache/$L"
    mkdir -p "$out"
    echo "fetching reference cache: $L"
    if ! curl -fL --retry 3 -o "$out/cache.tar.gz" \
        "https://github.com/$REPO/releases/download/$TAG/ood_reference_cache_$L.tar.gz"; then
        cat >&2 <<MSG
Could not download the $L reference cache from
    https://github.com/$REPO/releases/tag/$TAG
Set REFCACHE_REPO / REFCACHE_TAG if the release moved, or build the cache
locally (needs the corpora and a GPU, about one hour):
    bash scripts/build_reference_cache.sh $L
MSG
        exit 1
    fi
    tar -xzf "$out/cache.tar.gz" -C "$out" --strip-components=1
    rm -f "$out/cache.tar.gz"
    # The checksum file lists paths relative to the cache directory, so verify
    # from inside it.
    ( cd "$out" && sha256sum -c "$root/docs/checksums/ood_reference_cache_$L.sha256" )
    echo "reference cache ready: $out"
done
