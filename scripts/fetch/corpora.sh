#!/bin/bash
# Fetch the two OOD reference corpora and verify them against the copies every
# threshold in this package was computed from.
#
#   bash scripts/fetch/corpora.sh
#
# Sv (utrinsight_supervised_train) is fully reproducible from GEO.
# Pr (encoder_pretrain) is NOT: see docs/data_provenance.md.  The script reports
# that rather than substituting a different file, because the OOD thresholds are
# percentiles of the corpus and a different corpus silently moves them.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p data/utrlm data/GSE114002

PR="data/utrlm/Fivespecies_Cao_energy_structure_CaoEnergyNormalDist_255795sequence.fasta"
PR_SHA="061ad863a9fdd6750422e3b9abc1d733ab5b9a6416091a988ef1623d169a30fd"
SV="data/GSE114002/gse114002_merged.csv"
SV_SHA="2f2f9311a0ce19f9da0cccf0dd024bc9b4704239ecac424f5228a0fdd4408bf9"

check () {  # path sha label
    [ -f "$1" ] || return 1
    local got; got=$(sha256sum "$1" | cut -d' ' -f1)
    if [ "$got" = "$2" ]; then
        echo "verified: $3 ($1)"
        return 0
    fi
    echo "sha256 mismatch for $3: expected $2, got $got" >&2
    return 1
}

# --- Sv: GSE114002, Sample et al. ------------------------------------------
if ! check "$SV" "$SV_SHA" "Sv"; then
    echo "building Sv from GEO GSE114002 ..."
    bash scripts/fetch/gse114002.sh
    check "$SV" "$SV_SHA" "Sv"
fi

# --- Pr: UTR-LM pretraining sequences --------------------------------------
if ! check "$PR" "$PR_SHA" "Pr"; then
    cat >&2 <<'MSG'

Pr (encoder_pretrain) is missing.

The file this package's thresholds come from is UTR-LM's combined pretraining
corpus: 255,795 sequences, 214,349 from Ensembl five species interleaved with
41,446 from Cao et al.  No public deposit of that combined file has been found.
Zenodo 10.5281/zenodo.10621605 (CC-BY-4.0) carries only the five-species part
(214,349 sequences), and the UTR-LM GitHub repository carries no sequence data.

Two ways forward, in order of preference:

  1. Use the prebuilt reference cache instead -- it is what the OOD scoring
     actually reads:
         bash scripts/fetch/reference_cache.sh
     This reproduces every reported number without the corpus.  Only rebuilding
     the cache from sequences needs the corpus itself.

  2. Request the combined corpus from the UTR-LM authors
     (github.com/a96123155/UTR-LM) and place it at the path above.

Do NOT substitute the 214,349-sequence file: the OOD thresholds are percentiles
of this corpus, so a different corpus moves them without any error being raised.
MSG
    exit 1
fi
