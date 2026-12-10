#!/bin/bash
# Rebuild the Sv reference corpus (utrinsight_supervised_train) from GEO.
#
# GSE114002 is the MPRA of Sample et al.  The two libraries the corpus is built
# from are downloaded individually rather than through the 431 MB RAW archive.
set -euo pipefail
cd "$(dirname "$0")/../.."
RAW="data/GSE114002/raw"
mkdir -p "$RAW" data/GSE114002

base="https://ftp.ncbi.nlm.nih.gov/geo/samples"
fetch () {  # gsm_dir file
    local out="$RAW/$2"
    [ -f "$out" ] && { echo "have $2"; return; }
    echo "fetching $2"
    curl -fL --retry 3 -o "$out.gz" "$base/$1/suppl/$2.gz"
    gunzip -f "$out.gz"
}
fetch GSM3130nnn/GSM3130435 GSM3130435_egfp_unmod_1.csv
fetch GSM4084nnn/GSM4084997 GSM4084997_varying_length_25to100.csv

python scripts/gse114002/preprocess.py --input-dir "$RAW" --out-dir data/GSE114002
echo "wrote data/GSE114002/gse114002_merged.csv"
