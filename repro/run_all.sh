#!/bin/bash
# Regenerate every figure and manuscript value for one evaluator lineage, then
# compare the values with the manuscript.
#
#   bash repro/run_all.sh            # fp32  -- the lineage the manuscript reports
#   bash repro/run_all.sh armB       # armB  -- the independently retrained evaluator
#
# Needs only this repository: no GPU, no checkpoint, no corpus download.
set -euo pipefail
cd "$(dirname "$0")"

export LINEAGE="${1:-fp32}"
echo "lineage: $LINEAGE"

for s in fig_violins fig_umap fig_sim_distribution fig_generation; do
    echo "== $s"
    python "scripts/$s.py"
done

echo "== compute_values"
python scripts/compute_values.py
echo "== check_values"
python scripts/check_values.py
