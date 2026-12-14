#!/bin/bash
# Evaluation of the factor-space runs (train_factor.sh), next to log-space: the references (oracle, IW-ML) are those of
# log-space (evaluate.py copy_references), on the same pairs (seed 1000, as the M=inf log-space files) and test tasks.
#   log-score  trajectory on the grid at J=2e5 (as the spectral runs), value at best_k at J=2e6
#   W1, energy trajectory (W1) and value at best_k
# Logs in ../logs/factor-space/.
#
#   bash eval_factor.sh          (from log-space/toys)
set -euo pipefail
cd "$(dirname "$0")"
source ../.venv/bin/activate
L=../logs/factor-space
mkdir -p $L
exec > >(tee -a $L/eval_factor.log) 2>&1
echo "=== start $(date -u)"
python evaluate.py logscore --space factor-space --select_seed 1000 --J_select 200000 > $L/logscore.log 2>&1
echo "=== log-score done $(date -u)"
python evaluate.py w1 --space factor-space > $L/W1.log 2>&1
echo "=== W1 done $(date -u)"
python evaluate.py energy --space factor-space > $L/energy.log 2>&1
echo "=== all done $(date -u)"
