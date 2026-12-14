#!/bin/bash
# Evaluation of the factor-space runs (train_factor.sh), next to log-space: the references (oracle, IW-ML) are those of
# log-space (evaluate.py copy_references), on the same pairs and test tasks.
#   log-score  trajectory at J=2e5, value at best_k at J=2e6. M=inf: the grid, selection and report pairs both of seed
#              1000 (as the M=inf log-space files), best_k the last checkpoint. M=5000 (DATA=M5000): every checkpoint,
#              selection pairs 2000, report pairs 2001, best_k the argmax of the trajectory (as the M=5000 log-space runs)
#   W1, energy trajectory (W1) and value at best_k
# Logs in ../logs/factor-space/ (M=5000: ../logs/factor-space/M=5000/).
#
#   bash eval_factor.sh             (from log-space/toys)
#   DATA=M5000 bash eval_factor.sh
set -euo pipefail
cd "$(dirname "$0")"
source ../.venv/bin/activate
DATA=${DATA:-inf}
if [ "$DATA" = M5000 ]; then L=../logs/factor-space/M=5000; SEL=""; else L=../logs/factor-space; SEL="--select_seed 1000"; fi
mkdir -p $L
D="--data $DATA --space factor-space"
exec > >(tee -a $L/eval_factor.log) 2>&1
echo "=== start $(date -u)"
python evaluate.py logscore $D $SEL --J_select 200000 > $L/logscore.log 2>&1
echo "=== log-score done $(date -u)"
python evaluate.py w1 $D > $L/W1.log 2>&1
echo "=== W1 done $(date -u)"
python evaluate.py energy $D > $L/energy.log 2>&1
echo "=== all done $(date -u)"
