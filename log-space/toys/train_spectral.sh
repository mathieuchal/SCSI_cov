#!/bin/bash
# The two spectral-chart runs (charts.Spec: the conditional law of the eigenvalues, eigenvectors drawn given Ce), M=inf,
# iw_ri_d8_inf and iso_diag_d8_inf (rotationally invariant priors), with the hyperparameters of the former spectra-space
# runs (ARGS: Follmer SDE with sigma=1 and 50 steps, standardized head, MLP-4 w256, init raw, 2 threads):
#   training     one stage each (cosine outer lr): iw_ri k=0..120, iso_diag k=0..240
#   log-score    trajectory over every checkpoint at J=2e5, then best_k (the last checkpoint, as every M=inf run) at J=2e6
#   W1           trajectory over every checkpoint and best_k
#   energy       best_k
# Tag spectral_follmer; outputs in results/spectra-space/toys_M=-1/ (the run, and at best_k the entry
# "scsi_spectral_follmer" of {toy}_logscore.json, _W1.json and _energy.json), logs in ../logs/. The oracle and IW-ML
# references are those of log-space (evaluate.py copy_references: same pairs, seed 1000, and test tasks). A run already
# trained is skipped and the evaluations are resumable.
#
#   bash train_spectral.sh             (from log-space/toys; master log ../logs/train_spectral.log)
#   DRY=1 bash train_spectral.sh       (print the commands, run nothing)
set -euo pipefail
cd "$(dirname "$0")"
source ../.venv/bin/activate
R=results/spectra-space/toys_M=-1; L=../logs
mkdir -p $R $L
[ -z "${DRY:-}" ] && exec > >(tee -a $L/train_spectral.log) 2>&1
TAG=spectral_follmer
ARGS="--encoding spectral --sampler sde --sigma 1.0 --n_steps 50 --head standardized --init raw --hidden 256 --depth 4 --threads 2"
TOYS="iw_ri_d8_inf,iso_diag_d8_inf"
declare -A N_OUTER=([iw_ri_d8_inf]=120 [iso_diag_d8_inf]=240)

run () {   # command log
  if [ -n "${DRY:-}" ]; then echo "$1 > $L/$2 2>&1"; return; fi
  echo "=== $1  $(date -u)"
  $1 > $L/$2 2>&1
}

echo "=== start $(date -u)"
for T in ${TOYS//,/ }; do
  S=${T}_${TAG}; K=${N_OUTER[$T]}
  if [ -f $R/${S}_k${K}.pt ]; then echo "=== $S (k=0..$K) already trained, skipped"; continue; fi
  run "python toy_train.py --toy $T --tag $TAG $ARGS --n_outer $K" ${S}_train.log
done
E="--toys $TOYS --tag $TAG --space spectra-space"
run "python evaluate.py logscore $E --ks all --select_seed 1000 --J_select 200000" logscore_${TAG}.log
run "python evaluate.py w1 $E --ks all" W1_${TAG}.log
run "python evaluate.py energy $E" energy_${TAG}.log
echo "=== all done $(date -u)"
