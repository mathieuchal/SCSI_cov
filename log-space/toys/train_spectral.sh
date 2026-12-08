#!/bin/bash
# The two spectral-chart runs (scsi.Spec: the conditional law of the eigenvalues, eigenvectors drawn given Ce), M=inf,
# iw_ri_d8_inf and iso_diag_d8_inf (rotationally invariant priors), with the hyperparameters of the former spectra-space
# runs (paths.SPECTRAL_ARGS: Follmer SDE with sigma=1 and 50 steps, standardized head, MLP-4 w256, init raw):
#   training     one stage each (cosine outer lr, no resume): iw_ri k=0..120, iso_diag k=0..240
#   log-score    trajectory over every checkpoint at J=2e5, then best_k (the last checkpoint, as every M=inf run) at J=2e6
#   W1           trajectory over every checkpoint and best_k
# Tag paths.SPECTRAL_TAG; outputs in results/toys_M=-1/ (log-score and W1 at best_k: entry "scsi_spectral_follmer" of
# {toy}_logscore.json and {toy}_W1.json, next to the production run's "scsi"), logs in ../logs/. The oracle and IW-ML
# references are those of the production runs (same pairs and test tasks): run toy_logscore_oracle.py and
# toy_W1_oracle.py first. A run already trained is skipped and the evaluations are resumable.
#
#   bash train_spectral.sh             (from log-space/toys; master log ../logs/train_spectral.log)
#   DRY=1 bash train_spectral.sh       (print the commands, run nothing)
set -euo pipefail
cd "$(dirname "$0")"
source ../.venv/bin/activate
R=results/toys_M=-1; L=../logs
mkdir -p $R $L
[ -z "${DRY:-}" ] && exec > >(tee -a $L/train_spectral.log) 2>&1
TAG=$(python -c "import paths; print(paths.SPECTRAL_TAG)")
ARGS=$(python -c "import paths; print(paths.SPECTRAL_ARGS)")
TOYS="iw_ri_d8_inf,iso_diag_d8_inf"
TH="--threads 2"                                                    # as the spectra-space runs

run () {   # command log
  if [ -n "${DRY:-}" ]; then echo "$1 > $L/$2 2>&1"; return; fi
  echo "=== $1  $(date -u)"
  $1 > $L/$2 2>&1
}

echo "=== start $(date -u)"
for T in ${TOYS//,/ }; do
  S=${T}_${TAG}; K=$(python -c "import paths; print(paths.SPECTRAL[paths.base('$T')])")
  if [ -f $R/${S}_k${K}.pt ]; then echo "=== $S (k=0..$K) already trained, skipped"; continue; fi
  run "python toy_train.py --toy $T --tag $TAG $ARGS $TH --n_outer $K" ${S}_train.log
done
run "python toy_logscore_scsi.py --toys $TOYS --tag $TAG --J 200000 --no_report" logscore_${TAG}_trajectory.log
run "python toy_logscore_scsi.py --toys $TOYS --tag $TAG --ks best" logscore_${TAG}_best.log
run "python toy_W1_scsi.py --toys $TOYS --tag $TAG" W1_${TAG}.log
echo "=== all done $(date -u)"
