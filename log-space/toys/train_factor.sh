#!/bin/bash
# The six d=8 toys of the tables with infinite data (M=inf), in factor-space: SC-SI transports the Cholesky factor of C
# (--encoding chol; backend/charts.Chol), one training stage each with the cosine outer lr: k=0..1000, ar1 k=0..2000.
# Architectures and tags of the log-space production runs (paths.ARCH). Outputs in results/factor-space/toys_M=-1/,
# logs in ../logs/factor-space/. One run at a time; a run whose _train.json is already on disk is skipped (and
# toy_train.py refuses to overwrite a run).
#
#   bash train_factor.sh                 (from log-space/toys; master log ../logs/factor-space/train_factor.log)
#   bash train_factor.sh factor_d8_inf   (only the toys given)
#   DRY=1 bash train_factor.sh           (print the commands, run nothing)
set -euo pipefail
cd "$(dirname "$0")"
source ../.venv/bin/activate
R=results/factor-space/toys_M=-1; L=../logs/factor-space
mkdir -p $R $L
[ -z "${DRY:-}" ] && exec > >(tee -a $L/train_factor.log) 2>&1

run () {   # toy tag [toy_train args]
  T=$1; TAG=$2; shift 2; S=${T}_${TAG}
  if [ -f $R/${S}_train.json ]; then echo "=== $S already trained, skipped"; return; fi
  CMD="python toy_train.py --toy $T --tag $TAG --encoding chol $*"
  if [ -n "${DRY:-}" ]; then echo "$CMD > $L/${S}_train.log 2>&1"; return; fi
  echo "=== $S  $(date -u)"
  $CMD > $L/${S}_train.log 2>&1
}

TOYS=${*:-"factor_d8_inf iw_ri_d8_inf iw_nonri_d8_inf iso_diag_d8_inf diag_d8_inf ar1_d8_inf"}
echo "=== start $(date -u)"
for T in $TOYS; do
  TAG=$(python -c "import paths; print(paths.tag('$T'))")
  case $T in
    iso_diag_d8_inf) run $T $TAG --n_outer 1000 --hidden 1024 ;;
    ar1_d8_inf)      run $T $TAG --n_outer 2000 --arch resnet --hidden 1024 ;;
    *)               run $T $TAG --n_outer 1000 ;;
  esac
done
echo "=== all done $(date -u)"
