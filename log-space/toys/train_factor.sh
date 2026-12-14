#!/bin/bash
# The six d=8 toys of the tables in factor-space: SC-SI transports the Cholesky factor of C (--encoding chol;
# backend/charts.Chol), one training stage each with the cosine outer lr. Architectures and tags of the log-space
# production runs (paths.ARCH).
#   M=inf  (default)     k=0..1000, ar1 k=0..2000   -> results/factor-space/toys_M=-1/,   logs ../logs/factor-space/
#   M=5000 (DATA=M5000)  k=0..700, as train_M5000.sh -> results/factor-space/toys_M=5000/, logs ../logs/factor-space/M=5000/
# One run at a time; a run whose _train.json is already on disk is skipped (and toy_train.py refuses to overwrite a run).
#
#   bash train_factor.sh                 (from log-space/toys; master log train_factor.log in the logs folder)
#   DATA=M5000 bash train_factor.sh      (the finite-data runs)
#   bash train_factor.sh factor_d8_inf   (only the toys given)
#   DRY=1 bash train_factor.sh           (print the commands, run nothing)
set -euo pipefail
cd "$(dirname "$0")"
source ../.venv/bin/activate
DATA=${DATA:-inf}
if [ "$DATA" = M5000 ]; then R=results/factor-space/toys_M=5000; L=../logs/factor-space/M=5000; else R=results/factor-space/toys_M=-1; L=../logs/factor-space; fi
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

TOYS=${*:-"factor_d8_$DATA iw_ri_d8_$DATA iw_nonri_d8_$DATA iso_diag_d8_$DATA diag_d8_$DATA ar1_d8_$DATA"}
echo "=== start $(date -u)"
for T in $TOYS; do
  TAG=$(python -c "import paths; print(paths.tag('$T'))")
  K=1000; [ "$DATA" = M5000 ] && K=700
  case $T in
    iso_diag_d8_*) run $T $TAG --n_outer $K --hidden 1024 ;;
    ar1_d8_*)      run $T $TAG --n_outer $([ "$DATA" = M5000 ] && echo 700 || echo 2000) --arch resnet --hidden 1024 ;;
    *)             run $T $TAG --n_outer $K ;;
  esac
done
echo "=== all done $(date -u)"
