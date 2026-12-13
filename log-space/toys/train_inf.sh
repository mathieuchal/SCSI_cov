#!/bin/bash
# The seven d=8 production runs with infinite data (M=inf) (step 1 of README.md), one training stage each with the
# cosine outer lr: k=0..1000, ar1 k=0..2000. (The versioned runs were trained in stages with a --resume option, since
# removed: k=0..700, then k=700..1000 (and k=1000..2000 for ar1) at a constant outer lr; they are retrained bit for bit
# only from git tag pre-callback-removal.)
# Architectures from paths.py (ARCH): MLP-4 w512, except iso_diag (MLP-4 w1024) and ar1 (ResNet-4 w1024).
# Outputs in results/log-space/toys_M=-1/, logs in ../logs/. One run at a time; a run whose _train.json is already on disk is
# skipped, so the script can be relaunched after an interruption (an interrupted run restarts from its beginning).
#
#   bash train_inf.sh                  (from log-space/toys; master log ../logs/train_inf.log)
#   bash train_inf.sh factor_d8_inf    (only the toys given)
#   DRY=1 bash train_inf.sh            (print the commands, run nothing)
set -euo pipefail
cd "$(dirname "$0")"
source ../.venv/bin/activate
R=results/log-space/toys_M=-1; L=../logs
mkdir -p $R $L
[ -z "${DRY:-}" ] && exec > >(tee -a $L/train_inf.log) 2>&1

run () {   # toy tag [toy_train args]
  T=$1; TAG=$2; shift 2; S=${T}_${TAG}
  if [ -f $R/${S}_train.json ]; then echo "=== $S already trained, skipped"; return; fi
  CMD="python toy_train.py --toy $T --tag $TAG $*"
  if [ -n "${DRY:-}" ]; then echo "$CMD > $L/${S}_train.log 2>&1"; return; fi
  echo "=== $S  $(date -u)"
  $CMD > $L/${S}_train.log 2>&1
}

TOYS=${*:-"iw_ri_d8_inf iw_nonri_d8_inf factor_d8_inf iso_diag_d8_inf ar1_d8_inf diag_d8_inf hetero_d8_inf"}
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
