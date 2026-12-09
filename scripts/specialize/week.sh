#!/bin/bash
# The GPU runs proposed for 9 to 13 Dec 2026, one stage per call. Run from the repo root:
#   bash scripts/specialize/week.sh <stage> [model]
# DRY=1 prints the queue commands instead of submitting. Lanes 1 to 4 keep it at four GPUs.
# Stage        what it answers                                               GPU-hours
# students128  the five existing SP22M students on 128 tiles                 1
# sites        the gain on a site the encoder never saw, all seven sites     5
# encoders     other starting encoders on fold 0 (two need `hf auth login`)  5
# folds        five folds of the chosen encoder, 128 tiles                   5 to 10
# distill      one SP22M per fold from the encoders of `folds`               4 to 7
# seeds        two more training seeds of both models on fold 0              6
# full         one encoder and one SP22M trained on all cases, for use       3
# After `folds` and `distill`: python -m bp26.specialize.assemble final --tiles 128
set -euo pipefail
STAGE=${1:?stage}
MODEL=${2:-kaiko-ai/midnight}
RECIPE="lora_targets=all epochs=3 case_clean=1"
SMALL="model=MountSinaiCompPath/SP22M case_clean=1 eval_tiles=128 embed_slides=16"
S=/sc/scratch/$USER/specialize
export GRES=${GRES-gpu:b200:1}  # Midnight is 2.7 times slower on an A100; GRES= takes any GPU
q() {
  if [ -n "${DRY:-}" ]; then echo "queue.sh $*"; else bash scripts/specialize/queue.sh "$@"; fi
}
case $STAGE in
  students128)
    for k in 0 1 2 3 4; do
      GRES='' q $((k % 4 + 1)) 00:30:00 MODULE=distill STEPS=embed -- --tag sp22m_from_mn_e6_t24 \
        --set model=MountSinaiCompPath/SP22M fold=$k eval_tiles=128 embed_slides=16
    done ;;
  sites)
    for k in 0 1 2 3 4 5 6; do
      q $((k % 4 + 1)) 01:15:00 -- --fold $k --model $MODEL --tag loso \
        --set design=loso_nested $RECIPE
    done ;;
  encoders)
    lane=1
    for m in medarc/Midnight-12k-SPECTRA hf-hub:bioptimus/H-optimus-0 hf-hub:paige-ai/Virchow2; do
      q $lane 02:00:00 "STEPS=frozen train embed" "SCORE=score-frozen score" -- --model $m \
        --tag start_$(basename $m | tr 'A-Z' 'a-z') --set $RECIPE
      lane=$((lane + 1))
    done ;;
  folds)
    for k in 0 1 2 3 4; do
      q $((k % 4 + 1)) 02:00:00 -- --fold $k --model $MODEL --tag final --eval-tiles 128 \
        --set $RECIPE
    done ;;
  distill)
    for k in 0 1 2 3 4; do
      GRES='' q $((k % 4 + 1)) 01:30:00 MODULE=distill -- --tag sp22m_final \
        --set $SMALL fold=$k teacher=$S/final_fold$k/tiles_tuned_128.npy
    done ;;
  seeds)
    for s in 1 2; do
      q $s 02:00:00 -- --fold 0 --model $MODEL --tag final_s$s --eval-tiles 128 \
        --set $RECIPE seed=$s
      GRES='' q $((s + 2)) 01:30:00 MODULE=distill -- --tag sp22m_final_s$s \
        --set $SMALL fold=0 seed=$s teacher=$S/final_fold0/tiles_tuned_128.npy
    done ;;
  full)  # the student waits on the same lane until its teacher has finished
    q 1 02:00:00 -- --model $MODEL --tag final_full --eval-tiles 128 --set design=full $RECIPE
    GRES='' q 1 01:30:00 MODULE=distill -- --tag sp22m_final_full \
      --set $SMALL design=full teacher=$S/final_full_fold0/tiles_tuned_128.npy ;;
  *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
