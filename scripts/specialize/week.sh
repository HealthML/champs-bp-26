#!/bin/bash
# The GPU runs agreed for 9 to 13 Dec 2026, one stage per call. Run from the repo root:
#   bash scripts/specialize/week.sh <stage> [model]
# DRY=1 prints the queue commands instead of submitting. Every stage needs Ivaylo's go-ahead.
# Fair use: two lanes, so at most two jobs at once; no B200. Large encoders take the first
# free A100 or RTX PRO 6000, small ones an A100.
# Stage     what it answers                                               jobs  limit per job
# encoders  Virchow2 and H-optimus-0 as starting encoders, fold 0         2     2 h
# folds     five folds of the chosen encoder, 128 patches                 5     4 h
# distill   one SP22M per fold from the encoders of `folds`               5     1.5 h
# sites     the gain on a site the encoder never saw, all seven sites     7     3.5 h
# seeds     two more training seeds of both models on fold 0              2+2   4 h / 1.5 h
# full      one encoder and one SP22M trained on all cases, for use       1+1   4 h / 1.5 h
# allpatches  every patch of every slide, large and small model (step 5)  5     12 h, 32 CPUs
# clam      last year's CLAM-MB over all patches of each encoder, and      4     1.25 to 3 h, 144G
#           on the 128-patch samples to price the five-model mix
# After `folds` and `distill`: python -m bp26.specialize.assemble final --tiles 128
set -euo pipefail
STAGE=${1:?stage}
MODEL=${2:-kaiko-ai/midnight}
RECIPE="lora_targets=all epochs=3 case_clean=1 train_minutes=150"
SMALL="model=MountSinaiCompPath/SP22M case_clean=1 eval_tiles=128 embed_slides=16"
S=/sc/scratch/$USER/specialize
NODES='ARCH:X86&GLB_SCRATCH'
LARGE_NODES="$NODES&(GPU_SKU:A100|GPU_SKU:RTXPRO6000)"
SMALL_NODES="$NODES&GPU_SKU:A100"
q() {
  if [ -n "${DRY:-}" ]; then echo "CONSTRAINT=$CONSTRAINT queue.sh $*"; else bash scripts/specialize/queue.sh "$@"; fi
}
large() { CONSTRAINT=$LARGE_NODES q "$@"; }
small() { CONSTRAINT=$SMALL_NODES q "$@"; }
case $STAGE in
  encoders)
    lane=1
    for m in hf-hub:paige-ai/Virchow2 hf-hub:bioptimus/H-optimus-0; do
      large $lane 02:00:00 -- --model $m --tag start_$(basename $m | tr 'A-Z' 'a-z') --set $RECIPE
      lane=$((lane + 1))
    done ;;
  folds)
    for k in 0 1 2 3 4; do
      large $((k % 2 + 1)) 04:00:00 -- --fold $k --model $MODEL --tag final --eval-tiles 128 \
        --set $RECIPE
    done ;;
  distill)
    for k in 0 1 2 3 4; do
      small $((k % 2 + 1)) 01:30:00 MODULE=distill -- --tag sp22m_final \
        --set $SMALL fold=$k teacher=$S/final_fold$k/tiles_tuned_128.npy
    done ;;
  sites)
    for k in 0 1 2 3 4 5 6; do
      large $((k % 2 + 1)) 03:30:00 -- --fold $k --model $MODEL --tag loso --eval-tiles 128 \
        --set design=loso_nested $RECIPE
    done ;;
  seeds)
    for s in 1 2; do
      large $s 04:00:00 -- --fold 0 --model $MODEL --tag final_s$s --eval-tiles 128 \
        --set $RECIPE seed=$s
      small $s 01:30:00 MODULE=distill -- --tag sp22m_final_s$s \
        --set $SMALL fold=0 seed=$s teacher=$S/final_fold0/tiles_tuned_128.npy
    done ;;
  full)  # the student waits on the same lane until its teacher has finished
    large 1 04:00:00 -- --model $MODEL --tag final_full --eval-tiles 128 --set design=full $RECIPE
    small 1 01:30:00 MODULE=distill -- --tag sp22m_final_full \
      --set $SMALL design=full teacher=$S/final_full_fold0/tiles_tuned_128.npy ;;
  allpatches)
    for k in 0 1 2 3 4; do
      export FOLD=$k RUNS="final sp22m_final" NAMES="virchow2_lora sp22m_from_virchow2_lora"
      if [ -n "${DRY:-}" ]; then echo "FOLD=$k sbatch -J sp-l$((k % 2 + 1)) embed_all.sbatch"; continue; fi
      bash scripts/specialize/submit.sh -J sp-l$((k % 2 + 1)) --dependency=singleton \
        scripts/specialize/embed_all.sbatch
    done ;;
  clam)  # lane, sources, memory, limit; the fine-tuned and the frozen Virchow2 go first
    c() {
      if [ -n "${DRY:-}" ]; then echo "SOURCES=\"$2\" sbatch -J sp-l$1 --mem=$3 --time=$4 clam_all.sbatch"; return; fi
      SOURCES="$2" bash scripts/specialize/submit.sh -J sp-l$1 --dependency=singleton --mem=$3 \
        --time=$4 scripts/specialize/clam_all.sbatch
    }
    # Limits: the runtimes measured on 14 Dec 2026 (1 h 40, 44 min, 56 min, 2 h 05) plus a margin.
    c 1 "virchow2" 144G 02:30:00
    c 2 "virchow2_lora" 144G 01:15:00
    c 2 "tiles:virchow2 tiles:final mix:final" 56G 01:30:00
    c 1 "sp22m_from_virchow2_lora vit5m_from_virchow2_lora" 56G 03:00:00 ;;
  *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
