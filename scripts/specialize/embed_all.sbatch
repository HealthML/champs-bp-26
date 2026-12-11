#!/bin/bash
#SBATCH --job-name=embed-all
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-gpu-batch
#SBATCH --constraint=ARCH:X86&(GPU_SKU:A100|GPU_SKU:RTXPRO6000)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# Step 5: embed every patch of the slides that fold $FOLD tests, with that fold's large and small
# encoder, into one HDF5 per slide on the CHAMPS share. Reading the slides is the limit (about
# 9 patches per second and CPU), hence 32 CPUs. A job that runs out of time continues where it
# stopped when submitted again. Submit through scripts/specialize/week.sh allpatches.
# MODEL_FOLD=0 embeds with the runs of fold 0 instead: the encoders trained on all cases.
set -euo pipefail
umask 027
REPO="$PWD"
cd "${SNAP:-$REPO}"
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$HOME/.pixi/bin/pixi" run --frozen --manifest-path "$REPO/pyproject.toml" -e finetune-gpu \
  python -m bp26.specialize.embed_all --fold "$FOLD" ${MODEL_FOLD:+--model-fold $MODEL_FOLD} --runs $RUNS --names $NAMES
