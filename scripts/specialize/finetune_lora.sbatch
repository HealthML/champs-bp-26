#!/bin/bash
#SBATCH --job-name=finetune-lora
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-gpu-batch
#SBATCH --constraint=ARCH:X86
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out

# Supervised fine-tuning of a pathology encoder on CHAMPS tiles, then re-embedding and the fixed
# evaluation (configs/specialize/finetune.toml). Submit from the repo root, best through
# scripts/specialize/submit.sh, which pins the code of a queued job to a commit.
set -euo pipefail
REPO="$PWD"
cd "${SNAP:-$REPO}"
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PIXI="$HOME/.pixi/bin/pixi run --frozen --manifest-path $REPO/pyproject.toml"
# STEPS=embed re-embeds with the saved weights (STEPS=embed scripts/specialize/submit.sh ...).
$PIXI -e finetune-gpu python -m bp26.specialize.finetune --steps ${STEPS:-train embed} "$@"
# The fixed evaluation writes parquet, which only the default environment can do.
$PIXI python -m bp26.specialize.finetune --steps score "$@"
