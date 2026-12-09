#!/bin/bash
#SBATCH --job-name=specialize
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-gpu-batch
#SBATCH --constraint=ARCH:X86&GLB_SCRATCH
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out

# One GPU run of bp26.specialize: fine-tuning (default) or MODULE=distill, then the fixed
# evaluation. Settings: configs/specialize/finetune.toml. Submit from the repo root through
# scripts/specialize/submit.sh, which pins the code of a queued job to a commit.
set -euo pipefail
REPO="$PWD"
cd "${SNAP:-$REPO}"
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PIXI="$HOME/.pixi/bin/pixi run --frozen --manifest-path $REPO/pyproject.toml"
MODULE="bp26.specialize.${MODULE:-finetune}"
# STEPS and SCORE choose the GPU steps and the scoring steps (see --steps of the module);
# SCORE=none skips scoring.
$PIXI -e finetune-gpu python -m "$MODULE" --steps ${STEPS:-train embed} "$@"
# The fixed evaluation writes parquet, which only the default environment can do.
[ "${SCORE:-score}" = none ] || $PIXI python -m "$MODULE" --steps ${SCORE:-score} "$@"
