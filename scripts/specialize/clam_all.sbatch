#!/bin/bash
#SBATCH --job-name=clam-all
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-gpu-batch
#SBATCH --constraint=ARCH:X86&GLB_SCRATCH&GPU_SKU:A100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=144G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out

# Attention pooling over all patches (bp26.specialize.clam_all): last year's CLAM-MB, five folds,
# lung and liver, on each source of $SOURCES in turn, then the fixed evaluation.
#   SOURCES="virchow2_lora" bash scripts/specialize/submit.sh scripts/specialize/clam_all.sbatch
# The patches of one organ are held in memory: 144G for 2560 dimensions (lung is 121 GB); pass
# --mem=56G for the small encoders and the 128-patch samples. A job that runs out of time
# continues with the folds it has not finished when submitted again.
# Measured on an A100, per source: 0.7 to 1.7 h for 2560 dimensions over all patches (mostly
# loading), about 1 h for a small encoder, about 20 min for a 128-patch sample. Set --time to that
# plus a margin.
set -euo pipefail
REPO="$PWD"
cd "${SNAP:-$REPO}"
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PIXI="$HOME/.pixi/bin/pixi run --frozen --manifest-path $REPO/pyproject.toml"
for source in $SOURCES; do
  $PIXI -e finetune-gpu python -m bp26.specialize.clam_all --source "$source" --steps train
  # The fixed evaluation writes parquet, which only the default environment can do.
  $PIXI python -m bp26.specialize.clam_all --source "$source" --steps score
done
