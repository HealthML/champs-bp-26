#!/bin/bash
#SBATCH --job-name=pool-all
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-cpu-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

# Limit: the three runs so far took 11 to 28 minutes.
# Step 4, CPU only: pool the all-patch embeddings of every test fold that is complete and not
# pooled yet (mean and maximum per slide). SCORE=1 also runs the fixed evaluation, which needs
# all five folds. Submit through scripts/specialize/submit.sh, after the embedding jobs:
#   NAMES="virchow2_lora ..." bash scripts/specialize/submit.sh --dependency=afterok:<job> \
#     scripts/specialize/pool_all.sbatch
set -euo pipefail
REPO="$PWD"
cd "${SNAP:-$REPO}"
export PYTHONPATH="$PWD/src"
PIXI="$HOME/.pixi/bin/pixi run --frozen --manifest-path $REPO/pyproject.toml"
$PIXI python -m bp26.specialize.pool_all pool --names $NAMES --workers 8
[ -z "${SCORE:-}" ] || $PIXI python -m bp26.specialize.pool_all score --names $NAMES
