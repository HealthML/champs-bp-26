#!/bin/bash
#SBATCH --job-name=read-ci
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-cpu-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

# Limit: the one run so far took 2 minutes.
# CPU only: error margins for the site / age / sex readout of pooled slide embeddings.
#   NAMES="virchow2 virchow2_lora_allcases ..." bash scripts/specialize/submit.sh \
#     scripts/specialize/read_ci.sbatch
set -euo pipefail
REPO="$PWD"
cd "${SNAP:-$REPO}"
export PYTHONPATH="$PWD/src"
"$HOME/.pixi/bin/pixi" run --frozen --manifest-path "$REPO/pyproject.toml" \
  python -m bp26.specialize.read_ci --names $NAMES
