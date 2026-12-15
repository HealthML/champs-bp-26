#!/bin/bash
# Usage from the repository root: sbatch scripts/attribute_detection.sbatch STEP
# STEP: confounds (~10 min) | attributes (~11 min) | size-control (~5 min) | all
#SBATCH --job-name=attribute-detection
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-cpu-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=attribute-detection-%j.log

set -euo pipefail
export OMP_NUM_THREADS=8

pixi run --frozen python -m bp26.attribute_detection "$@"
