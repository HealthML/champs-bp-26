#!/bin/bash
#SBATCH --job-name=probes
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-cpu-batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
[[ "$(pwd -P)" == "$(realpath "$HOME")/"* ]] || exit 1
export PATH="$HOME/.pixi/bin:$PATH"
if [[ -x "$PWD/bin/pixi" ]]; then
    export PATH="$PWD/bin:$PATH" XDG_CACHE_HOME="$PWD/.cache" PIXI_HOME="$PWD/.pixi-home"
fi
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MPLBACKEND=Agg
pixi -q run --frozen python -m bp26.probing "$@"
