#!/bin/bash
#SBATCH --job-name=score-then-fuse
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-gpu-batch
#SBATCH --constraint=ARCH:X86&GPU_SKU:A100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x-%j.out

# 1. Heat of 70 liver slides without documented steatosis (configs/heatmap.toml, fine_check).
# 2. Compares them with the 70 slides that have it (fat_or_not).
# 3. Only if that holds: trains the three small fuse networks (fuse) on the patches and words
#    written by `python -m bp26.fuse prepare 12`.
# Measured: reading 72 patches per second with 8 cores, about 70,000 patches. Submitted again, it
# continues with the missing slides and networks.
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/src"
run() { "$HOME/.pixi/bin/pixi" run --frozen -e finetune-gpu python "$@"; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run -m bp26.fine_check score 32 clear
run -m bp26.fat_or_not
if run -c 'import json, sys; sys.exit(not json.load(open("outputs/fat_or_not/report.json"))["holds"])'; then
    run -m bp26.fuse train
else
    echo "no training: slides with and without fat are not told apart"
fi
