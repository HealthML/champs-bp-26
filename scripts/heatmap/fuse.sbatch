#!/bin/bash
#SBATCH --job-name=fuse
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-gpu-batch
#SBATCH --constraint=ARCH:X86&GPU_SKU:A100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

# Trains the three small fuse networks (configs/heatmap.toml, fuse) on the patches and words written
# by `python -m bp26.fuse prepare 12`. Submitted again, it continues with the missing seeds.
set -euo pipefail
umask 077
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$HOME/.pixi/bin/pixi" run --frozen -e finetune-gpu python -m bp26.fuse train
