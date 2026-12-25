#!/bin/bash
#SBATCH --job-name=fine-check
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-gpu-batch
#SBATCH --constraint=ARCH:X86&GPU_SKU:A100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out

# Mean text heat of every tissue quarter of liver slides (configs/heatmap.toml, fine_check).
# GROUP=fatty (default) or clear: 70 slides with or without documented steatosis, 15 min.
# GROUP=new: the 36 unused slides of fuse.new_slides, about 8 min.
# 8 cores read as fast as 32 (about 100 patches per second). Stops itself when the measured speed
# would exceed max_minutes; submitted again, it continues with the slides that are missing.
set -euo pipefail
umask 027
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$HOME/.pixi/bin/pixi" run --frozen -e finetune-gpu python -m bp26.fine_check score 32 "${GROUP:-fatty}"
