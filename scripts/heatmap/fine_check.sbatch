#!/bin/bash
#SBATCH --job-name=fine-check
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-gpu-batch
#SBATCH --constraint=ARCH:X86&GPU_SKU:A100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out

# Mean text heat of every tissue quarter of 70 liver slides (configs/heatmap.toml, fine_check).
# GROUP=fatty (default) or clear: with or without documented steatosis. Last run: 15 min.
# Reading runs at 5 to 10 patches per second and slide. Stops itself when the measured speed would
# exceed max_minutes; submitted again, it continues with the slides that are missing.
set -euo pipefail
umask 027
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$HOME/.pixi/bin/pixi" run --frozen -e finetune-gpu python -m bp26.fine_check score 32 "${GROUP:-fatty}"
