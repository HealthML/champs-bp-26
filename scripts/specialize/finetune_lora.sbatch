#!/bin/bash
#SBATCH --job-name=finetune-lora
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-gpu-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=30
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

# Supervised LoRA fine-tuning of a pathology encoder on CHAMPS tiles, then re-embedding and the
# fixed linear-probe evaluation (configs/specialize/finetune.toml). Submit from the repo root.
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi
# STEPS=embed re-embeds with the saved LoRA weights (sbatch --export=ALL,STEPS=embed ...).
~/.pixi/bin/pixi run --frozen -e finetune-gpu python -m bp26.specialize.finetune --steps ${STEPS:-train embed} "$@"
# The fixed evaluation writes parquet, which only the default environment can do.
~/.pixi/bin/pixi run --frozen python -m bp26.specialize.finetune --steps score "$@"
