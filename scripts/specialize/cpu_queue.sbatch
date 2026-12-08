#!/bin/bash
#SBATCH --job-name=specialize-cpu
#SBATCH --account=sci-lippert-bp2026cl1
#SBATCH --partition=pot-hpi-cpu-batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

# CPU experiments on the cached Virchow2 tiles, six lanes in parallel. Each run appends one line
# per result to outputs/specialize/results.jsonl and logs to logs/queue-<name>.log.
set -uo pipefail
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
run() {
  name=$1; shift
  ~/.pixi/bin/pixi run --frozen python -m bp26.specialize.tile_level "$@" --name "$name" --threads 6 \
    > "logs/queue-$name.log" 2>&1 || echo "$name failed"
}
both="--designs fivefold loso_nested"
contrast="--batch 256 --epochs 30 --lr 1e-3"
run virchow2_attention attention --designs fivefold --distill &
run virchow2_attention_loso attention --designs loso_nested --distill &
run virchow2_attention_adversary attention $both --adversary 0.3 &
run virchow2_attention_all_labels attention --designs fivefold --all-labels &
run virchow2_contrast contrast $both $contrast &
run virchow2_contrast_within_site contrast $both $contrast --within-site &
wait
grep -h '^{' logs/queue-*.log | cut -c1-400
