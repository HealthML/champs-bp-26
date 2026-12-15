#!/bin/bash
# Snapshot src/ and configs/ of HEAD, then sbatch with the snapshot as code: edits made while a
# job waits in the queue cannot change it. Usage: scripts/specialize/submit.sh <sbatch arguments>
set -euo pipefail
[ -z "$(git status --porcelain src configs)" ] || { echo "commit src/ and configs/ first" >&2; exit 1; }
export SNAP="$PWD/outputs/specialize/snapshots/$(git rev-parse --short HEAD)"
if [ ! -d "$SNAP" ]; then
  mkdir -p "$SNAP"
  git archive HEAD src configs | tar -x -C "$SNAP"
  ln -s "$PWD/outputs" "$SNAP/outputs"
  ln -s "$PWD/logs" "$SNAP/logs"
fi
sbatch "$@"
