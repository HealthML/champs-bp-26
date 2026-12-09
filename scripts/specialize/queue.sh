#!/bin/bash
# Queue one GPU run on a lane; a lane runs one job at a time, so N lanes use at most N GPUs.
# Usage: bash scripts/specialize/queue.sh <lane> <time> [VAR=value ...] -- <module arguments>
# VAR: MODULE, STEPS, SCORE of gpu_run.sbatch. GRES=gpu:a100:1 pins a GPU type, CONSTRAINT=<features>
# chooses the nodes, DEADLINE=<time> drops a job that cannot end by then.
# AFTER=<jobid> also waits for that job. Run from the repo root.
LANE=$1; TIME=$2; shift 2
ENVS=()
while [ "$1" != "--" ]; do ENVS+=("$1"); shift; done; shift
DEP=singleton
[ -n "${AFTER:-}" ] && DEP="afterany:$AFTER,singleton"
env "${ENVS[@]}" bash scripts/specialize/submit.sh ${GRES:+--gres=$GRES} ${CONSTRAINT:+--constraint="$CONSTRAINT"} ${DEADLINE:+--deadline=$DEADLINE} --time=$TIME -J sp-l$LANE --dependency=$DEP --comment="${ENVS[*]} $*" scripts/specialize/gpu_run.sbatch "$@"
