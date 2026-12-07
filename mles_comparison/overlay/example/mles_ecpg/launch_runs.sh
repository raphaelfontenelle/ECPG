#!/usr/bin/env bash
# Serial, idempotent launcher: runs FIRST..LAST of one environment, one after another.
# A run counts as done only if its run_done.json says "completed"; failed runs are retried.
# Usage: bash example/mles_ecpg/launch_runs.sh <env> <first_run> <last_run> <ollama_url> [extra args...]
# Example (Ollama serving on port 11434):
#   nohup bash example/mles_ecpg/launch_runs.sh Pendulum-v1 1 8 http://localhost:11434 \
#         > logs/launch_pend_07.log 2>&1 < /dev/null &
set -u
ENV=$1; FIRST=$2; LAST=$3; URL=$4; shift 4
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "logs/mles_ecpg/$ENV"
for RUN in $(seq "$FIRST" "$LAST"); do
  TAG=$(printf %02d "$RUN")
  if grep -lq '"status": "completed"' logs/mles_ecpg/"$ENV"/run_"$TAG"_*/run_done.json 2>/dev/null; then
    echo "[$(date +%H:%M:%S)] $ENV run $RUN already completed, skipping"; continue
  fi
  echo "[$(date +%H:%M:%S)] $ENV run $RUN start"
  nice -n 10 python3 example/mles_ecpg/run_ecpg.py --env "$ENV" --run "$RUN" --ollama-url "$URL" "$@" \
    2>&1 | tee -a "logs/mles_ecpg/$ENV/run_$TAG.log"
  echo "[$(date +%H:%M:%S)] $ENV run $RUN end"
done
