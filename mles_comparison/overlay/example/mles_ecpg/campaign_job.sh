#!/usr/bin/env bash
# One campaign job = one GPU. It starts its own Ollama on the GPU that SLURM gave it, makes runs
# FIRST..LAST of one condition and environment one after another, and stops Ollama when it ends.
# Completed runs are skipped, so the same command can be submitted again after an interruption.
#
# Submit from the MLES repository root (the log directory must exist before sbatch):
#   mkdir -p logs/campaign
#   sbatch --job-name=B_pend --nodelist=<node> --gres=gpu:1 --cpus-per-task=8 --time=7-00:00:00 \
#          --output=logs/campaign/slurm_%x_%j.out example/mles_ecpg/campaign_job.sh B Pendulum-v1 1 10
#
# Settings read from the environment, all optional:
#   MLES_REPO      root of the MLES checkout          default: the directory the job was submitted from
#   OLLAMA_BIN     the ollama program                 default: ollama, found on the PATH
#   OLLAMA_MODELS  model store of Ollama              default: Ollama's own
#   OLLAMA_PORT    port of this job's Ollama          default: derived from the job number
#   CONDA_SH       conda's etc/profile.d/conda.sh     when set, the job activates the environment
#   CONDA_ENV      named here (default llm4ad_mles); when CONDA_SH is unset the job runs in the
#                  environment it was submitted from
#
# Conditions:  A = MLES-text:  qwen3-coder:30b,       operators e1,e2,m1,m2,     4 parallel requests
#              B = full MLES:  qwen3-vl:32b-instruct, operators e1,e2,m1_M,m2_M, 1 request at a time
# Both use --thought-multiline and the run_ecpg.py defaults: population 16, 4 samplers, 4 evaluators,
# and the ECPG sample budget of the environment. Logs go to logs/campaign/<condition>/<environment>/.
set -u
[ $# -eq 4 ] || { echo "usage: campaign_job.sh <A|B> <environment> <first_run> <last_run>"; exit 2; }
COND=$1; ENV=$2; FIRST=$3; LAST=$4
case "$COND" in
  A) MODEL=qwen3-coder:30b;       OPS=e1,e2,m1,m2;     PARALLEL=4 ;;
  B) MODEL=qwen3-vl:32b-instruct; OPS=e1,e2,m1_M,m2_M; PARALLEL=1 ;;
  *) echo "unknown condition '$COND' (use A or B)"; exit 2 ;;
esac
REPO=${MLES_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
OLLAMA=${OLLAMA_BIN:-ollama}
stamp() { date '+%F %T'; }

cd "$REPO" || { echo "cannot enter $REPO"; exit 1; }
if [ -n "${CONDA_SH:-}" ]; then
  set +u
  # shellcheck disable=SC1090
  source "$CONDA_SH" && conda activate "${CONDA_ENV:-llm4ad_mles}" \
    || { echo "conda activation failed"; exit 1; }
  set -u
fi

JOB=${SLURM_JOB_ID:-local$$}
PORT=${OLLAMA_PORT:-$((21000 + ${SLURM_JOB_ID:-$$} % 9000))}
ROOT=logs/campaign/$COND
mkdir -p "$ROOT/$ENV"
echo "[$(stamp)] job $JOB on $(hostname): condition $COND, $ENV runs $FIRST..$LAST, model $MODEL, port $PORT"
echo "[$(stamp)] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  echo "[$(stamp)] STOP: SLURM gave this job no GPU (submit with --gres=gpu:1)"; exit 1
fi

if [ -n "${OLLAMA_MODELS:-}" ]; then export OLLAMA_MODELS; fi
export OLLAMA_HOST=127.0.0.1:$PORT OLLAMA_NUM_PARALLEL=$PARALLEL OLLAMA_KEEP_ALIVE=-1 OLLAMA_MAX_LOADED_MODELS=1
"$OLLAMA" serve > "$ROOT/ollama_${ENV}_$JOB.log" 2>&1 &
OPID=$!
trap 'kill $OPID 2>/dev/null; wait $OPID 2>/dev/null; echo "[$(stamp)] Ollama stopped, job ends"' EXIT

URL=http://127.0.0.1:$PORT
for _ in $(seq 1 60); do
  curl -sf "$URL/api/tags" > /dev/null && break
  kill -0 $OPID 2>/dev/null || { echo "[$(stamp)] STOP: Ollama exited at start, see $ROOT/ollama_${ENV}_$JOB.log"; exit 1; }
  sleep 2
done
curl -sf "$URL/api/tags" > /dev/null || { echo "[$(stamp)] STOP: Ollama did not answer in 120 s"; exit 1; }
curl -sf "$URL/api/show" -d "{\"model\":\"$MODEL\"}" > /dev/null \
  || { echo "[$(stamp)] STOP: model $MODEL not found in ${OLLAMA_MODELS:-the model store of Ollama}"; exit 1; }
echo "[$(stamp)] Ollama ready at $URL"

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
FAILED=0
for RUN in $(seq "$FIRST" "$LAST"); do
  TAG=$(printf %02d "$RUN")
  if grep -lq '"status": "completed"' "$ROOT/$ENV"/run_"$TAG"_*/run_done.json 2>/dev/null; then
    echo "[$(stamp)] $COND $ENV run $RUN already completed, skipping"; continue
  fi
  kill -0 $OPID 2>/dev/null || { echo "[$(stamp)] STOP: Ollama is no longer running"; exit 1; }
  echo "[$(stamp)] $COND $ENV run $RUN start"
  # shellcheck disable=SC2086
  nice -n 10 python3 -u example/mles_ecpg/run_ecpg.py --env "$ENV" --run "$RUN" --ollama-url "$URL" \
      --model "$MODEL" --operators "$OPS" --thought-multiline --log-root "$ROOT" --tag "campaign-$COND" \
      ${CAMPAIGN_EXTRA:-} >> "$ROOT/$ENV/run_$TAG.log" 2>&1
  DONE=$(ls -d "$ROOT/$ENV"/run_"$TAG"_* 2>/dev/null | tail -1)/run_done.json
  STATUS=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(d['status'], '| samples', d['samples_registered'], '| calls', d['llm_calls'], '| failed calls', d['llm_failures'],
      '| hours', round(d['elapsed_seconds'] / 3600, 2))" "$DONE" 2>/dev/null || echo "no run_done.json")
  echo "[$(stamp)] $COND $ENV run $RUN end: $STATUS"
  "$OLLAMA" ps 2>/dev/null | sed 's/^/    /'
  case "$STATUS" in
    completed*) FAILED=0 ;;
    *) FAILED=$((FAILED + 1))
       [ "$FAILED" -ge 2 ] && { echo "[$(stamp)] STOP: two runs in a row did not complete"; exit 1; } ;;
  esac
done
echo "[$(stamp)] all requested runs done"
