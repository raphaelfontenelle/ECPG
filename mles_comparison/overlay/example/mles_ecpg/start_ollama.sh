#!/usr/bin/env bash
# Start one Ollama server pinned to one GPU, keeping the model resident and serving
# several requests in parallel. Run inside tmux on the GPU node.
# Usage: bash example/mles_ecpg/start_ollama.sh <gpu_index> <port> [model_to_preload] [parallel]
# Example: bash example/mles_ecpg/start_ollama.sh 0 11434 qwen3-coder:30b
# Optional settings from the environment: OLLAMA_BIN (default: ollama on the PATH), OLLAMA_MODELS
# (default: Ollama's own model store), OLLAMA_LOG_DIR (default: the current directory).
set -u
GPU=$1; PORT=$2; MODEL=${3:-}; PARALLEL=${4:-4}
if [ -n "${OLLAMA_MODELS:-}" ]; then export OLLAMA_MODELS; fi
export OLLAMA_HOST=0.0.0.0:$PORT
export CUDA_VISIBLE_DEVICES=$GPU
export OLLAMA_NUM_PARALLEL=$PARALLEL  # concurrent requests (4 on 32 GB cards; use 1 on 24 GB cards)
export OLLAMA_KEEP_ALIVE=-1          # never unload the model between requests
export OLLAMA_MAX_LOADED_MODELS=1
LOG=${OLLAMA_LOG_DIR:-.}/ollama_$(hostname)_gpu${GPU}_p${PORT}.log
echo "Ollama on $(hostname) GPU $GPU port $PORT, log $LOG"
if [ -n "$MODEL" ]; then
  ( sleep 8; curl -sf http://localhost:$PORT/api/generate -d "{\"model\":\"$MODEL\",\"prompt\":\"ok\",\"stream\":false}" >/dev/null && echo "model $MODEL preloaded" ) &
fi
exec "${OLLAMA_BIN:-ollama}" serve 2>&1 | tee -a "$LOG"
