#!/usr/bin/env bash
#SBATCH -J vlm_serve
#SBATCH -c 8
#SBATCH -t 08:00:00
#SBATCH --mem=120G
#SBATCH --gres=gpu:2
#SBATCH -o /scratch/ll5914/LabOS_ar/ar_agent/logs/serve_%j.out
#SBATCH -e /scratch/ll5914/LabOS_ar/ar_agent/logs/serve_%j.err
# Keep a VLM behind an OpenAI-compatible endpoint for the whole allocation.
# usage: sbatch [--gres=gpu:N] scripts/serve_vlm.sbatch [TP] [MODEL] [extra vllm args...]
# The endpoint is written to $LABAGENT_DEMOS/vlm_endpoint.json once the server answers.

set -euo pipefail
TP=${1:-2}; MODEL=${2:-Qwen/Qwen2.5-VL-72B-Instruct}
if [ $# -ge 2 ]; then shift 2; else shift $#; fi
PORT=$((8100 + SLURM_JOB_ID % 800))
echo "[INFO] vlm serve $(hostname):$PORT $MODEL tp=$TP $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader
export HF_HOME=/scratch/ll5914/huggingface
export HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/ll5914/tmp
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PATH=/scratch/ll5914/conda_envs/vllm/bin:$PATH
EP=/scratch/ll5914/labagent_demos/vlm_endpoint.json

vllm serve "$MODEL" --host 0.0.0.0 --port $PORT --tensor-parallel-size $TP --max-model-len 16384 \
  --limit-mm-per-prompt '{"image": 8}' --mm-processor-kwargs '{"max_pixels": 307200}' \
  --gpu-memory-utilization 0.92 --enable-prefix-caching "$@" &
PID=$!
trap 'kill $PID 2>/dev/null; grep -q "\"job\": \"$SLURM_JOB_ID\"" "$EP" 2>/dev/null && rm -f "$EP"' EXIT
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; do
  kill -0 $PID 2>/dev/null || { echo "[ERROR] server died"; exit 1; }
  sleep 10
done
printf '{"url": "http://%s:%s/v1", "model": "%s", "job": "%s", "since": "%s"}\n' \
  "$(hostname -f)" "$PORT" "$MODEL" "$SLURM_JOB_ID" "$(date -Iseconds)" > "$EP"
echo "[INFO] ready: $(cat $EP)"
wait $PID
