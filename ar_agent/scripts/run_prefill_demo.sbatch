#!/usr/bin/env bash
#SBATCH -J demo_prefill
#SBATCH -c 8
#SBATCH -t 01:00:00
#SBATCH --mem=120G
#SBATCH --gres=gpu:2
#SBATCH -o /scratch/ll5914/LabOS_ar/ar_agent/logs/prefill_%j.out
#SBATCH -e /scratch/ll5914/LabOS_ar/ar_agent/logs/prefill_%j.err
# usage: sbatch scripts/run_prefill_demo.sbatch Exp0 [--quant fp8] [--force]

set -euo pipefail
echo "[INFO] demo prefill $(hostname) $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader
export HF_HOME=/scratch/ll5914/huggingface
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/ll5914/tmp
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PATH=/scratch/ll5914/conda_envs/vllm/bin:$PATH
export LABAGENT_DEMOS=/scratch/ll5914/labagent_demos

cd /scratch/ll5914/LabOS_ar/ar_agent
/scratch/ll5914/conda_envs/vllm/bin/python -u scripts/prefill_demo.py --tp 2 "$@"
echo "[INFO] Done at $(date)"
