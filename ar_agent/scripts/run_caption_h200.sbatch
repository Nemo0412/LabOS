#!/usr/bin/env bash
#SBATCH -J fb_content
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH --mem=200G
#SBATCH --gres=gpu:2
#SBATCH -o /scratch/ll5914/LabOS_ar/ar_agent/logs/caption_%j.out
#SBATCH -e /scratch/ll5914/LabOS_ar/ar_agent/logs/caption_%j.err

set -euo pipefail
echo "[INFO] step content captions $(hostname) $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader
export HF_HOME=/scratch/ll5914/huggingface
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TMPDIR=/scratch/ll5914/tmp
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PATH=/scratch/ll5914/conda_envs/vllm/bin:$PATH
export LABAGENT_DATA=/scratch/ll5914/hf_finebio_interrupt
export FINEBIO_ACTIONS=/scratch/ll5914/Labos/Llava/data/FineBio/action_annotations

cd /scratch/ll5914/LabOS_ar/ar_agent
/scratch/ll5914/conda_envs/vllm/bin/python -u scripts/caption_steps.py --tp 2 "$@"
echo "[INFO] Done at $(date)"
