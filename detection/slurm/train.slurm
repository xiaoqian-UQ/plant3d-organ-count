#!/bin/bash
# Slurm template: fine-tune YOLO (detection/finetune/train.py). From the repository root:
#   DATA=/path/dataset/data_val.yaml NAME=ft1 sbatch detection/slurm/train.slurm
#   (2 GPUs: sbatch --gres=gpu:2 --export=ALL,DEVICE=0,1,BATCH=16,DATA=...,NAME=... detection/slurm/train.slurm)
#SBATCH --job-name=yolo_ft
#SBATCH --account=YOUR_ACCOUNT          # EDIT
#SBATCH --partition=YOUR_GPU_PARTITION  # EDIT
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G                      # validation of ~1500 tiles needs > 64 GB RAM
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}; PY=${PY:-python}
[ -n "${CV2_HEADLESS:-}" ] && export PYTHONPATH=$CV2_HEADLESS${PYTHONPATH:+:$PYTHONPATH}
export YOLO_CONFIG_DIR=${YOLO_CONFIG_DIR:-$REPO/.ultralytics} PYTHONUNBUFFERED=1
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}     # avoids a DDP hang on some multi-GPU nodes
$PY "$REPO/detection/finetune/train.py" --weights "${START:-$REPO/weights/chickpea_ft1.pt}" --data "$DATA" \
    --name "${NAME:-ft}" --project "${PROJECT:-$REPO/runs}" --device "${DEVICE:-0}" --batch "${BATCH:-16}" \
    --epochs "${EPOCHS:-40}" --lr0 "${LR0:-0.0003}"
