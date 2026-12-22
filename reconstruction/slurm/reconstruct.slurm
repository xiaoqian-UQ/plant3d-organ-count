#!/bin/bash
# Slurm template: reconstruct a plant list on one GPU node. Edit the lines marked EDIT, then from the repository root:
#   DATA=/path/to/images PLANTS=/path/to/plants.tsv OUT=/path/to/outputs sbatch reconstruction/slurm/reconstruct.slurm
# Re-submitting resumes (finished plants are skipped). Plants are not started in the last STOP_HOURS (default 3) h.
#SBATCH --job-name=recon
#SBATCH --account=YOUR_ACCOUNT          # EDIT
#SBATCH --partition=YOUR_GPU_PARTITION  # EDIT
#SBATCH --gres=gpu:1                    # EDIT: GPUs (several plants run per GPU, WORKERS_PER_GPU)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
export COLMAP=${COLMAP:-$REPO/env_colmap/bin/colmap} PY=${PY:-$REPO/env_colmap/bin/python}
END_STR=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null | head -1)
if [[ "$END_STR" =~ ^[0-9]{4}- ]]; then export STOP_AT=$(( $(date -d "$END_STR" +%s) - ${STOP_HOURS:-3} * 3600 )); fi
nvidia-smi -L
bash "$REPO/reconstruction/run_batch.sh"
