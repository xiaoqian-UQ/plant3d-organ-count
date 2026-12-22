#!/bin/bash
# Slurm template: 3D counting + traits of one set (CPU only), e.g. after the YOLO array job:
#   DATASET=/path/dataset SET=set1 PRED=/path/yolo_set1 RUN=/path/counts_set1 \
#     sbatch --dependency=afterok:<yolo_jobid> counting/slurm/count.slurm
#SBATCH --job-name=count3d
#SBATCH --account=YOUR_ACCOUNT          # EDIT
#SBATCH --partition=YOUR_CPU_PARTITION  # EDIT
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}; PY=${PY:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY "$REPO/counting/count3d.py" predict --dataset "$DATASET" --set "$SET" --pred "$PRED" --out "$RUN" \
    --params "${PARAMS:-$REPO/configs/chickpea_ft1.json}" --workers "${SLURM_CPUS_PER_TASK:-16}" ${GT:+--gt "$GT"}
$PY "$REPO/counting/traits.py" --dataset "$DATASET" --set "$SET" --run "$RUN" --workers "${SLURM_CPUS_PER_TASK:-16}"
