#!/bin/bash
# Slurm template: YOLO on all images of one set as an array job (one shard per task, PROCS processes per GPU).
# From the repository root, after counting/make_image_links.py has built IMG:
#   IMG=/path/images_set1 PRED=/path/yolo_set1 WEIGHTS=weights/chickpea_ft1.pt \
#     sbatch --array=0-3 --export=ALL,NT=4,PROCS=2 detection/slurm/predict.slurm
#   then once (CPU is enough):  python detection/predict_yolo.py --image-root $IMG --output $PRED --checkpoint $WEIGHTS --aggregate-only
# Re-submitting resumes (images with a record are skipped). Chain counting with sbatch --dependency=afterok:<jobid>.
#SBATCH --job-name=yolo
#SBATCH --account=YOUR_ACCOUNT          # EDIT
#SBATCH --partition=YOUR_GPU_PARTITION  # EDIT
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}; PY=${PY:-python}
NT=${NT:-1}; PROCS=${PROCS:-1}; T=${SLURM_ARRAY_TASK_ID:-0}
# Some GPU nodes refuse to load the Qt libraries bundled with opencv-python ("Operation not permitted"):
# install opencv-python-headless of the same version into a folder and put it first, e.g. CV2_HEADLESS=/path/cv2_headless
[ -n "${CV2_HEADLESS:-}" ] && export PYTHONPATH=$CV2_HEADLESS${PYTHONPATH:+:$PYTHONPATH}
pids=()
for k in $(seq 0 $((PROCS - 1))); do      # shard = task x PROCS + k of NT x PROCS
  $PY "$REPO/detection/predict_yolo.py" --image-root "$IMG" --output "$PRED" --checkpoint "$WEIGHTS" --device 0 \
      --num-shards $((NT * PROCS)) --shard-index $((T * PROCS + k)) --skip-visualizations &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
