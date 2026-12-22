#!/usr/bin/env bash
# Whole counting pipeline for one set: image links -> YOLO (tiled, multi-GPU) -> 3D counting -> traits.
# Resumable: finished YOLO images and back-projected plants are skipped on a re-run.
#
#   bash counting/run_predict.sh <dataset_root> <set> <output_root>
#
# dataset_root: per-plant tree <set>/<accession>/<plant>/{images,poses,point_cloud,reports} (make_dataset_tree.py)
# Environment (defaults in brackets):
#   PY        python with requirements.txt installed                    [python]
#   WEIGHTS   YOLO checkpoint                                           [weights/chickpea_ft1.pt]
#   PARAMS    counting parameter file                                   [configs/chickpea_ft1.json]
#   GPUS      comma-separated GPU ids for YOLO ("0,0,1,1" = 2 processes per GPU), or "cpu"   [0]
#   WORKERS   CPU processes for the 3D step                             [8]
#   GT        optional GT csv -> counts_vs_gt.csv + metrics.json
#   SAMPLES   optional text file, one <accession>/<plant> per line (default: every plant of the set)
#   SOIL      optional soil-height overrides (json, see count3d.py --soil-heights)
#   VIS=1     also write YOLO preview images                            [0]
# Output: <output_root>/{images_<set>, yolo_<set>, counts_<set>/{counts.csv, clusters_3d.csv, traits.csv}, logs}
set -euo pipefail
DATASET=$(realpath "$1"); SET=$2; OUT=$(realpath -m "$3")
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}; GPUS=${GPUS:-0}; WORKERS=${WORKERS:-8}
WEIGHTS=${WEIGHTS:-$REPO/weights/chickpea_ft1.pt}; PARAMS=${PARAMS:-$REPO/configs/chickpea_ft1.json}
[ -f "$WEIGHTS" ] || { echo "weights not found: $WEIGHTS (see weights/README.md)"; exit 1; }
C=$REPO/counting; D=$REPO/detection
IMG=$OUT/images_$SET; PRED=$OUT/yolo_$SET; RUN=$OUT/counts_$SET
mkdir -p "$OUT/logs"
SAMPLE_ARG=(); [ -n "${SAMPLES:-}" ] && SAMPLE_ARG=(--samples "$(realpath "$SAMPLES")")

echo "[$(date '+%F %T')] 1/4 image links"
$PY "$C/make_image_links.py" --dataset "$DATASET" --set "$SET" --out "$IMG" "${SAMPLE_ARG[@]}"

echo "[$(date '+%F %T')] 2/4 YOLO on: $GPUS  (logs: $OUT/logs/yolo_*.log)"
IFS=, read -ra G <<< "$GPUS"; N=${#G[@]}
VIS_ARG=(--skip-visualizations); [ "${VIS:-0}" = 1 ] && VIS_ARG=()
pids=()
for i in "${!G[@]}"; do
  $PY "$D/predict_yolo.py" --image-root "$IMG" --output "$PRED" --checkpoint "$WEIGHTS" --device "${G[$i]}" \
      --num-shards "$N" --shard-index "$i" "${VIS_ARG[@]}" > "$OUT/logs/yolo_${SET}_$i.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || { echo "YOLO shard failed, see $OUT/logs/"; exit 1; }; done
$PY "$D/predict_yolo.py" --image-root "$IMG" --output "$PRED" --checkpoint "$WEIGHTS" --aggregate-only \
    > "$OUT/logs/yolo_aggregate_$SET.log" 2>&1

echo "[$(date '+%F %T')] 3/4 back-projection + clustering"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
GT_ARG=(); [ -n "${GT:-}" ] && GT_ARG=(--gt "$(realpath "$GT")")
SOIL_ARG=(); [ -n "${SOIL:-}" ] && SOIL_ARG=(--soil-heights "$(realpath "$SOIL")")
$PY "$C/count3d.py" predict --dataset "$DATASET" --set "$SET" --pred "$PRED" --out "$RUN" --params "$PARAMS" \
    --workers "$WORKERS" "${SAMPLE_ARG[@]}" "${GT_ARG[@]}" "${SOIL_ARG[@]}" 2>&1 | tee "$OUT/logs/count3d_$SET.log"

echo "[$(date '+%F %T')] 4/4 traits"
$PY "$C/traits.py" --dataset "$DATASET" --set "$SET" --run "$RUN" --workers "$WORKERS" | tee "$OUT/logs/traits_$SET.log"
echo "[$(date '+%F %T')] done -> $RUN/counts.csv, $RUN/traits.csv"
