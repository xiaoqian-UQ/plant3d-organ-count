#!/bin/bash
# Reconstruct every plant of a plant list, several plants per GPU in parallel (locally or inside a Slurm job).
#
#   DATA=/path/to/images PLANTS=plants.tsv OUT=outputs bash run_batch.sh
#
# plants.tsv: tab-separated  set  accession  plant  ring_radius   (lines starting with # are ignored;
#             see examples/plants.tsv). Re-running resumes: finished plants are skipped, unfinished ones continue
#             from their last completed stage, failed ones are retried.
# Environment: DATA, PLANTS, OUT [./outputs], GPUS [$CUDA_VISIBLE_DEVICES or 0], WORKERS_PER_GPU [2],
#              COLMAP, PY, THREADS_TOTAL [nproc], STOP_AT (epoch seconds: start no new plant after this time),
#              and every run_plant.sh variable (RINGS, SCALE_RING, DENSE_MAX_SIZE, ...).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${DATA:?set DATA to the image dataset root}"; : "${PLANTS:?set PLANTS to the plant list (tsv)}"
export DATA OUT=${OUT:-$PWD/outputs}
export COLMAP=${COLMAP:-colmap} PY=${PY:-python}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-2}      # PatchMatch uses only part of a large GPU; run several plants per GPU
STOP_AT=${STOP_AT:-0}
mkdir -p "$OUT/status"
command -v "$COLMAP" >/dev/null || { echo "colmap not found ($COLMAP) - see reconstruction/setup_env.sh"; exit 1; }
CLAIMS=$OUT/status/claims_${SLURM_JOB_ID:-$$}; mkdir -p "$CLAIMS"
IFS=',' read -r -a G <<< "${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
NW=$(( ${#G[@]} * WORKERS_PER_GPU ))
export THREADS=$(( ${THREADS_TOTAL:-${SLURM_CPUS_PER_TASK:-$(nproc)}} / NW ))
echo "$(hostname): $NW worker(s) = $WORKERS_PER_GPU per GPU [${G[*]}], $THREADS threads each"

worker() {
  local gpu=$1
  export CUDA_VISIBLE_DEVICES=$gpu
  while IFS=$'\t' read -r set acc plant ring; do
    [[ -z "$set" || "$set" == \#* ]] && continue
    local id="${set}__${acc}__${plant//:/-}"
    [ -f "$OUT/status/$id.done" ] && continue
    if [ "$STOP_AT" -gt 0 ] && [ "$(date +%s)" -ge "$STOP_AT" ]; then echo "[gpu $gpu] time limit near, stopping"; break; fi
    mkdir "$CLAIMS/$id" 2>/dev/null || continue           # another worker has it
    local log=$OUT/status/$id.log t0=$(date +%s)
    echo "[$(date '+%F %T')] [gpu $gpu] start $set $acc/$plant"
    if bash "$HERE/run_plant.sh" "$set" "$acc" "$plant" "$ring" < /dev/null >> "$log" 2>&1; then
      echo "$(( $(date +%s) - t0 ))" > "$OUT/status/$id.done"; rm -f "$OUT/status/$id.failed"
      echo "[$(date '+%F %T')] [gpu $gpu] done  $set $acc/$plant  ($(( ($(date +%s) - t0) / 60 )) min)"
    else
      echo "exit $? at $(date '+%F %T') - see $log" > "$OUT/status/$id.failed"
      echo "[$(date '+%F %T')] [gpu $gpu] FAILED $set $acc/$plant - see $log"
    fi
  done < "$PLANTS"
}

for k in $(seq "$WORKERS_PER_GPU"); do for g in "${G[@]}"; do worker "$g" & sleep 5; done; done
wait
echo "finished: $(ls "$OUT"/status/*.done 2>/dev/null | wc -l) done, $(ls "$OUT"/status/*.failed 2>/dev/null | wc -l) failed, of $(grep -vc '^#' "$PLANTS") plants"
