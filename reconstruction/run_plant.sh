#!/usr/bin/env bash
# Turntable reconstruction of ONE plant with COLMAP (resumable: finished stages are skipped).
#
#   run_plant.sh <set> <accession> <plant> <ring_radius>
#
# Input images:  $DATA/<set>/<accession>/<plant>/<ring>/<ring><NN>.jpg   (see docs/data_format.md)
# ring_radius:   radius of the $SCALE_RING camera circle in output units (e.g. metres), measured on the rig;
#                use 1 if unknown and rescale later with a reference object (reference/rescale_by_reference.py)
#
# Environment (defaults in brackets):
#   DATA       image dataset root                                    [required]
#   OUT        output root                                           [./outputs]
#   RINGS      ring folders, lowest cameras first                    ["bottom middle up"]
#   SCALE_RING ring that defines origin and scale                    [middle]
#   PAIRS_SAME / PAIRS_CROSS  match views up to this many turntable steps apart, same ring / across rings [3 / 2]
#   COLMAP     colmap binary (4.2.x, CUDA build)                     [colmap]
#   PY         python with numpy/scipy/pillow/matplotlib             [python]
#   THREADS    CPU threads for colmap                                [$SLURM_CPUS_PER_TASK or 16]
#   FEATURE_MAX_SIZE  SIFT image size                                [3200]
#   DENSE_MAX_SIZE    PatchMatch max image size                      [3000]
#   NUM_SOURCES       source images per reference view               [10]
#   MIN_REGISTERED    minimum registered images                      [93 % of the images]
#   BACKDROP_MIN / BACKDROP_CHROMA  white-backdrop mask thresholds   [195 / 40]
#   CROP_RADIUS       turntable cylinder radius (output units)       [0.45]
#   ABOVE_TABLE       cut this far above the turntable top           [0.012]
#   KEEP_DENSE=1      keep depth maps / undistorted images           [0 = delete after success]
#
# Output:
#   $OUT/<set>/poses/<accession>/<plant>/camera.xml
#   $OUT/<set>/point_clouds/<accession>/<plant>/dense_point_cloud.ply
#   $OUT/<set>/reports/<accession>/<plant>/report.json, preview.png, timing.tsv
#   $OUT/work/<set>/<accession>/<plant>/   (logs, sparse model, fused clouds)
set -euo pipefail
SET=$1; ACC=$2; PLANT=$3; RING_R=$4
HERE=$(cd "$(dirname "$0")" && pwd)
: "${DATA:?set DATA to the image dataset root}"
OUT=${OUT:-$PWD/outputs}
RINGS=${RINGS:-"bottom middle up"}; SCALE_RING=${SCALE_RING:-middle}
PAIRS_SAME=${PAIRS_SAME:-3}; PAIRS_CROSS=${PAIRS_CROSS:-2}
COLMAP=${COLMAP:-colmap}; PY=${PY:-python}
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-16}}
FEATURE_MAX_SIZE=${FEATURE_MAX_SIZE:-3200}; DENSE_MAX_SIZE=${DENSE_MAX_SIZE:-3000}; NUM_SOURCES=${NUM_SOURCES:-10}
BACKDROP_MIN=${BACKDROP_MIN:-195}; BACKDROP_CHROMA=${BACKDROP_CHROMA:-40}
CROP_RADIUS=${CROP_RADIUS:-0.45}; ABOVE_TABLE=${ABOVE_TABLE:-0.012}
KEEP_DENSE=${KEEP_DENSE:-0}
S=$HERE/tools
SRC=$DATA/$SET/$ACC/$PLANT
W=$OUT/work/$SET/$ACC/${PLANT//:/-}
RING_LIST=${RINGS// /,}
read -r -a RING_ARR <<< "$RINGS"
NVIEWS=$(ls "$SRC/${RING_ARR[0]}"/*.jpg | wc -l)
NIMG=$(( NVIEWS * ${#RING_ARR[@]} ))
MIN_REGISTERED=${MIN_REGISTERED:-$(( NIMG * 93 / 100 ))}
mkdir -p "$W/logs"
cd "$W"

stage() {  # stage <name> <command...>  - runs once, records wall time
  local name=$1; shift
  [ -f ".done_$name" ] && return 0
  local t0=$(date +%s)
  echo "[$(date '+%F %T')] $SET/$ACC/$PLANT  $name"
  "$@"
  echo -e "$name\t$(( $(date +%s) - t0 ))" >> timing.tsv
  touch ".done_$name"
}

link_images() {
  for r in "${RING_ARR[@]}"; do
    mkdir -p "images/$r"
    for f in "$SRC/$r"/*.jpg; do ln -sf "$f" "images/$r/"; done   # per-file links (COLMAP skips linked dirs)
  done
}
masks()  { $PY "$S/motion_masks.py" images masks --rings "$RING_LIST" > logs/masks.log 2>&1; }
pairs()  { $PY "$S/turntable_pairs.py" pairs.txt "$PAIRS_SAME" "$PAIRS_CROSS" images --rings "$RING_LIST" > logs/pairs.log; }
match() {
  rm -f db.db db.db-wal db.db-shm   # stale WAL from a killed run would be replayed into the new db
  $COLMAP feature_extractor --database_path db.db --image_path images --ImageReader.mask_path masks \
     --ImageReader.camera_model RADIAL --ImageReader.single_camera_per_folder 1 \
     --FeatureExtraction.max_image_size "$FEATURE_MAX_SIZE" --SiftExtraction.max_num_features 8192 \
     --FeatureExtraction.num_threads "$THREADS" > logs/extract.log 2>&1
  local try   # LightGlue (ONNX) can run out of GPU memory when two plants share a GPU: retry
  for try in 1 2 3; do
    $COLMAP matches_importer --database_path db.db --match_list_path pairs.txt --match_type pairs \
       --FeatureMatching.type SIFT_LIGHTGLUE --TwoViewGeometry.filter_stationary_matches 1 \
       --FeatureMatching.num_threads "$THREADS" > logs/match.log 2>&1 && break
    mv logs/match.log logs/match.fail$try.log
    [ "$try" -lt 3 ] || return 1
    echo "  matches_importer failed (try $try, see logs/match.fail$try.log) - retrying in 2 min"; sleep 120
  done
  $PY "$S/clear_gravity.py" db.db
}
mapper() {
  rm -rf sparse; mkdir -p sparse
  # max_extra_param: long-lens radial distortion is legitimately large; the default (1) rejects every camera
  $COLMAP mapper --database_path db.db --image_path images --output_path sparse \
     --Mapper.ba_refine_principal_point 1 --Mapper.max_extra_param 1000 \
     --Mapper.num_threads "$THREADS" > logs/mapper.log 2>&1
}
undistort() {
  rm -rf dense
  read -r MODEL NREG < <($PY "$S/pick_model.py" sparse)
  $COLMAP image_undistorter --image_path images --input_path "$MODEL" --output_path dense \
     --output_type COLMAP --max_image_size "$DENSE_MAX_SIZE" > logs/undistort.log 2>&1
  # turntable: the nearest views are enough; COLMAP's default 20 sources doubles the cost
  sed -i "s/__auto__, 20/__auto__, $NUM_SOURCES/" dense/stereo/patch-match.cfg
}
patchmatch() {
  # resume after a kill (e.g. Slurm preemption): drop truncated depth/normal maps, COLMAP would skip them
  $PY "$S/check_depth_maps.py" dense/stereo > logs/check_depth_maps.log 2>&1
  $COLMAP patch_match_stereo --workspace_path dense --workspace_format COLMAP \
     --PatchMatchStereo.geom_consistency false --PatchMatchStereo.max_image_size "$DENSE_MAX_SIZE" \
     > logs/patchmatch.log 2>&1
}
fuse_raw() {
  $COLMAP stereo_fusion --workspace_path dense --input_type photometric --output_path fused_raw.ply \
     --StereoFusion.min_num_pixels 3 --StereoFusion.num_threads "$THREADS" > logs/fusion_raw.log 2>&1
}
convert_args() { echo --ring-radius "$RING_R" --rings "$RING_LIST" --scale-ring "$SCALE_RING" --views-per-ring "$NVIEWS" --crop-radius "$CROP_RADIUS"; }
table_height() {   # turntable plane from the unmasked cloud (the turntable is visible there)
  read -r MODEL NREG < <($PY "$S/pick_model.py" sparse)
  $PY "$S/colmap_to_camera_xml.py" "$MODEL" fused_raw.ply convert_raw tmp $(convert_args) \
     --report table_report.json > logs/convert_raw.log 2>&1
  rm -rf convert_raw
}
backdrop() {   # bright unsaturated backdrop seen through gaps between leaves
  $PY "$S/backdrop_masks.py" dense/images dense/backdrop_masks --min "$BACKDROP_MIN" --chroma "$BACKDROP_CHROMA" \
     > logs/backdrop.log 2>&1
}
fuse_masked() {
  $COLMAP stereo_fusion --workspace_path dense --input_type photometric --output_path fused_masked.ply \
     --StereoFusion.min_num_pixels 3 --StereoFusion.mask_path dense/backdrop_masks \
     --StereoFusion.num_threads "$THREADS" > logs/fusion_masked.log 2>&1
}
convert() {
  read -r MODEL NREG < <($PY "$S/pick_model.py" sparse)
  TH=$($PY -c "import json;print(json.load(open('table_report.json'))['turntable_top_height'])")
  local R=$OUT/$SET/reports/$ACC/$PLANT; mkdir -p "$R"
  $PY "$S/colmap_to_camera_xml.py" "$MODEL" fused_masked.ply "$OUT/$SET" "$ACC/$PLANT" $(convert_args) \
     --table-height "$TH" --above "$ABOVE_TABLE" --report "$R/report.json" > logs/convert.log 2>&1
  $PY "$S/view_cloud.py" "$OUT/$SET/point_clouds/$ACC/$PLANT/dense_point_cloud.ply" "$R/report.json" \
     "$R/preview.png" --title "$SET $ACC/$PLANT" > logs/preview.log 2>&1
  cp timing.tsv "$R/" 2>/dev/null || true
}

stage links link_images
stage masks masks
stage pairs pairs
stage match match
stage mapper mapper
read -r MODEL NREG < <($PY "$S/pick_model.py" sparse) || { echo "no sparse model"; exit 2; }
echo "  best model $MODEL: $NREG / $NIMG images registered"
if [ "$NREG" -lt "$MIN_REGISTERED" ]; then echo "  too few registered images (< $MIN_REGISTERED)"; exit 3; fi
stage undistort undistort
stage patchmatch patchmatch
stage fuse_raw fuse_raw
stage table table_height
stage backdrop backdrop
stage fuse_masked fuse_masked
stage convert convert
if [ "$KEEP_DENSE" = 0 ]; then rm -rf dense/stereo dense/images dense/backdrop_masks masks; fi
echo "[$(date '+%F %T')] $SET/$ACC/$PLANT  DONE"
