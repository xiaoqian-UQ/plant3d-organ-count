# Pipeline

Commands are run from the repository root. `PY_RECON` = python of the COLMAP environment, `python` = the
detection/counting environment (see the README).

## 0. Capture and image layout

A plant on a turntable is photographed by one or more fixed cameras ("rings", e.g. three heights) while the
turntable rotates in equal steps. The chickpea data: 3 rings (`bottom`, `middle`, `up`) x 36 views (10° steps),
Canon EOS R7, 6960 x 4640 px, white backdrop, turntable with printed markers.

```
$DATA/<set>/<accession>/<plant>/<ring>/<ring><NN>.jpg        e.g. images/batch1/AGG40824CHIC2/#34/bottom/bottom01.jpg
```
- one folder per ring, the same number of views in every ring, views numbered in rotation order;
- the file name must end with the view number (the camera id in camera.xml is derived from it);
- `<set>` = a batch / experiment, `<accession>/<plant>` = the plant id used everywhere (`sample_id`).

## 1. Reconstruction (`reconstruction/`)

`run_plant.sh <set> <accession> <plant> <ring_radius>` runs one plant; `run_batch.sh` runs a list of plants
(`plants.tsv`: set, accession, plant, ring_radius; example in `examples/plants.tsv`) with several plants per GPU,
locally or in Slurm (`reconstruction/slurm/reconstruct.slurm`). Both resume where they stopped.

| Stage | What | Device |
|---|---|---|
| masks | per ring, pixels that do not change while the turntable rotates (wall, floor, other plants) are excluded from feature extraction | CPU |
| pairs | match only turntable neighbours: same ring ±`PAIRS_SAME` steps, other rings ±`PAIRS_CROSS` steps | – |
| match | SIFT (8192 features, `FEATURE_MAX_SIZE` px) + LightGlue; COLMAP's default gravity prior is cleared | GPU |
| mapper | incremental SfM, RADIAL camera model, one intrinsic set per ring, refined principal point, large distortion allowed | CPU |
| undistort + patchmatch | `DENSE_MAX_SIZE` px, `NUM_SOURCES` source views, photometric only | GPU |
| fuse_raw | fused cloud without masks, only to find the turntable top | CPU |
| backdrop + fuse_masked | bright, unsaturated backdrop pixels seen through gaps in the canopy are masked before fusion | CPU |
| convert | axis frame and scale (below), crop to the turntable cylinder above the turntable top, remove isolated points; write camera.xml, PLY, report.json, preview.png | CPU |

**Frame and scale.** The turntable axis is the normal of the plane through all camera centres (first ring → last
ring = up), the origin is the centre of the `SCALE_RING` camera circle, and the cloud is scaled so that this circle
has radius `ring_radius`. Measure that radius on your rig (or on a marker-scaled reconstruction) in the unit you want
(metres: all default lengths assume metres). If the camera distance changes between sessions or is unknown, set
`ring_radius` to an approximate value and correct the scale with a reference object:

```bash
python reconstruction/reference/reference_circle.py --dataset /data/dataset --set batch2 --out rims_batch2.tsv
python reconstruction/reference/rescale_by_reference.py --dataset /data/dataset --set batch2 \
    --measured rims_batch2.tsv --reference-diameter 0.2015       # known outer pot-rim diameter
```
(chickpea batches 2 and 3: scale factors 0.84–1.19 from the pot rim; batch 1: each plant scaled to the ring radius
of its own marker-scaled Metashape reconstruction.)

Outputs: `$OUT/<set>/{poses,point_clouds,reports}/<accession>/<plant>/` and `$OUT/work/...` (logs, sparse model).
Check `reports/*/preview.png`. `status.sh` summarises a batch. Typical cost: ~70 min per plant on one L40 GPU at
3000 px; ~16 GB of temporary depth maps per plant (deleted after success unless `KEEP_DENSE=1`).

Then link everything into the per-plant tree used by the next steps:

```bash
python reconstruction/make_dataset_tree.py --plants plants.tsv --images $DATA --recon $OUT --out /data/dataset
```

## 2. Detection (`detection/predict_yolo.py`)

Every image is cut into 1024 px tiles (stride 768, padding right/bottom, as in training), the YOLO instance
segmentation model runs on the tiles, detections are mapped back to the full image and de-duplicated per class
(mask IoU > 0.5). One JSON record per image (`<output>/records/<accession>/<plant>/<ring>/<view>.jpg.json`) holds the
class, score, box and mask (local COCO RLE) of every detection with score ≥ `--confidence` (0.25). Records make runs
resumable and shardable (`--num-shards N --shard-index i`, one process per GPU or several per large GPU);
`--aggregate-only` writes `counts_per_image.csv` and `manifest.json` at the end. Class names come from the checkpoint.

`counting/make_image_links.py` builds the `--image-root` tree from the dataset tree; `counting/run_predict.sh` does
all of this for one set.

## 3. Counting (`counting/count3d.py predict`)

Per plant:
1. the dense cloud is voxel-downsampled (2 mm) and projected into every camera; a z-buffer (4 px cells, 6 mm depth
   tolerance) keeps the points visible from that camera;
2. the visible points inside a mask belong to it; mask centre = median of its points, spread = 90th percentile of
   their distances to the centre; masks with < 3 points are dropped;
3. soil filter: masks whose centre is more than 1.5 cm below the soil surface are ignored (pot labels, soil). Soil
   surface = strongest peak of the point-height histogram 8–30 cm above the turntable top (override per plant with
   `--soil-heights`);
4. per class: masks below the score / point-count / spread thresholds are dropped, DBSCAN (`eps`, min_samples = 1)
   groups the remaining mask centres, and clusters seen from at least `minimum_views` different cameras are counted;
   organ position = mean of the cluster's mask centres.

Outputs: `counts.csv` (organs per class and plant), `clusters_3d.csv` (one row per organ: class, x, y, z, detections,
views), `soil_heights.json`, `params_used.json`, `backprojection_cache/` (re-used by tuning and re-runs), and with
`--gt`: `counts_vs_gt.csv`, `metrics.json` (MAE, RMSE, bias, R², r).

## 4. Traits (`counting/traits.py`)

From `clusters_3d.csv`, `soil_heights.json` and the dense cloud: plant height (99.5th percentile of vegetation
points above the soil; vegetation = excess green 2G−R−B > 20, > 5 mm above the soil, < 35 cm from the pot axis),
canopy extent along the major / minor horizontal axis (1st–99th percentile), organ counts and percentages per canopy
layer (plant height split into `--layers` equal bands; organs below the soil go to the lowest band, above the plant
height to the highest), and the lowest / highest organ of `--lowest-class`: height, height / plant height, horizontal
distance to the pot axis (main-stem reference), layer. Output `traits.csv` (cm by default).

Organs hanging over the pot edge can lie slightly below the soil surface (down to −1.5 cm, the soil-filter margin);
their heights are negative and kept as measured.

## 5. Tuning the counting parameters (needs manual counts)

```bash
# one set: grid search + leave-one-accession-out CV -> best_params.json
python counting/count3d.py tune --dataset /data/dataset --set batch1 --pred /data/results/yolo_batch1 \
    --out /data/tune_batch1 --params configs/chickpea_ft1.json --gt gt.csv [--grid examples/grid.json]

# several sets at once (one parameter set for all): leave-one-batch-out CV, re-uses the counting runs' caches
python counting/tune_global.py --params configs/chickpea_ft1.json --gt gt.csv --out /data/tune_global \
    --run batch1=/data/results/counts_batch1 --run batch2=/data/results/counts_batch2 [--exclude annotated.txt]
```
`gt.csv`: `sample_id` + `<class>_count_gt` per class (lower-case class names), example in `examples/gt.csv`. Report
the cross-validated numbers, not the tuned-on-all ones, and exclude plants whose images were used to train the
detector (`--exclude`). See [parameters.md](parameters.md).
