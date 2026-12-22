# Data formats

## Per-plant dataset tree (input of detection and counting)

Built by `reconstruction/make_dataset_tree.py` (links) from the images and the reconstruction outputs:

```
<dataset>/<set>/<accession>/<plant>/
    images/<ring>/<view>.jpg              original images; <ring>/<view> = camera group / label in camera.xml
    poses/camera.xml                      camera poses and intrinsics
    point_cloud/dense_point_cloud.ply     dense cloud: binary little-endian PLY with x y z (float), red green blue (uchar);
                                          reconstruction/ also writes nx ny nz and a class byte
    reports/report.json                   needs up_axis and turntable_top_height (soil filter, traits)
```
`sample_id` = `<accession>/<plant>`. Image sizes must equal the resolutions in camera.xml. Reconstructions from other
software work if they provide these four files in the same frame (e.g. Metashape: export cameras as XML and the dense
cloud as PLY; write report.json yourself with the turntable axis and the turntable-top height along it).

### camera.xml
Metashape-style XML (subset): `<sensors>` with `<calibration class="adjusted">` (resolution, f, cx, cy as offsets
from the image centre, k1 k2 k3 p1 p2; Brown model) and `<cameras>` with one `<group label="<ring>">` per ring holding
`<camera id sensor_id label>` elements whose `<transform>` is the 4x4 camera-to-world matrix (rotation columns =
camera axes, translation = camera centre). An optional `<component><transform><scale>` multiplies the translations.

### report.json (written by reconstruction/tools/colmap_to_camera_xml.py)
| key | meaning |
|---|---|
| `up_axis` | unit vector of the turntable axis (towards the upper cameras); the axis passes through the origin |
| `turntable_top_height` | height of the turntable top along `up_axis` |
| `registered_images`, `scale`, `target_ring_radius`, `ring_radius_scaled`, `ring_circle_max_rel_residual`, `ring_gap_last_minus_first` | SfM / scale diagnostics |
| `dense_points_total`, `dense_points_kept`, `plant_height_above_table_p99`, `table_detection` | cloud diagnostics |
| `rescale` | present after `rescale_by_reference.py`: factor, measured and reference diameter |

## YOLO record (one per image, detection/predict_yolo.py)
```json
{"file_name": "ACC/plant/ring/view.jpg", "width": 6960, "height": 4640, "checkpoint": "...", "confidence_threshold": 0.25,
 "tile_size": 1024, "stride": 768, "tiles": 70, "counts": {"Pod": 13, "Flower": 72},
 "predictions": [{"category_id": 1, "class_name": "Pod", "score": 0.83, "bbox_xywh": [x, y, w, h],
                  "mask": {"format": "local_coco_rle", "origin_xy": [x0, y0], "size": [h, w], "counts": "..."}}]}
```
`category_id` = YOLO class index + 1; the mask is a COCO RLE of a local window whose top-left pixel is `origin_xy`.

## Counting outputs (counting/count3d.py, traits.py)
| file | columns |
|---|---|
| `counts.csv` | sample_id, accession, plant, `<class>_count` per class |
| `clusters_3d.csv` | sample_id, class_name, organ, x, y, z (organ centre, scene units), detections, unique_views |
| `soil_heights.json` | per sample_id: up_axis, soil_h (soil surface along up_axis), table_h |
| `counts_vs_gt.csv`, `metrics.json` | with `--gt`: per plant GT vs prediction; MAE, RMSE, bias, R², Pearson r per class |
| `traits.csv` | plant_height, canopy_extent_major/minor, soil_above_turntable, `<class>_count`, `<class>_L<k>` and `_pct` per layer (L1 = lowest), lowest/highest `<class>` height, relative height, distance to axis, layer |

## Manual counts (GT)
CSV with `sample_id` and `<class>_count_gt` for every class, class names in lower case (`pod_count_gt`,
`flower_count_gt`); optional column `set` when a sample_id occurs in several sets (`tune_global.py`). Example:
`examples/gt.csv`.

## Counting parameter file (configs/*.json)
```json
{"classes": {"1": "Pod", "2": "Flower"},
 "backprojection": {"source": "pc", "voxel_size": 0.002, "zbuffer_cell": 4, "depth_tolerance": 0.006, "minimum_mask_points": 3},
 "soil_filter": {"margin": 0.015, "search_above_turntable": [0.08, 0.30], "bin": 0.002, "smooth_bins": 5},
 "clustering": {"Pod": {"eps": 0.004, "score_threshold": 0.5, "minimum_mask_points": 3, "minimum_views": 3, "maximum_spread": 1.0},
                "Flower": {"eps": 0.006, "score_threshold": 0.3, "minimum_mask_points": 10, "minimum_views": 4, "maximum_spread": 1.0}}}
```
`classes` keys are category_ids (YOLO class index + 1). `soil_filter: null` disables the soil filter.
`backprojection.source`: `pc` = `point_cloud/dense_point_cloud.ply`, or any other PLY path inside the plant folder.
Meaning of every value: [parameters.md](parameters.md).
