# Parameters: meaning, chickpea values, and how they were chosen

Lengths are in scene units = metres (after the reconstruction's scaling).

## Counting (configs/chickpea_ft1.json)

| Parameter | Chickpea | Meaning | Chosen by |
|---|---|---|---|
| `backprojection.voxel_size` | 0.002 | point-cloud down-sampling before projection | fixed |
| `backprojection.zbuffer_cell` | 4 px | z-buffer cell for the visibility test | fixed |
| `backprojection.depth_tolerance` | 0.006 | a point is visible if it is within this depth of the nearest point in its cell | fixed |
| `backprojection.minimum_mask_points` | 3 | masks with fewer visible points are dropped | fixed |
| `soil_filter.margin` | 0.015 | masks whose centre is more than this below the soil surface are ignored | fixed |
| `soil_filter.search_above_turntable` | 0.08–0.30 | height window (above the turntable top) searched for the soil surface | pot geometry |
| `clustering.<class>.score_threshold` | Pod 0.5, Flower 0.30 | minimum detection score | grid search |
| `clustering.<class>.minimum_mask_points` | Pod 3, Flower 10 | minimum visible points per mask | grid search |
| `clustering.<class>.maximum_spread` | 1.0 (off) | maximum mask spread (90th percentile distance to the mask centre) | grid search |
| `clustering.<class>.eps` | Pod 0.004, Flower 0.006 | DBSCAN neighbourhood radius for mask centres | grid search |
| `clustering.<class>.minimum_views` | Pod 3, Flower 4 | a cluster counts as an organ only if seen from this many cameras | grid search |

The "fixed" values were set during method development and not searched. Detection records are saved at score ≥ 0.25,
so score thresholds ≤ 0.25 are equivalent.

## What to re-tune for a new crop / camera / detector

| Situation | Re-tune |
|---|---|
| new detector weights, same crop and rig | `clustering` (score thresholds shift with every model) |
| different organ size | `clustering.eps` (≈ organ radius), `minimum_mask_points` |
| fewer / more views per plant | `minimum_views` (scales with the number of views in which an organ is visible) |
| different pot / no pot | `soil_filter` (window, margin) or `soil_filter: null` |
| different scale unit | every length (or scale the reconstruction to metres) |
| very dense / large clouds | `voxel_size`, `depth_tolerance` |

Use a handful to a few dozen manually counted plants, ideally from several batches, and keep plants used to train
the detector out of the tuning (`--exclude`). `examples/grid.json` is a reasonable starting grid.

## Reconstruction (environment variables of run_plant.sh)

| Variable | Default | Meaning |
|---|---|---|
| `RINGS` | `bottom middle up` | ring folders, lowest cameras first |
| `SCALE_RING` | `middle` | ring whose camera circle sets origin and scale |
| `PAIRS_SAME` / `PAIRS_CROSS` | 3 / 2 | matching neighbourhood (turntable steps) within / across rings |
| `FEATURE_MAX_SIZE` | 3200 | SIFT image size |
| `DENSE_MAX_SIZE` | 3000 | PatchMatch image size (2000 ≈ 2x faster, less detail) |
| `NUM_SOURCES` | 10 | PatchMatch source views per image (COLMAP default 20) |
| `MIN_REGISTERED` | 93 % of the images | fewer registered images = plant marked failed |
| `BACKDROP_MIN` / `BACKDROP_CHROMA` | 195 / 40 | a pixel with all channels ≥ MIN and max−min ≤ CHROMA is backdrop (removed before fusion) — **white flowers or white organs need a higher MIN or a different backdrop** |
| `CROP_RADIUS` | 0.45 | turntable cylinder kept around the axis |
| `ABOVE_TABLE` | 0.012 | points this close above the turntable top are removed |

The motion masks (`tools/motion_masks.py --threshold 22 --dilate 6`) assume a static background behind a rotating
plant; the table detection (`colmap_to_camera_xml.py --table-search-radius 0.22`) looks for the lowest strong
horizontal slab near the axis.

## Traits (options of traits.py)

`--exg 20` (excess-green threshold for vegetation), `--min-height 0.005`, `--max-radius 0.35`, `--axis-band 0.06`
(pot band below the soil used to find the axis), `--height-percentile 99.5`, `--extent-percentiles 1 99`,
`--layers 3`, `--lowest-class Pod`, `--unit-scale 100` (m → cm). Plants with non-green organs at the top (e.g.
white flowers) need a different vegetation rule for the plant height.
