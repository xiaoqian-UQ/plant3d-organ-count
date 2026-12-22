# Adapting the pipeline to another crop, organ or imaging setup

What is general and what is chickpea-specific:

| Part | General | Chickpea-specific (change for your data) |
|---|---|---|
| Reconstruction | any multi-ring turntable capture with a static background | ring names / count, views per ring, ring radius (scale), backdrop colour, turntable size |
| Detection | any YOLO instance-segmentation model, any number of classes | the trained weights (pods / flowers of chickpea) |
| Counting | any organ class that is visible in several views | clustering parameters (organ size, score thresholds, number of views), soil-filter window (pot height) |
| Traits | height, canopy extent, layers, lowest organ | vegetation colour rule, pot-axis band, which class is "lowest organ" |

Work through the steps in order; each has a check before you continue.

## 1. Capture

- Fixed cameras, plant on a turntable rotating in equal steps, the same number of views per ring. 24–36 views per
  ring and 2–3 rings at different heights work well; organs must be seen from several views to be counted.
- A plain, static background (the motion masks remove everything that does not rotate) and a backdrop colour that
  differs from the organs (the backdrop mask removes bright unsaturated pixels — white flowers would be removed;
  raise `BACKDROP_MIN` or use a coloured backdrop).
- Something of known size that rotates with the plant (pot rim, a calibration disc) if the camera distance may
  change between sessions.
- Name the files `<ring>/<ring><NN>.jpg` with NN in rotation order (rename or link; any ring names).

## 2. Reconstruction

```bash
export RINGS="low mid high" SCALE_RING=mid           # your ring folders, lowest first
DATA=/data/images PLANTS=plants.tsv OUT=/data/recon bash reconstruction/run_batch.sh
```
- `ring_radius` (4th column of plants.tsv): radius of the `SCALE_RING` camera circle in metres. Measure the
  horizontal distance from the turntable axis to that camera, or reconstruct one plant with a scale bar, measure,
  and use that value. Unknown → put 1 and correct with step 2b.
- Check `reports/*/preview.png` (plant upright, turntable removed, nothing cut off) and `registered_images`. Tune the
  stage that fails: masks (`tools/motion_masks.py --threshold`), matching neighbourhood (`PAIRS_SAME/CROSS`), crop
  (`CROP_RADIUS`, `ABOVE_TABLE`), backdrop (`BACKDROP_MIN/CHROMA`).
- Reconstructions from other software (Metashape, RealityCapture, ...) can skip this step if you provide
  camera.xml, a PLY and report.json in the same frame ([data_format.md](data_format.md)).

**2b. Scale check / correction.** Build the dataset tree, measure the reference object and rescale:
```bash
python reconstruction/make_dataset_tree.py --plants plants.tsv --images /data/images --recon /data/recon --out /data/dataset
python reconstruction/reference/reference_circle.py --dataset /data/dataset --set batch1 --out rims.tsv \
    --window 0.05 0.40 --radius-range 0.05 0.20       # where to look for the circle and its plausible radius
python reconstruction/reference/rescale_by_reference.py --dataset /data/dataset --set batch1 --measured rims.tsv \
    --reference-diameter <true diameter in m>
```
Plants without a detected circle are listed and left unchanged (`--plant ... --profile` shows why).

## 3. Detector

The chickpea weights detect chickpea pods and flowers only. For another crop or organ, fine-tune them (or any
YOLO-seg checkpoint, e.g. `yolo26l-seg.pt`) on your images — [finetuning.md](finetuning.md). With an existing model
of your crop, convert it to an Ultralytics YOLO segmentation model or write the same per-image records
([data_format.md](data_format.md)); everything after detection only reads the records.

Rules of thumb from chickpea: 20 well-chosen images (≈ 350 training tiles) fixed the main errors of the original
model; choose images of plants and genotypes where the current model is wrong, label every candidate in them
(including the false ones as N), and hold out whole plants for validation.

## 4. Counting parameters

1. Write a parameter file for your classes: copy `configs/chickpea_ft1.json`, set `classes` to your model's names
   (`{"1": "<class 0>", "2": "<class 1>", ...}`) and give every class a `clustering` entry (the tuning replaces the
   values).
2. Soil filter: set `soil_filter.search_above_turntable` to a window that contains the soil surface but not the dense
   canopy (pot height ± a few cm); or `"soil_filter": null` without pots. Check `soil_heights.json` after a run:
   `soil_h − table_h` should be the soil height of every plant.
3. Count a few dozen plants by hand (same day as imaging), run `count3d.py predict` once with any parameters (this
   builds the caches), then tune: `count3d.py tune` (one batch) or `tune_global.py` (several batches, one parameter
   set for all; preferred when the method will be used on new batches). Keep plants used for detector training out.
4. Report cross-validated accuracy (leave-one-batch-out / leave-one-accession-out), not the tuned-on-all numbers.

## 5. Traits

`traits.py` options: `--lowest-class <class>`, `--layers N`, `--exg` and `--min-height` for the vegetation rule
(plant height), `--axis-band` (pot band below the soil used for the main-stem axis), `--max-radius`. For organs or
plants that are not green at the top, replace the excess-green rule in `plant_traits()`.

## Checklist for a new dataset

- [ ] images named `<ring>/<ring><NN>.jpg`, equal views per ring
- [ ] `RINGS`, `SCALE_RING`, `ring_radius` set; previews look right; scale checked with a reference object
- [ ] detector fine-tuned and validated on held-out plants (mask mAP50 per class)
- [ ] parameter file with your classes; soil filter window checked
- [ ] clustering parameters tuned on manually counted plants, detector-training plants excluded, cross-validated
- [ ] trait definitions (vegetation rule, layers, lowest-organ class) suit the crop
