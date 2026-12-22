# plant3d-organ-count

Counting and locating small plant organs (here: chickpea **pods** and **flowers**) in 3D from turntable photographs:

```
turntable images ──► 1. 3D reconstruction ──► dense point cloud + camera poses (camera.xml)
 (rings x views)        (COLMAP)                        │
        │                                               ▼
        └──────────► 2. 2D detection ──► instance masks ──► 3. back-projection to 3D ──► multi-view clustering
                        (YOLO-seg, tiled)                      (visible points per mask)    = one organ per cluster
                                                                                                   │
                                                              4. traits: counts, plant height, ◄───┘
                                                                 vertical distribution, lowest organ
```

Each organ is seen in many images; counting clusters of mask centres in 3D instead of 2D detections removes the
double counting across views and the misses caused by occlusion in single views. One parameter set is used for
all plants and batches.

| Folder | What |
|---|---|
| [`reconstruction/`](reconstruction/) | per-plant COLMAP pipeline for multi-ring turntable captures (masks, turntable pair list, SIFT + LightGlue, SfM, PatchMatch, background removal, axis frame and scale), batch runner, scale correction with a reference object |
| [`detection/`](detection/) | tiled YOLO instance-segmentation inference (resumable, multi-GPU); fine-tuning tools: candidate sheets, labelling (manual or Claude API pre-labels), dataset builder, training |
| [`counting/`](counting/) | back-projection + soil filter + DBSCAN counting (`count3d.py`), parameter tuning per batch (`count3d.py tune`) or across batches (`tune_global.py`), architecture traits (`traits.py`), one-command pipeline (`run_predict.sh`) |
| [`configs/`](configs/) | counting parameters (chickpea) |
| [`weights/`](weights/) | download link and checksum of the trained chickpea detector `chickpea_ft1.pt` (the file itself is not in git) |
| [`docs/`](docs/) | [pipeline](docs/pipeline.md), [data formats](docs/data_format.md), [parameters](docs/parameters.md), **[adapting to other crops](docs/adapting_to_new_crops.md)**, [fine-tuning the detector](docs/finetuning.md), [HPC / Slurm](docs/hpc.md) |

## Installation

Two environments (Linux, NVIDIA GPU):

```bash
# 1. reconstruction: COLMAP 4.2.1 (CUDA) + numpy/scipy/pillow/matplotlib
bash reconstruction/setup_env.sh $PWD/env_colmap
export COLMAP=$PWD/env_colmap/bin/colmap PY_RECON=$PWD/env_colmap/bin/python

# 2. detection + counting
conda create -n organcount python=3.10 -y && conda activate organcount
pip install torch --index-url https://download.pytorch.org/whl/cu124     # choose the build for your CUDA
pip install -r requirements.txt
```

Weights: download `chickpea_ft1.pt` into `weights/` — see
[weights/README.md](weights/README.md).

## Quick start

```bash
# 1. reconstruct every plant listed in plants.tsv (images in $DATA/<set>/<accession>/<plant>/<ring>/<ring>NN.jpg)
DATA=/data/images PLANTS=plants.tsv OUT=/data/recon COLMAP=$COLMAP PY=$PY_RECON bash reconstruction/run_batch.sh

# 2. per-plant tree for detection and counting (links, nothing copied)
python reconstruction/make_dataset_tree.py --plants plants.tsv --images /data/images --recon /data/recon --out /data/dataset

# 3. detection -> 3D counting -> traits for one set (here on 2 GPUs)
GPUS=0,1 bash counting/run_predict.sh /data/dataset batch1 /data/results
#    -> /data/results/counts_batch1/{counts.csv, clusters_3d.csv, traits.csv}
```

With manual counts (`GT=gt.csv`) the run also writes `counts_vs_gt.csv` and `metrics.json`. Details of every step,
its inputs, outputs and options: [docs/pipeline.md](docs/pipeline.md).

## Chickpea results

156 plants from three glasshouse batches (3 rings x 36 views per plant, 16 848 images), final detector
`chickpea_ft1.pt` with `configs/chickpea_ft1.json` (one parameter set for all batches):

| Organ | plants | mean manual count per plant | MAE | r |
|---|---|---|---|---|
| Pods | 156 | 14.7 | 3.7 | 0.85 |
| Flowers | 156 | 97.3 | 15.4 | 0.91 |

Meaning of every parameter and what to re-tune for other data: [docs/parameters.md](docs/parameters.md).

## Using it for another crop or organ

The reconstruction and the counting are crop-independent; the detector and the counting parameters are not.
[docs/adapting_to_new_crops.md](docs/adapting_to_new_crops.md) explains what to change: capture layout (rings,
views, file names), scale, organ classes, detector fine-tuning, parameter tuning with a few manually counted plants,
soil filter and trait definitions.

## License

GNU Affero General Public License v3.0 ([LICENSE](LICENSE)), the license of the Ultralytics YOLO library used for
detection. COLMAP (BSD) is used as an external program.

## Acknowledgements

This research was funded by the Grains Research and Development Corporation (GRDC; UOQ2402-010RTX). We acknowledge
the use of the facilities, and scientific and technical assistance of the Australian Plant Phenomics Network
(APPN-UQ), which is supported by the Australian Government's National Collaborative Research Infrastructure Strategy
(NCRIS). XH is supported by an Australian Government Research Training Program (RTP) Scholarship and is an affiliate
of the ARC Training Centre in Predictive Breeding for Agricultural Futures.

<p align="center">
  <img src="assets/logos/appn_ncris_uq.png" alt="Australian Plant Phenomics Network, NCRIS, The University of Queensland" height="56">
</p>
<p align="center">
  <img src="assets/logos/grdc.png" alt="Grains Research and Development Corporation" height="72">
  &nbsp;&nbsp;&nbsp;
  <img src="assets/logos/arc_training_centre_predictive_breeding.png" alt="ARC Training Centre in Predictive Breeding for Agricultural Futures" height="72">
</p>
