# Running on a cluster (Slurm)

Templates (edit the lines marked `EDIT`: account, partition, GPU type):

| Template | Runs |
|---|---|
| `reconstruction/slurm/reconstruct.slurm` | `run_batch.sh` on one GPU node, several plants per GPU; stops starting plants 3 h before the time limit; re-submit to resume |
| `detection/slurm/predict.slurm` | YOLO as an array job, one shard per task and `PROCS` processes per GPU; resumable |
| `counting/slurm/count.slurm` | `count3d.py predict` + `traits.py` (CPU); chain after the YOLO job with `--dependency=afterok:<id>` |
| `detection/slurm/train.slurm` | `detection/finetune/train.py` |

Example: detection on 2 GPUs (2 processes each) followed by counting:
```bash
python counting/make_image_links.py --dataset /data/dataset --set batch1 --out /data/res/images_batch1
J=$(IMG=/data/res/images_batch1 PRED=/data/res/yolo_batch1 WEIGHTS=weights/chickpea_ft1.pt \
    sbatch --parsable --array=0-1 --export=ALL,NT=2,PROCS=2 detection/slurm/predict.slurm)
DATASET=/data/dataset SET=batch1 PRED=/data/res/yolo_batch1 RUN=/data/res/counts_batch1 \
    sbatch --dependency=afterok:$J counting/slurm/count.slurm
```
(`sbatch` does not always pass variables set on the command line; `--export=ALL,VAR=value` is the safe way.)

Resources seen with the chickpea data (6960 x 4640 px images): reconstruction ~70 min per plant on one L40 at
3000 px (several plants share a GPU); YOLO ~3 s per image and process on an A6000 (16 848 images ≈ 14 GPU-hours
with one process per GPU; 2–4 processes per large GPU raise the throughput, ~36 GB GPU memory with 4 processes);
counting ~15 s per plant per CPU core; fine-tuning ~30 epochs on ~4 000 tiles ≈ 1 h on one H100.

## Troubleshooting

- **`ImportError: libQt5Core.so.5 ... Operation not permitted`** on some GPU nodes: the Qt libraries bundled with
  `opencv-python` cannot be loaded there. Install the headless build of the same version into a folder and put it
  first on the path:
  `python -m pip install --no-deps --target /path/cv2_headless opencv-python-headless==<same version>` and set
  `CV2_HEADLESS=/path/cv2_headless` (the templates prepend it to `PYTHONPATH`).
- **LightGlue model download fails on compute nodes** (no internet): run one matching job on a login node first,
  or copy `~/.cache/colmap/*-sift-lightglue.onnx`.
- **`matches_importer` runs out of GPU memory** when several plants share a GPU: `run_plant.sh` retries 3 times;
  lower `WORKERS_PER_GPU` if it keeps failing.
- **A killed job left truncated depth maps**: `run_plant.sh` checks them (`tools/check_depth_maps.py`) before
  PatchMatch resumes.
- **Out-of-memory during YOLO validation** (RAM, not GPU): request more memory (128 GB for ~1 500 tiles).
