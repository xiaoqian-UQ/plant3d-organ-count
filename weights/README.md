# Model weights

The weights are not stored in git. Download `chickpea_ft1.pt` from the
[v1.0 release](https://github.com/xiaoqian-UQ/plant3d-organ-count/releases/tag/v1.0) into this folder:

```bash
wget -P weights https://github.com/xiaoqian-UQ/plant3d-organ-count/releases/download/v1.0/chickpea_ft1.pt
```

| File | Model | sha256 |
|---|---|---|
| `chickpea_ft1.pt` | YOLO26l-seg instance segmentation, classes Pod / Flower, 1024 px tiles | `3e5e3e82f20c24a43072bdaeaf2e69a2f57b66de358d3e43825577b2efe6326d` |

Check after downloading: `sha256sum weights/chickpea_ft1.pt`. Use it with `configs/chickpea_ft1.json` (the clustering
parameters were tuned for this model).

Training: a model trained on images of first-batch plants was fine-tuned with 16 additional images of 9 plants from
the later batches (4 images of 2 further plants for validation), chosen where the first model failed. On all 156
chickpea plants this reduced the counting error from MAE 6.0 to 3.7 pods and from 27.3 to 15.4 flowers, mainly by
removing false detections on the leaves of some genotypes.

For another crop, use the weights only as a starting point for fine-tuning
([docs/adapting_to_new_crops.md](../docs/adapting_to_new_crops.md)).
