#!/usr/bin/env python3
"""Fine-tune a YOLO segmentation model on a dataset from build_dataset.py, then validate old and new weights.

  python train.py --weights ../../weights/chickpea_ft1.pt --data DATASET/data_val.yaml --name my_ft \
      [--epochs 40 --lr0 0.0003 --batch 16 --device 0] [--project runs]

Augmentation and mask settings are those of the original chickpea training; the learning rate is lowered for
fine-tuning. best.pt (highest validation fitness) is written to <project>/<name>/weights/. Afterwards both the
starting weights and best.pt are validated on data_val.yaml and, if present, data_val_new.yaml (held-out new plants):
box / mask precision, recall, mAP50, mAP50-95, plus mask mAP50 per class.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def report(tag, split, r):
    b, s = r.box, r.seg
    print(f"VAL {split:8s} {tag:6s}: box P {b.mp:.3f} R {b.mr:.3f} mAP50 {b.map50:.3f} mAP50-95 {b.map:.3f} | "
          f"mask P {s.mp:.3f} R {s.mr:.3f} mAP50 {s.map50:.3f} mAP50-95 {s.map:.3f} | per-class mask mAP50 "
          + ", ".join(f"{r.names[c]} {ap:.3f}" for c, ap in zip(r.ap_class_index, s.ap50)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True, help="starting checkpoint")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--name", default="ft"); ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr0", type=float, default=0.0003); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="0 | 0,1 (DDP) | cpu"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = a.device if a.device == "cpu" else [int(x) for x in a.device.split(",")]
    dev = dev[0] if isinstance(dev, list) and len(dev) == 1 else dev
    m = YOLO(str(a.weights))
    m.train(data=str(a.data), epochs=a.epochs, imgsz=1024, batch=a.batch, device=dev, optimizer="AdamW", lr0=a.lr0,
            lrf=0.1, cos_lr=True, warmup_epochs=1, weight_decay=0.0005, mosaic=0.2, close_mosaic=10, mixup=0.0,
            copy_paste=0.0, degrees=5.0, scale=0.2, fliplr=0.5, hsv_h=0.01, hsv_s=0.2, hsv_v=0.2, overlap_mask=False,
            mask_ratio=1, patience=a.patience, seed=42, workers=a.workers, project=str(a.project.resolve()),
            name=a.name, exist_ok=True, plots=False)
    best = a.project.resolve() / a.name / "weights" / "best.pt"
    print("best weights:", best, flush=True)
    splits = [("val", a.data)] + [("val_new", a.data.with_name("data_val_new.yaml"))] * a.data.with_name("data_val_new.yaml").exists()
    for split, data in splits:
        for tag, w in (("start", a.weights), ("new", best)):
            report(tag, split, YOLO(str(w)).val(data=str(data), imgsz=1024, batch=8,
                                                device=dev[0] if isinstance(dev, list) else dev, plots=False, verbose=False))


if __name__ == "__main__":
    main()
