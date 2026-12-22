#!/usr/bin/env python3
"""Build the image tree that predict_yolo.py expects, as symlinks into the dataset.

  dataset layout : <dataset>/<set>/<accession>/<plant>/images/<ring>/<label>.jpg
  output layout  : <out>/<accession>/<plant>/<ring>/<label>.jpg   (symlinks)

The YOLO record of each image is then stored at <pred>/records/<accession>/<plant>/<ring>/<label>.jpg.json,
which is where count3d.py looks for it (ring = camera group, label = camera label in poses/camera.xml).

usage: python make_image_links.py --dataset DATASET --set set1 --out work/images_set1 [--samples list.txt]
"""
import argparse
from pathlib import Path

from samples import find_samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=Path, help="optional text file, one <accession>/<plant> per line")
    a = ap.parse_args()
    n_img = 0
    samples = find_samples(a.dataset, a.set, a.samples)
    for sid in samples:
        src = a.dataset / a.set / sid / "images"
        for img in sorted(src.glob("*/*.jpg")):
            dst = a.out / sid / img.parent.name / img.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(img.resolve())
            n_img += 1
    print(f"{len(samples)} plants, {n_img} images linked under {a.out}")


if __name__ == "__main__":
    main()
