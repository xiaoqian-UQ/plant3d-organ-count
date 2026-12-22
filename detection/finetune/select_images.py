#!/usr/bin/env python3
"""Choose the images to label: for each listed plant, the most-detected view of each of its k busiest rings
(rings ranked by the total number of detections of an existing YOLO run). Writes FT_ROOT/select.tsv and the link
tree FT_ROOT/images/<set>/<accession>/<plant>/<ring>/<view>.jpg.

  FT_ROOT=labels_round1 python select_images.py --plants plants_to_label.tsv --dataset DATASET \
      --pred-root runs/yolo_{set}

plants_to_label.tsv: set  accession/plant  k   (k = number of images of that plant; pick plants where the current
model is wrong or that represent new genotypes / conditions; whole plants you want to validate on go here too and
are named later with build_dataset.py --val-plants). --pred-root: predict_yolo.py output, {set} is replaced.
"""
import argparse
import collections
import csv
import os
from pathlib import Path

from ftcommon import ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plants", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True, help="per-plant dataset tree (make_dataset_tree.py)")
    ap.add_argument("--pred-root", required=True, help="YOLO output folder, {set} = set name")
    a = ap.parse_args()
    rows = []
    for line in a.plants.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        s, sid, k = line.split("\t")[:3]
        per = [r for r in csv.DictReader(open(Path(a.pred_root.format(set=s)) / "counts_per_image.csv"))
               if r["file_name"].startswith(sid + "/")]
        if not per:
            raise SystemExit(f"no detections of {s} {sid} in {a.pred_root.format(set=s)}")
        ring = collections.defaultdict(list)
        for r in per:
            ring[r["file_name"].split("/")[2]].append(r)
        for g in sorted(ring, key=lambda g: -sum(int(r["total_count"]) for r in ring[g]))[:int(k)]:
            r = max(ring[g], key=lambda r: int(r["total_count"]))
            rows.append(dict(set=s, file=r["file_name"]))
            acc, plant, rg, view = r["file_name"].split("/")
            src = a.dataset / s / acc / plant / "images" / rg / view
            dst = ROOT / "images" / s / r["file_name"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not os.path.lexists(dst):
                os.symlink(os.path.realpath(src), dst)
    with open(ROOT / "select.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "file"], delimiter="\t"); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} images -> {ROOT / 'select.tsv'}; next: python ../predict_yolo.py --image-root {ROOT / 'images'} "
          f"--output {ROOT / 'candidates'} --confidence 0.1 --checkpoint <current model>")


if __name__ == "__main__":
    main()
