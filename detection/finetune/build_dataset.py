#!/usr/bin/env python3
"""Reviewed candidate labels -> YOLO segmentation dataset (1024 px tiles, as used for the original training).

  python build_dataset.py --out DATASET --round labels_round1:new:0 [--round labels_round2:new2:20] \
      --val-plants "AGG47267CHIC2/R7C1,AGG48779CHIC4/R7:C2" [--base-train old_train.txt --base-val old_val.txt]

--round ROOT:SUB:IDX0   a labelling-round folder (see ftcommon.py) with labels_final.csv, its tile sub-folder name
                        and its FT_IDX0; repeat for several rounds (classes.json is read from the first one)
--val-plants            whole plants (<accession>/<plant>) whose tiles go to validation (keep them out of training)
--base-train/--base-val optional text files listing the image tiles of an earlier training set (YOLO format,
                        labels in ../labels/ next to each images/ folder); they are added to the lists as given
Writes DATASET/<SUB>/images/*.jpg + labels/*.txt (only tiles that contain candidates; positives = class letters of
classes.json as YOLO polygons, N = background / hard negatives, '?' painted grey = ignored), train.txt
(base train + new train tiles x --repeat), val.txt (base val + new val tiles), val_new.txt (new val tiles only),
data.yaml (class names from classes.json) and build_stats.json.
"""
import argparse, csv, json, os, shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

TILE, STRIDE = 1024, 768


class Mask:
    """mask kept as its local 1024 crop + origin (full-size masks of ~300 detections would need GBs)"""
    def __init__(self, p, W, H):
        m = p["mask"]
        local = mask_utils.decode({"size": m["size"], "counts": m["counts"].encode("ascii")}).astype(bool)
        self.ox, self.oy = m["origin_xy"]
        self.m = local[:max(0, H - self.oy), :max(0, W - self.ox)]
        self.area = int(self.m.sum())

    def window(self, x, y, w, h):
        """the mask restricted to the image window (x, y, w, h), as an h x w array"""
        out = np.zeros((h, w), bool)
        x0, y0 = max(x, self.ox), max(y, self.oy)
        x1, y1 = min(x + w, self.ox + self.m.shape[1]), min(y + h, self.oy + self.m.shape[0])
        if x1 > x0 and y1 > y0:
            out[y0 - y:y1 - y, x0 - x:x1 - x] = self.m[y0 - self.oy:y1 - self.oy, x0 - self.ox:x1 - self.ox]
        return out

    def inter(self, o):
        h, w = self.m.shape
        return int(np.logical_and(self.m, o.window(self.ox, self.oy, w, h)).sum())


def dedup(objs):
    """drop a positive that overlaps a higher-scoring positive (IoU > 0.5 or > 70 % of the smaller mask)"""
    keep = []
    for o in sorted(objs, key=lambda o: -o["score"]):
        a = o["mask"].area
        dup = False
        for k in keep:
            inter = o["mask"].inter(k["mask"])
            if inter and (inter / (a + k["mask"].area - inter) > 0.5 or inter / max(1, min(a, k["mask"].area)) > 0.7):
                dup = True
                break
        if not dup:
            keep.append(o)
    return keep


def polygon(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 12 or len(c) < 3:
        return None
    return c.reshape(-1, 2)


def build_round(root, labels_csv, idx0, sub, stats, OUT, CLS, VAL_PLANTS):
    """tiles of one labelling round (root/select.tsv, root/candidates, root/images) -> OUT/sub/{images,labels}"""
    labs = {}
    for r in csv.DictReader(open(labels_csv)):
        labs[r["id"]] = (r.get("user_label") or r["label"]).strip().upper()
    sel = list(csv.DictReader(open(root / "select.tsv"), delimiter="\t"))
    for d in [f"{sub}/images", f"{sub}/labels"]:
        shutil.rmtree(OUT / d, ignore_errors=True)
        (OUT / d).mkdir(parents=True)
    new_train, new_val = [], []
    for i, s in enumerate(sel, idx0):
        rec = json.load(open(root / "candidates" / "records" / s["set"] / (s["file"] + ".json")))
        img = Image.open(root / "images" / s["set"] / s["file"]).convert("RGB")
        W, H = img.size
        pos, unsure, neg = [], [], []
        for j, p in enumerate(rec["predictions"]):
            L = labs.get(f"{i:02d}-{j:03d}")
            if L is None:
                raise SystemExit(f"no label for {i:02d}-{j:03d}")
            o = dict(score=p["score"], box=p["bbox_xywh"], label=L)
            if L in CLS:
                o["mask"] = Mask(p, W, H); pos.append(o)
            elif L == "?":
                o["mask"] = Mask(p, W, H); unsure.append(o)
            else:
                neg.append(o)
        n0 = len(pos)
        pos = dedup(pos)
        stats["duplicates_removed"] += n0 - len(pos)
        plant = "/".join(s["file"].split("/")[:2])
        is_val = plant in VAL_PLANTS
        for y in range(0, H, STRIDE):
            for x in range(0, W, STRIDE):
                def inside(o):
                    bx, by, bw, bh = o["box"]
                    cx, cy = bx + bw / 2, by + bh / 2
                    return x <= cx < x + TILE and y <= cy < y + TILE
                if not any(inside(o) for o in pos + unsure + neg):
                    continue                               # only tiles with candidates (background comes from orig)
                # unresolved '?' objects (bud vs young pod): painted grey (YOLO pad colour), so they are
                # neither a positive nor a negative example; a positive overlapping a '?' keeps its label
                grey = np.zeros((TILE, TILE), bool)
                for o in unsure:
                    m = o["mask"].window(x, y, TILE, TILE)
                    if m.any():
                        grey |= cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
                        stats["unsure_painted"] += 1
                lines = []
                for o in pos:
                    m = o["mask"].window(x, y, TILE, TILE)
                    if m.sum() < 20:
                        continue
                    c = polygon(m)
                    if c is None:
                        continue
                    lines.append(f"{CLS[o['label']]} " + " ".join(f"{px / TILE:.6f} {py / TILE:.6f}" for px, py in c))
                    stats[f"instances_{o['label']}"] += 1
                stats["hard_negatives_in_tiles"] += sum(inside(o) for o in neg)
                name = f"n{i:02d}_x{x:05d}_y{y:05d}"
                tile = Image.new("RGB", (TILE, TILE), (0, 0, 0))
                tile.paste(img.crop((x, y, min(W, x + TILE), min(H, y + TILE))), (0, 0))
                if grey.any():
                    for o in pos:                     # never paint over a labelled object
                        grey &= ~o["mask"].window(x, y, TILE, TILE)
                    a = np.asarray(tile).copy(); a[grey] = 114; tile = Image.fromarray(a)
                tile.save(OUT / sub / "images" / f"{name}.jpg", quality=95)
                (OUT / sub / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                (new_val if is_val else new_train).append(f"./{sub}/images/{name}.jpg")
                stats[f"{sub}_tiles_val" if is_val else f"{sub}_tiles_train"] += 1
    return new_train, new_val


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--round", action="append", required=True, help="ROOT:SUB:IDX0")
    ap.add_argument("--val-plants", default="", help="comma-separated <accession>/<plant>")
    ap.add_argument("--repeat", type=int, default=2, help="new training tiles are listed this many times")
    ap.add_argument("--base-train", type=Path); ap.add_argument("--base-val", type=Path)
    a = ap.parse_args()
    rounds = [r.rsplit(":", 2) for r in a.round]
    classes = json.loads((Path(rounds[0][0]) / "classes.json").read_text())["classes"]
    CLS = {c["letter"]: i for i, c in enumerate(classes)}
    VAL = {v.strip() for v in a.val_plants.split(",") if v.strip()}
    a.out.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(int)
    new_train, new_val = [], []
    for root, sub, idx0 in rounds:
        t, v = build_round(Path(root), Path(root) / "labels_final.csv", int(idx0), sub, stats, a.out, CLS, VAL)
        new_train += t; new_val += v
    base = {k: [l.strip() for l in open(f) if l.strip()] if f else [] for k, f in (("train", a.base_train), ("val", a.base_val))}
    (a.out / "train.txt").write_text("\n".join(base["train"] + new_train * a.repeat) + "\n")
    (a.out / "val.txt").write_text("\n".join(base["val"] + new_val) + "\n")
    (a.out / "val_new.txt").write_text("\n".join(new_val) + "\n")
    names = "".join(f"  {i}: {c['name']}\n" for i, c in enumerate(classes))
    for split in ("val", "val_new"):
        (a.out / f"data_{split}.yaml").write_text(f"path: {a.out.resolve()}\ntrain: train.txt\nval: {split}.txt\nnames:\n{names}")
    stats["base_train"], stats["base_val"] = len(base["train"]), len(base["val"])
    json.dump(dict(stats), open(a.out / "build_stats.json", "w"), indent=1)
    for k, v in sorted(stats.items()):
        print(f"{k:24s} {v}")
    print(f"-> {a.out}/data_val.yaml (train on it; data_val_new.yaml = held-out new plants only)")


if __name__ == "__main__":
    main()
