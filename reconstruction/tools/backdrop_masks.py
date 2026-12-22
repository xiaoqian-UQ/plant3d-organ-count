#!/usr/bin/env python3
"""Masks out the bright, unsaturated backdrop seen through gaps between leaflets.

backdrop_masks.py <dense/images dir> <out mask dir> [--min 195] [--chroma 40]
Writes <out>/<rel image path>.png (255 = keep, 0 = backdrop) for COLMAP stereo_fusion --StereoFusion.mask_path.
"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

ap = argparse.ArgumentParser(); ap.add_argument("img"); ap.add_argument("out")
ap.add_argument("--min", type=int, default=195); ap.add_argument("--chroma", type=int, default=40)
ap.add_argument("--dilate", type=int, default=2, help="grow backdrop by N px to remove mixed edge pixels")
a = ap.parse_args()
root = Path(a.img)
for p in sorted(root.rglob("*.jpg")):
    x = np.asarray(Image.open(p).convert("RGB"), dtype=np.int16)
    bg = (x.min(2) >= a.min) & ((x.max(2) - x.min(2)) <= a.chroma)
    if a.dilate:
        bg = ndimage.binary_dilation(bg, iterations=a.dilate)
    o = Path(a.out) / (str(p.relative_to(root)) + ".png"); o.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.where(bg, 0, 255).astype(np.uint8)).save(o)
    print(p.relative_to(root), f"backdrop {bg.mean():.3f}", flush=True)
