#!/usr/bin/env python3
"""SfM feature masks for turntable captures.

Each ring (one sub-folder of images, fixed camera, plant rotating) is processed separately: pixels that stay nearly
constant across the rotation are static scene (wall, floor, neighbouring plants, cables, turntable base) and are
masked out (0 = ignore); rotating content (plant, pot) is kept.

  motion_masks.py <image_dir> <mask_dir> [--rings bottom,middle,up] [--threshold 22] [--dilate 6]
Writes <mask_dir>/<ring>/<image name>.png for COLMAP --ImageReader.mask_path. Default rings: every sub-folder.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def ring_masks(paths, down=4, thr=22, dilate=6):
    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        W, H = im.size
        ims.append(np.asarray(im.resize((W // down, H // down), Image.BILINEAR), dtype=np.int16))
    stack = np.stack(ims)                      # (views, h, w, 3)
    med = np.median(stack, axis=0)
    out = []
    for im in stack:
        m = np.abs(im - med).max(axis=2) > thr
        m = ndimage.binary_opening(m, iterations=1)
        m = ndimage.binary_dilation(m, iterations=dilate)
        m = ndimage.binary_fill_holes(m)
        out.append(m)
    return out, (W, H)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image_dir", type=Path); ap.add_argument("mask_dir", type=Path)
    ap.add_argument("--rings", help="comma-separated ring folders (default: all sub-folders)")
    ap.add_argument("--threshold", type=int, default=22, help="max colour difference to the ring median (0-255)")
    ap.add_argument("--dilate", type=int, default=6, help="grow the kept region by N px (at 1/4 resolution)")
    a = ap.parse_args()
    rings = a.rings.split(",") if a.rings else sorted(p.name for p in a.image_dir.iterdir() if p.is_dir())
    for ring in rings:
        paths = sorted((a.image_dir / ring).glob("*.jpg"))
        masks, (W, H) = ring_masks(paths, thr=a.threshold, dilate=a.dilate)
        (a.mask_dir / ring).mkdir(parents=True, exist_ok=True)
        for p, m in zip(paths, masks):
            Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.NEAREST).save(a.mask_dir / ring / f"{p.name}.png")
        print(ring, len(paths), "mean kept fraction", float(np.mean([m.mean() for m in masks])))
