#!/usr/bin/env python3
"""Print the COLMAP sparse sub-model (sparse/<k>) with the most registered images and its count.

pick_model.py <sparse_dir>   ->  "<path> <n_images>"   (exit 1 if none)
"""
import struct
import sys
from pathlib import Path

best = None
for d in sorted(Path(sys.argv[1]).iterdir()):
    f = d / "images.bin"
    if f.is_file():
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
        if best is None or n > best[1]:
            best = (d, n)
if best is None:
    sys.exit(1)
print(best[0], best[1])
