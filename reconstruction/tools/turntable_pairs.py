#!/usr/bin/env python3
"""COLMAP pair list for a multi-ring turntable capture: each image is matched only with its turntable neighbours.

  turntable_pairs.py <pairs.txt> <same_ring_steps> <cross_ring_steps> <image_dir> [--rings bottom,middle,up]

Images of a ring are ordered by file name (= rotation order) and the step distance is circular. Pairs: same ring
with step distance 1..same_ring_steps, different rings with step distance <= cross_ring_steps (rings must have the
same number of views). Default rings: every sub-folder of image_dir.
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("same", type=int); ap.add_argument("cross", type=int)
ap.add_argument("image_dir", type=Path); ap.add_argument("--rings")
a = ap.parse_args()
rings = a.rings.split(",") if a.rings else sorted(p.name for p in a.image_dir.iterdir() if p.is_dir())
files = {r: sorted(p.name for p in (a.image_dir / r).iterdir() if p.suffix.lower() == ".jpg") for r in rings}
n = {len(v) for v in files.values()}
if len(n) != 1:
    raise SystemExit(f"rings have different numbers of views: { {r: len(v) for r, v in files.items()} }")
N = n.pop()
names = [(r, i) for r in rings for i in range(N)]
out = set()
for x in names:
    for y in names:
        if x >= y:
            continue
        d = min(abs(x[1] - y[1]), N - abs(x[1] - y[1]))
        if (x[0] == y[0] and 1 <= d <= a.same) or (x[0] != y[0] and d <= a.cross):
            out.add((f"{x[0]}/{files[x[0]][x[1]]}", f"{y[0]}/{files[y[0]][y[1]]}"))
Path(a.out).write_text("\n".join(f"{p} {q}" for p, q in sorted(out)) + "\n")
print(len(out), "pairs,", len(rings), "rings x", N, "views")
