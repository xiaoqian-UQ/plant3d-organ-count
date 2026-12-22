#!/usr/bin/env python3
"""Quick-look PNG of a converted cloud (side, side-90°, top) in the turntable-axis frame.

view_cloud.py <dense_point_cloud.ply> <report.json> <out.png> [--title T]
The converter puts the scale-ring centre at the origin; report.json gives the up axis.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colmap_to_camera_xml import read_ply  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply"); ap.add_argument("report"); ap.add_argument("out")
    ap.add_argument("--title", default="")
    ap.add_argument("--max-points", type=int, default=400000)
    a = ap.parse_args()
    v = read_ply(a.ply)
    if len(v) > a.max_points:
        v = v[np.random.default_rng(0).choice(len(v), a.max_points, replace=False)]
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(float)
    rgb = np.column_stack([v["red"], v["green"], v["blue"]]) / 255.0
    n = np.asarray(json.loads(Path(a.report).read_text())["up_axis"], float)
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    h, u, w = xyz @ n, xyz @ e1, xyz @ e2
    fig, ax = plt.subplots(1, 3, figsize=(18, 7))
    for k, (x, y, depth, xl, yl, t) in enumerate([(u, h, w, "u", "height along axis", "side view"),
                                                   (w, h, u, "v", "", "side view (90°)"),
                                                   (u, w, h, "u", "v", "top view")]):
        o = np.argsort(depth)
        ax[k].scatter(x[o], y[o], c=rgb[o], s=0.3, linewidths=0)
        ax[k].set_xlabel(xl); ax[k].set_ylabel(yl); ax[k].set_title(t)
        ax[k].set_aspect("equal"); ax[k].set_facecolor("#888")
    fig.suptitle(f"{a.title}  n={len(xyz)}")
    fig.tight_layout(); fig.savefig(a.out, dpi=100)


if __name__ == "__main__":
    main()
