#!/usr/bin/env python3
"""Per-plant architecture traits from a count3d.py run: plant height, canopy extent, organ counts per canopy layer,
lowest / highest organ of a chosen class.

Definitions (all heights relative to the soil surface found by count3d.py, along the turntable axis up_axis)
  vegetation points   voxel-downsampled cloud (--voxel), more than --min-height above the soil, excess green
                      2G - R - B > --exg, horizontally within --max-radius of the pot axis
  pot axis            median horizontal position of the points in the band [-axis_band, 0] below the soil surface
                      (the pot wall / soil); used as the main-stem reference
  plant height H      --height-percentile (99.5) of the vegetation heights
  canopy extent       --extent-percentiles (1-99) range of the vegetation along its major / minor horizontal axis
  layers              H split into --layers equal bands; organs below the soil -> first band, above H -> last band
  lowest organ        lowest organ centre of --lowest-class: height, height / H, horizontal distance to the axis, layer
Organ positions are the cluster centres of clusters_3d.csv. Lengths are reported in --unit-scale x scene units
(default 100: metres -> cm).

  python traits.py --dataset D --set S --run RUN_DIR [--lowest-class Pod] [--out RUN_DIR/traits.csv]
"""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import read_ply_xyz_rgb, voxel_indices, write_csv


def plant_traits(job):
    plant, soil, organs, a = job
    up = np.asarray(soil["up_axis"], float); up /= np.linalg.norm(up)
    xyz, rgb = read_ply_xyz_rgb(plant / "point_cloud" / "dense_point_cloud.ply")
    k = voxel_indices(xyz, a.voxel)
    xyz, rgb = xyz[k].astype(float), rgb[k].astype(float)
    e1 = np.cross(up, [1, 0, 0]); e1 = e1 if np.linalg.norm(e1) > 0.1 else np.cross(up, [0, 1, 0]); e1 /= np.linalg.norm(e1)
    E = np.c_[e1, np.cross(up, e1)]
    h = xyz @ up - soil["soil_h"]
    centre = np.median(xyz[(h > -a.axis_band) & (h < 0)] @ E, 0)
    hor = xyz @ E - centre
    r, g, b = rgb.T
    veg = (h > a.min_height) & (2 * g - r - b > a.exg) & (np.linalg.norm(hor, axis=1) < a.max_radius)
    _, V = np.linalg.eigh(np.cov(hor[veg].T))
    H = np.percentile(h[veg], a.height_percentile)
    lo, hi = a.extent_percentiles
    ext = lambda ax: np.subtract(*np.percentile(hor[veg] @ ax, [hi, lo]))  # noqa: E731
    u = a.unit_scale
    out = dict(plant_height=H * u, canopy_extent_major=ext(V[:, 1]) * u, canopy_extent_minor=ext(V[:, 0]) * u,
               soil_above_turntable=(soil["soil_h"] - soil["table_h"]) * u, organs={})
    for name, C in organs.items():
        C = np.asarray(C, float).reshape(-1, 3)
        hh = (C @ up - soil["soil_h"]) * u
        dd = np.linalg.norm(C @ E - centre, axis=1) * u
        band = np.clip(np.floor(hh / (H * u) * a.layers), 0, a.layers - 1).astype(int) if len(C) else np.empty(0, int)
        out["organs"][name] = dict(h=hh, d=dd, band=band)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--run", type=Path, required=True, help="count3d.py predict --out folder")
    ap.add_argument("--out", type=Path, help="default <run>/traits.csv")
    ap.add_argument("--lowest-class", default=None, help="class for lowest / highest organ (default: first class)")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.002)
    ap.add_argument("--min-height", type=float, default=0.005)
    ap.add_argument("--exg", type=float, default=20, help="excess-green threshold 2G-R-B (0-255 colours)")
    ap.add_argument("--max-radius", type=float, default=0.35)
    ap.add_argument("--axis-band", type=float, default=0.06)
    ap.add_argument("--height-percentile", type=float, default=99.5)
    ap.add_argument("--extent-percentiles", type=float, nargs=2, default=(1, 99))
    ap.add_argument("--unit-scale", type=float, default=100.0, help="output unit per scene unit (100: m -> cm)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    params = json.loads((a.run / "params_used.json").read_text())
    names = list(params["classes"].values())
    low = a.lowest_class or names[0]
    soil = json.loads((a.run / "soil_heights.json").read_text())
    samples = [r["sample_id"] for r in csv.DictReader(open(a.run / "counts.csv"))]
    organs = defaultdict(lambda: {n: [] for n in names})
    if (a.run / "clusters_3d.csv").exists():
        for r in csv.DictReader(open(a.run / "clusters_3d.csv")):
            organs[r["sample_id"]][r["class_name"]].append((float(r["x"]), float(r["y"]), float(r["z"])))
    jobs = [(a.dataset / a.set / s, soil[s], organs[s], a) for s in samples]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(plant_traits, jobs))
    L = [f"L{i + 1}" for i in range(a.layers)]
    rows = []
    for s, x in zip(samples, res):
        row = dict(sample_id=s, plant_height=round(x["plant_height"], 1),
                   canopy_extent_major=round(x["canopy_extent_major"], 1),
                   canopy_extent_minor=round(x["canopy_extent_minor"], 1),
                   soil_above_turntable=round(x["soil_above_turntable"], 1))
        for n in names:
            o = x["organs"][n]; cnt = len(o["h"])
            row[f"{n.lower()}_count"] = cnt
            for i, l in enumerate(L):
                k = int((o["band"] == i).sum())
                row[f"{n.lower()}_{l}"] = k
                row[f"{n.lower()}_{l}_pct"] = round(100 * k / cnt, 1) if cnt else None
        o = x["organs"][low]
        if len(o["h"]):
            i, j = int(np.argmin(o["h"])), int(np.argmax(o["h"]))
            row.update({f"lowest_{low.lower()}_height": round(float(o["h"][i]), 1),
                        f"lowest_{low.lower()}_relative_height": round(float(o["h"][i]) / x["plant_height"], 3),
                        f"lowest_{low.lower()}_distance_to_axis": round(float(o["d"][i]), 1),
                        f"lowest_{low.lower()}_layer": L[o["band"][i]],
                        f"highest_{low.lower()}_height": round(float(o["h"][j]), 1),
                        f"highest_{low.lower()}_distance_to_axis": round(float(o["d"][j]), 1),
                        f"highest_{low.lower()}_layer": L[o["band"][j]]})
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{k: r.get(k) for k in keys} for r in rows]
    out = a.out or a.run / "traits.csv"
    write_csv(out, rows)
    print(f"{len(rows)} plants -> {out}  (layers L1 = lowest; lengths x{a.unit_scale:g} scene units)")


if __name__ == "__main__":
    main()
