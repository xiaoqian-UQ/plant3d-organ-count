#!/usr/bin/env python3
"""Rescale plants so that a reference object has its known size: s = known diameter / measured diameter.

Works in place on the per-plant dataset tree (make_dataset_tree.py): the dense cloud xyz, the camera centres in
camera.xml and the heights in report.json are multiplied by s about the origin, so every 3D point still projects
to the same pixel (only lengths change). Linked files are replaced by real, scaled files; the link targets
(the reconstruction outputs) are not modified. A plant that was already rescaled is skipped (report.json has
"rescale"); run make_dataset_tree.py again first to start from the original files.

  rescale_by_reference.py --dataset D --set S --measured rims.tsv --reference-diameter 0.2015
measured tsv: columns sample_id, diameter (reference_circle.py output). Plants with an empty diameter are left
unchanged and listed. Writes <dataset>/<set>/scale_factors.tsv.
"""
import argparse
import csv
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "char": "i1", "int": "<i4", "uint": "<u4",
         "short": "<i2", "ushort": "<u2"}


def write(path: Path, data: bytes):
    if path.is_symlink() or path.exists():
        path.unlink()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def scale_ply(path: Path, s: float):
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii")
    assert "binary_little_endian" in header, f"binary little-endian PLY expected: {path}"
    n = int(re.search(r"element vertex (\d+)", header).group(1))
    props = [(l.split()[2], TYPES[l.split()[1]]) for l in header.splitlines() if l.startswith("property")]
    v = np.frombuffer(raw, dtype=np.dtype(props), count=n, offset=end).copy()
    for k in ("x", "y", "z"):
        v[k] = (v[k].astype(np.float64) * s).astype(v[k].dtype)
    write(path, raw[:end] + v.tobytes() + raw[end + v.nbytes:])


def scale_xml(path: Path, s: float):
    def fix(m):
        t = [float(x) for x in m.group(1).split()]
        assert len(t) == 16
        for i in (3, 7, 11):
            t[i] *= s
        return "<transform>" + " ".join(repr(x) for x in t) + "</transform>"
    txt = path.read_text()
    assert "<component" not in txt, f"component transform present - not handled: {path}"
    write(path, re.sub(r"<transform>([^<]+)</transform>", fix, txt).encode())


def one(job):
    plant, s, measured, ref = job
    rep_path = plant / "reports" / "report.json"
    rep = json.load(open(rep_path))
    if "rescale" in rep:
        return f"skipped (already rescaled x{rep['rescale']['factor']:.4f}): {plant}"
    scale_ply(plant / "point_cloud" / "dense_point_cloud.ply", s)
    scale_xml(plant / "poses" / "camera.xml", s)
    for key in ("turntable_top_height", "plant_height_above_table_p99"):
        if rep.get(key) is not None:
            rep[key] *= s
    rep["rescale"] = {"factor": s, "measured_diameter": measured, "reference_diameter": ref,
                      "note": "xyz, camera centres and heights multiplied by factor (about the origin)"}
    write(rep_path, json.dumps(rep, indent=2).encode())
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True); ap.add_argument("--set", required=True)
    ap.add_argument("--measured", type=Path, required=True)
    ap.add_argument("--reference-diameter", type=float, required=True, help="true diameter, output units")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.measured), delimiter="\t"))
    jobs, missing = [], []
    for r in rows:
        if not r.get("diameter"):
            missing.append(r["sample_id"]); continue
        d = float(r["diameter"])
        jobs.append((a.dataset / a.set / r["sample_id"], a.reference_diameter / d, d, a.reference_diameter))
    with Pool(a.workers) as p:
        msgs = [m for m in p.map(one, jobs) if m]
    with open(a.dataset / a.set / "scale_factors.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["sample_id", "factor", "measured_diameter"])
        for j in jobs:
            w.writerow([str(j[0].relative_to(a.dataset / a.set)), f"{j[1]:.5f}", f"{j[2]:.4f}"])
    f_ = [j[1] for j in jobs]
    print(f"rescaled {len(jobs) - len(msgs)} plants; factors min {min(f_):.4f} median {np.median(f_):.4f} max {max(f_):.4f}")
    for m in msgs:
        print(m)
    if missing:
        print("no reference measured (unchanged; scale them another way):", ", ".join(missing))


if __name__ == "__main__":
    main()
