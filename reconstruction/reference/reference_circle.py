#!/usr/bin/env python3
"""Measure a circular reference object (e.g. the pot rim) in converted dense clouds, for scale checks / correction.

The cloud is cut into thin slabs along the turntable axis (report.json up_axis, axis through the origin); in each
slab a RANSAC circle is fitted. The reference rim = the highest slab with a complete circle (angular coverage
>= --coverage) that has >= 2 complete-circle slabs in the 5 below it, searched only within --window above the
turntable top; it is refined on 1 mm slabs and its diameter is the largest complete circle within [-6, +3] mm
(top of the lip).

  reference_circle.py --dataset D --set S [--samples list.txt] --out rims.tsv      every plant of a set
  reference_circle.py --plant D/S/ACC/PLANT --profile                                one plant, print the slab profile

Defaults fit a ~20 cm pot rim 10-30 cm above the turntable top (radius 7-14 cm, centre within 8 cm of the axis);
lengths in scene units (metres with reconstruction/ outputs). Output tsv: sample_id, diameter, height, coverage.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_xyz(path, max_pts=3_000_000):
    """xyz of a binary little-endian PLY, sub-sampled to at most max_pts points (every k-th)"""
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "char": "i1", "int": "<i4", "uint": "<u4",
             "short": "<i2", "ushort": "<u2"}
    with open(path, "rb") as f:
        n, props = None, []
        while True:
            l = f.readline().decode("ascii").strip()
            if l.startswith("element vertex"):
                n = int(l.split()[-1])
            elif l.startswith("property"):
                props.append((l.split()[2], types[l.split()[1]]))
            if l == "end_header":
                off = f.tell(); break
    v = np.memmap(path, dtype=np.dtype(props), mode="r", offset=off, shape=(n,))
    v = np.asarray(v[::max(1, n // max_pts)])
    return np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64), n


def fit_circle(uv):
    A = np.column_stack([2 * uv, np.ones(len(uv))])
    s = np.linalg.lstsq(A, (uv ** 2).sum(1), rcond=None)[0]
    return s[:2], float(np.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 0)))


def ransac_circle(uv, rng, rmin, rmax, max_offset, thr=0.002, iters=300):
    best = (0, None, None)
    if len(uv) < 50:
        return best
    for _ in range(iters):
        p = uv[rng.choice(len(uv), 3, replace=False)]
        try:
            c, r = fit_circle(p)
        except np.linalg.LinAlgError:
            continue
        if not (rmin < r < rmax) or np.linalg.norm(c) > max_offset:
            continue
        k = int((np.abs(np.linalg.norm(uv - c, axis=1) - r) < thr).sum())
        if k > best[0]:
            best = (k, c, r)
    if best[1] is None:
        return best
    for _ in range(2):  # refine on inliers
        inl = np.abs(np.linalg.norm(uv - best[1], axis=1) - best[2]) < thr
        c, r = fit_circle(uv[inl]); best = (int(inl.sum()), c, r)
    if not (rmin < best[2] < rmax):   # refinement collapsed onto something else (e.g. a plant stake)
        return (0, None, None)
    return best


def profile(xyz, n, a, slab=0.003, lo=None, hi=None):
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    h, uv = xyz @ n, np.column_stack([xyz @ e1, xyz @ e2])
    near = np.linalg.norm(uv, axis=1) < a.search_radius
    h, uv = h[near], uv[near]
    rng = np.random.default_rng(0)
    rows = []
    lo0 = np.percentile(h, 0.5) if lo is None else lo
    hi0 = np.percentile(h, 99.5) if hi is None else hi
    for lo in np.arange(lo0, hi0, slab):
        m = (h >= lo) & (h < lo + slab)
        pts = uv[m]
        if len(pts) > 20000:
            pts = pts[rng.choice(len(pts), 20000, replace=False)]
        k, c, r = ransac_circle(pts, rng, a.radius_range[0], a.radius_range[1], a.max_offset)
        if c is None:
            rows.append(dict(h=lo + slab / 2, n=int(m.sum()), r=None, frac=0, cov=0)); continue
        inl = pts[np.abs(np.linalg.norm(pts - c, axis=1) - r) < 0.002]
        ang = np.arctan2(inl[:, 1] - c[1], inl[:, 0] - c[0])
        cov = np.unique(((ang + np.pi) / (2 * np.pi) * 36).astype(int) % 36).size / 36
        rows.append(dict(h=float(lo + slab / 2), n=int(m.sum()), r=r, frac=k / len(pts), cov=cov,
                         cx=float(c[0]), cy=float(c[1])))
    return rows


def rim(rows, xyz, n, a, window):
    ok = [r["r"] is not None and r["cov"] >= a.coverage and r["frac"] >= a.inlier_fraction for r in rows]
    cand = [i for i in range(len(rows)) if ok[i] and sum(ok[max(0, i - 5):i]) >= 2]
    cand = [i for i in cand if window[0] <= rows[i]["h"] <= window[1]]
    if not cand:
        return None
    h0 = rows[cand[-1]]["h"]
    fine = [r for r in profile(xyz, n, a, slab=0.001, lo=h0 - 0.0075, hi=h0 + 0.0045)
            if r["r"] is not None and r["cov"] >= a.coverage]
    if not fine:
        return None
    top = max(fine, key=lambda r: r["r"])
    return dict(diameter=2 * top["r"], height=top["h"], coverage=top["cov"],
                centre_offset=float(np.hypot(top["cx"], top["cy"])))


def measure(plant: Path, a, show=False):
    rep = json.load(open(plant / "reports" / "report.json"))
    n = np.asarray(rep["up_axis"], float); n /= np.linalg.norm(n)
    t = rep["turntable_top_height"]
    xyz, _ = read_xyz(plant / "point_cloud" / "dense_point_cloud.ply")
    rows = profile(xyz, n, a)
    if show:
        for r in rows:
            print(f"h={r['h'] - t:+.3f} above table  n={r['n']:6d} " +
                  (f"r={r['r']:.4f} frac={r['frac']:.2f} cov={r['cov']:.2f}" if r["r"] else "-"))
    res = rim(rows, xyz, n, a, (t + a.window[0], t + a.window[1]))
    if res:
        res["height_above_turntable"] = res.pop("height") - t
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path); ap.add_argument("--set"); ap.add_argument("--samples", type=Path)
    ap.add_argument("--plant", type=Path, help="one plant folder (…/<set>/<acc>/<plant>)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--window", type=float, nargs=2, default=(0.10, 0.30), help="search height above turntable")
    ap.add_argument("--radius-range", type=float, nargs=2, default=(0.07, 0.14))
    ap.add_argument("--max-offset", type=float, default=0.08, help="max circle-centre distance from the axis")
    ap.add_argument("--search-radius", type=float, default=0.25, help="only points this close to the axis")
    ap.add_argument("--coverage", type=float, default=0.9, help="min angular coverage of a complete circle")
    ap.add_argument("--inlier-fraction", type=float, default=0.15)
    a = ap.parse_args()
    if a.plant:
        print(json.dumps(measure(a.plant, a, a.profile)))
        return
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "counting"))
    from samples import find_samples
    rows = []
    for s in find_samples(a.dataset, a.set, a.samples):
        r = measure(a.dataset / a.set / s, a) or {}
        rows.append(dict(sample_id=s, diameter=round(r["diameter"], 4) if r else "",
                         height_above_turntable=round(r["height_above_turntable"], 4) if r else "",
                         coverage=round(r["coverage"], 2) if r else ""))
        print(rows[-1], flush=True)
    out = a.out or Path(f"reference_{a.set}.tsv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} plants -> {out}; empty diameter = no circle found (check with --plant ... --profile)")


if __name__ == "__main__":
    main()
