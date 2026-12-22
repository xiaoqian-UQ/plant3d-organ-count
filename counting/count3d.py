#!/usr/bin/env python3
"""Organ counting: YOLO instance masks -> 3D -> DBSCAN multi-view clusters.

Method
  1. The plant's dense point cloud is voxel-downsampled and projected into every camera (camera.xml, Brown
     distortion); a coarse z-buffer keeps only the points visible from that camera.
  2. Visible points inside a YOLO mask belong to that mask. Per mask: 3D centre = median point,
     spread = 90th percentile distance to the centre; masks with too few points are dropped.
  3. Soil filter (optional): masks whose centre lies more than `margin` below the soil surface are ignored.
     Soil surface = strongest peak of the height histogram of the dense cloud inside a search window above the
     turntable top (report.json), or values given with --soil-heights.
  4. Per plant and class: filter masks by score / point count / spread, DBSCAN (min_samples=1) on the mask
     centres, and count the clusters seen from >= minimum_views distinct cameras. Organ position = mean of the
     mask centres of the cluster (clusters_3d.csv).

Modes
  predict  apply a parameter file -> counts.csv, clusters_3d.csv (+ counts_vs_gt.csv, metrics.json with --gt)
  tune     needs --gt: grid search of the clustering parameters per class; reports tuned-on-all metrics and
           leave-one-accession-out cross-validation; writes best_params.json (usable with predict --params)

Units are those of the reconstruction (metres with reconstruction/ outputs); all lengths in the parameter file
use the same unit.

  python count3d.py predict --dataset D --set S --pred YOLO_OUT --out RUN --params ../configs/chickpea_ft1.json
  python count3d.py tune    --dataset D --set S --pred YOLO_OUT --out RUN --params BASE.json --gt gt.csv
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from common import (load_classes, metrics, parse_camera_xml, read_gt, read_ply_xyz, record_path,
                    visible_projected_points, voxel_downsample, write_csv)
from samples import find_samples

HERE = Path(__file__).resolve().parent
DEFAULT_GRID = dict(eps=[0.003, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.020, 0.025, 0.030],
                    score_threshold=[0.25, 0.35, 0.50, 0.65], minimum_mask_points=[3, 5, 10],
                    minimum_views=[1, 2, 3, 4, 5, 6, 8, 10, 12], maximum_spread=[0.020, 0.035, 0.060, 1.0])


# ---------------------------------------------------------------- back-projection
def load_points(plant: Path, source: str, voxel: float) -> np.ndarray:
    rel = "point_cloud/dense_point_cloud.ply" if source == "pc" else source   # any other value: path in the plant folder
    return voxel_downsample(np.asarray(read_ply_xyz(plant / rel), dtype=np.float32), voxel)


def mask_of(prediction: dict):
    m = prediction["mask"]
    local = mask_utils.decode({"size": m["size"], "counts": m["counts"].encode("ascii")})
    ox, oy = (int(v) for v in m["origin_xy"])
    return local, ox, oy


def backproject(job) -> dict:
    """one plant -> cache npz with one row per mask that received 3D points"""
    sample_id, plant, pred, cache_root, bp, force = job
    t0 = time.perf_counter()
    cache, summ = cache_root / f"{sample_id}.npz", cache_root / f"{sample_id}.summary.json"
    if cache.is_file() and summ.is_file() and not force:
        return json.loads(summ.read_text())
    calibrations, cameras = parse_camera_xml(plant / "poses" / "camera.xml")
    ring_of = {g: i for i, g in enumerate(sorted({c.group for c in cameras}))}
    xyz = load_points(plant, bp["source"], bp["voxel_size"])
    rows = {k: [] for k in ("centroids", "category_ids", "scores", "point_counts", "camera_ids", "ring_ids",
                            "spatial_spreads")}
    masks_total = 0
    for camera in cameras:
        cal = calibrations[camera.sensor_id]
        rp = record_path(pred, sample_id, camera)
        if not rp.is_file():
            raise FileNotFoundError(f"no YOLO record for {sample_id} {camera.group}/{camera.label}: {rp}")
        rec = json.loads(rp.read_text())
        if int(rec["width"]) != cal.width or int(rec["height"]) != cal.height:
            raise RuntimeError(f"image size differs from camera.xml: {sample_id}/{camera.group}/{camera.label}")
        vis, vu, vv = visible_projected_points(xyz, camera, cal, bp["zbuffer_cell"], bp["depth_tolerance"])
        tree = cKDTree(np.column_stack((vu, vv))) if vis.size else None
        for pr in rec["predictions"]:
            masks_total += 1
            if tree is None:
                continue
            x, y, w, h = (float(t) for t in pr["bbox_xywh"])
            cand = tree.query_ball_point([x + w / 2, y + h / 2], max(w, h) / 2 + 2.0, p=np.inf)
            if not cand:
                continue
            cand = np.asarray(cand, dtype=np.int64)
            local, ox, oy = mask_of(pr)
            lu, lv = vu[cand] - ox, vv[cand] - oy
            ok = (lu >= 0) & (lu < local.shape[1]) & (lv >= 0) & (lv < local.shape[0])
            cand, lu, lv = cand[ok], lu[ok], lv[ok]
            if cand.size == 0:
                continue
            idx = vis[cand[local[lv, lu] > 0]]
            if idx.size < bp["minimum_mask_points"]:
                continue
            pts = xyz[idx]
            c = np.median(pts, axis=0)
            rows["centroids"].append(c.astype(np.float32))
            rows["category_ids"].append(int(pr["category_id"]))
            rows["scores"].append(float(pr["score"]))
            rows["point_counts"].append(int(len(pts)))
            rows["camera_ids"].append(camera.index)
            rows["ring_ids"].append(ring_of[camera.group])
            rows["spatial_spreads"].append(float(np.percentile(np.linalg.norm(pts - c, axis=1), 90)))
    dt = dict(centroids=np.float32, category_ids=np.int8, scores=np.float32, point_counts=np.int32,
              camera_ids=np.int16, ring_ids=np.int8, spatial_spreads=np.float32)
    arr = {k: np.asarray(v, dtype=dt[k]) for k, v in rows.items()}
    arr["centroids"] = arr["centroids"].reshape(-1, 3)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f".{cache.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, **arr)
    os.replace(tmp, cache)
    s = dict(sample_id=sample_id, points=int(xyz.shape[0]), cameras=len(cameras), masks_total=masks_total,
             masks_with_3d=int(len(arr["scores"])), seconds=round(time.perf_counter() - t0, 1),
             **{f"masks_3d_class_{c}": int((arr["category_ids"] == c).sum()) for c in np.unique(arr["category_ids"])})
    summ.write_text(json.dumps(s, indent=2) + "\n")
    return s


def run_backprojection(samples, root, pred, out, bp, workers, force):
    cache_root = out / "backprojection_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    jobs = [(s, root / s, pred, cache_root, bp, force) for s in samples]
    summaries = []
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(backproject, j) for j in jobs]
        for i, f in enumerate(as_completed(fs), 1):
            s = f.result(); summaries.append(s)
            print(f"{i}/{len(jobs)} {s['sample_id']}  masks with 3D points {s['masks_with_3d']}  {s['seconds']}s",
                  flush=True)
    write_csv(out / "backprojection_summary.csv", sorted(summaries, key=lambda r: r["sample_id"]))
    return cache_root


# ---------------------------------------------------------------- soil filter
def soil_height(job) -> dict:
    """soil surface along up_axis: strongest peak (bins of `bin`, moving sum over `smooth_bins`) of the dense-cloud
    height histogram inside [turntable top + lo, turntable top + hi]"""
    plant, sf = job
    rep = json.load(open(plant / "reports" / "report.json"))
    up = np.asarray(rep["up_axis"], float); up /= np.linalg.norm(up)
    h = np.asarray(read_ply_xyz(plant / "point_cloud" / "dense_point_cloud.ply"), dtype=np.float64) @ up
    t = rep["turntable_top_height"]
    lo, hi = sf.get("search_above_turntable", [0.08, 0.30])
    b = sf.get("bin", 0.002)
    bins = np.arange(t + lo, t + hi, b)
    hist, _ = np.histogram(h, bins)
    i = int(np.argmax(np.convolve(hist, np.ones(sf.get("smooth_bins", 5)), "same")))
    return dict(up_axis=up.tolist(), soil_h=float(bins[i] + b / 2), table_h=float(t))


def soil_heights(samples, root: Path, out: Path, sf: dict, workers: int, given: Path | None) -> dict:
    """per plant {up_axis, soil_h, table_h}; values in --soil-heights (e.g. manual corrections) take precedence;
    computed values are cached in <out>/soil_heights.json"""
    f = out / "soil_heights.json"
    known = json.loads(f.read_text()) if f.exists() else {}
    if given is not None:
        known.update(json.loads(given.read_text()))
    todo = [s for s in samples if s not in known]
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for s, r in zip(todo, ex.map(soil_height, [(root / s, sf) for s in todo])):
                known[s] = r
    f.write_text(json.dumps(known, indent=1) + "\n")
    return known


# ---------------------------------------------------------------- clustering
def load_cache(path: Path, soil: dict | None = None, margin: float | None = None) -> dict:
    with np.load(path) as z:
        c = {k: z[k] for k in z.files}
    if margin is not None:  # drop masks whose 3D centre is below soil level - margin (pot labels, soil)
        keep = c["centroids"] @ np.asarray(soil["up_axis"]) >= soil["soil_h"] - margin
        c = {k: v[keep] for k, v in c.items()}
    return c


def cluster(cache, cat, eps, score, minpts, spread):
    keep = ((cache["category_ids"] == cat) & (cache["scores"] >= score) &
            (cache["point_counts"] >= minpts) & (cache["spatial_spreads"] <= spread))
    c = cache["centroids"][keep]
    if len(c) == 0:
        return np.empty(0, int), keep, np.empty(0, int)
    lab = DBSCAN(eps=eps, min_samples=1).fit_predict(c)
    cams = cache["camera_ids"][keep]
    views = np.array([np.unique(cams[lab == l]).size for l in range(lab.max() + 1)])
    return views, keep, lab


def organ_centres(cache, cp: dict, cat: int):
    """(centres (n, 3), detections per organ, views per organ) of the counted organs of one class"""
    views, keep, lab = cluster(cache, cat, cp["eps"], cp["score_threshold"], cp["minimum_mask_points"],
                               cp["maximum_spread"])
    cen = cache["centroids"][keep]
    sel = [l for l, nv in enumerate(views) if nv >= cp["minimum_views"]]
    C = np.array([cen[lab == l].mean(0) for l in sel]).reshape(-1, 3)
    return C, [int((lab == l).sum()) for l in sel], [int(views[l]) for l in sel]


def plant_cache(cache_root, sample, soil, sf):
    margin = None if sf is None else sf.get("margin")
    return load_cache(cache_root / f"{sample}.npz", soil.get(sample), margin)


# ---------------------------------------------------------------- modes
def cmd_predict(a):
    params = json.loads(a.params.read_text())
    classes = load_classes(params)
    bp, sf = params["backprojection"], params.get("soil_filter")
    root = a.dataset / a.set
    samples = find_samples(a.dataset, a.set, a.samples)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "params_used.json").write_text(json.dumps(params, indent=2) + "\n")
    cache_root = run_backprojection(samples, root, a.pred, a.out, bp, a.workers, a.force)
    soil = soil_heights(samples, root, a.out, sf, a.workers, a.soil_heights) if sf else {}
    counts, clusters = [], []
    for s in samples:
        c = plant_cache(cache_root, s, soil, sf)
        acc, plant = s.split("/", 1)
        row = dict(sample_id=s, accession=acc, plant=plant)
        for cat, name in classes.items():
            C, ndet, nviews = organ_centres(c, params["clustering"][name], cat)
            row[f"{name.lower()}_count"] = len(C)
            clusters += [dict(sample_id=s, class_name=name, organ=k, x=float(p[0]), y=float(p[1]), z=float(p[2]),
                              detections=d, unique_views=v) for k, (p, d, v) in enumerate(zip(C, ndet, nviews))]
        counts.append(row)
    write_csv(a.out / "counts.csv", counts)
    if clusters:
        write_csv(a.out / "clusters_3d.csv", clusters)
    print(f"wrote {a.out / 'counts.csv'} ({len(counts)} plants)")
    if a.gt:
        gt = {r["sample_id"]: r for r in read_gt(a.gt)}
        rows = [r for r in counts if r["sample_id"] in gt]
        if not rows:
            print("no plant of this run is in the GT file; metrics skipped"); return
        rep, out_rows = dict(params=str(a.params), samples=len(rows)), []
        for name in classes.values():
            n = name.lower()
            g = np.array([int(gt[r["sample_id"]][f"{n}_count_gt"]) for r in rows])
            p = np.array([r[f"{n}_count"] for r in rows])
            rep[name] = metrics(g, p) if len(rows) >= 3 else dict(MAE=float(np.abs(p - g).mean()))
        for r in rows:
            out_rows.append(dict(sample_id=r["sample_id"], **{k: v for n in classes.values() for k, v in
                                 ((f"{n.lower()}_gt", gt[r["sample_id"]][f"{n.lower()}_count_gt"]),
                                  (f"{n.lower()}_pred", r[f"{n.lower()}_count"]))}))
        write_csv(a.out / "counts_vs_gt.csv", out_rows)
        (a.out / "metrics.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps(rep, indent=2))


def _sample_views(job):
    path, soil, margin, cat, g = job
    c = load_cache(path, soil, margin)
    return [cluster(c, cat, eps, sc, mp, sp)[0] for sp in g["maximum_spread"] for eps in g["eps"]
            for sc in g["score_threshold"] for mp in g["minimum_mask_points"]]


def grid_predictions(jobs, cat, g, workers):
    """counts of every parameter combination: (list of combos, array combos x plants)"""
    with ProcessPoolExecutor(workers) as ex:
        per_sample = list(ex.map(_sample_views, [(p, s, m, cat, g) for p, s, m in jobs]))
    combos, preds, k = [], [], 0
    for sp in g["maximum_spread"]:
        for eps in g["eps"]:
            for sc in g["score_threshold"]:
                for mp in g["minimum_mask_points"]:
                    for mv in g["minimum_views"]:
                        combos.append(dict(eps=eps, score_threshold=sc, minimum_mask_points=mp,
                                           minimum_views=mv, maximum_spread=sp))
                        preds.append([int((v[k] >= mv).sum()) for v in per_sample])
                    k += 1
    return combos, np.asarray(preds)


def best_index(preds, gt, idx):
    """objective: MAE, then RMSE, then |bias|"""
    err = preds[:, idx] - gt[idx]
    mae = np.abs(err).mean(1); rmse = np.sqrt((err ** 2).mean(1)); bias = np.abs(err.mean(1))
    return int(np.lexsort((bias, rmse, mae))[0])


def cmd_tune(a):
    params = json.loads(a.params.read_text())
    classes = load_classes(params) if "clustering" in params else {int(k): v for k, v in params["classes"].items()}
    bp, sf = params["backprojection"], params.get("soil_filter")
    gt = {r["sample_id"]: r for r in read_gt(a.gt)}
    root = a.dataset / a.set
    samples = [s for s in find_samples(a.dataset, a.set, a.samples) if s in gt]
    if len(samples) < 2:
        raise SystemExit("tune needs at least 2 plants that are in the GT file")
    a.out.mkdir(parents=True, exist_ok=True)
    cache_root = run_backprojection(samples, root, a.pred, a.out, bp, a.workers, a.force)
    soil = soil_heights(samples, root, a.out, sf, a.workers, a.soil_heights) if sf else {}
    margin = None if sf is None else sf.get("margin")
    g = json.loads(a.grid.read_text()) if a.grid else DEFAULT_GRID
    jobs = [(cache_root / f"{s}.npz", soil.get(s), margin) for s in samples]
    acc = np.array([s.split("/", 1)[0] for s in samples])
    allidx = np.arange(len(samples))
    best, report, grids, per = {}, {}, [], {}
    for cat, name in classes.items():
        gtv = np.array([int(gt[s][f"{name.lower()}_count_gt"]) for s in samples])
        combos, preds = grid_predictions(jobs, cat, g, a.workers)
        b = best_index(preds, gtv, allidx)
        cv = np.zeros(len(samples), int)
        for grp in np.unique(acc):                      # leave-one-accession-out
            test = acc == grp
            cv[test] = preds[best_index(preds, gtv, allidx[~test]), test]
        best[name] = combos[b]
        report[name] = dict(params=combos[b], tuned=metrics(gtv, preds[b]),
                            cv_leave_one_accession_out=metrics(gtv, cv) if len(np.unique(acc)) > 1 else None)
        grids += [dict(class_name=name, **c, **metrics(gtv, preds[i])) for i, c in enumerate(combos)]
        per[name] = (gtv, preds[b], cv)
    write_csv(a.out / "cluster_grid_search.csv", grids)
    rows = []
    for i, s in enumerate(samples):
        r = dict(sample_id=s)
        for name in classes.values():
            n = name.lower()
            r[f"{n}_gt"], r[f"{n}_pred"], r[f"{n}_pred_cv"] = (int(per[name][0][i]), int(per[name][1][i]),
                                                              int(per[name][2][i]))
        rows.append(r)
    write_csv(a.out / "counts_vs_gt.csv", rows)
    out = dict(note=f"tuned on {a.set} ({len(samples)} plants)", classes={str(k): v for k, v in classes.items()},
               backprojection=bp, soil_filter=sf, clustering=best)
    (a.out / "best_params.json").write_text(json.dumps(out, indent=2) + "\n")
    (a.out / "metrics.json").write_text(json.dumps(dict(samples=len(samples), **report), indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for m in ("predict", "tune"):
        p = sub.add_parser(m)
        p.add_argument("--dataset", type=Path, required=True, help="root holding <set>/<accession>/<plant>/")
        p.add_argument("--set", required=True)
        p.add_argument("--pred", type=Path, required=True, help="detection/predict_yolo.py --output folder")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--params", type=Path, required=True,
                       help="parameter file (configs/*.json); for tune only classes / backprojection / soil_filter "
                            "are used")
        p.add_argument("--samples", type=Path, help="optional text file, one <accession>/<plant> per line")
        p.add_argument("--soil-heights", type=Path, help="optional json {sample_id: {up_axis, soil_h, table_h}} "
                                                         "overriding the computed soil surface of these plants")
        p.add_argument("--workers", type=int, default=8, help="CPU processes")
        p.add_argument("--force", action="store_true", help="redo the back-projection cache")
        p.add_argument("--gt", type=Path, required=(m == "tune"),
                       help="csv: sample_id (<accession>/<plant>), <class>_count_gt per class (lower-case names)")
        if m == "tune":
            p.add_argument("--grid", type=Path, help="json with lists eps, score_threshold, minimum_mask_points, "
                                                     "minimum_views, maximum_spread (default: DEFAULT_GRID)")
    a = ap.parse_args()
    (cmd_predict if a.mode == "predict" else cmd_tune)(a)


if __name__ == "__main__":
    main()
