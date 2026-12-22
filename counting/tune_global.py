#!/usr/bin/env python3
"""One clustering parameter set for several batches / sets, chosen so that it transfers across batches.

Re-uses the back-projection caches of finished count3d.py runs (one run folder per set: backprojection_cache/,
soil_heights.json, counts.csv), grid-searches the clustering parameters per class on the pooled plants and
reports how well a single set transfers:
  - leave-one-batch-out      (tune on the other batches, test on the held-out one: "a new user's new batch")
  - leave-one-accession-out  (genotype never seen during tuning)
Objective (per class): mean over batches of MAE / mean GT of that batch, so every batch counts equally whatever
its size or organ density; ties are broken by the pooled MAE.

  python tune_global.py --params BASE.json --gt gt.csv --out OUT \
      --run set_a=runs/set_a --run set_b=runs/set_b [--batch set_a=b1 --batch set_b=b2] [--exclude ids.txt]

gt.csv: sample_id, <class>_count_gt per class (lower-case class names), optional column `set` when the same
sample_id occurs in several sets. --exclude: sample ids to leave out (e.g. plants whose images were annotated for
detector training). Writes OUT/{best_params.json, metrics.json, top_combos.csv, counts_vs_gt.csv}.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import read_gt
from count3d import DEFAULT_GRID, cluster, load_cache


def views_for(job):
    path, soil, margin, cat, g = job
    c = load_cache(path, soil, margin)
    return [cluster(c, cat, eps, sc, mp, sp)[0] for sp in g["maximum_spread"] for eps in g["eps"]
            for sc in g["score_threshold"] for mp in g["minimum_mask_points"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", type=Path, required=True, help="base parameter file (classes, backprojection, soil_filter)")
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, help="SET=RUN_DIR, repeat per set")
    ap.add_argument("--batch", action="append", default=[], help="SET=BATCH (default: batch = set)")
    ap.add_argument("--exclude", type=Path, help="text file, one sample_id per line")
    ap.add_argument("--grid", type=Path, help="grid json (default: count3d.DEFAULT_GRID)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    base = json.loads(a.params.read_text())
    classes = {int(k): v for k, v in base["classes"].items()}
    sf = base.get("soil_filter"); margin = None if sf is None else sf.get("margin")
    g = json.loads(a.grid.read_text()) if a.grid else DEFAULT_GRID
    runs = dict(x.split("=", 1) for x in a.run)
    batch_of = {s: s for s in runs} | dict(x.split("=", 1) for x in a.batch)
    excl = set(a.exclude.read_text().split("\n")) if a.exclude else set()
    gt_rows = read_gt(a.gt)
    gt = {(r.get("set") or "", r["sample_id"]): r for r in gt_rows}

    samples = []   # (cache, soil, batch, set, sample_id, accession, {class: gt})
    for s, d in runs.items():
        d = Path(d)
        soil = json.loads((d / "soil_heights.json").read_text()) if sf else {}
        for r in csv.DictReader(open(d / "counts.csv")):
            sid = r["sample_id"]
            row = gt.get((s, sid)) or gt.get(("", sid))
            if row is None or sid in excl:
                continue
            samples.append((d / "backprojection_cache" / f"{sid}.npz", soil.get(sid), batch_of[s], s, sid,
                            sid.split("/", 1)[0], {n: int(row[f"{n.lower()}_count_gt"]) for n in classes.values()}))
    batch = np.array([x[2] for x in samples]); acc = np.array([x[5] for x in samples])
    print(f"{len(samples)} plants ({len(excl)} excluded ids):", {b: int((batch == b).sum()) for b in np.unique(batch)})
    allidx = np.arange(len(samples))

    def objective(preds, gv, idx):
        e = np.abs(preds[:, idx] - gv[idx]); bt = batch[idx]
        rel = np.mean([e[:, bt == b].mean(1) / gv[idx][bt == b].mean() for b in np.unique(bt)], axis=0)
        return rel, e.mean(1)

    def best(preds, gv, idx):
        rel, mae = objective(preds, gv, idx)
        return int(np.lexsort((mae, rel))[0])

    def summary(gv, p):
        out = {}
        for b in list(np.unique(batch)) + ["all"]:
            m = np.ones(len(gv), bool) if b == "all" else batch == b
            e = p[m] - gv[m]
            out[str(b)] = dict(n=int(m.sum()), MAE=round(float(np.abs(e).mean()), 2), bias=round(float(e.mean()), 2),
                               rel_MAE=round(float(np.abs(e).mean() / gv[m].mean()), 3),
                               r=round(float(np.corrcoef(gv[m], p[m])[0, 1]), 3) if m.sum() > 2 else None)
        return out

    a.out.mkdir(parents=True, exist_ok=True)
    report, bestp, per_plant, top = {}, {}, {}, []
    for cat, name in classes.items():
        gv = np.array([x[6][name] for x in samples])
        with ProcessPoolExecutor(a.workers) as ex:
            per = list(ex.map(views_for, [(x[0], x[1], margin, cat, g) for x in samples], chunksize=2))
        combos, preds, k = [], [], 0
        for sp in g["maximum_spread"]:
            for eps in g["eps"]:
                for sc in g["score_threshold"]:
                    for mp in g["minimum_mask_points"]:
                        for mv in g["minimum_views"]:
                            combos.append(dict(eps=eps, score_threshold=sc, minimum_mask_points=mp,
                                               minimum_views=mv, maximum_spread=sp))
                            preds.append([int((v[k] >= mv).sum()) for v in per])
                        k += 1
        preds = np.asarray(preds)
        b = best(preds, gv, allidx)
        lobo = np.zeros(len(gv), int); lobo_params = {}
        for bt in np.unique(batch):
            test = batch == bt; j = best(preds, gv, allidx[~test]); lobo[test] = preds[j, test]; lobo_params[str(bt)] = combos[j]
        loao = np.zeros(len(gv), int)
        for ac in np.unique(acc):
            test = acc == ac; loao[test] = preds[best(preds, gv, allidx[~test]), test]
        report[name] = dict(best_params=combos[b], tuned_on_all=summary(gv, preds[b]),
                            leave_one_batch_out=summary(gv, lobo), leave_one_batch_out_params=lobo_params,
                            leave_one_accession_out=summary(gv, loao))
        bestp[name] = combos[b]; per_plant[name] = (gv, preds[b], lobo)
        rel, mae = objective(preds, gv, allidx)
        for i in np.lexsort((mae, rel))[:30]:
            top.append(dict(class_name=name, **combos[i], rel_MAE_batch_mean=round(float(rel[i]), 4),
                            pooled_MAE=round(float(mae[i]), 2)))
        print(f"\n== {name}  best {combos[b]}")
        for label in ("tuned_on_all", "leave_one_batch_out", "leave_one_accession_out"):
            print(f"  {label:24s} " + " | ".join(f"{k} MAE {v['MAE']:.1f} bias {v['bias']:+.1f} r {v['r']}"
                                                for k, v in report[name][label].items()))
    params = dict(note=f"one parameter set for {len(np.unique(batch))} batches, tuned on {len(samples)} plants "
                       f"(tune_global.py)", classes=base["classes"], backprojection=base["backprojection"],
                  soil_filter=sf, clustering=bestp)
    (a.out / "best_params.json").write_text(json.dumps(params, indent=2) + "\n")
    (a.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with open(a.out / "top_combos.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(top[0])); w.writeheader(); w.writerows(top)
    with open(a.out / "counts_vs_gt.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch", "set", "sample_id"] + [f"{n.lower()}_{k}" for n in classes.values() for k in ("gt", "best", "lobo")])
        for i, x in enumerate(samples):
            w.writerow([x[2], x[3], x[4]] + [int(v[i]) for n in classes.values() for v in per_plant[n]])
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
