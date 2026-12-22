#!/usr/bin/env python3
"""Link reconstruction outputs + original images into the per-plant layout used by detection and counting
(nothing is copied):

  <dataset>/<set>/<accession>/<plant>/images/<ring>/        -> original images ($DATA/<set>/<acc>/<plant>/<ring>/)
  <dataset>/<set>/<accession>/<plant>/poses/camera.xml       -> <recon>/<set>/poses/<acc>/<plant>/camera.xml
  <dataset>/<set>/<accession>/<plant>/point_cloud/dense_point_cloud.ply
  <dataset>/<set>/<accession>/<plant>/reports/report.json

Checks every plant: each posed camera of camera.xml has its image <group>/<label>.jpg, the image size equals the
camera's calibration resolution (count3d.py refuses otherwise) and report.json has up_axis + turntable_top_height.
Existing real files (e.g. written by reference/rescale_by_reference.py) are kept.

  python make_dataset_tree.py --plants plants.tsv --images $DATA --recon outputs --out dataset
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not dst.is_symlink():
        return
    if dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def check_plant(plant_dir: Path, min_cameras: int) -> list[str]:
    problems = []
    root = ET.parse(plant_dir / "poses" / "camera.xml").getroot()
    res = {}
    for s in root.findall(".//sensors/sensor"):
        cal = s.find("calibration[@class='adjusted']")
        cal = s.find("calibration") if cal is None else cal
        r = cal.find("resolution")
        res[s.get("id")] = (int(r.get("width")), int(r.get("height")))
    n = 0
    for g in root.findall(".//cameras/group"):
        for c in g.findall("camera"):
            if not c.findtext("transform"):
                continue
            n += 1
            img = plant_dir / "images" / g.get("label") / f"{c.get('label')}.jpg"
            if not img.is_file():
                problems.append(f"missing image {g.get('label')}/{c.get('label')}.jpg"); continue
            with Image.open(img) as im:
                if im.size != res[c.get("sensor_id", "0")]:
                    problems.append(f"size {im.size} != camera.xml {res[c.get('sensor_id', '0')]}: {img.name}")
    if n < min_cameras:
        problems.append(f"only {n} posed cameras")
    rep = json.load(open(plant_dir / "reports" / "report.json"))
    problems += [f"report.json lacks {k}" for k in ("up_axis", "turntable_top_height") if k not in rep]
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plants", type=Path, required=True, help="plants.tsv: set accession plant [ring_radius]")
    ap.add_argument("--images", type=Path, required=True, help="image dataset root ($DATA of run_plant.sh)")
    ap.add_argument("--recon", type=Path, required=True, help="reconstruction output root ($OUT of run_plant.sh)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-cameras", type=int, default=1)
    a = ap.parse_args()
    per_set, bad = {}, 0
    for line in a.plants.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        set_, acc, plant = line.split("\t")[:3]
        d = a.out / set_ / acc / plant
        src = a.images / set_ / acc / plant
        for ring in sorted(p.name for p in src.iterdir() if p.is_dir()):
            link(Path(os.path.realpath(src / ring)), d / "images" / ring)
        r = a.recon.resolve() / set_
        link(r / "poses" / acc / plant / "camera.xml", d / "poses" / "camera.xml")
        link(r / "point_clouds" / acc / plant / "dense_point_cloud.ply", d / "point_cloud" / "dense_point_cloud.ply")
        link(r / "reports" / acc / plant / "report.json", d / "reports" / "report.json")
        problems = check_plant(d, a.min_cameras)
        if problems:
            bad += 1
            print(f"PROBLEM {set_} {acc}/{plant}: " + "; ".join(problems[:5]))
        per_set[set_] = per_set.get(set_, 0) + 1
    for s, n in per_set.items():
        print(f"{s:28s} {n:3d} plants")
    print(f"total {sum(per_set.values())} plants under {a.out}, {bad} with problems")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
