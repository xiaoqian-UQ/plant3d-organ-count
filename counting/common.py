"""Shared helpers: camera.xml (Metashape-style) parsing, projection with Brown distortion, z-buffer visibility,
PLY reading, voxel down-sampling, YOLO record paths, CSV / metric helpers, class configuration."""
from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Calibration:
    width: int
    height: int
    f: float
    cx: float          # principal point offset from the image centre (Metashape convention)
    cy: float
    k1: float
    k2: float
    k3: float
    p1: float
    p2: float


@dataclass(frozen=True)
class Camera:
    index: int
    sensor_id: int
    group: str         # ring / folder name, e.g. "bottom"
    label: str         # image file stem, e.g. "bottom01"
    rotation: np.ndarray   # camera-to-world
    center: np.ndarray


# ---------------------------------------------------------------- classes
def load_classes(params: dict) -> dict[int, str]:
    """{category_id: name} from the parameter file. category_id = YOLO class index + 1 (as written by
    detection/predict_yolo.py). Every class listed here is counted and must have a clustering entry."""
    if "classes" not in params:
        raise SystemExit('parameter file has no "classes" entry, e.g. "classes": {"1": "Pod", "2": "Flower"}')
    classes = {int(k): str(v) for k, v in params["classes"].items()}
    missing = [n for n in classes.values() if n not in params.get("clustering", {})]
    if missing:
        raise SystemExit(f'no "clustering" parameters for class(es): {", ".join(missing)}')
    return classes


# ---------------------------------------------------------------- point clouds
_PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
              "char": "i1", "int8": "i1", "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
              "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4"}


def read_ply(path: Path) -> np.ndarray:
    """binary little-endian PLY vertex element -> structured array (fields as in the header)"""
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"PLY header is incomplete: {path}")
            header.append(line.decode("ascii").strip())
            if header[-1] == "end_header":
                break
        if not any(l.startswith("format binary_little_endian") for l in header):
            raise ValueError(f"only binary_little_endian PLY is supported: {path}")
        n = int(next(l for l in header if l.startswith("element vertex")).split()[-1])
        props = []
        in_vertex = False
        for l in header:
            if l.startswith("element"):
                in_vertex = l.startswith("element vertex")
            elif l.startswith("property") and in_vertex:
                _, t, name = l.split()[:3]
                props.append((name, _PLY_TYPES[t]))
        return np.fromfile(fh, dtype=np.dtype(props), count=n)


def read_ply_xyz(path: Path) -> np.ndarray:
    v = read_ply(path)
    return np.column_stack((v["x"], v["y"], v["z"]))


def read_ply_xyz_rgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    v = read_ply(path)
    return (np.column_stack((v["x"], v["y"], v["z"])).astype(np.float32),
            np.column_stack((v["red"], v["green"], v["blue"])))


def voxel_indices(xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    """indices of one point per occupied voxel (the first in file order), sorted"""
    q = np.floor((xyz - xyz.min(axis=0)) / voxel_size).astype(np.int64)
    d = q.max(axis=0) + 1
    _, idx = np.unique(q[:, 0] + d[0] * (q[:, 1] + d[1] * q[:, 2]), return_index=True)
    return np.sort(idx)


def voxel_downsample(xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    return np.asarray(xyz[voxel_indices(xyz, voxel_size)], dtype=np.float32)


# ---------------------------------------------------------------- cameras
def parse_camera_xml(path: Path) -> tuple[dict[int, Calibration], list[Camera]]:
    root = ET.parse(path).getroot()
    calibrations: dict[int, Calibration] = {}
    for sensor in root.findall(".//sensors/sensor"):
        cal = sensor.find("calibration[@class='adjusted']")
        if cal is None:
            cal = sensor.find("calibration")
        if cal is None or cal.find("resolution") is None:
            continue
        res = cal.find("resolution")
        num = lambda name: float(cal.findtext(name) or 0.0)  # noqa: E731
        calibrations[int(sensor.get("id"))] = Calibration(
            width=int(res.get("width")), height=int(res.get("height")), f=num("f"), cx=num("cx"), cy=num("cy"),
            k1=num("k1"), k2=num("k2"), k3=num("k3"), p1=num("p1"), p2=num("p2"))
    if not calibrations:
        raise ValueError(f"no calibration in {path}")
    scale_text = root.findtext(".//component/transform/scale")
    component_scale = 1.0 if scale_text is None else float(scale_text)
    cameras: list[Camera] = []
    for group in root.findall(".//cameras/group"):
        for el in group.findall("camera"):
            t = el.findtext("transform")
            if not t:
                continue
            M = np.asarray([float(x) for x in t.split()], dtype=np.float64).reshape(4, 4)
            cameras.append(Camera(index=int(el.get("id")), sensor_id=int(el.get("sensor_id", "0")),
                                  group=str(group.get("label")), label=str(el.get("label")),
                                  rotation=M[:3, :3], center=M[:3, 3] * component_scale))
    cameras.sort(key=lambda c: c.index)
    return calibrations, cameras


def project_points(xyz: np.ndarray, camera: Camera, cal: Calibration):
    """world points -> pixel u, v (Brown distortion, Metashape convention) and depth"""
    p = (xyz.astype(np.float64) - camera.center) @ camera.rotation
    depth = p[:, 2]
    z = np.where(depth > 1e-9, depth, 1.0)
    x, y = p[:, 0] / z, p[:, 1] / z
    r2 = x * x + y * y
    radial = 1.0 + cal.k1 * r2 + cal.k2 * r2 * r2 + cal.k3 * r2 * r2 * r2
    xd = x * radial + cal.p1 * (r2 + 2.0 * x * x) + 2.0 * cal.p2 * x * y
    yd = y * radial + cal.p2 * (r2 + 2.0 * y * y) + 2.0 * cal.p1 * x * y
    return cal.width * 0.5 + cal.cx + cal.f * xd, cal.height * 0.5 + cal.cy + cal.f * yd, depth


def visible_projected_points(xyz, camera, cal, zbuffer_cell: int, depth_tolerance: float):
    """indices (and rounded pixels) of the points visible in this camera: a coarse z-buffer of
    zbuffer_cell x zbuffer_cell pixel cells keeps points within depth_tolerance of the nearest one"""
    uf, vf, depth = project_points(xyz, camera, cal)
    u, v = np.rint(uf).astype(np.int32), np.rint(vf).astype(np.int32)
    ok = np.isfinite(uf) & np.isfinite(vf) & (depth > 0) & (u >= 0) & (u < cal.width) & (v >= 0) & (v < cal.height)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return idx, u[idx], v[idx]
    gw, gh = math.ceil(cal.width / zbuffer_cell), math.ceil(cal.height / zbuffer_cell)
    cells = (v[idx] // zbuffer_cell) * gw + u[idx] // zbuffer_cell
    zmin = np.full(gw * gh, np.inf, dtype=np.float32)
    np.minimum.at(zmin, cells, depth[idx].astype(np.float32))
    idx = idx[depth[idx] <= zmin[cells] + depth_tolerance]
    return idx, u[idx], v[idx]


def record_path(prediction_root: Path, sample_id: str, camera: Camera) -> Path:
    """YOLO record of one image, as written by detection/predict_yolo.py"""
    return prediction_root / "records" / sample_id / camera.group / f"{camera.label}.jpg.json"


# ---------------------------------------------------------------- tables
def read_gt(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    e = pred.astype(np.float64) - gt.astype(np.float64)
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e * e))),
            "bias_pred_minus_gt": float(np.mean(e)),
            "R2": float(1.0 - np.sum(e * e) / np.sum((gt - gt.mean()) ** 2)),
            "Pearson_r": float(np.corrcoef(gt, pred)[0, 1])}


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())
