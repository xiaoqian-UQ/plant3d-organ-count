#!/usr/bin/env python3
"""Convert a COLMAP sparse model (RADIAL cameras) + fused dense cloud of a turntable capture into the pipeline's
inputs: poses/<sample>/camera.xml (Metashape-style XML) and point_clouds/<sample>/dense_point_cloud.ply.

* Frame: turntable axis = normal of the plane through all camera centres, oriented from the first ring to the last
  ring of --rings (low -> high cameras); origin = centre of the --scale-ring circle (least-squares circle fit).
  World orientation is kept; the axis is stored in report.json as up_axis.
* Scale: the --scale-ring radius becomes --ring-radius (measure it on your rig, in the unit you want, e.g. metres).
  If unknown, use 1 and rescale afterwards with a reference object (reference/rescale_by_reference.py).
* Crop: keep points inside the turntable cylinder (--crop-radius) and above the turntable top (+ --above);
  isolated points are removed (--nn-radius / --nn-min).
Images must be named <ring>/<anything ending in the view number>.jpg (e.g. bottom/bottom07.jpg).

Usage: colmap_to_camera_xml.py <sparse_model_dir> <fused.ply> <out_data_root> <sample_id> --ring-radius R
       [--rings bottom,middle,up] [--scale-ring middle] [--views-per-ring 36]
       [--crop-radius 0.45] [--above 0.008] [--nn-radius 0.006 --nn-min 8] [--report report.json]
All lengths are in output units (after scaling).
"""
from __future__ import annotations

import argparse
import re
import json
import struct
import sys
from pathlib import Path

import numpy as np



# ---------------------------------------------------------------- COLMAP binary readers
def read_cameras_bin(path):
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            nparams = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}[model]
            params = struct.unpack("<" + "d" * nparams, f.read(8 * nparams))
            cams[cid] = {"model": model, "width": w, "height": h, "params": params}
    return cams


def read_images_bin(path):
    imgs = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid = struct.unpack("<i", f.read(4))[0]
            qw, qx, qy, qz, tx, ty, tz = struct.unpack("<7d", f.read(56))
            cid = struct.unpack("<i", f.read(4))[0]
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            npts = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * npts)
            imgs[iid] = {"name": name.decode(), "q": (qw, qx, qy, qz), "t": np.array([tx, ty, tz]), "camera_id": cid}
    return imgs


def qvec2rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_ply(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        n = int(next(l for l in header if l.startswith("element vertex")).split()[-1])
        props = [l.split() for l in header if l.startswith("property")]
        tmap = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}
        dt = np.dtype([(p[2], tmap[p[1]]) for p in props])
        return np.fromfile(f, dtype=dt, count=n)


def lowest_strong_slab(h, rad, search_r=0.22, bin_w=0.002, frac=0.25, smooth=3, merge=0.015):
    """Turntable top = LOWEST local maximum of the height histogram (2 mm bins, 3-bin smoothing) of points within
    search_r of the axis that reaches frac x the highest bin (densest peak within `merge` above it = turntable top
    surface). The densest slab overall is often the soil surface + pot rim
    (tall plants), which lies one pot height (~0.18) above the turntable; the turntable is the first strong slab."""
    hh = h[rad < search_r]
    edges = np.arange(hh.min(), hh.max() + bin_w, bin_w)
    hist, _ = np.histogram(hh, edges)
    s = np.convolve(hist, np.ones(smooth) / smooth, "same")
    peaks = [i for i in range(1, len(s) - 1) if s[i] >= frac * s.max() and s[i] >= s[i - 1] and s[i] >= s[i + 1]]
    mid = lambda i: float(0.5 * (edges[i] + edges[i + 1]))
    top = int(np.argmax(s))
    k = peaks[0] if peaks else top
    # a textured turntable gives several peaks within ~1 cm (edge/lip, markers, top surface): take the densest of them
    near = [i for i in peaks if edges[i] - edges[k] <= merge]
    if near:
        k = max(near, key=lambda i: s[i])
    info = {"method": "lowest_peak", "peaks": [round(mid(i), 4) for i in peaks], "densest_slab_height": mid(top),
            "densest_minus_table": mid(top) - mid(k)}   # ~pot height (0.16-0.19) when the densest slab is the soil
    return mid(k), info


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sparse")
    ap.add_argument("fused")
    ap.add_argument("out_root")
    ap.add_argument("sample_id")
    ap.add_argument("--ring-radius", type=float, required=True,
                    help="radius of the --scale-ring camera circle after scaling (output units, e.g. metres)")
    ap.add_argument("--rings", default="bottom,middle,up", help="ring folders, lowest cameras first")
    ap.add_argument("--scale-ring", default="middle", help="ring whose circle defines origin and scale")
    ap.add_argument("--views-per-ring", type=int, default=36, help="camera ids: ring position x this + view - 1")
    ap.add_argument("--crop-radius", type=float, default=0.45, help="turntable cylinder radius (output units)")
    ap.add_argument("--above", type=float, default=0.008,
                    help="cut this far above the turntable top (removes the turntable disc; set-1 units)")
    ap.add_argument("--nn-radius", type=float, default=0.006, help="outlier filter radius (output units)")
    ap.add_argument("--nn-min", type=int, default=8, help="min neighbours within nn-radius to keep a point")
    ap.add_argument("--table", choices=["lowest_peak", "slab", "lowest"], default="lowest_peak",
                    help="lowest_peak: lowest strong slab within --table-search-radius (turntable top; robust to tall "
                         "plants whose soil slab is denser); slab: original rule = densest slab in the lower 40%% of "
                         "heights (picks the soil on tall plants); lowest: 0.2th pct height of points near the axis")
    ap.add_argument("--table-search-radius", type=float, default=0.22,
                    help="lowest_peak: only points within this radius (turntable disc, output units)")
    ap.add_argument("--table-height", type=float, default=None,
                    help="turntable-top height (output units, axis frame) measured on another fusion of the same model")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    rings_order = a.rings.split(",")
    cams = read_cameras_bin(Path(a.sparse) / "cameras.bin")
    imgs = read_images_bin(Path(a.sparse) / "images.bin")
    # camera centres / rotations (camera-to-world)
    recs = []
    for im in imgs.values():
        ring = im["name"].split("/")[0]
        idx = int(re.search(r"(\d+)$", Path(im["name"]).stem).group(1))
        Rw2c = qvec2rot(im["q"])
        C = -Rw2c.T @ im["t"]
        recs.append({"ring": ring, "index": rings_order.index(ring) * a.views_per_ring + idx - 1, "label": Path(im["name"]).stem,
                     "R": Rw2c.T, "C": C, "camera_id": im["camera_id"]})
    C = np.array([r["C"] for r in recs])
    rings = np.array([r["ring"] for r in recs])
    # turntable axis = normal of the plane through all camera centres, oriented bottom -> up
    n = np.linalg.svd(C - C.mean(0))[2][2]
    if (C[rings == rings_order[-1]].mean(0) - C[rings == rings_order[0]].mean(0)) @ n < 0:
        n = -n
    # axis point: least-squares circle centre of the middle ring projected on the plane
    def ring_circle(P):
        e1 = np.linalg.svd(P - P.mean(0))[2][0]
        e2 = np.cross(n, e1)
        uv = np.column_stack([(P - P.mean(0)) @ e1, (P - P.mean(0)) @ e2])
        A = np.column_stack([2 * uv, np.ones(len(uv))])
        sol = np.linalg.lstsq(A, (uv ** 2).sum(1), rcond=None)[0]
        centre = P.mean(0) + sol[0] * e1 + sol[1] * e2
        radius = np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2)
        resid = np.abs(np.linalg.norm(uv - sol[:2], axis=1) - radius)
        return centre, radius, float(resid.max() / radius)
    circles = {r: ring_circle(C[rings == r]) for r in rings_order if np.sum(rings == r) >= 5}
    centre, radius_mid, _ = circles[a.scale_ring]
    scale = a.ring_radius / radius_mid
    # similarity: x' = scale * (x - centre)   (rotation kept; axis stored in report)
    T = lambda X: scale * (np.asarray(X) - centre)

    # dense cloud
    v = read_ply(a.fused)
    xyz = T(np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64))
    h = xyz @ n
    rad = np.linalg.norm(xyz - np.outer(h, n), axis=1)
    # turntable-top plane
    inside = rad < a.crop_radius
    table_info = None
    if a.table_height is not None:   # measured on another fusion of the same model (run_plant.sh: fused_raw)
        table_h = a.table_height
    elif a.table == "slab":          # original rule: densest bin in the lower 40% of the cylinder heights
        hist, edges = np.histogram(h[inside], bins=400)
        lo_part = edges[:-1] < np.percentile(h[inside], 40)
        k = np.argmax(np.where(lo_part, hist, -1))
        table_h = 0.5 * (edges[k] + edges[k + 1])
    elif a.table == "lowest":
        table_h = float(np.percentile(h[rad < 0.2], 0.2)) - a.above
    else:
        table_h, table_info = lowest_strong_slab(h, rad, a.table_search_radius)
    keep = inside & (h > table_h + a.above)
    # isolated-point removal (fusion noise halo); set-1 Metashape clouds have none
    from scipy.spatial import cKDTree
    idx = np.flatnonzero(keep)
    cnt = cKDTree(xyz[idx]).query_ball_point(xyz[idx], a.nn_radius, return_length=True, workers=8)
    keep[idx[cnt < a.nn_min]] = False
    out_root = Path(a.out_root)
    (out_root / "point_clouds" / a.sample_id).mkdir(parents=True, exist_ok=True)
    (out_root / "poses" / a.sample_id).mkdir(parents=True, exist_ok=True)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("class", "u1")])
    o = np.zeros(int(keep.sum()), dtype=dt)
    o["x"], o["y"], o["z"] = xyz[keep].T
    for c in ("nx", "ny", "nz", "red", "green", "blue"):
        o[c] = v[c][keep] if c in v.dtype.names else 0
    ply = out_root / "point_clouds" / a.sample_id / "dense_point_cloud.ply"
    with open(ply, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(o)).encode())
        for name, t in (("x", "float"), ("y", "float"), ("z", "float"), ("nx", "float"), ("ny", "float"),
                        ("nz", "float"), ("red", "uchar"), ("green", "uchar"), ("blue", "uchar"), ("class", "uchar")):
            f.write(f"property {t} {name}\n".encode())
        f.write(b"end_header\n")
        o.tofile(f)

    # camera.xml (Metashape subset read by src/backproject_masks.parse_camera_xml)
    sensor_of = {}
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<document version="1.5.0">', '  <chunk label="COLMAP" enabled="true">']
    lines.append(f'    <sensors next_id="{len(cams)}">')
    for sid, (cid, cam) in enumerate(sorted(cams.items())):
        sensor_of[cid] = sid
        if cam["model"] != 3:  # RADIAL
            sys.exit("expected RADIAL camera model")
        f_, cx, cy, k1, k2 = cam["params"]
        W, H = cam["width"], cam["height"]
        lines += [f'      <sensor id="{sid}" label="colmap_camera_{cid}" type="frame">',
                  f'        <resolution width="{W}" height="{H}"/>',
                  '        <calibration type="frame" class="adjusted">',
                  f'          <resolution width="{W}" height="{H}"/>',
                  f'          <f>{f_!r}</f>', f'          <cx>{cx - W / 2.0!r}</cx>', f'          <cy>{cy - H / 2.0!r}</cy>',
                  f'          <k1>{k1!r}</k1>', f'          <k2>{k2!r}</k2>', '          <k3>0</k3>', '          <p1>0</p1>', '          <p2>0</p2>',
                  '        </calibration>', '      </sensor>']
    lines.append('    </sensors>')
    lines.append('    <cameras>')
    for ring in rings_order:
        lines.append(f'      <group label="{ring}" type="folder">')
        for r in sorted([r for r in recs if r["ring"] == ring], key=lambda r: r["index"]):
            M = np.eye(4)
            M[:3, :3] = r["R"]
            M[:3, 3] = T(r["C"])
            lines.append(f'        <camera id="{r["index"]}" sensor_id="{sensor_of[r["camera_id"]]}" label="{r["label"]}">')
            lines.append('          <transform>' + " ".join(repr(float(x)) for x in M.ravel()) + '</transform>')
            lines.append('        </camera>')
        lines.append('      </group>')
    lines += ['    </cameras>', '  </chunk>', '</document>']
    (out_root / "poses" / a.sample_id / "camera.xml").write_text("\n".join(lines) + "\n")

    report = {
        "sample_id": a.sample_id, "registered_images": len(recs), "scale": scale,
        "ring_radius_colmap_units": {r: float(c[1]) for r, c in circles.items()},
        "ring_radius_scaled": {r: float(c[1] * scale) for r, c in circles.items()},
        "ring_circle_max_rel_residual": {r: c[2] for r, c in circles.items()},
        "ring_gap_last_minus_first": float(((circles[rings_order[-1]][0] - circles[rings_order[0]][0]) @ n) * scale),
        "focal_px": {f"camera_{cid}": cam["params"][0] for cid, cam in cams.items()},
        "target_ring_radius": a.ring_radius, "up_axis": n.tolist(),
        "frame_note": f"output xyz = scale * (colmap_xyz - {a.scale_ring}_ring_centre); axis = up_axis through origin", "turntable_top_height": float(table_h),
        "table_detection": table_info if a.table_height is None else "given (--table-height)",
        "dense_points_total": int(len(v)), "dense_points_kept": int(keep.sum()),
        "plant_height_above_table_p99": float(np.percentile(h[keep] - table_h, 99)) if keep.any() else None,
    }
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
