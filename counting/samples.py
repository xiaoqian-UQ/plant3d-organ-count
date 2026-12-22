"""Plant list helpers shared by the bundle scripts."""
from pathlib import Path

REQUIRED = ("poses/camera.xml", "point_cloud/dense_point_cloud.ply", "reports/report.json")


def find_samples(dataset: Path, set_name: str, samples_file: Path | None = None) -> list[str]:
    """<accession>/<plant> ids. From samples_file if given, else every plant folder under <dataset>/<set>
    that has images/ and the reconstruction files count3d.py needs."""
    root = dataset / set_name
    if samples_file is not None:
        ids = [l.strip() for l in samples_file.read_text().splitlines() if l.strip() and not l.startswith("#")]
    else:
        ids = sorted(f"{p.parent.name}/{p.name}" for p in root.glob("*/*") if (p / "images").is_dir())
    missing = [f"{s}: {r}" for s in ids for r in ("images",) + REQUIRED if not (root / s / r).exists()]
    if missing:
        raise SystemExit("missing inputs:\n  " + "\n  ".join(missing))
    if not ids:
        raise SystemExit(f"no plants found under {root}")
    return ids
