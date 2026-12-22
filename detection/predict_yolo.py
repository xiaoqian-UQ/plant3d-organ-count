#!/usr/bin/env python3
"""Run tiled YOLO instance-segmentation inference over every image under --image-root.

The model is trained on 1024 px overlapping tiles, so this script preserves the training-time geometry
(tiles of --tile-size with --stride, black padding right/bottom), maps detections back to source coordinates,
performs class-aware mask de-duplication, and writes one atomic JSON record per source image
(<output>/records/<relative image path>.json). The per-image records make a long multi-GPU run resumable:
start one process per GPU with --num-shards N --shard-index i, then run once with --aggregate-only.

Class names come from the checkpoint (model.names); category_id in the records = YOLO class index + 1.

  python predict_yolo.py --image-root IMAGES --output YOLO_OUT --checkpoint ../weights/chickpea_ft1.pt --device 0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_utils
from ultralytics import YOLO


CLASS_NAMES: dict[int, str] = {}      # category_id -> name, filled from the checkpoint in main()
PALETTE = [(42, 210, 88), (245, 68, 190), (66, 135, 245), (245, 166, 35), (150, 90, 255), (0, 200, 200)]


def class_color(category_id: int) -> tuple:
    return PALETTE[(category_id - 1) % len(PALETTE)]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def image_files(image_root: Path) -> list[Path]:
    return sorted(
        path
        for path in image_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and not path.name.startswith("._")
    )


def record_path(output_root: Path, relative_path: Path) -> Path:
    return output_root / "records" / relative_path.parent / f"{relative_path.name}.json"


def preview_path(output_root: Path, relative_path: Path) -> Path:
    return output_root / "visualizations" / relative_path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tile_metadata(width: int, height: int, tile_size: int, stride: int) -> list[dict]:
    return [
        {
            "x": x,
            "y": y,
            "valid_width": min(tile_size, width - x),
            "valid_height": min(tile_size, height - y),
        }
        for y in range(0, height, stride)
        for x in range(0, width, stride)
    ]


def tile_to_bgr(source: Image.Image, tile: dict, tile_size: int) -> np.ndarray:
    x, y = tile["x"], tile["y"]
    valid_width, valid_height = tile["valid_width"], tile["valid_height"]
    crop = np.asarray(source.crop((x, y, x + valid_width, y + valid_height)).convert("RGB"))
    padded_rgb = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
    padded_rgb[:valid_height, :valid_width] = crop
    # Ultralytics treats NumPy sources as OpenCV BGR and converts them to RGB.
    return np.ascontiguousarray(padded_rgb[..., ::-1])


def mask_iou(left: dict, right: dict) -> float:
    lx, ly = left["origin"]
    rx, ry = right["origin"]
    lh, lw = left["mask"].shape
    rh, rw = right["mask"].shape
    x1, y1 = max(lx, rx), max(ly, ry)
    x2, y2 = min(lx + lw, rx + rw), min(ly + lh, ry + rh)
    intersection = 0
    if x2 > x1 and y2 > y1:
        left_crop = left["mask"][y1 - ly : y2 - ly, x1 - lx : x2 - lx]
        right_crop = right["mask"][y1 - ry : y2 - ry, x1 - rx : x2 - rx]
        intersection = int(np.logical_and(left_crop, right_crop).sum())
    union = left["area"] + right["area"] - intersection
    return intersection / union if union else 0.0


def class_aware_mask_nms(detections: list[dict], threshold: float) -> list[dict]:
    cell_size = 64.0
    kept: list[dict] = []
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)

    def cells(box: list[float]) -> list[tuple[int, int]]:
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            return []
        gx1, gy1 = math.floor(x1 / cell_size), math.floor(y1 / cell_size)
        gx2, gy2 = math.ceil(x2 / cell_size) - 1, math.ceil(y2 / cell_size) - 1
        return [(gx, gy) for gx in range(gx1, gx2 + 1) for gy in range(gy1, gy2 + 1)]

    for detection in sorted(detections, key=lambda item: item["score"], reverse=True):
        category_id = int(detection["category_id"])
        occupied = cells(detection["box_xyxy"])
        candidates = sorted(
            {
                index
                for gx, gy in occupied
                for index in buckets.get((category_id, gx, gy), ())
            }
        )
        duplicate = False
        for index in candidates:
            previous = kept[index]
            ax1, ay1, ax2, ay2 = detection["box_xyxy"]
            bx1, by1, bx2, by2 = previous["box_xyxy"]
            if ax1 >= bx2 or bx1 >= ax2 or ay1 >= by2 or by1 >= ay2:
                continue
            if mask_iou(detection, previous) > threshold:
                duplicate = True
                break
        if not duplicate:
            index = len(kept)
            kept.append(detection)
            for gx, gy in occupied:
                buckets[(category_id, gx, gy)].append(index)
    return kept


def infer_image(
    model: YOLO,
    source: Image.Image,
    device,
    tile_size: int,
    stride: int,
    batch_size: int,
    confidence: float,
    max_det: int,
    dedup_iou: float,
) -> tuple[list[dict], int, int]:
    width, height = source.size
    tiles = tile_metadata(width, height, tile_size, stride)
    detections: list[dict] = []

    for offset in range(0, len(tiles), batch_size):
        batch_meta = tiles[offset : offset + batch_size]
        batch = [tile_to_bgr(source, tile, tile_size) for tile in batch_meta]
        results = model.predict(
            batch,
            imgsz=tile_size,
            device=device,
            verbose=False,
            save=False,
            retina_masks=True,
            conf=confidence,
            max_det=max_det,
            end2end=True,
        )
        for tile, result in zip(batch_meta, results):
            if result.masks is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            masks = result.masks.data.cpu().numpy()
            valid_width, valid_height = tile["valid_width"], tile["valid_height"]
            origin_x, origin_y = tile["x"], tile["y"]
            for box, class_index, score, mask in zip(boxes, classes, scores, masks):
                local_mask = mask[:valid_height, :valid_width] >= 0.5
                area = int(local_mask.sum())
                if area == 0:
                    continue
                x1, y1, x2, y2 = (float(value) for value in box)
                x1 = min(max(x1, 0.0), float(valid_width)) + origin_x
                y1 = min(max(y1, 0.0), float(valid_height)) + origin_y
                x2 = min(max(x2, 0.0), float(valid_width)) + origin_x
                y2 = min(max(y2, 0.0), float(valid_height)) + origin_y
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append(
                    {
                        "category_id": int(class_index) + 1,
                        "score": float(score),
                        "box_xyxy": [x1, y1, x2, y2],
                        "mask": local_mask,
                        "origin": (origin_x, origin_y),
                        "area": area,
                    }
                )
        del batch, results
    before_dedup = len(detections)
    detections = class_aware_mask_nms(detections, dedup_iou)
    return detections, before_dedup, len(tiles)


def serialize_detection(detection: dict) -> dict:
    encoded = mask_utils.encode(np.asfortranarray(detection["mask"].astype(np.uint8)))
    encoded["counts"] = encoded["counts"].decode("ascii")
    x1, y1, x2, y2 = detection["box_xyxy"]
    return {
        "category_id": int(detection["category_id"]),
        "class_name": CLASS_NAMES[int(detection["category_id"])],
        "score": float(detection["score"]),
        "bbox_xywh": [x1, y1, x2 - x1, y2 - y1],
        "mask": {
            "format": "local_coco_rle",
            "origin_xy": list(detection["origin"]),
            "size": encoded["size"],
            "counts": encoded["counts"],
        },
    }


def render_preview(
    source: Image.Image,
    output_path: Path,
    detections: list[dict],
    confidence: float,
    max_side: int,
) -> None:
    original_width, original_height = source.size
    scale = min(1.0, max_side / max(original_width, original_height))
    output_size = (
        max(1, round(original_width * scale)),
        max(1, round(original_height * scale)),
    )
    canvas = source.resize(output_size, Image.Resampling.LANCZOS).convert("RGBA")
    for detection in sorted(detections, key=lambda item: item["score"]):
        color = class_color(int(detection["category_id"]))
        mask = Image.fromarray(detection["mask"].astype(np.uint8) * 255, mode="L")
        resized_size = (
            max(1, round(mask.width * scale)),
            max(1, round(mask.height * scale)),
        )
        mask = mask.resize(resized_size, Image.Resampling.NEAREST)
        alpha = mask.point(lambda value: 92 if value else 0)
        overlay = Image.new("RGBA", resized_size, color + (0,))
        overlay.putalpha(alpha)
        x, y = detection["origin"]
        canvas.alpha_composite(overlay, (round(x * scale), round(y * scale)))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for detection in sorted(detections, key=lambda item: item["score"], reverse=True):
        category_id = int(detection["category_id"])
        color = class_color(category_id)
        x1, y1, x2, y2 = (value * scale for value in detection["box_xyxy"])
        draw.rectangle((x1, y1, x2, y2), outline=color + (255,), width=2)
        label = f"{CLASS_NAMES[category_id]} {detection['score']:.2f}"
        text_box = draw.textbbox((x1, y1), label, font=font, stroke_width=1)
        text_width, text_height = text_box[2] - text_box[0], text_box[3] - text_box[1]
        label_y = max(0, y1 - text_height - 5)
        draw.rectangle(
            (x1, label_y, x1 + text_width + 6, label_y + text_height + 5),
            fill=color + (230,),
        )
        draw.text(
            (x1 + 3, label_y + 2),
            label,
            fill=(255, 255, 255, 255),
            font=font,
            stroke_width=1,
        )
    counts = Counter(int(item["category_id"]) for item in detections)
    draw.rectangle((0, 0, output_size[0], 28), fill=(0, 0, 0, 185))
    draw.text(
        (8, 8),
        " | ".join([f"{n}: {counts[c]}" for c, n in CLASS_NAMES.items()] + [f"confidence >= {confidence:g}"]),
        fill=(255, 255, 255, 255),
        font=font,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, quality=88, optimize=True)


def atomic_json(record: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def aggregate(image_root: Path, output_root: Path, checkpoint: Path, confidence: float) -> dict:
    files = image_files(image_root)
    rows: list[dict] = []
    total = Counter()
    predictions = 0
    jsonl_path = output_root / "predictions_per_image.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        for path in files:
            relative = path.relative_to(image_root)
            record_file = record_path(output_root, relative)
            if not record_file.is_file():
                raise RuntimeError(f"Missing prediction record: {record_file}")
            record = json.loads(record_file.read_text(encoding="utf-8"))
            jsonl.write(json.dumps(record, separators=(",", ":")) + "\n")
            count = record["counts"]
            for name, value in count.items():
                total[name] += int(value)
            predictions += len(record["predictions"])
            rows.append(
                {
                    "file_name": record["file_name"],
                    **{f"{name.lower()}_count": value for name, value in count.items()},
                    "total_count": sum(count.values()),
                    "tiles": record["tiles"],
                    "seconds": record["seconds"],
                }
            )
    with (output_root / "counts_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "status": "complete",
        "model": "YOLO instance segmentation",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "image_root": str(image_root.resolve()),
        "images": len(files),
        "confidence_threshold": confidence,
        "predictions": predictions,
        "counts": dict(total),
        "tile_size": record.get("tile_size"),
        "stride": record.get("stride"),
        "mask_format": "local COCO RLE with source-coordinate origin_xy",
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
        help="folder laid out as <accession>/<plant>/<ring>/<label>.jpg (see make_image_links.py)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "weights" / "chickpea_ft1.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0", help="GPU index, or 'cpu'")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=768)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--dedup-iou", type=float, default=0.5)
    parser.add_argument("--preview-max-side", type=int, default=1600)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--skip-visualizations", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    args.device = "cpu" if str(args.device).lower() == "cpu" else int(args.device)

    if args.aggregate_only:
        aggregate(args.image_root, args.output, args.checkpoint, args.confidence)
        return 0
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")
    if not 0 <= args.confidence <= 1:
        raise ValueError("--confidence must be between 0 and 1")
    args.output.mkdir(parents=True, exist_ok=True)
    all_files = image_files(args.image_root)
    files = all_files[args.shard_index :: args.num_shards]
    if args.max_images is not None:
        files = files[: args.max_images]

    model = YOLO(str(args.checkpoint), task="segment")
    CLASS_NAMES.update({int(k) + 1: str(v) for k, v in model.names.items()})
    print("classes (category_id: name):", CLASS_NAMES, flush=True)
    if args.device != "cpu":
        torch.cuda.set_device(args.device)
    processed = skipped = failed = 0
    for position, path in enumerate(files, start=1):
        relative = path.relative_to(args.image_root)
        output_record = record_path(args.output, relative)
        output_preview = preview_path(args.output, relative)
        complete = output_record.is_file() and (
            args.skip_visualizations or output_preview.is_file()
        )
        if complete:
            skipped += 1
            print(
                f"shard={args.shard_index} skipped={position}/{len(files)} file={relative}",
                flush=True,
            )
            continue
        started = time.perf_counter()
        try:
            with Image.open(path) as handle:
                source = handle.convert("RGB")
            detections, before_dedup, tiles = infer_image(
                model=model,
                source=source,
                device=args.device,
                tile_size=args.tile_size,
                stride=args.stride,
                batch_size=args.batch_size,
                confidence=args.confidence,
                max_det=args.max_det,
                dedup_iou=args.dedup_iou,
            )
            if not args.skip_visualizations:
                render_preview(
                    source,
                    output_preview,
                    detections,
                    args.confidence,
                    args.preview_max_side,
                )
            counts = Counter(int(item["category_id"]) for item in detections)
            elapsed = time.perf_counter() - started
            record = {
                "file_name": relative.as_posix(),
                "width": source.width,
                "height": source.height,
                "model": "YOLO instance segmentation",
                "checkpoint": str(args.checkpoint.resolve()),
                "confidence_threshold": args.confidence,
                "tile_size": args.tile_size,
                "stride": args.stride,
                "tiles": tiles,
                "detections_before_dedup": before_dedup,
                "detections_after_dedup": len(detections),
                "counts": {n: counts[c] for c, n in CLASS_NAMES.items()},
                "seconds": elapsed,
                "predictions": [serialize_detection(item) for item in detections],
            }
            atomic_json(record, output_record)
            processed += 1
            print(
                f"shard={args.shard_index} processed={position}/{len(files)} "
                f"file={relative} tiles={tiles} " + " ".join(f"{n}={counts[c]}" for c, n in CLASS_NAMES.items()) + " "
                f"seconds={elapsed:.2f}",
                flush=True,
            )
        except Exception as error:
            failed += 1
            print(
                f"shard={args.shard_index} FAILED file={relative} error={error!r}",
                flush=True,
            )
            raise
    print(
        json.dumps(
            {
                "shard": args.shard_index,
                "assigned": len(files),
                "processed": processed,
                "skipped": skipped,
                "failed": failed,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
