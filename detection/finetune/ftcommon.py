"""Shared settings of the fine-tuning tools.

Every tool works on one labelling-round folder, given by FT_ROOT (default: current directory):
  FT_ROOT/classes.json            label letters -> classes (copy templates/classes_chickpea.json and edit)
  FT_ROOT/select.tsv              images to label (set, file)            - select_images.py
  FT_ROOT/images/<set>/<file>     links to those images                  - select_images.py
  FT_ROOT/candidates/records/...  low-confidence YOLO detections         - ../predict_yolo.py --confidence 0.1
  FT_ROOT/candidates.csv, review/ crop ids and review sheets             - make_sheets.py review
  FT_ROOT/review/labels_*.csv     labels (id,label) by people or label_with_api.py
  FT_ROOT/labels_merged.csv       merge_labels.py;  labels_final.csv: apply_corrections.py
Reserved label letters: N = neither class (hard negative), ? = cannot tell (ignored when training).
FT_IDX0 = first image index of this round (ids are <image index>-<detection>, e.g. 07-023); give later rounds a
different FT_IDX0 (e.g. 20) so that ids and tile names stay unique.
"""
import json
import os
from pathlib import Path

from PIL import ImageFont

ROOT = Path(os.environ.get("FT_ROOT") or os.getcwd()).resolve()
IDX0 = int(os.environ.get("FT_IDX0", 0))


def classes():
    """[{letter, name, color}, ...] in YOLO class order"""
    f = ROOT / "classes.json"
    if not f.exists():
        raise SystemExit(f"{f} missing - copy detection/finetune/templates/classes_chickpea.json and edit it")
    return json.loads(f.read_text())["classes"]


def letters():
    """label letter -> (colour, name) for sheets, including N and ?"""
    out = {c["letter"]: (tuple(c.get("color", (0, 200, 0))), c["name"].lower()) for c in classes()}
    out.update({"N": ((255, 40, 40), "negative"), "?": ((255, 200, 0), "uncertain")})
    return out


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
              "C:/Windows/Fonts/arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()
