#!/usr/bin/env python3
"""Larger close-up of candidate ids for a second look:  python zoom.py 07-023 07-024 ...  -> review/zoom/<id>.jpg
(one image per id, 640 px, wider context, red box = the detection). Works in FT_ROOT (see ftcommon.py)."""
import csv, sys
from PIL import Image, ImageDraw
from ftcommon import ROOT as HERE
cand = {r["id"]: r for r in csv.DictReader(open(HERE / "candidates.csv"))}
out = HERE / "review" / "zoom"; out.mkdir(parents=True, exist_ok=True)
for i in sys.argv[1:]:
    c = cand[i]; x, y, w, h = (float(c[k]) for k in "xywh")
    img = Image.open(HERE / "images" / c["set"] / c["file"]).convert("RGB")
    r = max(w, h) * 2.5 + 120; cx, cy = x + w / 2, y + h / 2
    box = (int(cx - r), int(cy - r), int(cx + r), int(cy + r))
    t = img.crop(box); d = ImageDraw.Draw(t)
    d.rectangle([x - box[0] - 4, y - box[1] - 4, x + w - box[0] + 4, y + h - box[1] + 4], outline=(255, 0, 0), width=3)
    p = out / f"{i}.jpg"; t.resize((640, 640)).save(p, quality=92); print(p)
