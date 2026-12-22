#!/usr/bin/env python3
"""Candidate detections -> candidates.csv (one id per detection) + contact sheets of crops.

  python make_sheets.py review                 sheets for the first labelling pass  -> review/sheet_XXX.jpg
  python make_sheets.py check  labels.csv      sheets grouped by label for checking -> check/<label>_XXX.jpg
                                               + check/overview_<image>.jpg (whole plant, coloured boxes + ids)

Ids look like 07-023 = image 07 in select.tsv order (+ FT_IDX0), detection 23 of that image (records order).
Works in FT_ROOT (see ftcommon.py).
"""
import csv, json, sys
from PIL import Image, ImageDraw

from ftcommon import IDX0, ROOT as HERE, font, letters

FONT, FONT_BIG = font(15), font(34)
CELL, COLS, ROWS = 210, 8, 6
LABELS = letters()
LABEL_COLOR = {k: v[0] for k, v in LABELS.items()}
LABEL_NAME = {k: v[1] for k, v in LABELS.items()}


def images():
    rows = list(csv.DictReader(open(HERE / "select.tsv"), delimiter="\t"))
    for i, r in enumerate(rows):
        r["idx"] = f"{i + IDX0:02d}"
        r["path"] = HERE / "images" / r["set"] / r["file"]
        r["record"] = HERE / "candidates" / "records" / r["set"] / (r["file"] + ".json")
    return rows


def candidates():
    out = []
    for im in images():
        rec = json.load(open(im["record"]))
        for j, p in enumerate(rec["predictions"]):
            x, y, w, h = p["bbox_xywh"]
            out.append(dict(id=f"{im['idx']}-{j:03d}", set=im["set"], file=im["file"], det=j,
                            model_class=p["class_name"], score=round(p["score"], 3),
                            x=round(x, 1), y=round(y, 1), w=round(w, 1), h=round(h, 1)))
    return out


def crop(img, c, color, width=3):
    x, y, w, h = (float(c[k]) for k in "xywh")
    r = max(w, h) * 1.4 + 45
    cx, cy = x + w / 2, y + h / 2
    box = (int(cx - r), int(cy - r), int(cx + r), int(cy + r))
    t = img.crop(box)
    d = ImageDraw.Draw(t)
    d.rectangle([x - box[0] - 3, y - box[1] - 3, x + w - box[0] + 3, y + h - box[1] + 3], outline=color, width=width)
    return t.resize((CELL, CELL))


def sheets(items, prefix, outdir, caption):
    outdir.mkdir(parents=True, exist_ok=True)
    cache = {}
    per = COLS * ROWS
    paths = []
    for k in range(0, len(items), per):
        chunk = items[k:k + per]
        S = Image.new("RGB", (COLS * (CELL + 6), ROWS * (CELL + 24)), "white")
        d = ImageDraw.Draw(S)
        for n, c in enumerate(chunk):
            key = (c["set"], c["file"])
            if key not in cache:
                cache.clear()
                cache[key] = Image.open(HERE / "images" / c["set"] / c["file"]).convert("RGB")
            color, text = caption(c)
            X, Y = (n % COLS) * (CELL + 6), (n // COLS) * (CELL + 24)
            S.paste(crop(cache[key], c, color), (X, Y))
            d.text((X + 2, Y + CELL + 2), text, fill=(0, 0, 0), font=FONT)
        p = outdir / f"{prefix}_{k // per + 1:03d}.jpg"
        S.save(p, quality=90)
        p.with_suffix(".txt").write_text("\n".join(c["id"] for c in chunk) + "\n")   # ids in grid order
        paths.append(p)
    return paths


def overview(im, labs, outdir):
    img = Image.open(im["path"]).convert("RGB")
    d = ImageDraw.Draw(img)
    xs, ys = [], []
    for c in labs:
        x, y, w, h = (float(c[k]) for k in "xywh")
        xs += [x, x + w]; ys += [y, y + h]
        col = LABEL_COLOR.get(c["final"], (0, 0, 0))
        d.rectangle([x - 4, y - 4, x + w + 4, y + h + 4], outline=col, width=5)
        d.text((x + w + 6, y - 6), c["id"][3:], fill=col, font=FONT_BIG, stroke_width=2, stroke_fill=(255, 255, 255))
    if xs:
        pad = 120
        img = img.crop((max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad),
                        min(img.width, int(max(xs)) + pad), min(img.height, int(max(ys)) + pad)))
    p = outdir / f"overview_{im['idx']}_{im['file'].replace('/', '_').replace(':', '')}"
    img.save(p, quality=90)
    return p


def main():
    mode = sys.argv[1]
    if mode == "review":
        cand = candidates()
        with open(HERE / "candidates.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cand[0])); w.writeheader(); w.writerows(cand)
        cand.sort(key=lambda c: (c["id"][:2], c["model_class"], -c["score"]))
        ps = sheets(cand, "sheet", HERE / "review",
                    lambda c: ((255, 0, 0), f"{c['id']} {c['model_class'][0]} {c['score']:.2f}"))
        print(len(cand), "candidates,", len(ps), "sheets in review/")
    elif mode == "check":
        labs = list(csv.DictReader(open(sys.argv[2])))
        for c in labs:
            c["final"] = (c.get("user_label") or c["label"]).strip()
        out = HERE / "check"
        for L in list(LABELS):
            items = [c for c in labs if c["final"] == L]
            # negatives: most suspicious (highest model score) first; others by image
            items.sort(key=(lambda c: -float(c["score"])) if L == "N" else (lambda c: c["id"]))
            if items:
                ps = sheets(items, LABEL_NAME[L], out,
                            lambda c: (LABEL_COLOR[c["final"]], f"{c['id']} ({c['model_class'][0]} {float(c['score']):.2f})"))
                print(f"{LABEL_NAME[L]:9s} {len(items):5d} crops, {len(ps)} sheets")
        by = {}
        for c in labs:
            by.setdefault(c["id"][:2], []).append(c)
        for im in images():
            overview(im, by.get(im["idx"], []), out)
        print("overviews in check/")


if __name__ == "__main__":
    main()
