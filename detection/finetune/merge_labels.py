#!/usr/bin/env python3
"""review/labels_*.csv (id,label; from people or label_with_api.py) + candidates.csv -> labels_merged.csv.

  python merge_labels.py [review/labels_api.csv review/labels_alice.csv ...]
Files are applied in the given order (default: every review/labels_*.csv, alphabetically); a later file overrides
an earlier one, so list the most trusted labels last. Prints ids that are still unlabelled and, if several files
are given, the ids where they disagree (worth a second look with zoom.py). Works in FT_ROOT (see ftcommon.py).
"""
import csv, sys
from pathlib import Path
from ftcommon import ROOT, letters

ok = set(letters())
cand = list(csv.DictReader(open(ROOT / "candidates.csv")))
files = [Path(f) for f in sys.argv[1:]] or sorted((ROOT / "review").glob("labels_*.csv"))
lab, seen = {}, {}
for f in files:
    for r in csv.DictReader(open(f)):
        L = (r.get("label") or "").strip().upper()
        if not L:
            continue
        if L not in ok:
            raise SystemExit(f"{f}: unknown label {L!r} for {r['id']} (allowed: {' '.join(sorted(ok))})")
        seen.setdefault(r["id"], set()).add(L); lab[r["id"]] = L
rows = [dict(c, label=lab.get(c["id"], ""), user_label="") for c in cand]
with open(ROOT / "labels_merged.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
missing = [r["id"] for r in rows if not r["label"]]
print(f"{len(rows)} candidates, {len(rows) - len(missing)} labelled from {len(files)} file(s) -> labels_merged.csv")
print("  counts:", {k: sum(r["label"] == k for r in rows) for k in ok})
if missing:
    print("  UNLABELLED:", " ".join(missing[:50]), "..." if len(missing) > 50 else "")
dis = sorted(i for i, s in seen.items() if len(s) > 1)
if dis:
    print(f"  {len(dis)} ids with disagreeing labels:", " ".join(dis[:50]))
