#!/usr/bin/env python3
"""corrections.txt -> labels_final.csv. One correction per line: `<id> <label>` (e.g. `17-107 N`), label = a class
letter of classes.json, N or ?. Blank lines and text after # are ignored. Objects still labelled '?' are painted
grey (ignored) by build_dataset.py. Works in FT_ROOT (see ftcommon.py)."""
import csv, re
from ftcommon import ROOT as HERE, letters
ok = set(letters())
rows = list(csv.DictReader(open(HERE / "labels_merged.csv")))
by = {r["id"]: r for r in rows}
fix, bad = {}, []
f = HERE / "corrections.txt"
for n, line in enumerate(f.read_text().splitlines() if f.exists() else [], 1):
    line = line.split("#")[0].strip()
    if not line:
        continue
    m = re.fullmatch(r"(\d+-\d+)[\s,:]+(\S)", line)
    if not m or m[1] not in by or m[2].upper() not in ok:
        bad.append(f"line {n}: {line}"); continue
    fix[m[1]] = m[2].upper()
for i, L in fix.items():
    by[i]["user_label"] = L
with open(HERE / "labels_final.csv", "w", newline="") as o:
    w = csv.DictWriter(o, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
final = [r["user_label"] or r["label"] for r in rows]
print(f"{len(fix)} corrections applied -> labels_final.csv;", {k: final.count(k) for k in sorted(ok)})
for b in bad:
    print("NOT UNDERSTOOD", b)
