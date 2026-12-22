#!/usr/bin/env python3
"""Optional: pre-label the review sheets with the Claude API (Message Batches, 50 % price). The labels are a first
pass only - check them on the check sheets (make_sheets.py check) before training.

  pip install anthropic
  export ANTHROPIC_API_KEY=...                 # your own key; images of your plants are sent to the API
  python label_with_api.py submit [--all]      # one request per sheet that still has unlabelled ids
                                               # (--all: every sheet, e.g. for a second opinion)
  python label_with_api.py collect             # wait for the batch, write review/labels_api.csv

Each request = review/LABELING_GUIDE.md (write it for your crop, see templates/) + review/reference_*.jpg
(optional example sheets of manual labels; cached prefix) + one sheet + its ids in grid order. Ids already in other
review/labels_*.csv files are skipped unless --all. Output: review/labels_api.csv (id,label).
Model: CLAUDE_MODEL (default claude-opus-5-5). Works in FT_ROOT (see ftcommon.py).
"""
import os, base64, csv, glob, json, sys, time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from ftcommon import ROOT as HERE, letters

REV = HERE / "review"
MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
STATE = REV / "api_batch.json"
SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "label": {"type": "string", "enum": sorted(letters())}},
        "required": ["id", "label"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False,
}


def img(path):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(Path(path).read_bytes()).decode()}}


def done_ids():
    ids = set()
    for f in glob.glob(str(REV / "labels_*.csv")):
        if f.endswith("labels_api.csv"):
            continue
        ids |= {r["id"] for r in csv.DictReader(open(f)) if r.get("label")}
    return ids


def submit(all_sheets):
    guide = (REV / "LABELING_GUIDE.md").read_text()
    refs = sorted(REV.glob("reference_*.jpg"))
    prefix = [{"type": "text", "text": guide + (("\n\nThe next images are reference sheets of manual labels: "
                                                + ", ".join(r.name for r in refs) + ".") if refs else "")}]
    prefix += [img(r) for r in refs]
    prefix[-1] = dict(prefix[-1], cache_control={"type": "ephemeral"})
    have = set() if all_sheets else done_ids()
    reqs = []
    for txt in sorted(REV.glob("sheet_*.txt")):
        ids = txt.read_text().split()
        if all(i in have for i in ids):
            continue
        q = (f"Label every crop of this sheet ({txt.stem}.jpg, {len(ids)} crops, 8 per row, read row by row). "
             f"Ids in grid order: {' '.join(ids)}. Return one entry per id, in this order.")
        reqs.append(Request(custom_id=txt.stem, params=MessageCreateParamsNonStreaming(
            model=MODEL, max_tokens=16000, output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": prefix + [img(txt.with_suffix(".jpg")), {"type": "text", "text": q}]}])))
    if not reqs:
        print("nothing to label"); return
    b = anthropic.Anthropic().messages.batches.create(requests=reqs)
    STATE.write_text(json.dumps({"batch_id": b.id, "sheets": [r["custom_id"] for r in reqs]}, indent=1))
    print(f"batch {b.id}: {len(reqs)} sheets submitted ({b.processing_status}); run: python label_with_api.py collect")


def collect():
    st = json.loads(STATE.read_text())
    client = anthropic.Anthropic()
    while True:
        b = client.messages.batches.retrieve(st["batch_id"])
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print(f"{time.strftime('%H:%M:%S')} {b.processing_status}: processing {c.processing}, done {c.succeeded}", flush=True)
        time.sleep(60)
    rows, bad, usage = [], [], {"in": 0, "out": 0, "cache_read": 0}
    for r in client.messages.batches.results(st["batch_id"]):
        sheet = r.custom_id
        if r.result.type != "succeeded":
            bad.append(f"{sheet}: {r.result.type}"); continue
        m = r.result.message
        usage["in"] += m.usage.input_tokens; usage["out"] += m.usage.output_tokens
        usage["cache_read"] += m.usage.cache_read_input_tokens or 0
        if m.stop_reason != "end_turn":
            bad.append(f"{sheet}: stop_reason {m.stop_reason}"); continue
        ids = (REV / f"{sheet}.txt").read_text().split()
        got = {x["id"]: x["label"] for x in json.loads(next(b.text for b in m.content if b.type == "text"))["labels"]}
        missing = [i for i in ids if i not in got]
        if missing:
            bad.append(f"{sheet}: {len(missing)} ids missing")
        rows += [{"id": i, "label": got[i]} for i in ids if i in got]
    out = REV / "labels_api.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "label"]); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} labels -> {out}")
    print(f"tokens: input {usage['in']}, cache read {usage['cache_read']}, output {usage['out']} (batch = 50 % price)")
    for x in bad:
        print("PROBLEM", x)


if __name__ == "__main__":
    {"submit": lambda: submit("--all" in sys.argv), "collect": collect}[sys.argv[1]]()
