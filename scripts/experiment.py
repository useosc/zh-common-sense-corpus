"""Append a training run's experiment record to experiments/registry.jsonl.

  python scripts/experiment.py add checkpoints/model_v3/experiment.json
"""
from __future__ import annotations

import json
import os
import sys

REG = "experiments/registry.jsonl"


def next_id() -> str:
    if not os.path.exists(REG):
        return "001"
    ids = []
    for line in open(REG, encoding="utf-8"):
        try:
            ids.append(int(json.loads(line)["id"]))
        except Exception:
            continue
    return f"{max(ids, default=0) + 1:03d}"


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] != "add":
        print(__doc__)
        raise SystemExit(1)
    rec = json.load(open(sys.argv[2], encoding="utf-8"))
    rec.setdefault("id", next_id())
    os.makedirs("experiments", exist_ok=True)
    with open(REG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("added experiment", rec["id"], rec.get("name"))


if __name__ == "__main__":
    main()
