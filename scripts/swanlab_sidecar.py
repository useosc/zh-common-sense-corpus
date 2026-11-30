"""Sidecar: stream training metrics.jsonl into SwanLab.

Runs next to an already-running training job. Backfills existing points once,
then tails the file.

  SWANLAB_API_KEY=... python scripts/swanlab_sidecar.py --metrics checkpoints/model_v3/metrics.jsonl --project zh-common-sense --run v3-236m
"""
from __future__ import annotations

import argparse
import json
import os
import time

import swanlab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="checkpoints/model_v3/metrics.jsonl")
    ap.add_argument("--project", default="zh-common-sense")
    ap.add_argument("--run", default="v3-236m")
    ap.add_argument("--poll", type=int, default=30)
    args = ap.parse_args()

    key = os.environ.get("SWANLAB_API_KEY", "")
    if key:
        swanlab.login(api_key=key)
    swanlab.init(project=args.project, experiment_name=args.run,
                 config={"model": "236M", "data": "unique v3 5B tokens"})

    pos = 0
    while True:
        if not os.path.exists(args.metrics):
            time.sleep(args.poll)
            continue
        with open(args.metrics, encoding="utf-8") as f:
            f.seek(pos)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                step = r.get("step", 0)
                if r.get("eval"):
                    swanlab.log({"val/loss": r["val_loss"], "val/ppl": r["val_ppl"]}, step=step)
                else:
                    swanlab.log({"train/loss": r.get("loss"), "train/lr": r.get("lr"),
                                 "train/tok_per_s": r.get("tok_per_s")}, step=step)
            pos = f.tell()
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
