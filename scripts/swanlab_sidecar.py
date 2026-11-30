"""Sidecar: stream training metrics.jsonl into SwanLab.

Backfills existing points once, then tails the file. Exits and finishes the
SwanLab run when the training process is gone and no new metrics arrive.

  SWANLAB_API_KEY=... python scripts/swanlab_sidecar.py --metrics ... --run v3-236m
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import swanlab

TRAIN_PATTERNS = ("train/train.py", "train/train_weighted.py", "sft/train_sft.py")


def training_alive() -> bool:
    try:
        out = subprocess.run(["pgrep", "-af", "python"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return True
    return any(p in out for p in TRAIN_PATTERNS)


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
                 config={"model": "236M", "data": "unique v3"})

    pos = 0
    idle = 0
    while True:
        changed = False
        if os.path.exists(args.metrics):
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
                    changed = True
                    step = r.get("step", 0)
                    if r.get("eval"):
                        swanlab.log({"val/loss": r["val_loss"], "val/ppl": r["val_ppl"]}, step=step)
                    else:
                        swanlab.log({"train/loss": r.get("loss"), "train/lr": r.get("lr"),
                                     "train/tok_per_s": r.get("tok_per_s")}, step=step)
                pos = f.tell()
        idle = 0 if changed else idle + 1
        alive = training_alive()
        if not alive and idle >= 10:  # ~5 minutes without new points
            print("training finished, closing swanlab run", flush=True)
            swanlab.finish()
            return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
