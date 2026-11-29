"""Plot training curves -> docs/assets/loss_curves.png."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = {
    "common_100m": ("checkpoints/common_100m/metrics.jsonl", "common-sense 100M"),
    "base_100m": ("checkpoints/base_100m/metrics.jsonl", "unfiltered web 100M"),
}


def load(path: str):
    train, val = [], []
    if not os.path.exists(path):
        return train, val
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("eval"):
            val.append((r["step"], r["val_loss"]))
        elif "loss" in r:
            train.append((r["step"], r["loss"]))
    return train, val


def main() -> None:
    os.makedirs("docs/assets", exist_ok=True)
    plt.figure(figsize=(7.5, 4.2), dpi=150)
    for name, (path, label) in RUNS.items():
        tr, va = load(path)
        if tr:
            xs, ys = zip(*tr)
            plt.plot(xs, ys, lw=1.0, alpha=0.5, label=f"{label} train")
        if va:
            xs, ys = zip(*va)
            plt.plot(xs, ys, "o-", ms=3, lw=1.6, label=f"{label} val")
    plt.xlabel("step")
    plt.ylabel("cross-entropy (nats)")
    plt.title("common-sense vs unfiltered web (100M)")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("docs/assets/loss_curves.png")
    print("saved docs/assets/loss_curves.png")


if __name__ == "__main__":
    main()
