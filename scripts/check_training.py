"""Health check for the local 1B pretraining run.

Prints a one-line JSON summary and exits non-zero when something looks wrong.
"""
from __future__ import annotations

import json
import os
import time

LOGS = ["logs/train_v4_1b.out", "logs/nightly.log"]
OUT = "checkpoints/v4_1b_local/metrics.jsonl"
LOG = max((p for p in LOGS if os.path.exists(p)), key=os.path.getmtime, default=LOGS[0])


def read_records(path, tail=2000):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()[-tail:]
    recs = []
    for ln in lines:
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                recs.append(json.loads(ln))
            except Exception:
                pass
    return recs


def main():
    recs = read_records(OUT) or read_records(LOG)
    if not recs:
        print(json.dumps({"ok": False, "error": "no metrics found"}))
        raise SystemExit(2)

    age = time.time() - os.path.getmtime(LOG if os.path.exists(LOG) else OUT)
    losses = [r["loss"] for r in recs if "loss" in r and not r.get("eval")]
    steps = [r["step"] for r in recs if "step" in r and not r.get("eval")]
    tok = [r["tok_per_s"] for r in recs if "tok_per_s" in r]
    gn = [r["grad_norm"] for r in recs if "grad_norm" in r]

    last = recs[-1]
    recent = losses[-8:]
    prev = losses[-16:-8]
    mean_recent = sum(recent) / len(recent) if recent else None
    mean_prev = sum(prev) / len(prev) if prev else None

    warnings = []
    if age > 900:
        warnings.append(f"no new log for {age/60:.1f} min")
    if any(x != x for x in losses[-5:]):
        warnings.append("NaN loss")
    if mean_prev and mean_recent and mean_recent > mean_prev * 1.3:
        warnings.append(f"loss rose {mean_prev:.3f} -> {mean_recent:.3f}")
    if gn and max(gn[-5:]) > 100:
        warnings.append(f"grad_norm spike {max(gn[-5:]):.1f}")
    if tok and sum(tok[-5:]) / 5 < 1500:
        warnings.append(f"throughput low {sum(tok[-5:])/5:.0f} tok/s")
    vals = [r["val_loss"] for r in recs if r.get("eval") and "val_loss" in r]
    if len(vals) >= 2 and vals[-1] > vals[-2] + 0.1:
        warnings.append(f"val_loss rising {vals[-2]:.3f} -> {vals[-1]:.3f}")

    summary = {
        "ok": not warnings,
        "step": last.get("step"),
        "loss": last.get("loss"),
        "loss_recent8": round(mean_recent, 4) if mean_recent else None,
        "loss_prev8": round(mean_prev, 4) if mean_prev else None,
        "tok_per_s": last.get("tok_per_s"),
        "epoch": last.get("epoch"),
        "log_age_min": round(age / 60, 1),
        "warnings": warnings,
    }
    print(json.dumps(summary, ensure_ascii=False))
    raise SystemExit(0 if not warnings else 1)


if __name__ == "__main__":
    main()
