"""Merge all metrics.jsonl runs into a single curve and plot it."""
from __future__ import annotations

import json
import os

import paramiko

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOTE = "/root/autodl-tmp/zh-common-sense-corpus/checkpoints/v4_1b_cloud/metrics.jsonl"
OUT_DIR = os.path.join(ROOT, "docs", "figs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    info = json.load(open(os.path.join(ROOT, "ssh_info.json")))
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(info["proxy_host"], port=info["ssh_port"], username="root",
              password=info["root_password"], timeout=30, banner_timeout=30)
    sftp = c.open_sftp()
    with sftp.file(REMOTE) as f:
        raw = f.read().decode("utf-8", "ignore")
    c.close()
    recs = [json.loads(l) for l in raw.splitlines() if l.strip().startswith("{")]
    recs.sort(key=lambda r: r["step"])
    # last write wins per (step, kind) because later runs supersede earlier ones
    train = {}
    evals = {}
    for r in recs:
        if r.get("eval"):
            evals[r["step"]] = r
        else:
            train[r["step"]] = r
    steps = sorted(train)
    vals = sorted(evals)
    print(f"train points {len(steps)}, eval points {len(vals)}, "
          f"range {steps[0]}..{steps[-1]}")
    best = min(evals.values(), key=lambda r: r["val_loss"])
    print(f"best val {best['val_loss']} at step {best['step']}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    tok = [train[s]["tokens_seen"] / 1e9 for s in steps]
    loss = [train[s]["loss"] for s in steps]
    ax[0].plot(tok, loss, lw=0.6, color="#1f77b4")
    ax[0].set_xlabel("tokens (B)")
    ax[0].set_ylabel("train loss")
    ax[0].set_title("train loss (merged, last write per step)")
    ax[0].grid(alpha=0.3)

    import bisect
    tsteps = sorted(train)
    tvals = [train[s]["tokens_seen"] for s in tsteps]

    def tokens_at(step: int) -> int:
        i = bisect.bisect_left(tsteps, step)
        i = min(i, len(tsteps) - 1)
        return tvals[i]

    vt = [tokens_at(s) / 1e9 for s in vals]
    vl = [evals[s]["val_loss"] for s in vals]
    ax[1].plot(vt, vl, lw=0.8, color="#d62728")
    ax[1].scatter([tokens_at(best["step"]) / 1e9], [best["val_loss"]],
                  color="black", zorder=5, s=18, label=f"best {best['val_loss']:.4f}")
    ax[1].set_xlabel("tokens (B)")
    ax[1].set_ylabel("val loss")
    ax[1].set_title("val loss (merged, last write per step)")
    ax[1].grid(alpha=0.3)
    ax[1].legend()
    fig.tight_layout()
    png = os.path.join(OUT_DIR, "pretrain_curve_merged.png")
    fig.savefig(png, dpi=140)
    csv = os.path.join(OUT_DIR, "pretrain_curve_merged.csv")
    with open(csv, "w", encoding="utf-8") as f:
        f.write("step,tokens,val_loss\n")
        for s in vals:
            f.write(f"{s},{tokens_at(s)},{evals[s]['val_loss']}\n")
    print("saved", png, csv)


if __name__ == "__main__":
    main()
