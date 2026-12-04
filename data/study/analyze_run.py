"""Analyze the interrupted 1B run and compare best.pt vs last.pt on val."""
from __future__ import annotations

import json
import os
import statistics
import sys

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)

import torch

from model import build_model
from model.base import ModelConfig
from train.data import TokenDataset

RECS = [json.loads(l) for l in open("checkpoints/v4_1b_local/metrics.jsonl", encoding="utf-8") if l.strip().startswith("{")]
ev = [(r["step"], r["val_loss"], r["val_ppl"]) for r in RECS if r.get("eval")]
print("eval series:")
for s, v, p in ev:
    print(f"  step {s:6d}  val_loss {v:.4f}  ppl {p:.0f}")

print("\ngrad_norm by 2k window:")
win = {}
for r in RECS:
    if r.get("eval") or "grad_norm" not in r:
        continue
    k = r["step"] // 2000
    win.setdefault(k, []).append(r["grad_norm"])
for k in sorted(win):
    v = win[k]
    print(f"  {k*2000:6d}-{(k+1)*2000:6d}: mean {statistics.mean(v):6.2f} max {max(v):7.2f}")

print("\nloss volatility (last 40 logs):", [round(r["loss"], 2) for r in RECS if not r.get("eval")][-40:])

# ---- evaluate checkpoints ----
ds = TokenDataset("data/processed/v4", 512)
for name in ("best.pt", "last.pt"):
    path = os.path.join("checkpoints/v4_1b_local", name)
    if not os.path.exists(path):
        continue
    ck = torch.load(path, map_location="cuda", weights_only=False)
    m = build_model(ModelConfig(**ck["model_cfg"])).cuda().to(torch.bfloat16).eval()
    m.load_state_dict(ck["model"])
    losses = []
    with torch.no_grad():
        for i, (x, y) in enumerate(ds.val_loss_batches(4, 64)):
            x, y = x.cuda(), y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = m(x, y)
            losses.append(loss.item())
    print(f"\n{name}: step {ck.get('step')} val_loss(64x4) {statistics.mean(losses):.4f}")
    del m, ck
    torch.cuda.empty_cache()
