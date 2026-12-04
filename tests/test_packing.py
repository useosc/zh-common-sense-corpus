"""Unit test: packing mask + per-segment positions reproduce isolated forward."""
from __future__ import annotations

import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)

import torch

from model import build_model
from model.base import ModelConfig

torch.manual_seed(0)
cfg = ModelConfig(arch="dense", vocab_size=256, d_model=64, n_layers=2, n_heads=4,
                  n_kv_heads=2, ffn_hidden=128, max_seq_len=64)
m = build_model(cfg).eval()

A = list(range(1, 11))
B = list(range(11, 23))
EOS, PAD = 0, 0
x = torch.tensor([A + [EOS] + B + [PAD] * (32 - len(A) - 1 - len(B))])
seg = [-2] * 32
for i in range(len(A)):
    seg[i] = 1
for i in range(len(B)):
    seg[11 + i] = 2
seg_t = torch.tensor([seg])
L = 32
same = seg_t.unsqueeze(2) == seg_t.unsqueeze(1)
causal = torch.arange(L).unsqueeze(1) >= torch.arange(L).unsqueeze(0)
valid = seg_t >= 0
mask = (same & causal.unsqueeze(0) & valid.unsqueeze(2) & valid.unsqueeze(1)).unsqueeze(1)
pos = torch.zeros(1, L, dtype=torch.long)
pos[0, : len(A)] = torch.arange(len(A))
pos[0, 11 : 11 + len(B)] = torch.arange(len(B))

with torch.no_grad():
    log_pack, _, _ = m(x, attn_mask=mask, pos=pos)
    log_a, _, _ = m(torch.tensor([A]), pos=torch.arange(len(A)).unsqueeze(0))
    log_b, _, _ = m(torch.tensor([B]), pos=torch.arange(len(B)).unsqueeze(0))
    log_nomask, _, _ = m(x, pos=pos)

d_a = (log_pack[0, : len(A)] - log_a[0]).abs().max().item()
d_b = (log_pack[0, 11 : 11 + len(B)] - log_b[0]).abs().max().item()
d_b_nomask = (log_nomask[0, 11 : 11 + len(B)] - log_b[0]).abs().max().item()
print(f"A diff {d_a:.2e}  B diff {d_b:.2e}  B without mask {d_b_nomask:.2e}")
assert d_a < 1e-4 and d_b < 1e-4, "packed forward must match isolated forward"
assert d_b_nomask > 1e-3, "without mask B should be polluted by A"
print("PACKING MASK OK")
