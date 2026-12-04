"""Measure optimizer/param-norm overhead for 1B, compare Python-loop vs foreach Lion."""
from __future__ import annotations

import os
import sys
import time

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "train"))

import torch

from model import build_model
from model.base import ModelConfig
from optim import Lion

cfg = ModelConfig(arch="dense", vocab_size=32768, d_model=1536, n_layers=32,
                  n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=512)
m = build_model(cfg).cuda().to(torch.bfloat16)
for p in m.parameters():
    p.grad = torch.randn_like(p).mul_(0.01)

opt = Lion(m.parameters(), lr=1e-4)
opt.step()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(3):
    opt.step()
torch.cuda.synchronize()
print(f"lion loop step: {(time.time()-t0)/3*1000:.1f} ms", flush=True)

t0 = time.time()
pn = torch.nn.utils.get_total_norm([p.detach() for p in m.parameters()], norm_type=2)
torch.cuda.synchronize()
print(f"param norm: {(time.time()-t0)*1000:.1f} ms -> {float(pn):.1f}", flush=True)

t0 = time.time()
gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
torch.cuda.synchronize()
print(f"grad clip/norm: {(time.time()-t0)*1000:.1f} ms -> {float(gn):.1f}", flush=True)

# foreach lion
class LionF(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99)):
        super().__init__(params, dict(lr=lr, betas=betas))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, (b1, b2) = g["lr"], g["betas"]
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps:
                continue
            gs = [p.grad for p in ps]
            ms = []
            for p in ps:
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                ms.append(st["m"])
            torch._foreach_mul_(ms, b1)
            torch._foreach_add_(ms, gs, alpha=1 - b1)
            upd = [x.sign() for x in ms]
            torch._foreach_add_(ps, upd, alpha=-lr)
            torch._foreach_mul_(ms, b2)
            torch._foreach_add_(ms, gs, alpha=1 - b2)


opt2 = LionF(m.parameters(), lr=1e-4)
opt2.step()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(3):
    opt2.step()
torch.cuda.synchronize()
print(f"lion foreach step: {(time.time()-t0)/3*1000:.1f} ms", flush=True)
