"""Try torch.compile on the local 1B model; report error or speed."""
from __future__ import annotations

import os
import sys
import time
import types

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "train"))

import torch
from torch.utils.checkpoint import checkpoint

from model import build_model
from model.base import ModelConfig

torch.backends.cuda.matmul.allow_tf32 = True

cfg = ModelConfig(arch="dense", vocab_size=32768, d_model=1536, n_layers=32,
                  n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=512)
model = build_model(cfg).cuda().to(torch.bfloat16)


def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
    for blk in self.blocks:
        x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0], x, use_reentrant=False)
    return x, []
model._run_blocks = types.MethodType(_run_blocks, model)

import bitsandbytes as bnb
opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
idx = torch.randint(0, 32768, (4, 512), device="cuda")

try:
    cmodel = torch.compile(model)
    print("compile ok", flush=True)
except Exception as e:  # noqa: BLE001
    print("compile failed:", type(e).__name__, str(e)[:200], flush=True)
    sys.exit(0)

def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss, _ = cmodel(idx, targets=idx)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

t0 = time.time()
step()
torch.cuda.synchronize()
print("first step (compile) %.1fs" % (time.time() - t0), flush=True)
step(); torch.cuda.synchronize()
t0 = time.time()
for _ in range(2):
    step()
torch.cuda.synchronize()
dt = (time.time() - t0) / 2
print(f"compiled peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB tok/s={4*512/dt:.0f}", flush=True)
