"""Retry torch.compile with Triton extended-path normalization disabled."""
from __future__ import annotations

import os
import sys
import time
import types

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "train"))

import torch

# Disable \\?\ prefix: mingw gcc cannot open extended-length paths.
import triton.windows_utils as wu  # noqa: E402

_orig = wu.normalize_path
wu.normalize_path = lambda p: os.path.abspath(str(p)).replace("/", "\\")
for name, mod in list(sys.modules.items()):
    if mod is not None and hasattr(mod, "normalize_path") and getattr(mod, "normalize_path") is _orig:
        setattr(mod, "normalize_path", wu.normalize_path)
print("patched normalize_path", flush=True)

from torch.utils.checkpoint import checkpoint  # noqa: E402

from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402

cfg = ModelConfig(arch="dense", vocab_size=32768, d_model=1536, n_layers=32,
                  n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=512)
model = build_model(cfg).cuda().to(torch.bfloat16)


def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
    for blk in self.blocks:
        x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0], x, use_reentrant=False)
    return x, []
model._run_blocks = types.MethodType(_run_blocks, model)

import bitsandbytes as bnb  # noqa: E402
opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
idx = torch.randint(0, 32768, (4, 512), device="cuda")

cmodel = torch.compile(model)
print("compile ok", flush=True)


def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss, _ = cmodel(idx, targets=idx)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


t0 = time.time()
step()
torch.cuda.synchronize()
print("first step %.1fs" % (time.time() - t0), flush=True)
step()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(2):
    step()
torch.cuda.synchronize()
dt = (time.time() - t0) / 2
print(f"compiled peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB tok/s={4*512/dt:.0f}", flush=True)
