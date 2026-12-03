"""Break down train-step time: data, fwd/bwd, clip, optimizer (bs4 x accum2, 1B)."""
from __future__ import annotations

import os
import sys
import time
import types

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "train"))

import torch
import triton.windows_utils as wu

_orig = wu.normalize_path
wu.normalize_path = lambda p: os.path.abspath(str(p)).replace("/", "\\")
for _n, _m in list(sys.modules.items()):
    if _m is not None and hasattr(_m, "normalize_path") and getattr(_m, "normalize_path") is _orig:
        setattr(_m, "normalize_path", wu.normalize_path)

import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

import model.layers as L  # noqa: E402
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from optim import Lion  # noqa: E402

L.RMSNorm.forward = lambda self, x: F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)

cfg = ModelConfig(arch="dense", vocab_size=32768, d_model=1536, n_layers=32,
                  n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=512)
model = build_model(cfg).cuda().to(torch.bfloat16)


def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
    for blk in self.blocks:
        x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0], x,
                       use_reentrant=False, preserve_rng_state=False)
    return x, []
model._run_blocks = types.MethodType(_run_blocks, model)
opt = Lion(model.parameters(), lr=1e-4)
cmodel = torch.compile(model)
x = torch.randint(0, 32768, (4, 512), device="cuda")
y = torch.randint(0, 32768, (4, 512), device="cuda")

for it in range(4):
    t = {}
    torch.cuda.synchronize()
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = cmodel(x, y)
        (loss / 2).backward()
    torch.cuda.synchronize()
    t["fwd_bwd"] = time.time() - t0
    t0 = time.time()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    torch.cuda.synchronize()
    t["clip"] = time.time() - t0
    t0 = time.time()
    opt.step()
    torch.cuda.synchronize()
    t["opt"] = time.time() - t0
    total = sum(t.values())
    print(f"it{it} " + " ".join(f"{k}={v*1000:.0f}ms" for k, v in t.items())
          + f" total={total:.2f}s tok/s={4096/total:.0f}", flush=True)
