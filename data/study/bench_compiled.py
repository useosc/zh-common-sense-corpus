"""Benchmark torch.compile + rms/lion variants."""
from __future__ import annotations

import json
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
for _name, _mod in list(sys.modules.items()):
    if _mod is not None and hasattr(_mod, "normalize_path") and getattr(_mod, "normalize_path") is _orig:
        setattr(_mod, "normalize_path", wu.normalize_path)

from torch.utils.checkpoint import checkpoint  # noqa: E402

import model.layers as L  # noqa: E402
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402


def patch_rms():
    def forward(self, x):
        return torch.nn.functional.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)
    L.RMSNorm.forward = forward


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99)):
        super().__init__(params, dict(lr=lr, betas=betas))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, (b1, b2) = g["lr"], g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                upd = m.mul(b1).add_(p.grad, alpha=1 - b1).sign_()
                p.add_(upd, alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


def main():
    seq, bs = int(sys.argv[1]), int(sys.argv[2])
    flags = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
    mode = "default"
    for f in flags:
        if f.startswith("mode="):
            mode = f.split("=", 1)[1]
    if "rms" in flags:
        patch_rms()
    cfg = ModelConfig(arch="dense", vocab_size=32768, d_model=1536, n_layers=32,
                      n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=seq)
    model = build_model(cfg).cuda().to(torch.bfloat16)

    def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
        for blk in self.blocks:
            x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0], x,
                           use_reentrant=False, preserve_rng_state=False)
        return x, []
    model._run_blocks = types.MethodType(_run_blocks, model)

    if "lion" in flags:
        opt = Lion(model.parameters(), lr=1e-4)
    else:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
    idx = torch.randint(0, 32768, (bs, seq), device="cuda")
    cmodel = torch.compile(model, mode="reduce-overhead" if mode == "graphs" else None)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = cmodel(idx, targets=idx)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    tag = f"seq={seq} bs={bs} flags={','.join(sorted(flags)) or 'base'} mode={mode}"
    try:
        step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(2):
            step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 2
        print(json.dumps({"tag": tag, "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                          "tok_s": round(bs * seq / dt)}), flush=True)
    except torch.cuda.OutOfMemoryError:
        print(json.dumps({"tag": tag, "oom": True}), flush=True)


if __name__ == "__main__":
    main()
