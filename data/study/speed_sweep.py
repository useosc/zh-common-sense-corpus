"""Local 1B speed sweep (default SDPA / cuDNN path)."""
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

VOCAB = 32768


def patch(model, ckpt):
    if ckpt == "none":
        def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
            for blk in self.blocks:
                x = blk(x, cos, sin, use_cache=False)[0]
            return x, []
    elif ckpt == "half":
        def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
            for i, blk in enumerate(self.blocks):
                if i % 2 == 0:
                    x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0],
                                   x, use_reentrant=False)
                else:
                    x = blk(x, cos, sin, use_cache=False)[0]
            return x, []
    else:
        def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
            for blk in self.blocks:
                x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0],
                               x, use_reentrant=False)
            return x, []
    model._run_blocks = types.MethodType(_run_blocks, model)


def one(seq, batch, dtype, ckpt, vocab=VOCAB):
    cfg = ModelConfig(arch="dense", vocab_size=vocab, d_model=1536, n_layers=32,
                      n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=seq)
    model = build_model(cfg).cuda().to(dtype)
    patch(model, ckpt)
    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
    idx = torch.randint(0, vocab, (batch, seq), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=dtype):
            _, loss, _ = model(idx, targets=idx)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    tag = f"seq={seq} bs={batch} {str(dtype).split('.')[-1]} ckpt={ckpt} v={vocab}"
    try:
        step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(2):
            step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 2
        print(f"{tag} peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB tok/s={batch*seq/dt:.0f}",
              flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"{tag} OOM", flush=True)
    finally:
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    for ck in ("all", "half", "none"):
        one(512, 2, torch.bfloat16, ck)
    for bs in (2, 3, 4, 5):
        one(512, bs, torch.bfloat16, "all")
    for seq in (256, 384, 768, 1024):
        one(seq, 3, torch.bfloat16, "all")
    one(512, 3, torch.float16, "all")
    one(512, 2, torch.bfloat16, "all", 16384)
    one(512, 3, torch.bfloat16, "all", 16384)
