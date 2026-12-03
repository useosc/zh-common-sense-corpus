"""Probe dtype/vocab variants for local 1B training speed."""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from torch.utils.checkpoint import checkpoint

from model import build_model
from model.base import ModelConfig


def run(seq, batch, dtype, vocab):
    cfg = ModelConfig(arch="dense", vocab_size=vocab, d_model=1536, n_layers=32,
                      n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=seq)
    model = build_model(cfg)
    n = sum(p.numel() for p in model.parameters())
    model = model.cuda().to(dtype)

    import types
    def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
        for blk in self.blocks:
            x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0], x, use_reentrant=False)
        return x, []
    model._run_blocks = types.MethodType(_run_blocks, model)

    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
    idx = torch.randint(0, vocab, (batch, seq), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        with torch.autocast("cuda", dtype=dtype):
            _, loss, _ = model(idx, targets=idx)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"vocab={vocab} dtype={dtype} seq={seq} bs={batch} "
              f"params={n/1e9:.2f}B peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
              f"tok/s={batch*seq/dt:.0f}", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"vocab={vocab} dtype={dtype} seq={seq} bs={batch} OOM", flush=True)
    finally:
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run(512, 3, torch.bfloat16, 32768)
    run(512, 2, torch.float16, 32768)
    run(512, 3, torch.float16, 32768)
    run(512, 4, torch.bfloat16, 16384)
    run(512, 4, torch.float16, 16384)
