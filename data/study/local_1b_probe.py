"""Local 1B feasibility probe: memory + step time with checkpointing and 8-bit Adam."""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from torch.utils.checkpoint import checkpoint

from model import build_model
from model.base import ModelConfig

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def make_cfg():
    return ModelConfig(
        arch="dense", vocab_size=32768, d_model=1536, n_layers=32,
        n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=512,
        tie_embeddings=True,
    )


def patch_checkpoint(model):
    import types
    def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
        kvs = []
        for blk in model.blocks:
            def fn(h, blk=blk):
                return blk(h, cos, sin, use_cache=False)[0]
            x = checkpoint(fn, x, use_reentrant=False)
            kvs.append(None)
        return x, kvs
    model._run_blocks = types.MethodType(_run_blocks, model)


def probe(seq, batch, use_8bit=True):
    cfg = make_cfg()
    model = build_model(cfg)
    n = sum(p.numel() for p in model.parameters())
    print(f"params {n/1e9:.3f}B", flush=True)
    model = model.cuda().to(torch.bfloat16)
    patch_checkpoint(model)
    if use_8bit:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    idx = torch.randint(0, 32768, (batch, seq), device="cuda")
    tgt = torch.randint(0, 32768, (batch, seq), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, loss, _ = model(idx, targets=tgt)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"seq={seq} bs={batch} ok peak={peak:.2f}GB step={dt*1000:.0f}ms "
              f"tok/s={batch*seq/dt:.0f}", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"seq={seq} bs={batch} OOM", flush=True)
    finally:
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    for bs in (2, 4, 6, 8):
        probe(512, bs)
    for bs in (1, 2, 4):
        probe(1024, bs)
