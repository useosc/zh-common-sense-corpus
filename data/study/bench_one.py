"""Benchmark one local 1B config in a fresh process."""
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
from torch.utils.checkpoint import checkpoint

from model import build_model
from model.base import ModelConfig


def main():
    seq = int(sys.argv[1])
    bs = int(sys.argv[2])
    dtype_name = sys.argv[3]
    ckpt = sys.argv[4]
    vocab = int(sys.argv[5]) if len(sys.argv) > 5 else 32768
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16

    cfg = ModelConfig(arch="dense", vocab_size=vocab, d_model=1536, n_layers=32,
                      n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=seq)
    model = build_model(cfg).cuda().to(dtype)

    def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
        for i, blk in enumerate(self.blocks):
            if ckpt == "none":
                x = blk(x, cos, sin, use_cache=False)[0]
            elif ckpt == "half" and i % 2 == 1:
                x = blk(x, cos, sin, use_cache=False)[0]
            else:
                x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0],
                               x, use_reentrant=False)
        return x, []
    model._run_blocks = types.MethodType(_run_blocks, model)

    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
    idx = torch.randint(0, vocab, (bs, seq), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=dtype):
            _, loss, _ = model(idx, targets=idx)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    res = {"seq": seq, "bs": bs, "dtype": dtype_name, "ckpt": ckpt, "vocab": vocab}
    try:
        step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(2):
            step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 2
        res.update(peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   tok_s=round(bs * seq / dt))
    except torch.cuda.OutOfMemoryError:
        res["oom"] = True
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
