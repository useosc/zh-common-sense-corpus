"""Probe Muon vs 8-bit AdamW on local 1B: memory and step time."""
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
from optim import Hybrid

VOCAB = 32768


def build(seq):
    cfg = ModelConfig(arch="dense", vocab_size=VOCAB, d_model=1536, n_layers=32,
                      n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=seq)
    model = build_model(cfg).cuda().to(torch.bfloat16)

    def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
        for blk in self.blocks:
            x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0], x, use_reentrant=False)
        return x, []
    model._run_blocks = types.MethodType(_run_blocks, model)
    return model


def run(kind, seq, batch, ns_steps=5):
    model = build(seq)
    if kind == "muon":
        opt = Hybrid(model.named_parameters(), muon_lr=0.02, adam_lr=3e-4, momentum=0.95,
                     weight_decay=0.0, betas=(0.9, 0.95))
        if ns_steps != 5:
            for g in opt.muon.param_groups:
                g["ns_steps"] = ns_steps
    else:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
    idx = torch.randint(0, VOCAB, (batch, seq), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(idx, targets=idx)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"{kind} ns={ns_steps} seq={seq} bs={batch} "
              f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB tok/s={batch*seq/dt:.0f}", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"{kind} ns={ns_steps} seq={seq} bs={batch} OOM", flush=True)
    finally:
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run("adam", 512, 3)
    run("muon", 512, 3)
    run("muon", 512, 4)
    run("muon", 512, 4, ns_steps=3)
