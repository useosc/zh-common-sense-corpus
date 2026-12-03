"""Micro-optimization benchmark for local 1B training (no compile)."""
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
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import model.layers as L
from model import build_model
from model.base import ModelConfig


def patch_checkpoint(model, preserve_rng):
    def _run_blocks(self, x, cos, sin, past_kvs=None, use_cache=False):
        for blk in self.blocks:
            x = checkpoint(lambda h, blk=blk: blk(h, cos, sin, use_cache=False)[0], x,
                           use_reentrant=False, preserve_rng_state=preserve_rng)
        return x, []
    model._run_blocks = types.MethodType(_run_blocks, model)


def patch_rms():
    def forward(self, x):
        return F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)
    L.RMSNorm.forward = forward


def patch_gqa():
    def forward(self, x, cos, sin, past_kv=None, use_cache=False):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = L.apply_rope(q, cos, sin), L.apply_rope(k, cos, sin)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v) if use_cache else None
        is_causal = T > 1 and past_kv is None
        y = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal,
                                           enable_gqa=self.n_heads != self.n_kv_heads)
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(y), new_kv
    L.CausalSelfAttention.forward = forward


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, (b1, b2), wd = g["lr"], g["betas"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                upd = m.mul(b1).add_(grad, alpha=1 - b1).sign_()
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(upd, alpha=-lr)
                m.mul_(b2).add_(grad, alpha=1 - b2)


def main():
    seq, bs = int(sys.argv[1]), int(sys.argv[2])
    flags = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
    cfg = ModelConfig(arch="dense", vocab_size=32768, d_model=1536, n_layers=32,
                      n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=seq)
    if "rms" in flags:
        patch_rms()
    if "gqa" in flags:
        patch_gqa()
    model = build_model(cfg).cuda().to(torch.bfloat16)
    patch_checkpoint(model, preserve_rng=("rng" not in flags))
    if "lion" in flags:
        opt = Lion(model.parameters(), lr=1e-4)
    else:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
    idx = torch.randint(0, 32768, (bs, seq), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(idx, targets=idx)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    tag = f"seq={seq} bs={bs} flags={','.join(sorted(flags)) or 'base'}"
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
