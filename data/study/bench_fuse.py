"""Benchmark fused QKV / fused SwiGLU on local 1B (with rms+lion)."""
from __future__ import annotations

import json
import os
import sys
import time

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "train"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import model.layers as L
from model import build_model
from model.base import ModelConfig
from bench_opt import Lion, patch_checkpoint, patch_rms


def fuse_qkv(model):
    for blk in model.blocks:
        a = blk.attn
        fused = nn.Linear(a.q_proj.in_features,
                          a.q_proj.out_features + a.k_proj.out_features + a.v_proj.out_features,
                          bias=False).to(device=a.q_proj.weight.device, dtype=a.q_proj.weight.dtype)
        with torch.no_grad():
            fused.weight.copy_(torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight], 0))
        a.qkv = fused
        del a.q_proj, a.k_proj, a.v_proj
    def forward(self, x, cos, sin, past_kv=None, use_cache=False):
        B, T, _ = x.shape
        qsz = self.n_heads * self.head_dim
        ksz = self.n_kv_heads * self.head_dim
        q, k, v = self.qkv(x).split([qsz, ksz, ksz], dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = L.apply_rope(q, cos, sin), L.apply_rope(k, cos, sin)
        new_kv = (k, v) if use_cache else None
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1 and past_kv is None)
        y = y.transpose(1, 2).contiguous().view(B, T, qsz)
        return self.o_proj(y), new_kv
    L.CausalSelfAttention.forward = forward


def fuse_swiglu(model):
    for blk in model.blocks:
        f = blk.ffn
        fused = nn.Linear(f.gate_proj.in_features, f.gate_proj.out_features * 2,
                          bias=False).to(device=f.gate_proj.weight.device, dtype=f.gate_proj.weight.dtype)
        with torch.no_grad():
            fused.weight.copy_(torch.cat([f.gate_proj.weight, f.up_proj.weight], 0))
        f.gate_up = fused
        del f.gate_proj, f.up_proj
    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(g) * u)
    L.SwiGLU.forward = forward


def main():
    seq, bs = int(sys.argv[1]), int(sys.argv[2])
    flags = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set()
    cfg = ModelConfig(arch="dense", vocab_size=32768, d_model=1536, n_layers=32,
                      n_heads=16, n_kv_heads=4, ffn_hidden=4096, max_seq_len=seq)
    patch_rms()
    model = build_model(cfg).cuda().to(torch.bfloat16)
    if "qkv" in flags:
        fuse_qkv(model)
    if "swiglu" in flags:
        fuse_swiglu(model)
    patch_checkpoint(model, preserve_rng=False)
    opt = Lion(model.parameters(), lr=1e-4)
    idx = torch.randint(0, 32768, (bs, seq), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(idx, targets=idx)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    tag = f"seq={seq} bs={bs} flags={','.join(sorted(flags)) or 'rms+lion'}"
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
