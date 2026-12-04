"""Fused fast decoder: CUDA graph + fused QKV, SwiGLU, RMSNorm for 236M inference."""
from __future__ import annotations

import os
import sys
import time

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import build_model
from model.base import ModelConfig
from model.layers import apply_rope

CKPT = "checkpoints/v3_local/best.pt"
MAXLEN = 512
NEW = 64
PROMPT = torch.randint(0, 32768, (1, 64), device="cuda")


def load(dtype=torch.bfloat16):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = build_model(ModelConfig(**ck["model_cfg"])).cuda().to(dtype).eval()
    m.load_state_dict(ck["model"])
    return m


def fuse(m):
    dev = next(m.parameters()).device
    dt = next(m.parameters()).dtype
    for blk in m.blocks:
        a = blk.attn
        qkv = nn.Linear(a.q_proj.in_features,
                        a.q_proj.out_features + a.k_proj.out_features + a.v_proj.out_features,
                        bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            qkv.weight.copy_(torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight], 0))
        a.qkv = qkv
        del a.q_proj, a.k_proj, a.v_proj
        f = blk.ffn
        gu = nn.Linear(f.gate_proj.in_features, f.gate_proj.out_features * 2,
                       bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            gu.weight.copy_(torch.cat([f.gate_proj.weight, f.up_proj.weight], 0))
        f.gate_up = gu
        del f.gate_proj, f.up_proj


class Fast:
    def __init__(self, m, maxlen=MAXLEN):
        self.m, self.maxlen = m, maxlen
        cfg = m.cfg
        self.nh, self.nkv = cfg.n_heads, cfg.n_kv_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.k = [torch.zeros(1, self.nkv, maxlen, self.hd, device="cuda", dtype=torch.bfloat16)
                  for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(1, self.nkv, maxlen, self.hd, device="cuda", dtype=torch.bfloat16)
                  for _ in range(cfg.n_layers)]
        self.pos = torch.zeros(1, dtype=torch.long, device="cuda")
        self.tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.cos = m.rope_cos.to(torch.bfloat16)
        self.sin = m.rope_sin.to(torch.bfloat16)
        self.logits = None
        self.range = torch.arange(maxlen, device="cuda")

    def step(self):
        m, pos = self.m, self.pos
        x = F.rms_norm(m.embed_tokens(self.tok), (m.cfg.d_model,), m.norm.weight, m.cfg.norm_eps)
        x = m.embed_tokens(self.tok)
        cos = self.cos.index_select(0, pos).unsqueeze(0).unsqueeze(0)
        sin = self.sin.index_select(0, pos).unsqueeze(0).unsqueeze(0)
        mask = (self.range <= pos).view(1, 1, 1, self.maxlen)
        for i, blk in enumerate(m.blocks):
            a = blk.attn
            h = F.rms_norm(x, (m.cfg.d_model,), blk.attn_norm.weight, m.cfg.norm_eps)
            qsz = self.nh * self.hd
            ksz = self.nkv * self.hd
            q, k, v = a.qkv(h).split([qsz, ksz, ksz], dim=-1)
            q = q.view(1, 1, self.nh, self.hd).transpose(1, 2)
            k = k.view(1, 1, self.nkv, self.hd).transpose(1, 2)
            v = v.view(1, 1, self.nkv, self.hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            self.k[i].index_copy_(2, pos, k)
            self.v[i].index_copy_(2, pos, v)
            y = F.scaled_dot_product_attention(q, self.k[i], self.v[i], attn_mask=mask,
                                               enable_gqa=self.nh != self.nkv)
            y = y.transpose(1, 2).contiguous().view(1, 1, qsz)
            x = x + a.o_proj(y)
            g, u = blk.ffn.gate_up(F.rms_norm(x, (m.cfg.d_model,), blk.ffn_norm.weight,
                                              m.cfg.norm_eps)).chunk(2, dim=-1)
            x = x + blk.ffn.down_proj(F.silu(g) * u)
        x = F.rms_norm(x, (m.cfg.d_model,), m.norm.weight, m.cfg.norm_eps)
        return m.lm_head(x)[:, -1, :]


def run(dec, graph):
    n = PROMPT.shape[1]
    for t in dec.k + dec.v:
        t.zero_()
    dec.pos.zero_()
    nxt = PROMPT[:, :1].clone()
    for i in range(n + NEW):
        dec.tok.copy_(PROMPT[:, i:i + 1] if i < n else nxt)
        graph.replay()
        nxt = dec.logits.argmax(-1, keepdim=True)
        dec.pos.fill_(min(i + 1, MAXLEN - 1))


def main():
    m = load()
    fuse(m)
    dec = Fast(m)
    for _ in range(3):
        dec.step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dec.logits = dec.step()
    torch.cuda.synchronize()
    run(dec, g)
    torch.cuda.synchronize()
    t0 = time.time()
    run(dec, g)
    torch.cuda.synchronize()
    dt = time.time() - t0
    total = PROMPT.shape[1] + NEW
    print(f"fused graph: {total/dt:.1f} tok/s ({dt/total*1000:.2f} ms/token)", flush=True)


if __name__ == "__main__":
    main()
