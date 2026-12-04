"""Inference acceleration study for the 236M model: baseline vs static KV + CUDA Graph."""
from __future__ import annotations

import os
import sys
import time

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)

import torch
import torch.nn.functional as F

from model import build_model
from model.base import ModelConfig
from model.layers import apply_rope

CKPT = "checkpoints/v3_local/best.pt"
MAXLEN = 512
NEW = 64
PROMPT_IDS = torch.randint(0, 32768, (1, 64), device="cuda")


def load_model(dtype):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    mcfg = ModelConfig(**ck["model_cfg"])
    m = build_model(mcfg).cuda().to(dtype).eval()
    m.load_state_dict(ck["model"])
    return m, mcfg


@torch.inference_mode()
def baseline(model):
    idx = PROMPT_IDS.clone()
    model.generate(idx, max_new_tokens=24, temperature=0.0, top_k=1, eos_id=None, use_cache=True)
    torch.cuda.synchronize()
    idx = PROMPT_IDS.clone()
    t0 = time.time()
    out = model.generate(idx, max_new_tokens=NEW, temperature=0.0, top_k=1,
                         eos_id=None, use_cache=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    return (out.shape[1] - PROMPT_IDS.shape[1]) / dt


class FastDecoder:
    def __init__(self, model, maxlen=MAXLEN):
        self.m = model
        self.maxlen = maxlen
        cfg = model.cfg
        self.nh, self.nkv = cfg.n_heads, cfg.n_kv_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.k = [torch.zeros(1, self.nkv, maxlen, self.hd, device="cuda", dtype=torch.bfloat16)
                  for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(1, self.nkv, maxlen, self.hd, device="cuda", dtype=torch.bfloat16)
                  for _ in range(cfg.n_layers)]
        self.pos = torch.zeros(1, dtype=torch.long, device="cuda")
        self.tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.cos = model.rope_cos.to(torch.bfloat16)
        self.sin = model.rope_sin.to(torch.bfloat16)
        self.logits = None

    def step(self):
        m, pos = self.m, self.pos
        x = m.embed_tokens(self.tok)
        cos = self.cos.index_select(0, pos).unsqueeze(0).unsqueeze(0)
        sin = self.sin.index_select(0, pos).unsqueeze(0).unsqueeze(0)
        valid = torch.arange(self.maxlen, device="cuda") <= pos
        mask = valid.view(1, 1, 1, self.maxlen)
        for i, blk in enumerate(m.blocks):
            a = blk.attn
            h = blk.attn_norm(x)
            B, T, _ = h.shape
            q = a.q_proj(h).view(B, T, self.nh, self.hd).transpose(1, 2)
            k = a.k_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
            v = a.v_proj(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            self.k[i].index_copy_(2, pos, k[:, :, 0:1, :])
            self.v[i].index_copy_(2, pos, v[:, :, 0:1, :])
            y = F.scaled_dot_product_attention(q, self.k[i], self.v[i], attn_mask=mask,
                                               enable_gqa=self.nh != self.nkv)
            y = y.transpose(1, 2).contiguous().view(B, T, self.nh * self.hd)
            x = x + a.o_proj(y)
            x = x + blk.ffn(blk.ffn_norm(x))
        x = m.norm(x)
        return m.lm_head(x)[:, -1, :]


def run(dec, graph, prompt):
    n = prompt.shape[1]
    for t in dec.k:
        t.zero_()
    for t in dec.v:
        t.zero_()
    dec.pos.zero_()
    next_tok = prompt[:, :1].clone()
    for i in range(n + NEW):
        dec.tok.copy_(prompt[:, i:i + 1] if i < n else next_tok)
        graph.replay()
        next_tok = dec.logits.argmax(-1, keepdim=True)
        dec.pos.fill_(min(i + 1, MAXLEN - 1))


def main():
    for dtype in (torch.float32, torch.bfloat16):
        m, _ = load_model(dtype)
        print(f"baseline {str(dtype).split('.')[-1]}: {baseline(m):.1f} tok/s", flush=True)
        del m
        torch.cuda.empty_cache()

    m, _ = load_model(torch.bfloat16)
    dec = FastDecoder(m)
    for _ in range(3):
        dec.step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dec.logits = dec.step()
    torch.cuda.synchronize()
    run(dec, g, PROMPT_IDS)
    torch.cuda.synchronize()
    t0 = time.time()
    run(dec, g, PROMPT_IDS)
    torch.cuda.synchronize()
    dt = time.time() - t0
    total = PROMPT_IDS.shape[1] + NEW
    print(f"graph (prefill+decode 1 tok/step): {total/dt:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
