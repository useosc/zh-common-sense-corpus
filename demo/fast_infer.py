"""Fast inference for the 236M models: static KV cache + CUDA Graph + fused kernels."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.layers import apply_rope

MAXLEN = 512


def fuse(model):
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    for blk in model.blocks:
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
    return model


class FastLM:
    """Single-sequence (batch=1) fast decoder with a captured CUDA graph."""

    def __init__(self, model, maxlen: int = MAXLEN):
        self.model = fuse(model)
        self.maxlen = maxlen
        cfg = model.cfg
        self.nh, self.nkv = cfg.n_heads, cfg.n_kv_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.d = cfg.d_model
        self.k = [torch.zeros(1, self.nkv, maxlen, self.hd, device="cuda", dtype=torch.bfloat16)
                  for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(1, self.nkv, maxlen, self.hd, device="cuda", dtype=torch.bfloat16)
                  for _ in range(cfg.n_layers)]
        self.pos = torch.zeros(1, dtype=torch.long, device="cuda")
        self.tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.cos = model.rope_cos.to(torch.bfloat16)
        self.sin = model.rope_sin.to(torch.bfloat16)
        self.range = torch.arange(maxlen, device="cuda")
        self.logits = None
        self.graph = None
        self._capture()

    # ---------------------------------------------------------------- prefill
    @torch.inference_mode()
    def prefill(self, ids: list[int]):
        m = self.model
        T = min(len(ids), self.maxlen)
        ids = ids[-T:]
        x = m.embed_tokens(torch.tensor([ids], device="cuda"))
        cos = self.cos[:T].unsqueeze(0).unsqueeze(0)
        sin = self.sin[:T].unsqueeze(0).unsqueeze(0)
        for i, blk in enumerate(m.blocks):
            a = blk.attn
            h = F.rms_norm(x, (self.d,), blk.attn_norm.weight, m.cfg.norm_eps)
            qsz, ksz = self.nh * self.hd, self.nkv * self.hd
            q, k, v = a.qkv(h).split([qsz, ksz, ksz], dim=-1)
            q = q.view(1, T, self.nh, self.hd).transpose(1, 2)
            k = k.view(1, T, self.nkv, self.hd).transpose(1, 2)
            v = v.view(1, T, self.nkv, self.hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            self.k[i].zero_()
            self.v[i].zero_()
            self.k[i][:, :, :T] = k
            self.v[i][:, :, :T] = v
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               enable_gqa=self.nh != self.nkv)
            y = y.transpose(1, 2).contiguous().view(1, T, qsz)
            x = x + a.o_proj(y)
            g, u = blk.ffn.gate_up(F.rms_norm(x, (self.d,), blk.ffn_norm.weight,
                                              m.cfg.norm_eps)).chunk(2, dim=-1)
            x = x + blk.ffn.down_proj(F.silu(g) * u)
        x = F.rms_norm(x, (self.d,), m.norm.weight, m.cfg.norm_eps)
        self.pos.fill_(T)
        return m.lm_head(x)[:, -1, :]

    # ------------------------------------------------------------------ step
    def _step(self):
        m, pos = self.model, self.pos
        x = m.embed_tokens(self.tok)
        cos = self.cos.index_select(0, pos).unsqueeze(0).unsqueeze(0)
        sin = self.sin.index_select(0, pos).unsqueeze(0).unsqueeze(0)
        mask = (self.range <= pos).view(1, 1, 1, self.maxlen)
        for i, blk in enumerate(m.blocks):
            a = blk.attn
            h = F.rms_norm(x, (self.d,), blk.attn_norm.weight, m.cfg.norm_eps)
            qsz, ksz = self.nh * self.hd, self.nkv * self.hd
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
            g, u = blk.ffn.gate_up(F.rms_norm(x, (self.d,), blk.ffn_norm.weight,
                                              m.cfg.norm_eps)).chunk(2, dim=-1)
            x = x + blk.ffn.down_proj(F.silu(g) * u)
        x = F.rms_norm(x, (self.d,), m.norm.weight, m.cfg.norm_eps)
        return m.lm_head(x)[:, -1, :]

    def _capture(self):
        self.prefill(list(range(8)))
        for _ in range(3):
            self._step()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self._step()
        self.pos.fill_(0)

    # ---------------------------------------------------------------- stream
    @torch.inference_mode()
    def stream(self, prompt_ids: list[int], n: int, temp: float, top_k: int,
               eos_id: int | None, rep: float = 1.0):
        logits = self.prefill(prompt_ids).float()
        recent = list(prompt_ids[-64:])
        nxt = self._pick(logits, temp, top_k, rep, recent)
        room = self.maxlen - self.pos.item()
        for _ in range(min(n, max(room, 0))):
            tok = nxt.item()
            yield tok
            if eos_id is not None and tok == eos_id:
                return
            recent.append(tok)
            if len(recent) > 64:
                recent.pop(0)
            self.tok.copy_(nxt)
            self.graph.replay()
            nxt = self._pick(self.logits.float(), temp, top_k, rep, recent)
            self.pos.add_(1)

    def _pick(self, logits, temp, top_k, rep: float = 1.0, recent: list[int] | None = None):
        logits = logits.float()
        if logits.dim() == 3:
            logits = logits[:, -1, :]
        if rep and rep != 1.0 and recent:
            idx = torch.tensor(sorted(set(recent)), device=logits.device)
            vals = logits[0, idx]
            logits[0, idx] = torch.where(vals > 0, vals / rep, vals * rep)
        if temp <= 0:
            return logits.argmax(-1, keepdim=True)
        logits = logits / temp
        if top_k and logits.size(-1) > top_k:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)
