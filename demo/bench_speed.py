"""Where does the time go: dtype / batch / inference vs training on 236M."""
from __future__ import annotations

import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

DEV = "cuda"
ck = torch.load(os.path.join(ROOT, "checkpoints/sft_local/best.pt"), map_location=DEV, weights_only=False)
cfg = ModelConfig(**ck["model_cfg"])
tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer/v3/tokenizer.json"))
ids = tok.encode("<|im_start|>user\n你好<|im_end|><|im_start|>assistant\n", add_special_tokens=False).ids
N = 40


def bench_infer(dtype):
    m = build_model(cfg).to(DEV).to(dtype)
    m.load_state_dict({k: v.to(dtype) for k, v in ck["model"].items()})
    m.eval()
    for bs in (1, 4):
        x = torch.tensor([ids] * bs, device=DEV)
        with torch.no_grad():
            m.generate(x, max_new_tokens=5, temperature=0.7, top_k=40)
            torch.cuda.synchronize()
            t0 = time.time()
            y = m.generate(x, max_new_tokens=N, temperature=0.7, top_k=40)
            torch.cuda.synchronize()
            dt = time.time() - t0
        print(f"infer {str(dtype):>14} bs={bs}: {bs*N/dt:6.1f} tok/s total, "
              f"{N/dt:5.1f} tok/s/seq, mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
        torch.cuda.reset_peak_memory_stats()
    del m
    torch.cuda.empty_cache()


def bench_train(dtype, bs, seq=256):
    m = build_model(cfg).to(DEV).to(dtype)
    m.load_state_dict({k: v.to(dtype) for k, v in ck["model"].items()})
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-5, fused=True)
    x = torch.randint(0, 32768, (bs, seq), device=DEV)
    y = torch.randint(0, 32768, (bs, seq), device=DEV)
    try:
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            _, loss, _ = m(x, y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            _, loss, _ = m(x, y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"train {str(dtype):>14} bs={bs}: {bs*seq*10/dt:6.0f} tok/s, "
              f"{10/dt:5.2f} steps/s, mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    except RuntimeError as e:
        print(f"train {str(dtype)} bs={bs}: OOM/{str(e)[:60]}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    del m
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("params", sum(p.numel() for p in build_model(cfg).parameters()) / 1e6, "M")
    bench_infer(torch.float32)
    bench_infer(torch.bfloat16)
    bench_train(torch.float32, 1)
    bench_train(torch.bfloat16, 1)
    bench_train(torch.bfloat16, 2)
