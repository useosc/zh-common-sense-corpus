"""Precision microbench: bf16 vs fp8 matmul shapes, and fp16 inference."""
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


def bench_gemm(M, K, N, dtype):
    a = torch.randn(M, K, device=DEV, dtype=dtype)
    b = torch.randn(K, N, device=DEV, dtype=dtype)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(200):
        a @ b
    torch.cuda.synchronize()
    return 200 / (time.time() - t0)


def bench_fp8(M, K, N):
    try:
        a = torch.randn(M, K, device=DEV).to(torch.float8_e4m3fn)
        b = torch.randn(K, N, device=DEV).to(torch.float8_e4m3fn)
        sa = torch.tensor(1.0, device=DEV)
        sb = torch.tensor(1.0, device=DEV)
        for _ in range(5):
            torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(200):
            torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        return 200 / (time.time() - t0)
    except Exception as e:  # noqa: BLE001
        return f"unsupported: {type(e).__name__}: {str(e)[:80]}"


def bench_infer(dtype, label):
    ck = torch.load(os.path.join(ROOT, "checkpoints/sft_local/best.pt"), map_location=DEV, weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer/v3/tokenizer.json"))
    ids = tok.encode("<|im_start|>user\n你好<|im_end|><|im_start|>assistant\n", add_special_tokens=False).ids
    m = build_model(cfg).to(DEV).to(dtype)
    m.load_state_dict({k: v.to(dtype) for k, v in ck["model"].items()})
    m.eval()
    x = torch.tensor([ids], device=DEV)
    with torch.no_grad():
        m.generate(x, max_new_tokens=5, temperature=0.7, top_k=40)
        torch.cuda.synchronize()
        t0 = time.time()
        m.generate(x, max_new_tokens=40, temperature=0.7, top_k=40)
        torch.cuda.synchronize()
        dt = time.time() - t0
    print(f"infer {label}: {40/dt:.1f} tok/s", flush=True)
    del m
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for dtype, name in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
        for (M, K, N) in ((1, 1024, 2816), (8, 1024, 2816), (64, 1024, 2816)):
            r = bench_gemm(M, K, N, dtype)
            print(f"gemm {name} M={M:3d} K={K} N={N}: {r:8.0f} /s   fp8: {bench_fp8(M, K, N)}", flush=True)
    bench_infer(torch.bfloat16, "bf16 weights")
    bench_infer(torch.float16, "fp16 weights")
