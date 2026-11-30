"""Benchmark torch.compile on a 236M training step (local 6GB GPU).

  python demo/compile_bench.py
"""
from __future__ import annotations

import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402

SEQ = 256
BS = 1


def main():
    dev = "cuda"
    ck = torch.load(os.path.join(ROOT, "checkpoints/sft_local/best.pt"), map_location=dev, weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    model = build_model(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, fused=True)
    x = torch.randint(0, 32768, (BS, SEQ), device=dev)
    y = torch.randint(0, 32768, (BS, SEQ), device=dev)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y)
        loss.backward()
        opt.step()
        return loss.item()

    # eager
    for _ in range(10):
        step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(30):
        step()
    torch.cuda.synchronize()
    eager = 30 / (time.time() - t0)
    print(f"eager: {eager:.2f} steps/s", flush=True)

    # compiled
    try:
        cmodel = torch.compile(model, mode="default")
        model = cmodel
        for _ in range(5):
            step()  # warmup / compile
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(30):
            step()
        torch.cuda.synchronize()
        comp = 30 / (time.time() - t0)
        print(f"compiled: {comp:.2f} steps/s  speedup {comp/eager:.2f}x", flush=True)
    except Exception as e:  # noqa: BLE001
        print("compile failed:", type(e).__name__, str(e)[:200])


if __name__ == "__main__":
    main()
