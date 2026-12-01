"""Profile one decode step: how many CUDA kernels, where does time go."""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

DEV = "cuda"
ck = torch.load(os.path.join(ROOT, "checkpoints/sft_local/best.pt"), map_location=DEV, weights_only=False)
cfg = ModelConfig(**ck["model_cfg"])
m = build_model(cfg).to(DEV)
m.load_state_dict(ck["model"])
m.eval()
tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer/v3/tokenizer.json"))
ids = tok.encode("<|im_start|>user\n你好<|im_end|><|im_start|>assistant\n", add_special_tokens=False).ids
x = torch.tensor([ids], device=DEV)

# warmup
with torch.no_grad():
    y = m.generate(x, max_new_tokens=10, temperature=0.7, top_k=40)

from torch.profiler import ProfilerActivity, profile  # noqa: E402

with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
    with torch.no_grad():
        m.generate(x, max_new_tokens=20, temperature=0.7, top_k=40)
    torch.cuda.synchronize()

evts = prof.key_averages()
cuda = [e for e in evts if e.self_device_time_total > 0]
total = sum(e.self_device_time_total for e in cuda)
n_kernels = sum(e.count for e in cuda)
print(f"CUDA kernels in 20 tokens: {n_kernels}  (~{n_kernels/20:.0f}/token)")
print(f"total CUDA time: {total/1000:.1f} ms  (~{total/20/1000:.2f} ms/token)")
for e in sorted(cuda, key=lambda e: -e.self_device_time_total)[:10]:
    print(f"  {e.key[:60]:60s} {e.count:6d} calls  {e.self_device_time_total/1000:8.2f} ms")
