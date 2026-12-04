"""Time FastLM.stream directly (no HTTP)."""
from __future__ import annotations

import os
import sys
import time

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "demo"))

import torch

from fast_infer import FastLM
from model import build_model
from model.base import ModelConfig

ck = torch.load("checkpoints/v3_local/best.pt", map_location="cuda", weights_only=False)
m = build_model(ModelConfig(**ck["model_cfg"])).cuda()
m.load_state_dict({k: v.to(torch.bfloat16) for k, v in ck["model"].items()})
m = m.to(torch.bfloat16).eval()
fast = FastLM(m)
ids = list(range(1, 20))
t0 = time.time()
out = list(fast.stream(ids, 80, 0.0, 40, None))
torch.cuda.synchronize()
print(f"stream {len(out)} tokens in {time.time()-t0:.2f}s = {len(out)/(time.time()-t0):.1f} tok/s")
