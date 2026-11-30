import sys, time, os
import torch
sys.path.insert(0, ".")
from model import build_model
from model.base import ModelConfig
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer/v3/tokenizer.json")
ck = torch.load("checkpoints/sft_local/best.pt", map_location="cuda", weights_only=False)
cfg = ModelConfig(**ck["model_cfg"])
m = build_model(cfg).cuda(); m.load_state_dict(ck["model"]); m.eval()
ids = tok.encode("<|im_start|>user\n你好<|im_end|><|im_start|>assistant\n", add_special_tokens=False).ids
x = torch.tensor([ids], device="cuda")

for name, cast in [("fp32", None), ("bf16", torch.bfloat16)]:
    # warmup
    for _ in range(2):
        with (torch.autocast("cuda", dtype=cast) if cast else torch.no_grad()):
            m.generate(x, max_new_tokens=8, temperature=0.7, top_k=40)
    t0 = time.time()
    with (torch.autocast("cuda", dtype=cast) if cast else torch.no_grad()):
        y = m.generate(x, max_new_tokens=50, temperature=0.7, top_k=40)
    dt = time.time() - t0
    print(f"{name}: {50/dt:.1f} tok/s, {dt*1000/50:.1f} ms/token, out_len={y.shape[1]}")
