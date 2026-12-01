"""Quantized inference: 4-bit NF4 / 8-bit vs fp32 on the 236M model."""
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


def measure(m, label, n=40):
    m.eval()
    x = torch.tensor([ids], device=DEV)
    with torch.no_grad():
        m.generate(x, max_new_tokens=100, temperature=0.7, top_k=40)
        torch.cuda.synchronize()
        t0 = time.time()
        m.generate(x, max_new_tokens=n, temperature=0.7, top_k=40)
        torch.cuda.synchronize()
        dt = time.time() - t0
    print(f"{label}: {n/dt:5.1f} tok/s  mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    torch.cuda.reset_peak_memory_stats()


def quantize(model, mode):
    import bitsandbytes as bnb

    def repl(module):
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.Linear):
                lin = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=False,
                                        compute_dtype=torch.bfloat16, quant_type="nf4",
                                        compress_statistics=True) if mode == "nf4" else \
                      bnb.nn.Linear8bitLt(child.in_features, child.out_features, bias=False,
                                          has_fp16_weights=False, threshold=6.0)
                lin.weight = type(lin.weight)(child.weight.data, requires_grad=False,
                                              quant_type="nf4").cuda() if mode == "nf4" else \
                              bnb.nn.Int8Params(child.weight.data, requires_grad=False).cuda()
                setattr(module, name, lin)
            else:
                repl(child)
    repl(model)
    return model


if __name__ == "__main__":
    m = build_model(cfg).to(DEV)
    m.load_state_dict(ck["model"])
    measure(m, "fp32")
    del m
    torch.cuda.empty_cache()

    for mode in ("nf4", "int8"):
        try:
            m = build_model(cfg).to(DEV)
            m.load_state_dict(ck["model"])
            m = quantize(m, mode)
            measure(m, mode)
            del m
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(mode, "failed:", type(e).__name__, str(e)[:200])
