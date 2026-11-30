"""Interactive chat with an SFT checkpoint.

  python sft/chat.py --ckpt checkpoints/sft_v3/best.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft_v3/best.pt")
    ap.add_argument("--tokenizer", default="tokenizer/artifacts/tokenizer.json")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.7)
    args = ap.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    ck = torch.load(args.ckpt, map_location=DEV, weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    m = build_model(cfg).to(DEV)
    m.load_state_dict(ck["model"])
    m.eval()
    im_start = tok.token_to_id("<|im_start|>")
    im_end = tok.token_to_id("<|im_end|>")
    eos = tok.token_to_id("<|endoftext|>")

    def reply(q):
        text = f"<|im_start|>user\n{q}\n<|im_end|><|im_start|>assistant\n"
        ids = tok.encode(text, add_special_tokens=False).ids
        x = torch.tensor([ids], device=DEV)
        with torch.no_grad():
            y = m.generate(x, max_new_tokens=args.n, temperature=args.temp, top_k=40, eos_id=im_end)
        out = y[0].tolist()[len(ids):]
        return tok.decode(out, skip_special_tokens=False).split("<|im_end|>")[0]

    if args.prompt:
        print(reply(args.prompt))
        return
    print("输入问题，空行退出")
    while True:
        q = input("你> ").strip()
        if not q:
            break
        print("模型>", reply(q))


if __name__ == "__main__":
    main()
