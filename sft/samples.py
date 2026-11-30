"""Generate chat samples from an SFT checkpoint into docs/11-sft-samples.md."""
from __future__ import annotations

import os
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402

PROMPTS = ["你好，请介绍一下你自己。", "中国的首都是哪里？", "中午吃什么比较好？",
           "我感冒了应该注意什么？", "相对论是什么？", "帮我写一句祝福语。"]


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/sft_v3/best.pt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    m = build_model(cfg).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    im_end = tok.token_to_id("<|im_end|>")
    lines = [f"# 11 — SFT 模型对话样例（{ckpt}）", ""]
    for q in PROMPTS:
        text = f"<|im_start|>user\n{q}\n<|im_end|><|im_start|>assistant\n"
        ids = tok.encode(text, add_special_tokens=False).ids
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            y = m.generate(x, max_new_tokens=120, temperature=0.7, top_k=40, eos_id=im_end)
        out = tok.decode(y[0].tolist()[len(ids):], skip_special_tokens=False).split("<|im_end|>")[0]
        lines += [f"### 用户", q, "", "### 模型", out.strip(), ""]
    open("docs/11-sft-samples.md", "w", encoding="utf-8").write("\n".join(lines))
    print("wrote docs/11-sft-samples.md")


if __name__ == "__main__":
    main()
