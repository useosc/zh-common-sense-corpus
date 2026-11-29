"""Generate side-by-side v1/v2 samples into docs/09-demo.md."""
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {
    "v2（25亿 tokens）": ("checkpoints/v2/best.pt", "tokenizer/artifacts/tokenizer.json"),
    "v1（2亿 tokens）": ("D:/deepseek/common-sense-zh/checkpoints/common_100m/best.pt",
                     "D:/deepseek/common-sense-zh/tokenizer/artifacts/tokenizer.json"),
}
PROMPTS = ["中国的首都是", "一天有", "火警电话是", "水在零下会", "《静夜思》的作者是",
           "小明问：中午吃什么？\n妈妈说：", "过马路的时候要看", "一年有四个季节，分别是"]


def load(ckpt, tokp):
    ck = torch.load(ckpt, map_location=DEV, weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    m = build_model(cfg).to(DEV)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, Tokenizer.from_file(tokp)


def gen(m, tok, q, n=50):
    ids = tok.encode(q, add_special_tokens=False).ids
    x = torch.tensor([ids], device=DEV)
    with torch.no_grad():
        y = m.generate(x, max_new_tokens=n, temperature=0.7, top_k=40,
                       eos_id=tok.token_to_id("<|endoftext|>"))
    return tok.decode(y[0].tolist(), skip_special_tokens=True)


lines = ["# 09 — 手动看效果（v1 vs v2）", "",
         "同结构 100.68M，v1 训练 1.58 亿 tokens，v2 训练 7.86 亿 tokens；温度 0.7，top-k 40，50 tokens。", ""]
loaded = {k: load(*v) for k, v in MODELS.items()}
for q in PROMPTS:
    lines += [f"### {q}", "", "| 版本 | 输出 |", "|---|---|"]
    for name, (m, tok) in loaded.items():
        t0 = time.time()
        out = gen(m, tok, q)
        dt = time.time() - t0
        lines.append(f"| {name} | {out.replace('|', '\\|').replace(chr(10), '<br>')} |")
    lines.append("")
os.makedirs("docs", exist_ok=True)
open("docs/09-demo.md", "w", encoding="utf-8").write("\n".join(lines))
print("wrote docs/09-demo.md")
