"""Direct probe of the SFT checkpoint: loss on a training sample + greedy chat gen."""
from __future__ import annotations

import json
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, ".")
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402

tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
ck = torch.load("checkpoints/cloud_4090d/sft_1b_best.pt", map_location="cpu", weights_only=False)
print("ckpt step", ck["step"], "val", ck.get("val_loss"))
mcfg = ModelConfig(**ck["model_cfg"])
model = build_model(mcfg)
model.load_state_dict(ck["model"])
model = model.to("cuda").to(torch.bfloat16).eval()

im_s, im_e = tok.token_to_id("<|im_start|>"), tok.token_to_id("<|im_end|>")


def build(msgs):
    ids, labs = [], []
    for role, text in msgs:
        piece = tok.encode(f"{role}\n{text}\n", add_special_tokens=False).ids
        ids += [im_s] + piece + [im_e]
        labs += ([-1] + piece + [im_e]) if role == "assistant" else [-1] * (len(piece) + 2)
    return ids, labs


# 1) loss on a real training sample
row = json.loads(open("logs/sft_row.json", encoding="utf-8").read())
ids, labs = build(row)
x = torch.tensor([ids[:-1]], device="cuda")
y = torch.tensor([labs[1:]], device="cuda")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    _, loss, _ = model(x, y)
print("loss on sample", float(loss))

# 2) greedy generation with chat template
for q in ["你是谁", "你好", "中国的首都是"]:
    prompt = f"<|im_start|>user\n{q}\n<|im_end|><|im_start|>assistant\n"
    p = tok.encode(prompt, add_special_tokens=False).ids
    cur = torch.tensor([p], device="cuda")
    out = []
    for _ in range(25):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(cur)
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], device="cuda")], dim=1)
        if nxt in (im_e, tok.token_to_id("<|endoftext|>")):
            break
    print(q, "->", tok.decode(out, skip_special_tokens=True))
