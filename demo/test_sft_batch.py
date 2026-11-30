"""Debug SFT batch construction locally (CPU then CUDA)."""
import json
import os
import sys

import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "sft"))
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from train_sft import build_example  # noqa: E402

tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer/v3/tokenizer.json"))
msgs = [["user", "你好，请介绍一下你自己。"], ["assistant", "我是一个小型的语言模型，可以回答一些常识问题。"]]
ids, labs = build_example(tok, msgs, 768)
print("len", len(ids), "max id", max(ids), "vocab", tok.get_vocab_size())
print("labels distinct", sorted(set(labs))[:5], "min", min(labs))
pad = tok.token_to_id("<|endoftext|>") or 0
x = torch.tensor([ids]); y = torch.tensor([labs])
ck = torch.load(os.path.join(ROOT, "checkpoints/v3_local/best.pt"), map_location="cpu", weights_only=False)
cfg = ModelConfig(**ck["model_cfg"])
m = build_model(cfg)
m.load_state_dict(ck["model"])
m.eval()
with torch.no_grad():
    _, loss, _ = m(x, y)
print("cpu loss", loss.item())
if torch.cuda.is_available():
    m = m.cuda()
    with torch.no_grad():
        _, loss, _ = m(x.cuda(), y.cuda())
    print("cuda loss", loss.item())
