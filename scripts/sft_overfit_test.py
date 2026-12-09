"""Overfit 8 SFT samples to verify the training pipeline learns at all."""
from __future__ import annotations

import json
import sys

import pandas as pd
import torch
from tokenizers import Tokenizer

sys.path.insert(0, ".")
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from sft.train_sft import collate  # noqa: E402

tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
pad = tok.token_to_id("<|endoftext|>")
ck = torch.load("checkpoints/cloud_4090d/sft_v2_best.pt", map_location="cpu", weights_only=False)
m = build_model(ModelConfig(**ck["model_cfg"]))
m.load_state_dict(ck["model"])
m = m.to("cuda").to(torch.bfloat16).train()

df = pd.read_parquet("data/sft_clean/train-00000.parquet").head(8)
rows = df["messages"].tolist()
opt = torch.optim.AdamW(m.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
for step in range(201):
    c = collate(rows, tok, 512, pad)
    x, y = c[0].to("cuda"), c[1].to("cuda")
    mask, pos = c[2].to("cuda"), c[3].to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss, _ = m(x, y, attn_mask=mask, pos=pos)
    if step % 20 == 0:
        print(step, round(float(loss), 4), flush=True)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
