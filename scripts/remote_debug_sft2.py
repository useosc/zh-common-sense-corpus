import json, glob, sys
import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
sys.path.insert(0, ".")
sys.path.insert(0, "sft")
from model import build_model
from model.base import ModelConfig
from train_sft import build_example, collate

tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
rows = []
for p in sorted(glob.glob("data/sft/train-*.parquet"))[:1]:
    pf = pq.ParquetFile(p)
    b = next(pf.iter_batches(batch_size=32, columns=["messages"]))
    rows = b.column("messages").to_pylist()

ck = torch.load("checkpoints/model_v3_mid/best.pt", map_location="cuda", weights_only=False)
cfg = ModelConfig(**ck["model_cfg"])
m = build_model(cfg).cuda(); m.load_state_dict(ck["model"]); m.train()
c = collate(rows, tok, 512, 0)
x, y = c[0].cuda(), c[1].cuda()
print("x", x.shape, "valid labels", int((y != -1).sum()))
with torch.autocast("cuda", dtype=torch.bfloat16):
    _, loss, _ = m(x, y)
print("batch loss", loss.item())
opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
for k in range(5):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss, _ = m(x, y)
    loss.backward(); opt.step()
    print("step", k, "loss", loss.item())
