import json, glob, sys
import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
sys.path.insert(0, ".")
sys.path.insert(0, "sft")
from model import build_model
from model.base import ModelConfig
from train_sft import build_example

tok = Tokenizer.from_file("tokenizer/artifacts/tokenizer.json")
rows = []
for p in sorted(glob.glob("data/sft/train-*.parquet"))[:1]:
    pf = pq.ParquetFile(p)
    b = next(pf.iter_batches(batch_size=8, columns=["messages"]))
    rows = b.column("messages").to_pylist()

for i, r in enumerate(rows[:3]):
    msgs = json.loads(r)
    ids, labs = build_example(tok, msgs, 512)
    valid = [x for x in labs if x != -1]
    print(i, "turns", len(msgs), "len", len(ids), "valid_labels", len(valid), "first_labs", labs[:12])

ck = torch.load("checkpoints/model_v3_mid/best.pt", map_location="cpu", weights_only=False)
cfg = ModelConfig(**ck["model_cfg"])
m = build_model(cfg); m.load_state_dict(ck["model"]); m.eval()
msgs = json.loads(rows[0])
ids, labs = build_example(tok, msgs, 512)
x = torch.tensor([ids]); y = torch.tensor([labs])
with torch.no_grad():
    _, loss, _ = m(x, y)
print("loss one sample", loss.item(), "valid", sum(1 for v in labs if v != -1))
