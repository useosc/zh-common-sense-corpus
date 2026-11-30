"""Local study: Muon vs AdamW on a small proxy LM (same tokens, same steps).

  python demo/muon_study.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "train"))
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from optim import Hybrid  # noqa: E402

BIN = "data/local_proxy"
SEQ = 256
BATCH = 8
STEPS = 1200
LR_ADAM = 3e-4
LR_MUON = 3e-3


def build_bins():
    os.makedirs(BIN, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer/artifacts/tokenizer.json"))
    eos = tok.token_to_id("<|endoftext|>")
    if os.path.exists(f"{BIN}/train.bin") and os.path.getsize(f"{BIN}/train.bin") > 10_000_000:
        return
    texts = []
    for path in sorted(glob.glob("data/sft_src/train-*.parquet")):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=["messages"]):
            for m in batch.column("messages").to_pylist():
                try:
                    msgs = json.loads(m)
                except Exception:
                    continue
                texts.append("\n".join(t for _, t in msgs))
    ids = []
    for i in range(0, len(texts), 512):
        encs = tok.encode_batch(texts[i:i + 512], add_special_tokens=False)
        for e in encs:
            ids.extend(e.ids + [eos])
    arr = np.asarray(ids, dtype=np.uint16)
    n_val = len(arr) // 50
    arr[: n_val].tofile(f"{BIN}/val.bin")
    arr[n_val:].tofile(f"{BIN}/train.bin")
    meta = {"tokens_train": len(arr) - n_val, "tokens_val": n_val,
            "bytes_per_token": 1.0, "vocab_size": tok.get_vocab_size(), "eos_id": eos}
    json.dump(meta, open(f"{BIN}/meta.json", "w"))


def get_batch(data, ix):
    return torch.tensor(np.stack([data[i:i + SEQ] for i in ix]).astype(np.int64)), \
           torch.tensor(np.stack([data[i + 1:i + 1 + SEQ] for i in ix]).astype(np.int64))


def train(arm: str):
    torch.manual_seed(1234)
    np.random.seed(1234)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train_data = np.memmap(f"{BIN}/train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(f"{BIN}/val.bin", dtype=np.uint16, mode="r")
    cfg = ModelConfig(vocab_size=32768, d_model=512, n_layers=8, n_heads=8, n_kv_heads=2,
                      ffn_hidden=1408, max_seq_len=SEQ, tie_embeddings=True)
    model = build_model(cfg).to(dev)
    params = list(model.named_parameters())
    if arm == "adamw":
        opt = torch.optim.AdamW([p for _, p in params], lr=LR_ADAM, betas=(0.9, 0.95),
                                weight_decay=0.1, fused=True)
    else:
        opt = Hybrid(params, muon_lr=LR_MUON, adam_lr=LR_ADAM, momentum=0.95, weight_decay=0.1)
        for g in opt.muon.param_groups:
            g["_base_lr"] = g["lr"]
        for g in opt.adam.param_groups:
            g["_base_lr"] = g["lr"]

    def lr_scale(step):
        if step < 100:
            return (step + 1) / 100
        r = (step - 100) / max(1, STEPS - 100)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r))

    model.train()
    t0 = time.time()
    losses = []
    for step in range(STEPS):
        ix = np.random.randint(0, len(train_data) - SEQ - 1, size=BATCH, dtype=np.int64)
        x, y = get_batch(train_data, ix)
        x, y = x.to(dev), y.to(dev)
        s = lr_scale(step)
        if arm == "adamw":
            for g in opt.param_groups:
                g["lr"] = LR_ADAM * s
        else:
            for g in opt.param_groups:
                g["lr"] = g["_base_lr"] * s
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if (step + 1) % 200 == 0:
            model.eval()
            with torch.no_grad():
                vl = []
                for k in range(0, 8):
                    ixv = np.arange(k * SEQ, (k + 1) * SEQ, dtype=np.int64)
                    xv, yv = get_batch(val_data, ixv)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, l, _ = model(xv.to(dev), yv.to(dev))
                    vl.append(l.item())
            model.train()
            print(f"[{arm}] step {step+1} train {np.mean(losses[-100:]):.4f} "
                  f"val {np.mean(vl):.4f} {time.time()-t0:.0f}s", flush=True)
    return float(np.mean(vl))


def main():
    build_bins()
    print("bins ready", os.path.getsize(f"{BIN}/train.bin") / 1e6, "MB")
    out = {}
    for arm in ("adamw", "muon"):
        out[arm] = train(arm)
    print("RESULT", json.dumps(out))
    json.dump(out, open("experiments/muon_vs_adamw.json", "w"), indent=2)


if __name__ == "__main__":
    main()
