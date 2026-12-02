"""Fine-tune bge-reranker on 80k labels and SAVE the model for second-stage use."""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "/root/autodl-tmp/bge-rr"
LABELS = "/root/autodl-tmp/labels80k.jsonl"
SAVE = "/root/autodl-tmp/bge-rr80k"
MAXLEN = 512
BS = 16
EPOCHS = 2
LR = 1e-5


class DS(Dataset):
    def __init__(self, rows, tok):
        self.rows = rows
        self.tok = tok

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        t, s = self.rows[i]
        enc = self.tok(t, truncation=True, max_length=MAXLEN, padding="max_length", return_tensors="pt")
        return ({k: v[0] for k, v in enc.items()}, torch.tensor(s / 4.0, dtype=torch.float))


def main():
    rows = []
    with open(LABELS, encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            if j.get("score", -1) >= 0:
                rows.append((j["text"], j["score"]))
    random.Random(0).shuffle(rows)
    n_val = len(rows) // 5
    val, train = rows[:n_val], rows[n_val:]
    print("train", len(train), "val", len(val), flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    dl = DataLoader(DS(train, tok), batch_size=BS, shuffle=True, num_workers=2)
    steps = max(1, len(dl) * EPOCHS)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    scaler = torch.cuda.amp.GradScaler()

    model.train()
    step = 0
    for ep in range(EPOCHS):
        for x, y in dl:
            x = {k: v.cuda() for k, v in x.items()}
            y = y.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(**x).logits.squeeze(-1)
                loss = torch.nn.functional.mse_loss(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 200 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f}", flush=True)

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(val), 64):
            batch = val[i:i + 64]
            enc = tok([t for t, _ in batch], truncation=True, max_length=MAXLEN,
                      padding=True, return_tensors="pt").to("cuda")
            preds.extend((model(**enc).logits.squeeze(-1).float().cpu().numpy()).tolist())
    scores = np.array([s for _, s in val])
    pred = np.array(preds) * 4.0
    res = {"n_train": len(train), "n_val": len(val),
           "spearman": float(spearmanr(pred, scores).statistic),
           "auc_core3": float(roc_auc_score((scores >= 3).astype(int), pred)),
           "auc_core2": float(roc_auc_score((scores >= 2).astype(int), pred))}
    order = np.argsort(-pred)
    for kr in (0.10, 0.25):
        k = int(len(val) * kr)
        res[f"keep{int(kr*100)}_core"] = float((scores[order[:k]] >= 3).mean())
        res[f"keep{int(kr*100)}_sup"] = float((scores[order[:k]] >= 2).mean())
    print(json.dumps(res, indent=2))
    json.dump(res, open("/root/autodl-tmp/bge_rr80k_eval.json", "w"), indent=2)
    model.half().save_pretrained(SAVE)
    tok.save_pretrained(SAVE)
    print("saved", SAVE, flush=True)


if __name__ == "__main__":
    main()
