"""Zero-shot Qwen3-Reranker-0.6B quality scoring on our validation labels."""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/root/autodl-tmp/qwen3rr"
LABELS = "/root/autodl-tmp/labels80k.jsonl"
INSTRUCT = ("判断这篇中文网页是否为对日常生活有用的常识内容：包括科普、生活经验、政策解读、"
            "安全常识、教程、教材知识。广告、公司推广、无信息内容、纯行业技术/论文应判为 no。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="/root/autodl-tmp/qwen3rr_eval.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    true_id = tok.convert_tokens_to_ids("yes")
    false_id = tok.convert_tokens_to_ids("no")

    prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
              "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
              "<|im_end|>\n<|im_start|>user\n")
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prefix_tokens = tok.encode(prefix, add_special_tokens=False)
    suffix_tokens = tok.encode(suffix, add_special_tokens=False)
    max_len = 1024

    rows = []
    with open(LABELS, encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            if j.get("score", -1) >= 0:
                rows.append((j["text"], j["score"]))
    random.Random(0).shuffle(rows)
    rows = rows[: args.n]
    print("eval docs", len(rows), flush=True)

    scores = []
    with torch.no_grad():
        for i in range(0, len(rows), args.batch):
            batch = rows[i:i + args.batch]
            texts = []
            for t, _ in batch:
                body = f"<Instruct>: {INSTRUCT}\n<Query>: 这篇文档是否是有用的日常常识内容？\n<Document>: {t[:600]}"
                ids = tok.encode(body, add_special_tokens=False)
                ids = ids[: max_len - len(prefix_tokens) - len(suffix_tokens)]
                texts.append(prefix_tokens + ids + suffix_tokens)
            enc = tok.pad({"input_ids": texts}, padding=True, return_tensors="pt").to("cuda")
            logits = model(**enc).logits[:, -1, :].float()
            pair = torch.stack([logits[:, false_id], logits[:, true_id]], dim=1)
            p = torch.softmax(pair, dim=1)[:, 1].cpu().numpy()
            scores.extend(p.tolist())
            if (i // args.batch) % 50 == 0:
                print("batch", i // args.batch, flush=True)

    y = np.array([s for _, s in rows])
    s = np.array(scores)
    res = {"n": len(rows),
           "auc_core3": float(roc_auc_score((y >= 3).astype(int), s)),
           "auc_core2": float(roc_auc_score((y >= 2).astype(int), s)),
           "spearman": float(spearmanr(s, y).statistic)}
    order = np.argsort(-s)
    for kr in (0.10, 0.25):
        k = int(len(y) * kr)
        res[f"keep{int(kr*100)}_core"] = float((y[order[:k]] >= 3).mean())
        res[f"keep{int(kr*100)}_sup"] = float((y[order[:k]] >= 2).mean())
    print(json.dumps(res, indent=2))
    json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
