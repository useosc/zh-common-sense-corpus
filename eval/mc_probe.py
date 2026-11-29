"""Multiple-choice common-sense probe: score answer options by log-probability.

For each item, the prompt (question + "答：") is shared; only the option tokens
are scored. A base LM cannot answer open questions, but it can rank options.

Usage: python eval/mc_probe.py --ckpt checkpoints/common_100m/best.pt --tag common
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import build_model  # noqa: E402
from model.base import ModelConfig  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def score_option(model, tok, prompt: str, option: str, device) -> float:
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    full = tok.encode(prompt + option, add_special_tokens=False).ids
    if len(full) <= len(p_ids):  # option merged into last prompt token
        return -99.0
    x = torch.tensor([full[:-1]], device=device)
    y = torch.tensor([full[1:]], device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits, _, _ = model(x)
    logp = torch.log_softmax(logits.float(), dim=-1)
    tgt = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)  # [1, T-1]
    opt = tgt[0, len(p_ids) - 1 :]
    if opt.numel() == 0:
        return -99.0
    return float(opt.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="probe")
    ap.add_argument("--items", default="eval/mc_items.jsonl")
    ap.add_argument("--tokenizer", default="tokenizer/artifacts/tokenizer.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**ck["model_cfg"])
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = Tokenizer.from_file(args.tokenizer)

    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    correct = 0
    rows = []
    for it in items:
        prompt = it["q"] + " 答："
        scores = [score_option(model, tok, prompt, o, device) for o in it["options"]]
        pred = max(range(len(scores)), key=lambda i: scores[i])
        ok = pred == it["answer"]
        correct += ok
        rows.append({"q": it["q"], "pred": it["options"][pred],
                     "gold": it["options"][it["answer"]], "ok": bool(ok)})
    acc = correct / len(items)
    print(json.dumps({"tag": args.tag, "items": len(items), "acc": round(acc, 4)}, indent=2))
    os.makedirs("eval/results", exist_ok=True)
    json.dump({"tag": args.tag, "items": len(items), "acc": acc, "rows": rows},
              open(f"eval/results/mc_{args.tag}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
