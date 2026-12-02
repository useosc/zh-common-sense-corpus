"""Label document quality with a local instruct model (teacher), for distillation.

Run on a GPU box with Qwen2.5-7B-Instruct (or similar). Produces JSONL with
{document, score 0-4, reason}, used to train the fastText student.

  python data/scripts/label_quality.py --input data/study/sample.jsonl --out data/study/labels.jsonl --n 2000
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RUBRIC = """你是严格的中文网页数据质量标注员。根据内容给文本打分（0-4）：
0 = 广告/垃圾/无正文（公司推广、SEO、导航、乱码、纯罗列）
1 = 几乎无信息（短讯、口号、情绪发泄、重复拼接）
2 = 专业/窄众内容（行业技术、论文、法律条文、医学细节）
3 = 日常有用（生活经验、科普、新闻、常识解释、教程）
4 = 优质日常常识（解释清楚、可直接用于生活或学习）

示例：
- "捷恩电气有限公司是民营企业，专业生产 SF6 开关……" → {"score":0,"reason":"公司广告"}
- "军训结束，同学们认识到军人的坚韧，表示要努力学习……" → {"score":1,"reason":"校园感想，无实用信息"}
- "维生素D联合化疗对结直肠癌患者疗效的随机试验……" → {"score":2,"reason":"专业医学研究"}
- "小满节气适合喝绿豆粥、扁豆粥，能清热解暑……" → {"score":4,"reason":"日常养生常识"}
- "劳动合同应在入职一个月内签订，否则可主张双倍工资……" → {"score":3,"reason":"日常法律常识"}

只输出一行 JSON，不要解释。文本：
"""


def extract_score(text: str) -> tuple[int, str]:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            j = json.loads(m.group(0))
            s = int(j.get("score", -1))
            if 0 <= s <= 4:
                return s, str(j.get("reason", ""))[:120]
        except Exception:
            pass
    m2 = re.search(r"[0-4]", text)
    return (int(m2.group(0)) if m2 else -1), text[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="jsonl with 'text' field")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max-len", type=int, default=1200)
    args = ap.parse_args()

    rng = random.Random(0)
    texts = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            try:
                t = json.loads(line)["text"].strip()
            except Exception:
                continue
            if len(t) >= 80:
                texts.append(t[: args.max_len])
    rng.shuffle(texts)
    texts = texts[: args.n]
    print("labeling", len(texts), "docs", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 device_map="cuda", trust_remote_code=True)
    model.eval()

    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as f:
        for i, t in enumerate(texts):
            msgs = [{"role": "user", "content": RUBRIC + t}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=40, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            ans = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            score, reason = extract_score(ans)
            f.write(json.dumps({"text": t, "score": score, "reason": reason}, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"{i+1}/{len(texts)} {(time.time()-t0)/(i+1):.2f}s/doc", flush=True)
    scores = Counter()
    with open(args.out, encoding="utf-8") as f:
        for line in f:
            scores[json.loads(line).get("score", -1)] += 1
    print("score distribution:", dict(scores))
    if scores and max(scores.values()) / sum(scores.values()) > 0.8:
        print("WARNING: teacher collapsed to one score; do not train on these labels")
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
