"""Teacher labeling with vLLM offline batching (Linux GPU box, 7B+).

  python data/scripts/label_quality_vllm.py --input data/study/sample.jsonl \
      --out data/study/labels.jsonl --n 5000 --model Qwen/Qwen2.5-7B-Instruct
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

from vllm import LLM, SamplingParams

PROMPT = """你是严格的中文网页数据质量标注员。根据内容给文本打分（0-4）：
0 = 广告/垃圾/无正文（公司推广、SEO、导航、乱码、纯罗列）
1 = 几乎无信息（短讯、口号、情绪发泄、重复拼接）
2 = 专业/窄众内容（行业技术、论文、法律条文、医学细节）
3 = 日常有用（生活经验、科普、新闻、常识解释、教程）
4 = 优质日常常识（解释清楚、可直接用于生活或学习）

示例：
- "某公司是民营企业，专业生产开关……" → {"score":0,"reason":"公司广告"}
- "军训结束，同学们表示要努力学习……" → {"score":1,"reason":"校园感想"}
- "维生素D联合化疗对结直肠癌患者疗效的随机试验……" → {"score":2,"reason":"专业医学研究"}
- "小满节气适合喝绿豆粥，能清热解暑……" → {"score":4,"reason":"日常养生常识"}
- "劳动合同应在入职一个月内签订，否则可主张双倍工资……" → {"score":3,"reason":"日常法律常识"}

只输出一行 JSON，不要解释。文本：
"""


def parse(ans: str):
    m = re.search(r"\{.*\}", ans, re.S)
    if m:
        try:
            j = json.loads(m.group(0))
            s = int(j.get("score", -1))
            if 0 <= s <= 4:
                return s, str(j.get("reason", ""))[:120]
        except Exception:
            pass
    m2 = re.search(r"[0-4]", ans)
    return (int(m2.group(0)) if m2 else -1), ans[:80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max-chars", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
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
                texts.append(t[: args.max_chars])
    rng.shuffle(texts)
    texts = texts[: args.n]
    print("labeling", len(texts), flush=True)

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=0.90, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=40)
    prompts = [PROMPT + t for t in texts]
    outs = llm.generate(prompts, sp)

    scores = Counter()
    with open(args.out, "w", encoding="utf-8") as f:
        for t, o in zip(texts, outs):
            s, r = parse(o.outputs[0].text)
            scores[s] += 1
            f.write(json.dumps({"text": t, "score": s, "reason": r}, ensure_ascii=False) + "\n")
    print("score distribution:", dict(scores))
    if max(scores.values()) / sum(scores.values()) > 0.8:
        print("WARNING: teacher collapsed to one score")


if __name__ == "__main__":
    main()
