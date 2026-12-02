"""Label document quality with DeepSeek API (thinking disabled), concurrent.

  export DEEPSEEK_API_KEY=sk-...
  python data/scripts/label_quality_deepseek.py --input data/study/skypile_sample.jsonl \
      --out data/study/labels_ds.jsonl --n 50 --concurrency 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = "https://api.deepseek.com/chat/completions"

PROMPT = """你是严格的中文网页数据质量标注员。给下面文本打分（0-4）：
0 = 广告/垃圾/无正文（公司推广、SEO、导航、乱码、纯罗列）
1 = 几乎无信息（短讯、口号、情绪发泄、重复拼接）
2 = 专业/窄众内容（行业技术、论文、法律条文、医学细节）
3 = 日常有用（生活经验、科普、新闻、常识解释、教程）
4 = 优质日常常识（解释清楚、可直接用于生活或学习）

示例：
- "某公司成立2009年，专业生产石英石抛光机……" → {"score":0,"reason":"公司广告"}
- "军训结束，同学们表示要努力学习……" → {"score":1,"reason":"校园感想，无实用信息"}
- "维生素D联合化疗对结直肠癌患者的随机试验……" → {"score":2,"reason":"专业医学研究"}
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
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=900)
    ap.add_argument("--timeout", type=int, default=90)
    args = ap.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    texts = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            try:
                t = json.loads(line)["text"].strip()
            except Exception:
                continue
            if len(t) >= 80:
                texts.append(t[: args.max_chars])
    random.Random(0).shuffle(texts)
    texts = texts[: args.n]

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(hashlib.blake2b(json.loads(line)["text"].encode(), digest_size=8).hexdigest())
                except Exception:
                    continue
    todo = [t for t in texts if hashlib.blake2b(t.encode(), digest_size=8).hexdigest() not in done]
    print(f"todo {len(todo)} / sampled {len(texts)}", flush=True)

    lock = threading.Lock()
    usage = {"prompt": 0, "completion": 0, "ok": 0, "fail": 0}
    t0 = time.time()

    def work(t):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": PROMPT + t}],
            "temperature": 0,
            "max_tokens": 100,
            "thinking": {"type": "disabled"},
        }
        for attempt in range(3):
            try:
                r = requests.post(BASE, headers=headers, json=body, timeout=args.timeout)
                r.raise_for_status()
                j = r.json()
                ch = j["choices"][0]["message"]
                score, reason = parse(ch.get("content") or "")
                u = j.get("usage", {})
                with lock:
                    usage["prompt"] += u.get("prompt_tokens", 0)
                    usage["completion"] += u.get("completion_tokens", 0)
                    usage["ok"] += 1
                return t, score, reason
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    with lock:
                        usage["fail"] += 1
                    return t, -1, f"failed: {type(e).__name__}"
                time.sleep(2 * (attempt + 1))

    with ThreadPoolExecutor(args.concurrency) as ex, open(args.out, "a", encoding="utf-8") as f:
        futs = [ex.submit(work, t) for t in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            t, score, reason = fut.result()
            f.write(json.dumps({"text": t, "score": score, "reason": reason}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)} {(time.time()-t0)/i:.2f}s/doc", flush=True)

    from collections import Counter
    scores = Counter()
    with open(args.out, encoding="utf-8") as f:
        for line in f:
            scores[json.loads(line).get("score", -1)] += 1
    print("scores:", dict(scores))
    print("usage:", usage, f"elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
