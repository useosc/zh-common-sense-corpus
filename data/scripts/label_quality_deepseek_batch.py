"""Cost-efficient DeepSeek labeling: batch 4 docs per call, no reason text.

Cost levers:
  - rubric + examples in a fixed system message (cache-hit pricing)
  - 4 docs per request (system prompt amortized)
  - short output: {"s":[3,1,0,2]}  (no reasons)
  - truncate 600 chars/doc
  - run off-peak (Beijing 18:00-09:00) for half price

  export DEEPSEEK_API_KEY=...
  python data/scripts/label_quality_deepseek_batch.py \
      --input data/study/skypile_sample.jsonl --out data/study/labels_batch.jsonl --n 100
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
SYSTEM = """你是严格的中文网页数据质量标注员。判断标准：一个中国 15 岁初中毕业生、80% 成年人应该知道或日常用得上的内容。

打分 0-4：
0 = 广告/垃圾/无正文：公司推广、SEO、导航、乱码、纯名单
1 = 几乎无信息：活动通知、招聘公示、军训感想、情绪发泄、重复拼接
2 = 专业/窄众：行业技术、论文、法律条文原文、医学研究、具体药物剂量、金融工具
3 = 日常有用：普通新闻、政策解读、生活经验、科普、常识解释（信息真实，但偏资讯或需要自己再查）
4 = 优质日常常识：看完能直接用或课标级知识（急救步骤、医保报销流程、菜谱、维修、安全常识、教材知识点）

校准：
- 有具体信息的地方新闻（项目建成、政策发布）给 3，不要因为"地方性"降成 2
- 完整讲清一个常识点的科普给 3 或 4；只有标题+几句废话的给 1
- 教材知识点、操作步骤、安全常识能直接用的给 4

必须遵守：
- 涉及具体药物剂量、诊断治疗建议 → 最多 2 分
- 公司介绍、产品推广、SEO 软文 → 0 分
- 伪科学养生偏方 → 0-1 分
- 只有活动流程/名单/口号 → 1 分

示例：
- "火警电话是119，急救120，报警110" → 4
- "烫伤后先用冷水冲15分钟" → 4
- "医保门诊报销有起付线，超过部分按比例报销" → 4
- "三角形内角和是180度" → 4
- "某地2024年中考招生政策有三点变化" → 3
- "大熊猫主要吃竹子" → 3
- "维生素D联合化疗对结直肠癌的随机试验" → 2
- "临床试验剂量递增采用3+3设计" → 2
- "军训结束，同学们表示要努力学习" → 1
- "某公司专业生产石英石抛光机，欢迎咨询" → 0
- "喝绿豆汤能治百病" → 0

用户一次给出若干条，编号 1..N。只输出一行 JSON：{"s":[分值]}，顺序与编号一致，不要输出其他内容。"""


def parse_scores(ans: str, n: int):
    m = re.search(r"\{.*\}", ans, re.S)
    if m:
        try:
            j = json.loads(m.group(0))
            arr = j.get("s") or j.get("scores") or []
            arr = [int(x) for x in arr]
            if len(arr) == n and all(0 <= x <= 4 for x in arr):
                return arr
        except Exception:
            pass
    nums = re.findall(r"[0-4]", ans)
    return [int(x) for x in nums[:n]] if len(nums) >= n else [-1] * n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-chars", type=int, default=600)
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
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    print(f"todo {len(todo)} docs in {len(batches)} batches", flush=True)

    lock = threading.Lock()
    usage = {"prompt": 0, "cached": 0, "completion": 0, "ok": 0, "fail": 0}
    t0 = time.time()

    def work(batch):
        numbered = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(batch))
        body = {
            "model": args.model,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": numbered}],
            "temperature": 0,
            "max_tokens": 8 * len(batch) + 4,
            "thinking": {"type": "disabled"},
        }
        for attempt in range(3):
            try:
                r = requests.post(BASE, headers=headers, json=body, timeout=120)
                r.raise_for_status()
                j = r.json()
                scores = parse_scores(j["choices"][0]["message"].get("content") or "", len(batch))
                u = j.get("usage", {})
                with lock:
                    usage["prompt"] += u.get("prompt_tokens", 0)
                    usage["cached"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                    usage["completion"] += u.get("completion_tokens", 0)
                    usage["ok"] += 1
                return list(zip(batch, scores))
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    with lock:
                        usage["fail"] += 1
                    return [(t, -1) for t in batch]
                time.sleep(2 * (attempt + 1))

    with ThreadPoolExecutor(args.concurrency) as ex, open(args.out, "a", encoding="utf-8") as f:
        futs = [ex.submit(work, b) for b in batches]
        for i, fut in enumerate(as_completed(futs), 1):
            for t, s in fut.result():
                f.write(json.dumps({"text": t, "score": s}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(batches)} batches {(time.time()-t0)/i:.2f}s/batch", flush=True)

    from collections import Counter
    scores = Counter()
    with open(args.out, encoding="utf-8") as f:
        for line in f:
            scores[json.loads(line).get("score", -1)] += 1
    n_docs = sum(scores.values())
    print("scores:", dict(scores))
    print("usage:", usage, f"docs={n_docs} elapsed={time.time()-t0:.0f}s")
    print(f"tokens/doc in={usage['prompt']/max(n_docs,1):.0f} out={usage['completion']/max(n_docs,1):.1f} "
          f"cache_hit={usage['cached']/max(usage['prompt'],1):.0%}")


if __name__ == "__main__":
    main()
