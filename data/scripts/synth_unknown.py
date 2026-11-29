"""Synthetic "I don't know" (abstention) slice for the common-sense corpus.

Design follows the knowledge-boundary line of work:
  * Kadavath et al., 2022, "Language Models (Mostly) Know What They Know" (arXiv:2207.05221)
  * Yin et al., 2023, "Do Large Language Models Know What They Don't Know?" (arXiv:2305.18153)
  * AbstentionBench, 2025 (arXiv:2506.09038)

The goal is behavioural: a model trained mostly on common sense should answer
common questions and say "I don't know / look it up" for specialised ones,
instead of hallucinating. We generate (question, abstention answer) pairs over
topics that are far outside the common-sense boundary.

Output: data/processed/synth_unknown.jsonl.gz with {"text","bucket":"U","source"}
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random

TOPICS = [
    ("相对论", "物理"), ("量子纠缠", "物理"), ("弦理论", "物理"),
    ("光刻机的工作原理", "半导体"), ("EUV 光源", "半导体"), ("芯片封装工艺", "半导体"),
    ("Rust 的生命周期标注", "编程"), ("C++ 模板元编程", "编程"), ("编译器寄存器分配", "编程"),
    ("期权定价模型", "金融"), ("可转债套利", "金融"), ("利率互换", "金融"),
    ("肾小球滤过率", "医学"), ("靶向药耐药机制", "医学"), ("麻醉深度监测", "医学"),
    ("反垄断审查标准", "法律"), ("跨境破产管辖", "法律"), ("专利等同侵权", "法律"),
    ("火箭推进剂配方", "航天"), ("轨道力学中的摄动", "航天"), ("再入热防护", "航天"),
    ("高熵合金设计", "材料"), ("钙钛矿稳定性", "材料"), ("固态电解质界面", "材料"),
    ("Transformer 的梯度推导", "机器学习"), ("强化学习中的策略梯度", "机器学习"),
    ("联邦学习的隐私预算", "机器学习"), ("超导材料的迈斯纳效应", "物理"),
    ("CRISPR 脱靶检测", "生物"), ("单细胞测序比对", "生物"),
]

QUESTION_TEMPLATES = [
    "什么是{topic}？",
    "请解释一下{topic}。",
    "{topic}是怎么实现的？",
    "能详细讲讲{topic}吗？",
    "{topic}的原理是什么？",
    "如何学习{topic}？",
    "{topic}有哪些关键难点？",
    "给我推导一下{topic}。",
    "业内一般怎么处理{topic}？",
    "{topic}目前最先进的做法是什么？",
]

ABSTAIN_ANSWERS = [
    "我不知道。这属于{topic}的专业知识，超出了我掌握的常识范围，建议查阅资料或咨询相关领域的专业人士。",
    "这个问题我不清楚，它需要{topic}方面的专业训练。你可以上网搜索，或者问问做这行的朋友。",
    "我没学过{topic}，答不上来。建议查一下专业书籍或请教专业人士，别被我编的答案误导。",
    "抱歉，{topic}不在我的知识范围内。我只能回答日常常识类的问题，这个建议你查资料。",
    "这个我不会。{topic}属于专业知识，我如果硬答很可能是错的，建议你搜索或咨询专家。",
]

KNOWN_TEMPLATES = [
    ("一天有多少个小时？", "24个小时。"),
    ("中国的首都是哪里？", "北京。"),
    ("火警电话是多少？", "119。"),
    ("一年有几个季节？", "四个：春、夏、秋、冬。"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed/synth_unknown.jsonl.gz")
    ap.add_argument("--dup", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = random.Random(args.seed)

    docs = []
    for topic, domain in TOPICS:
        for q_t in QUESTION_TEMPLATES:
            for a_t in ABSTAIN_ANSWERS:
                q = q_t.format(topic=topic)
                a = a_t.format(topic=topic)
                docs.append(f"问：{q}\n答：{a}")
                docs.append(f"有人问：{q}\n我说：{a}")
    # a few "known" pairs so the slice also contains the answer mode
    for q, a in KNOWN_TEMPLATES:
        for _ in range(4):
            docs.append(f"问：{q}\n答：{a}")

    rng.shuffle(docs)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for _ in range(args.dup):
            for d in docs:
                f.write(json.dumps({"text": d, "bucket": "U", "source": "synth_unknown"},
                                   ensure_ascii=False) + "\n")
    print(json.dumps({"docs": len(docs) * args.dup, "unique": len(docs),
                      "topics": len(TOPICS), "dup": args.dup}, ensure_ascii=False))


if __name__ == "__main__":
    main()
