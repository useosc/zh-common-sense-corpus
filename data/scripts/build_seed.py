"""Mine weak labels from web text for the common-sense classifier.

Positives: everyday / school / family / health / food / safety / weather language.
Negatives: code, finance, legal, medical-research, academic, industry language.

This is weak supervision: the classifier learns style + vocabulary, then scores
the full corpus (see train_classifier.py / filter_web.py).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re

POS_WORDS = [
    "孩子", "家长", "老师", "学校", "同学", "小学生", "初中", "上课", "作业", "考试",
    "做饭", "菜", "米饭", "面条", "早饭", "午饭", "晚饭", "超市", "菜市场",
    "天气", "下雨", "降温", "感冒", "发烧", "医院", "医生", "吃药", "睡觉", "刷牙",
    "安全", "火警", "溺水", "过马路", "红绿灯", "身份证", "银行卡", "公交", "地铁",
    "常识", "生活", "习惯", "健康", "营养", "水果", "蔬菜", "运动", "散步",
    "春节", "中秋", "端午", "元宵", "周末", "放假", "暑假", "寒假",
    "为什么", "怎么办", "如何", "注意", "记得", "一定", "不要", "应该",
]
NEG_WORDS = [
    "代码", "函数", "接口", "算法", "模型", "训练", "部署", "服务器", "数据库", "架构",
    "股票", "基金", "利率", "债券", "期货", "投资", "收益率", "市值", "融资",
    "合同", "诉讼", "条款", "判决", "律师", "违约", "仲裁",
    "临床", "诊断", "药理", "剂量", "手术", "病灶", "疗效",
    "论文", "实验", "样本", "显著", "假设", "变量", "回归",
    "设备", "工艺", "产线", "芯片", "光刻", "封装", "产能",
]
SENT_RE = re.compile(r"[。！？!?]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def normalize(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\n{2,}", "\n", t).strip()


def style_ok(t: str) -> bool:
    n = len(t)
    if not (60 <= n <= 2000):
        return False
    cjk = len(CJK_RE.findall(t))
    if cjk / n < 0.5:
        return False
    sents = [s for s in SENT_RE.split(t) if s.strip()]
    if not sents:
        return False
    avg = sum(len(s) for s in sents) / len(sents)
    return avg <= 55  # short sentences -> everyday explanation style


def style_ok_neg(t: str) -> bool:
    return 60 <= len(t) <= 4000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skypile", default="data/sources/skypile", nargs="+")
    ap.add_argument("--synth", default="data/processed/synth.jsonl.gz")
    ap.add_argument("--out", default="data/processed/seed")
    ap.add_argument("--pos-max", type=int, default=40000)
    ap.add_argument("--neg-max", type=int, default=40000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(13)

    pos, neg = [], []
    # synthetic facts/dialogues are clean positives
    import gzip
    with gzip.open(args.synth, "rt", encoding="utf-8") as f:
        for line in f:
            pos.append(json.loads(line)["text"])

    files = []
    for p in args.skypile:
        files += sorted(glob.glob(os.path.join(p, "*.jsonl")))
    print("web files:", files)

    for path in files:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if len(pos) >= args.pos_max and len(neg) >= args.neg_max:
                    break
                try:
                    t = normalize(json.loads(line)["text"])
                except Exception:
                    continue
                has_pos = sum(w in t for w in POS_WORDS)
                has_neg = sum(w in t for w in NEG_WORDS)
                if has_pos >= 2 and has_neg == 0 and style_ok(t):
                    if len(pos) < args.pos_max:
                        pos.append(t)
                elif has_neg >= 2 and has_pos == 0 and style_ok_neg(t):
                    if len(neg) < args.neg_max:
                        neg.append(t)
        print(path, "pos", len(pos), "neg", len(neg), flush=True)

    rng.shuffle(pos)
    rng.shuffle(neg)
    with open(os.path.join(args.out, "pos.txt"), "w", encoding="utf-8") as f:
        for t in pos:
            f.write(t.replace("\n", " ") + "\n")
    with open(os.path.join(args.out, "neg.txt"), "w", encoding="utf-8") as f:
        for t in neg:
            f.write(t.replace("\n", " ") + "\n")
    print(json.dumps({"pos": len(pos), "neg": len(neg)}, indent=2))


if __name__ == "__main__":
    main()
