"""Filter SFT data by task type + heuristics to reduce style mixing."""
from __future__ import annotations

import json
import os
import re

import pandas as pd

SRC = "data/sft_clean/train-00000.parquet"
DST = "data/sft_clean/train-00000.parquet"

# firefly tags that carry common-sense / open QA value
KEEP_TAGS = {
    "OpenQA", "MRC", "Dictionary", "Composition", "StoryGeneration",
}
# everything else is style-heavy or non common-sense: ads copy, correction,
# summarization, keyword/NER, classical Chinese, poems, lyrics, song comments
DROP_TAGS = {
    "ProductDesc", "TextCorrection", "Summary", "KeywordRecognition", "NER",
    "ClassicalChinese", "Couplet", "AncientPoem", "LyricGeneration",
    "MusicComment", "JinYongGeneration", "ProseGeneration", "Translation",
    "Code", "Programming", "MathCalculation", "TextPolish", "Extraction",
    "Sentiment", "Rewrite", "GrammarCorrection", "SentenceCompression",
    "TextMatching", "Paraphrase",
}
TAG = re.compile(r"^【([^】]+)】")
URL = re.compile(r"https?://|www\.")
ZH = re.compile(r"[\u4e00-\u9fff]")


def main():
    df = pd.read_parquet(SRC)
    keep, stats = [], {}
    for _, row in df.iterrows():
        src = row.get("source")
        msgs = json.loads(row["messages"])
        u = "".join(t for r, t in msgs if r == "user").strip()
        a = "".join(t for r, t in msgs if r == "assistant").strip()
        if src in ("identity", "short_qa"):
            keep.append(row)
            continue
        m = TAG.match(u)
        tag = m.group(1).split("】")[0] if m else ""
        if tag in DROP_TAGS:
            stats["drop_tag"] = stats.get("drop_tag", 0) + 1
            continue
        # heuristics for common-sense style
        zh = len(ZH.findall(a)) / max(1, len(a))
        if zh < 0.5:
            stats["drop_nonzh"] = stats.get("drop_nonzh", 0) + 1
            continue
        if URL.search(a) or len(a) > 800:
            stats["drop_url_long"] = stats.get("drop_url_long", 0) + 1
            continue
        if len(a) < 8:
            stats["drop_short"] = stats.get("drop_short", 0) + 1
            continue
        keep.append(row)
    out = pd.DataFrame(keep)
    out.to_parquet(DST, index=False)
    print("kept", len(out), "of", len(df), stats)
    print(out["source"].value_counts())


if __name__ == "__main__":
    main()
