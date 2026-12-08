"""Clean SFT data: drop over-length/dup/short samples, write parquet + stats."""
from __future__ import annotations

import json
import os
import re

import pandas as pd

SRC = os.path.join("data", "sft_src")
DST = os.path.join("data", "sft_clean")
MAX_CHARS = 340      # roughly 512 tokens for Chinese
MIN_ANSWER = 8
# drop samples where the assistant claims to be a specific model/vendor: keep
# our custom identity dataset the only source of self-identification
CONFLICT = re.compile(
    r"(我是|我叫|作为)\s*(ChatGPT|GPT-4|GPT-3|Claude|文心一言|通义千问|讯飞星火|智谱清言)"
)


def clean_file(path: str):
    df = pd.read_parquet(path)
    keep = []
    seen = set()
    stats = {"total": len(df), "too_long": 0, "dup": 0, "short": 0}
    for _, row in df.iterrows():
        try:
            msgs = json.loads(row["messages"])
        except Exception:
            continue
        u = "".join(t for r, t in msgs if r == "user").strip()
        a = "".join(t for r, t in msgs if r == "assistant").strip()
        if not u or len(a) < MIN_ANSWER:
            stats["short"] += 1
            continue
        if len(u) + len(a) > MAX_CHARS:
            stats["too_long"] += 1
            continue
        if CONFLICT.search(a):
            stats["identity_conflict"] = stats.get("identity_conflict", 0) + 1
            continue
        if u in seen:
            stats["dup"] += 1
            continue
        seen.add(u)
        keep.append(row)
    out = pd.DataFrame(keep)
    return out, stats


def main():
    os.makedirs(DST, exist_ok=True)
    all_stats = {}
    for split, pattern in (("train", "train-*.parquet"), ("val", "val-*.parquet")):
        import glob
        frames = []
        for p in sorted(glob.glob(os.path.join(SRC, pattern))):
            out, st = clean_file(p)
            frames.append(out)
            all_stats[p] = st
            print(p, st)
        df = pd.concat(frames, ignore_index=True)
        name = os.path.join(DST, f"{split}-00000.parquet")
        df.to_parquet(name, index=False)
        print(name, len(df))
    json.dump(all_stats, open(os.path.join(DST, "stats.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
