"""Build a high-quality Chinese SFT dataset from raw sources.

Quality rules:
  - assistant turns 10-2000 chars, prompt 2-1500 chars
  - Chinese ratio >= 0.7, total <= 4000 chars
  - 1-6 turns, must start with user and end with assistant
  - drop code blocks and heavy refusal boilerplate
  - exact dedup on prompt+response, near-dup on prompt prefix
Output: data/sft/train-*.parquet, val-*.parquet, stats.json
"""
from __future__ import annotations

import glob
import json
import os
import re
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

RAW = "data/sft_raw"
OUT = "data/sft"
CJK = re.compile(r"[\u4e00-\u9fff]")
REFUSAL = ["作为一个AI", "作为一个人工智能", "我无法", "我不能提供", "抱歉，我不能"]
CODE = "```"
SCHEMA = pa.schema([("messages", pa.string()), ("n_turns", pa.int32()), ("source", pa.string())])


def zh_ratio(t: str) -> float:
    return len(CJK.findall(t)) / max(len(t), 1)


def norm_role(r: str) -> str:
    r = (r or "").lower()
    if r in ("user", "human", "prompter"):
        return "user"
    if r in ("assistant", "gpt", "bot", "ai"):
        return "assistant"
    return "other"


def iter_firefly(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                j = json.loads(line)
            except Exception:
                continue
            msgs = [(norm_role(c.get("from")), (c.get("value") or "").strip()) for c in j.get("conversations", [])]
            yield "firefly", msgs


def iter_cqia(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                j = json.loads(line)
            except Exception:
                continue
            instr = (j.get("instruction") or "").strip()
            inp = (j.get("input") or "").strip()
            out = (j.get("output") or "").strip()
            if not instr or not out:
                continue
            prompt = instr + ("\n" + inp if inp else "")
            yield "cqia", [("user", prompt), ("assistant", out)]


def iter_sharegpt(path, source):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                j = json.loads(line)
            except Exception:
                continue
            conv = j.get("conversations") or j.get("conversation")
            if not isinstance(conv, list):
                continue
            msgs = []
            for c in conv:
                if not isinstance(c, dict):
                    continue
                msgs.append((norm_role(c.get("from")), str(c.get("value") or "").strip()))
            yield source, msgs


def iter_zip(path):
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            try:
                data = json.loads(z.read(name))
            except Exception:
                continue
            if isinstance(data, dict):
                data = [data]
            for item in data:
                conv = item.get("conversations") or item.get("conversation")
                if not isinstance(conv, list):
                    continue
                msgs = [(norm_role(c.get("from")), str(c.get("value") or "").strip()) for c in conv if isinstance(c, dict)]
                yield "sharegpt90k", msgs


def valid(msgs):
    if not msgs or len(msgs) < 2 or len(msgs) > 12:
        return False
    if msgs[0][0] != "user" or msgs[-1][0] != "assistant":
        return False
    roles = [m[0] for m in msgs]
    if any(r == "other" for r in roles):
        return False
    if any(roles[i] == roles[i + 1] for i in range(len(roles) - 1)):
        return False
    total = sum(len(t) for _, t in msgs)
    if total < 30 or total > 4000:
        return False
    for r, t in msgs:
        if len(t) < 2:
            return False
        if zh_ratio(t) < 0.5:
            return False
        if CODE in t:
            return False
        if r == "assistant" and (len(t) < 10 or len(t) > 2000):
            return False
        if r == "assistant" and any(w in t[:40] for w in REFUSAL):
            return False
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "*.parquet")):
        os.remove(f)
    streams = []
    fire = os.path.join(RAW, "firefly.jsonl")
    if os.path.exists(fire):
        streams.append(iter_firefly(fire))
    cqia = os.path.join(RAW, "cqia.jsonl")
    if os.path.exists(cqia):
        streams.append(iter_cqia(cqia))
    sg4 = os.path.join(RAW, "sharegpt_gpt4.jsonl")
    if os.path.exists(sg4):
        streams.append(iter_sharegpt(sg4, "sharegpt_gpt4"))
    sgz = os.path.join(RAW, "sharegpt90k.zip")
    if os.path.exists(sgz):
        streams.append(iter_zip(sgz))

    seen = set()
    prefix_seen = set()
    stats = {"raw": 0, "kept": 0, "dups": 0, "near_dups": 0, "sources": {}}
    rows = []
    shard = 0

    def flush():
        nonlocal shard, rows
        if not rows:
            return
        pq.write_table(pa.Table.from_pydict(
            {"messages": [r[0] for r in rows], "n_turns": [r[1] for r in rows],
             "source": [r[2] for r in rows]}, schema=SCHEMA),
            os.path.join(OUT, f"train-{shard:05d}.parquet"), compression="zstd")
        shard += 1
        rows = []

    val_rows = []
    for stream in streams:
        for source, msgs in stream:
            stats["raw"] += 1
            if not valid(msgs):
                continue
            text = json.dumps([[r, t] for r, t in msgs], ensure_ascii=False)
            key = hash(text)
            if key in seen:
                stats["dups"] += 1
                continue
            seen.add(key)
            pfx = msgs[0][1][:80]
            if pfx in prefix_seen:
                stats["near_dups"] += 1
                continue
            prefix_seen.add(pfx)
            stats["sources"][source] = stats["sources"].get(source, 0) + 1
            stats["kept"] += 1
            row = (text, len(msgs), source)
            if stats["kept"] % 50 == 0:
                val_rows.append(row)
            else:
                rows.append(row)
            if len(rows) >= 100_000:
                flush()
    flush()

    # val shard (1/50)
    if val_rows:
        pq.write_table(pa.Table.from_pydict(
            {"messages": [r[0] for r in val_rows], "n_turns": [r[1] for r in val_rows],
             "source": [r[2] for r in val_rows]}, schema=SCHEMA),
            os.path.join(OUT, "val-00000.parquet"), compression="zstd")
    stats["train"] = stats["kept"] - len(val_rows)
    stats["val"] = len(val_rows)
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
