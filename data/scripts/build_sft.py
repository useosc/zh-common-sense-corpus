"""Build a high-quality Chinese SFT dataset from raw sources.

Sources:
  - COIG-CQIA: instruction/input/output pairs (curated Chinese)
  - firefly: kind/input/target pairs (1.1M, many task types)
  - shibing624/sharegpt_gpt4: conversations (GPT-4)
  - shareAI/ShareGPT-Chinese-English-90k: "original" text with <|user|>/<|bot|> markers
  - synthetic "I don't know" pairs (keeps abstention)

Quality rules: Chinese ratio, lengths, no code blocks, no boilerplate refusals,
exact + near dedup, 1-6 turns, user-first assistant-last.
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import re
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

RAW = "data/sft_raw"
OUT = "data/sft"
CJK = re.compile(r"[\u4e00-\u9fff]")
REFUSAL = ["作为一个AI", "作为一个人工智能", "我无法提供", "抱歉，我不能提供"]
SCHEMA = pa.schema([("messages", pa.string()), ("n_turns", pa.int32()), ("source", pa.string())])


def zh_ratio(t: str) -> float:
    return len(CJK.findall(t)) / max(len(t), 1)


def norm_role(r: str) -> str:
    r = (r or "").lower()
    if r in ("user", "human", "prompter", "bot_user"):
        return "user"
    if r in ("assistant", "gpt", "bot", "ai"):
        return "assistant"
    return "other"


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
            if instr and out:
                yield "cqia", [("user", instr + ("\n" + inp if inp else "")), ("assistant", out)]


def iter_firefly(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                j = json.loads(line)
            except Exception:
                continue
            inp = (j.get("input") or "").strip()
            tgt = (j.get("target") or "").strip()
            kind = (j.get("kind") or "").strip()
            if not inp or not tgt:
                continue
            user = (f"【{kind}】\n" if kind else "") + inp
            yield "firefly", [("user", user), ("assistant", tgt)]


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
            msgs = [(norm_role(c.get("from")), str(c.get("value") or "").strip())
                    for c in conv if isinstance(c, dict)]
            yield source, msgs


def iter_zip(path):
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            try:
                d = json.loads(z.read(name))
            except Exception:
                continue
            text = d.get("original") if isinstance(d, dict) else None
            if not text:
                continue
            parts = re.split(r"<\|user\|>|<\|bot\|>", text)
            msgs, role = [], None
            for p in parts:
                if not p.strip():
                    continue
                msgs.append((role, p.strip())) if role else None
                role = "assistant" if role == "user" else "user"
            # parts[0] is preamble; rebuild correctly
            msgs = []
            role = None
            for p in parts[1:]:
                role = "user" if role != "user" else "assistant"
                if p.strip():
                    msgs.append((role, p.strip()))
            yield "sharegpt90k", msgs


def iter_unknown():
    path = "data/processed/synth_unknown.jsonl.gz"
    if not os.path.exists(path):
        return
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                j = json.loads(line)
            except Exception:
                continue
            text = j.get("text", "")
            if "\n答：" not in text:
                continue
            q, a = text.split("\n答：", 1)
            q = q.replace("问：", "", 1).strip()
            a = a.strip()
            if q and a:
                yield "unknown", [("user", q), ("assistant", a)]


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
        if len(t) < 2 or zh_ratio(t) < 0.5:
            return False
        if "```" in t:
            return False
        if r == "assistant":
            if len(t) < 10 or len(t) > 3000:
                return False
            if any(w in t[:40] for w in REFUSAL):
                return False
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "*.parquet")):
        os.remove(f)
    streams = []
    for name, fn, src in (("cqia.jsonl", iter_cqia, None),
                          ("firefly.jsonl", iter_firefly, None),
                          ("sharegpt_gpt4.jsonl", iter_sharegpt, "sharegpt_gpt4")):
        p = os.path.join(RAW, name)
        if os.path.exists(p):
            streams.append(fn(p, src) if src else fn(p))
    zp = os.path.join(RAW, "sharegpt90k.zip")
    if os.path.exists(zp):
        streams.append(iter_zip(zp))
    streams.append(iter_unknown())

    seen, prefix_seen = set(), set()
    stats = {"raw": 0, "kept": 0, "dups": 0, "near_dups": 0, "sources": {}}
    rows, val_rows, shard = [], [], 0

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

    for stream in streams:
        for source, msgs in stream:
            stats["raw"] += 1
            if source == "firefly" and stats["sources"].get("firefly", 0) >= 150_000:
                continue
            if not valid(msgs):
                continue
            text = json.dumps(msgs, ensure_ascii=False)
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
            (val_rows if stats["kept"] % 50 == 0 else rows).append(row)
            if len(rows) >= 100_000:
                flush()
    flush()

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
