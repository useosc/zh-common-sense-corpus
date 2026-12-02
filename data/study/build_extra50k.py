"""Build 50k extra labeling sample excluding existing 30k labels."""
import json
import random

import pyarrow.parquet as pq

WANT = {"skypile": 20000, "fineweb2": 20000, "wikipedia": 10000}


def used_keys():
    keys = set()
    for p in ("data/study/labels_multi30k.jsonl",):
        for line in open(p, encoding="utf-8"):
            keys.add(json.loads(line)["text"][:600])
    return keys


def sample_jsonl(path, want, used):
    out, seen = [], 0
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            t = json.loads(line)["text"].strip()
        except Exception:
            continue
        if len(t) < 200 or t[:600] in used:
            continue
        seen += 1
        if len(out) < want:
            out.append(t)
        else:
            j = random.randrange(seen)
            if j < want:
                out[j] = t
    return out


def sample_parquet(path, want, used):
    out, seen = [], 0
    pf = pq.ParquetFile(path)
    for b in pf.iter_batches(batch_size=4096, columns=["text"]):
        for t in b.column("text").to_pylist():
            t = (t or "").strip()
            if len(t) < 200 or t[:600] in used:
                continue
            seen += 1
            if len(out) < want:
                out.append(t)
            else:
                j = random.randrange(seen)
                if j < want:
                    out[j] = t
    return out


def main():
    random.seed(21)
    used = used_keys()
    rows = []
    for kind, path, want in (
        ("skypile", "data/study/skypile_sample.jsonl", WANT["skypile"]),
        ("fineweb2", "data/study/fineweb2_shard.parquet", WANT["fineweb2"]),
        ("wikipedia", "data/study/wiki_zh_shard.parquet", WANT["wikipedia"]),
    ):
        texts = sample_jsonl(path, want, used) if path.endswith(".jsonl") else sample_parquet(path, want, used)
        rows += [{"text": t, "source": kind} for t in texts]
        print(kind, len(texts), flush=True)
    random.shuffle(rows)
    with open("data/study/multi_extra50k.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows))


if __name__ == "__main__":
    main()
