"""Build a multi-source sample (SkyPile / FineWeb-2 / Wikipedia) for teacher labeling."""
from __future__ import annotations

import json
import random

import pyarrow.parquet as pq

OUT = "data/study/multi_sample.jsonl"
WANT = {"skypile": 12000, "fineweb2": 12000, "wikipedia": 6000}
rng = random.Random(7)


def reservoir(path, col, want, kind):
    res = []
    seen = 0
    if path.endswith(".jsonl"):
        f = open(path, encoding="utf-8", errors="replace")
        it = (json.loads(l).get("text", "") for l in f)
    else:
        pf = pq.ParquetFile(path)
        def gen():
            for b in pf.iter_batches(batch_size=4096, columns=[col]):
                for t in b.column(col).to_pylist():
                    yield t or ""
        it = gen()
    for t in it:
        t = (t or "").strip()
        if len(t) < 200:
            continue
        seen += 1
        if len(res) < want:
            res.append(t)
        else:
            j = rng.randrange(seen)
            if j < want:
                res[j] = t
    print(kind, "seen", seen, "kept", len(res), flush=True)
    return res


def main():
    pools = [
        ("skypile", "data/study/skypile_sample.jsonl", "text", WANT["skypile"]),
        ("fineweb2", "data/study/fineweb2_shard.parquet", "text", WANT["fineweb2"]),
        ("wikipedia", "data/study/wiki_zh_shard.parquet", "text", WANT["wikipedia"]),
    ]
    rows = []
    for kind, path, col, want in pools:
        for t in reservoir(path, col, want, kind):
            rows.append({"text": t, "source": kind})
    rng.shuffle(rows)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", OUT, len(rows))


if __name__ == "__main__":
    main()
