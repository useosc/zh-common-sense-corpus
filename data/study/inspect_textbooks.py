import glob
import json
import os

import pyarrow.parquet as pq

for root, dirs, files in os.walk("data/textbooks"):
    for f in files:
        p = os.path.join(root, f)
        print(f"{p} {os.path.getsize(p)/1e6:.1f}MB")

print("--- k12 ---")
for p in glob.glob("data/textbooks/k12/**/*", recursive=True):
    if os.path.isfile(p) and not p.endswith(".md"):
        print(p, os.path.getsize(p))
        try:
            if p.endswith(".json"):
                d = json.load(open(p, encoding="utf-8"))
                print(" type", type(d).__name__, "len", len(d))
                if isinstance(d, list) and d:
                    print(" keys", list(d[0].keys())[:8])
            elif p.endswith(".jsonl"):
                line = open(p, encoding="utf-8").readline()
                j = json.loads(line)
                print(" keys", list(j.keys()))
        except Exception as e:
            print(" err", e)

print("--- minicorpus ---")
files = glob.glob("data/textbooks/minicorpus/textbook-zh/*.parquet")
print("parquet files", len(files))
pf = pq.ParquetFile(files[0])
print("rows", pf.metadata.num_rows, "cols", pf.schema.names)
for t in next(pf.iter_batches(batch_size=2)).column("text").to_pylist():
    print(len(t), t[:120].replace("\n", " "))
