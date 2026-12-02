"""Build a tokenizer training sample from filtered part parquet files."""
import glob
import os

import pyarrow as pa
import pyarrow.parquet as pq

OUT = "data/processed/full_sample"
os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob("data/processed/full/part__*.parquet"))
texts, chars = [], 0
for p in files:
    pf = pq.ParquetFile(p)
    for b in pf.iter_batches(batch_size=2048, columns=["text"]):
        for t in b.column("text").to_pylist():
            if 200 <= len(t) <= 3000:
                texts.append(t)
                chars += len(t)
        if chars > 150_000_000:
            break
    if chars > 150_000_000:
        break
pq.write_table(pa.table({"text": texts}), os.path.join(OUT, "train-00000.parquet"), compression="zstd")
print("sample docs", len(texts), "chars", chars)
