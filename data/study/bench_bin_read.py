"""Compare random-crop vs contiguous-window batch reads from the 56GB bins."""
from __future__ import annotations

import time

import numpy as np

d = np.memmap("data/processed/v4/train.bin", dtype=np.uint16, mode="r")
seq, bs = 512, 8
N = 200


def rand_batch():
    ix = np.random.randint(0, len(d) - seq - 1, size=bs, dtype=np.int64)
    return np.stack([d[i:i + seq] for i in ix])


def contig_batch():
    off = np.random.randint(0, len(d) - bs * seq - 1)
    x = d[off:off + bs * seq]
    return x.reshape(bs, seq)


for name, fn in (("random", rand_batch), ("contiguous", contig_batch)):
    t0 = time.time()
    for _ in range(N):
        fn()
    dt = time.time() - t0
    print(f"{name}: {N/dt:.0f} batches/s, {N*bs*seq/dt/1000:.0f}k tok/s")
