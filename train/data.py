"""Token dataset with in-memory document-level shuffling.

No extra disk: we read a chunk of the uint16 stream, split it into documents at
<|endoftext|> (id 0), shuffle those documents, and serve random windows from the
shuffled buffer. Several chunks from random corpus positions are mixed together.
"""
from __future__ import annotations

import numpy as np
import torch

EOS = 0


class TokenDataset:
    def __init__(self, root: str, seq_len: int, block_tokens: int = 8_000_000,
                 block_shuffle: bool = True, block_mix: int = 4,
                 doc_shuffle: bool = True):
        self.seq_len = seq_len
        self.path = f"{root}/train.bin"
        self.train = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.val = np.memmap(f"{root}/val.bin", dtype=np.uint16, mode="r")
        self.block = block_tokens
        self.k = max(1, block_mix)
        self.doc_shuffle = doc_shuffle
        self.bufs: list = [None] * self.k
        self.offs = [0] * self.k

    def _refill(self, i: int) -> None:
        n = min(self.block, len(self.train))
        pos = int(np.random.randint(0, max(len(self.train) - n, 1), dtype=np.int64))
        raw = np.fromfile(self.path, dtype=np.uint16, count=n, offset=pos * 2)
        if self.doc_shuffle:
            cuts = np.flatnonzero(raw == EOS)
            if len(cuts) >= 2:
                # drop the partial doc at each end, shuffle whole documents
                docs = [raw[s + 1 : e + 1] for s, e in zip(cuts[:-1], cuts[1:])]
                order = np.random.permutation(len(docs))
                buf = np.concatenate([docs[j] for j in order])
                if len(buf) < self.seq_len + 2:
                    buf = raw
            else:
                buf = raw
        else:
            buf = raw
        self.bufs[i] = buf
        self.offs[i] = 0

    def get_batch(self, batch_size: int, split: str = "train", device: str = "cuda"):
        if split != "train":
            return self._batch_from(self.val, batch_size, device)
        need = batch_size * self.seq_len + 1
        idxs = np.random.permutation(self.k)
        slot = None
        for i in idxs:
            b = self.bufs[i]
            if b is not None and self.offs[i] + need <= len(b):
                slot = int(i)
                break
        if slot is None:
            slot = int(idxs[0])
            self._refill(slot)
        x, y = self._batch_from(self.bufs[slot], batch_size, device)
        self.offs[slot] += need
        return x, y

    def _batch_from(self, src, batch_size: int, device: str):
        max_start = len(src) - self.seq_len - 1
        if max_start <= 0:
            raise ValueError(f"split too small: {len(src)} tokens")
        ix = np.random.randint(0, max_start, size=batch_size, dtype=np.int64)
        x = np.stack([src[i : i + self.seq_len] for i in ix])
        y = np.stack([src[i + 1 : i + 1 + self.seq_len] for i in ix])
        x = torch.from_numpy(x.astype(np.int64))
        y = torch.from_numpy(y.astype(np.int64))
        return x.to(device), y.to(device)

    def val_loss_batches(self, batch_size: int, n_batches: int):
        data = self.val
        max_start = len(data) - self.seq_len - 1
        step = max(1, max_start // max(n_batches, 1))
        for i in range(n_batches):
            start = min(i * step, max_start)
            x = np.stack([data[start : start + self.seq_len]])
            y = np.stack([data[start + 1 : start + 1 + self.seq_len]])
            yield torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))
